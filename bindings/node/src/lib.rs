//! Node.js bindings for datafox: parse Datalog programs, evaluate them over facts given as
//! JavaScript arrays, and read what they derive and answer, from a native addon built with
//! napi-rs.
//!
//! Values cross as JavaScript numbers (integers within `Number.MAX_SAFE_INTEGER`), bigints
//! (any other 64-bit integer) and strings. Evaluation runs off the JavaScript thread, on
//! every core, and on the GPU when one is attached.

// `deny`, not `forbid`: the napi macros generate the FFI glue, with `unsafe` they allow; the
// code written here has none.
#![deny(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;

use datafox::{DatafoxClient, DatafoxConfig, DatafoxEnvironment, InMemoryStorage, Layered};
use napi::bindgen_prelude::{AsyncTask, BigInt, Either3};
use napi::{Env, Error, Status, Task};
use napi_derive::napi;

/// A value of a fact or an answer: a number, a bigint or a string.
type JsValue = Either3<f64, BigInt, String>;

/// The largest integer a JavaScript number holds exactly.
const MAX_SAFE_INTEGER: i64 = (1 << 53) - 1;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(Status::InvalidArg, message.into())
}

fn failed(error: datafox::Error) -> Error {
    Error::new(Status::GenericFailure, error.to_string())
}

fn to_value(value: JsValue) -> napi::Result<datafox::Value> {
    match value {
        Either3::A(number) => {
            if number.fract() != 0.0 || number.abs() > MAX_SAFE_INTEGER as f64 {
                return Err(invalid(format!(
                    "{number} isn't a safe integer: pass a bigint for larger integers"
                )));
            }
            Ok(datafox::Value::integer(number as i64))
        }
        Either3::B(big) => {
            let (value, lossless) = big.get_i64();
            if !lossless {
                return Err(invalid("a bigint value must fit in 64 bits"));
            }
            Ok(datafox::Value::integer(value))
        }
        Either3::C(text) => Ok(datafox::Value::string(text)),
    }
}

fn from_value(value: &datafox::Value) -> JsValue {
    match value {
        datafox::Value::Integer(integer) if integer.abs() <= MAX_SAFE_INTEGER => {
            Either3::A(*integer as f64)
        }
        datafox::Value::Integer(integer) => Either3::B(BigInt::from(*integer)),
        datafox::Value::String(text) => Either3::C(text.to_string()),
    }
}

fn to_storage(facts: HashMap<String, Vec<Vec<JsValue>>>) -> napi::Result<InMemoryStorage> {
    let relations = facts
        .into_iter()
        .map(|(predicate, rows)| {
            let tuples = rows
                .into_iter()
                .map(|row| row.into_iter().map(to_value).collect())
                .collect::<napi::Result<Vec<_>>>()?;
            Ok((predicate, tuples))
        })
        .collect::<napi::Result<Vec<_>>>()?;
    Ok(InMemoryStorage::from_facts(relations))
}

/// Where in the source a diagnostic points: byte offsets.
#[napi(object)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

/// A problem with a program's source.
#[napi(object)]
pub struct Diagnostic {
    pub message: String,
    pub span: Option<Span>,
    pub found: Option<String>,
}

/// The problems with `source` as a program: none if it parses.
#[napi]
pub fn check(source: String) -> Vec<Diagnostic> {
    match datafox::parse_program(&source) {
        Ok(_) => Vec::new(),
        Err(datafox::Error::Parse { diagnostics }) => diagnostics
            .into_iter()
            .map(|diagnostic| Diagnostic {
                message: diagnostic.message,
                span: diagnostic.span.map(|span| Span {
                    start: span.start as u32,
                    end: span.end as u32,
                }),
                found: diagnostic.found,
            })
            .collect(),
        Err(error) => vec![Diagnostic {
            message: error.to_string(),
            span: None,
            found: None,
        }],
    }
}

/// Parses `source`: its facts, rules and queries.
///
/// Throws if it doesn't parse; `check` lists why.
#[napi]
pub fn parse(source: String) -> napi::Result<Program> {
    let program = datafox::parse_program(&source).map_err(failed)?;
    program.strata().map_err(failed)?;
    Ok(Program {
        inner: Arc::new(program),
    })
}

/// A parsed program.
#[napi]
pub struct Program {
    inner: Arc<datafox::Program>,
}

#[napi]
impl Program {
    /// The relations its rules define, in order.
    #[napi(getter)]
    pub fn relations(&self) -> Vec<String> {
        self.inner
            .defined()
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    /// How many queries follow its rules.
    #[napi(getter)]
    pub fn queries(&self) -> u32 {
        self.inner.queries.len() as u32
    }
}

/// Options for a `Datafox` engine.
#[napi(object)]
pub struct Options {
    /// Evaluate large recursive strata on the GPU: it opens in the background, and is used
    /// only when a stratum is large enough. Needs a build with the `gpu` feature.
    pub gpu: Option<bool>,
}

/// An engine: it keeps what it plans and, with `gpu`, the GPU, across evaluations.
#[napi]
pub struct Datafox {
    environment: Arc<DatafoxEnvironment>,
}

#[napi]
impl Datafox {
    #[napi(constructor)]
    pub fn new(options: Option<Options>) -> napi::Result<Self> {
        let gpu = options.and_then(|options| options.gpu).unwrap_or(false);
        Ok(Self {
            environment: Arc::new(environment(gpu)?),
        })
    }

    /// Whether this build can use a GPU.
    #[napi(getter)]
    pub fn gpu_supported(&self) -> bool {
        cfg!(feature = "gpu")
    }

    /// Evaluates `program` over `facts`, every relation of each given as an array of rows:
    /// resolves to what it derives. Without `facts`, over the program's own facts alone.
    #[napi(
        ts_args_type = "program: Program, facts?: Record<string, Array<Array<number | bigint | string>>>",
        ts_return_type = "Promise<Derived>"
    )]
    pub fn evaluate(
        &self,
        program: &Program,
        facts: Option<HashMap<String, Vec<Vec<JsValue>>>>,
    ) -> napi::Result<AsyncTask<Evaluate>> {
        Ok(AsyncTask::new(Evaluate {
            environment: Arc::clone(&self.environment),
            program: Arc::clone(&program.inner),
            storage: Some(to_storage(facts.unwrap_or_default())?),
        }))
    }

    /// `evaluate`, blocking the JavaScript thread until it's done.
    #[napi(
        ts_args_type = "program: Program, facts?: Record<string, Array<Array<number | bigint | string>>>"
    )]
    pub fn evaluate_sync(
        &self,
        program: &Program,
        facts: Option<HashMap<String, Vec<Vec<JsValue>>>>,
    ) -> napi::Result<Derived> {
        run(
            &self.environment,
            &program.inner,
            Arc::new(to_storage(facts.unwrap_or_default())?),
        )
    }
}

#[cfg(feature = "gpu")]
fn environment(gpu: bool) -> napi::Result<DatafoxEnvironment> {
    let builder = DatafoxEnvironment::builder();
    Ok(if gpu {
        builder
            .with_gpu(Arc::new(datafox::GpuAccelerator::start()))
            .build()
    } else {
        builder.build()
    })
}

#[cfg(not(feature = "gpu"))]
fn environment(gpu: bool) -> napi::Result<DatafoxEnvironment> {
    if gpu {
        return Err(invalid("this build of datafox has no GPU support"));
    }
    Ok(DatafoxEnvironment::new())
}

fn run(
    environment: &DatafoxEnvironment,
    program: &Arc<datafox::Program>,
    storage: Arc<InMemoryStorage>,
) -> napi::Result<Derived> {
    let derived =
        datafox::evaluate_in(environment, program, storage.as_ref(), None).map_err(failed)?;
    Ok(Derived {
        program: Arc::clone(program),
        storage,
        derived: Arc::new(derived),
    })
}

/// An evaluation, off the JavaScript thread.
pub struct Evaluate {
    environment: Arc<DatafoxEnvironment>,
    program: Arc<datafox::Program>,
    storage: Option<InMemoryStorage>,
}

impl Task for Evaluate {
    type Output = Derived;
    type JsValue = Derived;

    fn compute(&mut self) -> napi::Result<Derived> {
        let storage = self
            .storage
            .take()
            .ok_or_else(|| Error::from_reason("an evaluation runs once"))?;
        run(&self.environment, &self.program, Arc::new(storage))
    }

    fn resolve(&mut self, _: Env, derived: Derived) -> napi::Result<Derived> {
        Ok(derived)
    }
}

/// What a program derived over some facts: its relations, and its queries' answers.
#[napi]
pub struct Derived {
    program: Arc<datafox::Program>,
    storage: Arc<InMemoryStorage>,
    derived: Arc<datafox::Derived>,
}

#[napi]
impl Derived {
    /// How many rows `relation` has.
    #[napi]
    pub fn size(&self, relation: String) -> u32 {
        self.derived.len(&relation) as u32
    }

    /// The rows of `relation`.
    #[napi(ts_return_type = "Array<Array<number | bigint | string>>")]
    pub fn rows(&self, relation: String) -> Vec<Vec<JsValue>> {
        self.derived
            .tuples(&relation)
            .iter()
            .map(|tuple| tuple.iter().map(from_value).collect())
            .collect()
    }

    /// The answers to `query`, such as `path(1, X)`, over the facts and what was derived:
    /// each an object of its variables' values.
    #[napi(ts_return_type = "Array<Record<string, number | bigint | string>>")]
    pub fn query(&self, query: String) -> napi::Result<Vec<HashMap<String, JsValue>>> {
        let query = datafox::parse_query(&query).map_err(failed)?;
        self.answer(&query)
    }

    /// The answers to the program's `index`th query (from 0).
    #[napi(ts_return_type = "Array<Record<string, number | bigint | string>>")]
    pub fn answers(&self, index: u32) -> napi::Result<Vec<HashMap<String, JsValue>>> {
        let query = self
            .program
            .queries
            .get(index as usize)
            .ok_or_else(|| invalid(format!("the program has no query {index}")))?
            .clone();
        self.answer(&query)
    }
}

impl Derived {
    fn answer(&self, query: &datafox::Query) -> napi::Result<Vec<HashMap<String, JsValue>>> {
        let layered = Layered::new(self.storage.as_ref(), self.derived.as_ref());
        let client = DatafoxClient::new(DatafoxConfig::new(&layered)).map_err(failed)?;
        Ok(client
            .eval(query)
            .map_err(failed)?
            .map(|answer| {
                answer
                    .bindings()
                    .map(|(variable, value)| (variable.to_owned(), from_value(value)))
                    .collect()
            })
            .collect())
    }
}
