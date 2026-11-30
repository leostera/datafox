//! Runs a workload's program on datafox: loads the facts into an `InMemoryStorage`, then
//! evaluates the program over it with `evaluate_in`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use datafox::{DatafoxEnvironment, FactTuple, InMemoryStorage, Value, evaluate_in, parse_program};
use datafox_bench::data;
use datafox_bench::runner::{self, Report, timed};
use datafox_bench::workload::{Column, Program};
use rustc_hash::FxHashMap;

fn main() {
    if let Err(error) = run() {
        eprintln!("datafox: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = runner::args();
    let source_path = args
        .source
        .clone()
        .unwrap_or_else(|| default_source(args.program));
    let source = std::fs::read_to_string(&source_path)?;
    let mut report = Report::default();

    let (storage, load_ms) = timed(|| load(&args.facts, args.program));
    let storage = storage?;
    report.load_ms = load_ms;

    let (derived, eval_ms) = timed(|| {
        let program = parse_program(&source)?;
        evaluate_in(&DatafoxEnvironment::new(), &program, &storage, None)
    });
    let derived = derived?;
    report.eval_ms = eval_ms;

    for output in args.program.outputs {
        report
            .sizes
            .insert(output.name.to_owned(), derived.len(output.name) as u64);
    }
    if let Some(out) = &args.out {
        let (written, write_ms) = timed(|| -> std::io::Result<()> {
            for output in args.program.outputs {
                let rows = derived.tuples(output.name).iter().map(|tuple| row(tuple));
                data::write_rows(out, output.name, rows)?;
            }
            Ok(())
        });
        written?;
        report.write_ms = write_ms;
    }
    runner::finish(&report);
    Ok(())
}

fn default_source(program: &Program) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("workloads")
        .join(program.name)
        .join("program.dfx")
}

/// The program's inputs, as datafox values: a symbol's text is shared by every tuple that
/// has it.
fn load(dir: &Path, program: &Program) -> std::io::Result<InMemoryStorage> {
    let mut texts: FxHashMap<String, Arc<str>> = FxHashMap::default();
    let mut relations = Vec::with_capacity(program.inputs.len());
    for input in program.inputs {
        let text = data::read_rows(dir, input.name)?;
        let mut tuples: Vec<FactTuple> = Vec::new();
        for (line, columns) in data::rows(&text).enumerate() {
            let tuple: Option<FactTuple> = columns
                .zip(input.columns)
                .map(|(column, kind)| match kind {
                    Column::Number => column.parse().ok().map(Value::integer),
                    Column::Symbol => {
                        let shared = texts
                            .entry(column.to_owned())
                            .or_insert_with(|| Arc::from(column));
                        Some(Value::String(Arc::clone(shared)))
                    }
                })
                .collect();
            let tuple = tuple.filter(|tuple| tuple.len() == input.columns.len());
            tuples.push(tuple.ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{}.facts:{}: bad row", input.name, line + 1),
                )
            })?);
        }
        relations.push((input.name.to_owned(), tuples));
    }
    Ok(InMemoryStorage::from_facts(relations))
}

fn row(tuple: &[Value]) -> String {
    let columns: Vec<String> = tuple
        .iter()
        .map(|value| match value {
            Value::Integer(number) => number.to_string(),
            Value::String(text) => text.to_string(),
        })
        .collect();
    columns.join("\t")
}
