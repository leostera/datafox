//! Runs a workload's program on datafox: loads the facts files into an `InMemoryStorage`
//! with `load_facts`, then evaluates the program over it with `evaluate_in`.

use std::path::{Path, PathBuf};
#[cfg(feature = "gpu")]
use std::sync::Arc;

#[cfg(feature = "gpu")]
use datafox::GpuAccelerator;
use datafox::{DatafoxEnvironment, FactColumn, InMemoryStorage, Value, evaluate_in, parse_program};
use datafox_bench::data;
use datafox_bench::runner::{self, Report, timed};
use datafox_bench::workload::{Column, Program};

fn main() {
    let Err(error) = run();
    eprintln!("datafox: {error}");
    std::process::exit(1);
}

fn run() -> Result<std::convert::Infallible, Box<dyn std::error::Error>> {
    let args = runner::args();
    let source_path = args
        .source
        .clone()
        .unwrap_or_else(|| default_source(args.program));
    let source = std::fs::read_to_string(&source_path)?;
    let mut report = Report::default();

    // The environment comes first, so a GPU opens while the facts load.
    let env = build_environment()?;

    let (storage, load_ms) = timed(|| load(&args.facts, args.program));
    let storage = storage?;
    report.load_ms = load_ms;

    let (derived, eval_ms) = timed(|| {
        let program = parse_program(&source)?;
        evaluate_in(&env, &program, &storage, None)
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
    runner::finish(&report)
}

fn build_environment() -> Result<DatafoxEnvironment, Box<dyn std::error::Error>> {
    #[cfg(feature = "gpu")]
    if let Ok(mode) = std::env::var("DATAFOX_GPU")
        && !mode.is_empty()
        && mode != "0"
    {
        // Opening the GPU overlaps loading the facts, as an embedding program would do it.
        let mut gpu = GpuAccelerator::start();
        if mode == "force" {
            gpu = gpu.with_min_work(0, 0);
        }
        return Ok(DatafoxEnvironment::builder()
            .with_gpu(Arc::new(gpu))
            .build());
    }
    Ok(DatafoxEnvironment::new())
}

fn default_source(program: &Program) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("workloads")
        .join(program.name)
        .join("program.dfx")
}

/// The program's inputs, read from their facts files as datafox reads them.
fn load(dir: &Path, program: &Program) -> Result<InMemoryStorage, Box<dyn std::error::Error>> {
    let mut storage = InMemoryStorage::new();
    for input in program.inputs {
        let text = std::fs::read(dir.join(format!("{}.facts", input.name)))?;
        let columns: Vec<FactColumn> = input
            .columns
            .iter()
            .map(|column| match column {
                Column::Number => FactColumn::Integer,
                Column::Symbol => FactColumn::Symbol,
            })
            .collect();
        storage
            .load_facts(input.name, &columns, &text)
            .map_err(|error| format!("{}.facts: {error}", input.name))?;
    }
    Ok(storage)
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
