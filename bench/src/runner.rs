//! What an engine runner is asked and what it answers: the harness runs one as a process
//! per measurement, and reads the [`Report`] it prints last.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::workload::{self, Program};

/// What a runner prints, as its last line: how long each phase took, by its own clock,
/// and how many tuples each output relation has.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Report {
    /// Reading the facts into the engine.
    pub load_ms: f64,
    /// Evaluating the program.
    pub eval_ms: f64,
    /// Writing the outputs, when asked to.
    pub write_ms: f64,
    pub sizes: BTreeMap<String, u64>,
}

/// A runner's command line: `--program <name> --facts <dir> [--source <file>] [--out <dir>]`.
pub struct Args {
    pub program: &'static Program,
    /// The dataset's directory.
    pub facts: PathBuf,
    /// The program's source, for engines that read it when they run.
    pub source: Option<PathBuf>,
    /// Where to write each output relation as `<name>.csv`, if anywhere.
    pub out: Option<PathBuf>,
}

/// The runner's arguments: exits with a usage message if they're wrong.
pub fn args() -> Args {
    let mut program = None;
    let (mut facts, mut source, mut out) = (None, None, None);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .unwrap_or_else(|| usage(&format!("{flag} needs a value")));
        match flag.as_str() {
            "--program" => {
                program = Some(
                    workload::program(&value)
                        .unwrap_or_else(|| usage(&format!("no program {value:?}"))),
                );
            }
            "--facts" => facts = Some(PathBuf::from(value)),
            "--source" => source = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            _ => usage(&format!("unknown flag {flag}")),
        }
    }
    Args {
        program: program.unwrap_or_else(|| usage("--program is required")),
        facts: facts.unwrap_or_else(|| usage("--facts is required")),
        source,
        out,
    }
}

fn usage(problem: &str) -> ! {
    eprintln!("{problem}\nusage: --program <name> --facts <dir> [--source <file>] [--out <dir>]");
    std::process::exit(2)
}

/// `run`'s result, and how long it took in milliseconds.
pub fn timed<T>(run: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let value = run();
    (value, start.elapsed().as_secs_f64() * 1000.0)
}

/// Prints `report` as the runner's last line, then ends the process: the answer is out,
/// and freeing what the engine built isn't part of the time to it. Every Rust runner ends
/// here, so none pays for its destructors and none is spared them.
pub fn finish(report: &Report) -> ! {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "{}",
        serde_json::to_string(report).expect("a report is JSON")
    )
    .and_then(|()| stdout.flush())
    .expect("the report is written");
    std::process::exit(0)
}

/// Exits with `message` when a runner doesn't implement `program`.
pub fn unsupported(engine: &str, program: &Program) -> ! {
    eprintln!("{engine} doesn't implement {}", program.name);
    std::process::exit(3)
}
