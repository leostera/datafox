//! The benchmark harness: runs each engine on each workload as a process, checks its
//! answers against the oracle's, and saves the results after every point.
//!
//! ```text
//! bench run [--workloads tc-chain,reach] [--sizes s,m] [--engines datafox,souffle]
//!           [--runs 5] [--warmup 1] [--timeout 300] [--threads 1|N|all]
//!           [--machine mac_studio] [--name NAME]
//! bench generate [--workloads tc-chain] [--sizes s]
//! bench report <results.json>... [--against LABEL]
//! bench list
//! ```

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use datafox_bench::data::{self, Manifest};
use datafox_bench::results::{
    self, Config, Git, Machine, Mismatch, Point, Results, Run, SCHEMA_VERSION, Status, Verification,
};
use datafox_bench::runner::Report;
use datafox_bench::workload::{self, Dataset, Program, WORKLOADS, Workload};
use rustc_hash::FxHashSet;

/// The engine every other engine's answers are compared with.
const ORACLE: Engine = Engine::Souffle;

/// The oracle runs on one thread, whatever the run's threads: with 16 or 20 on mac_studio,
/// Soufflé 2.5's interpreter sometimes crashes with a segmentation fault.
const ORACLE_THREADS: usize = 1;

/// Why answers weren't compared, in a run with `--oracle none`: by their sizes alone.
const NO_ORACLE: &str = "run without an oracle: compare output sizes";

/// Where the oracle writes its outputs for the point in `point_dir`: apart from the
/// engines', since Soufflé's interpreter is an engine too.
fn oracle_dir(point_dir: &Path) -> PathBuf {
    point_dir.join("oracle")
}

fn main() {
    let mut args = std::env::args().skip(1);
    let outcome = match args.next().as_deref() {
        Some("run") => Options::parse(args).and_then(run),
        Some("report") => report_args(args).and_then(|(paths, against)| report(&paths, against)),
        Some("list") => {
            list();
            Ok(())
        }
        Some("generate") => Options::parse(args).and_then(|options| generate(&options)),
        _ => Err(usage("")),
    };
    if let Err(error) = outcome {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn usage(problem: &str) -> io::Error {
    let text = "usage:\n  bench run [--workloads a,b] [--sizes s,m,l] [--engines e,f] [--runs 5] \
                [--warmup 1] [--timeout 300] [--threads 1|N|all] [--oracle souffle|none] [--machine LABEL] \
                [--name NAME]\n  bench generate \
                [--workloads a,b] [--sizes s,m,l]\n  bench report <results.json>... \
                [--against LABEL]\n  bench list";
    io::Error::new(io::ErrorKind::InvalidInput, format!("{problem}\n{text}"))
}

/// The directory of the bench crate: workloads, data and results live under it.
fn bench_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

// --- Engines ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Engine {
    Datafox,
    /// Soufflé's interpreter: reads the program when it runs.
    Souffle,
    /// Soufflé's compiler: the program compiled to C++ and to a binary first.
    SouffleCompiled,
    Ascent,
    /// Ascent's parallel evaluator, `ascent_par!`, on a rayon pool of `--threads`.
    AscentPar,
    Crepe,
    Datafrog,
    /// Nemo's `nmo`, from `$NMO` or the `PATH`: reads the program when it runs.
    Nemo,
    /// Not an engine: each workload solved by hand with the data structures its values
    /// allow, by the rounds an engine runs. How fast an engine could be.
    Ceiling,
}

const ENGINES: &[Engine] = &[
    Engine::Datafox,
    Engine::Souffle,
    Engine::SouffleCompiled,
    Engine::Ascent,
    Engine::AscentPar,
    Engine::Crepe,
    Engine::Datafrog,
    Engine::Nemo,
    Engine::Ceiling,
];

impl Engine {
    fn name(self) -> &'static str {
        match self {
            Self::Datafox => "datafox",
            Self::Souffle => "souffle",
            Self::SouffleCompiled => "souffle-compiled",
            Self::Ascent => "ascent",
            Self::AscentPar => "ascent-par",
            Self::Crepe => "crepe",
            Self::Datafrog => "datafrog",
            Self::Nemo => "nemo",
            Self::Ceiling => "ceiling",
        }
    }

    fn named(name: &str) -> Option<Self> {
        ENGINES.iter().copied().find(|engine| engine.name() == name)
    }

    /// Whether the engine has `program`: Crepe has no aggregates, and datafrog's plans are
    /// written by hand for the recursive graph programs only.
    fn runs(self, program: &Program) -> bool {
        match self {
            Self::Crepe => program.name != "degrees",
            Self::Datafrog => {
                matches!(
                    program.name,
                    "tc" | "reach" | "sg" | "andersen" | "unreachable"
                )
            }
            _ => true,
        }
    }

    /// The runner binary of an engine compiled into this crate, next to this one.
    fn runner(self) -> Option<PathBuf> {
        let name = match self {
            Self::Datafox => "run-datafox",
            Self::Ascent => "run-ascent",
            Self::AscentPar => "run-ascent-par",
            Self::Crepe => "run-crepe",
            Self::Datafrog => "run-datafrog",
            Self::Ceiling => "run-ceiling",
            Self::Souffle | Self::SouffleCompiled | Self::Nemo => return None,
        };
        let me = std::env::current_exe().expect("the harness knows where it is");
        Some(me.with_file_name(name))
    }
}

/// What it takes to run an engine on a program: Soufflé's program files, compiled or not.
struct Prepared {
    /// For Soufflé: the program writing its outputs, and the one printing their sizes.
    verify: Option<PathBuf>,
    timing: Option<PathBuf>,
    compile_ms: Option<f64>,
}

/// Prepares `engine` to run `program`, under `work`.
fn prepare(engine: Engine, program: &Program, work: &Path, threads: usize) -> io::Result<Prepared> {
    let mut prepared = Prepared {
        verify: None,
        timing: None,
        compile_ms: None,
    };
    if !matches!(engine, Engine::Souffle | Engine::SouffleCompiled) {
        return Ok(prepared);
    }
    let dir = work.join("souffle").join(program.name);
    fs::create_dir_all(&dir)?;
    let source = fs::read_to_string(source_path(program, "dl"))?;
    // Timed runs print each output's size rather than write its tuples.
    let timing_source: String = source
        .lines()
        .map(|line| match line.strip_prefix(".output ") {
            Some(relation) => format!(".printsize {relation}\n"),
            None => format!("{line}\n"),
        })
        .collect();
    let verify = dir.join("verify.dl");
    let timing = dir.join("timing.dl");
    fs::write(&verify, &source)?;
    fs::write(&timing, &timing_source)?;
    if engine == Engine::Souffle {
        prepared.verify = Some(verify);
        prepared.timing = Some(timing);
        return Ok(prepared);
    }
    if souffle_has_openmp()
        && !souffle_cxxflags()
            .iter()
            .any(|flag| flag.contains("openmp"))
    {
        return Err(io::Error::other(
            "Soufflé was built with OpenMP, but SOUFFLE_CXXFLAGS doesn't compile its C++ with it: \
             set it to the flags that do, such as `-Xpreprocessor -fopenmp -I<libomp>/include \
             -L<libomp>/lib -lomp` with Apple's compiler",
        ));
    }
    let includes = souffle_includes(work)?;
    let compile = |dl: &Path, binary: &Path| -> io::Result<f64> {
        let start = Instant::now();
        let cpp = binary.with_extension("cpp");
        // Soufflé decides which loops run in parallel as it writes the C++, and only when
        // `-j` isn't 1: written with `-j1`, the binary runs on one thread whatever its own
        // `-j` says.
        succeed(
            Command::new(souffle_binary())
                .arg(format!("-j{threads}"))
                .arg("-g")
                .arg(&cpp)
                .arg(dl),
        )?;
        // 64-bit numbers, as the interpreter has them.
        succeed(
            Command::new("c++")
                .args(["-std=c++17", "-O3", "-DRAM_DOMAIN_SIZE=64", "-I"])
                .arg(&includes)
                .arg(&cpp)
                .args(souffle_cxxflags())
                .arg("-o")
                .arg(binary),
        )?;
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    };
    let verify_binary = dir.join("verify-bin");
    let timing_binary = dir.join("timing-bin");
    compile(&verify, &verify_binary)?;
    prepared.compile_ms = Some(compile(&timing, &timing_binary)?);
    prepared.verify = Some(verify_binary);
    prepared.timing = Some(timing_binary);
    Ok(prepared)
}

/// Runs `command`, failing with its output if it fails.
fn succeed(command: &mut Command) -> io::Result<()> {
    let output = command.output()?;
    if output.status.success() {
        return Ok(());
    }
    Err(io::Error::other(format!(
        "{command:?}: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )))
}

/// A directory with Soufflé's headers to compile its C++ against: a copy, under `work`, of
/// the ones next to its binary. Homebrew's bottle has a second copy of them in
/// `include/souffle/souffle`, and a quoted include then finds both, so the copy leaves
/// that one out.
fn souffle_includes(work: &Path) -> io::Result<PathBuf> {
    let binary = match std::env::var_os("SOUFFLE") {
        Some(binary) => PathBuf::from(binary),
        None => command_line("which", &["souffle"])
            .map(PathBuf::from)
            .ok_or_else(|| io::Error::other("souffle isn't on the PATH"))?,
    };
    let binary = fs::canonicalize(binary)?;
    let installed = binary
        .parent()
        .and_then(Path::parent)
        .map(|prefix| prefix.join("include").join("souffle"))
        .filter(|dir| dir.join("CompiledSouffle.h").exists())
        .ok_or_else(|| io::Error::other("no Soufflé headers next to its binary"))?;
    // One copy for each Soufflé: a run with another one doesn't compile against these.
    let copy = work.join(format!("souffle-include-{:016x}", {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        installed.hash(&mut hasher);
        hasher.finish()
    }));
    if copy.join("souffle").join("CompiledSouffle.h").exists() {
        return Ok(copy);
    }
    copy_headers(
        &installed,
        &copy.join("souffle"),
        &installed.join("souffle"),
    )?;
    Ok(copy)
}

fn copy_headers(from: &Path, to: &Path, except: &Path) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let path = entry?.path();
        if path == except {
            continue;
        }
        let target = to.join(path.file_name().expect("a directory entry has a name"));
        if path.is_dir() {
            copy_headers(&path, &target, except)?;
        } else {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

fn source_path(program: &Program, extension: &str) -> PathBuf {
    bench_dir()
        .join("workloads")
        .join(program.name)
        .join(format!("program.{extension}"))
}

/// The command that runs `engine` on `program` over the facts in `facts`: writing its
/// outputs to `out` if given, or only their sizes.
fn command(
    engine: Engine,
    prepared: &Prepared,
    program: &Program,
    facts: &Path,
    out: Option<&Path>,
    threads: usize,
) -> Command {
    let soufflé = |binary: Option<&Path>| {
        let file = if out.is_some() {
            &prepared.verify
        } else {
            &prepared.timing
        };
        let file = file.as_deref().expect("Soufflé is prepared");
        let mut command = match binary {
            Some(_) => Command::new(file),
            None => {
                let mut command = Command::new(souffle_binary());
                command.arg(file);
                command
            }
        };
        command.arg(format!("-j{threads}")).arg("-F").arg(facts);
        if let Some(out) = out {
            command.arg("-D").arg(out);
        }
        command
    };
    match engine {
        Engine::Souffle => soufflé(None),
        Engine::SouffleCompiled => soufflé(prepared.verify.as_deref()),
        Engine::Nemo => {
            let mut command = Command::new(nemo_binary());
            command.arg("-I").arg(facts);
            match out {
                Some(out) => command.arg("-D").arg(out).arg("-o"),
                None => command.arg("-e").arg("none"),
            };
            command.arg(source_path(program, "rls"));
            command
        }
        _ => {
            let mut command = Command::new(engine.runner().expect("a runner"));
            command
                .arg("--program")
                .arg(program.name)
                .arg("--facts")
                .arg(facts)
                .env("RAYON_NUM_THREADS", threads.to_string());
            if engine == Engine::Datafox {
                command.arg("--source").arg(source_path(program, "dfx"));
            }
            if let Some(out) = out {
                command.arg("--out").arg(out);
            }
            command
        }
    }
}

fn nemo_binary() -> PathBuf {
    std::env::var_os("NMO").map_or_else(|| PathBuf::from("nmo"), PathBuf::from)
}

/// Soufflé's `souffle`, from `$SOUFFLE` or the `PATH`: the interpreter, and what writes the
/// C++ of `souffle-compiled`.
fn souffle_binary() -> PathBuf {
    std::env::var_os("SOUFFLE").map_or_else(|| PathBuf::from("souffle"), PathBuf::from)
}

/// What `souffle --version` says, if it runs.
fn souffle_version_text() -> Option<String> {
    command_line(&souffle_binary().to_string_lossy(), &["--version"])
}

/// Whether Soufflé was built with OpenMP, so that `-jN` runs it on N threads.
fn souffle_has_openmp() -> bool {
    souffle_version_text().is_some_and(|text| {
        text.lines().any(|line| {
            line.trim()
                .strip_prefix("Options enabled:")
                .is_some_and(|options| options.split_whitespace().any(|o| o == "openmp"))
        })
    })
}

/// More flags for compiling Soufflé's C++, from `$SOUFFLE_CXXFLAGS`: OpenMP's, for one.
fn souffle_cxxflags() -> Vec<String> {
    std::env::var("SOUFFLE_CXXFLAGS")
        .map(|flags| flags.split_whitespace().map(str::to_owned).collect())
        .unwrap_or_default()
}

/// The output sizes and phases an engine's run printed: a runner's [`Report`], Soufflé's
/// `.printsize` lines, or Nemo's summary (its phases, but not each output's size).
fn parse_output(engine: Engine, stdout: &str) -> Option<Report> {
    match engine {
        Engine::Nemo => {
            let phase = |name: &str| {
                stdout.lines().find_map(|line| {
                    let rest = line.trim().strip_prefix(name)?.trim();
                    rest.strip_suffix("ms")?.trim().parse::<f64>().ok()
                })
            };
            Some(Report {
                load_ms: phase("Data import:")?,
                eval_ms: phase("Reasoning:")?,
                ..Report::default()
            })
        }
        Engine::Souffle | Engine::SouffleCompiled => {
            let mut report = Report::default();
            for line in stdout.lines() {
                let (name, size) = line.split_once('\t')?;
                report
                    .sizes
                    .insert(name.to_owned(), size.trim().parse().ok()?);
            }
            Some(report)
        }
        _ => serde_json::from_str(stdout.lines().last()?).ok(),
    }
}

// --- Measuring a process ----------------------------------------------------------------

enum Exit {
    Success,
    Failed(String),
    TimedOut,
}

struct Measured {
    run: Run,
    exit: Exit,
    stdout: String,
}

/// Runs `command` to completion, or kills it after `timeout`, measuring it: wall time by
/// this process's monotonic clock, CPU time and peak memory from `wait4`.
fn measure(mut command: Command, timeout: Duration) -> io::Result<Measured> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let start = Instant::now();
    let mut child = command.spawn()?;
    let pid = libc::pid_t::try_from(child.id()).expect("a pid");
    let drain = |pipe: Option<Box<dyn Read + Send>>| {
        thread::spawn(move || {
            let mut text = String::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_string(&mut text);
            }
            text
        })
    };
    let stdout = drain(child.stdout.take().map(|pipe| Box::new(pipe) as _));
    let stderr = drain(child.stderr.take().map(|pipe| Box::new(pipe) as _));
    let (reaped, reaped_rx) = mpsc::channel::<()>();
    let watchdog = thread::spawn(move || {
        // The run is the work being bounded: kill it if it isn't reaped in time.
        let late = matches!(
            reaped_rx.recv_timeout(timeout),
            Err(RecvTimeoutError::Timeout)
        );
        if late {
            // SAFETY: `pid` is our child, not reaped yet: nothing else can have its pid.
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
        late
    });
    let mut status = 0;
    // SAFETY: a zeroed `rusage` is a valid value for `wait4` to fill in.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: `status` and `usage` are valid for writes; `pid` is our child.
        let reaped = unsafe { libc::wait4(pid, &mut status, 0, &mut usage) };
        if reaped == pid {
            break;
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    let wall = start.elapsed();
    let _ = reaped.send(());
    let timed_out = watchdog.join().expect("the watchdog doesn't panic");
    drop(child);
    let stdout = stdout.join().expect("draining doesn't panic");
    let stderr = stderr.join().expect("draining doesn't panic");
    let exit = if timed_out {
        Exit::TimedOut
    } else if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0 {
        Exit::Success
    } else {
        let tail: String = stderr.lines().rev().take(5).collect::<Vec<_>>().join(" | ");
        Exit::Failed(format!("exit status {status}: {tail}"))
    };
    let milliseconds =
        |time: libc::timeval| time.tv_sec as f64 * 1000.0 + f64::from(time.tv_usec) / 1000.0;
    // macOS reports the peak in bytes, Linux in kilobytes.
    let rss_unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    let run = Run {
        wall_ms: wall.as_secs_f64() * 1000.0,
        user_ms: milliseconds(usage.ru_utime),
        sys_ms: milliseconds(usage.ru_stime),
        max_rss_bytes: u64::try_from(usage.ru_maxrss).unwrap_or(0) * rss_unit,
        load_ms: None,
        eval_ms: None,
    };
    Ok(Measured { run, exit, stdout })
}

// --- Comparing answers ------------------------------------------------------------------

/// How the outputs `engine_dir` holds compare with the oracle's in `oracle_dir`.
fn compare(program: &Program, oracle_dir: &Path, engine_dir: &Path) -> io::Result<Verification> {
    let mut relations = Vec::new();
    for output in program.outputs {
        let oracle = tuples(&oracle_dir.join(format!("{}.csv", output.name)))?;
        let engine = tuples(&engine_dir.join(format!("{}.csv", output.name)))?;
        let samples = |from: &FxHashSet<String>, not_in: &FxHashSet<String>| {
            let mut only: Vec<&String> = from.difference(not_in).collect();
            let count = only.len() as u64;
            only.sort();
            (count, only.into_iter().take(5).cloned().collect::<Vec<_>>())
        };
        let (only_oracle, oracle_samples) = samples(&oracle, &engine);
        let (only_engine, engine_samples) = samples(&engine, &oracle);
        if only_oracle + only_engine > 0 {
            relations.push(Mismatch {
                relation: output.name.to_owned(),
                only_oracle,
                only_engine,
                oracle_samples,
                engine_samples,
            });
        }
    }
    Ok(if relations.is_empty() {
        Verification::Same
    } else {
        Verification::Different { relations }
    })
}

/// The distinct rows of an output file: none if the engine wrote none.
fn tuples(path: &Path) -> io::Result<FxHashSet<String>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(text
            .lines()
            .map(|line| line.trim_end().to_owned())
            .collect()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(FxHashSet::default()),
        Err(error) => Err(error),
    }
}

// --- Running ----------------------------------------------------------------------------

struct Options {
    workloads: Vec<&'static Workload>,
    sizes: Vec<String>,
    engines: Vec<Engine>,
    runs: usize,
    warmup: usize,
    timeout: Duration,
    /// Whether engines' answers are compared with the oracle's: without it, as for sizes too
    /// large to write out, only each output's size is kept, to compare by.
    oracle: bool,
    /// The threads each engine may use: Soufflé's `-j`, the Rust runners' rayon pool.
    threads: usize,
    machine: String,
    name: Option<String>,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> io::Result<Self> {
        let mut options = Self {
            workloads: WORKLOADS.iter().collect(),
            sizes: vec!["s".into(), "m".into(), "l".into()],
            engines: ENGINES.to_vec(),
            runs: 5,
            warmup: 1,
            timeout: Duration::from_secs(300),
            oracle: true,
            threads: 1,
            machine: "unlabeled".into(),
            name: None,
        };
        while let Some(flag) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| usage(&format!("{flag} needs a value")))?;
            let list = || value.split(',').map(str::to_owned).collect::<Vec<_>>();
            let number = || {
                value
                    .parse::<usize>()
                    .map_err(|_| usage(&format!("{flag}: {value:?}")))
            };
            match flag.as_str() {
                "--workloads" => {
                    options.workloads = list()
                        .iter()
                        .map(|name| {
                            workload::workload(name)
                                .ok_or_else(|| usage(&format!("no workload {name:?}")))
                        })
                        .collect::<io::Result<_>>()?;
                }
                "--sizes" => options.sizes = list(),
                "--engines" => {
                    options.engines = list()
                        .iter()
                        .map(|name| {
                            Engine::named(name).ok_or_else(|| usage(&format!("no engine {name:?}")))
                        })
                        .collect::<io::Result<_>>()?;
                }
                "--runs" => options.runs = number()?,
                "--warmup" => options.warmup = number()?,
                "--timeout" => options.timeout = Duration::from_secs(number()? as u64),
                "--threads" if value == "all" => {
                    options.threads = std::thread::available_parallelism().map_or(1, usize::from);
                }
                "--threads" => options.threads = number()?.max(1),
                "--oracle" if value == "none" => options.oracle = false,
                "--oracle" if value == ORACLE.name() => options.oracle = true,
                "--machine" => options.machine = value,
                "--name" => options.name = Some(value),
                _ => return Err(usage(&format!("unknown flag {flag}"))),
            }
        }
        Ok(options)
    }
}

fn run(options: Options) -> io::Result<()> {
    let data_root = bench_dir().join("data");
    let work = bench_dir().join("target").join("bench-work");
    let results_dir = bench_dir().join("results");
    fs::create_dir_all(&results_dir)?;
    let git = git();
    let mut results = Results {
        schema_version: SCHEMA_VERSION,
        generated_at: results::now_utc(),
        machine: machine(&options.machine),
        engines: engine_versions(&options.engines),
        config: Config {
            workloads: options
                .workloads
                .iter()
                .map(|w| w.name.to_owned())
                .collect(),
            sizes: options.sizes.clone(),
            engines: options
                .engines
                .iter()
                .map(|e| e.name().to_owned())
                .collect(),
            runs: options.runs,
            warmup: options.warmup,
            threads: options.threads,
            timeout_s: options.timeout.as_secs(),
            oracle: if options.oracle { ORACLE.name() } else { "none" }.to_owned(),
        },
        notes: notes(options.threads),
        git,
        points: Vec::new(),
    };
    let name = options.name.clone().unwrap_or_else(|| {
        let stamp: String = results
            .generated_at
            .chars()
            .filter(char::is_ascii_digit)
            .take(14)
            .collect();
        format!(
            "{stamp}-{}-{}",
            options.machine,
            &results.git.commit[..results.git.commit.len().min(7)]
        )
    });
    let path = results_dir.join(format!("{name}.json"));
    eprintln!("results: {}", path.display());

    let points: Vec<(&Workload, &str, &Dataset)> = options
        .workloads
        .iter()
        .flat_map(|w| {
            w.sizes
                .iter()
                .map(move |(size, dataset)| (*w, *size, dataset))
        })
        .filter(|(_, size, _)| options.sizes.iter().any(|s| s == size))
        .collect();
    let total = points.len() * options.engines.len();
    let mut done = 0;
    let mut prepared: BTreeMap<(&str, &str), Prepared> = BTreeMap::new();
    for (workload, size, dataset) in points {
        let program = workload.program;
        let (facts, manifest) = data::ensure(&data_root, dataset)?;
        let point_dir = work.join(format!("{}-{size}", workload.name));
        let oracle = if options.oracle {
            answers(
                ORACLE,
                program,
                &facts,
                &oracle_dir(&point_dir),
                &work,
                &mut prepared,
                options.timeout,
                ORACLE_THREADS,
            )?
        } else {
            Answers::Failed(NO_ORACLE.into())
        };
        for &engine in &options.engines {
            done += 1;
            let point = measure_point(
                engine,
                workload,
                size,
                dataset,
                &manifest,
                &facts,
                &point_dir,
                &oracle,
                &work,
                &mut prepared,
                &options,
            )?;
            eprintln!("[{done}/{total}] {}", describe(&point));
            results.points.push(point);
            results.save(&path)?;
        }
    }
    eprintln!("results: {}", path.display());
    Ok(())
}

/// Whether an engine wrote its answers: if it did, how many rows each output has.
enum Answers {
    Written(BTreeMap<String, u64>),
    Failed(String),
}

/// Runs `engine` once, writing its outputs to `out`.
#[allow(clippy::too_many_arguments)]
fn answers(
    engine: Engine,
    program: &'static Program,
    facts: &Path,
    out: &Path,
    work: &Path,
    prepared: &mut BTreeMap<(&'static str, &'static str), Prepared>,
    timeout: Duration,
    threads: usize,
) -> io::Result<Answers> {
    let ready = match prepared_for(engine, program, work, prepared, threads) {
        Ok(ready) => ready,
        Err(error) => return Ok(Answers::Failed(error.to_string())),
    };
    if out.exists() {
        fs::remove_dir_all(out)?;
    }
    fs::create_dir_all(out)?;
    let measured = measure(
        command(engine, ready, program, facts, Some(out), threads),
        timeout,
    )?;
    Ok(match measured.exit {
        Exit::Success => {
            let mut sizes = BTreeMap::new();
            for output in program.outputs {
                let rows = tuples(&out.join(format!("{}.csv", output.name)))?.len();
                sizes.insert(output.name.to_owned(), rows as u64);
            }
            Answers::Written(sizes)
        }
        Exit::TimedOut => Answers::Failed("timed out".into()),
        Exit::Failed(message) => Answers::Failed(message),
    })
}

/// `engine` prepared for `program`, once a run: a run has one number of threads.
fn prepared_for<'p>(
    engine: Engine,
    program: &'static Program,
    work: &Path,
    prepared: &'p mut BTreeMap<(&'static str, &'static str), Prepared>,
    threads: usize,
) -> io::Result<&'p Prepared> {
    match prepared.entry((engine.name(), program.name)) {
        std::collections::btree_map::Entry::Occupied(ready) => Ok(ready.into_mut()),
        std::collections::btree_map::Entry::Vacant(slot) => {
            Ok(slot.insert(prepare(engine, program, work, threads)?))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_point(
    engine: Engine,
    workload: &Workload,
    size: &str,
    dataset: &Dataset,
    manifest: &Manifest,
    facts: &Path,
    point_dir: &Path,
    oracle: &Answers,
    work: &Path,
    prepared: &mut BTreeMap<(&'static str, &'static str), Prepared>,
    options: &Options,
) -> io::Result<Point> {
    let program = workload.program;
    let mut point = Point {
        workload: workload.name.to_owned(),
        size: size.to_owned(),
        dataset: serde_json::to_value(dataset)?,
        input_rows: manifest.rows.clone(),
        dataset_fingerprint: manifest.fingerprint.clone(),
        engine: engine.name().to_owned(),
        status: Status::Ok,
        verification: Verification::NotChecked {
            why: "not run".into(),
        },
        sizes: BTreeMap::new(),
        compile_ms: None,
        runs: Vec::new(),
    };
    if !engine.runs(program) {
        point.status = Status::Unsupported;
        point.verification = Verification::NotChecked {
            why: "unsupported".into(),
        };
        return Ok(point);
    }

    // Its answers first: a run whose answers are wrong isn't worth timing.
    let engine_dir = point_dir.join(engine.name());
    if !options.oracle {
        point.verification = Verification::NotChecked {
            why: NO_ORACLE.into(),
        };
    } else if engine == ORACLE && options.threads == ORACLE_THREADS {
        point.verification = Verification::Oracle;
        match oracle {
            Answers::Failed(message) => {
                point.status = Status::Failed {
                    message: message.clone(),
                };
                return Ok(point);
            }
            Answers::Written(sizes) => point.sizes = sizes.clone(),
        }
    } else {
        match answers(
            engine,
            program,
            facts,
            &engine_dir,
            work,
            prepared,
            options.timeout,
            options.threads,
        )? {
            Answers::Failed(message) if message == "timed out" => {
                point.status = Status::Timeout;
                return Ok(point);
            }
            Answers::Failed(message) => {
                point.status = Status::Failed { message };
                return Ok(point);
            }
            Answers::Written(sizes) => {
                point.sizes = sizes;
                point.verification = match oracle {
                    Answers::Written(_) => compare(program, &oracle_dir(point_dir), &engine_dir)?,
                    Answers::Failed(why) => Verification::NotChecked {
                        why: format!("the oracle failed: {why}"),
                    },
                };
            }
        }
    }

    let ready = prepared_for(engine, program, work, prepared, options.threads)?;
    point.compile_ms = ready.compile_ms;
    for round in 0..options.warmup + options.runs {
        let measured = measure(
            command(engine, ready, program, facts, None, options.threads),
            options.timeout,
        )?;
        match measured.exit {
            Exit::Success => {}
            Exit::TimedOut => {
                point.status = Status::Timeout;
                return Ok(point);
            }
            Exit::Failed(message) => {
                point.status = Status::Failed { message };
                return Ok(point);
            }
        }
        let report = parse_output(engine, &measured.stdout);
        if round < options.warmup {
            continue;
        }
        let mut run = measured.run;
        if let Some(report) = report {
            if !matches!(engine, Engine::Souffle | Engine::SouffleCompiled) {
                run.load_ms = Some(report.load_ms);
                run.eval_ms = Some(report.eval_ms);
            }
            if !report.sizes.is_empty() {
                point.sizes = report.sizes;
            }
        }
        point.runs.push(run);
    }
    Ok(point)
}

fn describe(point: &Point) -> String {
    let what = format!("{} {} {}", point.workload, point.size, point.engine);
    match &point.status {
        Status::Ok => {
            let wall = median(point.runs.iter().map(|run| run.wall_ms));
            let eval = point.runs.iter().filter_map(|run| run.eval_ms);
            let eval = match median(eval) {
                Some(eval) => format!(", eval {eval:.1} ms"),
                None => String::new(),
            };
            let verdict = match &point.verification {
                Verification::Same => "same answers".to_owned(),
                Verification::Oracle => "oracle".to_owned(),
                Verification::Different { relations } => format!(
                    "DIFFERENT: {}",
                    relations
                        .iter()
                        .map(|m| format!("{} (-{} +{})", m.relation, m.only_oracle, m.only_engine))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                Verification::NotChecked { why } => format!("not checked: {why}"),
            };
            let sizes: Vec<String> = point
                .sizes
                .iter()
                .map(|(name, n)| format!("{name}={n}"))
                .collect();
            format!(
                "{what}: {:.1} ms wall{eval}, {} runs; {verdict}; {}",
                wall.unwrap_or(f64::NAN),
                point.runs.len(),
                sizes.join(" ")
            )
        }
        Status::Unsupported => format!("{what}: unsupported"),
        Status::Timeout => format!("{what}: timed out"),
        Status::Failed { message } => format!("{what}: FAILED {message}"),
    }
}

fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut values: Vec<f64> = values.collect();
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) / 2.0
    })
}

// --- Provenance -------------------------------------------------------------------------

fn notes(threads: usize) -> Vec<String> {
    vec![
        "Each run is one process: the engine reads the dataset's facts, evaluates the program, \
         and prints each output's size. Wall time is from spawning it to reaping it, by the \
         harness's monotonic clock; CPU time and peak RSS come from wait4."
            .into(),
        if threads == 1 {
            "Engines run on one thread: Soufflé with -j1, the Rust engines with their sequential \
             evaluators."
                .into()
        } else {
            format!(
                "Engines may use {threads} threads: Soufflé with -j{threads} (no more than one \
                 unless it was built with OpenMP; souffle-compiled's C++ is written with \
                 -j{threads} too), the Rust runners with a rayon pool of {threads}, which \
                 datafox's evaluator and ascent-par use."
            )
        },
        "Before a point is timed, the engine writes its outputs once, and they're compared, as \
         sets of rows, with the oracle's (Soufflé's interpreter, on one thread)."
            .into(),
        "loadMs and evalMs are the Rust runners' own clocks around reading the facts and \
         evaluating; Soufflé reports neither, so its wall time includes reading the program."
            .into(),
        "souffle-compiled's compileMs is compiling the program to a binary (souffle -o), done \
         once and not part of its runs."
            .into(),
    ]
}

fn git() -> Git {
    let repo = bench_dir()
        .parent()
        .expect("the bench crate is in the repository");
    let output = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    Git {
        commit: output(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into()),
        // Results being written don't make the tree dirty.
        dirty: output(&[
            "status",
            "--porcelain",
            "--",
            ".",
            ":(exclude)bench/results",
        ])
        .is_none_or(|status| !status.is_empty()),
    }
}

fn command_line(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn machine(label: &str) -> Machine {
    let os = command_line("sw_vers", &["-productVersion"])
        .map(|version| format!("macOS {version}"))
        .or_else(|| command_line("uname", &["-sr"]))
        .unwrap_or_else(|| std::env::consts::OS.to_owned());
    let cpu = command_line("sysctl", &["-n", "machdep.cpu.brand_string"])
        .unwrap_or_else(|| "unknown".into());
    let memory_bytes = command_line("sysctl", &["-n", "hw.memsize"])
        .and_then(|bytes| bytes.parse().ok())
        .unwrap_or(0);
    Machine {
        label: label.to_owned(),
        os,
        cpu,
        cores: thread::available_parallelism().map_or(0, usize::from),
        memory_bytes,
    }
}

fn engine_versions(engines: &[Engine]) -> BTreeMap<String, String> {
    let lock = fs::read_to_string(bench_dir().join("Cargo.lock")).unwrap_or_default();
    let locked = |name: &str| {
        let mut lines = lock.lines();
        while let Some(line) = lines.next() {
            if line == format!("name = \"{name}\"") {
                return lines
                    .next()
                    .and_then(|line| line.strip_prefix("version = "))
                    .map(|version| version.trim_matches('"').to_owned());
            }
        }
        None
    };
    let souffle = souffle_version_text()
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.trim().strip_prefix("Version: ").map(str::to_owned))
        })
        .map(|version| {
            if souffle_has_openmp() {
                format!("{version}, with OpenMP")
            } else {
                version
            }
        });
    // A Rust runner is as fast as the compiler that built it.
    let built = |version: Option<String>| {
        version.map(|version| format!("{version}, built by {}", env!("BENCH_RUSTC")))
    };
    let mut versions = BTreeMap::new();
    for &engine in engines.iter().chain([&ORACLE]) {
        let version = match engine {
            Engine::Datafox => built(Some(format!("{} (this repository)", git().commit))),
            Engine::Souffle => souffle.clone(),
            Engine::SouffleCompiled => {
                let compiler = command_line("c++", &["--version"])
                    .and_then(|text| text.lines().next().map(str::to_owned));
                let flags = souffle_cxxflags();
                let flags = if flags.is_empty() {
                    String::new()
                } else {
                    format!(", with {}", flags.join(" "))
                };
                souffle
                    .clone()
                    .map(|v| format!("{v}, {}{flags}", compiler.unwrap_or_default()))
            }
            Engine::Ascent => built(locked("ascent")),
            Engine::AscentPar => {
                built(locked("ascent").map(|version| format!("{version}, ascent_par!")))
            }
            Engine::Crepe => built(locked("crepe")),
            Engine::Datafrog => built(locked("datafrog")),
            Engine::Ceiling => built(Some(format!(
                "{} (by hand, in this repository)",
                git().commit
            ))),
            Engine::Nemo => command_line(&nemo_binary().to_string_lossy(), &["--version"]),
        };
        versions.insert(
            engine.name().to_owned(),
            version.unwrap_or_else(|| "unknown".into()),
        );
    }
    versions
}

// --- Reporting --------------------------------------------------------------------------

/// Prints the median wall time of each engine on each workload as a Markdown table, and
/// the evaluation time by the engine's own clock where it has one.
/// The results files to report, and the column the others are compared with, if given.
fn report_args(args: impl Iterator<Item = String>) -> io::Result<(Vec<PathBuf>, Option<String>)> {
    let mut paths = Vec::new();
    let mut against = None;
    let mut args = args;
    while let Some(arg) = args.next() {
        if arg == "--against" {
            against = Some(
                args.next()
                    .ok_or_else(|| usage("--against needs a column"))?,
            );
        } else {
            paths.push(PathBuf::from(arg));
        }
    }
    if paths.is_empty() {
        return Err(usage("report needs a results file"));
    }
    Ok((paths, against))
}

/// An engine's points in one results file: a column of a report.
struct Column<'r> {
    /// The engine, and the commit its file ran datafox at if another file has it too.
    label: String,
    engine: &'r str,
    results: &'r Results,
}

impl Column<'_> {
    fn point(&self, workload: &str, size: &str) -> Option<&Point> {
        self.results
            .points
            .iter()
            .find(|p| p.workload == workload && p.size == size && p.engine == self.engine)
    }

    /// The median wall time of the point, if it finished with the oracle's answers.
    fn wall_ms(&self, workload: &str, size: &str) -> Option<f64> {
        let point = self.point(workload, size)?;
        let answered = matches!(point.status, Status::Ok)
            && !matches!(point.verification, Verification::Different { .. });
        answered
            .then(|| median(point.runs.iter().map(|run| run.wall_ms)))
            .flatten()
    }
}

/// Prints Markdown tables of the results in `paths`: each file's engines are columns, and
/// an engine in more than one file is labelled by the commit each ran datafox at.
fn report(paths: &[PathBuf], against: Option<String>) -> io::Result<()> {
    let all = paths
        .iter()
        .map(|path| Results::load(path))
        .collect::<io::Result<Vec<_>>>()?;
    let commit =
        |results: &Results| results.git.commit[..results.git.commit.len().min(7)].to_owned();
    let pairs: Vec<(&str, &Results)> = all
        .iter()
        .flat_map(|results| {
            results
                .config
                .engines
                .iter()
                .map(move |engine| (engine.as_str(), results))
        })
        .collect();
    let columns: Vec<Column> = pairs
        .iter()
        .map(|&(engine, results)| {
            let repeated = pairs.iter().filter(|(other, _)| *other == engine).count() > 1;
            Column {
                label: if repeated {
                    format!("{engine}@{}", commit(results))
                } else {
                    engine.to_owned()
                },
                engine,
                results,
            }
        })
        .collect();
    let mut rows: Vec<(&str, &str)> = Vec::new();
    for point in all.iter().flat_map(|results| &results.points) {
        let key = (point.workload.as_str(), point.size.as_str());
        if !rows.contains(&key) {
            rows.push(key);
        }
    }
    let cell = |point: Option<&Point>, pick: &dyn Fn(&Run) -> Option<f64>| -> String {
        let Some(point) = point else {
            return String::new();
        };
        match &point.status {
            Status::Unsupported => "–".into(),
            Status::Timeout => "timeout".into(),
            Status::Failed { .. } => "failed".into(),
            Status::Ok => {
                let value = median(point.runs.iter().filter_map(pick));
                let wrong = matches!(point.verification, Verification::Different { .. });
                match value {
                    Some(value) => format!("{value:.1}{}", if wrong { " ✗" } else { "" }),
                    None => String::new(),
                }
            }
        }
    };
    let labels: Vec<&str> = columns.iter().map(|column| column.label.as_str()).collect();
    let mut out = String::new();
    for (path, results) in paths.iter().zip(&all) {
        let _ = writeln!(
            out,
            "{} on {} ({}), datafox {}{}; median of {} runs, ms",
            path.file_name().map_or("".into(), |n| n.to_string_lossy()),
            results.machine.label,
            results.machine.cpu,
            commit(results),
            if results.git.dirty { " (dirty)" } else { "" },
            results.config.runs,
        );
    }
    let _ = writeln!(out);
    for (title, pick) in [
        (
            "Wall time, per process",
            &(|run: &Run| Some(run.wall_ms)) as &dyn Fn(&Run) -> Option<f64>,
        ),
        ("Evaluation, by the engine's clock", &|run: &Run| {
            run.eval_ms
        }),
    ] {
        let _ = writeln!(out, "{title}\n");
        let _ = writeln!(out, "| workload | size | {} |", labels.join(" | "));
        let _ = writeln!(out, "|---|---|{}", "---:|".repeat(columns.len()));
        for &(workload, size) in &rows {
            let cells: Vec<String> = columns
                .iter()
                .map(|column| cell(column.point(workload, size), pick))
                .collect();
            let _ = writeln!(out, "| {workload} | {size} | {} |", cells.join(" | "));
        }
        let _ = writeln!(out);
    }
    // The column the others are compared with: the one asked for, or the last datafox.
    let reference = match &against {
        Some(label) => columns
            .iter()
            .position(|column| &column.label == label)
            .ok_or_else(|| {
                usage(&format!(
                    "--against {label}: no such column, of {}",
                    labels.join(", ")
                ))
            })?,
        None => match columns
            .iter()
            .rposition(|column| column.engine == "datafox")
        {
            Some(at) => at,
            None => {
                print!("{out}");
                return Ok(());
            }
        },
    };
    let others: Vec<&Column> = columns
        .iter()
        .enumerate()
        .filter(|(at, _)| *at != reference)
        .map(|(_, column)| column)
        .collect();
    let base = &columns[reference];
    let _ = writeln!(
        out,
        "{}'s wall time over each engine's: above 1, {} takes longer\n",
        base.label, base.label
    );
    let _ = writeln!(
        out,
        "| workload | size | {} |",
        others
            .iter()
            .map(|c| c.label.as_str())
            .collect::<Vec<_>>()
            .join(" | ")
    );
    let _ = writeln!(out, "|---|---|{}", "---:|".repeat(others.len()));
    let mut logs: Vec<Vec<f64>> = vec![Vec::new(); others.len()];
    for &(workload, size) in &rows {
        let ours = base.wall_ms(workload, size);
        let cells: Vec<String> = others
            .iter()
            .zip(&mut logs)
            .map(
                |(column, logs)| match (ours, column.wall_ms(workload, size)) {
                    (Some(ours), Some(theirs)) if theirs > 0.0 => {
                        logs.push((ours / theirs).ln());
                        ratio(ours / theirs)
                    }
                    _ => String::new(),
                },
            )
            .collect();
        let _ = writeln!(out, "| {workload} | {size} | {} |", cells.join(" | "));
    }
    let means: Vec<String> = logs
        .iter()
        .map(|logs| match logs.len() {
            0 => String::new(),
            n => format!(
                "{} ({n})",
                ratio((logs.iter().sum::<f64>() / n as f64).exp())
            ),
        })
        .collect();
    let _ = writeln!(out, "| geometric mean (points) | | {} |", means.join(" | "));
    print!("{out}");
    Ok(())
}

/// A ratio to two decimals, or three below a tenth, so a small one isn't printed as 0.
fn ratio(value: f64) -> String {
    if value < 0.1 {
        format!("{value:.3}")
    } else {
        format!("{value:.2}")
    }
}

/// Generates the datasets of the chosen workloads and sizes, and prints where they are.
fn generate(options: &Options) -> io::Result<()> {
    let data_root = bench_dir().join("data");
    for workload in &options.workloads {
        for (size, dataset) in workload.sizes {
            if options.sizes.iter().any(|s| s == size) {
                let (dir, manifest) = data::ensure(&data_root, dataset)?;
                let rows: Vec<String> = manifest
                    .rows
                    .iter()
                    .map(|(name, n)| format!("{name}={n}"))
                    .collect();
                println!(
                    "{} {size}: {} ({})",
                    workload.name,
                    dir.display(),
                    rows.join(" ")
                );
            }
        }
    }
    Ok(())
}

fn list() {
    println!(
        "engines: {}",
        ENGINES
            .iter()
            .map(|e| e.name())
            .collect::<Vec<_>>()
            .join(", ")
    );
    for workload in WORKLOADS {
        let sizes: Vec<String> = workload
            .sizes
            .iter()
            .map(|(size, dataset)| {
                format!(
                    "{size}={}",
                    serde_json::to_string(dataset).unwrap_or_default()
                )
            })
            .collect();
        println!(
            "{} ({}): {}",
            workload.name,
            workload.program.name,
            sizes.join(" ")
        );
    }
}
