//! The differential oracle: generates random Datalog programs and facts, evaluates each
//! with datafox and with Soufflé, and reports every relation where they disagree, shrunk
//! to a small failing case and saved under `oracle-failures/`.
//!
//! ```text
//! oracle [--cases 1000] [--seed 1] [--jobs 8]
//! ```
//!
//! Programs are in the language both share: joins, repeated variables, constants,
//! wildcards, recursion (mutual, when nothing is negated), stratified negation, and
//! comparisons.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(not(feature = "gpu"))]
use datafox::evaluate;
#[cfg(feature = "gpu")]
use datafox::{DatafoxEnvironment, GpuAccelerator, evaluate_in};
use datafox::{FactTuple, InMemoryStorage, Value, parse_program};
use datafox_bench::rng::Rng;

fn main() {
    let options = match Options::parse() {
        Ok(options) => options,
        Err(problem) => {
            eprintln!("{problem}\nusage: oracle [--cases 1000] [--seed 1] [--jobs 8]");
            std::process::exit(2);
        }
    };
    let failures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("oracle-failures");
    let work = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("oracle-work");
    let next = AtomicUsize::new(0);
    let tally = Mutex::new(Tally::default());
    std::thread::scope(|scope| {
        for job in 0..options.jobs {
            let (next, tally, work, failures_dir) = (&next, &tally, &work, &failures_dir);
            scope.spawn(move || {
                let dir = work.join(format!("job-{job}"));
                loop {
                    let case = next.fetch_add(1, Ordering::Relaxed);
                    if case >= options.cases {
                        break;
                    }
                    let seed = options.seed + case as u64;
                    let outcome = check(seed, &dir);
                    let mut tally = tally.lock().expect("no job panics holding the tally");
                    tally.record(seed, &outcome, failures_dir);
                    if (tally.total()) % 100 == 0 {
                        eprintln!("{}", tally.line());
                    }
                }
            });
        }
    });
    let tally = tally.into_inner().expect("no job panicked");
    eprintln!("{}", tally.line());
    if tally.different > 0 || tally.datafox_failed > 0 {
        std::process::exit(1);
    }
}

struct Options {
    cases: usize,
    seed: u64,
    jobs: usize,
}

impl Options {
    fn parse() -> Result<Self, String> {
        let mut options = Self {
            cases: 1000,
            seed: 1,
            jobs: std::thread::available_parallelism()
                .map_or(1, usize::from)
                .div_ceil(2),
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
            let number = || {
                value
                    .parse::<u64>()
                    .map_err(|_| format!("{flag}: {value:?}"))
            };
            match flag.as_str() {
                "--cases" => options.cases = number()? as usize,
                "--seed" => options.seed = number()?,
                "--jobs" => options.jobs = (number()? as usize).max(1),
                _ => return Err(format!("unknown flag {flag}")),
            }
        }
        Ok(options)
    }
}

// --- Programs -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Term {
    Var(usize),
    Const(i64),
    Wildcard,
}

#[derive(Clone, Debug)]
struct Atom {
    relation: usize,
    terms: Vec<Term>,
}

#[derive(Clone, Copy, Debug)]
enum Compare {
    Lt,
    Ne,
    Eq,
}

#[derive(Clone, Debug)]
enum Literal {
    Positive(Atom),
    Negative(Atom),
    /// `left op right`, both bound by a positive atom.
    Compare(Compare, usize, usize),
    /// `right = left + 1`: `right` bound by a positive atom as well.
    Successor(usize, usize),
}

#[derive(Clone, Debug)]
struct Rule {
    head: Atom,
    body: Vec<Literal>,
}

/// A generated case: relations `0..inputs` are read, the rest derived.
#[derive(Clone, Debug)]
struct Case {
    arities: Vec<usize>,
    inputs: usize,
    rules: Vec<Rule>,
    /// Each relation's rows in the store: every input's, and some derived relations' too,
    /// which their rules add to.
    facts: Vec<Vec<Vec<i64>>>,
}

impl Case {
    fn name(&self, relation: usize) -> String {
        if relation < self.inputs {
            format!("e{relation}")
        } else {
            format!("r{}", relation - self.inputs)
        }
    }

    fn derived(&self) -> std::ops::Range<usize> {
        self.inputs..self.arities.len()
    }

    /// Whether the store holds rows of `relation`: every input, and a derived relation
    /// with some.
    fn stored(&self, relation: usize) -> bool {
        relation < self.inputs || !self.facts[relation].is_empty()
    }
}

const DOMAIN: i64 = 6;
const VARIABLES: usize = 6;

fn generate(seed: u64) -> Case {
    let mut rng = Rng::new(seed);
    let inputs = 1 + rng.below(3) as usize;
    let derived = 1 + rng.below(4) as usize;
    let arities: Vec<usize> = (0..inputs + derived)
        .map(|_| 1 + rng.below(3) as usize)
        .collect();
    // Without negation any derived relation may read any other: mutual recursion. With
    // it, a relation reads only those defined before it, and negates only those strictly
    // before it, so every program is stratified.
    let negation = rng.one_in(2);
    let mut rules = Vec::new();
    for head in inputs..inputs + derived {
        for _ in 0..1 + rng.below(3) {
            let readable = if negation { head + 1 } else { inputs + derived };
            let shaped = rng
                .one_in(3)
                .then(|| row_rule(&mut rng, &arities, head, readable));
            match shaped.flatten() {
                Some(rule) => rules.push(rule),
                None => rules.push(rule(&mut rng, &arities, head, readable, negation)),
            }
        }
    }
    let mut facts: Vec<Vec<Vec<i64>>> = (0..inputs)
        .map(|relation| {
            (0..3 + rng.below(25))
                .map(|_| {
                    (0..arities[relation])
                        .map(|_| rng.below(DOMAIN as u64) as i64)
                        .collect()
                })
                .collect()
        })
        .collect();
    // One derived relation in three starts with rows of its own in the store.
    for &arity in &arities[inputs..] {
        let rows = if rng.one_in(3) { 1 + rng.below(5) } else { 0 };
        facts.push(
            (0..rows)
                .map(|_| {
                    (0..arity)
                        .map(|_| rng.below(DOMAIN as u64) as i64)
                        .collect()
                })
                .collect(),
        );
    }
    Case {
        arities,
        inputs,
        rules,
        facts,
    }
}

/// A rule for `head`, of two columns, in one of the shapes a points-to analysis has: its
/// head takes whole rows of its own relation, which datafox ORs as rows of bits. Its other
/// atoms read relations `0..readable` of two columns, or its own. `None` for a head of
/// another arity.
fn row_rule(rng: &mut Rng, arities: &[usize], head: usize, readable: usize) -> Option<Rule> {
    if arities[head] != 2 {
        return None;
    }
    // The head's own relation is among them: it reads itself.
    let pairs: Vec<usize> = (0..readable).filter(|&r| arities[r] == 2).collect();
    let other = |rng: &mut Rng| pairs[rng.below(pairs.len() as u64) as usize];
    let (a, b, x, y) = (Term::Var(0), Term::Var(1), Term::Var(2), Term::Var(3));
    let atom = |relation: usize, terms: [&Term; 2]| {
        Literal::Positive(Atom {
            relation,
            terms: terms.into_iter().cloned().collect(),
        })
    };
    let (terms, body) = match rng.below(5) {
        // h(A, B) :- r(A, X), h(X, B).
        0 => (
            [&a, &b],
            vec![atom(other(rng), [&a, &x]), atom(head, [&x, &b])],
        ),
        // h(A, B) :- r(A, X), h(X, Y), h(Y, B).
        1 => (
            [&a, &b],
            vec![
                atom(other(rng), [&a, &x]),
                atom(head, [&x, &y]),
                atom(head, [&y, &b]),
            ],
        ),
        // h(Y, B) :- r(A, X), h(A, Y), h(X, B).
        2 => (
            [&y, &b],
            vec![
                atom(other(rng), [&a, &x]),
                atom(head, [&a, &y]),
                atom(head, [&x, &b]),
            ],
        ),
        // h(A, B) :- h(A, X), h(X, B).
        3 => ([&a, &b], vec![atom(head, [&a, &x]), atom(head, [&x, &b])]),
        // h(c, B) :- r(d, X), h(X, B).
        _ => {
            let (c, d) = (
                Term::Const(rng.below(DOMAIN as u64) as i64),
                Term::Const(rng.below(DOMAIN as u64) as i64),
            );
            let body = vec![atom(other(rng), [&d, &x]), atom(head, [&x, &b])];
            return Some(Rule {
                head: Atom {
                    relation: head,
                    terms: vec![c, b.clone()],
                },
                body,
            });
        }
    };
    Some(Rule {
        head: Atom {
            relation: head,
            terms: terms.into_iter().cloned().collect(),
        },
        body,
    })
}

/// A rule for `head`, whose positive atoms read relations `0..readable` and whose negated
/// atoms read relations before `head`.
fn rule(rng: &mut Rng, arities: &[usize], head: usize, readable: usize, negation: bool) -> Rule {
    let mut body = Vec::new();
    let positives = 1 + rng.below(3) as usize;
    for _ in 0..positives {
        let relation = rng.below(readable as u64) as usize;
        let terms = (0..arities[relation])
            .map(|_| match rng.below(20) {
                0 | 1 => Term::Const(rng.below(DOMAIN as u64) as i64),
                2 => Term::Wildcard,
                _ => Term::Var(rng.below(VARIABLES as u64) as usize),
            })
            .collect();
        body.push(Literal::Positive(Atom { relation, terms }));
    }
    let bound: Vec<usize> = {
        let mut bound: Vec<usize> = body
            .iter()
            .flat_map(|literal| match literal {
                Literal::Positive(atom) => atom.terms.clone(),
                _ => Vec::new(),
            })
            .filter_map(|term| match term {
                Term::Var(var) => Some(var),
                _ => None,
            })
            .collect();
        bound.sort_unstable();
        bound.dedup();
        bound
    };
    let pick_bound = |rng: &mut Rng| bound[rng.below(bound.len() as u64) as usize];
    if negation && head > 0 && !bound.is_empty() && rng.one_in(2) {
        let relation = rng.below(head as u64) as usize;
        let terms = (0..arities[relation])
            .map(|_| match rng.below(10) {
                0 => Term::Const(rng.below(DOMAIN as u64) as i64),
                1 => Term::Wildcard,
                _ => Term::Var(pick_bound(rng)),
            })
            .collect();
        body.push(Literal::Negative(Atom { relation, terms }));
    }
    if !bound.is_empty() && rng.one_in(3) {
        let (left, right) = (pick_bound(rng), pick_bound(rng));
        body.push(match rng.below(4) {
            0 => Literal::Compare(Compare::Lt, left, right),
            1 => Literal::Compare(Compare::Ne, left, right),
            2 => Literal::Compare(Compare::Eq, left, right),
            _ => Literal::Successor(left, right),
        });
    }
    let terms = (0..arities[head])
        .map(|_| {
            if bound.is_empty() || rng.one_in(10) {
                Term::Const(rng.below(DOMAIN as u64) as i64)
            } else {
                Term::Var(pick_bound(rng))
            }
        })
        .collect();
    Rule {
        head: Atom {
            relation: head,
            terms,
        },
        body,
    }
}

// --- Writing a case for each engine --------------------------------------------------------

fn souffle_source(case: &Case) -> String {
    let mut out = String::new();
    for (relation, &arity) in case.arities.iter().enumerate() {
        let columns: Vec<String> = (0..arity).map(|c| format!("c{c}: number")).collect();
        let name = case.name(relation);
        let _ = writeln!(out, ".decl {name}({})", columns.join(", "));
        if case.stored(relation) {
            let _ = writeln!(out, ".input {name}");
        }
        if relation >= case.inputs {
            let _ = writeln!(out, ".output {name}");
        }
    }
    let term = |term: &Term| match term {
        Term::Var(var) => format!("v{var}"),
        Term::Const(value) => value.to_string(),
        Term::Wildcard => "_".to_owned(),
    };
    let atom = |atom: &Atom| {
        let terms: Vec<String> = atom.terms.iter().map(term).collect();
        format!("{}({})", case.name(atom.relation), terms.join(", "))
    };
    for rule in &case.rules {
        let body: Vec<String> = rule
            .body
            .iter()
            .map(|literal| match literal {
                Literal::Positive(a) => atom(a),
                Literal::Negative(a) => format!("!{}", atom(a)),
                Literal::Compare(op, l, r) => format!("v{l} {} v{r}", souffle_op(*op)),
                Literal::Successor(l, r) => format!("v{r} = v{l} + 1"),
            })
            .collect();
        let _ = writeln!(out, "{} :- {}.", atom(&rule.head), body.join(", "));
    }
    out
}

fn souffle_op(op: Compare) -> &'static str {
    match op {
        Compare::Lt => "<",
        Compare::Ne => "!=",
        Compare::Eq => "=",
    }
}

fn datafox_source(case: &Case) -> String {
    let term = |term: &Term| match term {
        Term::Var(var) => format!("V{var}"),
        Term::Const(value) => value.to_string(),
        Term::Wildcard => "_".to_owned(),
    };
    let atom = |atom: &Atom| {
        let terms: Vec<String> = atom.terms.iter().map(term).collect();
        format!("{}({})", case.name(atom.relation), terms.join(", "))
    };
    let mut out = String::new();
    for rule in &case.rules {
        let body: Vec<String> = rule
            .body
            .iter()
            .map(|literal| match literal {
                Literal::Positive(a) => atom(a),
                Literal::Negative(a) => format!("!{}", atom(a)),
                Literal::Compare(op, l, r) => format!("V{l} {} V{r}", souffle_op(*op)),
                Literal::Successor(l, r) => format!("(V{l} + 1) = V{r}"),
            })
            .collect();
        let _ = writeln!(out, "{} :- {}.", atom(&rule.head), body.join(", "));
    }
    out
}

// --- Checking a case ------------------------------------------------------------------------

/// Each derived relation's tuples, as sorted rows.
type Answers = BTreeMap<String, Vec<Vec<i64>>>;

enum Outcome {
    /// They agree: how many tuples were derived.
    Same {
        tuples: usize,
    },
    /// The engines disagree: the case, shrunk, and each relation that differs.
    Different {
        case: Case,
        relations: Vec<String>,
    },
    DatafoxFailed {
        case: Case,
        error: String,
    },
    /// Soufflé rejected the program: a generator bug, not a datafox one.
    SouffleFailed(String),
}

fn check(seed: u64, dir: &Path) -> Outcome {
    let case = generate(seed);
    match compare(&case, dir) {
        Verdict::Same { tuples } => Outcome::Same { tuples },
        Verdict::SouffleFailed(error) => Outcome::SouffleFailed(error),
        Verdict::DatafoxFailed(error) => {
            let case = shrink(case, dir, |verdict| {
                matches!(verdict, Verdict::DatafoxFailed(_))
            });
            Outcome::DatafoxFailed { case, error }
        }
        Verdict::Different(_) => {
            let case = shrink(case, dir, |verdict| {
                matches!(verdict, Verdict::Different(_))
            });
            let relations = match compare(&case, dir) {
                Verdict::Different(relations) => relations,
                _ => Vec::new(),
            };
            Outcome::Different { case, relations }
        }
    }
}

enum Verdict {
    Same { tuples: usize },
    Different(Vec<String>),
    DatafoxFailed(String),
    SouffleFailed(String),
}

fn compare(case: &Case, dir: &Path) -> Verdict {
    let souffle = match run_souffle(case, dir) {
        Ok(answers) => answers,
        Err(error) => return Verdict::SouffleFailed(error.to_string()),
    };
    let datafox = match run_datafox(case) {
        Ok(answers) => answers,
        Err(error) => return Verdict::DatafoxFailed(error),
    };
    let different: Vec<String> = case
        .derived()
        .map(|relation| case.name(relation))
        .filter(|name| souffle.get(name) != datafox.get(name))
        .collect();
    if different.is_empty() {
        Verdict::Same {
            tuples: souffle.values().map(Vec::len).sum(),
        }
    } else {
        Verdict::Different(different)
    }
}

#[cfg(feature = "gpu")]
fn oracle_environment() -> &'static DatafoxEnvironment {
    static ENV: std::sync::OnceLock<DatafoxEnvironment> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        if let Ok(mode) = std::env::var("DATAFOX_GPU")
            && !mode.is_empty()
            && mode != "0"
        {
            let mut gpu = GpuAccelerator::new().expect("GPU adapter available for oracle");
            if mode == "force" {
                gpu = gpu.with_min_work(0, 0);
            }
            return DatafoxEnvironment::builder()
                .with_gpu(std::sync::Arc::new(gpu))
                .build();
        }
        DatafoxEnvironment::new()
    })
}

fn run_datafox(case: &Case) -> Result<Answers, String> {
    let program = parse_program(&datafox_source(case)).map_err(|e| format!("parse: {e}"))?;
    let facts = (0..case.arities.len())
        .filter(|&r| case.stored(r))
        .map(|relation| {
            let tuples: Vec<FactTuple> = case.facts[relation]
                .iter()
                .map(|row| row.iter().map(|&value| Value::integer(value)).collect())
                .collect();
            (case.name(relation), tuples)
        });
    let storage = InMemoryStorage::from_facts(facts);
    #[cfg(feature = "gpu")]
    let derived = evaluate_in(oracle_environment(), &program, &storage, None)
        .map_err(|e| format!("evaluate: {e}"))?;
    #[cfg(not(feature = "gpu"))]
    let derived = evaluate(&program, &storage, None).map_err(|e| format!("evaluate: {e}"))?;
    let mut answers = Answers::new();
    for relation in case.derived() {
        let name = case.name(relation);
        let mut rows: Vec<Vec<i64>> = derived
            .tuples(&name)
            .iter()
            .map(|tuple| {
                tuple
                    .iter()
                    .map(|value| match value {
                        Value::Integer(number) => *number,
                        Value::String(_) => i64::MIN,
                    })
                    .collect()
            })
            .collect();
        rows.sort();
        rows.dedup();
        answers.insert(name, rows);
    }
    Ok(answers)
}

fn run_souffle(case: &Case, dir: &Path) -> io::Result<Answers> {
    if dir.exists() {
        fs::remove_dir_all(dir)?;
    }
    let (facts_dir, out_dir) = (dir.join("facts"), dir.join("out"));
    fs::create_dir_all(&facts_dir)?;
    fs::create_dir_all(&out_dir)?;
    write_facts(case, &facts_dir)?;
    let program = dir.join("program.dl");
    fs::write(&program, souffle_source(case))?;
    let output = Command::new("souffle")
        .arg("-w")
        .arg("-F")
        .arg(&facts_dir)
        .arg("-D")
        .arg(&out_dir)
        .arg(&program)
        .output()?;
    if !output.status.success() {
        return Err(io::Error::other(
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ));
    }
    let mut answers = Answers::new();
    for relation in case.derived() {
        let name = case.name(relation);
        let text = fs::read_to_string(out_dir.join(format!("{name}.csv"))).unwrap_or_default();
        let mut rows: Vec<Vec<i64>> = text
            .lines()
            .map(|line| {
                line.split('\t')
                    .map(|v| v.trim().parse().unwrap_or(i64::MAX))
                    .collect()
            })
            .collect();
        rows.sort();
        rows.dedup();
        answers.insert(name, rows);
    }
    Ok(answers)
}

fn write_facts(case: &Case, dir: &Path) -> io::Result<()> {
    for relation in (0..case.arities.len()).filter(|&r| case.stored(r)) {
        let rows: String = case.facts[relation]
            .iter()
            .map(|row| {
                let columns: Vec<String> = row.iter().map(i64::to_string).collect();
                columns.join("\t") + "\n"
            })
            .collect();
        fs::write(dir.join(format!("{}.facts", case.name(relation))), rows)?;
    }
    Ok(())
}

/// The smallest case found by removing rules, body literals and facts one at a time while
/// `still` holds of the verdict.
fn shrink(mut case: Case, dir: &Path, still: impl Fn(&Verdict) -> bool) -> Case {
    loop {
        let mut smaller = false;
        let mut at = 0;
        while at < case.rules.len() {
            let mut candidate = case.clone();
            candidate.rules.remove(at);
            if still(&compare(&candidate, dir)) {
                case = candidate;
                smaller = true;
            } else {
                at += 1;
            }
        }
        for rule in 0..case.rules.len() {
            let mut literal = 0;
            while literal < case.rules[rule].body.len() {
                let mut candidate = case.clone();
                candidate.rules[rule].body.remove(literal);
                // Removing a literal can unbind a variable: only keep it if both engines
                // still accept the rule, and still disagree.
                if candidate.rules[rule]
                    .body
                    .iter()
                    .any(|l| matches!(l, Literal::Positive(_)))
                    && still(&compare(&candidate, dir))
                {
                    case = candidate;
                    smaller = true;
                } else {
                    literal += 1;
                }
            }
        }
        for relation in 0..case.arities.len() {
            let mut row = 0;
            while row < case.facts[relation].len() {
                let mut candidate = case.clone();
                candidate.facts[relation].remove(row);
                if still(&compare(&candidate, dir)) {
                    case = candidate;
                    smaller = true;
                } else {
                    row += 1;
                }
            }
        }
        if !smaller {
            return case;
        }
    }
}

// --- Reporting --------------------------------------------------------------------------

#[derive(Default)]
struct Tally {
    same: usize,
    /// Cases that agree and derive something.
    nonempty: usize,
    tuples: usize,
    different: usize,
    datafox_failed: usize,
    souffle_failed: usize,
}

impl Tally {
    fn total(&self) -> usize {
        self.same + self.different + self.datafox_failed + self.souffle_failed
    }

    fn line(&self) -> String {
        format!(
            "{} cases: {} same ({} deriving something, {} tuples), {} different, {} datafox \
             failed, {} Soufflé rejected",
            self.total(),
            self.same,
            self.nonempty,
            self.tuples,
            self.different,
            self.datafox_failed,
            self.souffle_failed
        )
    }

    fn record(&mut self, seed: u64, outcome: &Outcome, failures_dir: &Path) {
        match outcome {
            Outcome::Same { tuples } => {
                self.same += 1;
                self.nonempty += usize::from(*tuples > 0);
                self.tuples += tuples;
            }
            Outcome::SouffleFailed(error) => {
                self.souffle_failed += 1;
                eprintln!(
                    "seed {seed}: Soufflé rejected the program: {}",
                    first_line(error)
                );
            }
            Outcome::DatafoxFailed { case, error } => {
                self.datafox_failed += 1;
                let saved = save(
                    failures_dir,
                    seed,
                    case,
                    &format!("datafox failed: {error}\n"),
                );
                eprintln!("seed {seed}: datafox failed: {error} ({})", saved.display());
            }
            Outcome::Different { case, relations } => {
                self.different += 1;
                let note = format!("different relations: {}\n", relations.join(", "));
                let saved = save(failures_dir, seed, case, &note);
                eprintln!(
                    "seed {seed}: DIFFERENT {} ({})",
                    relations.join(", "),
                    saved.display()
                );
                eprintln!("{}", datafox_source(case));
            }
        }
    }
}

fn first_line(text: &str) -> &str {
    text.lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("")
}

/// Saves a failing case: both programs, its facts, and what failed.
fn save(failures_dir: &Path, seed: u64, case: &Case, note: &str) -> PathBuf {
    let dir = failures_dir.join(format!("seed-{seed}"));
    let saved = (|| -> io::Result<()> {
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("program.dl"), souffle_source(case))?;
        fs::write(dir.join("program.dfx"), datafox_source(case))?;
        fs::write(dir.join("failure.txt"), note)?;
        write_facts(case, &dir)
    })();
    if let Err(error) = saved {
        eprintln!("couldn't save the case to {}: {error}", dir.display());
    }
    dir
}
