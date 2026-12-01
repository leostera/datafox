//! The workloads' programs in Ascent, written once for both of its evaluators: `ascent!`,
//! on one thread, and `ascent_par!`, on rayon's pool of as many threads as
//! `RAYON_NUM_THREADS` says. `run-ascent` and `run-ascent-par` each expand
//! [`ascent_runner!`](crate::ascent_runner) with theirs. Symbols are numbered as they're
//! read, the way Soufflé keeps them.

/// A whole Ascent runner: its programs, compiled in by `$ascent` (`ascent` or `ascent_par`,
/// in scope where it's expanded), and a `main` that runs the one it's asked for, naming
/// itself `$engine` in what it prints.
#[macro_export]
macro_rules! ascent_runner {
    ($ascent:ident, $engine:literal) => {
        use std::path::Path;

        use ::ascent::aggregators::{count, max};
        use $crate::data::{self, Symbols};
        use $crate::runner::{self, Report, timed};

        $ascent! {
            struct Tc;
            relation edge(u32, u32);
            relation path(u32, u32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- path(x, y), edge(y, z);
        }

        $ascent! {
            struct Reach;
            relation edge(u32, u32);
            relation source(u32);
            relation reach(u32);
            reach(x) <-- source(x);
            reach(y) <-- reach(x), edge(x, y);
        }

        $ascent! {
            struct Sg;
            relation parent(u32, u32);
            relation sg(u32, u32);
            sg(x, y) <-- parent(p, x), parent(p, y), if x != y;
            sg(x, y) <-- parent(a, x), sg(a, b), parent(b, y);
        }

        $ascent! {
            struct Andersen;
            relation address_of(u32, u32);
            relation assign(u32, u32);
            relation load(u32, u32);
            relation store(u32, u32);
            relation points_to(u32, u32);
            points_to(p, a) <-- address_of(p, a);
            points_to(p, a) <-- assign(p, q), points_to(q, a);
            points_to(p, a) <-- load(p, q), points_to(q, r), points_to(r, a);
            points_to(r, a) <-- store(p, q), points_to(p, r), points_to(q, a);
        }

        $ascent! {
            struct Unreachable;
            relation node(u32);
            relation edge(u32, u32);
            relation source(u32);
            relation reach(u32);
            relation unreachable(u32);
            reach(x) <-- source(x);
            reach(y) <-- reach(x), edge(x, y);
            unreachable(x) <-- node(x), !reach(x);
        }

        $ascent! {
            struct Degrees;
            relation edge(u32, u32);
            relation outdeg(u32, usize);
            relation maxout(usize);
            outdeg(x, n) <-- edge(x, _), agg n = count() in edge(x, _);
            maxout(m) <-- agg m = max(n) in outdeg(_, n);
        }

        $ascent! {
            struct Code;
            relation defined(u32, u32);
            relation uses(u32, u32);
            relation name(u32, &'static str);
            relation used(u32);
            relation unused(u32, u32);
            relation test_name(u32);
            relation cross_file(u32, u32, u32);
            used(s) <-- uses(_, s);
            unused(s, f) <-- defined(s, f), !used(s);
            test_name(s) <-- name(s, t), if t.starts_with("test_");
            cross_file(s, f, g) <-- uses(g, s), defined(s, f), if f != g;
        }

        fn main() {
            let args = runner::args();
            let outcome = match args.program.name {
                "tc" => tc(&args.facts, args.out.as_deref()),
                "reach" => reach(&args.facts, args.out.as_deref()),
                "sg" => sg(&args.facts, args.out.as_deref()),
                "andersen" => andersen(&args.facts, args.out.as_deref()),
                "unreachable" => unreachable(&args.facts, args.out.as_deref()),
                "degrees" => degrees(&args.facts, args.out.as_deref()),
                "code" => code(&args.facts, args.out.as_deref()),
                _ => runner::unsupported($engine, args.program),
            };
            match outcome {
                Ok(report) => runner::finish(&report),
                Err(error) => {
                    eprintln!("{}: {error}", $engine);
                    std::process::exit(1);
                }
            }
        }

        type Outcome = std::io::Result<Report>;

        /// The output relation `name`, of `len` tuples: its size in the report and, if `out` is
        /// given, its rows written there. `ascent!` keeps a relation as a `Vec`, and
        /// `ascent_par!` as a `boxcar::Vec`: both have a `len` and an `iter`.
        fn output<'a, T: 'a>(
            report: &mut Report,
            out: Option<&Path>,
            name: &str,
            (len, tuples): (usize, impl Iterator<Item = &'a T>),
            row: impl Fn(&T) -> String,
        ) -> std::io::Result<()> {
            report.sizes.insert(name.to_owned(), len as u64);
            if let Some(out) = out {
                let (written, write_ms) = timed(|| data::write_rows(out, name, tuples.map(&row)));
                written?;
                report.write_ms += write_ms;
            }
            Ok(())
        }

        fn pair(&(a, b): &(u32, u32)) -> String {
            format!("{a}\t{b}")
        }

        fn single(&(a,): &(u32,)) -> String {
            a.to_string()
        }

        fn tc(facts: &Path, out: Option<&Path>) -> Outcome {
            let mut report = Report::default();
            let mut program = Tc::default();
            let (edges, load_ms) = timed(|| data::read_pairs(facts, "edge"));
            program.edge = edges?.into_iter().collect();
            report.load_ms = load_ms;
            report.eval_ms = timed(|| program.run()).1;
            output(
                &mut report,
                out,
                "path",
                (program.path.len(), program.path.iter()),
                pair,
            )?;
            Ok(report)
        }

        fn reach(facts: &Path, out: Option<&Path>) -> Outcome {
            let mut report = Report::default();
            let mut program = Reach::default();
            let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
                program.edge = data::read_pairs(facts, "edge")?.into_iter().collect();
                program.source = data::read_singles(facts, "source")?
                    .into_iter()
                    .map(|x| (x,))
                    .collect();
                Ok(())
            });
            loaded?;
            report.load_ms = load_ms;
            report.eval_ms = timed(|| program.run()).1;
            output(
                &mut report,
                out,
                "reach",
                (program.reach.len(), program.reach.iter()),
                single,
            )?;
            Ok(report)
        }

        fn sg(facts: &Path, out: Option<&Path>) -> Outcome {
            let mut report = Report::default();
            let mut program = Sg::default();
            let (parents, load_ms) = timed(|| data::read_pairs(facts, "parent"));
            program.parent = parents?.into_iter().collect();
            report.load_ms = load_ms;
            report.eval_ms = timed(|| program.run()).1;
            output(
                &mut report,
                out,
                "sg",
                (program.sg.len(), program.sg.iter()),
                pair,
            )?;
            Ok(report)
        }

        fn andersen(facts: &Path, out: Option<&Path>) -> Outcome {
            let mut report = Report::default();
            let mut program = Andersen::default();
            let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
                program.address_of = data::read_pairs(facts, "addressOf")?.into_iter().collect();
                program.assign = data::read_pairs(facts, "assign")?.into_iter().collect();
                program.load = data::read_pairs(facts, "load")?.into_iter().collect();
                program.store = data::read_pairs(facts, "store")?.into_iter().collect();
                Ok(())
            });
            loaded?;
            report.load_ms = load_ms;
            report.eval_ms = timed(|| program.run()).1;
            output(
                &mut report,
                out,
                "pointsTo",
                (program.points_to.len(), program.points_to.iter()),
                pair,
            )?;
            Ok(report)
        }

        fn unreachable(facts: &Path, out: Option<&Path>) -> Outcome {
            let mut report = Report::default();
            let mut program = Unreachable::default();
            let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
                program.node = data::read_singles(facts, "node")?
                    .into_iter()
                    .map(|x| (x,))
                    .collect();
                program.edge = data::read_pairs(facts, "edge")?.into_iter().collect();
                program.source = data::read_singles(facts, "source")?
                    .into_iter()
                    .map(|x| (x,))
                    .collect();
                Ok(())
            });
            loaded?;
            report.load_ms = load_ms;
            report.eval_ms = timed(|| program.run()).1;
            output(
                &mut report,
                out,
                "reach",
                (program.reach.len(), program.reach.iter()),
                single,
            )?;
            output(
                &mut report,
                out,
                "unreachable",
                (program.unreachable.len(), program.unreachable.iter()),
                single,
            )?;
            Ok(report)
        }

        fn degrees(facts: &Path, out: Option<&Path>) -> Outcome {
            let mut report = Report::default();
            let mut program = Degrees::default();
            let (edges, load_ms) = timed(|| data::read_pairs(facts, "edge"));
            program.edge = edges?.into_iter().collect();
            report.load_ms = load_ms;
            report.eval_ms = timed(|| program.run()).1;
            output(
                &mut report,
                out,
                "outdeg",
                (program.outdeg.len(), program.outdeg.iter()),
                |&(x, n)| format!("{x}\t{n}"),
            )?;
            output(
                &mut report,
                out,
                "maxout",
                (program.maxout.len(), program.maxout.iter()),
                |&(m,)| m.to_string(),
            )?;
            Ok(report)
        }

        fn code(facts: &Path, out: Option<&Path>) -> Outcome {
            let mut report = Report::default();
            let mut program = Code::default();
            let mut symbols = Symbols::default();
            let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
                program.defined = symbols.read_pairs(facts, "defined")?.into_iter().collect();
                program.uses = symbols.read_pairs(facts, "uses")?.into_iter().collect();
                // The `starts_with` test reads a name's text, so names keep theirs.
                let names: &'static str =
                    Box::leak(data::read_rows(facts, "name")?.into_boxed_str());
                program.name = names
                    .lines()
                    .filter_map(|line| line.split_once('\t'))
                    .map(|(symbol, text)| (symbols.number(symbol), text))
                    .collect();
                Ok(())
            });
            loaded?;
            report.load_ms = load_ms;
            report.eval_ms = timed(|| program.run()).1;
            let name = |number: &u32| symbols.name(*number).to_owned();
            output(
                &mut report,
                out,
                "unused",
                (program.unused.len(), program.unused.iter()),
                |(s, f)| format!("{}\t{}", name(s), name(f)),
            )?;
            output(
                &mut report,
                out,
                "testName",
                (program.test_name.len(), program.test_name.iter()),
                |(s,)| name(s),
            )?;
            output(
                &mut report,
                out,
                "crossFile",
                (program.cross_file.len(), program.cross_file.iter()),
                |(s, f, g)| format!("{}\t{}\t{}", name(s), name(f), name(g)),
            )?;
            Ok(report)
        }
    };
}
