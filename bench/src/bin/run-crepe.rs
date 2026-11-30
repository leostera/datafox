//! Runs a workload's program on Crepe, compiled in with `crepe!`. Crepe has no aggregates,
//! so it doesn't run `degrees`. Symbols are numbered as they're read.

#![allow(clippy::all)] // `crepe!` expands to code clippy has opinions about.

use std::collections::HashSet;
use std::hash::Hash;
use std::path::Path;

use datafox_bench::data::{self, Symbols};
use datafox_bench::runner::{self, Report, timed};

mod tc {
    crepe::crepe! {
        @input
        pub struct Edge(pub u32, pub u32);
        @output
        pub struct Path(pub u32, pub u32);
        Path(x, y) <- Edge(x, y);
        Path(x, z) <- Path(x, y), Edge(y, z);
    }
}

mod reach {
    crepe::crepe! {
        @input
        pub struct Edge(pub u32, pub u32);
        @input
        pub struct Source(pub u32);
        @output
        pub struct Reach(pub u32);
        Reach(x) <- Source(x);
        Reach(y) <- Reach(x), Edge(x, y);
    }
}

mod sg {
    crepe::crepe! {
        @input
        pub struct Parent(pub u32, pub u32);
        @output
        pub struct Sg(pub u32, pub u32);
        Sg(x, y) <- Parent(p, x), Parent(p, y), (x != y);
        Sg(x, y) <- Parent(a, x), Sg(a, b), Parent(b, y);
    }
}

mod andersen {
    crepe::crepe! {
        @input
        pub struct AddressOf(pub u32, pub u32);
        @input
        pub struct Assign(pub u32, pub u32);
        @input
        pub struct Load(pub u32, pub u32);
        @input
        pub struct Store(pub u32, pub u32);
        @output
        pub struct PointsTo(pub u32, pub u32);
        PointsTo(p, a) <- AddressOf(p, a);
        PointsTo(p, a) <- Assign(p, q), PointsTo(q, a);
        PointsTo(p, a) <- Load(p, q), PointsTo(q, r), PointsTo(r, a);
        PointsTo(r, a) <- Store(p, q), PointsTo(p, r), PointsTo(q, a);
    }
}

mod unreachable {
    crepe::crepe! {
        @input
        pub struct Node(pub u32);
        @input
        pub struct Edge(pub u32, pub u32);
        @input
        pub struct Source(pub u32);
        @output
        pub struct Reach(pub u32);
        @output
        pub struct Unreachable(pub u32);
        Reach(x) <- Source(x);
        Reach(y) <- Reach(x), Edge(x, y);
        Unreachable(x) <- Node(x), !Reach(x);
    }
}

mod code {
    crepe::crepe! {
        @input
        pub struct Defined(pub u32, pub u32);
        @input
        pub struct Uses(pub u32, pub u32);
        @input
        pub struct Name(pub u32, pub &'static str);
        struct Used(u32);
        @output
        pub struct Unused(pub u32, pub u32);
        @output
        pub struct TestName(pub u32);
        @output
        pub struct CrossFile(pub u32, pub u32, pub u32);
        Used(s) <- Uses(_, s);
        Unused(s, f) <- Defined(s, f), !Used(s);
        TestName(s) <- Name(s, t), (t.starts_with("test_"));
        CrossFile(s, f, g) <- Uses(g, s), Defined(s, f), (f != g);
    }
}

fn main() {
    let args = runner::args();
    let outcome = match args.program.name {
        "tc" => run_tc(&args.facts, args.out.as_deref()),
        "reach" => run_reach(&args.facts, args.out.as_deref()),
        "sg" => run_sg(&args.facts, args.out.as_deref()),
        "andersen" => run_andersen(&args.facts, args.out.as_deref()),
        "unreachable" => run_unreachable(&args.facts, args.out.as_deref()),
        "code" => run_code(&args.facts, args.out.as_deref()),
        _ => runner::unsupported("crepe", args.program),
    };
    match outcome {
        Ok(report) => runner::finish(&report),
        Err(error) => {
            eprintln!("crepe: {error}");
            std::process::exit(1);
        }
    }
}

type Outcome = std::io::Result<Report>;

fn output<T: Eq + Hash>(
    report: &mut Report,
    out: Option<&Path>,
    name: &str,
    tuples: &HashSet<T>,
    row: impl Fn(&T) -> String,
) -> std::io::Result<()> {
    report.sizes.insert(name.to_owned(), tuples.len() as u64);
    if let Some(out) = out {
        let (written, write_ms) = timed(|| data::write_rows(out, name, tuples.iter().map(&row)));
        written?;
        report.write_ms += write_ms;
    }
    Ok(())
}

fn run_tc(facts: &Path, out: Option<&Path>) -> Outcome {
    use tc::{Crepe, Edge};
    let mut report = Report::default();
    let mut runtime = Crepe::new();
    let (edges, load_ms) = timed(|| data::read_pairs(facts, "edge"));
    runtime.extend(edges?.into_iter().map(|(x, y)| Edge(x, y)));
    report.load_ms = load_ms;
    let ((paths,), eval_ms) = timed(|| runtime.run());
    report.eval_ms = eval_ms;
    output(&mut report, out, "path", &paths, |p| {
        format!("{}\t{}", p.0, p.1)
    })?;
    Ok(report)
}

fn run_reach(facts: &Path, out: Option<&Path>) -> Outcome {
    use reach::{Crepe, Edge, Source};
    let mut report = Report::default();
    let mut runtime = Crepe::new();
    let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
        runtime.extend(
            data::read_pairs(facts, "edge")?
                .into_iter()
                .map(|(x, y)| Edge(x, y)),
        );
        runtime.extend(data::read_singles(facts, "source")?.into_iter().map(Source));
        Ok(())
    });
    loaded?;
    report.load_ms = load_ms;
    let ((reach,), eval_ms) = timed(|| runtime.run());
    report.eval_ms = eval_ms;
    output(&mut report, out, "reach", &reach, |r| r.0.to_string())?;
    Ok(report)
}

fn run_sg(facts: &Path, out: Option<&Path>) -> Outcome {
    use sg::{Crepe, Parent};
    let mut report = Report::default();
    let mut runtime = Crepe::new();
    let (parents, load_ms) = timed(|| data::read_pairs(facts, "parent"));
    runtime.extend(parents?.into_iter().map(|(p, c)| Parent(p, c)));
    report.load_ms = load_ms;
    let ((sg,), eval_ms) = timed(|| runtime.run());
    report.eval_ms = eval_ms;
    output(&mut report, out, "sg", &sg, |s| format!("{}\t{}", s.0, s.1))?;
    Ok(report)
}

fn run_andersen(facts: &Path, out: Option<&Path>) -> Outcome {
    use andersen::{AddressOf, Assign, Crepe, Load, Store};
    let mut report = Report::default();
    let mut runtime = Crepe::new();
    let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
        runtime.extend(
            data::read_pairs(facts, "addressOf")?
                .into_iter()
                .map(|(a, b)| AddressOf(a, b)),
        );
        runtime.extend(
            data::read_pairs(facts, "assign")?
                .into_iter()
                .map(|(a, b)| Assign(a, b)),
        );
        runtime.extend(
            data::read_pairs(facts, "load")?
                .into_iter()
                .map(|(a, b)| Load(a, b)),
        );
        runtime.extend(
            data::read_pairs(facts, "store")?
                .into_iter()
                .map(|(a, b)| Store(a, b)),
        );
        Ok(())
    });
    loaded?;
    report.load_ms = load_ms;
    let ((points_to,), eval_ms) = timed(|| runtime.run());
    report.eval_ms = eval_ms;
    output(&mut report, out, "pointsTo", &points_to, |p| {
        format!("{}\t{}", p.0, p.1)
    })?;
    Ok(report)
}

fn run_unreachable(facts: &Path, out: Option<&Path>) -> Outcome {
    use unreachable::{Crepe, Edge, Node, Source};
    let mut report = Report::default();
    let mut runtime = Crepe::new();
    let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
        runtime.extend(data::read_singles(facts, "node")?.into_iter().map(Node));
        runtime.extend(
            data::read_pairs(facts, "edge")?
                .into_iter()
                .map(|(x, y)| Edge(x, y)),
        );
        runtime.extend(data::read_singles(facts, "source")?.into_iter().map(Source));
        Ok(())
    });
    loaded?;
    report.load_ms = load_ms;
    let ((reach, unreachable), eval_ms) = timed(|| runtime.run());
    report.eval_ms = eval_ms;
    output(&mut report, out, "reach", &reach, |r| r.0.to_string())?;
    output(&mut report, out, "unreachable", &unreachable, |u| {
        u.0.to_string()
    })?;
    Ok(report)
}

fn run_code(facts: &Path, out: Option<&Path>) -> Outcome {
    use code::{Crepe, Defined, Name, Uses};
    let mut report = Report::default();
    let mut runtime = Crepe::new();
    let mut symbols = Symbols::default();
    let (loaded, load_ms) = timed(|| -> std::io::Result<()> {
        let defined = symbols.read_pairs(facts, "defined")?;
        runtime.extend(defined.into_iter().map(|(s, f)| Defined(s, f)));
        let uses = symbols.read_pairs(facts, "uses")?;
        runtime.extend(uses.into_iter().map(|(f, s)| Uses(f, s)));
        // The `starts_with` test reads a name's text, so names keep theirs.
        let names: &'static str = Box::leak(data::read_rows(facts, "name")?.into_boxed_str());
        let names: Vec<Name> = names
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .map(|(symbol, text)| Name(symbols.number(symbol), text))
            .collect();
        runtime.extend(names);
        Ok(())
    });
    loaded?;
    report.load_ms = load_ms;
    let ((unused, test_names, cross_file), eval_ms) = timed(|| runtime.run());
    report.eval_ms = eval_ms;
    let name = |number: u32| symbols.name(number).to_owned();
    output(&mut report, out, "unused", &unused, |u| {
        format!("{}\t{}", name(u.0), name(u.1))
    })?;
    output(&mut report, out, "testName", &test_names, |t| name(t.0))?;
    output(&mut report, out, "crossFile", &cross_file, |c| {
        format!("{}\t{}\t{}", name(c.0), name(c.1), name(c.2))
    })?;
    Ok(report)
}
