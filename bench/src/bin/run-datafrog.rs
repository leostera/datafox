//! Runs a workload's program on datafrog, as joins written by hand: the plans a Datalog
//! engine would have to find, over sorted relations. It runs the recursive graph programs.

use std::path::Path;

use datafox_bench::data;
use datafox_bench::runner::{self, Report, timed};
use datafrog::{Iteration, Relation};

fn main() {
    let args = runner::args();
    let outcome = match args.program.name {
        "tc" => tc(&args.facts, args.out.as_deref()),
        "reach" => reach(&args.facts, args.out.as_deref()).map(|(report, _)| report),
        "sg" => sg(&args.facts, args.out.as_deref()),
        "andersen" => andersen(&args.facts, args.out.as_deref()),
        "unreachable" => unreachable(&args.facts, args.out.as_deref()),
        _ => runner::unsupported("datafrog", args.program),
    };
    match outcome {
        Ok(report) => runner::finish(&report),
        Err(error) => {
            eprintln!("datafrog: {error}");
            std::process::exit(1);
        }
    }
}

type Outcome = std::io::Result<Report>;

fn output<T>(
    report: &mut Report,
    out: Option<&Path>,
    name: &str,
    tuples: &[T],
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

/// `path(x, z) :- path(x, y), edge(y, z)`, with paths keyed by where they end.
fn tc(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (edges, load_ms) = timed(|| data::read_pairs(facts, "edge"));
    let edges = edges?;
    report.load_ms = load_ms;
    let (paths, eval_ms) = timed(|| {
        let by_source: Relation<(u32, u32)> = edges.iter().copied().collect();
        let mut iteration = Iteration::new();
        let path = iteration.variable::<(u32, u32)>("path");
        path.extend(edges.iter().map(|&(x, y)| (y, x)));
        while iteration.changed() {
            path.from_join(&path, &by_source, |_, &x, &z| (z, x));
        }
        path.complete()
    });
    report.eval_ms = eval_ms;
    output(
        &mut report,
        out,
        "path",
        &paths.elements,
        |&(end, start)| format!("{start}\t{end}"),
    )?;
    Ok(report)
}

/// `reach(y) :- reach(x), edge(x, y)`: the report, and what's reached.
fn reach(facts: &Path, out: Option<&Path>) -> std::io::Result<(Report, Relation<u32>)> {
    let mut report = Report::default();
    let (loaded, load_ms) = timed(|| -> std::io::Result<_> {
        Ok((
            data::read_pairs(facts, "edge")?,
            data::read_singles(facts, "source")?,
        ))
    });
    let (edges, sources) = loaded?;
    report.load_ms = load_ms;
    let (reached, eval_ms) = timed(|| reached(&edges, &sources));
    report.eval_ms = eval_ms;
    output(&mut report, out, "reach", &reached.elements, u32::to_string)?;
    Ok((report, reached))
}

fn reached(edges: &[(u32, u32)], sources: &[u32]) -> Relation<u32> {
    let edges: Relation<(u32, u32)> = edges.iter().copied().collect();
    let mut iteration = Iteration::new();
    let reach = iteration.variable::<(u32, ())>("reach");
    reach.extend(sources.iter().map(|&x| (x, ())));
    while iteration.changed() {
        reach.from_join(&reach, &edges, |_, &(), &y| (y, ()));
    }
    reach.complete().iter().map(|&(x, ())| x).collect()
}

/// `sg(x, y) :- parent(a, x), sg(a, b), parent(b, y)`, through `sg_bx(b, x)`.
fn sg(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (parents, load_ms) = timed(|| data::read_pairs(facts, "parent"));
    let parents = parents?;
    report.load_ms = load_ms;
    let (sg, eval_ms) = timed(|| {
        let parent: Relation<(u32, u32)> = parents.iter().copied().collect();
        let siblings = Relation::from_join(&parent, &parent, |_, &x, &y| (x, y));
        let mut iteration = Iteration::new();
        let sg = iteration.variable::<(u32, u32)>("sg");
        let sg_bx = iteration.variable::<(u32, u32)>("sg_bx");
        sg.extend(siblings.iter().filter(|(x, y)| x != y).copied());
        while iteration.changed() {
            sg_bx.from_join(&sg, &parent, |_, &b, &x| (b, x));
            sg.from_join(&sg_bx, &parent, |_, &x, &y| (x, y));
        }
        sg.complete()
    });
    report.eval_ms = eval_ms;
    output(&mut report, out, "sg", &sg.elements, |&(x, y)| {
        format!("{x}\t{y}")
    })?;
    Ok(report)
}

/// Andersen's analysis, with `pointsTo` keyed by the pointer, through `loaded(r, p)` and
/// `stored(q, r)`.
fn andersen(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (loaded, load_ms) = timed(|| -> std::io::Result<_> {
        Ok((
            data::read_pairs(facts, "addressOf")?,
            data::read_pairs(facts, "assign")?,
            data::read_pairs(facts, "load")?,
            data::read_pairs(facts, "store")?,
        ))
    });
    let (address_of, assign, load, store) = loaded?;
    report.load_ms = load_ms;
    let (points_to, eval_ms) = timed(|| {
        // Keyed by the pointer they read: `assign(p, q)` as `(q, p)`, and so on.
        let assign: Relation<(u32, u32)> = assign.iter().map(|&(p, q)| (q, p)).collect();
        let load: Relation<(u32, u32)> = load.iter().map(|&(p, q)| (q, p)).collect();
        let store: Relation<(u32, u32)> = store.iter().copied().collect();
        let mut iteration = Iteration::new();
        let points_to = iteration.variable::<(u32, u32)>("pointsTo");
        let loaded = iteration.variable::<(u32, u32)>("loaded");
        let stored = iteration.variable::<(u32, u32)>("stored");
        points_to.extend(address_of.iter().copied());
        while iteration.changed() {
            // pointsTo(p, a) :- assign(p, q), pointsTo(q, a).
            points_to.from_join(&points_to, &assign, |_, &a, &p| (p, a));
            // loaded(r, p) :- load(p, q), pointsTo(q, r).
            loaded.from_join(&points_to, &load, |_, &r, &p| (r, p));
            // pointsTo(p, a) :- loaded(r, p), pointsTo(r, a).
            points_to.from_join(&loaded, &points_to, |_, &p, &a| (p, a));
            // stored(q, r) :- store(p, q), pointsTo(p, r).
            stored.from_join(&points_to, &store, |_, &r, &q| (q, r));
            // pointsTo(r, a) :- stored(q, r), pointsTo(q, a).
            points_to.from_join(&stored, &points_to, |_, &r, &a| (r, a));
        }
        points_to.complete()
    });
    report.eval_ms = eval_ms;
    output(
        &mut report,
        out,
        "pointsTo",
        &points_to.elements,
        |&(p, a)| format!("{p}\t{a}"),
    )?;
    Ok(report)
}

/// Reachability, then `unreachable(x) :- node(x), !reach(x)` as an antijoin.
fn unreachable(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (loaded, load_ms) = timed(|| -> std::io::Result<_> {
        Ok((
            data::read_singles(facts, "node")?,
            data::read_pairs(facts, "edge")?,
            data::read_singles(facts, "source")?,
        ))
    });
    let (nodes, edges, sources) = loaded?;
    report.load_ms = load_ms;
    let ((reach, unreachable), eval_ms) = timed(|| {
        let reach = reached(&edges, &sources);
        let nodes: Relation<u32> = nodes.into_iter().collect();
        // `Relation::from_antijoin` reads a relation's recent tuples, and a relation that
        // isn't a variable has none: merge the two sorted relations instead.
        let mut reached = reach.elements.iter().peekable();
        let unreachable: Relation<u32> = nodes
            .iter()
            .filter(|&&node| {
                while reached.next_if(|&&r| r < node).is_some() {}
                reached.peek() != Some(&&node)
            })
            .copied()
            .collect();
        (reach, unreachable)
    });
    report.eval_ms = eval_ms;
    output(&mut report, out, "reach", &reach.elements, u32::to_string)?;
    output(
        &mut report,
        out,
        "unreachable",
        &unreachable.elements,
        u32::to_string,
    )?;
    Ok(report)
}
