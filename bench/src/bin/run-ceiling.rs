//! The ceiling: each workload solved by hand with the data structures its values allow,
//! by the rounds a Datalog engine runs. It isn't an engine; it is how fast one could be.
//!
//! Every value is a dense number, so a set of them is a bitset and a binary relation over
//! a small domain is a bitset per first column. Joins read a relation's pairs grouped by
//! a column, in one array (CSR). Each round reads only the last round's new facts, as
//! semi-naive evaluation does. Inputs are sets, as the generator writes them, so outputs
//! are too without removing duplicates.

use std::path::Path;

use datafox_bench::data::{self, Symbols};
use datafox_bench::runner::{self, Report, timed};
use rustc_hash::FxHashSet;

fn main() {
    let args = runner::args();
    let out = args.out.as_deref();
    let outcome = match args.program.name {
        "tc" => tc(&args.facts, out),
        "reach" => reach(&args.facts, out),
        "sg" => sg(&args.facts, out),
        "andersen" => andersen(&args.facts, out),
        "unreachable" => unreachable(&args.facts, out),
        "degrees" => degrees(&args.facts, out),
        "code" => code(&args.facts, out),
        _ => runner::unsupported("ceiling", args.program),
    };
    match outcome {
        Ok(report) => runner::finish(&report),
        Err(error) => {
            eprintln!("ceiling: {error}");
            std::process::exit(1);
        }
    }
}

type Outcome = std::io::Result<Report>;

fn output<T>(
    report: &mut Report,
    out: Option<&Path>,
    name: &str,
    tuples: impl ExactSizeIterator<Item = T>,
    row: impl Fn(T) -> String,
) -> std::io::Result<()> {
    report.sizes.insert(name.to_owned(), tuples.len() as u64);
    if let Some(out) = out {
        let (written, write_ms) = timed(|| data::write_rows(out, name, tuples.map(&row)));
        written?;
        report.write_ms += write_ms;
    }
    Ok(())
}

/// Pairs grouped by their first column: the second columns of those whose first is `x`
/// are `targets[starts[x]..starts[x + 1]]`, in the order the pairs came.
struct Grouped {
    starts: Vec<u32>,
    targets: Vec<u32>,
}

impl Grouped {
    /// `pairs`, whose first columns are below `keys`.
    fn new(keys: usize, pairs: impl Iterator<Item = (u32, u32)> + Clone) -> Self {
        let mut starts = vec![0u32; keys + 1];
        for (x, _) in pairs.clone() {
            starts[x as usize + 1] += 1;
        }
        for key in 0..keys {
            starts[key + 1] += starts[key];
        }
        let mut next = starts[..keys].to_vec();
        let mut targets = vec![0u32; starts[keys] as usize];
        for (x, y) in pairs {
            let at = &mut next[x as usize];
            targets[*at as usize] = y;
            *at += 1;
        }
        Self { starts, targets }
    }

    fn of(&self, key: u32) -> &[u32] {
        let key = key as usize;
        &self.targets[self.starts[key] as usize..self.starts[key + 1] as usize]
    }
}

/// A set of numbers below a bound, a bit each.
struct Bits(Vec<u64>);

impl Bits {
    fn new(bound: usize) -> Self {
        Self(vec![0; bound.div_ceil(64)])
    }

    /// Adds `value`: whether it wasn't in.
    #[inline]
    fn insert(&mut self, value: u32) -> bool {
        let word = &mut self.0[value as usize / 64];
        let bit = 1u64 << (value % 64);
        let new = *word & bit == 0;
        *word |= bit;
        new
    }

    #[inline]
    fn contains(&self, value: u32) -> bool {
        self.0[value as usize / 64] & (1u64 << (value % 64)) != 0
    }
}

/// A binary relation as a row of bits per first column: row `r` is the words
/// `bits[r * words..][..words]`.
struct Rows {
    words: usize,
    bits: Vec<u64>,
}

impl Rows {
    fn new(rows: usize, columns: usize) -> Self {
        let words = columns.div_ceil(64);
        Self {
            words,
            bits: vec![0; rows * words],
        }
    }

    /// Adds `(row, column)`: whether it wasn't in.
    #[inline]
    fn insert(&mut self, row: u32, column: u32) -> bool {
        let word = &mut self.bits[row as usize * self.words + column as usize / 64];
        let bit = 1u64 << (column % 64);
        let new = *word & bit == 0;
        *word |= bit;
        new
    }

    fn row(&self, row: u32) -> &[u64] {
        &self.bits[row as usize * self.words..][..self.words]
    }

    fn row_mut(&mut self, row: u32) -> &mut [u64] {
        &mut self.bits[row as usize * self.words..][..self.words]
    }

    fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Each `(row, column)` in it, by row.
    fn pairs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        let words = self.words.max(1);
        self.bits.iter().enumerate().flat_map(move |(at, &word)| {
            let row = (at / words) as u32;
            let base = (at % words * 64) as u32;
            ones(word).map(move |bit| (row, base + bit))
        })
    }
}

/// The positions of the bits set in `word`.
fn ones(mut word: u64) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        (word != 0).then(|| {
            let bit = word.trailing_zeros();
            word &= word - 1;
            bit
        })
    })
}

/// One past the largest number in `values`.
fn bound(values: impl Iterator<Item = u32>) -> usize {
    values.max().map_or(0, |max| max as usize + 1)
}

/// `path(x, z) :- path(x, y), edge(y, z)`, with `path` a bitset per `x`.
fn tc(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (edges, load_ms) = timed(|| data::read_pairs(facts, "edge"));
    let edges = edges?;
    report.load_ms = load_ms;
    let (path, eval_ms) = timed(|| {
        let nodes = bound(edges.iter().flat_map(|&(x, y)| [x, y]));
        let successors = Grouped::new(nodes, edges.iter().copied());
        let mut path = Rows::new(nodes, nodes);
        let mut delta: Vec<(u32, u32)> = edges
            .iter()
            .copied()
            .filter(|&(x, y)| path.insert(x, y))
            .collect();
        let mut next = Vec::new();
        while !delta.is_empty() {
            for &(x, y) in &delta {
                for &z in successors.of(y) {
                    if path.insert(x, z) {
                        next.push((x, z));
                    }
                }
            }
            std::mem::swap(&mut delta, &mut next);
            next.clear();
        }
        path
    });
    report.eval_ms = eval_ms;
    report.sizes.insert("path".into(), path.count() as u64);
    if out.is_some() {
        let pairs: Vec<(u32, u32)> = path.pairs().collect();
        output(&mut report, out, "path", pairs.into_iter(), |(x, y)| {
            format!("{x}\t{y}")
        })?;
    }
    Ok(report)
}

/// What `sources` reach by `edges`, a round at a time, in the order reached.
fn reached(edges: &[(u32, u32)], sources: &[u32], nodes: usize) -> (Vec<u32>, Bits) {
    let successors = Grouped::new(nodes, edges.iter().copied());
    let mut seen = Bits::new(nodes);
    let mut delta: Vec<u32> = sources
        .iter()
        .copied()
        .filter(|&x| seen.insert(x))
        .collect();
    let mut reached = delta.clone();
    let mut next = Vec::new();
    while !delta.is_empty() {
        for &x in &delta {
            for &y in successors.of(x) {
                if seen.insert(y) {
                    next.push(y);
                }
            }
        }
        reached.extend_from_slice(&next);
        std::mem::swap(&mut delta, &mut next);
        next.clear();
    }
    (reached, seen)
}

/// `reach(y) :- reach(x), edge(x, y)`, with `reach` a bitset.
fn reach(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (loaded, load_ms) = timed(|| -> std::io::Result<_> {
        Ok((
            data::read_pairs(facts, "edge")?,
            data::read_singles(facts, "source")?,
        ))
    });
    let (edges, sources) = loaded?;
    report.load_ms = load_ms;
    let ((reach, _), eval_ms) = timed(|| {
        let nodes = bound(
            edges
                .iter()
                .flat_map(|&(x, y)| [x, y])
                .chain(sources.iter().copied()),
        );
        reached(&edges, &sources, nodes)
    });
    report.eval_ms = eval_ms;
    output(&mut report, out, "reach", reach.iter(), u32::to_string)?;
    Ok(report)
}

/// Reachability, then `unreachable(x) :- node(x), !reach(x)` against its bitset.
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
        let bound = bound(
            edges
                .iter()
                .flat_map(|&(x, y)| [x, y])
                .chain(sources.iter().copied())
                .chain(nodes.iter().copied()),
        );
        let (reach, seen) = reached(&edges, &sources, bound);
        let unreachable: Vec<u32> = nodes
            .iter()
            .copied()
            .filter(|&x| !seen.contains(x))
            .collect();
        (reach, unreachable)
    });
    report.eval_ms = eval_ms;
    output(&mut report, out, "reach", reach.iter(), u32::to_string)?;
    output(
        &mut report,
        out,
        "unreachable",
        unreachable.iter(),
        u32::to_string,
    )?;
    Ok(report)
}

/// Same generation, with `sg` a bitset per `x`: `sg(x, y) :- parent(a, x), sg(a, b),
/// parent(b, y)` reads the children of each new pair's two sides.
fn sg(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (parents, load_ms) = timed(|| data::read_pairs(facts, "parent"));
    let parents = parents?;
    report.load_ms = load_ms;
    let (sg, eval_ms) = timed(|| {
        let nodes = bound(parents.iter().flat_map(|&(p, c)| [p, c]));
        let children = Grouped::new(nodes, parents.iter().copied());
        let mut sg = Rows::new(nodes, nodes);
        let mut delta = Vec::new();
        for parent in 0..nodes as u32 {
            let siblings = children.of(parent);
            for &x in siblings {
                for &y in siblings {
                    if x != y && sg.insert(x, y) {
                        delta.push((x, y));
                    }
                }
            }
        }
        let mut next = Vec::new();
        while !delta.is_empty() {
            for &(a, b) in &delta {
                for &x in children.of(a) {
                    for &y in children.of(b) {
                        if sg.insert(x, y) {
                            next.push((x, y));
                        }
                    }
                }
            }
            std::mem::swap(&mut delta, &mut next);
            next.clear();
        }
        sg
    });
    report.eval_ms = eval_ms;
    report.sizes.insert("sg".into(), sg.count() as u64);
    if out.is_some() {
        let pairs: Vec<(u32, u32)> = sg.pairs().collect();
        output(&mut report, out, "sg", pairs.into_iter(), |(x, y)| {
            format!("{x}\t{y}")
        })?;
    }
    Ok(report)
}

/// Andersen's analysis with `pointsTo` a bitset per pointer over the objects whose address
/// is taken, through `loaded(r, p) :- load(p, q), pointsTo(q, r)` and `stored(q, r) :-
/// store(p, q), pointsTo(p, r)` as flows: a flow from `s` to `t` says pointsTo(t) holds
/// all of pointsTo(s), as `assign(t, s)` does.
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
    let ((points_to, objects), eval_ms) = timed(|| {
        let ids = bound(
            [&address_of, &assign, &load, &store]
                .into_iter()
                .flat_map(|pairs| pairs.iter().flat_map(|&(a, b)| [a, b])),
        );
        // A pointer only points to an object whose address is taken: number those densely.
        let mut object_of = vec![u32::MAX; ids];
        let mut objects: Vec<u32> = Vec::new();
        for &(_, object) in &address_of {
            if object_of[object as usize] == u32::MAX {
                object_of[object as usize] = objects.len() as u32;
                objects.push(object);
            }
        }
        let mut points_to = Rows::new(ids, objects.len());
        // pointsTo(p, a) :- addressOf(p, a): the first round's fresh facts.
        let mut round = Round::new(ids, objects.len());
        for &(pointer, object) in &address_of {
            let object = object_of[object as usize];
            round.fresh.insert(pointer, object);
            round.touch(pointer);
        }
        let assigned_to = Grouped::new(ids, assign.iter().map(|&(p, q)| (q, p)));
        let loaded_by = Grouped::new(ids, load.iter().map(|&(p, q)| (q, p)));
        let stored_into = Grouped::new(ids, store.iter().copied());
        let mut flows: Vec<Vec<u32>> = vec![Vec::new(); ids];
        let mut known: FxHashSet<(u32, u32)> = FxHashSet::default();
        let mut delta = Rows::new(ids, objects.len());
        let mut changed: Vec<u32> = Vec::new();
        let mut new_flows: Vec<(u32, u32)> = Vec::new();
        loop {
            // The last round's new facts: into pointsTo, and the delta this round reads.
            for &p in &changed {
                delta.row_mut(p).fill(0);
            }
            changed.clear();
            for &p in &round.touched {
                let fresh = round.fresh.row(p);
                delta.row_mut(p).copy_from_slice(fresh);
                for (have, &word) in points_to.row_mut(p).iter_mut().zip(fresh) {
                    *have |= word;
                }
                round.fresh.row_mut(p).fill(0);
                round.marked.0[p as usize / 64] &= !(1 << (p % 64));
                changed.push(p);
            }
            round.touched.clear();
            if changed.is_empty() {
                break;
            }
            new_flows.clear();
            for &q in &changed {
                let d = delta.row(q);
                // pointsTo(p, a) :- assign(p, q), pointsTo(q, a).
                for &p in assigned_to.of(q) {
                    round.flow(&points_to, p, d);
                }
                // And along the flows out of q found so far.
                for &target in &flows[q as usize] {
                    round.flow(&points_to, target, d);
                }
                for (at, &word) in d.iter().enumerate() {
                    for bit in ones(word) {
                        let r = objects[at * 64 + bit as usize];
                        // loaded(r, p) :- load(p, q), pointsTo(q, r).
                        for &p in loaded_by.of(q) {
                            if known.insert((r, p)) {
                                new_flows.push((r, p));
                            }
                        }
                        // stored(t, r) :- store(q, t), pointsTo(q, r).
                        for &t in stored_into.of(q) {
                            if known.insert((t, r)) {
                                new_flows.push((t, r));
                            }
                        }
                    }
                }
            }
            // A new flow carries all its source points to.
            for &(source, target) in &new_flows {
                flows[source as usize].push(target);
                round.flow(&points_to, target, points_to.row(source));
            }
        }
        (points_to, objects)
    });
    report.eval_ms = eval_ms;
    report
        .sizes
        .insert("pointsTo".into(), points_to.count() as u64);
    if out.is_some() {
        let pairs: Vec<(u32, u32)> = points_to
            .pairs()
            .map(|(p, object)| (p, objects[object as usize]))
            .collect();
        output(&mut report, out, "pointsTo", pairs.into_iter(), |(p, a)| {
            format!("{p}\t{a}")
        })?;
    }
    Ok(report)
}

/// The facts a round finds that weren't known when it started, by row.
struct Round {
    fresh: Rows,
    /// The rows with fresh facts, each once.
    touched: Vec<u32>,
    marked: Bits,
}

impl Round {
    fn new(rows: usize, columns: usize) -> Self {
        Self {
            fresh: Rows::new(rows, columns),
            touched: Vec::new(),
            marked: Bits::new(rows),
        }
    }

    fn touch(&mut self, row: u32) {
        if self.marked.insert(row) {
            self.touched.push(row);
        }
    }

    /// Adds to `target`'s fresh facts those of `from` that `known` doesn't have.
    #[inline]
    fn flow(&mut self, known: &Rows, target: u32, from: &[u64]) {
        let have = known.row(target);
        let mut any = 0;
        for ((slot, &word), &had) in self.fresh.row_mut(target).iter_mut().zip(from).zip(have) {
            let new = word & !had & !*slot;
            *slot |= new;
            any |= new;
        }
        if any != 0 {
            self.touch(target);
        }
    }
}

/// Each node's out-degree and the largest, from the edges grouped by their source.
fn degrees(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let (edges, load_ms) = timed(|| data::read_pairs(facts, "edge"));
    let edges = edges?;
    report.load_ms = load_ms;
    let ((outdeg, maxout), eval_ms) = timed(|| {
        let nodes = bound(edges.iter().map(|&(x, _)| x));
        let mut degree = vec![0u32; nodes];
        for &(x, _) in &edges {
            degree[x as usize] += 1;
        }
        let outdeg: Vec<(u32, u32)> = degree
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(x, &n)| (x as u32, n))
            .collect();
        let maxout: Vec<u32> = outdeg.iter().map(|&(_, n)| n).max().into_iter().collect();
        (outdeg, maxout)
    });
    report.eval_ms = eval_ms;
    output(&mut report, out, "outdeg", outdeg.iter(), |&(x, n)| {
        format!("{x}\t{n}")
    })?;
    output(&mut report, out, "maxout", maxout.iter(), u32::to_string)?;
    Ok(report)
}

/// The code workload over symbols as numbers: `used` a bitset, `defined` grouped by symbol.
fn code(facts: &Path, out: Option<&Path>) -> Outcome {
    let mut report = Report::default();
    let mut symbols = Symbols::default();
    let (loaded, load_ms) = timed(|| -> std::io::Result<_> {
        let defined = symbols.read_pairs(facts, "defined")?;
        let uses = symbols.read_pairs(facts, "uses")?;
        // The test reads a name's text, so names keep theirs, as the Ascent runner's do.
        let text: &'static str = Box::leak(data::read_rows(facts, "name")?.into_boxed_str());
        let names: Vec<(u32, &str)> = text
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .map(|(symbol, name)| (symbols.number(symbol), name))
            .collect();
        Ok((defined, uses, names))
    });
    let (defined, uses, names) = loaded?;
    report.load_ms = load_ms;
    let ((unused, test_name, cross_file), eval_ms) = timed(|| {
        let count = symbols_bound(&defined, &uses, &names);
        let mut used = Bits::new(count);
        for &(_, symbol) in &uses {
            used.insert(symbol);
        }
        let unused: Vec<(u32, u32)> = defined
            .iter()
            .copied()
            .filter(|&(symbol, _)| !used.contains(symbol))
            .collect();
        let mut tested = Bits::new(count);
        let test_name: Vec<u32> = names
            .iter()
            .filter(|&&(symbol, name)| name.starts_with("test_") && tested.insert(symbol))
            .map(|&(symbol, _)| symbol)
            .collect();
        let defined_in = Grouped::new(count, defined.iter().copied());
        let mut cross_file = Vec::new();
        for &(user, symbol) in &uses {
            for &file in defined_in.of(symbol) {
                if file != user {
                    cross_file.push((symbol, file, user));
                }
            }
        }
        (unused, test_name, cross_file)
    });
    report.eval_ms = eval_ms;
    let name = |number: u32| symbols.name(number).to_owned();
    output(&mut report, out, "unused", unused.iter(), |&(s, f)| {
        format!("{}\t{}", name(s), name(f))
    })?;
    output(&mut report, out, "testName", test_name.iter(), |&s| name(s))?;
    output(
        &mut report,
        out,
        "crossFile",
        cross_file.iter(),
        |&(s, f, g)| format!("{}\t{}\t{}", name(s), name(f), name(g)),
    )?;
    Ok(report)
}

fn symbols_bound(defined: &[(u32, u32)], uses: &[(u32, u32)], names: &[(u32, &str)]) -> usize {
    bound(
        defined
            .iter()
            .chain(uses)
            .flat_map(|&(a, b)| [a, b])
            .chain(names.iter().map(|&(symbol, _)| symbol)),
    )
}
