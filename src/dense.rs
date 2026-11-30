//! A compiled program evaluated over numbers: the strata and rounds of
//! [`crate::compiled`], over relations of rows of numbers ([`crate::table`]) that
//! pipelines read ([`crate::pipeline`]), for a store that keeps its facts as numbers
//! ([`crate::NumberedFacts`]).
//!
//! A relation of the stratum being evaluated grows each round: a round reads its rows from
//! before the round, through chains kept up to date as rows are added, and stages what it
//! finds that the relation doesn't have. A store's relation, and one an earlier stratum
//! derived, are complete: a round reads them grouped by what it knows of a row.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::body::{self, Source};
use crate::compiled::{
    Aggregated, Aggregation, CompiledProgram, CompiledRule, Fold, Made, Projected, Stratum,
};
use crate::numbers::{Numbering, own_number};
use crate::pipeline::{Batch, Context, Pipeline, Relation, Relations};
use crate::program::{Derived, DerivedNumbers};
use crate::table::{BITS, Bits, Grouped, Keys, Rows, Staged, Stored, Table};
use crate::{Aggregate, Error, FactStore, InMemoryStorage, NumberedFacts, Program, Result, Value};

/// Evaluates the relations `wanted` need (every one, if `None`) of `compiled`, which
/// `program` compiled to, over `facts`.
///
/// # Errors
/// If a builtin reads `_`, or an aggregate other than a count folds a string.
pub(crate) fn evaluate(
    compiled: &CompiledProgram,
    program: &Program,
    facts: &NumberedFacts,
    wanted: Option<&[&str]>,
) -> Result<Derived> {
    let needed = wanted.map(|wanted| program.needed(wanted.iter().copied()));
    let mut evaluation = Evaluation {
        compiled,
        numbering: Numbering::new(Arc::clone(facts.dictionary())),
        store: StoreRelations {
            facts,
            prelude: compiled.prelude.facts(),
            relations: Vec::new(),
            positions: FxHashMap::default(),
        },
        tables: tables(compiled, facts),
        staged: compiled
            .arities
            .iter()
            .map(|&arity| Staged::new(arity))
            .collect(),
        growing: vec![false; compiled.predicates.len()],
        pipelines: FxHashMap::default(),
    };
    let mut names = Vec::new();
    for stratum in &compiled.strata {
        if needed.as_ref().is_some_and(|needed| {
            !stratum
                .relations
                .iter()
                .any(|(predicate, _)| needed.contains(predicate))
        }) {
            continue;
        }
        names.extend(stratum.relations.iter().cloned());
        evaluation.stratum(stratum)?;
    }
    let Evaluation {
        numbering, tables, ..
    } = evaluation;
    let rows = tables.into_iter().map(Table::into_rows).collect();
    Ok(Derived::of_numbers(DerivedNumbers::new(
        numbering, names, rows,
    )))
}

/// An empty table for each relation `compiled` defines. A relation is kept as bits while
/// its rows' numbers are below the largest integer in the store's rows or the program's,
/// as many relations as the evaluation's bits allow, a recursive stratum's first: those
/// find the most rows already found.
fn tables(compiled: &CompiledProgram, facts: &NumberedFacts) -> Vec<Table> {
    let constants = compiled.strata.iter().flat_map(|stratum| {
        let facts = stratum.facts.iter().flat_map(|(_, tuple)| tuple.iter());
        let heads = stratum.rules.iter().flat_map(|rule| match &rule.made {
            Made::Projected(terms) => terms
                .iter()
                .filter_map(|term| match term {
                    Projected::Const(value) => Some(value),
                    Projected::Slot(_) => None,
                })
                .collect::<Vec<_>>(),
            Made::Aggregated(aggregation) => aggregation
                .terms
                .iter()
                .filter_map(|term| match term {
                    Aggregated::Key(Projected::Const(value)) => Some(value),
                    _ => None,
                })
                .collect(),
        });
        facts.chain(heads)
    });
    let bound = constants
        .filter_map(own_number)
        .map(|number| number + 1)
        .fold(facts.bound(), u32::max);
    let recursive =
        |stratum: &&Stratum| stratum.rules.iter().any(|rule| !rule.recursive.is_empty());
    let by_need = compiled
        .strata
        .iter()
        .filter(recursive)
        .chain(compiled.strata.iter().filter(|stratum| !recursive(stratum)));
    let mut bits = vec![None; compiled.arities.len()];
    let mut left = BITS;
    for &(_, number) in by_need.flat_map(|stratum| &stratum.relations) {
        if let Some(size) = Bits::size(compiled.arities[number], bound)
            && size <= left
        {
            bits[number] = Some(bound);
            left -= size;
        }
    }
    compiled
        .arities
        .iter()
        .zip(bits)
        .map(|(&arity, bits)| Table::new(arity, bits))
        .collect()
}

/// The store's relations an evaluation reads, each found once, by predicate and arity,
/// with the prelude's facts of the predicate, if it has any.
struct StoreRelations<'e> {
    facts: &'e NumberedFacts,
    prelude: &'e InMemoryStorage,
    relations: Vec<Arc<Stored>>,
    /// Each predicate's relations: by arity, the position in `relations`, if there's one.
    positions: FxHashMap<String, Vec<(usize, Option<usize>)>>,
}

impl StoreRelations<'_> {
    /// The position of `predicate`'s relation of `arity` columns: `None` if neither the
    /// store nor the prelude has one.
    fn position(
        &mut self,
        predicate: &str,
        arity: usize,
        numbering: &mut Numbering,
    ) -> Option<usize> {
        if let Some(&(_, position)) = self
            .positions
            .get(predicate)
            .and_then(|known| known.iter().find(|(of, _)| *of == arity))
        {
            return position;
        }
        let stored = self.facts.relation(predicate, arity);
        let relation = if self.prelude.has(predicate) {
            // The prelude's facts are values: numbered by this evaluation, after the store's.
            let mut rows = Rows::new(arity);
            if let Some(stored) = stored {
                for row in stored.rows().each(0..stored.rows().len()) {
                    rows.push(row);
                }
            }
            for tuple in self.prelude.scan(predicate, &vec![None; arity]) {
                rows.push_numbers(tuple.iter().map(|value| numbering.number(value)));
            }
            (!rows.is_empty()).then(|| Arc::new(Stored::new(rows)))
        } else {
            stored.cloned()
        };
        let position = relation.map(|relation| {
            self.relations.push(relation);
            self.relations.len() - 1
        });
        self.positions
            .entry(predicate.to_owned())
            .or_default()
            .push((arity, position));
        position
    }
}

/// The fewest rows a run reads first, or rows the last round added that it reads, for it
/// to run on more than one core: fewer, and one core finds their solutions sooner than
/// cores could share them out.
const PARALLEL_ROWS: usize = 4096;

/// The fewest rows a core reads at once, of a run that more than one shares.
const BLOCK_ROWS: usize = 8;

/// The blocks of `first`, the rows a run reads first, that cores read at once, several for
/// each core: `None` if neither those nor the `delta` rows the last round added that the
/// run reads are enough for more than one core to find the solutions sooner.
///
/// A run may read few rows first, of a relation smaller than the last round's rows, and
/// find many solutions for each: blocks are small enough that every core gets some.
fn blocks(first: Range<usize>, delta: usize) -> Option<Vec<Range<usize>>> {
    let cores = rayon::current_num_threads();
    if cores < 2 || first.len().max(delta) < PARALLEL_ROWS || first.len() < 2 * BLOCK_ROWS {
        return None;
    }
    let count = (cores * 8).min(first.len() / BLOCK_ROWS);
    let size = first.len().div_ceil(count);
    Some(
        (first.start..first.end)
            .step_by(size)
            .map(|start| start..(start + size).min(first.end))
            .collect(),
    )
}

/// A number of a head's row: at a position of a solution's row, or a constant's.
#[derive(Clone, Copy)]
enum Number {
    Position(usize),
    Constant(u32),
}

impl Number {
    #[inline]
    fn of(self, solution: &[u32]) -> u32 {
        match self {
            Self::Position(at) => solution[at],
            Self::Constant(number) => number,
        }
    }
}

/// An aggregating head's term, in the head's order.
enum Term {
    /// The next of the group's key.
    Key,
    /// The next of the group's aggregates.
    Of,
}

/// An aggregating head, over a pipeline's rows.
struct Aggregating {
    /// The numbers of a group's key.
    keys: Vec<Number>,
    /// Each aggregate, and where a solution's row holds its variable.
    of: Vec<(Aggregate, usize)>,
    /// Where a solution's row holds each named variable, if a sum needs the solutions
    /// distinct.
    distinct: Option<Vec<usize>>,
    terms: Vec<Term>,
}

impl Aggregating {
    fn new(aggregation: &Aggregation, pipeline: &Pipeline, numbering: &mut Numbering) -> Self {
        let mut keys = Vec::new();
        let mut of = Vec::new();
        let mut terms = Vec::new();
        for term in &aggregation.terms {
            match term {
                Aggregated::Key(Projected::Slot(slot)) => {
                    keys.push(Number::Position(pipeline.position(*slot)));
                    terms.push(Term::Key);
                }
                Aggregated::Key(Projected::Const(value)) => {
                    keys.push(Number::Constant(numbering.number(value)));
                    terms.push(Term::Key);
                }
                Aggregated::Of { aggregate, slot } => {
                    of.push((*aggregate, pipeline.position(*slot)));
                    terms.push(Term::Of);
                }
            }
        }
        let distinct = aggregation
            .distinct
            .as_ref()
            .map(|slots| slots.iter().map(|&slot| pipeline.position(slot)).collect());
        Self {
            keys,
            of,
            distinct,
            terms,
        }
    }
}

/// What an aggregating head has folded of a round's solutions so far.
struct Groups<'a> {
    aggregating: &'a Aggregating,
    /// Each group's key, once, numbered in the order first found.
    keys: Keys,
    /// Each group's folds, one per aggregate, in the order of the groups' numbers.
    folds: Vec<Fold>,
    /// The values each count has seen: by group, aggregate, and number.
    counted: FxHashSet<(u32, u32, u32)>,
    /// The distinct solutions, if a sum needs them.
    solutions: Option<Keys>,
    key: Vec<u32>,
    solution: Vec<u32>,
}

impl<'a> Groups<'a> {
    fn new(aggregating: &'a Aggregating) -> Self {
        Self {
            aggregating,
            keys: Keys::new(aggregating.keys.len()),
            folds: Vec::new(),
            counted: FxHashSet::default(),
            solutions: aggregating
                .distinct
                .as_ref()
                .map(|positions| Keys::new(positions.len())),
            key: Vec::new(),
            solution: Vec::new(),
        }
    }

    fn add(&mut self, batch: &Batch, numbering: &Numbering, predicate: &str) -> Result<()> {
        let aggregating = self.aggregating;
        for row in batch.rows() {
            if let (Some(positions), Some(solutions)) = (&aggregating.distinct, &mut self.solutions)
            {
                self.solution.clear();
                self.solution.extend(positions.iter().map(|&at| row[at]));
                if !solutions.position(&self.solution).1 {
                    continue;
                }
            }
            self.key.clear();
            self.key
                .extend(aggregating.keys.iter().map(|number| number.of(row)));
            let (group, new) = self.keys.position(&self.key);
            if new {
                self.folds.extend(
                    aggregating
                        .of
                        .iter()
                        .map(|&(aggregate, _)| Fold::new(aggregate)),
                );
            }
            let first = group as usize * aggregating.of.len();
            for (at, &(aggregate, position)) in aggregating.of.iter().enumerate() {
                let number = row[position];
                match &mut self.folds[first + at] {
                    Fold::Count(count) => {
                        let at = u32::try_from(at).expect("fewer than 2^32 aggregates");
                        if self.counted.insert((group, at, number)) {
                            *count += 1;
                        }
                    }
                    fold => match numbering.value(number).as_ref() {
                        Value::Integer(integer) => fold.add(*integer),
                        Value::String(_) => {
                            return Err(Error::InvalidProgram {
                                message: format!(
                                    "`{}` in a head of `{predicate}` reads integers",
                                    aggregate.as_str()
                                ),
                            });
                        }
                    },
                }
            }
        }
        Ok(())
    }

    /// Stages a row for each group, in the order of their keys' values, unless `table`
    /// has it.
    fn finish(self, numbering: &mut Numbering, table: &Table, staged: &mut Staged) {
        let keys = self.keys.rows();
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            keys.row(a)
                .iter()
                .zip(keys.row(b))
                .map(|(&a, &b)| numbering.value(a).cmp(&numbering.value(b)))
                .find(|ordering| ordering.is_ne())
                .unwrap_or(Ordering::Equal)
        });
        let aggregates = self.aggregating.of.len();
        let mut row = Vec::with_capacity(self.aggregating.terms.len());
        for group in order {
            let mut key = keys.row(group).iter();
            let mut folded = self.folds[group * aggregates..].iter();
            row.clear();
            for term in &self.aggregating.terms {
                row.push(match term {
                    Term::Key => *key.next().expect("one number for each key term"),
                    Term::Of => {
                        numbering.number(&folded.next().expect("one per aggregate").value())
                    }
                });
            }
            staged.stage(table, &row);
        }
    }
}

/// What a rule's head does with its body's solutions.
enum Sink {
    /// Stages a row of these numbers of each solution.
    Project(Vec<Number>),
    Aggregate(Aggregating),
}

/// The slots of a body's solutions that a head made `made` reads.
fn sink_slots(made: &Made) -> Vec<usize> {
    match made {
        Made::Projected(terms) => terms
            .iter()
            .filter_map(|term| match term {
                Projected::Slot(slot) => Some(*slot),
                Projected::Const(_) => None,
            })
            .collect(),
        Made::Aggregated(aggregation) => {
            let mut slots: Vec<usize> = aggregation
                .terms
                .iter()
                .filter_map(|term| match term {
                    Aggregated::Key(Projected::Slot(slot)) | Aggregated::Of { slot, .. } => {
                        Some(*slot)
                    }
                    Aggregated::Key(Projected::Const(_)) => None,
                })
                .chain(aggregation.distinct.iter().flatten().copied())
                .collect();
            slots.sort_unstable();
            slots.dedup();
            slots
        }
    }
}

/// What pipelines are built against, while one is.
struct Resolver<'r, 'e> {
    store: &'r mut StoreRelations<'e>,
    tables: &'r mut [Table],
    numbering: &'r mut Numbering,
    growing: &'r [bool],
}

impl Relations for Resolver<'_, '_> {
    fn numbering(&self) -> &Numbering {
        self.numbering
    }

    fn relation(&mut self, atom: &body::Atom) -> Relation {
        match atom.source {
            Source::Store => self
                .store
                .position(&atom.predicate, atom.args.len(), self.numbering)
                .map_or(Relation::Nothing, Relation::Store),
            Source::Derived(number) if self.growing[number] => Relation::Growing(number),
            Source::Derived(number) => Relation::Complete(number),
        }
    }

    fn grouped(&mut self, relation: Relation, columns: &[usize]) -> Arc<Grouped> {
        match relation {
            Relation::Store(at) => self.store.relations[at].grouped(columns),
            Relation::Complete(number) => self.tables[number].grouped(columns),
            Relation::Growing(_) | Relation::Nothing => {
                unreachable!("only a complete relation is grouped")
            }
        }
    }

    fn chained(&mut self, number: usize, columns: &[usize]) -> usize {
        self.tables[number].chained(columns)
    }
}

/// An evaluation over numbers, a stratum at a time.
struct Evaluation<'e> {
    compiled: &'e CompiledProgram,
    numbering: Numbering,
    store: StoreRelations<'e>,
    tables: Vec<Table>,
    staged: Vec<Staged>,
    /// Whether each relation grows: whether it's of the stratum being evaluated.
    growing: Vec<bool>,
    /// Each plan's pipeline and what its head does, built the first time it runs: by the
    /// plan's address, which its body keeps for as long as the program is compiled.
    pipelines: FxHashMap<usize, (Pipeline, Sink)>,
}

impl Evaluation<'_> {
    fn stratum(&mut self, stratum: &Stratum) -> Result<()> {
        for &(_, number) in &stratum.relations {
            self.growing[number] = true;
        }
        for (number, tuple) in &stratum.facts {
            let row: Vec<u32> = tuple
                .iter()
                .map(|value| self.numbering.number(value))
                .collect();
            self.tables[*number].insert(&row);
        }
        for rule in &stratum.rules {
            self.solve(rule, None)?;
        }
        let mut added = self.commit(stratum);
        let recursive = stratum.rules.iter().any(|rule| !rule.recursive.is_empty());
        while recursive && added.iter().any(|(_, range)| !range.is_empty()) {
            for rule in &stratum.rules {
                for &(at, number) in &rule.recursive {
                    let Some((_, range)) = added.iter().find(|(own, _)| *own == number) else {
                        continue;
                    };
                    if !range.is_empty() {
                        self.solve(rule, Some((at, range.clone())))?;
                    }
                }
            }
            added = self.commit(stratum);
        }
        for &(_, number) in &stratum.relations {
            self.growing[number] = false;
            self.tables[number].complete();
        }
        Ok(())
    }

    /// Adds what was staged to each relation of `stratum`: returns the rows each was
    /// added, by its number.
    fn commit(&mut self, stratum: &Stratum) -> Vec<(usize, Range<usize>)> {
        stratum
            .relations
            .iter()
            .map(|&(_, number)| {
                let range = self.staged[number].commit(&mut self.tables[number]);
                (number, range)
            })
            .collect()
    }

    /// The rows an atom of `predicate` may read, for planning: `delta` is how many rows
    /// the last round added, if the atom reads only those.
    fn estimate(
        &mut self,
        predicate: &str,
        source: &Source,
        delta: Option<usize>,
        pattern: &[Option<Value>],
    ) -> usize {
        match (source, delta) {
            (Source::Derived(_), Some(rows)) => rows,
            (Source::Derived(number), None) => self.tables[*number].len(),
            (Source::Store, _) => {
                let Some(at) = self
                    .store
                    .position(predicate, pattern.len(), &mut self.numbering)
                else {
                    return 0;
                };
                let stored = &self.store.relations[at];
                let columns: Vec<usize> = (0..pattern.len())
                    .filter(|&column| pattern[column].is_some())
                    .collect();
                if columns.is_empty() {
                    return stored.rows().len();
                }
                let key: Option<Vec<u32>> = pattern
                    .iter()
                    .flatten()
                    .map(|value| self.numbering.find(value))
                    .collect();
                key.map_or(0, |key| stored.grouped(&columns).count(&key))
            }
        }
    }

    /// Stages the head rows `rule`'s body gives, with the atom at `delta` reading only
    /// that range of its relation's rows.
    fn solve(&mut self, rule: &CompiledRule, delta: Option<(usize, Range<usize>)>) -> Result<()> {
        let compiled = self.compiled;
        let delta_rows = delta.as_ref().map(|(_, range)| range.len());
        let plan = rule.body.plan(
            delta.as_ref().map(|(at, _)| *at),
            &compiled.prelude,
            &mut |predicate, source, reads_delta, pattern| {
                let rows = if reads_delta { delta_rows } else { None };
                self.estimate(predicate, source, rows, pattern)
            },
        )?;
        let key = Arc::as_ptr(&plan).addr();
        if !self.pipelines.contains_key(&key) {
            let built = self.build(rule, &plan);
            self.pipelines.insert(key, built);
        }
        let (pipeline, sink) = &self.pipelines[&key];
        let context = Context {
            store: &self.store.relations,
            tables: &self.tables,
            delta: delta.map_or(0..0, |(_, range)| range),
            numbering: &self.numbering,
        };
        let table = &self.tables[rule.head];
        let staged = &mut self.staged[rule.head];
        match sink {
            Sink::Project(head) => {
                let project = |batch: &Batch, staged: &mut Staged, row: &mut Vec<u32>| {
                    for solution in batch.rows() {
                        row.clear();
                        row.extend(head.iter().map(|number| number.of(solution)));
                        staged.stage(table, row);
                    }
                };
                let mut row = Vec::with_capacity(head.len());
                let delta = context.delta.len();
                let parts = pipeline.first_scan(&context);
                let Some(blocks) = parts.and_then(|first| blocks(first, delta)) else {
                    return pipeline.run(&context, &mut |batch| {
                        project(batch, staged, &mut row);
                        Ok(())
                    });
                };
                // Each core stages what the blocks it reads, one after another, find; then
                // what each core staged is staged in the order of their blocks.
                let found = blocks
                    .into_par_iter()
                    .fold(
                        || {
                            let found = Staged::new(head.len());
                            Ok((found, pipeline.batches(), Vec::with_capacity(head.len())))
                        },
                        |state: Result<_>, block| {
                            let (mut found, mut batches, mut row) = state?;
                            pipeline.run_part(&context, block, &mut batches, &mut |batch| {
                                project(batch, &mut found, &mut row);
                                Ok(())
                            })?;
                            Ok((found, batches, row))
                        },
                    )
                    .map(|state| state.map(|(found, _, _)| found))
                    .collect::<Result<Vec<_>>>()?;
                for found in found {
                    staged.absorb(table, found);
                }
                Ok(())
            }
            Sink::Aggregate(aggregating) => {
                let predicate = &compiled.predicates[rule.head];
                let mut groups = Groups::new(aggregating);
                pipeline.run(&context, &mut |batch| {
                    groups.add(batch, context.numbering, predicate)
                })?;
                groups.finish(&mut self.numbering, table, staged);
                Ok(())
            }
        }
    }

    /// The pipeline of `plan`, `rule`'s, and what its head does with its solutions.
    fn build(&mut self, rule: &CompiledRule, plan: &body::Plan) -> (Pipeline, Sink) {
        let mut resolver = Resolver {
            store: &mut self.store,
            tables: &mut self.tables,
            numbering: &mut self.numbering,
            growing: &self.growing,
        };
        let pipeline = Pipeline::new(plan, &sink_slots(&rule.made), &mut resolver);
        let sink = match &rule.made {
            Made::Projected(terms) => Sink::Project(
                terms
                    .iter()
                    .map(|term| match term {
                        Projected::Slot(slot) => Number::Position(pipeline.position(*slot)),
                        Projected::Const(value) => Number::Constant(self.numbering.number(value)),
                    })
                    .collect(),
            ),
            Made::Aggregated(aggregation) => Sink::Aggregate(Aggregating::new(
                aggregation,
                &pipeline,
                &mut self.numbering,
            )),
        };
        (pipeline, sink)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::{
        FactEstimate, FactScan, FactStore, FactTuple, InMemoryStorage, Value, evaluate,
        parse_program,
    };

    /// A store that doesn't number its facts: an evaluation over it reads values.
    struct Values(InMemoryStorage);

    impl FactStore for Values {
        type Scan<'store, 'pattern>
            = FactScan<'store, 'pattern>
        where
            Self: 'store;

        fn scan<'store, 'pattern>(
            &'store self,
            predicate: &str,
            pattern: &'pattern [Option<Value>],
        ) -> Self::Scan<'store, 'pattern> {
            self.0.scan(predicate, pattern)
        }

        fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
            self.0.estimate(predicate, pattern)
        }
    }

    #[test]
    fn rounds_read_on_every_core_derive_what_one_core_does() {
        let nodes = 60_000_i64;
        let name = |node: i64| Value::string(format!("n{node}"));
        let mut edges: Vec<FactTuple> = Vec::new();
        let mut named: Vec<FactTuple> = Vec::new();
        for node in 0..nodes {
            for next in [(node * 7 + 1) % nodes, (node * 13 + 5) % nodes] {
                edges.push(vec![Value::integer(node), Value::integer(next)]);
                named.push(vec![name(node), name(next)]);
            }
        }
        let storage = InMemoryStorage::from_facts([
            ("edge".to_owned(), edges),
            ("named".to_owned(), named),
            ("source".to_owned(), vec![vec![Value::integer(0)]]),
        ]);
        let program = parse_program(
            "reach(X) :- source(X).\n\
             reach(Y) :- reach(X), edge(X, Y).\n\
             two(X, Z) :- named(X, Y), named(Y, Z), X != Z.\n\
             back(X, Y) :- edge(X, Y), reach(Y), Y < X.",
        )
        .unwrap();
        let numbered = evaluate(&program, &storage, None).unwrap();
        let values = evaluate(&program, &Values(storage), None).unwrap();
        for predicate in ["reach", "two", "back"] {
            let tuples = numbered.tuples(predicate);
            let distinct: BTreeSet<&FactTuple> = tuples.iter().collect();
            assert_eq!(distinct.len(), tuples.len(), "{predicate}: each tuple once");
            let expected: BTreeSet<&FactTuple> = values.tuples(predicate).iter().collect();
            assert_eq!(distinct, expected, "{predicate}");
        }
        assert!(
            numbered.len("reach") > 10_000,
            "rounds large enough to split"
        );
    }
}
