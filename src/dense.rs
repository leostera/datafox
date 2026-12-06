//! A compiled program evaluated over numbers: the strata and rounds of
//! [`crate::compiled`], over relations of rows of numbers ([`crate::table`]) that
//! pipelines read ([`crate::pipeline`]), for a store that keeps its facts as numbers
//! ([`crate::NumberedFacts`]).
//!
//! A relation of the stratum being evaluated grows each round: a round reads its rows from
//! before the round, through chains kept up to date as rows are added, and stages what it
//! finds that the relation doesn't have. A store's relation, and one an earlier stratum
//! derived, are complete: a round reads them grouped by what it knows of a row.
//!
//! A relation of two columns that a rule takes whole rows of, as `p(X, A) :- e(X, Y),
//! p(Y, A)` takes `Y`'s, is a matrix of bits ([`crate::table::Matrix`]): the rule ORs `Y`'s
//! row into `X`'s, a word at a time, rather than staging each of its rows.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use hashbrown::HashTable;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::Derived;
use crate::body::{self, Source};
use crate::compiled::{
    Aggregated, Aggregation, CompiledProgram, CompiledRule, Fold, Made, Projected, Stratum,
};
use crate::counts::Counts;
use crate::derived::DerivedNumbers;
use crate::numbers::{NUMBERED, Numbering, own_number};
use crate::pipeline::{Batch, Context, FusedPlan, Pipeline, Relation, Relations};
use crate::table::{
    BITS, Bits, Candidates, ColumnRange, Grouped, Keys, Matrix, Positions, Rows, Staged, Stored,
    Table, Taken, hash_row,
};
use crate::{
    Aggregate, Error, Evaluation as QueryEvaluation, FactStore, InMemoryStorage, NumberedFacts,
    Prelude, Program, Result, Substitution, Value,
};

/// Evaluates a query's `body` over `facts`, decoding only the matching answer bindings.
///
/// # Errors
/// If the body can't be planned or a builtin fails during evaluation.
pub(crate) fn evaluate_query(
    body: &body::Body,
    prelude: &Prelude,
    facts: &NumberedFacts,
) -> Result<QueryEvaluation> {
    let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
    let mut store = StoreRelations {
        facts,
        prelude: prelude.facts(),
        relations: Vec::new(),
        positions: FxHashMap::default(),
    };
    let plan = body.plan(None, None, prelude, &mut |predicate, _, _, pattern| {
        store.estimate(predicate, pattern, &mut numbering)
    })?;
    let names = body.names();
    let sink_slots: Vec<usize> = (0..names.len()).collect();
    let mut empty_tables: Vec<Table> = Vec::new();
    let empty_growing: Vec<bool> = Vec::new();
    let mut resolver = Resolver {
        store: &mut store,
        tables: &mut empty_tables,
        numbering: &mut numbering,
        growing: &empty_growing,
        bound: facts.bound(),
    };
    let pipeline = Pipeline::new(&plan, &sink_slots, &mut resolver);
    let positions: Vec<usize> = sink_slots
        .iter()
        .map(|&slot| pipeline.position(slot))
        .collect();
    let context = Context {
        numbering: &numbering,
        store: &store.relations,
        tables: &empty_tables,
        delta: 0..0,
    };
    let mut substitutions = Vec::new();
    pipeline.run(&context, &mut |batch| {
        for row in batch.rows() {
            let bindings = names.iter().cloned().zip(
                positions
                    .iter()
                    .map(|&at| numbering.value(row[at]).into_owned()),
            );
            substitutions.push(Substitution::from_bindings(bindings));
        }
        Ok(())
    })?;
    Ok(QueryEvaluation::new(substitutions))
}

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
    #[cfg(feature = "gpu")] gpu: Option<&crate::gpu::GpuAccelerator>,
) -> Result<Derived> {
    // On a thread of the pool that cores share its rounds out on: a thread outside it
    // would hand each part to the pool and wait to be woken, many times a round.
    rayon::scope(|_| {
        evaluate_on_pool(
            compiled,
            program,
            facts,
            wanted,
            #[cfg(feature = "gpu")]
            gpu,
        )
    })
}

fn evaluate_on_pool(
    compiled: &CompiledProgram,
    program: &Program,
    facts: &NumberedFacts,
    wanted: Option<&[&str]>,
    #[cfg(feature = "gpu")] gpu: Option<&crate::gpu::GpuAccelerator>,
) -> Result<Derived> {
    let needed = wanted.map(|wanted| program.needed(wanted.iter().copied()));
    let bound = bound(compiled, facts, needed.as_ref());
    let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
    let tables = tables(compiled, facts, needed.as_ref(), bound, &mut numbering);
    let staged = compiled
        .arities
        .iter()
        .zip(&tables)
        .map(|(&arity, table)| {
            let mut staged = Staged::new(arity);
            staged.stage_matrix(table);
            staged
        })
        .collect();
    let mut evaluation = Evaluation {
        compiled,
        numbering,
        store: StoreRelations {
            facts,
            prelude: compiled.prelude.facts(),
            relations: Vec::new(),
            positions: FxHashMap::default(),
        },
        tables,
        bound,
        staged,
        growing: vec![false; compiled.predicates.len()],
        fresh: vec![false; compiled.predicates.len()],
        pipelines: FxHashMap::default(),
        #[cfg(feature = "gpu")]
        gpu,
    };
    let mut names = Vec::new();
    for stratum in &compiled.strata {
        if !stratum_needed(stratum, needed.as_ref()) {
            continue;
        }
        names.extend(stratum.relations.iter().cloned());
        evaluation.stratum(stratum)?;
    }
    let Evaluation {
        numbering,
        tables,
        bound,
        ..
    } = evaluation;
    let rows = tables.into_iter().map(Table::into_rows).collect();
    Ok(Derived::of_numbers(DerivedNumbers::new(
        numbering, names, rows, bound,
    )))
}

fn stratum_needed(stratum: &Stratum, needed: Option<&BTreeSet<String>>) -> bool {
    needed.is_none_or(|needed| {
        stratum
            .relations
            .iter()
            .any(|(predicate, _)| needed.contains(predicate))
    })
}

/// One past the largest integer that is its own number in the store relations that the
/// needed strata read or in their constants: what a row of only such integers is below.
fn bound(
    compiled: &CompiledProgram,
    facts: &NumberedFacts,
    needed: Option<&BTreeSet<String>>,
) -> u32 {
    let mut bound = 0_u32;
    let prelude = compiled.prelude.facts();
    for stratum in compiled
        .strata
        .iter()
        .filter(|stratum| stratum_needed(stratum, needed))
    {
        for (_, tuple) in &stratum.facts {
            for value in tuple {
                if let Some(number) = own_number(value) {
                    bound = bound.max(number + 1);
                }
            }
        }
        for (predicate, number) in &stratum.relations {
            if let Some(stored) = facts.relation(predicate, compiled.arities[*number]) {
                bound = bound.max(stored.bound());
            }
        }
        for rule in &stratum.rules {
            let head_constants = match &rule.made {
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
            };
            for value in head_constants {
                if let Some(number) = own_number(value) {
                    bound = bound.max(number + 1);
                }
            }
            for (predicate, arity) in rule.body.store_atoms() {
                if let Some(stored) = facts.relation(predicate, arity) {
                    bound = bound.max(stored.bound());
                }
                if prelude.has(predicate) {
                    for tuple in prelude.scan(predicate, &vec![None; arity]) {
                        for value in tuple {
                            if let Some(number) = own_number(value) {
                                bound = bound.max(number + 1);
                            }
                        }
                    }
                }
            }
        }
    }
    bound
}

/// The most bits recursive relations planned past [`BITS`] may take, 8 GiB: each is
/// allocated only once its rows would take a hash table as much memory
/// ([`Table::when_dense`]), so a sparse relation never allocates them.
const MOST_DEFERRED_BITS: usize = 1 << 36;

/// The most numbers a column's positions span: what indexing them takes, four bytes each.
const MOST_SPANNED: usize = 1 << 24;

/// Maximum bitset size (64 KiB) for a non-recursive, non-matrix binary relation: larger
/// sparse pair tables use a hash table instead of allocating megabytes up front.
const NON_RECURSIVE_PAIR_BITS: usize = 1 << 19;

/// Recursive bitsets and matrices larger than this (64 KiB) defer allocation until enough
/// rows are committed, so empty or sparse recursive walks never allocate megabytes up front.
const LAZY_PROMOTE_BITS: usize = 1 << 19;

/// Above this bitset size (128 KiB) for a binary relation, try compacting via column
/// origins first when the origin store relations are small enough to scan cheaply.
const SPARSE_ORIGIN_BITS: usize = 1 << 20;

/// Maximum rows across a column's store origins to scan eagerly for compacting a sparse
/// binary bitset.
const SPARSE_ORIGIN_ROWS: usize = 65_536;

/// The atom of `rule`'s body its head takes whole rows of, as column `1` (`transposed =
/// false`) or column `0` (`transposed = true`) of a head of two ([`body::Body::carried`]):
/// `None` if there's none.
fn carried(rule: &CompiledRule, transposed: bool) -> Option<usize> {
    let Made::Projected(terms) = &rule.made else {
        return None;
    };
    let [first, second] = terms.as_slice() else {
        return None;
    };
    let (other, carried_term, column) = if transposed {
        (second, first, 0)
    } else {
        (first, second, 1)
    };
    let Projected::Slot(slot) = carried_term else {
        return None;
    };
    if matches!(other, Projected::Slot(key) if key == slot) {
        return None;
    }
    rule.body.carried(rule.head, *slot, column)
}

/// An empty table for each relation `compiled` defines, over `facts`. A relation of at
/// most two columns is kept as bits while each number of its rows has a position of its
/// column's, as many relations as the evaluation's bits allow, a recursive stratum's
/// first: those find the most rows already found. One that a rule takes whole rows of
/// ([`carried`]) is kept as a matrix of them.
///
/// Strata skipped by `needed` get empty hash tables with no bitset allocation. A column's
/// positions come from its per-column integer bound when all its origins are `< NUMBERED`
/// integers, or from compacting its origin values when columns hold strings or sparse IDs
/// from a larger integer range. Non-recursive binary relations cap bitset size to avoid
/// allocating multi-megabyte bitsets for sparse or empty outputs.
fn tables(
    compiled: &CompiledProgram,
    facts: &NumberedFacts,
    needed: Option<&BTreeSet<String>>,
    bound: u32,
    numbering: &mut Numbering,
) -> Vec<Table> {
    let is_recursive =
        |stratum: &&Stratum| stratum.rules.iter().any(|rule| !rule.recursive.is_empty());
    let needed_strata: Vec<&Stratum> = compiled
        .strata
        .iter()
        .filter(|stratum| stratum_needed(stratum, needed))
        .collect();
    let by_need = needed_strata
        .iter()
        .copied()
        .filter(is_recursive)
        .map(|stratum| (true, stratum))
        .chain(
            needed_strata
                .iter()
                .copied()
                .filter(|stratum| !is_recursive(stratum))
                .map(|stratum| (false, stratum)),
        );
    // Prefer normal (column-1 carry) orientation if any rule carries column 1; otherwise
    // use transposed (column-0 carry) if any rule carries column 0. For single-rule
    // transposed closures whose non-recursive join relation has average degree <= 1 (a
    // chain or forest), stay on `Bits` so row-ORs do not scan wide rows for 1 bit/round.
    let mut matrices: Vec<Option<bool>> = vec![None; compiled.arities.len()];
    let mut carried_rules: Vec<Vec<&CompiledRule>> = vec![Vec::new(); compiled.arities.len()];
    for rule in needed_strata.iter().flat_map(|stratum| &stratum.rules) {
        if carried(rule, false).is_some() {
            matrices[rule.head] = Some(false);
            carried_rules[rule.head].push(rule);
        } else if matrices[rule.head].is_none() && carried(rule, true).is_some() {
            matrices[rule.head] = Some(true);
            carried_rules[rule.head].push(rule);
        }
    }
    let origins = Origins::of(compiled);
    let prelude = compiled.prelude.facts();
    let mut bits = vec![None; compiled.arities.len()];
    let mut left = BITS;
    let mut deferred_left = MOST_DEFERRED_BITS;
    for (recursive, stratum) in by_need {
        for &(_, number) in &stratum.relations {
            let arity = compiled.arities[number];
            if arity > 2 {
                continue;
            }
            let mut matrix = matrices[number];
            let summaries: Vec<ColumnSummary> = (0..arity)
                .map(|column| origins.summary(number, column, facts, prelude))
                .collect();
            let all_known = summaries.iter().all(|summary| summary.known);
            let any_numbered = summaries.iter().any(|summary| summary.range.has_numbered);
            let max_source_rows = summaries
                .iter()
                .map(|summary| summary.source_rows)
                .max()
                .unwrap_or(0);
            if matrix == Some(true)
                && let [only_rule] = carried_rules[number].as_slice()
                && all_known
            {
                let edge_rows: usize = only_rule
                    .body
                    .store_atoms()
                    .filter_map(|(predicate, atom_arity)| {
                        facts
                            .relation(predicate, atom_arity)
                            .map(|s| s.rows().len())
                    })
                    .sum();
                let row_bound = summaries[1].range.bound as usize;
                if row_bound > 0 && edge_rows > 0 && edge_rows <= row_bound {
                    // Single-rule transposed closure with avg degree <= 1 (chain/forest):
                    // `Bits` with fused joins avoids O(rounds * rows * stride) matrix traffic.
                    matrix = None;
                    matrices[number] = None;
                }
            }
            let size = |columns: &[Positions]| match matrix {
                Some(transposed) => Matrix::size(columns, transposed),
                None => Bits::size(columns),
            };
            let budget = if !recursive && matrix.is_none() && arity == 2 {
                left.min(NON_RECURSIVE_PAIR_BITS)
            } else if recursive {
                left.max(deferred_left)
            } else {
                left
            };
            let fits = |columns: &[Positions]| size(columns).is_some_and(|size| size <= budget);
            // `Positions::Below` can only hold `< NUMBERED` integers. If any column holds
            // dictionary-numbered values (strings, negative or large integers), skip it.
            let below = (!any_numbered).then(|| {
                summaries
                    .iter()
                    .map(|summary| {
                        let column_bound = if summary.known {
                            summary.range.bound
                        } else {
                            bound
                        };
                        Positions::Below(column_bound)
                    })
                    .collect::<Vec<_>>()
            });
            let below = below.filter(|columns| {
                arity == 0
                    || columns
                        .iter()
                        .all(|positions| !matches!(positions, Positions::Below(0)))
            });
            let below_size = below.as_deref().and_then(size);
            let mut of_origins = || {
                if !all_known {
                    return None;
                }
                (0..arity)
                    .map(|column| origins.positions(number, column, facts, numbering))
                    .collect::<Option<Vec<_>>>()
            };
            let columns = if matrix.is_some() {
                // A row of a matrix is ORed whole: as few bits as its column can hold.
                of_origins().or_else(|| below.filter(|columns| fits(columns)))
            } else if arity == 2 && !recursive && max_source_rows > SPARSE_ORIGIN_ROWS {
                below.filter(|columns| fits(columns))
            } else {
                let prefer_origins = below.is_none()
                    || (arity == 2
                        && all_known
                        && max_source_rows <= SPARSE_ORIGIN_ROWS
                        && below_size.is_none_or(|size| size > SPARSE_ORIGIN_BITS));
                if prefer_origins {
                    let compacted = of_origins().filter(|columns| fits(columns));
                    let direct = below.filter(|columns| fits(columns));
                    match (compacted, direct) {
                        (Some(a), Some(b)) => {
                            if size(&a).unwrap_or(usize::MAX) <= size(&b).unwrap_or(usize::MAX) {
                                Some(a)
                            } else {
                                Some(b)
                            }
                        }
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    }
                } else {
                    below
                        .filter(|columns| fits(columns))
                        .or_else(|| of_origins().filter(|columns| fits(columns)))
                }
            };
            if let Some(columns) = columns
                && let Some(used) = size(&columns)
                && used <= budget
            {
                if used <= left {
                    left -= used;
                    let defer = recursive && used > LAZY_PROMOTE_BITS;
                    bits[number] = Some((columns, defer, false));
                } else {
                    // Past what's allocated up front: only once the relation is dense.
                    deferred_left -= used;
                    bits[number] = Some((columns, true, true));
                }
            }
        }
    }
    compiled
        .arities
        .iter()
        .zip(bits)
        .zip(matrices)
        .map(|((&arity, bits), matrix)| {
            let (table, dense) = match (bits, matrix) {
                (Some((columns, true, dense)), Some(transposed)) => (
                    Table::lazy_matrix(
                        <[Positions; 2]>::try_from(columns).expect("a matrix's two"),
                        transposed,
                    ),
                    dense,
                ),
                (Some((columns, false, _)), Some(transposed)) => (
                    Table::matrix(
                        <[Positions; 2]>::try_from(columns).expect("a matrix's two"),
                        transposed,
                    ),
                    false,
                ),
                (Some((columns, true, dense)), None) => (Table::lazy_bits(arity, columns), dense),
                (Some((columns, false, _)), None) => (Table::new(arity, Some(columns)), false),
                (None, _) => (Table::new(arity, None), false),
            };
            if dense { table.when_dense() } else { table }
        })
        .collect()
}

/// Where a value of a column of a derived relation can come from.
enum Origin {
    /// A column of a store's relation.
    Store {
        predicate: String,
        arity: usize,
        column: usize,
    },
    /// A column of a relation the program derives.
    Derived {
        number: usize,
        column: usize,
    },
    Constant(Value),
}

/// For each column of each relation a program derives, where its values can come from:
/// `None` if a rule makes values of its own, an aggregate's or an expression's.
struct Origins(Vec<Vec<Option<Vec<Origin>>>>);

/// O(1) summary of a derived column's value range and source relation row count, computed
/// from its [`Origins`] and precomputed [`Stored::column_ranges`] without scanning rows.
#[derive(Debug, Clone, Copy, Default)]
struct ColumnSummary {
    range: ColumnRange,
    source_rows: usize,
    known: bool,
}

impl Origins {
    fn of(compiled: &CompiledProgram) -> Self {
        let mut origins: Vec<Vec<Option<Vec<Origin>>>> = compiled
            .arities
            .iter()
            .map(|&arity| (0..arity).map(|_| Some(Vec::new())).collect())
            .collect();
        let mut add = |number: usize, column: usize, origin: Option<Origin>| match (
            origin,
            &mut origins[number][column],
        ) {
            (Some(origin), Some(known)) => known.push(origin),
            (None, known) => *known = None,
            (Some(_), None) => {}
        };
        for stratum in &compiled.strata {
            for (number, tuple) in &stratum.facts {
                for (column, value) in tuple.iter().enumerate() {
                    add(*number, column, Some(Origin::Constant(value.clone())));
                }
            }
            // The store's facts of a relation the program defines start it.
            for (predicate, number) in &stratum.relations {
                let arity = compiled.arities[*number];
                for column in 0..arity {
                    let origin = Origin::Store {
                        predicate: predicate.clone(),
                        arity,
                        column,
                    };
                    add(*number, column, Some(origin));
                }
            }
            for rule in &stratum.rules {
                let terms: Vec<Option<&Projected>> = match &rule.made {
                    Made::Projected(terms) => terms.iter().map(Some).collect(),
                    Made::Aggregated(aggregation) => aggregation
                        .terms
                        .iter()
                        .map(|term| match term {
                            Aggregated::Key(projected) => Some(projected),
                            Aggregated::Of { .. } => None,
                        })
                        .collect(),
                };
                for (column, term) in terms.into_iter().enumerate() {
                    let origin = match term {
                        None => None,
                        Some(Projected::Const(value)) => Some(Origin::Constant(value.clone())),
                        Some(Projected::Slot(slot)) => {
                            // Any column that holds the slot holds every value it takes: a
                            // store's, if one does, whose values are known.
                            let columns = rule.body.columns_of(*slot);
                            let store = columns
                                .iter()
                                .find(|(_, source, _, _)| matches!(source, Source::Store));
                            store
                                .or(columns.first())
                                .map(|&(predicate, source, arity, at)| match source {
                                    Source::Store => Origin::Store {
                                        predicate: predicate.to_owned(),
                                        arity,
                                        column: at,
                                    },
                                    Source::Derived(number) => Origin::Derived {
                                        number: *number,
                                        column: at,
                                    },
                                })
                        }
                    };
                    add(rule.head, column, origin);
                }
            }
        }
        Self(origins)
    }

    /// O(1) summary of the numbers column `column` of relation `number` can hold: whether
    /// every origin is known (no rule computes values of its own or reads prelude facts),
    /// the combined [`ColumnRange`], and the total rows across its store origins.
    fn summary(
        &self,
        number: usize,
        column: usize,
        facts: &NumberedFacts,
        prelude: &InMemoryStorage,
    ) -> ColumnSummary {
        let mut seen = vec![(number, column)];
        let mut next = vec![(number, column)];
        let mut range = ColumnRange::default();
        let mut source_rows = 0_usize;
        while let Some((number, column)) = next.pop() {
            let Some(origins) = &self.0[number][column] else {
                return ColumnSummary::default();
            };
            for origin in origins {
                match origin {
                    Origin::Store {
                        predicate,
                        arity,
                        column,
                    } => {
                        if prelude.has(predicate) {
                            return ColumnSummary::default();
                        }
                        if let Some(stored) = facts.relation(predicate, *arity) {
                            range.merge(stored.column_ranges()[*column]);
                            source_rows = source_rows.saturating_add(stored.rows().len());
                        }
                    }
                    Origin::Derived { number, column } => {
                        if !seen.contains(&(*number, *column)) {
                            seen.push((*number, *column));
                            next.push((*number, *column));
                        }
                    }
                    Origin::Constant(value) => match own_number(value) {
                        Some(number) => range.bound = range.bound.max(number + 1),
                        None => range.has_numbered = true,
                    },
                }
            }
        }
        ColumnSummary {
            range,
            source_rows,
            known: true,
        }
    }

    /// The numbers column `column` of relation `number` can hold, each at a position:
    /// `None` if a rule makes values of its own there, or they span too many numbers.
    fn positions(
        &self,
        number: usize,
        column: usize,
        facts: &NumberedFacts,
        numbering: &mut Numbering,
    ) -> Option<Positions> {
        let mut seen = vec![(number, column)];
        let mut next = vec![(number, column)];
        let mut stored = Vec::new();
        let mut constants = Vec::new();
        while let Some((number, column)) = next.pop() {
            for origin in self.0[number][column].as_ref()? {
                match origin {
                    Origin::Store {
                        predicate,
                        arity,
                        column,
                    } => {
                        if let Some(relation) = facts.relation(predicate, *arity) {
                            stored.push((relation.rows(), *column));
                        }
                    }
                    Origin::Derived { number, column } => {
                        if !seen.contains(&(*number, *column)) {
                            seen.push((*number, *column));
                            next.push((*number, *column));
                        }
                    }
                    Origin::Constant(value) => constants.push(numbering.number(value)),
                }
            }
        }
        let numbers = constants.iter().copied().chain(
            stored
                .iter()
                .flat_map(|(rows, column)| rows.each(0..rows.len()).map(|row| row[*column])),
        );
        Positions::of(numbers, MOST_SPANNED)
    }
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

    /// The number of rows of `predicate` matching `pattern`, using cached grouped indexes
    /// without decoding values.
    fn estimate(
        &mut self,
        predicate: &str,
        pattern: &[Option<Value>],
        numbering: &mut Numbering,
    ) -> usize {
        let Some(at) = self.position(predicate, pattern.len(), numbering) else {
            return 0;
        };
        let stored = &self.relations[at];
        let columns: Vec<usize> = (0..pattern.len())
            .filter(|&column| pattern[column].is_some())
            .collect();
        if columns.is_empty() {
            return stored.rows().len();
        }
        let key: Option<Vec<u32>> = pattern
            .iter()
            .flatten()
            .map(|value| numbering.find(value))
            .collect();
        key.map_or(0, |key| stored.grouped(&columns).count(&key))
    }
}

/// The fewest rows a run reads first, or rows the last round added that it reads, for it
/// to run on more than one core: fewer, and one core finds their solutions sooner than
/// cores could share them out.
const PARALLEL_ROWS: usize = 4096;

/// The fewest rows a run of a head kept by hash or as bits reads first, or the last round
/// added, for cores to share it: their rows are found in the relation's parts and staged
/// part by part after, which costs more than finding a few thousand rows on one core.
const PARALLEL_FOUND_ROWS: usize = 1 << 15;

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

    /// Where a solution holds its key and the number it counts, if it counts one number's
    /// distinct values by a key of one number: what [`Counts`] counts.
    fn counting(&self) -> Option<(usize, usize)> {
        match (self.keys.as_slice(), self.of.as_slice(), &self.distinct) {
            ([Number::Position(key)], [(Aggregate::Count, counted)], None) => {
                Some((*key, *counted))
            }
            _ => None,
        }
    }
}

/// What a key's entry in [`GroupKeys::direct`] holds until a group is its.
const NO_GROUP: u32 = u32::MAX;

/// The groups an aggregating head has found, numbered in the order found, each with its key.
struct GroupKeys {
    /// Each group's key.
    keys: Rows,
    /// Of a key of one column: the group of each number below its length, or [`NO_GROUP`],
    /// found by indexing rather than hashing.
    direct: Vec<u32>,
    /// The most numbers `direct` may grow to hold: every integer below the largest in the
    /// store's rows or the program.
    limit: usize,
    /// The other keys' groups, by hash.
    hashed: HashTable<u32>,
}

impl GroupKeys {
    fn new(arity: usize, limit: u32) -> Self {
        Self {
            keys: Rows::new(arity),
            direct: Vec::new(),
            limit: if arity == 1 { limit as usize } else { 0 },
            hashed: HashTable::new(),
        }
    }

    fn len(&self) -> usize {
        self.keys.len()
    }

    /// The group of `key`, numbering it if it's new: and whether it is.
    #[inline]
    fn group(&mut self, key: &[u32]) -> (u32, bool) {
        if key.is_empty() && !self.keys.is_empty() {
            // No key: one group.
            return (0, false);
        }
        let group = u32::try_from(self.keys.len()).expect("fewer than 2^32 groups");
        if let [number] = *key
            && (number as usize) < self.limit
        {
            let at = number as usize;
            if at >= self.direct.len() {
                let len = (at + 1).max(self.direct.len() * 2).min(self.limit);
                self.direct.resize(len, NO_GROUP);
            }
            if self.direct[at] != NO_GROUP {
                return (self.direct[at], false);
            }
            self.direct[at] = group;
            self.keys.push(key);
            return (group, true);
        }
        let hash = hash_row(key);
        let keys = &self.keys;
        if let Some(&found) = self
            .hashed
            .find(hash, |&other| keys.row(other as usize) == key)
        {
            return (found, false);
        }
        self.keys.push(key);
        let keys = &self.keys;
        self.hashed
            .insert_unique(hash, group, |&other| hash_row(keys.row(other as usize)));
        (group, true)
    }

    /// Each group, in the order of their keys' values.
    fn ordered(&self, numbering: &Numbering) -> Vec<u32> {
        let by_value = |a: &u32, b: &u32| {
            compare_rows(
                self.keys.row(*a as usize),
                self.keys.row(*b as usize),
                numbering,
            )
        };
        if self.limit == 0 {
            let groups = u32::try_from(self.keys.len()).expect("fewer than 2^32 groups");
            let mut order: Vec<u32> = (0..groups).collect();
            order.sort_unstable_by(by_value);
            return order;
        }
        // A group found by indexing is an integer below `limit`, in the order of their
        // numbers, which is their values'. One found by hashing is an integer below 0,
        // before them, or one above them or a string, after.
        let mut hashed: Vec<u32> = self.hashed.iter().copied().collect();
        hashed.sort_unstable_by(by_value);
        let negative = hashed.partition_point(|&group| {
            let number = self.keys.row(group as usize)[0];
            matches!(numbering.value(number).as_ref(), Value::Integer(n) if *n < 0)
        });
        let mut order = Vec::with_capacity(self.keys.len());
        order.extend_from_slice(&hashed[..negative]);
        order.extend(
            self.direct
                .iter()
                .copied()
                .filter(|&group| group != NO_GROUP),
        );
        order.extend_from_slice(&hashed[negative..]);
        order
    }
}

/// How two rows' values compare, a column at a time: integers that are their own numbers
/// compare as their numbers do.
fn compare_rows(a: &[u32], b: &[u32], numbering: &Numbering) -> Ordering {
    for (&a, &b) in a.iter().zip(b) {
        let ordering = if a < NUMBERED && b < NUMBERED {
            a.cmp(&b)
        } else {
            numbering.value(a).cmp(&numbering.value(b))
        };
        if ordering.is_ne() {
            return ordering;
        }
    }
    Ordering::Equal
}

/// How many different numbers each of `groups` groups saw, of `seen`: each a group, in the
/// high half, and a number it saw, in the low.
///
/// The numbers are put together by group, a counting sort, then each group's are sorted,
/// most of them a few, and counted.
fn distinct_counts(seen: &[u64], groups: usize) -> Vec<i64> {
    let group_of = |pair: u64| usize::try_from(pair >> 32).expect("a group below 2^32");
    let mut starts = vec![0_usize; groups + 1];
    for &pair in seen {
        starts[group_of(pair) + 1] += 1;
    }
    for group in 0..groups {
        starts[group + 1] += starts[group];
    }
    let mut next = starts.clone();
    let mut numbers = vec![0_u32; seen.len()];
    for &pair in seen {
        let at = &mut next[group_of(pair)];
        // The low half: the number.
        #[allow(clippy::cast_possible_truncation)]
        let number = pair as u32;
        numbers[*at] = number;
        *at += 1;
    }
    (0..groups)
        .map(|group| {
            let numbers = &mut numbers[starts[group]..starts[group + 1]];
            let distinct = match numbers.len() {
                0 | 1 => numbers.len(),
                _ => {
                    numbers.sort_unstable();
                    1 + numbers.windows(2).filter(|pair| pair[0] != pair[1]).count()
                }
            };
            i64::try_from(distinct).expect("fewer than 2^63 numbers")
        })
        .collect()
}

/// What an aggregating head has folded of a round's solutions so far.
struct Groups<'a> {
    aggregating: &'a Aggregating,
    keys: GroupKeys,
    /// Each group's folds, one per aggregate, in the order of the groups' numbers: a
    /// count's, once the groups are complete.
    folds: Vec<Fold>,
    /// For each aggregate that counts, each group and number it saw, the group in the high
    /// half: empty for the others.
    counted: Vec<Vec<u64>>,
    /// The distinct solutions, if a sum needs them.
    solutions: Option<Keys>,
    key: Vec<u32>,
    solution: Vec<u32>,
}

impl<'a> Groups<'a> {
    /// No groups yet, of `aggregating`'s solutions: a key of one column below `limit` finds
    /// its group by indexing.
    fn new(aggregating: &'a Aggregating, limit: u32) -> Self {
        Self {
            aggregating,
            keys: GroupKeys::new(aggregating.keys.len(), limit),
            folds: Vec::new(),
            counted: vec![Vec::new(); aggregating.of.len()],
            solutions: aggregating
                .distinct
                .as_ref()
                .map(|positions| Keys::new(positions.len())),
            key: Vec::new(),
            solution: Vec::new(),
        }
    }

    fn add(&mut self, batch: &Batch, numbering: &Numbering, predicate: &str) -> Result<()> {
        for row in batch.rows() {
            self.add_solution(row, numbering, predicate)?;
        }
        Ok(())
    }

    /// Adds what `other`, of the same aggregate, grouped of other solutions: its solutions
    /// need not be distinct from its.
    fn merge(&mut self, other: Self) {
        debug_assert!(
            self.aggregating.distinct.is_none(),
            "a sum needs every solution distinct"
        );
        let aggregates = self.aggregating.of.len();
        let mut into = Vec::with_capacity(other.keys.len());
        for group in 0..other.keys.len() {
            let (ours, new) = self.keys.group(other.keys.keys.row(group));
            let theirs = &other.folds[group * aggregates..(group + 1) * aggregates];
            if new {
                self.folds.extend_from_slice(theirs);
            } else {
                let first = ours as usize * aggregates;
                let folds = &mut self.folds[first..first + aggregates];
                for (fold, theirs) in folds.iter_mut().zip(theirs) {
                    fold.merge(*theirs);
                }
            }
            into.push(ours);
        }
        for (counted, theirs) in self.counted.iter_mut().zip(other.counted) {
            counted.extend(theirs.into_iter().map(|pair| {
                let group = into[usize::try_from(pair >> 32).expect("a group below 2^32")];
                (u64::from(group) << 32) | (pair & u64::from(u32::MAX))
            }));
        }
    }

    #[inline]
    fn add_solution(&mut self, row: &[u32], numbering: &Numbering, predicate: &str) -> Result<()> {
        let aggregating = self.aggregating;
        if let (Some(positions), Some(solutions)) = (&aggregating.distinct, &mut self.solutions) {
            self.solution.clear();
            self.solution.extend(positions.iter().map(|&at| row[at]));
            if !solutions.position(&self.solution).1 {
                return Ok(());
            }
        }
        self.key.clear();
        self.key
            .extend(aggregating.keys.iter().map(|number| number.of(row)));
        let (group, new) = self.keys.group(&self.key);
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
            if aggregate == Aggregate::Count {
                self.counted[at].push((u64::from(group) << 32) | u64::from(number));
                continue;
            }
            let integer = if number < NUMBERED {
                i64::from(number)
            } else {
                match numbering.value(number).as_ref() {
                    Value::Integer(integer) => *integer,
                    Value::String(_) => {
                        return Err(Error::InvalidProgram {
                            message: format!(
                                "`{}` in a head of `{predicate}` reads integers",
                                aggregate.as_str()
                            ),
                        });
                    }
                }
            };
            self.folds[first + at].add(integer);
        }
        Ok(())
    }

    /// Stages a row for each group, in the order of their keys' values, unless `table`
    /// has it: or, if `fresh`, the relation is empty and has no other rule, each row, as
    /// no two groups have the same key.
    fn finish(self, numbering: &mut Numbering, table: &Table, staged: &mut Staged, fresh: bool) {
        let rows = self.rows(numbering);
        stage_rows(rows.each(0..rows.len()), table, staged, fresh);
    }

    /// A row for each group, in the order of their keys' values.
    fn rows(mut self, numbering: &mut Numbering) -> Rows {
        let groups = self.keys.len();
        let aggregates = self.aggregating.of.len();
        for (at, seen) in self.counted.iter().enumerate() {
            if self.aggregating.of[at].0 != Aggregate::Count {
                continue;
            }
            for (group, count) in distinct_counts(seen, groups).into_iter().enumerate() {
                self.folds[group * aggregates + at] = Fold::Count(count);
            }
        }
        let order = self.keys.ordered(numbering);
        let mut rows = Rows::new(self.aggregating.terms.len());
        rows.reserve(order.len());
        let mut row = Vec::with_capacity(self.aggregating.terms.len());
        for group in order {
            let group = group as usize;
            let mut key = self.keys.keys.row(group).iter();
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
            rows.push(&row);
        }
        rows
    }
}

/// Stages each of `rows`, unless `table` has it: or, if `fresh`, the relation is empty
/// and has no other rule, each, as no two are the same.
fn stage_rows<'r>(
    rows: impl Iterator<Item = &'r [u32]>,
    table: &Table,
    staged: &mut Staged,
    fresh: bool,
) {
    for row in rows {
        if fresh {
            staged.push_new(row);
        } else {
            staged.stage(table, row);
        }
    }
}

/// The groups of `pipeline`'s solutions, by `aggregating`, a key of one column below
/// `limit` found by indexing: found on every core, each grouping what it finds, then
/// merged, unless a sum needs its solutions distinct.
fn group_solutions<'a>(
    pipeline: &Pipeline,
    context: &Context<'_>,
    aggregating: &'a Aggregating,
    limit: u32,
    predicate: &str,
) -> Result<Groups<'a>> {
    let numbering = context.numbering;
    let parts = pipeline.first_scan(context);
    let blocks = parts.and_then(|first| blocks(first, context.delta.len()));
    let (Some(blocks), None) = (blocks, &aggregating.distinct) else {
        let mut groups = Groups::new(aggregating, limit);
        pipeline.run(context, &mut |batch| {
            groups.add(batch, numbering, predicate)
        })?;
        return Ok(groups);
    };
    let found = blocks
        .into_par_iter()
        .fold(
            || Ok((Groups::new(aggregating, limit), pipeline.batches())),
            |state: Result<_>, block| {
                let (mut groups, mut batches) = state?;
                pipeline.run_part(context, block, &mut batches, &mut |batch| {
                    groups.add(batch, numbering, predicate)
                })?;
                Ok((groups, batches))
            },
        )
        .map(|state| state.map(|(groups, _)| groups))
        .collect::<Result<Vec<_>>>()?;
    let mut found = found.into_iter();
    let mut groups = found
        .next()
        .unwrap_or_else(|| Groups::new(aggregating, limit));
    for other in found {
        groups.merge(other);
    }
    Ok(groups)
}

/// The solutions of `pipeline` for a count by a key of one number at `key`, of the number
/// at `counted`: those whose key is below `limit` put by key, a [`Counts`] for each core
/// that found some; the others grouped as any aggregate's are.
fn count_solutions<'a>(
    pipeline: &Pipeline,
    context: &Context<'_>,
    aggregating: &'a Aggregating,
    (key, counted): (usize, usize),
    limit: u32,
    predicate: &str,
) -> Result<(Vec<Counts>, Groups<'a>)> {
    let numbering = context.numbering;
    let mut others = Groups::new(aggregating, 0);
    let parts = pipeline.first_scan(context);
    if let Some((rows, take)) = pipeline.direct_scan(context)
        && let Some(range) = parts
    {
        let (key_col, counted_col) = (take[key], take[counted]);
        let Some(blocks) = blocks(range.clone(), context.delta.len()) else {
            let mut counts = Counts::new(key_col, counted_col, limit);
            let mut solution = vec![0_u32; take.len()];
            for row in rows.each(range) {
                if !counts.add(row) {
                    for (slot, &col) in solution.iter_mut().zip(take) {
                        *slot = row[col];
                    }
                    others.add_solution(&solution, numbering, predicate)?;
                }
            }
            return Ok((vec![counts], others));
        };
        let found = blocks
            .into_par_iter()
            .fold(
                || {
                    let counts = Counts::new(key_col, counted_col, limit);
                    Ok((counts, Vec::new()))
                },
                |state: Result<_>, block| {
                    let (mut counts, mut rest) = state?;
                    for row in rows.each(block) {
                        if !counts.add(row) {
                            for &col in take {
                                rest.push(row[col]);
                            }
                        }
                    }
                    Ok((counts, rest))
                },
            )
            .collect::<Result<Vec<_>>>()?;
        let width = take.len().max(1);
        let mut counts = Vec::with_capacity(found.len());
        for (core, rest) in found {
            for solution in rest.chunks_exact(width) {
                others.add_solution(solution, numbering, predicate)?;
            }
            counts.push(core);
        }
        return Ok((counts, others));
    }
    let Some(blocks) = parts.and_then(|first| blocks(first, context.delta.len())) else {
        let mut counts = Counts::new(key, counted, limit);
        pipeline.run(context, &mut |batch| {
            for solution in batch.rows() {
                if !counts.add(solution) {
                    others.add_solution(solution, numbering, predicate)?;
                }
            }
            Ok(())
        })?;
        return Ok((vec![counts], others));
    };
    // Each core puts the solutions of the blocks it reads by key; those of the other keys,
    // few, are grouped after, as their order doesn't change their groups.
    let found = blocks
        .into_par_iter()
        .fold(
            || {
                let counts = Counts::new(key, counted, limit);
                Ok((counts, Vec::new(), 0, pipeline.batches()))
            },
            |state: Result<_>, block| {
                let (mut counts, mut rest, mut width, mut batches) = state?;
                pipeline.run_part(context, block, &mut batches, &mut |batch| {
                    for solution in batch.rows() {
                        if !counts.add(solution) {
                            width = solution.len();
                            rest.extend_from_slice(solution);
                        }
                    }
                    Ok(())
                })?;
                Ok((counts, rest, width, batches))
            },
        )
        .map(|state| state.map(|(counts, rest, width, _)| (counts, rest, width)))
        .collect::<Result<Vec<_>>>()?;
    let mut counts = Vec::with_capacity(found.len());
    for (core, rest, width) in found {
        for solution in rest.chunks_exact(width.max(1)) {
            others.add_solution(solution, numbering, predicate)?;
        }
        counts.push(core);
    }
    Ok((counts, others))
}

/// What a rule's head does with its body's solutions.
enum Sink {
    /// Stages a row of these numbers of each solution, with an optional fused loop for
    /// common 1–3 step pipelines.
    Project {
        head: Vec<Number>,
        fused: Option<FusedPlan>,
    },
    Aggregate(Aggregating),
    /// Stages the rows of the head's relation whose first number is `key`'s, the last
    /// round's if `delta`, as rows of `target`'s: for a head that takes whole rows of an
    /// atom of its own relation, which the pipeline doesn't run ([`carried`]).
    Row {
        ends: Ends,
        delta: bool,
        /// How many rows it took whole the last time it ran: `None` before it has.
        taken: Cell<Option<usize>>,
        /// What the pipeline reads the last round's rows' keys first by, if the step that
        /// reads first binds the key: what runs when they're fewer.
        keys: Option<Box<KeysFirst>>,
    },
}

/// A pipeline that reads the first numbers of the rows the last round added first, for a
/// head that takes whole rows of them, and the numbers of its solutions' head rows.
struct KeysFirst {
    pipeline: Pipeline,
    ends: Ends,
}

/// The numbers of the rows a head that takes whole rows of its relation's matrix takes, of
/// a solution: the target's and the key's, or one of them and, for the others, the bits of
/// the row of the matrix the last step of the body reads, which the pipeline doesn't run.
#[derive(Clone, Copy)]
enum Ends {
    /// The key's row is taken into the target's.
    Numbers { target: Number, key: Number },
    /// The rows of the keys the bits are are taken into the target's.
    Keys { target: Number, bits: RowBits },
    /// The key's row is taken into those of the targets the bits are.
    Targets { key: Number, bits: RowBits },
}

/// A row of a matrix whose bits are the keys or the targets of the rows a head takes.
#[derive(Clone, Copy)]
struct RowBits {
    /// The row's first number.
    row: Number,
    /// Whether only what the last round added to it.
    delta: bool,
    /// Whether only the bits of the numbers whose rows the last round added to: for keys
    /// whose rows only that is taken of.
    changed: bool,
}

impl Ends {
    /// Takes the rows of `matrix` that `solution` says to, only what the last round added
    /// to them if `delta`, into `taken`: how many.
    #[inline]
    fn take(self, matrix: &Matrix, solution: &[u32], delta: bool, taken: &mut Taken) -> usize {
        match self {
            Self::Numbers { target, key } => {
                usize::from(taken.take(matrix, target.of(solution), key.of(solution), delta))
            }
            Self::Keys { target, bits } => bits.words(matrix, solution).map_or(0, |words| {
                taken.take_keys(matrix, target.of(solution), words, bits.changed, delta)
            }),
            Self::Targets { key, bits } => bits.words(matrix, solution).map_or(0, |words| {
                taken.take_targets(matrix, words, key.of(solution), delta)
            }),
        }
    }
}

impl RowBits {
    /// The words of the row of `solution`'s number: `None` if it has none.
    #[inline]
    fn words<'m>(self, matrix: &'m Matrix, solution: &[u32]) -> Option<&'m [u64]> {
        let row = matrix.row_of(self.row.of(solution))?;
        if self.delta {
            matrix.delta_row(row)
        } else {
            Some(matrix.row(row))
        }
    }
}

/// How many times fewer than the rows a pipeline reads first the keys of the rows the last
/// round added are for them to be read first: a key is looked up, a row only read.
const KEYS_FIRST: usize = 2;

/// The fewest rows a run took whole for cores to share the run after it: fewer, and one
/// core finds them sooner than cores could share them out.
const PARALLEL_TAKEN: usize = 1 << 14;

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
    /// What every integer that is its own number in the evaluation is below.
    bound: u32,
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
        self.tables[number].chained(columns, self.bound)
    }

    fn matrix(&self, number: usize) -> Option<bool> {
        self.tables[number].as_matrix().map(Matrix::transposed)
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
    /// Whether each relation of the stratum being evaluated is an aggregate's alone, empty
    /// before it: then each row its groups make is new.
    fresh: Vec<bool>,
    /// One past the largest integer that is its own number in the store's rows or the
    /// program's constants.
    bound: u32,
    /// Each plan's pipeline and what its head does, built the first time it runs: by the
    /// plan's address, which its body keeps for as long as the program is compiled.
    pipelines: FxHashMap<usize, (Pipeline, Sink)>,
    /// Optional GPU compute accelerator for eligible dense recursive strata.
    #[cfg(feature = "gpu")]
    gpu: Option<&'e crate::gpu::GpuAccelerator>,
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
        // A relation the program defines starts with the store's facts of it, as with its
        // own: a program adds to what the store holds of a relation.
        for (predicate, number) in &stratum.relations {
            let arity = self.compiled.arities[*number];
            if let Some(stored) = self.store.facts.relation(predicate, arity) {
                let rows = stored.rows();
                for row in rows.each(0..rows.len()) {
                    self.tables[*number].insert(row);
                }
            }
        }
        let recursive = stratum.rules.iter().any(|rule| !rule.recursive.is_empty());
        for &(_, number) in &stratum.relations {
            // A relation an aggregate alone derives, from nothing: its groups' rows are new.
            let mut rules = stratum.rules.iter().filter(|rule| rule.head == number);
            self.fresh[number] = matches!(
                (rules.next(), rules.next()),
                (Some(rule), None) if matches!(rule.made, Made::Aggregated(_))
            ) && self.tables[number].len() == 0;
        }
        if !recursive {
            #[cfg(feature = "gpu")]
            if let Some(gpu) = self.gpu
                && stratum.facts.is_empty()
                && stratum.relations.len() == 1
                && self.fresh[stratum.relations[0].1]
            {
                let Evaluation {
                    tables,
                    store,
                    numbering,
                    ..
                } = self;
                let mut store_relation = |predicate: &str, arity: usize| -> Option<Arc<Stored>> {
                    let at = store.position(predicate, arity, numbering)?;
                    Some(Arc::clone(&store.relations[at]))
                };
                if gpu.try_run_aggregate_stratum(stratum, tables, &mut store_relation) {
                    let (_, number) = stratum.relations[0];
                    self.growing[number] = false;
                    self.staged[number].clear();
                    return Ok(());
                }
            }
            for &(_, number) in &stratum.relations {
                // An aggregate's rows alone are new already.
                self.staged[number].collect(!self.fresh[number]);
            }
        }
        for rule in &stratum.rules {
            self.solve(rule, None)?;
        }
        if !recursive {
            // Each rule ran once: nothing stages into its relations again, so nothing needs
            // to find a row of them by its numbers to stage it.
            for &(_, number) in &stratum.relations {
                self.staged[number].commit_last(&mut self.tables[number]);
                self.growing[number] = false;
                self.tables[number].complete();
            }
            return Ok(());
        }
        let mut added = self.commit(stratum);
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu
            && added.iter().any(|(_, range)| !range.is_empty())
        {
            let Evaluation {
                tables,
                store,
                numbering,
                ..
            } = self;
            let mut store_relation = |predicate: &str, arity: usize| -> Option<Arc<Stored>> {
                let at = store.position(predicate, arity, numbering)?;
                Some(Arc::clone(&store.relations[at]))
            };
            if gpu.try_run_stratum(stratum, &added, tables, &mut store_relation) {
                for &(_, number) in &stratum.relations {
                    self.growing[number] = false;
                    self.staged[number].clear();
                }
                return Ok(());
            }
        }
        while added.iter().any(|(_, range)| !range.is_empty()) {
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
            self.staged[number].stage_matrix(&self.tables[number]);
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
                let was_matrix = self.tables[number].as_matrix().is_some();
                let range = self.staged[number].commit(&mut self.tables[number]);
                if !range.is_empty() {
                    self.tables[number].maybe_promote(range.clone());
                }
                let is_matrix = self.tables[number].as_matrix().is_some();
                if is_matrix != was_matrix {
                    if is_matrix {
                        self.staged[number].stage_matrix(&self.tables[number]);
                    }
                    // Either a deferred matrix just promoted or an existing matrix overflowed:
                    // rebuild pipelines for the new representation.
                    self.pipelines.clear();
                }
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
            (Source::Store, _) => self.store.estimate(predicate, pattern, &mut self.numbering),
        }
    }

    /// Stages the head rows `rule`'s body gives, with the atom at `delta` reading only
    /// that range of its relation's rows.
    fn solve(&mut self, rule: &CompiledRule, delta: Option<(usize, Range<usize>)>) -> Result<()> {
        let compiled = self.compiled;
        let delta_rows = delta.as_ref().map(|(_, range)| range.len());
        // An atom the head takes whole rows of runs last, as the sink.
        let last = self.tables[rule.head]
            .as_matrix()
            .and_then(|matrix| carried(rule, matrix.transposed()));
        let plan = rule.body.plan(
            delta.as_ref().map(|(at, _)| *at),
            last,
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
            Sink::Project { head, fused } => {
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
                let Some(blocks) = parts
                    .clone()
                    .filter(|first| first.len().max(delta) >= PARALLEL_FOUND_ROWS)
                    .and_then(|first| blocks(first, delta))
                else {
                    if let (Some(fused), Some(first)) = (fused, parts) {
                        pipeline.run_fused_part(fused, &context, first, &mut |row| {
                            staged.stage(table, row);
                        });
                        return Ok(());
                    }
                    return pipeline.run(&context, &mut |batch| {
                        project(batch, staged, &mut row);
                        Ok(())
                    });
                };
                if let Some(matrix) = table.as_matrix() {
                    // Cores find the rows: the round's commit sets their bits, a part of the
                    // matrix on each core.
                    let taken = if let Some(fused) = fused {
                        blocks
                            .into_par_iter()
                            .fold(Taken::default, |mut taken, block| {
                                pipeline.run_fused_part(fused, &context, block, &mut |row| {
                                    taken.push(matrix, row);
                                });
                                taken
                            })
                            .collect::<Vec<_>>()
                    } else {
                        blocks
                            .into_par_iter()
                            .fold(
                                || Ok((Taken::default(), pipeline.batches(), row.clone())),
                                |state: Result<_>, block| {
                                    let (mut taken, mut batches, mut row) = state?;
                                    pipeline.run_part(
                                        &context,
                                        block,
                                        &mut batches,
                                        &mut |batch| {
                                            for solution in batch.rows() {
                                                row.clear();
                                                row.extend(
                                                    head.iter().map(|number| number.of(solution)),
                                                );
                                                taken.push(matrix, &row);
                                            }
                                            Ok(())
                                        },
                                    )?;
                                    Ok((taken, batches, row))
                                },
                            )
                            .map(|state| state.map(|(taken, _, _)| taken))
                            .collect::<Result<Vec<_>>>()?
                    };
                    staged.add_taken(taken);
                    return Ok(());
                }
                // Relations are read-only while cores find a round's rows: each drops the
                // rows its relation has and puts the others by the part of the relation
                // they're in. Then a core stages each part, reading every core's rows of
                // it in the order of their blocks, and the parts are staged in order.
                let arity = head.len();
                let parts = table.parts(rayon::current_num_threads() * 4);
                let found = if let Some(fused) = fused {
                    blocks
                        .into_par_iter()
                        .fold(
                            || Candidates::new(arity, parts.count()),
                            |mut found, block| {
                                pipeline.run_fused_part(fused, &context, block, &mut |row| {
                                    table.find(&parts, &mut found, row);
                                });
                                found
                            },
                        )
                        .collect::<Vec<_>>()
                } else {
                    blocks
                        .into_par_iter()
                        .fold(
                            || {
                                let found = Candidates::new(arity, parts.count());
                                Ok((found, pipeline.batches(), Vec::with_capacity(arity)))
                            },
                            |state: Result<_>, block| {
                                let (mut found, mut batches, mut row) = state?;
                                pipeline.run_part(&context, block, &mut batches, &mut |batch| {
                                    for solution in batch.rows() {
                                        row.clear();
                                        row.extend(head.iter().map(|number| number.of(solution)));
                                        table.find(&parts, &mut found, &row);
                                    }
                                    Ok(())
                                })?;
                                Ok((found, batches, row))
                            },
                        )
                        .map(|state| state.map(|(found, _, _)| found))
                        .collect::<Result<Vec<_>>>()?
                };
                let before = &*staged;
                let staged_parts: Vec<Staged> = (0..parts.count())
                    .into_par_iter()
                    .map(|part| {
                        let mut part_staged = Staged::new(arity);
                        part_staged.collect(before.collects());
                        for found in &found {
                            for row in found.rows(part) {
                                part_staged.stage_found(table, before, row);
                            }
                        }
                        part_staged
                    })
                    .collect();
                for found in &found {
                    staged.extend_unique(found.unique());
                }
                for part in staged_parts {
                    staged.absorb_part(table, part);
                }
                Ok(())
            }
            Sink::Aggregate(aggregating) if self.bound > 0 && aggregating.counting().is_some() => {
                let predicate = &compiled.predicates[rule.head];
                let counting = aggregating.counting().expect("a count by one key");
                let (counts, others) = count_solutions(
                    pipeline,
                    &context,
                    aggregating,
                    counting,
                    self.bound,
                    predicate,
                )?;
                let key_first = matches!(aggregating.terms.first(), Some(Term::Key));
                let key_at = usize::from(!key_first);
                let row = |key, count| {
                    if key_first {
                        [key, count]
                    } else {
                        [count, key]
                    }
                };
                let (mut counted, largest) = Counts::finish(&counts, row);
                drop(counts);
                if largest > 0 && largest < NUMBERED {
                    self.bound = self.bound.max(largest + 1);
                }
                let numbering = &mut self.numbering;
                if largest >= NUMBERED {
                    // A count past the integers that are their own numbers is numbered.
                    for row in counted
                        .iter_mut()
                        .flat_map(|rows| rows.as_chunks_mut::<2>().0)
                    {
                        let count = &mut row[1 - key_at];
                        if *count >= NUMBERED {
                            *count = numbering.number(&Value::Integer(i64::from(*count)));
                        }
                    }
                }
                let others = others.rows(numbering);
                let fresh = self.fresh[rule.head];
                // Keys below the limit are integers in their numbers' order; the others,
                // in their values' order, are integers below 0, before them, or integers
                // above them or strings, after.
                let negative = (0..others.len())
                    .take_while(|&at| {
                        let key = others.row(at)[key_at];
                        matches!(numbering.value(key).as_ref(), Value::Integer(n) if *n < 0)
                    })
                    .count();
                stage_rows(others.each(0..negative), table, staged, fresh);
                for rows in &counted {
                    if fresh {
                        staged.push_new_rows(rows, rows.len() / 2);
                    } else {
                        let (pairs, _) = rows.as_chunks::<2>();
                        stage_rows(pairs.iter().map(|row| &row[..]), table, staged, false);
                    }
                }
                stage_rows(others.each(negative..others.len()), table, staged, fresh);
                Ok(())
            }
            Sink::Aggregate(aggregating) => {
                let predicate = &compiled.predicates[rule.head];
                let groups =
                    group_solutions(pipeline, &context, aggregating, self.bound, predicate)?;
                let fresh = self.fresh[rule.head];
                groups.finish(&mut self.numbering, table, staged, fresh);
                Ok(())
            }
            Sink::Row {
                ends,
                delta,
                taken: before,
                keys,
            } => {
                let (ends, delta) = (*ends, *delta);
                let matrix = table
                    .as_matrix()
                    .expect("a head that takes whole rows keeps a matrix");
                let parts = pipeline.first_scan(&context);
                if let Some(keys) = keys
                    && let Some(first) = &parts
                    && matrix.changed_rows() * KEYS_FIRST < first.len()
                {
                    let taken = staged.taken();
                    let mut took = 0;
                    keys.pipeline.run(&context, &mut |batch| {
                        for solution in batch.rows() {
                            took += keys.ends.take(matrix, solution, delta, taken);
                        }
                        Ok(())
                    })?;
                    before.set(Some(took));
                    return Ok(());
                }
                let blocks = parts.and_then(|first| blocks(first, context.delta.len()));
                let Some(blocks) =
                    blocks.filter(|_| before.get().is_none_or(|taken| taken >= PARALLEL_TAKEN))
                else {
                    let taken = staged.taken();
                    let mut took = 0;
                    pipeline.run(&context, &mut |batch| {
                        for solution in batch.rows() {
                            took += ends.take(matrix, solution, delta, taken);
                        }
                        Ok(())
                    })?;
                    before.set(Some(took));
                    return Ok(());
                };
                // Cores find the rows to take: the round's commit ORs them, a part of the
                // matrix on each core. A core reads a few blocks at once: each it starts
                // takes rows anew.
                let at_once = blocks.len().div_ceil(rayon::current_num_threads() * 2);
                let taken = blocks
                    .into_par_iter()
                    .with_min_len(at_once)
                    .fold(
                        || Ok((Taken::default(), pipeline.batches())),
                        |state: Result<_>, block| {
                            let (mut taken, mut batches) = state?;
                            pipeline.run_part(&context, block, &mut batches, &mut |batch| {
                                for solution in batch.rows() {
                                    ends.take(matrix, solution, delta, &mut taken);
                                }
                                Ok(())
                            })?;
                            Ok((taken, batches))
                        },
                    )
                    .map(|state| state.map(|(taken, _)| taken))
                    .collect::<Result<Vec<_>>>()?;
                before.set(Some(taken.iter().map(Taken::len).sum()));
                staged.add_taken(taken);
                Ok(())
            }
        }
    }

    /// The pipeline of `plan`, `rule`'s, and what its head does with its solutions.
    fn build(&mut self, rule: &CompiledRule, plan: &body::Plan) -> (Pipeline, Sink) {
        if let Some(built) = self.build_row(rule, plan) {
            return built;
        }
        let mut resolver = Resolver {
            store: &mut self.store,
            tables: &mut self.tables,
            numbering: &mut self.numbering,
            growing: &self.growing,
            bound: self.bound,
        };
        let pipeline = Pipeline::new(plan, &sink_slots(&rule.made), &mut resolver);
        let sink = match &rule.made {
            Made::Projected(terms) => {
                let head: Vec<Number> = terms
                    .iter()
                    .map(|term| match term {
                        Projected::Slot(slot) => Number::Position(pipeline.position(*slot)),
                        Projected::Const(value) => Number::Constant(self.numbering.number(value)),
                    })
                    .collect();
                let positions: Vec<Option<usize>> = head
                    .iter()
                    .map(|number| match number {
                        Number::Position(at) => Some(*at),
                        Number::Constant(_) => None,
                    })
                    .collect();
                let consts: Vec<u32> = head
                    .iter()
                    .map(|number| match number {
                        Number::Position(_) => 0,
                        Number::Constant(value) => *value,
                    })
                    .collect();
                let fused = pipeline.fused_project(&positions, &consts);
                Sink::Project { head, fused }
            }
            Made::Aggregated(aggregation) => Sink::Aggregate(Aggregating::new(
                aggregation,
                &pipeline,
                &mut self.numbering,
            )),
        };
        (pipeline, sink)
    }

    /// The pipeline of `plan`'s steps but the last, and a sink that takes whole rows of
    /// what that one reads: if it's the atom `rule`'s head takes them of ([`carried`]).
    fn build_row(&mut self, rule: &CompiledRule, plan: &body::Plan) -> Option<(Pipeline, Sink)> {
        let transposed = self.tables[rule.head].as_matrix()?.transposed();
        // Only the atom the plan was made to run last: another that happens to may hold a
        // number the head reads otherwise, as `r(X, X) :- r(1, X)` does.
        carried(rule, transposed)?;
        let Made::Projected(terms) = &rule.made else {
            return None;
        };
        let [t0, t1] = terms.as_slice() else {
            return None;
        };
        let (target_term, carried_term) = if transposed { (t1, t0) } else { (t0, t1) };
        let Projected::Slot(slot) = carried_term else {
            return None;
        };
        let (
            body::Step::Scan {
                atom,
                exists: false,
            },
            steps,
        ) = plan.steps().split_last()?
        else {
            return None;
        };
        let [a0, a1] = atom.args.as_slice() else {
            return None;
        };
        let (key, carried_arg) = if transposed { (a1, a0) } else { (a0, a1) };
        let body::Arg::Bind(carried_slot) = carried_arg else {
            return None;
        };
        if atom.source != Source::Derived(rule.head) || carried_slot != slot {
            return None;
        }
        let mut sink = Vec::new();
        if let Projected::Slot(target) = target_term {
            sink.push(*target);
        }
        match key {
            body::Arg::Bound(key) => sink.push(*key),
            body::Arg::Const(_) => {}
            _ => return None,
        }
        let key_col = usize::from(transposed);
        // Of the rows the last round added, most keys have none: a key is tested as soon as
        // it's bound, or, if the last step binds it from a row's bits, those bits are only
        // the keys that have some.
        let exists = atom.delta.then(|| atom.key_exists(key_col));
        let mut ordered: Vec<&body::Step> = steps.iter().collect();
        let mut masked = None;
        let binding = match key {
            body::Arg::Bound(key) => steps.iter().position(|step| {
                match step {
                body::Step::Scan { atom, .. } => atom.args.iter().any(|arg| {
                    matches!(arg, body::Arg::Bind(slot) | body::Arg::Key(slot, _) if slot == key)
                }),
                body::Step::Not(_) | body::Step::Test { .. } => false,
            }
            }),
            _ => None,
        };
        match (&exists, key, binding) {
            (Some(exists), body::Arg::Const(_), _) => ordered.insert(0, exists),
            (Some(exists), body::Arg::Bound(_), Some(at)) if at + 1 < steps.len() => {
                ordered.insert(at + 1, exists);
            }
            (Some(_), body::Arg::Bound(key), Some(_)) => masked = Some(*key),
            _ => {}
        }
        // The step that reads first binds the key: the last round's rows' keys, read
        // first, may be fewer than what it reads, and it reads by the key then.
        let keys_first = match (atom.delta, key, binding) {
            (true, body::Arg::Bound(slot), Some(0)) => {
                atom.key_numbers(key_col).zip(steps[0].with_bound(*slot))
            }
            _ => None,
        };
        let target_slot = match target_term {
            Projected::Slot(slot) => Some(*slot),
            Projected::Const(_) => None,
        };
        let key_slot = match key {
            body::Arg::Bound(slot) => Some(*slot),
            _ => None,
        };
        let mut resolver = Resolver {
            store: &mut self.store,
            tables: &mut self.tables,
            numbering: &mut self.numbering,
            growing: &self.growing,
            bound: self.bound,
        };
        // A last step that reads a row of the head's matrix whose bits are the keys or the
        // targets isn't run: the sink reads the bits, with no solution made for each.
        let mut build = |ordered: &[&body::Step], masked: Option<usize>| {
            let fused = match ordered.split_last() {
                Some((
                    body::Step::Scan {
                        atom: read,
                        exists: false,
                    },
                    before,
                )) if !before.is_empty() && read.source == Source::Derived(rule.head) => {
                    let matched = match (transposed, read.args.as_slice()) {
                        (
                            false,
                            [
                                row @ (body::Arg::Bound(_) | body::Arg::Const(_)),
                                body::Arg::Bind(bits),
                            ],
                        )
                        | (
                            true,
                            [
                                body::Arg::Bind(bits),
                                row @ (body::Arg::Bound(_) | body::Arg::Const(_)),
                            ],
                        ) => Some((row, bits)),
                        _ => None,
                    };
                    matched.and_then(|(row, bits)| {
                        match (Some(*bits) == key_slot, Some(*bits) == target_slot) {
                            (true, false) => Some((true, row.clone(), read.delta)),
                            (false, true) => Some((false, row.clone(), read.delta)),
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            if let Some((keys, row, read_delta)) = fused {
                let mut reads: Vec<usize> = if keys { target_slot } else { key_slot }
                    .into_iter()
                    .collect();
                if let body::Arg::Bound(slot) = row {
                    reads.push(slot);
                }
                let before = &ordered[..ordered.len() - 1];
                let pipeline = Pipeline::of_steps(before, plan.slots(), &reads, &mut resolver);
                return (pipeline, Some((keys, row, read_delta)));
            }
            let mut pipeline = Pipeline::of_steps(ordered, plan.slots(), &sink, &mut resolver);
            if let Some(key) = masked {
                pipeline.only_changed(rule.head, key, transposed);
            }
            (pipeline, None)
        };
        let (pipeline, fused) = build(&ordered, masked);
        let keys_first = keys_first.map(|(keys, read)| {
            let mut ordered = vec![&keys, &read];
            ordered.extend(&steps[1..]);
            build(&ordered, None)
        });
        let numbering = &mut self.numbering;
        let mut ends = |pipeline: &Pipeline, fused: Option<(bool, body::Arg, bool)>| {
            let mut number = |arg: &body::Arg| match arg {
                body::Arg::Bound(slot) => Number::Position(pipeline.position(*slot)),
                body::Arg::Const(value) => Number::Constant(numbering.number(value)),
                _ => unreachable!("a number bound before, or a constant"),
            };
            let target = match target_term {
                Projected::Slot(slot) => body::Arg::Bound(*slot),
                Projected::Const(value) => body::Arg::Const(value.clone()),
            };
            match fused {
                None => Ends::Numbers {
                    target: number(&target),
                    key: number(key),
                },
                Some((true, row, read_delta)) => Ends::Keys {
                    target: number(&target),
                    bits: RowBits {
                        row: number(&row),
                        delta: read_delta,
                        // Only keys whose rows the last round added to have any of it.
                        changed: atom.delta && !read_delta,
                    },
                },
                Some((false, row, read_delta)) => Ends::Targets {
                    key: number(key),
                    bits: RowBits {
                        row: number(&row),
                        delta: read_delta,
                        changed: false,
                    },
                },
            }
        };
        let main = ends(&pipeline, fused);
        let keys = keys_first.map(|(pipeline, fused)| {
            let ends = ends(&pipeline, fused);
            Box::new(KeysFirst { pipeline, ends })
        });
        let delta = atom.delta;
        let taken = Cell::new(None);
        Some((
            pipeline,
            Sink::Row {
                ends: main,
                delta,
                taken,
                keys,
            },
        ))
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

    #[test]
    fn rules_that_take_whole_rows_derive_what_a_row_at_a_time_does() {
        let mut state = 0x2545_f491_u64;
        let mut next = |below: i64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as i64
        };
        let pairs = |next: &mut dyn FnMut(i64) -> i64, count: usize, below: i64| {
            (0..count)
                .map(|_| vec![Value::integer(next(below)), Value::integer(next(below))])
                .collect::<Vec<FactTuple>>()
        };
        let mut facts: Vec<(String, Vec<FactTuple>)> = vec![
            ("addressOf".to_owned(), pairs(&mut next, 60, 400)),
            ("assign".to_owned(), pairs(&mut next, 500, 400)),
            ("load".to_owned(), pairs(&mut next, 80, 400)),
            ("store".to_owned(), pairs(&mut next, 80, 400)),
            ("edge".to_owned(), pairs(&mut next, 300, 200)),
            ("start".to_owned(), vec![vec![Value::integer(11)]]),
            (
                "hub".to_owned(),
                vec![vec![Value::integer(5)], vec![Value::integer(6)]],
            ),
        ];
        // A row whose second number has no position, and one whose first has none.
        let mut seed = pairs(&mut next, 40, 50);
        seed.push(vec![Value::integer(3), Value::string("far")]);
        let mut link = pairs(&mut next, 60, 50);
        link.push(vec![Value::string("near"), Value::integer(3)]);
        facts.push(("seed".to_owned(), seed));
        facts.push(("link".to_owned(), link));
        let storage = InMemoryStorage::from_facts(facts);
        let program = parse_program(
            "pointsTo(P, A) :- addressOf(P, A).\n\
             pointsTo(P, A) :- assign(P, Q), pointsTo(Q, A).\n\
             pointsTo(P, A) :- load(P, Q), pointsTo(Q, R), pointsTo(R, A).\n\
             pointsTo(R, A) :- store(P, Q), pointsTo(P, R), pointsTo(Q, A).\n\
             reach(X, Z) :- edge(X, Z).\n\
             reach(X, Z) :- edge(X, Y), reach(Y, Z).\n\
             reach(X, Z) :- reach(3, Z), start(X).\n\
             reach(7, Z) :- hub(Y), reach(Y, Z).\n\
             reach(Z, Z) :- reach(3, Z).\n\
             mixed(X, A) :- seed(X, A).\n\
             mixed(X, A) :- link(X, Y), mixed(Y, A).",
        )
        .unwrap();
        let numbered = evaluate(&program, &storage, None).unwrap();
        let values = evaluate(&program, &Values(storage), None).unwrap();
        for predicate in ["pointsTo", "reach", "mixed"] {
            let tuples = numbered.tuples(predicate);
            let distinct: BTreeSet<&FactTuple> = tuples.iter().collect();
            assert_eq!(distinct.len(), tuples.len(), "{predicate}: each tuple once");
            let expected: BTreeSet<&FactTuple> = values.tuples(predicate).iter().collect();
            assert_eq!(distinct, expected, "{predicate}");
        }
        assert!(numbered.len("pointsTo") > 1_000, "rounds that find rows");
        let far = vec![Value::string("near"), Value::string("far")];
        assert!(numbered.tuples("mixed").contains(&far));
    }

    #[test]
    fn aggregates_over_numbers_answer_as_over_values_in_the_same_order() {
        let keys = [
            Value::integer(-5),
            Value::integer(3),
            Value::integer(0),
            Value::integer(1 << 40),
            Value::string("b"),
            Value::string("a"),
            Value::integer(70_000),
        ];
        let mut facts: Vec<FactTuple> = Vec::new();
        for (at, key) in keys.iter().enumerate() {
            for n in 0..=at as i64 {
                let row = vec![key.clone(), Value::integer(n % 3), Value::integer(n - 2)];
                // The same row twice: a count counts its value once.
                facts.push(row.clone());
                facts.push(row);
            }
        }
        let storage = InMemoryStorage::from_facts([("item".to_owned(), facts)]);
        let program = parse_program(
            "kinds(K, count(V)) :- item(K, V, _).\n\
             total(K, sum(W)) :- item(K, _, W).\n\
             least(K, min(W)) :- item(K, _, W).\n\
             most(max(W)) :- item(_, _, W).\n\
             pairs(K, V, count(W)) :- item(K, V, W).",
        )
        .unwrap();
        let numbered = evaluate(&program, &storage, None).unwrap();
        let values = evaluate(&program, &Values(storage), None).unwrap();
        for predicate in ["kinds", "total", "least", "most", "pairs"] {
            assert_eq!(
                numbered.tuples(predicate),
                values.tuples(predicate),
                "{predicate}"
            );
        }
        assert_eq!(
            numbered.tuples("kinds")[0],
            vec![Value::integer(-5), Value::integer(1)],
            "a negative key first"
        );
    }

    #[test]
    fn aggregates_found_on_every_core_answer_as_on_one() {
        // Enough rows for cores to share them, some twice, with keys of every kind.
        let mut facts: Vec<FactTuple> = Vec::new();
        for n in 0..30_000_i64 {
            let key = match n % 5 {
                0 => Value::integer(-(n % 7)),
                1 => Value::string(format!("k{}", n % 11)),
                2 => Value::integer((1 << 40) + n % 3),
                _ => Value::integer(n % 2_000),
            };
            let row = vec![key, Value::integer(n % 13), Value::integer(n % 17 - 8)];
            if n % 3 == 0 {
                facts.push(row.clone());
            }
            facts.push(row);
        }
        let storage = InMemoryStorage::from_facts([("item".to_owned(), facts)]);
        let program = parse_program(
            "kinds(K, count(V)) :- item(K, V, _).\n\
             counted(count(V), K) :- item(K, V, _).\n\
             least(K, min(W)) :- item(K, _, W).\n\
             most(K, max(W)) :- item(K, _, W).\n\
             every(count(V)) :- item(_, V, _).\n\
             spread(K, V, count(W)) :- item(K, V, W).\n\
             total(K, sum(W)) :- item(K, _, W).",
        )
        .unwrap();
        let numbered = evaluate(&program, &storage, None).unwrap();
        let values = evaluate(&program, &Values(storage), None).unwrap();
        for predicate in [
            "kinds", "counted", "least", "most", "every", "spread", "total",
        ] {
            assert_eq!(
                numbered.tuples(predicate),
                values.tuples(predicate),
                "{predicate}"
            );
        }
        assert!(numbered.len("kinds") > 800, "keys of every kind");
    }

    #[test]
    fn sparse_and_string_binary_predicates_do_not_allocate_megabyte_bitsets() {
        use super::{Numbering, bound, tables};
        use std::sync::Arc;

        // Mirrors an AST store for a 14k-node file where individual rules touch tiny or
        // string-keyed predicates, or only a subset of strata via `wanted`.
        let mut builder = crate::NumberedFactsBuilder::new();
        let file = builder.str("crates/core/flags/defs.rs");
        let kind = builder.str("ident");
        for id in 0..14_000_u32 {
            let n = builder.u32(id);
            let line = builder.u32(id % 500 + 1);
            builder.push("rust_node", &[n, kind, line]);
        }
        for i in 0..173_u32 {
            let line = builder.u32(i * 3 + 1);
            let text = builder.str("// banner");
            builder.push("rust_comment", &[file, line, text]);
        }
        // Sparse recursive graph: 200 edges drawn from the 14,000-node ID space.
        for i in 0..200_u32 {
            let from = builder.u32(i * 67);
            let to = builder.u32((i + 1) * 67);
            builder.push("block_parent", &[from, to]);
        }
        let storage = InMemoryStorage::from_numbered(builder.finish());
        let facts = storage.numbered().expect("numbered");
        let env = crate::DatafoxEnvironment::new();

        // 1. Non-recursive string-keyed binary predicate over 173 comments (unrelated to rust_node).
        let comment_rule =
            parse_program("header(F, L) :- rust_comment(F, L, _).").expect("comment rule");
        let compiled = env.compiled(&comment_rule).expect("compiled");
        let scoped_bound = bound(&compiled, facts, None);
        assert_eq!(
            scoped_bound,
            172 * 3 + 2,
            "bound ignores unrelated rust_node"
        );
        let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
        let built = tables(&compiled, facts, None, scoped_bound, &mut numbering);
        assert!(
            built[0].bits_bytes() <= 1024,
            "header bitset should be tiny, got {} bytes",
            built[0].bits_bytes()
        );
        let derived = evaluate(&comment_rule, &storage, None).expect("eval");
        assert_eq!(derived.len("header"), 173);

        // 2. Non-recursive empty binary predicate (`rust_static` has 0 rows).
        let empty_rule = parse_program("found(F, L) :- rust_static(F, L).").expect("empty rule");
        let compiled = env.compiled(&empty_rule).expect("compiled");
        let scoped_bound = bound(&compiled, facts, None);
        assert_eq!(scoped_bound, 0);
        let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
        let built = tables(&compiled, facts, None, scoped_bound, &mut numbering);
        assert_eq!(built[0].bits_bytes(), 0);
        let derived = evaluate(&empty_rule, &storage, None).expect("eval");
        assert_eq!(derived.len("found"), 0);

        // 3. Non-recursive integer binary predicate referencing 14k rust_node: capped at 64 KiB.
        let int_pair =
            parse_program("pair(A, B) :- rust_node(A, _, L), rust_node(B, _, L), A < B, L < 2.")
                .expect("pair rule");
        let compiled = env.compiled(&int_pair).expect("compiled");
        let scoped_bound = bound(&compiled, facts, None);
        let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
        let built = tables(&compiled, facts, None, scoped_bound, &mut numbering);
        assert!(
            built[0].bits_bytes() <= 64 * 1024,
            "non-recursive pair bitset exceeded 64 KiB: {} bytes",
            built[0].bits_bytes()
        );

        // 4. Sparse recursive binary predicate over 200 edges from 0..14,000 ID space:
        // compacts via origins (~20 KiB instead of 23 MiB).
        let sparse_rec = parse_program(
            "anc(A, B) :- block_parent(A, B).\n\
             anc(A, C) :- anc(A, B), block_parent(B, C).\n",
        )
        .expect("sparse_rec");
        let compiled = env.compiled(&sparse_rec).expect("compiled");
        let scoped_bound = bound(&compiled, facts, None);
        let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
        let built = tables(&compiled, facts, None, scoped_bound, &mut numbering);
        assert!(
            built[0].bits_bytes() <= 64 * 1024,
            "sparse recursive bitset should compact via origins, got {} bytes",
            built[0].bits_bytes()
        );
        let derived = evaluate(&sparse_rec, &storage, None).expect("eval");
        assert_eq!(derived.len("anc"), 200 * 201 / 2);

        // 5. Unwanted strata allocate 0 bytes of bitsets.
        let multi = parse_program(
            "big(A, B) :- rust_node(A, _, _), rust_node(B, _, _).\n\
             small(F, L) :- rust_comment(F, L, _).\n",
        )
        .expect("multi");
        let compiled = env.compiled(&multi).expect("compiled");
        let needed = multi.needed(["small"]);
        let scoped_bound = bound(&compiled, facts, Some(&needed));
        assert_eq!(scoped_bound, 172 * 3 + 2);
        let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
        let built = tables(
            &compiled,
            facts,
            Some(&needed),
            scoped_bound,
            &mut numbering,
        );
        let big_idx = compiled
            .predicates
            .iter()
            .position(|name| name == "big")
            .expect("big");
        assert_eq!(built[big_idx].bits_bytes(), 0);
    }

    #[test]
    fn recursive_ast_walks_defer_megabyte_bitsets_and_dense_closures_promote_correctly() {
        use super::{Numbering, bound, tables};
        use std::sync::Arc;

        // 14k-node AST where every node has a parent, plus sparse recursive rules
        // (0 rows like `glob_parent`, ~100 rows like `rust_around`).
        let mut builder = crate::NumberedFactsBuilder::new();
        let ident = builder.str("Ident");
        let loop_kind = builder.str("Loop");
        let fn_kind = builder.str("Fn");
        for id in 1..=14_000_u32 {
            let n = builder.u32(id);
            let parent = builder.u32(id / 2);
            let kind = if id % 500 == 0 {
                loop_kind
            } else if id % 100 == 0 {
                fn_kind
            } else {
                ident
            };
            builder.push("rust_node", &[n, kind]);
            builder.push("rust_parent", &[n, parent]);
        }
        let storage = InMemoryStorage::from_numbered(builder.finish());
        let facts = storage.numbered().expect("numbered");
        let env = crate::DatafoxEnvironment::new();

        // 1. Recursive rule over 14k dense IDs that derives 0 rows (`UseGlob` absent):
        // defers the 23.1 MiB bitset -> 0 bytes allocated!
        let empty_rec = parse_program(
            "glob_parent(G, P) :- rust_node(G, \"UseGlob\"), rust_parent(G, P).\n\
             glob_parent(G, P) :- glob_parent(G, M), rust_node(M, \"UseGroup\"), rust_parent(M, P).\n",
        )
        .expect("empty_rec");
        let compiled = env.compiled(&empty_rec).expect("compiled");
        let scoped = bound(&compiled, facts, None);
        let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
        let built = tables(&compiled, facts, None, scoped, &mut numbering);
        assert_eq!(built[0].bits_bytes(), 0, "deferred before round 0");
        assert_eq!(
            evaluate(&empty_rec, &storage, None)
                .expect("eval")
                .len("glob_parent"),
            0
        );

        // 2. Sparse recursive walk (`rust_around`: ~28 seeds, shallow tree depth <= 14):
        // stays in hash table, exact answers match value-tuple evaluator.
        let around = parse_program(
            "around(X, X) :- rust_node(X, \"Loop\").\n\
             around(X, A) :- around(X, M), rust_parent(M, A), !rust_node(A, \"Fn\").\n",
        )
        .expect("around");
        let compiled = env.compiled(&around).expect("compiled");
        let scoped = bound(&compiled, facts, None);
        let mut numbering = Numbering::new(Arc::clone(facts.dictionary()));
        let built = tables(&compiled, facts, None, scoped, &mut numbering);
        assert_eq!(built[0].bits_bytes(), 0, "deferred before round 0");
        let dense_around = evaluate(&around, &storage, None).expect("dense around");
        let value_around = evaluate(&around, &Values(storage.clone()), None).expect("value around");
        assert!(dense_around.len("around") > 28 && dense_around.len("around") < 1000);
        assert_eq!(dense_around.tuples("around"), value_around.tuples("around"));

        // 3. Dense recursive Matrix promotion (>1,000 rows after round 0, >64 KiB planned):
        // starts deferred (0 bytes up front), promotes to Matrix, and matches Values exactly.
        let mut ptr_builder = crate::NumberedFactsBuilder::new();
        for i in 0..1_200_u32 {
            let v = ptr_builder.u32(i);
            let obj = ptr_builder.u32(i % 600);
            ptr_builder.push("alloc", &[v, obj]);
        }
        for i in 0..1_100_u32 {
            let dst = ptr_builder.u32(i + 100);
            let src = ptr_builder.u32(i);
            ptr_builder.push("assign", &[dst, src]);
        }
        let ptr_storage = InMemoryStorage::from_numbered(ptr_builder.finish());
        let ptr_facts = ptr_storage.numbered().expect("ptr facts");
        let pts = parse_program(
            "points_to(P, A) :- alloc(P, A).\n\
             points_to(P, A) :- assign(P, Q), points_to(Q, A).\n",
        )
        .expect("pts");
        let compiled = env.compiled(&pts).expect("compiled pts");
        let scoped = bound(&compiled, ptr_facts, None);
        let mut numbering = Numbering::new(Arc::clone(ptr_facts.dictionary()));
        let built = tables(&compiled, ptr_facts, None, scoped, &mut numbering);
        assert_eq!(built[0].bits_bytes(), 0, "large matrix starts deferred");
        let dense_pts = evaluate(&pts, &ptr_storage, None).expect("dense pts");
        let value_pts = evaluate(&pts, &Values(ptr_storage), None).expect("value pts");
        assert!(dense_pts.len("points_to") > 2_000);
        assert_eq!(dense_pts.tuples("points_to"), value_pts.tuples("points_to"));
    }
}
