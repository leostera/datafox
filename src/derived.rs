//! What a program derived: its relations, numbered or by value, and the stores that layer
//! them over the store it was evaluated on.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use rustc_hash::FxHashMap;

use crate::numbers::{Dictionary, Numbering};
use crate::relation::{Relation, RelationScan, Relations};
use crate::table::{Rows, Stored};
use crate::{
    FactEstimate, FactRequest, FactRequestMode, FactStore, FactTuple, NumberedFacts, Program,
    Result, Storage, TaggedTupleStream, Term, TupleStream, Value, finished_stream,
};

/// The relations a program derived, over the store it was evaluated on.
#[derive(Debug, Default)]
pub struct Derived {
    relations: Relations,
    /// The tuples the last round added, under their delta names, while a stratum is
    /// evaluated.
    pub(crate) delta: Relations,
    /// What an evaluation over numbers derived, if one did: its relations, where
    /// `relations` has none.
    numbers: Option<Box<DerivedNumbers>>,
}

/// What an evaluation over numbers derived: each relation's rows of numbers, decoded into
/// tuples of values the first time something reads them as tuples.
pub(crate) struct DerivedNumbers {
    dictionary: Arc<Dictionary>,
    numbers: FxHashMap<String, usize>,
    tables: Vec<Arc<Stored>>,
    decoded: Vec<OnceLock<Relation>>,
    bound: u32,
}

impl DerivedNumbers {
    /// The relations `rows`, numbered by `numbering`, each named by `names`.
    pub(crate) fn new(
        numbering: Numbering,
        names: impl IntoIterator<Item = (String, usize)>,
        rows: Vec<Rows>,
        bound: u32,
    ) -> Self {
        let dictionary = numbering.into_dictionary();
        let tables: Vec<Arc<Stored>> = rows
            .into_iter()
            .map(|rows| Arc::new(Stored::new(rows)))
            .collect();
        let decoded = tables.iter().map(|_| OnceLock::new()).collect();
        Self {
            dictionary,
            numbers: names.into_iter().collect(),
            tables,
            decoded,
            bound,
        }
    }

    fn number(&self, predicate: &str) -> Option<usize> {
        self.numbers.get(predicate).copied()
    }

    /// Layers these derived relations over `base`, sharing `Arc<Stored>` relations and the
    /// dictionary chain without copying rows or decoding values. Returns `None` if `self`
    /// was not derived from `base`'s dictionary.
    fn layer_over(&self, base: &NumberedFacts) -> Option<NumberedFacts> {
        if !self.dictionary.extends(base.dictionary()) {
            return None;
        }
        let mut relations = base.relations().clone();
        for (predicate, &number) in &self.numbers {
            let stored = &self.tables[number];
            if stored.rows().is_empty() {
                relations.remove(predicate);
            } else {
                relations.insert(predicate.clone(), vec![Arc::clone(stored)]);
            }
        }
        Some(NumberedFacts::from_parts(
            Arc::clone(&self.dictionary),
            relations,
            base.bound().max(self.bound),
        ))
    }

    /// The relation numbered `number`, as tuples of values.
    fn relation(&self, number: usize) -> &Relation {
        self.decoded[number].get_or_init(|| {
            let rows = self.tables[number].rows();
            let tuples = rows
                .each(0..rows.len())
                .map(|row| {
                    row.iter()
                        .map(|&number| self.dictionary.decode(number))
                        .collect()
                })
                .collect();
            Relation::read_only(rows.arity(), tuples)
        })
    }
}

impl std::fmt::Debug for DerivedNumbers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let sizes: BTreeMap<&str, usize> = self
            .numbers
            .iter()
            .map(|(predicate, &number)| (predicate.as_str(), self.tables[number].rows().len()))
            .collect();
        f.debug_struct("DerivedNumbers")
            .field("relations", &sizes)
            .finish_non_exhaustive()
    }
}

/// The name a recursive atom reads the last round's tuples under.
pub(crate) fn delta_name(predicate: &str) -> String {
    format!("\u{0}delta\u{0}{predicate}")
}

impl Derived {
    /// What a compiled program derives: `relations` relations, empty, numbered as it
    /// numbers them, each defined once it's [`Derived::name`]d.
    pub(crate) fn numbered(relations: usize) -> Self {
        Self {
            relations: Relations::numbered(relations),
            delta: Relations::default(),
            numbers: None,
        }
    }

    /// What an evaluation over numbers derived.
    pub(crate) fn of_numbers(numbers: DerivedNumbers) -> Self {
        Self {
            numbers: Some(Box::new(numbers)),
            ..Self::default()
        }
    }

    /// Defines `predicate` as the relation numbered `number`.
    pub(crate) fn name(&mut self, number: usize, predicate: &str) {
        self.relations.name(number, predicate);
    }

    pub(crate) fn relations(&self) -> &Relations {
        &self.relations
    }

    pub(crate) fn relation(&self, number: usize) -> &Relation {
        self.relations.by_number(number)
    }

    pub(crate) fn relation_mut(&mut self, number: usize) -> &mut Relation {
        self.relations.by_number_mut(number)
    }

    /// Whether the program defines `predicate`.
    pub fn defines(&self, predicate: &str) -> bool {
        match &self.numbers {
            Some(numbers) => numbers.number(predicate).is_some(),
            None => self.relations.number(predicate).is_some(),
        }
    }

    /// The tuples of `predicate`, if the program defines it.
    pub fn tuples(&self, predicate: &str) -> &[FactTuple] {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(&[], |number| numbers.relation(number).tuples()),
            None => self.relations.get(predicate).map_or(&[], Relation::tuples),
        }
    }

    /// How many tuples `predicate` has.
    pub fn len(&self, predicate: &str) -> usize {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(0, |number| numbers.tables[number].rows().len()),
            None => self.tuples(predicate).len(),
        }
    }

    /// The tuples of `predicate` that match `pattern`.
    fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> RelationScan<'store, 'pattern> {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(RelationScan::Empty, |number| {
                    numbers.relation(number).scan(pattern)
                }),
            None => self.relations.scan(predicate, pattern),
        }
    }

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(FactEstimate::exact(0), |number| {
                    numbers.relation(number).estimate(pattern)
                }),
            None => self.relations.estimate(predicate, pattern),
        }
    }

    fn define(&mut self, predicate: &str) {
        self.relations.define(predicate);
    }

    /// Defines the relations of `stratum`, with the program's facts of them.
    pub(crate) fn start(&mut self, program: &Program, stratum: &[String]) {
        for predicate in stratum {
            self.define(predicate);
        }
        for fact in program
            .facts
            .iter()
            .filter(|f| stratum.contains(&f.predicate))
        {
            let tuple = fact
                .args
                .iter()
                .filter_map(Term::const_value)
                .cloned()
                .collect();
            self.insert(&fact.predicate, tuple);
        }
    }

    /// Adds `tuple` to `predicate`; returns whether it's new.
    pub(crate) fn insert(&mut self, predicate: &str, tuple: FactTuple) -> bool {
        self.relations.entry(predicate).insert(tuple)
    }
}

/// A store of derived relations over another store: a predicate the program defines is
/// read from what it derived, any other from the store below.
pub struct Layered<'a, S: FactStore + ?Sized> {
    below: &'a S,
    derived: &'a Derived,
    numbered: OnceLock<Option<NumberedFacts>>,
}

impl<S: FactStore + ?Sized> std::fmt::Debug for Layered<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layered")
            .field("derived", &self.derived)
            .finish_non_exhaustive()
    }
}

impl<'a, S: FactStore + ?Sized> Layered<'a, S> {
    pub fn new(below: &'a S, derived: &'a Derived) -> Self {
        Self {
            below,
            derived,
            numbered: OnceLock::new(),
        }
    }
}

/// A scan of a layered store: from what was derived, or from the store below.
#[derive(Debug)]
pub enum LayeredScan<'store, 'pattern, B> {
    Derived(RelationScan<'store, 'pattern>),
    Below(B),
}

impl<'store, B: Iterator<Item = &'store FactTuple>> Iterator for LayeredScan<'store, '_, B> {
    type Item = &'store FactTuple;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Derived(scan) => scan.next(),
            Self::Below(scan) => scan.next(),
        }
    }
}

impl<S: FactStore + ?Sized> FactStore for Layered<'_, S> {
    type Scan<'store, 'pattern>
        = LayeredScan<'store, 'pattern, S::Scan<'store, 'pattern>>
    where
        Self: 'store;

    fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> Self::Scan<'store, 'pattern> {
        if predicate.starts_with('\u{0}') {
            LayeredScan::Derived(self.derived.delta.scan(predicate, pattern))
        } else if self.derived.defines(predicate) {
            LayeredScan::Derived(self.derived.scan(predicate, pattern))
        } else {
            LayeredScan::Below(self.below.scan(predicate, pattern))
        }
    }

    fn numbered(&self) -> Option<&NumberedFacts> {
        self.numbered
            .get_or_init(|| {
                let base = self.below.numbered()?;
                let derived = self.derived.numbers.as_deref()?;
                derived.layer_over(base)
            })
            .as_ref()
    }

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        if predicate.starts_with('\u{0}') {
            self.derived.delta.estimate(predicate, pattern)
        } else if self.derived.defines(predicate) {
            self.derived.estimate(predicate, pattern)
        } else {
            self.below.estimate(predicate, pattern)
        }
    }
}

/// [`Layered`], as a [`Storage`]: what was derived from memory, the rest asked of the
/// storage below.
pub struct LayeredStorage<'a, S: Storage + ?Sized> {
    below: &'a S,
    derived: &'a Derived,
}

impl<S: Storage + ?Sized> std::fmt::Debug for LayeredStorage<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayeredStorage")
            .field("derived", &self.derived)
            .finish_non_exhaustive()
    }
}

impl<'a, S: Storage + ?Sized> LayeredStorage<'a, S> {
    pub fn new(below: &'a S, derived: &'a Derived) -> Self {
        Self { below, derived }
    }

    /// The relations in memory that hold `predicate`, if they do.
    fn in_memory(&self, predicate: &str) -> Option<InMemory<'_>> {
        if predicate.starts_with('\u{0}') {
            Some(InMemory::Delta(&self.derived.delta))
        } else if self.derived.defines(predicate) {
            Some(InMemory::Derived(self.derived))
        } else {
            None
        }
    }
}

/// Where a layered storage's relations in memory are.
#[derive(Clone, Copy)]
enum InMemory<'a> {
    /// A round's new tuples, under their delta names.
    Delta(&'a Relations),
    Derived(&'a Derived),
}

impl<'a> InMemory<'a> {
    fn scan<'pattern>(
        self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> RelationScan<'a, 'pattern> {
        match self {
            Self::Delta(relations) => relations.scan(predicate, pattern),
            Self::Derived(derived) => derived.scan(predicate, pattern),
        }
    }

    fn estimate(self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        match self {
            Self::Delta(relations) => relations.estimate(predicate, pattern),
            Self::Derived(derived) => derived.estimate(predicate, pattern),
        }
    }
}

/// The tuples of `relations` a request asks for.
fn answer(relations: InMemory<'_>, request: &FactRequest) -> Vec<FactTuple> {
    let pattern = request.pattern_options();
    let limit = match request.mode {
        FactRequestMode::Tuples => request.hints.limit,
        FactRequestMode::Exists => Some(request.hints.limit.unwrap_or(1)),
    };
    relations
        .scan(&request.predicate, &pattern)
        .take(limit.unwrap_or(usize::MAX))
        .cloned()
        .collect()
}

#[async_trait]
impl<S: Storage + ?Sized> Storage for LayeredStorage<'_, S> {
    fn estimate_matches(&self, predicate: &str, pattern: &[Option<Value>]) -> Option<FactEstimate> {
        match self.in_memory(predicate) {
            Some(relations) => Some(relations.estimate(predicate, pattern)),
            None => self.below.estimate_matches(predicate, pattern),
        }
    }

    async fn get_facts(&self, request: FactRequest) -> Result<TupleStream> {
        match self.in_memory(&request.predicate) {
            Some(relations) => Ok(finished_stream(
                answer(relations, &request).into_iter().map(Ok).collect(),
            )),
            None => self.below.get_facts(request).await,
        }
    }

    async fn get_facts_many(&self, requests: Vec<FactRequest>) -> Result<TaggedTupleStream> {
        let mut found = Vec::new();
        let mut below = Vec::new();
        for (index, request) in requests.into_iter().enumerate() {
            match self.in_memory(&request.predicate) {
                Some(relations) => found.extend(
                    answer(relations, &request)
                        .into_iter()
                        .map(|tuple| Ok((index, tuple))),
                ),
                None => below.push((index, request)),
            }
        }
        if below.is_empty() {
            return Ok(finished_stream(found));
        }
        let (indexes, requests): (Vec<usize>, Vec<FactRequest>) = below.into_iter().unzip();
        let mut streamed = self.below.get_facts_many(requests).await?;
        if found.is_empty() && indexes.iter().enumerate().all(|(at, index)| at == *index) {
            return Ok(streamed);
        }
        // Some of the batch came from memory: the rest is renumbered as it streams.
        let (tx, rx) = tokio::sync::mpsc::channel(found.len().max(64));
        tokio::spawn(async move {
            for item in found {
                if tx.send(item).await.is_err() {
                    return;
                }
            }
            while let Some(item) = streamed.recv().await {
                let item = item.map(|(at, tuple)| (indexes[at], tuple));
                if tx.send(item).await.is_err() {
                    return;
                }
            }
        });
        Ok(rx)
    }
}
