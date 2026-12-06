use std::collections::BTreeMap;
use std::slice;
use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use hashbrown::HashTable;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tracing::debug;

use crate::load::{FactColumn, LoadError};
use crate::numbers::{Dictionary, NUMBERED, Unnumbered, hash_integer, hash_text, own_number};
use crate::table::{ColumnRange, Rows, Stored};
use crate::{Result, Value};

pub type FactTuple = Vec<Value>;
pub type TupleStream = mpsc::Receiver<Result<FactTuple>>;

/// The tuples of many requests, each with the index of the request it answers.
pub type TaggedTupleStream = mpsc::Receiver<Result<(usize, FactTuple)>>;

/// A stream that is done: `items`, already found.
pub fn finished_stream<T: Send + 'static>(items: Vec<T>) -> mpsc::Receiver<T> {
    let (tx, rx) = mpsc::channel(items.len().max(1));
    for item in items {
        tx.try_send(item)
            .expect("the channel has room for every item");
    }
    rx
}

const DEFAULT_STREAM_BUFFER: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactRequest {
    pub predicate: String,
    pub pattern: Vec<PatternValue>,
    pub projection: Projection,
    pub mode: FactRequestMode,
    pub snapshot: SnapshotSelector,
    pub hints: FactRequestHints,
}

impl FactRequest {
    pub fn matching(predicate: impl Into<String>, pattern: Vec<Option<Value>>) -> Self {
        Self {
            predicate: predicate.into(),
            pattern: pattern.into_iter().map(PatternValue::from).collect(),
            projection: Projection::All,
            mode: FactRequestMode::Tuples,
            snapshot: SnapshotSelector::Active,
            hints: FactRequestHints::default(),
        }
    }

    pub fn pattern_options(&self) -> Vec<Option<Value>> {
        self.pattern.iter().map(PatternValue::as_option).collect()
    }

    pub fn with_mode(mut self, mode: FactRequestMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_role(mut self, role: AtomRole) -> Self {
        self.hints.role = role;
        self
    }

    pub fn with_limit(mut self, limit: usize) -> Self {
        self.hints.limit = Some(limit);
        self
    }

    pub fn with_equality_groups(mut self, equality_groups: Vec<Vec<usize>>) -> Self {
        self.hints.equality_groups = equality_groups;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PatternValue {
    Any,
    Exact(Value),
}

impl PatternValue {
    pub fn as_option(&self) -> Option<Value> {
        match self {
            Self::Any => None,
            Self::Exact(value) => Some(value.clone()),
        }
    }
}

impl From<Option<Value>> for PatternValue {
    fn from(value: Option<Value>) -> Self {
        match value {
            Some(value) => Self::Exact(value),
            None => Self::Any,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Projection {
    All,
    Columns(Vec<usize>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactRequestMode {
    Tuples,
    Exists,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SnapshotSelector {
    Active,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactRequestHints {
    pub role: AtomRole,
    pub equality_groups: Vec<Vec<usize>>,
    pub limit: Option<usize>,
}

impl Default for FactRequestHints {
    fn default() -> Self {
        Self {
            role: AtomRole::Positive,
            equality_groups: Vec::new(),
            limit: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AtomRole {
    Positive,
    Negated,
}

/// Snapshot-oriented read-only storage interface for Datalog queries.
#[async_trait]
pub trait Storage: Send + Sync {
    async fn get_facts(&self, request: FactRequest) -> Result<TupleStream>;

    async fn get_facts_matching(
        &self,
        predicate: &str,
        pattern: Vec<Option<Value>>,
    ) -> Result<TupleStream> {
        self.get_facts(FactRequest::matching(predicate, pattern))
            .await
    }

    /// How many rows a pattern of `predicate` may match, if the store can tell cheaply:
    /// queries are planned with it, so the most selective clause goes first.
    fn estimate_matches(
        &self,
        _predicate: &str,
        _pattern: &[Option<Value>],
    ) -> Option<FactEstimate> {
        None
    }

    /// The tuples each of `requests` asks for, each with its request's index, in any order.
    /// An evaluation asks for a batch of lookups at once; a store that can answer them in
    /// one job (one query, one round trip) overrides this, which asks one at a time. A store
    /// doesn't change while an evaluation reads it: a lookup it asked again is answered
    /// from what the store answered the first time.
    async fn get_facts_many(&self, requests: Vec<FactRequest>) -> Result<TaggedTupleStream> {
        let mut found = Vec::new();
        for (index, request) in requests.into_iter().enumerate() {
            let mut tuples = self.get_facts(request).await?;
            while let Some(tuple) = tuples.recv().await {
                found.push(tuple.map(|tuple| (index, tuple)));
            }
        }
        Ok(finished_stream(found))
    }
}

#[async_trait]
impl<T> Storage for &T
where
    T: Storage + ?Sized,
{
    async fn get_facts(&self, request: FactRequest) -> Result<TupleStream> {
        (**self).get_facts(request).await
    }

    async fn get_facts_many(&self, requests: Vec<FactRequest>) -> Result<TaggedTupleStream> {
        (**self).get_facts_many(requests).await
    }

    fn estimate_matches(&self, predicate: &str, pattern: &[Option<Value>]) -> Option<FactEstimate> {
        (**self).estimate_matches(predicate, pattern)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FactEstimate {
    pub rows: usize,
    pub exact: bool,
}

impl FactEstimate {
    pub fn exact(rows: usize) -> Self {
        Self { rows, exact: true }
    }

    pub fn upper_bound(rows: usize) -> Self {
        Self { rows, exact: false }
    }
}

pub trait FactStore: Send + Sync {
    type Scan<'store, 'pattern>: Iterator<Item = &'store FactTuple>
    where
        Self: 'store;

    fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> Self::Scan<'store, 'pattern>;

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate;

    /// The store's facts as numbers, if it keeps them so: an evaluation over a store that
    /// has them reads these, rather than scanning tuples of values and numbering each
    /// value it reads. `None` unless the store says otherwise.
    fn numbered(&self) -> Option<&NumberedFacts> {
        None
    }
}

/// A store's facts as numbers ([`FactStore::numbered`]): each relation's rows of numbers,
/// the dictionary that numbers their values, and what evaluations built to find the rows,
/// kept for the evaluations after them.
#[derive(Debug, Clone)]
pub struct NumberedFacts {
    dictionary: Arc<Dictionary>,
    /// Each predicate's rows, one relation for each arity its tuples have.
    relations: BTreeMap<String, Vec<Arc<Stored>>>,
    /// Each predicate decoded into value tuples on demand, when read outside dense evaluation.
    decoded: BTreeMap<String, OnceLock<StoredRelation>>,
    /// One past the largest integer that is its own number in any row.
    bound: u32,
}

/// A value numbered by a [`NumberedFactsBuilder`]: returned by [`NumberedFactsBuilder::str`],
/// [`NumberedFactsBuilder::int`], [`NumberedFactsBuilder::u32`], or
/// [`NumberedFactsBuilder::value`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FactId(u32);

#[derive(Debug)]
struct BuilderRelation {
    arity: usize,
    numbers: Vec<u32>,
    rows: usize,
    column_ranges: Vec<ColumnRange>,
}

/// Builds [`NumberedFacts`] straight into dense `u32` rows, avoiding [`Value`] tuple
/// allocation and a second numbering pass.
#[derive(Debug, Default)]
pub struct NumberedFactsBuilder {
    dictionary: Dictionary,
    bound: u32,
    relations: BTreeMap<String, Vec<BuilderRelation>>,
}

impl NumberedFactsBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Numbers `text` as a [`Value::String`].
    pub fn str(&mut self, text: &str) -> FactId {
        FactId(
            self.dictionary
                .number_unnumbered(hash_text(text), Unnumbered::text(text)),
        )
    }

    /// Numbers `value` as a [`Value::Integer`]: integers in `0..2^31` are their own
    /// numbers; all others are numbered by the dictionary.
    pub fn int(&mut self, value: i64) -> FactId {
        if let Ok(number) = u32::try_from(value)
            && number < NUMBERED
        {
            return FactId(number);
        }
        FactId(
            self.dictionary
                .number_unnumbered(hash_integer(value), Unnumbered::Integer(value)),
        )
    }

    /// Numbers a non-negative `u32` integer directly (`< 2^31` is its own number).
    pub fn u32(&mut self, value: u32) -> FactId {
        if value < NUMBERED {
            return FactId(value);
        }
        self.int(i64::from(value))
    }

    /// Numbers any [`Value`].
    pub fn value(&mut self, value: &Value) -> FactId {
        match value {
            Value::Integer(integer) => self.int(*integer),
            Value::String(text) => self.str(text),
        }
    }

    /// Appends one numbered row to `predicate`, including 0-arity rows (`row` empty).
    ///
    /// # Panics
    /// If any [`FactId`] in `row` was created by a different [`NumberedFactsBuilder`].
    pub fn push(&mut self, predicate: &str, row: &[FactId]) {
        let end = self.dictionary.end();
        let relation = builder_relation(&mut self.relations, predicate, row.len());
        relation.numbers.reserve(row.len());
        for (column, &FactId(number)) in row.iter().enumerate() {
            record_number(
                number,
                end,
                &mut self.bound,
                &mut relation.column_ranges[column],
            );
            relation.numbers.push(number);
        }
        relation.rows += 1;
    }

    /// Appends flat numbered rows (`rows.len()` must be a multiple of `arity`, with
    /// `arity > 0`) to `predicate`. For 0-arity facts, use [`Self::push`] with `&[]`.
    ///
    /// # Panics
    /// If `arity == 0`, `rows.len()` is not a multiple of `arity`, or any [`FactId`] was
    /// created by a different [`NumberedFactsBuilder`].
    pub fn extend_rows(&mut self, predicate: &str, arity: usize, rows: &[FactId]) {
        assert!(
            arity > 0,
            "extend_rows requires arity > 0; use push(predicate, &[]) for 0-arity facts"
        );
        assert!(
            rows.len().is_multiple_of(arity),
            "row buffer length {} is not a multiple of arity {arity}",
            rows.len()
        );
        if rows.is_empty() {
            return;
        }
        let end = self.dictionary.end();
        let relation = builder_relation(&mut self.relations, predicate, arity);
        relation.numbers.reserve(rows.len());
        for row in rows.chunks_exact(arity) {
            for (column, &FactId(number)) in row.iter().enumerate() {
                record_number(
                    number,
                    end,
                    &mut self.bound,
                    &mut relation.column_ranges[column],
                );
                relation.numbers.push(number);
            }
        }
        relation.rows += rows.len() / arity;
    }

    /// Finishes the numbered facts.
    pub fn finish(self) -> NumberedFacts {
        let mut relations: BTreeMap<String, Vec<Arc<Stored>>> = BTreeMap::new();
        for (predicate, by_arity) in self.relations {
            let stored: Vec<Arc<Stored>> = by_arity
                .into_iter()
                .filter(|relation| relation.rows > 0)
                .map(|relation| {
                    Arc::new(Stored::with_column_ranges(
                        Rows::from_numbers(relation.arity, relation.numbers, relation.rows),
                        relation.column_ranges,
                    ))
                })
                .collect();
            if !stored.is_empty() {
                relations.insert(predicate, stored);
            }
        }
        NumberedFacts::from_parts(Arc::new(self.dictionary), relations, self.bound)
    }
}

#[inline]
fn record_number(number: u32, dictionary_end: u32, bound: &mut u32, range: &mut ColumnRange) {
    if number < NUMBERED {
        *bound = (*bound).max(number + 1);
        range.bound = range.bound.max(number + 1);
    } else {
        assert!(
            number < dictionary_end,
            "FactId does not belong to this NumberedFactsBuilder"
        );
        range.has_numbered = true;
    }
}

fn builder_relation<'a>(
    relations: &'a mut BTreeMap<String, Vec<BuilderRelation>>,
    predicate: &str,
    arity: usize,
) -> &'a mut BuilderRelation {
    if !relations.contains_key(predicate) {
        relations.insert(predicate.to_owned(), Vec::new());
    }
    let by_arity = relations
        .get_mut(predicate)
        .expect("predicate was just inserted");
    if let Some(at) = by_arity.iter().position(|relation| relation.arity == arity) {
        return &mut by_arity[at];
    }
    by_arity.push(BuilderRelation {
        arity,
        numbers: Vec::new(),
        rows: 0,
        column_ranges: vec![ColumnRange::default(); arity],
    });
    by_arity
        .last_mut()
        .expect("a relation was just pushed for this arity")
}

impl NumberedFacts {
    /// Assembles numbered facts from an already-numbered dictionary and stored relations.
    pub(crate) fn from_parts(
        dictionary: Arc<Dictionary>,
        relations: BTreeMap<String, Vec<Arc<Stored>>>,
        bound: u32,
    ) -> Self {
        let decoded = relations
            .keys()
            .map(|predicate| (predicate.clone(), OnceLock::new()))
            .collect();
        Self {
            dictionary,
            relations,
            decoded,
            bound,
        }
    }

    /// `relations`, numbered.
    fn of(relations: &BTreeMap<String, StoredRelation>) -> Self {
        let mut dictionary = Dictionary::default();
        let mut numbered = BTreeMap::new();
        let mut bound = 0;
        for (predicate, relation) in relations {
            let mut by_arity: Vec<(Rows, Vec<ColumnRange>)> = Vec::new();
            for tuple in &relation.tuples {
                let at = match by_arity
                    .iter()
                    .position(|(rows, _)| rows.arity() == tuple.len())
                {
                    Some(at) => at,
                    None => {
                        by_arity.push((
                            Rows::new(tuple.len()),
                            vec![ColumnRange::default(); tuple.len()],
                        ));
                        by_arity.len() - 1
                    }
                };
                let (rows, ranges) = &mut by_arity[at];
                rows.push_numbers(tuple.iter().enumerate().map(
                    |(column, value)| match own_number(value) {
                        Some(number) => {
                            bound = bound.max(number + 1);
                            ranges[column].bound = ranges[column].bound.max(number + 1);
                            number
                        }
                        None => {
                            ranges[column].has_numbered = true;
                            dictionary.number(value)
                        }
                    },
                ));
            }
            let stored = by_arity
                .into_iter()
                .map(|(rows, ranges)| Arc::new(Stored::with_column_ranges(rows, ranges)))
                .collect();
            numbered.insert(predicate.clone(), stored);
        }
        Self::from_parts(Arc::new(dictionary), numbered, bound)
    }

    /// Adds a row of `predicate` for each line of `text`: see
    /// [`InMemoryStorage::load_facts`]. Returns how many it added.
    fn load(
        &mut self,
        predicate: String,
        columns: &[FactColumn],
        text: &[u8],
    ) -> std::result::Result<usize, LoadError> {
        let dictionary = Arc::make_mut(&mut self.dictionary);
        let (numbers, rows, column_ranges) = crate::load::rows(dictionary, columns, text)?;
        let bound = column_ranges
            .iter()
            .map(|range| range.bound)
            .max()
            .unwrap_or(0);
        self.bound = self.bound.max(bound);
        let relations = self.relations.entry(predicate.clone()).or_default();
        let arity = columns.len();
        match relations
            .iter_mut()
            .find(|stored| stored.rows().arity() == arity)
        {
            Some(stored) => Arc::make_mut(stored).extend(&numbers, rows, &column_ranges),
            None => relations.push(Arc::new(Stored::with_column_ranges(
                Rows::from_numbers(arity, numbers, rows),
                column_ranges,
            ))),
        }
        self.decoded.insert(predicate, OnceLock::new());
        Ok(rows)
    }

    fn decode_one(&self, by_arity: &[Arc<Stored>]) -> StoredRelation {
        let tuples = by_arity
            .iter()
            .flat_map(|stored| stored.rows().each(0..stored.rows().len()))
            .map(|row| {
                row.iter()
                    .map(|&number| self.dictionary.decode(number))
                    .collect()
            })
            .collect();
        let mut relation = StoredRelation::default();
        relation.extend(tuples);
        relation
    }

    /// One predicate's tuples, decoded once on demand.
    fn decoded_predicate(&self, predicate: &str) -> Option<&StoredRelation> {
        let by_arity = self.relations.get(predicate)?;
        let cell = self.decoded.get(predicate)?;
        Some(cell.get_or_init(|| self.decode_one(by_arity)))
    }

    /// Estimates matches for `predicate` without decoding when the pattern is unbound,
    /// `predicate` is absent, or any bound constant is absent from the dictionary.
    fn fast_estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> Option<FactEstimate> {
        let Some(by_arity) = self.relations.get(predicate) else {
            return Some(FactEstimate::exact(0));
        };
        if pattern.iter().all(Option::is_none) {
            let rows: usize = by_arity
                .iter()
                .filter(|stored| stored.rows().arity() == pattern.len())
                .map(|stored| stored.rows().len())
                .sum();
            return Some(FactEstimate::upper_bound(rows));
        }
        if pattern
            .iter()
            .flatten()
            .any(|value| self.dictionary.find(value).is_none())
        {
            return Some(FactEstimate::exact(0));
        }
        None
    }

    /// Its relations as tuples of values: a predicate's tuples of each arity after those
    /// of the arity before.
    fn decode(&self) -> BTreeMap<String, StoredRelation> {
        self.relations
            .iter()
            .map(|(predicate, by_arity)| {
                let relation = self
                    .decoded
                    .get(predicate)
                    .and_then(OnceLock::get)
                    .cloned()
                    .unwrap_or_else(|| self.decode_one(by_arity));
                (predicate.clone(), relation)
            })
            .collect()
    }

    /// One past the largest integer that is its own number in any of its rows.
    pub(crate) fn bound(&self) -> u32 {
        self.bound
    }

    /// The dictionary that numbers the values the store's rows don't number themselves.
    pub(crate) fn dictionary(&self) -> &Arc<Dictionary> {
        &self.dictionary
    }

    /// Every relation in this store, keyed by predicate name.
    pub(crate) fn relations(&self) -> &BTreeMap<String, Vec<Arc<Stored>>> {
        &self.relations
    }

    /// The rows of `predicate` that have `arity` columns, if it has any.
    pub(crate) fn relation(&self, predicate: &str, arity: usize) -> Option<&Arc<Stored>> {
        self.relations
            .get(predicate)?
            .iter()
            .find(|stored| stored.rows().arity() == arity)
    }
}

/// Facts by predicate, each predicate's tuples in the order they were inserted.
///
/// A lookup that binds a column reads an index of the relation by that column, built the
/// first time a lookup binds it: a relation is indexed only by the columns its lookups
/// bind, and only when one first does.
///
/// It keeps its facts as tuples of values, as numbers, or both: whichever way they were
/// added last, and the other once something reads them that way. Facts inserted as values
/// are numbered the first time an evaluation asks; facts loaded as numbers
/// ([`InMemoryStorage::load_facts`]) are decoded the first time something reads them as
/// tuples.
#[derive(Debug, Clone, Default)]
pub struct InMemoryStorage {
    /// Its facts as tuples of values, if they were inserted so or something has read them
    /// so since they were loaded as numbers.
    values: OnceLock<BTreeMap<String, StoredRelation>>,
    /// Its facts as numbers, if they were loaded so or an evaluation has asked for them
    /// since they were inserted as values. With `values`, neither means no facts.
    numbered: OnceLock<Arc<NumberedFacts>>,
}

#[derive(Debug, Clone, Default)]
struct StoredRelation {
    tuples: Vec<FactTuple>,
    /// By each column, built the first time a lookup binds it.
    columns: Vec<OnceLock<ColumnIndex>>,
}

impl StoredRelation {
    /// The index by `column`, built if it isn't yet.
    fn column(&self, column: usize) -> Option<&ColumnIndex> {
        let index = self.columns.get(column)?;
        Some(index.get_or_init(|| ColumnIndex::new(&self.tuples, column)))
    }

    fn push(&mut self, tuple: FactTuple) {
        if self.columns.len() < tuple.len() {
            self.columns.resize_with(tuple.len(), OnceLock::new);
        }
        // An index has every tuple or isn't built: the next lookup builds it again.
        for index in &mut self.columns {
            index.take();
        }
        self.tuples.push(tuple);
    }

    fn extend(&mut self, tuples: Vec<FactTuple>) {
        let widest = tuples.iter().map(Vec::len).max().unwrap_or(0);
        if self.columns.len() < widest {
            self.columns.resize_with(widest, OnceLock::new);
        }
        for index in &mut self.columns {
            index.take();
        }
        self.tuples.extend(tuples);
    }
}

/// A relation's tuples grouped by the value of one column: group `g` is the positions
/// `positions[starts[g]..starts[g + 1]]`, ascending.
#[derive(Debug, Clone)]
struct ColumnIndex {
    column: usize,
    /// Each group, by the hash of its value.
    groups: HashTable<u32>,
    /// A tuple of each group, whose value a lookup compares with, and that value's hash.
    first: Vec<(usize, u64)>,
    starts: Vec<usize>,
    positions: Vec<usize>,
}

impl ColumnIndex {
    fn new(tuples: &[FactTuple], column: usize) -> Self {
        let mut groups = HashTable::new();
        let mut first: Vec<(usize, u64)> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        // The group of each tuple; a tuple too short to have the column is in none.
        let mut group_of: Vec<u32> = Vec::with_capacity(tuples.len());
        for (position, tuple) in tuples.iter().enumerate() {
            let Some(value) = tuple.get(column) else {
                group_of.push(u32::MAX);
                continue;
            };
            let hash = hash_value(value);
            let same = |&group: &u32| tuples[first[group as usize].0][column] == *value;
            let group = match groups.find(hash, same) {
                Some(&group) => group,
                None => {
                    let group = u32::try_from(first.len()).expect("fewer than 2^32 values");
                    first.push((position, hash));
                    counts.push(0);
                    groups.insert_unique(hash, group, |&group| first[group as usize].1);
                    group
                }
            };
            counts[group as usize] += 1;
            group_of.push(group);
        }
        let mut starts = Vec::with_capacity(counts.len() + 1);
        let mut total = 0;
        for count in counts {
            starts.push(total);
            total += count;
        }
        starts.push(total);
        let mut next = starts.clone();
        let mut positions = vec![0; total];
        for (position, &group) in group_of.iter().enumerate() {
            if group != u32::MAX {
                let at = &mut next[group as usize];
                positions[*at] = position;
                *at += 1;
            }
        }
        Self {
            column,
            groups,
            first,
            starts,
            positions,
        }
    }

    /// The positions of the tuples whose column is `value`: `None` if none is.
    fn lookup<'a>(&'a self, tuples: &[FactTuple], value: &Value) -> Option<&'a [usize]> {
        let same = |&group: &u32| tuples[self.first[group as usize].0][self.column] == *value;
        let &group = self.groups.find(hash_value(value), same)?;
        let group = group as usize;
        Some(&self.positions[self.starts[group]..self.starts[group + 1]])
    }
}

fn hash_value(value: &Value) -> u64 {
    crate::value::hash_values([value])
}

impl PartialEq for InMemoryStorage {
    fn eq(&self, other: &Self) -> bool {
        let (relations, others) = (self.relations(), other.relations());
        relations.len() == others.len()
            && relations
                .iter()
                .zip(others)
                .all(|((a, left), (b, right))| a == b && left.tuples == right.tuples)
    }
}

impl Eq for InMemoryStorage {}

/// The format storage is serialized in, which earlier versions wrote and read: the facts
/// and every index of each column's values, which those versions kept.
#[derive(Deserialize)]
struct Serialized {
    facts: BTreeMap<String, Vec<FactTuple>>,
    #[serde(rename = "indexes")]
    _indexes: BTreeMap<String, BTreeMap<(usize, Value), Vec<usize>>>,
}

impl Serialize for InMemoryStorage {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let facts: BTreeMap<&str, &Vec<FactTuple>> = self
            .relations()
            .iter()
            .map(|(predicate, relation)| (predicate.as_str(), &relation.tuples))
            .collect();
        // Earlier versions read their indexes rather than build them: write them.
        let indexes: BTreeMap<&str, BTreeMap<(usize, &Value), Vec<usize>>> = self
            .relations()
            .iter()
            .map(|(predicate, relation)| {
                let mut index: BTreeMap<(usize, &Value), Vec<usize>> = BTreeMap::new();
                for (position, tuple) in relation.tuples.iter().enumerate() {
                    for (column, value) in tuple.iter().enumerate() {
                        index.entry((column, value)).or_default().push(position);
                    }
                }
                (predicate.as_str(), index)
            })
            .collect();
        let mut state = serializer.serialize_struct("InMemoryStorage", 2)?;
        state.serialize_field("facts", &facts)?;
        state.serialize_field("indexes", &indexes)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for InMemoryStorage {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let serialized = Serialized::deserialize(deserializer)?;
        Ok(Self::from_facts(serialized.facts))
    }
}

impl InMemoryStorage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_facts(facts: impl IntoIterator<Item = (String, Vec<FactTuple>)>) -> Self {
        let mut storage = Self::new();
        let relations = storage.relations_mut();
        for (predicate, tuples) in facts {
            relations.entry(predicate).or_default().extend(tuples);
        }
        storage
    }

    /// A store holding `numbered` directly, without decoding into value tuples unless a
    /// non-numbered scan reads a predicate.
    pub fn from_numbered(numbered: NumberedFacts) -> Self {
        Self {
            values: OnceLock::new(),
            numbered: OnceLock::from(Arc::new(numbered)),
        }
    }

    pub fn insert(&mut self, predicate: impl Into<String>, tuple: FactTuple) {
        self.relations_mut()
            .entry(predicate.into())
            .or_default()
            .push(tuple);
    }

    /// Adds a fact of `predicate` for each line of `text`, its columns separated by tabs,
    /// as Soufflé's `.facts` files have them: `columns` says what each column holds.
    /// The facts are numbered as they're read, on every core, so an evaluation reads them
    /// without numbering them; something that reads them as tuples of values decodes them,
    /// once. Returns how many facts it read.
    ///
    /// # Errors
    /// If a line doesn't have a column for each of `columns`, a column of integers holds
    /// something else, or a symbol isn't UTF-8: then it adds none of `text`'s facts.
    pub fn load_facts(
        &mut self,
        predicate: impl Into<String>,
        columns: &[FactColumn],
        text: &[u8],
    ) -> std::result::Result<usize, LoadError> {
        let mut numbered = match self.numbered.take() {
            Some(numbered) => Arc::unwrap_or_clone(numbered),
            None => NumberedFacts::of(self.relations()),
        };
        let loaded = numbered.load(predicate.into(), columns, text);
        // Its facts are these numbers now, whether or not the text was read.
        self.values.take();
        self.numbered = OnceLock::from(Arc::new(numbered));
        loaded
    }

    /// Its facts as tuples of values, decoded from its numbers if they aren't yet.
    fn relations(&self) -> &BTreeMap<String, StoredRelation> {
        self.values.get_or_init(|| {
            self.numbered
                .get()
                .map(|numbered| numbered.decode())
                .unwrap_or_default()
        })
    }

    /// Its facts as tuples of values, to change: its numbers are numbered again from them
    /// when an evaluation next asks.
    fn relations_mut(&mut self) -> &mut BTreeMap<String, StoredRelation> {
        self.relations();
        self.numbered.take();
        self.values
            .get_mut()
            .expect("its facts as values were decoded just before")
    }

    pub fn facts_matching<'a>(
        &'a self,
        predicate: &str,
        pattern: &[Option<Value>],
    ) -> Vec<&'a FactTuple> {
        self.scan(predicate, pattern).collect()
    }

    /// Whether it has facts of `predicate`.
    pub(crate) fn has(&self, predicate: &str) -> bool {
        match (self.values.get(), self.numbered.get()) {
            (Some(values), _) => values.contains_key(predicate),
            (None, Some(numbered)) => numbered.relations.contains_key(predicate),
            (None, None) => false,
        }
    }

    pub fn predicates(&self) -> impl Iterator<Item = &str> {
        let values = self.values.get();
        let numbered = values.is_none().then(|| self.numbered.get()).flatten();
        values
            .into_iter()
            .flat_map(BTreeMap::keys)
            .chain(
                numbered
                    .into_iter()
                    .flat_map(|numbered| numbered.relations.keys()),
            )
            .map(String::as_str)
    }
}

#[derive(Debug)]
pub enum FactScan<'store, 'pattern> {
    Empty,
    All {
        iter: slice::Iter<'store, FactTuple>,
        pattern: &'pattern [Option<Value>],
    },
    Indexed {
        facts: &'store [FactTuple],
        tuple_indexes: slice::Iter<'store, usize>,
        pattern: &'pattern [Option<Value>],
    },
}

impl<'store> Iterator for FactScan<'store, '_> {
    type Item = &'store FactTuple;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::All { iter, pattern } => {
                iter.find(|tuple| matches_pattern(pattern, tuple.as_slice()))
            }
            Self::Indexed {
                facts,
                tuple_indexes,
                pattern,
            } => tuple_indexes.find_map(|tuple_index| {
                facts
                    .get(*tuple_index)
                    .filter(|tuple| matches_pattern(pattern, tuple))
            }),
        }
    }
}

#[cfg(test)]
mod scan_tests {
    use super::*;

    fn ints(values: &[i64]) -> FactTuple {
        values.iter().copied().map(Value::integer).collect()
    }

    #[test]
    fn a_lookup_finds_the_tuples_with_each_bound_value_in_order() {
        let storage = InMemoryStorage::from_facts([(
            "edge".to_owned(),
            vec![ints(&[1, 2]), ints(&[2, 3]), ints(&[1, 3]), ints(&[3, 3])],
        )]);
        let by_first = [Some(Value::integer(1)), None];
        assert_eq!(
            storage.facts_matching("edge", &by_first),
            [&ints(&[1, 2]), &ints(&[1, 3])]
        );
        let by_second = [None, Some(Value::integer(3))];
        assert_eq!(storage.scan("edge", &by_second).count(), 3);
        let both = [Some(Value::integer(1)), Some(Value::integer(3))];
        assert_eq!(storage.facts_matching("edge", &both), [&ints(&[1, 3])]);
        assert_eq!(
            storage.estimate("edge", &both),
            FactEstimate::upper_bound(2)
        );
        let wider = [None, None, Some(Value::integer(1))];
        assert_eq!(
            storage.scan("edge", &wider).count(),
            0,
            "no tuple has a third column"
        );
    }

    #[test]
    fn a_tuple_inserted_after_a_lookup_is_found_by_the_next() {
        let mut storage = InMemoryStorage::from_facts([("edge".to_owned(), vec![ints(&[1, 2])])]);
        let pattern = [Some(Value::integer(4)), None];
        assert_eq!(storage.scan("edge", &pattern).count(), 0);
        storage.insert("edge", ints(&[4, 5]));
        assert_eq!(storage.facts_matching("edge", &pattern), [&ints(&[4, 5])]);
    }

    #[test]
    fn a_bound_value_in_no_tuple_matches_nothing_without_a_scan() {
        let storage = InMemoryStorage::from_facts([(
            "edge".to_owned(),
            vec![
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::integer(2), Value::integer(3)],
            ],
        )]);
        let pattern = [Some(Value::integer(9)), None];
        assert!(matches!(storage.scan("edge", &pattern), FactScan::Empty));
        assert_eq!(storage.estimate("edge", &pattern), FactEstimate::exact(0));
        let pattern = [None, Some(Value::integer(3))];
        assert_eq!(storage.scan("edge", &pattern).count(), 1);
    }
}

#[cfg(test)]
mod load_tests {
    use super::*;
    use crate::{evaluate, parse_program};

    fn edges() -> InMemoryStorage {
        let mut storage = InMemoryStorage::new();
        let columns = [FactColumn::Integer, FactColumn::Symbol];
        let read = storage.load_facts("edge", &columns, b"1\ta\n2\tb\n-3\ta\n");
        assert_eq!(read, Ok(3));
        storage
    }

    fn tuple(number: i64, text: &str) -> FactTuple {
        vec![Value::integer(number), Value::string(text)]
    }

    #[test]
    fn facts_loaded_as_numbers_read_as_the_values_they_were() {
        let storage = edges();
        let inserted = InMemoryStorage::from_facts([(
            "edge".to_owned(),
            vec![tuple(1, "a"), tuple(2, "b"), tuple(-3, "a")],
        )]);
        assert_eq!(storage, inserted);
        assert!(storage.has("edge"));
        assert_eq!(storage.predicates().collect::<Vec<_>>(), ["edge"]);
        let by_symbol = [None, Some(Value::string("a"))];
        assert_eq!(
            storage.facts_matching("edge", &by_symbol),
            [&tuple(1, "a"), &tuple(-3, "a")]
        );
    }

    #[test]
    fn an_evaluation_over_loaded_facts_answers_as_over_inserted_ones() {
        let program =
            parse_program("same(X, Y) :- edge(X, S), edge(Y, S), X != Y.\nnamed(S) :- edge(_, S).")
                .unwrap();
        let loaded = evaluate(&program, &edges(), None).unwrap();
        let inserted = InMemoryStorage::from_facts([(
            "edge".to_owned(),
            vec![tuple(1, "a"), tuple(2, "b"), tuple(-3, "a")],
        )]);
        let expected = evaluate(&program, &inserted, None).unwrap();
        for predicate in ["same", "named"] {
            assert_eq!(loaded.tuples(predicate), expected.tuples(predicate));
        }
        assert_eq!(loaded.len("same"), 2);
    }

    #[test]
    fn facts_added_after_a_load_join_those_loaded() {
        let mut storage = edges();
        storage.insert("edge", tuple(4, "d"));
        let columns = [FactColumn::Integer, FactColumn::Symbol];
        assert_eq!(storage.load_facts("edge", &columns, b"5\te\n"), Ok(1));
        assert_eq!(
            storage.load_facts("node", &[FactColumn::Integer], b"7\n"),
            Ok(1)
        );
        let all = [None, None];
        assert_eq!(
            storage.facts_matching("edge", &all),
            [
                &tuple(1, "a"),
                &tuple(2, "b"),
                &tuple(-3, "a"),
                &tuple(4, "d"),
                &tuple(5, "e")
            ]
        );
        let program = parse_program("both(X) :- edge(X, _), node(Y), Y > X.").unwrap();
        assert_eq!(evaluate(&program, &storage, None).unwrap().len("both"), 5);
    }

    #[test]
    fn a_text_that_cant_be_read_adds_no_facts() {
        let mut storage = edges();
        let columns = [FactColumn::Integer, FactColumn::Symbol];
        let error = storage
            .load_facts("edge", &columns, b"8\th\nnine\ti\n")
            .unwrap_err();
        assert_eq!(error.line, 2);
        assert_eq!(storage, edges());
    }
}

impl<T> FactStore for &T
where
    T: FactStore + ?Sized,
{
    type Scan<'store, 'pattern>
        = T::Scan<'store, 'pattern>
    where
        Self: 'store;

    fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> Self::Scan<'store, 'pattern> {
        (**self).scan(predicate, pattern)
    }

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        (**self).estimate(predicate, pattern)
    }

    fn numbered(&self) -> Option<&NumberedFacts> {
        (**self).numbered()
    }
}

impl FactStore for InMemoryStorage {
    type Scan<'store, 'pattern>
        = FactScan<'store, 'pattern>
    where
        Self: 'store;

    fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> Self::Scan<'store, 'pattern> {
        let relation = match (self.values.get(), self.numbered.get()) {
            (Some(values), _) => values.get(predicate),
            (None, Some(numbered)) => numbered.decoded_predicate(predicate),
            (None, None) => None,
        };
        let Some(relation) = relation else {
            return FactScan::Empty;
        };
        match best_index(relation, pattern) {
            BestIndex::Unbound => FactScan::All {
                iter: relation.tuples.iter(),
                pattern,
            },
            BestIndex::Absent => FactScan::Empty,
            BestIndex::Tuples(tuple_indexes) => FactScan::Indexed {
                facts: &relation.tuples,
                tuple_indexes: tuple_indexes.iter(),
                pattern,
            },
        }
    }

    fn numbered(&self) -> Option<&NumberedFacts> {
        Some(
            self.numbered
                .get_or_init(|| Arc::new(NumberedFacts::of(self.relations()))),
        )
    }

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        let relation = match (self.values.get(), self.numbered.get()) {
            (Some(values), _) => values.get(predicate),
            (None, Some(numbered)) => {
                if let Some(estimate) = numbered.fast_estimate(predicate, pattern) {
                    return estimate;
                }
                numbered.decoded_predicate(predicate)
            }
            (None, None) => None,
        };
        let Some(relation) = relation else {
            return FactEstimate::exact(0);
        };
        match best_index(relation, pattern) {
            BestIndex::Unbound => FactEstimate::upper_bound(relation.tuples.len()),
            BestIndex::Absent => FactEstimate::exact(0),
            BestIndex::Tuples(tuple_indexes) => FactEstimate::upper_bound(tuple_indexes.len()),
        }
    }
}

/// The tuples a pattern can match, by its bound values.
enum BestIndex<'a> {
    /// The pattern binds nothing: any tuple can match.
    Unbound,
    /// A bound value is in no tuple: none can match.
    Absent,
    /// The tuples with the rarest of the bound values.
    Tuples(&'a [usize]),
}

fn best_index<'a>(relation: &'a StoredRelation, pattern: &[Option<Value>]) -> BestIndex<'a> {
    let mut best = BestIndex::Unbound;
    for (column, value) in pattern.iter().enumerate() {
        let Some(value) = value else { continue };
        let Some(tuple_indexes) = relation
            .column(column)
            .and_then(|index| index.lookup(&relation.tuples, value))
        else {
            return BestIndex::Absent;
        };
        if !matches!(best, BestIndex::Tuples(found) if found.len() <= tuple_indexes.len()) {
            best = BestIndex::Tuples(tuple_indexes);
        }
    }
    best
}

#[async_trait]
impl Storage for InMemoryStorage {
    fn estimate_matches(&self, predicate: &str, pattern: &[Option<Value>]) -> Option<FactEstimate> {
        Some(FactStore::estimate(self, predicate, pattern))
    }

    async fn get_facts(&self, request: FactRequest) -> Result<TupleStream> {
        let pattern = request.pattern_options();
        let limit = match request.mode {
            FactRequestMode::Tuples => request.hints.limit,
            FactRequestMode::Exists => Some(request.hints.limit.unwrap_or(1)),
        };
        let tuples = self
            .scan(&request.predicate, &pattern)
            .take(limit.unwrap_or(usize::MAX))
            .cloned()
            .map(Ok)
            .collect::<Vec<_>>();
        debug!(match_count = tuples.len(), "filtered in-memory tuples");

        let (tx, rx) = mpsc::channel(tuples.len().max(DEFAULT_STREAM_BUFFER));
        tokio::spawn(async move {
            for tuple in tuples {
                if tx.send(tuple).await.is_err() {
                    break;
                }
            }
        });

        Ok(rx)
    }
}

pub fn matches_pattern(pattern: &[Option<Value>], tuple: &[Value]) -> bool {
    pattern.len() == tuple.len()
        && pattern
            .iter()
            .zip(tuple)
            .all(|(pattern, value)| match pattern {
                Some(pattern) => pattern == value,
                None => true,
            })
}

#[cfg(test)]
mod tests {
    use tokio::runtime::Runtime;

    use crate::{FactStore, InMemoryStorage, Storage, Value, matches_pattern};

    #[test]
    fn matches_pattern_treats_none_as_wildcard() {
        assert!(matches_pattern(
            &[Some(Value::integer(1)), None],
            &[Value::integer(1), Value::integer(2)],
        ));
        assert!(!matches_pattern(
            &[Some(Value::integer(1)), None],
            &[Value::integer(2), Value::integer(3)],
        ));
    }

    #[test]
    fn in_memory_storage_filters_matching_tuples() {
        let storage = InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::integer(2), Value::integer(3)],
            ],
        )]);

        let runtime = Runtime::new().expect("runtime");
        let tuples = runtime.block_on(async {
            let mut tuples = storage
                .get_facts_matching("edge", vec![Some(Value::integer(1)), None])
                .await
                .expect("tuples");
            let mut results = Vec::new();
            while let Some(tuple) = tuples.recv().await {
                results.push(tuple.expect("tuple result"));
            }
            results
        });

        assert_eq!(tuples, vec![vec![Value::integer(1), Value::integer(2)]]);
    }

    #[test]
    fn in_memory_storage_scans_without_collecting_first() {
        let storage = InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::integer(2), Value::integer(3)],
            ],
        )]);

        let pattern = vec![Some(Value::integer(2)), None];
        let tuples = storage.scan("edge", &pattern).collect::<Vec<_>>();

        assert_eq!(tuples, vec![&vec![Value::integer(2), Value::integer(3)]]);
        assert_eq!(storage.estimate("edge", &pattern).rows, 1);
    }

    /// The format earlier versions wrote and read.
    #[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
    struct Earlier {
        facts: std::collections::BTreeMap<String, Vec<Vec<Value>>>,
        indexes: std::collections::BTreeMap<
            String,
            std::collections::BTreeMap<(usize, Value), Vec<usize>>,
        >,
    }

    #[test]
    fn storage_reads_and_writes_the_format_earlier_versions_did() {
        let facts = vec![
            vec![Value::integer(1), Value::string("a")],
            vec![Value::integer(2), Value::string("a")],
        ];
        let mut indexes = std::collections::BTreeMap::new();
        indexes.insert((0, Value::integer(1)), vec![0]);
        indexes.insert((0, Value::integer(2)), vec![1]);
        indexes.insert((1, Value::string("a")), vec![0, 1]);
        let earlier = Earlier {
            facts: [("edge".to_owned(), facts.clone())].into(),
            indexes: [("edge".to_owned(), indexes)].into(),
        };
        let config = bincode::config::legacy();
        let written = bincode::serde::encode_to_vec(&earlier, config).expect("encoded");
        let (read, _): (InMemoryStorage, usize) =
            bincode::serde::decode_from_slice(&written, config)
                .expect("an earlier version's storage");
        assert_eq!(
            read,
            InMemoryStorage::from_facts([("edge".to_owned(), facts)])
        );

        let rewritten = bincode::serde::encode_to_vec(&read, config).expect("encoded");
        let (reread, _): (Earlier, usize) = bincode::serde::decode_from_slice(&rewritten, config)
            .expect("what an earlier version reads");
        assert_eq!(reread, earlier);
    }

    #[test]
    fn in_memory_storage_can_round_trip_through_serde() {
        let storage = InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::integer(2), Value::integer(3)],
            ],
        )]);

        let encoded = bincode::serde::encode_to_vec(&storage, bincode::config::legacy())
            .expect("encoded storage");
        let (decoded, bytes_read): (InMemoryStorage, usize) =
            bincode::serde::decode_from_slice(&encoded, bincode::config::legacy())
                .expect("decoded storage");
        assert_eq!(bytes_read, encoded.len());
        let pattern = vec![Some(Value::integer(2)), None];

        assert_eq!(
            decoded.scan("edge", &pattern).collect::<Vec<_>>(),
            vec![&vec![Value::integer(2), Value::integer(3)]]
        );
        assert_eq!(decoded.estimate("edge", &pattern).rows, 1);
    }

    #[test]
    fn numbered_facts_builder_evaluates_and_decodes_lazily() {
        let mut builder = super::NumberedFactsBuilder::new();
        let a = builder.str("alpha");
        let b = builder.str("beta_string_longer_than_sixteen_bytes");
        let neg = builder.int(-42);
        let big = builder.int(1_i64 << 40);
        let n0 = builder.u32(0);
        let n1 = builder.u32(1);
        let val = builder.value(&Value::string("from_value"));
        builder.push("flag", &[]);
        builder.push("tag", &[n0, a]);
        builder.push("tag", &[n1, b]);
        builder.push("tag", &[n1, val]);
        builder.extend_rows("edge", 2, &[n0, n1, n1, neg, neg, big]);
        let storage = InMemoryStorage::from_numbered(builder.finish());

        // 0-arity facts are preserved and queryable without decoding other relations.
        assert_eq!(storage.estimate("flag", &[]).rows, 1);
        assert_eq!(storage.scan("flag", &[]).count(), 1);
        let numbered = storage.numbered().expect("numbered");
        assert!(numbered.decoded["flag"].get().is_some());
        assert!(numbered.decoded["edge"].get().is_none());

        let program = crate::parse_program(
            "reach(X, Y) :- edge(X, Y).\nreach(X, Z) :- reach(X, Y), edge(Y, Z).\n",
        )
        .expect("program");
        let derived = crate::evaluate(&program, &storage, None).expect("evaluate");
        assert_eq!(derived.len("reach"), 6);

        // Scanning `tag` decodes only `tag`, leaving `edge` undecoded.
        let pattern = [Some(Value::integer(1)), None];
        let tags: Vec<&super::FactTuple> = storage.scan("tag", &pattern).collect();
        assert_eq!(
            tags,
            vec![
                &vec![
                    Value::integer(1),
                    Value::string("beta_string_longer_than_sixteen_bytes"),
                ],
                &vec![Value::integer(1), Value::string("from_value")],
            ]
        );
        assert!(numbered.decoded["tag"].get().is_some());
        assert!(numbered.decoded["edge"].get().is_none());

        // Unbound estimate and absent-constant bound estimate both avoid decoding `edge`.
        assert_eq!(storage.estimate("edge", &[None, None]).rows, 3);
        assert_eq!(
            storage
                .estimate("edge", &[Some(Value::string("never_seen")), None])
                .rows,
            0
        );
        assert!(numbered.decoded["edge"].get().is_none());
    }

    #[test]
    #[should_panic(expected = "FactId does not belong to this NumberedFactsBuilder")]
    fn numbered_facts_builder_rejects_foreign_fact_id() {
        let mut first = super::NumberedFactsBuilder::new();
        let _ = first.str("a");
        let foreign = first.str("b");

        let mut second = super::NumberedFactsBuilder::new();
        second.push("rel", &[foreign]);
    }

    #[test]
    fn numbered_layered_evaluation_and_queries_never_decode_base_predicates() {
        let mut builder = super::NumberedFactsBuilder::new();
        let n0 = builder.u32(0);
        let n1 = builder.u32(1);
        let n2 = builder.u32(2);
        let call = builder.str("call_expr");
        let ident = builder.str("ident");
        builder.extend_rows("edge", 2, &[n0, n1, n1, n2]);
        builder.push("node", &[n0, call]);
        builder.push("node", &[n1, ident]);
        builder.push("node", &[n2, call]);
        builder.push("unused_cst", &[n0, n1, n2]);
        builder.push("shadowed", &[n0]);
        let storage = InMemoryStorage::from_numbered(builder.finish());

        // Layer 1 introduces a brand-new string constant not in `storage`'s dictionary
        // and defines `shadowed`, which the store holds a row of: its rule adds none to it.
        let lib = crate::parse_program(
            "reach(X, Y) :- edge(X, Y).\n\
             reach(X, Z) :- reach(X, Y), edge(Y, Z).\n\
             tagged(X, \"from_library\") :- node(X, \"call_expr\").\n\
             shadowed(X) :- edge(X, 999).\n",
        )
        .expect("lib");
        let lib_derived = crate::evaluate(&lib, &storage, None).expect("lib eval");
        let layer1 = crate::Layered::new(&storage, &lib_derived);
        assert!(layer1.numbered().is_some());

        // Layer 2 reads both base predicates (`node`, `edge`) and layer-1 derived ones
        // (`reach`, `tagged`, `shadowed`), introducing another new string constant.
        let rule = crate::parse_program(
            "finding(X, Y, \"from_rule\") :- reach(X, Y), tagged(Y, \"from_library\").\n\
             leaked(X) :- shadowed(X).\n\
             finding(X, Y, Kind), node(X, NodeKind)\n",
        )
        .expect("rule");
        let rule_derived = crate::evaluate(&rule, &layer1, None).expect("rule eval");
        assert_eq!(
            rule_derived.len("leaked"),
            1,
            "the store's row of `shadowed`"
        );

        // Query over layer 2 via DatafoxClient::eval.
        let layer2 = crate::Layered::new(&layer1, &rule_derived);
        assert!(layer2.numbered().is_some());
        let client = crate::DatafoxClient::new(crate::DatafoxConfig::new(&layer2)).expect("client");
        let results: Vec<_> = client.eval(&rule.queries[0]).expect("eval").collect();
        assert_eq!(results.len(), 2);
        let int = |v: Option<&Value>| match v {
            Some(Value::Integer(n)) => *n,
            other => panic!("expected integer, got {other:?}"),
        };
        let mut pairs: Vec<(i64, i64, String, String)> = results
            .iter()
            .map(|s| {
                (
                    int(s.lookup("X")),
                    int(s.lookup("Y")),
                    s.lookup("Kind")
                        .and_then(Value::as_str)
                        .expect("Kind")
                        .to_owned(),
                    s.lookup("NodeKind")
                        .and_then(Value::as_str)
                        .expect("NodeKind")
                        .to_owned(),
                )
            })
            .collect();
        pairs.sort();
        assert_eq!(
            pairs,
            vec![
                (0, 2, "from_rule".to_owned(), "call_expr".to_owned()),
                (1, 2, "from_rule".to_owned(), "ident".to_owned()),
            ]
        );

        // Ground query (0 variables), and `shadowed` over layer 2: still the store's row.
        let ground = crate::parse_query("edge(0, 1)").expect("ground");
        assert_eq!(client.eval(&ground).expect("ground eval").count(), 1);
        let shadowed = crate::parse_query("shadowed(X)").expect("shadowed");
        assert_eq!(client.eval(&shadowed).expect("shadowed eval").count(), 1);

        // None of the base predicates in `storage` were ever decoded into Value tuples!
        let numbered = storage.numbered().expect("numbered");
        for predicate in ["edge", "node", "unused_cst", "shadowed"] {
            assert!(
                numbered.decoded[predicate].get().is_none(),
                "predicate `{predicate}` should not have been decoded"
            );
        }

        // Mismatched store + derived safely declines `numbered()` and falls back to values.
        let mut other_builder = super::NumberedFactsBuilder::new();
        let o0 = other_builder.u32(0);
        let o1 = other_builder.u32(1);
        other_builder.push("other", &[o0, o1]);
        let other = InMemoryStorage::from_numbered(other_builder.finish());
        let mismatched = crate::Layered::new(&other, &lib_derived);
        assert!(mismatched.numbered().is_none());
        let mismatched_client =
            crate::DatafoxClient::new(crate::DatafoxConfig::new(&mismatched)).expect("client");
        let q = crate::parse_query("other(X, Y), tagged(X, Kind)").expect("q");
        let answers: Vec<_> = mismatched_client.eval(&q).expect("fallback eval").collect();
        assert_eq!(answers.len(), 1);
        assert_eq!(
            answers[0].lookup("Kind"),
            Some(&Value::string("from_library"))
        );
    }
}
