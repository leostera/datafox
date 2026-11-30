use std::collections::BTreeMap;
use std::slice;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tracing::debug;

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
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InMemoryStorage {
    facts: BTreeMap<String, Vec<FactTuple>>,
    indexes: BTreeMap<String, BTreeMap<(usize, Value), Vec<usize>>>,
}

impl InMemoryStorage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_facts(facts: impl IntoIterator<Item = (String, Vec<FactTuple>)>) -> Self {
        let mut storage = Self::new();
        for (predicate, tuples) in facts {
            for tuple in tuples {
                storage.insert(predicate.clone(), tuple);
            }
        }
        storage
    }

    pub fn insert(&mut self, predicate: impl Into<String>, tuple: FactTuple) {
        let predicate = predicate.into();
        let tuple_index = self.facts.get(&predicate).map_or(0, Vec::len);

        for (value_index, value) in tuple.iter().cloned().enumerate() {
            self.indexes
                .entry(predicate.clone())
                .or_default()
                .entry((value_index, value))
                .or_default()
                .push(tuple_index);
        }

        self.facts.entry(predicate).or_default().push(tuple);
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
        self.facts.contains_key(predicate)
    }

    pub fn predicates(&self) -> impl Iterator<Item = &str> {
        self.facts.keys().map(String::as_str)
    }
}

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
        let Some(facts) = self.facts.get(predicate) else {
            return FactScan::Empty;
        };

        match best_index(self, predicate, pattern) {
            BestIndex::Unbound => FactScan::All {
                iter: facts.iter(),
                pattern,
            },
            BestIndex::Absent => FactScan::Empty,
            BestIndex::Tuples(tuple_indexes) => FactScan::Indexed {
                facts,
                tuple_indexes: tuple_indexes.iter(),
                pattern,
            },
        }
    }

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        let Some(facts) = self.facts.get(predicate) else {
            return FactEstimate::exact(0);
        };

        match best_index(self, predicate, pattern) {
            BestIndex::Unbound => FactEstimate::upper_bound(facts.len()),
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
    Tuples(&'a Vec<usize>),
}

fn best_index<'a>(
    storage: &'a InMemoryStorage,
    predicate: &str,
    pattern: &[Option<Value>],
) -> BestIndex<'a> {
    let mut best = BestIndex::Unbound;
    for (value_index, value) in pattern.iter().enumerate() {
        let Some(value) = value else { continue };
        let Some(tuple_indexes) = storage
            .indexes
            .get(predicate)
            .and_then(|indexes| indexes.get(&(value_index, value.clone())))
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
}
