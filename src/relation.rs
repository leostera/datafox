//! Derived relations: each tuple once, appended and never removed, with indexes built the
//! first time a lookup needs them and kept up to date as tuples are added.
//!
//! Tuples are hashed only to find them, never to resist an adversary, so with a fast hasher.
//! Every lookup compares the tuples it finds against what it looks for, so a collision
//! costs a comparison, never a wrong answer.

use std::hash::{BuildHasher, Hash, Hasher};
use std::ops::Range;
use std::slice;
use std::sync::OnceLock;

use hashbrown::HashTable;
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::{FactEstimate, FactTuple, Value, matches_pattern};

/// The hash of some values, in order: of a whole tuple, or of the columns a lookup knows.
pub(crate) fn hash_values<'v>(values: impl IntoIterator<Item = &'v Value>) -> u64 {
    let mut hasher = FxBuildHasher.build_hasher();
    for value in values {
        value.hash(&mut hasher);
    }
    hasher.finish()
}

/// Tuples by a hash of some of their columns, to their positions, in the order added.
pub(crate) type Index = FxHashMap<u64, Vec<u32>>;

/// The columns a keyed index is by, one bit per column: only the first 64 columns of a
/// tuple can be keys, a lookup compares the others.
pub(crate) type Columns = u64;

/// The largest number of columns a [`Columns`] mask can name.
pub(crate) const KEYED_COLUMNS: usize = 64;

/// One derived relation.
#[derive(Debug, Default)]
pub(crate) struct Relation {
    tuples: Vec<FactTuple>,
    /// Each tuple's [`hash_values`]: growing `members` reads these, not the tuples.
    hashes: Vec<u64>,
    /// Every tuple's position, by the hash of the whole tuple: each tuple once.
    members: HashTable<u32>,
    /// By one column: what a scan through [`crate::FactStore`] looks tuples up by.
    columns: Vec<OnceLock<Index>>,
    /// By the columns a compiled body knows when it reads the relation, built before it
    /// runs ([`Relation::prepare`]).
    keyed: FxHashMap<Columns, Index>,
}

impl Relation {
    /// A relation of `tuples`, each of `arity` values and each once, only to be scanned:
    /// it has no table of its tuples to keep them once as they're added.
    pub(crate) fn read_only(arity: usize, tuples: Vec<FactTuple>) -> Self {
        Self {
            tuples,
            columns: (0..arity).map(|_| OnceLock::new()).collect(),
            ..Self::default()
        }
    }

    pub(crate) fn tuples(&self) -> &[FactTuple] {
        &self.tuples
    }

    pub(crate) fn len(&self) -> usize {
        self.tuples.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tuples.is_empty()
    }

    /// Whether a tuple of exactly `values`, whose [`hash_values`] is `hash`, is in it.
    pub(crate) fn contains(&self, hash: u64, values: &[&Value]) -> bool {
        self.members
            .find(hash, |&ix| {
                let tuple = &self.tuples[ix as usize];
                tuple.len() == values.len() && tuple.iter().zip(values).all(|(a, b)| a == *b)
            })
            .is_some()
    }

    /// Adds `tuple`; returns whether it's new.
    pub(crate) fn insert(&mut self, tuple: FactTuple) -> bool {
        let hash = hash_values(&tuple);
        if self.contains_tuple(hash, &tuple) {
            return false;
        }
        self.push_new(hash, tuple);
        true
    }

    fn contains_tuple(&self, hash: u64, tuple: &[Value]) -> bool {
        self.members
            .find(hash, |&ix| self.tuples[ix as usize] == tuple)
            .is_some()
    }

    /// Makes room for `additional` more tuples, so adding them grows nothing.
    pub(crate) fn reserve(&mut self, additional: usize) {
        let hashes = &self.hashes;
        self.members.reserve(additional, |&at| hashes[at as usize]);
        self.tuples.reserve(additional);
        self.hashes.reserve(additional);
    }

    /// Adds `tuple`, known not to be in the relation, whose [`hash_values`] is `hash`.
    pub(crate) fn push_new(&mut self, hash: u64, tuple: FactTuple) {
        debug_assert!(!self.contains_tuple(hash, &tuple), "a tuple is added once");
        let ix = u32::try_from(self.tuples.len()).expect("fewer than 2^32 tuples in a relation");
        let hashes = &self.hashes;
        self.members
            .insert_unique(hash, ix, |&at| hashes[at as usize]);
        self.hashes.push(hash);
        if self.columns.len() < tuple.len() {
            self.columns.resize_with(tuple.len(), OnceLock::new);
        }
        for (column, value) in tuple.iter().enumerate() {
            if let Some(index) = self.columns[column].get_mut() {
                index.entry(hash_values([value])).or_default().push(ix);
            }
        }
        for (&columns, index) in &mut self.keyed {
            index
                .entry(hash_columns(&tuple, columns))
                .or_default()
                .push(ix);
        }
        self.tuples.push(tuple);
    }

    /// Builds the index by `columns`, if it isn't yet, so [`Relation::keyed`] finds it.
    pub(crate) fn prepare(&mut self, columns: Columns) {
        if self.keyed.contains_key(&columns) {
            return;
        }
        let mut index = Index::default();
        for (ix, tuple) in self.tuples.iter().enumerate() {
            let ix = u32::try_from(ix).expect("fewer than 2^32 tuples in a relation");
            index
                .entry(hash_columns(tuple, columns))
                .or_default()
                .push(ix);
        }
        self.keyed.insert(columns, index);
    }

    /// The positions of the tuples among `range` whose `columns` hash to `key`, ascending:
    /// a superset of those that have the values hashed. `None` if no index by `columns`
    /// was prepared.
    pub(crate) fn keyed(&self, columns: Columns, key: u64, range: Range<usize>) -> Option<&[u32]> {
        let index = self.keyed.get(&columns)?;
        let Some(ixs) = index.get(&key) else {
            return Some(&[]);
        };
        // Positions are pushed in the order tuples are added: ascending.
        let start = ixs.partition_point(|&ix| (ix as usize) < range.start);
        let end = ixs.partition_point(|&ix| (ix as usize) < range.end);
        Some(&ixs[start..end])
    }

    fn column(&self, column: usize) -> Option<&Index> {
        let index = self.columns.get(column)?;
        Some(index.get_or_init(|| {
            let mut index = Index::default();
            for (ix, tuple) in self.tuples.iter().enumerate() {
                if let Some(value) = tuple.get(column) {
                    let ix = u32::try_from(ix).expect("fewer than 2^32 tuples in a relation");
                    index.entry(hash_values([value])).or_default().push(ix);
                }
            }
            index
        }))
    }

    /// The tuples that can match `pattern`: those with the rarest of its bound values, or
    /// every tuple (`Some(None)`) if it binds nothing; `None` if a bound value is in no
    /// tuple.
    fn candidates(&self, pattern: &[Option<Value>]) -> Option<Option<&[u32]>> {
        let mut best: Option<&[u32]> = None;
        for (column, value) in pattern.iter().enumerate() {
            let Some(value) = value else { continue };
            let ixs = self.column(column)?.get(&hash_values([value]))?;
            if best.is_none_or(|best| ixs.len() < best.len()) {
                best = Some(ixs);
            }
        }
        Some(best)
    }

    pub(crate) fn scan<'store, 'pattern>(
        &'store self,
        pattern: &'pattern [Option<Value>],
    ) -> RelationScan<'store, 'pattern> {
        match self.candidates(pattern) {
            None => RelationScan::Empty,
            Some(None) => RelationScan::All {
                tuples: self.tuples.iter(),
                pattern,
            },
            Some(Some(ixs)) => RelationScan::Indexed {
                tuples: &self.tuples,
                ixs: ixs.iter(),
                pattern,
            },
        }
    }

    pub(crate) fn estimate(&self, pattern: &[Option<Value>]) -> FactEstimate {
        match self.candidates(pattern) {
            None => FactEstimate::exact(0),
            Some(None) => FactEstimate::upper_bound(self.tuples.len()),
            Some(Some(ixs)) => FactEstimate::upper_bound(ixs.len()),
        }
    }
}

/// The hash of `tuple`'s values in `columns`, in column order.
pub(crate) fn hash_columns(tuple: &[Value], columns: Columns) -> u64 {
    hash_values(
        tuple
            .iter()
            .take(KEYED_COLUMNS)
            .enumerate()
            .filter(|(column, _)| columns & (1 << column) != 0)
            .map(|(_, value)| value),
    )
}

/// The tuples of a derived relation that match a pattern.
pub enum RelationScan<'store, 'pattern> {
    Empty,
    All {
        tuples: slice::Iter<'store, FactTuple>,
        pattern: &'pattern [Option<Value>],
    },
    Indexed {
        tuples: &'store [FactTuple],
        ixs: slice::Iter<'store, u32>,
        pattern: &'pattern [Option<Value>],
    },
}

impl<'store> Iterator for RelationScan<'store, '_> {
    type Item = &'store FactTuple;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::All { tuples, pattern } => tuples.find(|tuple| matches_pattern(pattern, tuple)),
            Self::Indexed {
                tuples,
                ixs,
                pattern,
            } => ixs.find_map(|&ix| {
                let tuple = &tuples[ix as usize];
                matches_pattern(pattern, tuple).then_some(tuple)
            }),
        }
    }
}

/// Tuples, each once, in the order first inserted, with the hash of each.
#[derive(Default)]
pub(crate) struct Distinct {
    tuples: Vec<(u64, FactTuple)>,
    members: HashTable<u32>,
}

impl Distinct {
    /// Adds a tuple of `values`, whose [`hash_values`] is `hash`, unless it's in already:
    /// returns whether it's new. Only a new tuple is copied.
    pub(crate) fn insert(&mut self, hash: u64, values: &[&Value]) -> bool {
        self.position(hash, values).1
    }

    /// Where the tuple of `values`, whose [`hash_values`] is `hash`, is in the order tuples
    /// were first inserted, and whether it's new: a new one is added, and copied.
    pub(crate) fn position(&mut self, hash: u64, values: &[&Value]) -> (u32, bool) {
        let tuples = &self.tuples;
        let same = |&at: &u32| {
            let (_, tuple) = &tuples[at as usize];
            tuple.len() == values.len() && tuple.iter().zip(values).all(|(a, b)| a == *b)
        };
        if let Some(&at) = self.members.find(hash, same) {
            return (at, false);
        }
        let at = u32::try_from(self.tuples.len()).expect("fewer than 2^32 distinct tuples");
        self.members
            .insert_unique(hash, at, |&at| tuples[at as usize].0);
        self.tuples
            .push((hash, values.iter().map(|&value| value.clone()).collect()));
        (at, true)
    }

    /// Each tuple, with its hash.
    pub(crate) fn into_tuples(self) -> Vec<(u64, FactTuple)> {
        self.tuples
    }

    /// How many tuples it has.
    pub(crate) fn len(&self) -> usize {
        self.tuples.len()
    }

    /// Takes each tuple, with its hash, in the order they were first inserted, leaving it
    /// empty with room for as many again.
    ///
    /// The next round of a fixpoint stages about as many tuples as this one did: a table
    /// that size grows little, and stays as near the cache as this round's, where the
    /// largest round's table, kept, wouldn't for the smaller rounds after it.
    pub(crate) fn drain(&mut self) -> std::vec::Drain<'_, (u64, FactTuple)> {
        self.members = HashTable::with_capacity(self.tuples.len());
        self.tuples.drain(..)
    }
}

/// Relations by name, each with a number: what a compiled body reads it by.
#[derive(Debug, Default)]
pub(crate) struct Relations {
    numbers: FxHashMap<String, usize>,
    relations: Vec<Relation>,
}

impl Relations {
    /// `relations` empty relations, numbered, none named yet.
    pub(crate) fn numbered(relations: usize) -> Self {
        Self {
            numbers: FxHashMap::default(),
            relations: (0..relations).map(|_| Relation::default()).collect(),
        }
    }

    /// Names the relation numbered `number` `predicate`.
    pub(crate) fn name(&mut self, number: usize, predicate: &str) {
        debug_assert!(number < self.relations.len(), "a relation has its number");
        self.numbers.insert(predicate.to_owned(), number);
    }

    pub(crate) fn number(&self, predicate: &str) -> Option<usize> {
        self.numbers.get(predicate).copied()
    }

    pub(crate) fn get(&self, predicate: &str) -> Option<&Relation> {
        self.number(predicate).map(|number| &self.relations[number])
    }

    pub(crate) fn by_number(&self, number: usize) -> &Relation {
        &self.relations[number]
    }

    pub(crate) fn by_number_mut(&mut self, number: usize) -> &mut Relation {
        &mut self.relations[number]
    }

    /// The number of `predicate`'s relation, an empty one if there's none yet.
    pub(crate) fn define(&mut self, predicate: &str) -> usize {
        if let Some(number) = self.number(predicate) {
            return number;
        }
        let number = self.relations.len();
        self.relations.push(Relation::default());
        self.numbers.insert(predicate.to_owned(), number);
        number
    }

    pub(crate) fn entry(&mut self, predicate: &str) -> &mut Relation {
        let number = self.define(predicate);
        &mut self.relations[number]
    }

    pub(crate) fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> RelationScan<'store, 'pattern> {
        self.get(predicate)
            .map_or(RelationScan::Empty, |relation| relation.scan(pattern))
    }

    pub(crate) fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        self.get(predicate)
            .map_or(FactEstimate::exact(0), |relation| {
                relation.estimate(pattern)
            })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.relations.iter().all(Relation::is_empty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tuple(values: &[i64]) -> FactTuple {
        values.iter().copied().map(Value::integer).collect()
    }

    #[test]
    fn a_tuple_is_kept_once() {
        let mut relation = Relation::default();
        assert!(relation.insert(tuple(&[1, 2])));
        assert!(!relation.insert(tuple(&[1, 2])));
        assert!(relation.insert(tuple(&[2, 1])));
        assert_eq!(relation.len(), 2);
        let (one, two) = (Value::integer(1), Value::integer(2));
        assert!(relation.contains(hash_values([&one, &two]), &[&one, &two]));
        assert!(!relation.contains(hash_values([&one, &one]), &[&one, &one]));
    }

    #[test]
    fn a_keyed_index_finds_tuples_added_before_and_after_it_is_built() {
        let mut relation = Relation::default();
        relation.insert(tuple(&[1, 2, 3]));
        relation.insert(tuple(&[1, 5, 3]));
        relation.prepare(0b101);
        relation.insert(tuple(&[1, 9, 3]));
        relation.insert(tuple(&[2, 9, 3]));
        let key = hash_values([&Value::integer(1), &Value::integer(3)]);
        assert_eq!(relation.keyed(0b101, key, 0..4), Some(&[0, 1, 2][..]));
        assert_eq!(relation.keyed(0b101, key, 1..3), Some(&[1, 2][..]));
        assert_eq!(relation.keyed(0b011, key, 0..4), None, "never prepared");
    }
}
