//! Values as numbers. An evaluation over numbers compares, hashes and stores each value as
//! its number, and reads the value itself only where a builtin needs it, or an answer does.
//!
//! An integer in `0..2^31` is its own number, so integer facts are numbered without a
//! dictionary. Any other value is numbered by a dictionary, from `2^31` up, in the order
//! it was first numbered. Two values are the same exactly when their numbers are.

use std::borrow::Cow;
use std::hash::BuildHasher;
use std::sync::Arc;

use hashbrown::HashTable;
use rustc_hash::FxBuildHasher;

use crate::Value;

/// The first number a dictionary gives: a number below it is the integer it is.
pub(crate) const NUMBERED: u32 = 1 << 31;

/// The number of `value`, if it's its own: a non-negative integer below [`NUMBERED`].
#[inline]
pub(crate) fn own_number(value: &Value) -> Option<u32> {
    match value {
        Value::Integer(integer) => u32::try_from(*integer).ok().filter(|&n| n < NUMBERED),
        Value::String(_) => None,
    }
}

fn hash(value: &Value) -> u64 {
    FxBuildHasher.hash_one(value)
}

/// Values that aren't their own numbers, numbered from where it starts up, each once, in
/// the order they were numbered.
#[derive(Debug, Clone)]
pub(crate) struct Dictionary {
    first: u32,
    values: Vec<Value>,
    /// Each value's hash: growing `positions` reads these, not the values.
    hashes: Vec<u64>,
    /// Each value's position in `values`, by its hash.
    positions: HashTable<u32>,
}

impl Default for Dictionary {
    fn default() -> Self {
        Self::starting_at(NUMBERED)
    }
}

impl Dictionary {
    /// An empty dictionary whose first number is `first`: where the one it extends ends.
    pub(crate) fn starting_at(first: u32) -> Self {
        debug_assert!(first >= NUMBERED, "a dictionary numbers from 2^31 up");
        Self {
            first,
            values: Vec::new(),
            hashes: Vec::new(),
            positions: HashTable::new(),
        }
    }

    /// One past the last number it gave: where a dictionary that extends it starts.
    pub(crate) fn end(&self) -> u32 {
        self.first + u32::try_from(self.values.len()).expect("fewer than 2^31 values")
    }

    fn find_hashed(&self, hash: u64, value: &Value) -> Option<u32> {
        let values = &self.values;
        self.positions
            .find(hash, |&at| values[at as usize] == *value)
            .map(|&at| self.first + at)
    }

    fn number_hashed(&mut self, hash: u64, value: &Value) -> u32 {
        if let Some(number) = self.find_hashed(hash, value) {
            return number;
        }
        let number = self.end();
        assert!(number < u32::MAX, "fewer than 2^31 values are numbered");
        let hashes = &self.hashes;
        self.positions
            .insert_unique(hash, number - self.first, |&at| hashes[at as usize]);
        self.values.push(value.clone());
        self.hashes.push(hash);
        number
    }

    /// The number of `value`, numbering it if it isn't yet. An integer that is its own
    /// number isn't a dictionary's to give: see [`own_number`].
    pub(crate) fn number(&mut self, value: &Value) -> u32 {
        debug_assert!(own_number(value).is_none(), "{value} is its own number");
        self.number_hashed(hash(value), value)
    }

    /// The value it numbered `number`, if it did.
    pub(crate) fn value(&self, number: u32) -> Option<&Value> {
        let at = number.checked_sub(self.first)?;
        self.values.get(at as usize)
    }
}

/// The numbers of one evaluation: its store's dictionary, then a dictionary of its own for
/// the values it numbers that the store's doesn't have, such as a rule's constants.
#[derive(Debug, Clone)]
pub(crate) struct Numbering {
    store: Arc<Dictionary>,
    own: Dictionary,
}

impl Numbering {
    pub(crate) fn new(store: Arc<Dictionary>) -> Self {
        let own = Dictionary::starting_at(store.end());
        Self { store, own }
    }

    /// The number of `value`, if it has one: if no number is `value`'s, no row has it.
    pub(crate) fn find(&self, value: &Value) -> Option<u32> {
        if let Some(number) = own_number(value) {
            return Some(number);
        }
        let hash = hash(value);
        self.store
            .find_hashed(hash, value)
            .or_else(|| self.own.find_hashed(hash, value))
    }

    /// The number of `value`, numbering it if it has none yet.
    pub(crate) fn number(&mut self, value: &Value) -> u32 {
        if let Some(number) = own_number(value) {
            return number;
        }
        let hash = hash(value);
        match self.store.find_hashed(hash, value) {
            Some(number) => number,
            None => self.own.number_hashed(hash, value),
        }
    }

    /// The value numbered `number`.
    ///
    /// # Panics
    /// If this numbering didn't give `number`.
    pub(crate) fn value(&self, number: u32) -> Cow<'_, Value> {
        if number < NUMBERED {
            return Cow::Owned(Value::Integer(i64::from(number)));
        }
        let value = self
            .store
            .value(number)
            .or_else(|| self.own.value(number))
            .expect("a number this numbering gave");
        Cow::Borrowed(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_non_negative_integer_is_its_own_number() {
        assert_eq!(own_number(&Value::integer(0)), Some(0));
        assert_eq!(own_number(&Value::integer(42)), Some(42));
        assert_eq!(own_number(&Value::integer(-1)), None);
        assert_eq!(own_number(&Value::integer(i64::from(NUMBERED))), None);
        assert_eq!(own_number(&Value::string("42")), None);
    }

    #[test]
    fn a_value_has_one_number_and_reads_back_as_itself() {
        let mut store = Dictionary::default();
        let rush = store.number(&Value::string("rush"));
        assert_eq!(store.number(&Value::string("rush")), rush, "numbered once");
        let mut numbering = Numbering::new(Arc::new(store));
        let big = Value::integer(1 << 40);
        let values = [
            Value::string("rush"),
            Value::string("2112"),
            Value::integer(7),
            Value::integer(-7),
            big.clone(),
        ];
        let numbers: Vec<u32> = values.iter().map(|v| numbering.number(v)).collect();
        assert_eq!(numbers[0], rush, "the store's number");
        assert_eq!(numbers[2], 7);
        for (value, &number) in values.iter().zip(&numbers) {
            assert_eq!(numbering.value(number).as_ref(), value);
            assert_eq!(numbering.find(value), Some(number));
        }
        let distinct: std::collections::BTreeSet<u32> = numbers.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            values.len(),
            "different values, different numbers"
        );
        assert_eq!(numbering.find(&Value::string("absent")), None);
        assert_eq!(numbering.number(&big), numbers[4], "numbered once");
    }
}
