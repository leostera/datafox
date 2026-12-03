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
use rayon::prelude::*;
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

/// The hash of `value`: of an integer, or of a text as [`hash_text`] hashes it.
fn hash(value: &Value) -> u64 {
    match value {
        Value::Integer(integer) => hash_integer(*integer),
        Value::String(text) => hash_text(text),
    }
}

pub(crate) fn hash_text(text: &str) -> u64 {
    FxBuildHasher.hash_one(text)
}

/// The most bytes a text kept as two words has: [`Unnumbered::Short`].
const SHORT: usize = 15;

/// A text of at most [`SHORT`] bytes as two words: its bytes, then zeros, with its length
/// in the last byte. Two are the same text exactly when their words are.
#[inline]
fn pack(text: &str) -> [u64; 2] {
    debug_assert!(text.len() <= SHORT, "a short text");
    let mut bytes = [0_u8; 16];
    bytes[..text.len()].copy_from_slice(text.as_bytes());
    bytes[15] = u8::try_from(text.len()).expect("a short text");
    let (low, high) = bytes.split_at(8);
    [
        u64::from_le_bytes(low.try_into().expect("eight bytes")),
        u64::from_le_bytes(high.try_into().expect("eight bytes")),
    ]
}

/// The text [`pack`] made `words` of.
fn unpack(words: [u64; 2]) -> Arc<str> {
    let mut bytes = [0_u8; 16];
    bytes[..8].copy_from_slice(&words[0].to_le_bytes());
    bytes[8..].copy_from_slice(&words[1].to_le_bytes());
    let len = usize::from(bytes[15]);
    Arc::from(std::str::from_utf8(&bytes[..len]).expect("packed from a text"))
}

pub(crate) fn hash_integer(integer: i64) -> u64 {
    FxBuildHasher.hash_one(integer)
}

/// How many parts a store's dictionary keeps its values in, by their hash: as many as
/// cores could number values at once.
const SHARDS: usize = 64;

/// The part of a dictionary's values of `shards` parts that a value of `hash` is in.
/// Bits 32 and up: the ones its hash tables don't use to place it.
#[inline]
fn shard(hash: u64, shards: usize) -> usize {
    // A truncation, on purpose: the bits above 32 pick the part.
    #[allow(clippy::cast_possible_truncation)]
    let high = (hash >> 32) as usize;
    high & (shards - 1)
}

/// A value read from text, not numbered yet: borrowed from the text it was read from, or
/// a short text, kept as two words, so telling two apart reads no text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Unnumbered<'t> {
    /// A text of more than [`SHORT`] bytes.
    Text(&'t str),
    /// A text of at most [`SHORT`] bytes, [`pack`]ed.
    Short([u64; 2]),
    /// An integer that isn't its own number.
    Integer(i64),
}

impl<'t> Unnumbered<'t> {
    /// `text`, short or not: two texts are the same exactly when theirs are.
    #[inline]
    pub(crate) fn text(text: &'t str) -> Self {
        if text.len() <= SHORT {
            Self::Short(pack(text))
        } else {
            Self::Text(text)
        }
    }

    fn is(self, value: &Value) -> bool {
        match (self, value) {
            (Self::Text(text), Value::String(other)) => text == &**other,
            (Self::Short(words), Value::String(other)) => {
                other.len() <= SHORT && pack(other) == words
            }
            (Self::Integer(integer), Value::Integer(other)) => integer == *other,
            _ => false,
        }
    }

    fn value(self) -> Value {
        match self {
            Self::Text(text) => Value::String(Arc::from(text)),
            Self::Short(words) => Value::String(unpack(words)),
            Self::Integer(integer) => Value::Integer(integer),
        }
    }
}

/// The values one part of a text has that aren't their own numbers, each once, numbered
/// from [`NUMBERED`] up in the order found: until [`Dictionary::number_found`] numbers
/// them for good.
#[derive(Debug)]
pub(crate) struct Found<'t> {
    values: Vec<Unnumbered<'t>>,
    hashes: Vec<u64>,
    positions: HashTable<u32>,
}

impl<'t> Found<'t> {
    /// Room for `values` values: finding more grows it.
    pub(crate) fn with_capacity(values: usize) -> Self {
        Self {
            values: Vec::with_capacity(values),
            hashes: Vec::with_capacity(values),
            positions: HashTable::with_capacity(values),
        }
    }

    /// Whether this part found any values not already in the dictionary.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The number this part gives `value`, whose hash, of its text ([`hash_text`]) or
    /// integer ([`hash_integer`]), is `hash`: `base` and up, in the order found.
    #[inline]
    pub(crate) fn number_from(&mut self, base: u32, value: Unnumbered<'t>, hash: u64) -> u32 {
        let values = &self.values;
        let at = match self
            .positions
            .find(hash, |&at| values[at as usize] == value)
        {
            Some(&at) => at,
            None => {
                let at = u32::try_from(self.values.len()).expect("fewer than 2^31 values");
                self.values.push(value);
                self.hashes.push(hash);
                let hashes = &self.hashes;
                self.positions
                    .insert_unique(hash, at, |&at| hashes[at as usize]);
                at
            }
        };
        base.checked_add(at).expect("fewer than 2^31 values")
    }

    /// The number this part gives `value`, whose hash, of its text ([`hash_text`]) or
    /// integer ([`hash_integer`]), is `hash`: [`NUMBERED`] and up, in the order found.
    #[cfg(test)]
    #[inline]
    pub(crate) fn number(&mut self, value: Unnumbered<'t>, hash: u64) -> u32 {
        self.number_from(NUMBERED, value, hash)
    }
}

/// What one part of a dictionary numbered of the values parts of a text found: the values
/// new to it, with their hashes, and for each part of the text, the number of each of the
/// part's values in it, in the order found: the dictionary's, or the position among the
/// new.
type ShardNumbers<'t> = (Vec<(Unnumbered<'t>, u64)>, Vec<Vec<u32>>);

/// Values that aren't their own numbers, numbered from where it starts up, each once, in
/// the order they were numbered. A dictionary may extend a parent dictionary, numbering
/// only the values the parent doesn't have.
#[derive(Debug, Clone)]
pub(crate) struct Dictionary {
    parent: Option<Arc<Dictionary>>,
    first: u32,
    values: Vec<Value>,
    /// Each value's hash: growing `positions` reads these, not the values.
    hashes: Vec<u64>,
    /// Each value's position in `values`, by its hash, in parts by [`shard`]: a part
    /// for each core that numbers values at once.
    positions: Vec<HashTable<u32>>,
}

impl Default for Dictionary {
    /// A store's: numbered from [`NUMBERED`] up, by as many cores as there are parts.
    fn default() -> Self {
        Self::new(NUMBERED, SHARDS)
    }
}

impl Dictionary {
    fn new(first: u32, shards: usize) -> Self {
        debug_assert!(first >= NUMBERED, "a dictionary numbers from 2^31 up");
        debug_assert!(shards.is_power_of_two(), "a hash picks a part by its bits");
        Self {
            parent: None,
            first,
            values: Vec::new(),
            hashes: Vec::new(),
            positions: (0..shards).map(|_| HashTable::new()).collect(),
        }
    }

    /// An empty dictionary whose first number is `first`: where the one it extends ends.
    pub(crate) fn starting_at(first: u32) -> Self {
        Self::new(first, 1)
    }

    /// One past the last number it gave: where a dictionary that extends it starts.
    pub(crate) fn end(&self) -> u32 {
        self.first + u32::try_from(self.values.len()).expect("fewer than 2^31 values")
    }

    /// Whether `self` is `ancestor` or extends it through its parent chain.
    pub(crate) fn extends(self: &Arc<Self>, ancestor: &Arc<Self>) -> bool {
        let mut current = Some(self);
        while let Some(dictionary) = current {
            if Arc::ptr_eq(dictionary, ancestor) {
                return true;
            }
            current = dictionary.parent.as_ref();
        }
        false
    }

    /// The number of `value`, if it has one: an integer in `0..2^31` is its own number,
    /// and any other is looked up in this dictionary and its parents.
    pub(crate) fn find(&self, value: &Value) -> Option<u32> {
        if let Some(number) = own_number(value) {
            return Some(number);
        }
        self.find_hashed(hash(value), value)
    }

    fn find_hashed(&self, hash: u64, value: &Value) -> Option<u32> {
        let mut current = Some(self);
        while let Some(dictionary) = current {
            if !dictionary.values.is_empty()
                && let Some(&at) = dictionary.positions[shard(hash, dictionary.positions.len())]
                    .find(hash, |&at| dictionary.values[at as usize] == *value)
            {
                return Some(dictionary.first + at);
            }
            current = dictionary.parent.as_deref();
        }
        None
    }

    /// Whether this dictionary (and its parents) hold no values.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.values.is_empty() && self.parent.as_deref().is_none_or(Self::is_empty)
    }

    /// Looks up an unnumbered value in this dictionary and its parents by precomputed hash.
    #[inline]
    pub(crate) fn find_unnumbered(&self, hash: u64, value: Unnumbered<'_>) -> Option<u32> {
        let mut current = Some(self);
        while let Some(dictionary) = current {
            if !dictionary.values.is_empty()
                && let Some(&at) = dictionary.positions[shard(hash, dictionary.positions.len())]
                    .find(hash, |&at| value.is(&dictionary.values[at as usize]))
            {
                return Some(dictionary.first + at);
            }
            current = dictionary.parent.as_deref();
        }
        None
    }

    fn number_hashed(&mut self, hash: u64, value: &Value) -> u32 {
        if let Some(number) = self.find_hashed(hash, value) {
            return number;
        }
        let number = self.end();
        assert!(number < u32::MAX, "fewer than 2^31 values are numbered");
        let hashes = &self.hashes;
        let shards = self.positions.len();
        self.positions[shard(hash, shards)]
            .insert_unique(hash, number - self.first, |&at| hashes[at as usize]);
        self.values.push(value.clone());
        self.hashes.push(hash);
        number
    }

    /// Numbers the values each part of a text found, on every core: returns, for each part,
    /// the number of each value it found, in the order found.
    ///
    /// A part of the dictionary's values is numbered by one core: it finds which of the
    /// values whose hash puts them in it the dictionary has, and numbers the others, in
    /// the order of the parts that found them. Then the values new to each part are
    /// numbered after the last part's, and each part of the text reads its numbers.
    pub(crate) fn number_found(&mut self, found: &[Found<'_>]) -> Vec<Vec<u32>> {
        debug_assert!(
            self.parent.is_none(),
            "parallel load numbers into a root dictionary"
        );
        if found.iter().map(|part| part.values.len()).sum::<usize>() < 4096 {
            return found
                .iter()
                .map(|part| {
                    part.values
                        .iter()
                        .zip(&part.hashes)
                        .map(|(value, &hash)| self.number_unnumbered(hash, *value))
                        .collect()
                })
                .collect();
        }
        let shards = self.positions.len();
        // Each part of the text's values, by the part of the dictionary they're in.
        let by_shard: Vec<Vec<Vec<u32>>> = found
            .par_iter()
            .map(|part| {
                let per_shard = (part.values.len() / shards).saturating_add(4);
                let mut by_shard: Vec<Vec<u32>> =
                    (0..shards).map(|_| Vec::with_capacity(per_shard)).collect();
                for (at, &hash) in part.hashes.iter().enumerate() {
                    let at = u32::try_from(at).expect("fewer than 2^31 values");
                    by_shard[shard(hash, shards)].push(at);
                }
                by_shard
            })
            .collect();
        let Self {
            parent: _,
            first,
            values,
            hashes,
            positions,
        } = self;
        let (first, existing) = (*first, &*values);
        let numbered: Vec<ShardNumbers<'_>> = positions
            .par_iter()
            .enumerate()
            .map(|(at, table)| {
                // Sized for every value of the part at once: at most that many are new.
                let most: usize = by_shard.iter().map(|by_shard| by_shard[at].len()).sum();
                let mut new: Vec<(Unnumbered<'_>, u64)> = Vec::with_capacity(most);
                let mut new_positions: HashTable<u32> = HashTable::with_capacity(most);
                let numbers = found
                    .iter()
                    .zip(&by_shard)
                    .map(|(part, by_shard)| {
                        by_shard[at]
                            .iter()
                            .map(|&local| {
                                let value = part.values[local as usize];
                                let hash = part.hashes[local as usize];
                                if let Some(&old) =
                                    table.find(hash, |&old| value.is(&existing[old as usize]))
                                {
                                    return first + old;
                                }
                                let same = |&other: &u32| new[other as usize].0 == value;
                                if let Some(&other) = new_positions.find(hash, same) {
                                    return other;
                                }
                                let other = u32::try_from(new.len()).expect("fewer than 2^31");
                                new.push((value, hash));
                                new_positions
                                    .insert_unique(hash, other, |&other| new[other as usize].1);
                                other
                            })
                            .collect()
                    })
                    .collect();
                (new, numbers)
            })
            .collect();
        // Where each part's new values start among the dictionary's.
        let mut starts = Vec::with_capacity(shards);
        let mut next = values.len();
        for (new, _) in &numbered {
            starts.push(next);
            next += new.len();
        }
        assert!(
            u64::from(first) + next as u64 <= u64::from(u32::MAX),
            "fewer than 2^31 values are numbered"
        );
        let added = next - values.len();
        let made: Vec<Vec<Value>> = numbered
            .par_iter()
            .map(|(new, _)| new.iter().map(|(value, _)| value.value()).collect())
            .collect();
        values.reserve(added);
        for made in made {
            values.extend(made);
        }
        let old_hashes_len = hashes.len();
        hashes.resize(next, 0);
        {
            let mut rest = &mut hashes[old_hashes_len..];
            let mut hash_slices = Vec::with_capacity(shards);
            for (new, _) in &numbered {
                let (part, after) = std::mem::take(&mut rest).split_at_mut(new.len());
                hash_slices.push(part);
                rest = after;
            }
            hash_slices
                .into_par_iter()
                .zip(&numbered)
                .for_each(|(dst, (new, _))| {
                    for (slot, &(_, hash)) in dst.iter_mut().zip(new) {
                        *slot = hash;
                    }
                });
        }
        let hashes = &*hashes;
        positions
            .par_iter_mut()
            .zip(&numbered)
            .zip(&starts)
            .for_each(|((table, (new, _)), &start)| {
                table.reserve(new.len(), |&at| hashes[at as usize]);
                for (offset, &(_, hash)) in new.iter().enumerate() {
                    let at = u32::try_from(start + offset).expect("fewer than 2^31 values");
                    table.insert_unique(hash, at, |&at| hashes[at as usize]);
                }
            });
        found
            .par_iter()
            .zip(&by_shard)
            .enumerate()
            .map(|(part, (found, by_shard))| {
                let mut numbers = vec![0; found.values.len()];
                for (shard, locals) in by_shard.iter().enumerate() {
                    let (_, of_parts) = &numbered[shard];
                    for (&local, &number) in locals.iter().zip(&of_parts[part]) {
                        numbers[local as usize] = if number >= NUMBERED {
                            number
                        } else {
                            let at = starts[shard] + number as usize;
                            first + u32::try_from(at).expect("fewer than 2^31 values")
                        };
                    }
                }
                numbers
            })
            .collect()
    }

    pub(crate) fn number_unnumbered(&mut self, hash: u64, value: Unnumbered<'_>) -> u32 {
        if let Some(number) = self.find_unnumbered(hash, value) {
            return number;
        }
        self.number_hashed(hash, &value.value())
    }

    /// The number of `value`, numbering it if it isn't yet. An integer that is its own
    /// number isn't a dictionary's to give: see [`own_number`].
    pub(crate) fn number(&mut self, value: &Value) -> u32 {
        debug_assert!(own_number(value).is_none(), "{value} is its own number");
        self.number_hashed(hash(value), value)
    }

    /// The value it (or a parent dictionary) numbered `number`, if any did.
    pub(crate) fn value(&self, number: u32) -> Option<&Value> {
        let mut current = Some(self);
        while let Some(dictionary) = current {
            if let Some(at) = number.checked_sub(dictionary.first) {
                return dictionary.values.get(at as usize);
            }
            current = dictionary.parent.as_deref();
        }
        None
    }

    /// Decodes `number`: an integer below [`NUMBERED`] is its own value; any other comes
    /// from this dictionary or a parent.
    ///
    /// # Panics
    /// If neither this dictionary nor its parents gave `number`.
    pub(crate) fn decode(&self, number: u32) -> Cow<'_, Value> {
        if number < NUMBERED {
            return Cow::Owned(Value::Integer(i64::from(number)));
        }
        Cow::Borrowed(
            self.value(number)
                .expect("a number this dictionary or a parent gave"),
        )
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

    /// Freezes this numbering into a shared dictionary: the store's directly if this
    /// evaluation numbered nothing new, or a child dictionary extending it otherwise.
    pub(crate) fn into_dictionary(mut self) -> Arc<Dictionary> {
        if self.own.values.is_empty() {
            self.store
        } else {
            self.own.parent = Some(self.store);
            Arc::new(self.own)
        }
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

    /// Numbers the values of `parts` of a text, as the parts of a load would find them.
    fn number_parts(dictionary: &mut Dictionary, parts: &[Vec<Unnumbered<'_>>]) -> Vec<Vec<u32>> {
        let found: Vec<Found<'_>> = parts
            .iter()
            .map(|values| {
                let mut found = Found::with_capacity(0);
                for &value in values {
                    // A text read hashes as the value it is.
                    found.number(value, hash(&value.value()));
                }
                found
            })
            .collect();
        let numbers = dictionary.number_found(&found);
        for (found, numbers) in found.iter().zip(&numbers) {
            assert_eq!(found.values.len(), numbers.len());
            for (value, &number) in found.values.iter().zip(numbers) {
                assert_eq!(dictionary.value(number), Some(&value.value()));
            }
        }
        numbers
    }

    #[test]
    fn values_found_in_parts_of_a_text_have_one_number_each() {
        // Enough values that the parts of the dictionary number them on every core.
        let texts: Vec<String> = (0..20_000).map(|n| format!("symbol-{n}")).collect();
        let mut dictionary = Dictionary::default();
        let before = dictionary.number(&Value::string("symbol-7"));
        let parts: Vec<Vec<Unnumbered<'_>>> = (0..5)
            .map(|part| {
                texts
                    .iter()
                    .skip(part * 3000)
                    .take(8000)
                    .map(|text| Unnumbered::text(text))
                    .chain([Unnumbered::Integer(-1), Unnumbered::Integer(1 << 40)])
                    .collect()
            })
            .collect();
        let numbers = number_parts(&mut dictionary, &parts);
        let mut of: std::collections::HashMap<Unnumbered<'_>, u32> = Default::default();
        for (values, numbers) in parts.iter().zip(&numbers) {
            let mut seen = std::collections::HashSet::new();
            let distinct = values.iter().filter(|value| seen.insert(**value));
            for (value, &number) in distinct.zip(numbers) {
                assert_eq!(*of.entry(*value).or_insert(number), number, "{value:?}");
            }
        }
        assert_eq!(
            of[&Unnumbered::text("symbol-7")],
            before,
            "the number it had"
        );
        let distinct: std::collections::BTreeSet<u32> = of.values().copied().collect();
        assert_eq!(
            distinct.len(),
            of.len(),
            "different values, different numbers"
        );
        assert_eq!(dictionary.end() - NUMBERED, 20_000 + 2);
        assert_eq!(
            dictionary.number(&Value::string("symbol-19999")),
            of[&Unnumbered::text("symbol-19999")],
            "found as any value is"
        );
    }

    #[test]
    fn a_few_values_found_are_numbered_one_at_a_time() {
        let mut dictionary = Dictionary::default();
        let numbers = number_parts(
            &mut dictionary,
            &[
                vec![Unnumbered::text("a"), Unnumbered::text("b")],
                vec![Unnumbered::text("b"), Unnumbered::Integer(-3)],
            ],
        );
        assert_eq!(numbers[0][1], numbers[1][0], "`b` once");
        assert_eq!(dictionary.end() - NUMBERED, 3);
    }
}
