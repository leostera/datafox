//! Relations as rows of numbers ([`crate::numbers`]): a row is its relation's arity of
//! numbers, and all of a relation's rows are one array, in the order they were added.
//!
//! - [`Table`]: a derived relation, each row once, with chained indexes kept up to date as
//!   rows are added, for lookups while it grows.
//! - [`Grouped`]: a complete relation's rows grouped by some of their columns, each group's
//!   rows next to each other, for lookups once it's complete.
//! - [`Stored`]: a store's relation, complete, with the groupings evaluations built of it.
//! - [`Staged`]: what a round finds that its relation doesn't have yet.
//! - [`Matrix`]: a relation of two columns as a row of bits for each number of its first,
//!   for a rule that takes whole rows of it.
//!
//! Rows are hashed only to find them, never to resist an adversary, so with a fast hash.
//! Every lookup compares the rows it finds with what it looks for, so a collision costs a
//! comparison, never a wrong answer.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use hashbrown::HashTable;
use rayon::prelude::*;

use crate::numbers::NUMBERED;

/// The end of a chain: no row.
const NONE: u32 = u32::MAX;

const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

/// A multiply that folds its high half into its low: every bit of `word` reaches every bit
/// of the hash, which a table needs of both its ends.
#[inline]
fn fold(word: u64) -> u64 {
    let wide = u128::from(word) * u128::from(MULTIPLIER);
    // Truncations, on purpose: the hash is the low half folded with the high.
    #[allow(clippy::cast_possible_truncation)]
    let (low, high) = (wide as u64, (wide >> 64) as u64);
    low ^ high
}

/// The hash of some numbers, in order: of a row, or of the key a lookup knows.
#[inline]
pub(crate) fn hash_row(row: &[u32]) -> u64 {
    match row {
        [] => fold(0),
        [a] => fold(u64::from(*a)),
        [a, b] => fold(u64::from(*a) | (u64::from(*b) << 32)),
        _ => row.chunks(2).fold(0, |hash, pair| {
            let high = pair.get(1).map_or(0, |&b| u64::from(b) << 32);
            fold(hash ^ (u64::from(pair[0]) | high))
        }),
    }
}

/// The hash of the numbers in `columns` of `row`, as [`hash_row`] hashes them as a key.
#[inline]
fn hash_columns(row: &[u32], columns: &[usize]) -> u64 {
    let mut key = [0_u32; 8];
    if columns.len() <= key.len() {
        for (slot, &column) in key.iter_mut().zip(columns) {
            *slot = row[column];
        }
        hash_row(&key[..columns.len()])
    } else {
        let key: Vec<u32> = columns.iter().map(|&column| row[column]).collect();
        hash_row(&key)
    }
}

/// Whether `row` has `key` in `columns`.
#[inline]
fn has_key(row: &[u32], columns: &[usize], key: &[u32]) -> bool {
    columns
        .iter()
        .zip(key)
        .all(|(&column, &number)| row[column] == number)
}

/// Rows of `arity` numbers, in the order added.
#[derive(Debug, Clone)]
pub(crate) struct Rows {
    arity: usize,
    numbers: Vec<u32>,
    /// How many: rows of no columns have no numbers to count.
    len: usize,
}

impl Rows {
    pub(crate) fn new(arity: usize) -> Self {
        Self {
            arity,
            numbers: Vec::new(),
            len: 0,
        }
    }

    /// The `len` rows of `arity` numbers in `numbers`, one after another.
    pub(crate) fn from_numbers(arity: usize, numbers: Vec<u32>, len: usize) -> Self {
        debug_assert_eq!(numbers.len(), arity * len, "rows of their arity");
        Self {
            arity,
            numbers,
            len,
        }
    }

    /// Adds the `len` rows in `numbers`, one after another.
    pub(crate) fn extend(&mut self, numbers: &[u32], len: usize) {
        debug_assert_eq!(numbers.len(), self.arity * len, "rows of their arity");
        self.numbers.extend_from_slice(numbers);
        self.len += len;
    }

    /// Adds `len` rows of zeros: returns their numbers, to fill in.
    fn grow(&mut self, len: usize) -> &mut [u32] {
        let start = self.numbers.len();
        self.numbers.resize(start + len * self.arity, 0);
        self.len += len;
        &mut self.numbers[start..]
    }

    pub(crate) fn arity(&self) -> usize {
        self.arity
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn row(&self, at: usize) -> &[u32] {
        &self.numbers[at * self.arity..(at + 1) * self.arity]
    }

    /// The numbers of the rows in `range`, one row after another.
    #[inline]
    pub(crate) fn numbers(&self, range: Range<usize>) -> &[u32] {
        &self.numbers[range.start * self.arity..range.end * self.arity]
    }

    /// The rows in `range`, in order.
    #[inline]
    pub(crate) fn each(&self, range: Range<usize>) -> Each<'_> {
        Each::new(
            &self.numbers[range.start * self.arity..range.end * self.arity],
            self.arity,
            range.len(),
        )
    }

    pub(crate) fn push(&mut self, row: &[u32]) {
        debug_assert_eq!(row.len(), self.arity, "a row has its relation's arity");
        self.numbers.extend_from_slice(row);
        self.len += 1;
    }

    /// Adds a row of `numbers`, which are its arity.
    pub(crate) fn push_numbers(&mut self, numbers: impl IntoIterator<Item = u32>) {
        let before = self.numbers.len();
        self.numbers.extend(numbers);
        debug_assert_eq!(
            self.numbers.len() - before,
            self.arity,
            "a row has its relation's arity"
        );
        self.len += 1;
    }

    pub(crate) fn reserve(&mut self, rows: usize) {
        self.numbers.reserve(rows * self.arity);
    }

    fn clear(&mut self) {
        self.numbers.clear();
        self.len = 0;
    }
}

/// Rows, one after another in an array of numbers.
#[derive(Clone)]
pub(crate) struct Each<'r> {
    numbers: &'r [u32],
    arity: usize,
    left: usize,
}

impl<'r> Each<'r> {
    /// The `rows` rows of `arity` numbers in `numbers`.
    #[inline]
    pub(crate) fn new(numbers: &'r [u32], arity: usize, rows: usize) -> Self {
        debug_assert_eq!(numbers.len(), arity * rows, "whole rows");
        Self {
            numbers,
            arity,
            left: rows,
        }
    }
}

impl<'r> Iterator for Each<'r> {
    type Item = &'r [u32];

    #[inline]
    fn next(&mut self) -> Option<&'r [u32]> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let (row, rest) = self.numbers.split_at(self.arity);
        self.numbers = rest;
        Some(row)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

/// A growing relation's rows by the numbers in some of their columns: each key's rows,
/// newest first, as a chain through the rows added before them.
#[derive(Debug, Clone)]
pub(crate) struct Chains {
    columns: Vec<usize>,
    /// Of a key of one number below `limit`, the newest row of each number, found by
    /// indexing, or [`NONE`]: as long as the largest number seen.
    direct: Vec<u32>,
    /// What a key of one number is below to be found by indexing: 0 for a key of more.
    limit: u32,
    /// The newest row of each other key.
    newest: HashTable<u32>,
    /// Each row's previous row of the same key, or [`NONE`].
    previous: Vec<u32>,
}

/// The most numbers [`Chains`] index a key by: what indexing them takes, four bytes each.
const MOST_INDEXED: u32 = 1 << 24;

impl Chains {
    /// `rows` by `columns`: a key of one number below `limit` found by indexing.
    fn new(columns: Vec<usize>, rows: &Rows, limit: u32) -> Self {
        let limit = if columns.len() == 1 {
            limit.min(MOST_INDEXED)
        } else {
            0
        };
        let mut chains = Self {
            columns,
            direct: Vec::new(),
            limit,
            newest: HashTable::new(),
            previous: Vec::with_capacity(rows.len()),
        };
        for at in 0..rows.len() {
            chains.add(rows, u32::try_from(at).expect("fewer than 2^32 rows"));
        }
        chains
    }

    pub(crate) fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// Adds the row at `at` of `rows`, the newest.
    #[inline]
    fn add(&mut self, rows: &Rows, at: u32) {
        let Self {
            columns,
            direct,
            limit,
            newest,
            previous,
        } = self;
        let row = rows.row(at as usize);
        if let [column] = **columns
            && row[column] < *limit
        {
            let number = row[column] as usize;
            if number >= direct.len() {
                let len = (number + 1).max(direct.len() * 2).min(*limit as usize);
                direct.resize(len, NONE);
            }
            previous.push(direct[number]);
            direct[number] = at;
            return;
        }
        let hash = hash_columns(row, columns);
        let same = |&other: &u32| {
            let other = rows.row(other as usize);
            columns.iter().all(|&column| other[column] == row[column])
        };
        if let Some(newest) = newest.find_mut(hash, same) {
            previous.push(*newest);
            *newest = at;
        } else {
            previous.push(NONE);
            newest.insert_unique(hash, at, |&other| {
                hash_columns(rows.row(other as usize), columns)
            });
        }
    }

    /// The positions of the rows among `range` of `rows` whose key is `key`, newest first.
    #[inline]
    pub(crate) fn walk<'c>(&'c self, rows: &Rows, key: &[u32], range: Range<usize>) -> Walk<'c> {
        let columns = &self.columns;
        let next = match *key {
            [number] if number < self.limit => {
                self.direct.get(number as usize).copied().unwrap_or(NONE)
            }
            _ => self
                .newest
                .find(hash_row(key), |&at| {
                    has_key(rows.row(at as usize), columns, key)
                })
                .copied()
                .unwrap_or(NONE),
        };
        Walk {
            previous: &self.previous,
            next,
            range,
        }
    }
}

/// The positions of one key's rows within a range, newest first.
pub(crate) struct Walk<'c> {
    previous: &'c [u32],
    next: u32,
    range: Range<usize>,
}

impl Iterator for Walk<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.next != NONE {
            let at = self.next as usize;
            if at < self.range.start {
                self.next = NONE;
                return None;
            }
            self.next = self.previous[at];
            if at < self.range.end {
                return Some(at);
            }
        }
        None
    }
}

/// A complete relation's rows grouped by the numbers in some of their columns: each key's
/// non-key payload columns next to each other, in the order they were added.
#[derive(Debug)]
pub(crate) struct Grouped {
    columns: Vec<usize>,
    /// Columns stored in `payload`, in ascending order: every column not in `columns`.
    payload_columns: Vec<usize>,
    payload_width: usize,
    by: By,
    /// Where each group starts, in rows; the last is how many rows there are.
    starts: Vec<u32>,
    /// Every row's non-key payload numbers, by group (empty when `payload_width == 0`).
    payload: Vec<u32>,
}

/// How a key finds its group.
#[derive(Debug)]
enum By {
    /// One column of numbers from `first` up, in a range not much larger than the rows:
    /// group `n` is the rows whose column is `first + n`, so a key is its group. Integers
    /// that are their own numbers, or values a dictionary numbered one after another.
    Number { first: u32 },
    /// The key's hash: `keys` has each group's key, one after another.
    Hash {
        groups: HashTable<u32>,
        keys: Vec<u32>,
    },
}

/// A relation's numbers are dense enough to group by directly when they span fewer than
/// this many times its rows, plus a few thousand: then the groups take no more room than
/// a few numbers a row.
const DENSE: usize = 4;

impl Grouped {
    /// `rows`, grouped by `columns`, which are some of theirs.
    pub(crate) fn new(rows: &Rows, columns: Vec<usize>) -> Self {
        debug_assert!(!columns.is_empty(), "a grouping is by a key");
        let arity = rows.arity();
        let payload_columns: Vec<usize> = (0..arity)
            .filter(|column| !columns.contains(column))
            .collect();
        let payload_width = payload_columns.len();
        let all = rows.each(0..rows.len());
        let dense = match columns[..] {
            [column] => {
                let span = |(first, last): (u32, u32), n: u32| (first.min(n), last.max(n));
                let (first, last) = if rows.len() < PARALLEL_GROUPING {
                    all.clone().map(|row| row[column]).fold((u32::MAX, 0), span)
                } else {
                    rows.numbers(0..rows.len())
                        .par_chunks(arity * PARALLEL_GROUPING)
                        .map(|part| {
                            part.chunks_exact(arity)
                                .map(|row| row[column])
                                .fold((u32::MAX, 0), span)
                        })
                        .reduce(|| (u32::MAX, 0), |a, b| span(span(a, b.0), b.1))
                };
                if rows.is_empty() {
                    Some((0, 0))
                } else {
                    let groups = (last - first) as usize + 1;
                    (groups <= DENSE * rows.len() + 4096).then_some((first, groups))
                }
            }
            _ => None,
        };
        if let Some((first, groups)) = dense {
            let (starts, payload) =
                group_by_number(rows, columns[0], &payload_columns, first, groups);
            return Self {
                columns,
                payload_columns,
                payload_width,
                by: By::Number { first },
                starts,
                payload,
            };
        }
        // The group of each row, and how many rows each group has.
        let mut group_of: Vec<u32> = if payload_width > 0 {
            Vec::with_capacity(rows.len())
        } else {
            Vec::new()
        };
        let mut groups = HashTable::new();
        let mut keys: Vec<u32> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        let width = columns.len();
        for row in all {
            let hash = hash_columns(row, &columns);
            let same = |&group: &u32| {
                let key = &keys[group as usize * width..][..width];
                has_key(row, &columns, key)
            };
            let group = if let Some(&group) = groups.find(hash, same) {
                group
            } else {
                let group = u32::try_from(counts.len()).expect("fewer than 2^32 groups");
                keys.extend(columns.iter().map(|&column| row[column]));
                counts.push(0);
                groups.insert_unique(hash, group, |&group| {
                    hash_row(&keys[group as usize * width..][..width])
                });
                group
            };
            counts[group as usize] += 1;
            if payload_width > 0 {
                group_of.push(group);
            }
        }
        let mut starts = Vec::with_capacity(counts.len() + 1);
        let mut total = 0_u32;
        for count in counts {
            starts.push(total);
            total += count;
        }
        starts.push(total);
        let payload = if payload_width == 0 {
            Vec::new()
        } else {
            let mut next = starts.clone();
            let mut payload = vec![0_u32; rows.len() * payload_width];
            for (row, &group) in rows.each(0..rows.len()).zip(&group_of) {
                let at = &mut next[group as usize];
                let dst = &mut payload[*at as usize * payload_width..][..payload_width];
                for (slot, &col) in dst.iter_mut().zip(&payload_columns) {
                    *slot = row[col];
                }
                *at += 1;
            }
            payload
        };
        Self {
            columns,
            payload_columns,
            payload_width,
            by: By::Hash { groups, keys },
            starts,
            payload,
        }
    }

    pub(crate) fn columns(&self) -> &[usize] {
        &self.columns
    }

    pub(crate) fn payload_columns(&self) -> &[usize] {
        &self.payload_columns
    }

    pub(crate) fn payload_width(&self) -> usize {
        self.payload_width
    }

    /// Returns a dense `(offsets, neighbors)` CSR over `0..num_nodes` when this grouped
    /// index maps a single dense integer key column to a single payload column.
    #[cfg(feature = "gpu")]
    pub(crate) fn dense_csr(
        &self,
        num_nodes: usize,
    ) -> Option<(std::borrow::Cow<'_, [u32]>, &[u32])> {
        if self.payload_width != 1 {
            return None;
        }
        let By::Number { first } = self.by else {
            return None;
        };
        let first = first as usize;
        if first == 0 && self.starts.len() == num_nodes + 1 {
            return Some((std::borrow::Cow::Borrowed(&self.starts), &self.payload));
        }
        if first.checked_add(self.starts.len())? > num_nodes + 1 {
            return None;
        }
        let total = u32::try_from(self.payload.len()).ok()?;
        let mut offsets = vec![0_u32; num_nodes + 1];
        offsets[first..first + self.starts.len()].copy_from_slice(&self.starts);
        for slot in &mut offsets[first + self.starts.len()..] {
            *slot = total;
        }
        Some((std::borrow::Cow::Owned(offsets), &self.payload))
    }

    /// The row range of `key`'s group.
    #[inline]
    pub(crate) fn lookup_range(&self, key: &[u32]) -> Range<usize> {
        let group = match &self.by {
            By::Number { first } => match key[0].checked_sub(*first) {
                Some(group) => group as usize,
                None => return 0..0,
            },
            By::Hash { groups, keys } => {
                let width = self.columns.len();
                let same = |&group: &u32| &keys[group as usize * width..][..width] == key;
                match groups.find(hash_row(key), same) {
                    Some(&group) => group as usize,
                    None => return 0..0,
                }
            }
        };
        if group + 1 >= self.starts.len() {
            return 0..0;
        }
        self.starts[group] as usize..self.starts[group + 1] as usize
    }

    /// Fast single-number key lookup range.
    #[inline]
    pub(crate) fn lookup_range_1(&self, key: u32) -> Range<usize> {
        let group = match &self.by {
            By::Number { first } => match key.checked_sub(*first) {
                Some(group) => group as usize,
                None => return 0..0,
            },
            By::Hash { groups, keys } => {
                let same = |&group: &u32| keys[group as usize] == key;
                match groups.find(fold(u64::from(key)), same) {
                    Some(&group) => group as usize,
                    None => return 0..0,
                }
            }
        };
        if group + 1 >= self.starts.len() {
            return 0..0;
        }
        self.starts[group] as usize..self.starts[group + 1] as usize
    }

    /// The payload numbers of the rows whose key is `key`, `payload_width` per row.
    #[inline]
    pub(crate) fn lookup_payload(&self, key: &[u32]) -> &[u32] {
        let range = self.lookup_range(key);
        &self.payload[range.start * self.payload_width..range.end * self.payload_width]
    }

    /// Fast payload slice for a single-column key and single-column payload (`payload_width == 1`).
    #[inline]
    pub(crate) fn lookup_payload_1(&self, key: u32) -> &[u32] {
        debug_assert_eq!(self.columns.len(), 1);
        debug_assert_eq!(self.payload_width, 1);
        let range = self.lookup_range_1(key);
        &self.payload[range]
    }

    /// Whether any row has `key`.
    #[inline]
    pub(crate) fn contains(&self, key: &[u32]) -> bool {
        !self.lookup_range(key).is_empty()
    }

    /// Fast membership check for a single-number key.
    #[inline]
    pub(crate) fn contains_1(&self, key: u32) -> bool {
        debug_assert_eq!(self.columns.len(), 1);
        !self.lookup_range_1(key).is_empty()
    }

    /// How many rows have `key`.
    #[inline]
    pub(crate) fn count(&self, key: &[u32]) -> usize {
        self.lookup_range(key).len()
    }
}

/// The fewest rows grouped on more than one core: fewer, and one core groups them sooner.
const PARALLEL_GROUPING: usize = 1 << 16;

/// The fewest groups a range of them has, `1 << GROUP_RANGE_SHIFT`, of a grouping on more
/// than one core: where they start, four bytes each, stays in the cache.
const GROUP_RANGE_SHIFT: u32 = 14;

/// The most ranges of groups a grouping on more than one core puts rows by.
const MOST_GROUP_RANGES: usize = 4096;

/// `rows` grouped by `column`, whose numbers are `groups` from `first` up: where each
/// group starts, and then each row's `payload_columns` by group, each group's in the
/// order added.
///
/// When `payload_columns` is empty (full-key membership index), no payload or range
/// buffer is allocated: only per-group counts are accumulated.
fn group_by_number(
    rows: &Rows,
    column: usize,
    payload_columns: &[usize],
    first: u32,
    groups: usize,
) -> (Vec<u32>, Vec<u32>) {
    let arity = rows.arity();
    let payload_width = payload_columns.len();
    let group_of = |row: &[u32]| (row[column] - first) as usize;
    let cores = rayon::current_num_threads();
    let mut starts = vec![0_u32; groups + 1];

    // Zero-payload (full-key) grouping: count only, no scatter or payload buffer.
    if payload_width == 0 {
        if cores < 2 || rows.len() < PARALLEL_GROUPING {
            for row in rows.each(0..rows.len()) {
                starts[group_of(row)] += 1;
            }
        } else {
            use std::sync::atomic::AtomicU32;
            let atomic_counts: Vec<AtomicU32> = (0..groups).map(|_| AtomicU32::new(0)).collect();
            rows.numbers(0..rows.len())
                .par_chunks(arity * PARALLEL_GROUPING)
                .for_each(|part| {
                    for row in part.chunks_exact(arity) {
                        atomic_counts[(row[column] - first) as usize]
                            .fetch_add(1, Ordering::Relaxed);
                    }
                });
            for (dst, src) in starts[..groups].iter_mut().zip(&atomic_counts) {
                *dst = src.load(Ordering::Relaxed);
            }
        }
        let mut total = 0_u32;
        for start in &mut starts[..groups] {
            let count = *start;
            *start = total;
            total += count;
        }
        starts[groups] = total;
        return (starts, Vec::new());
    }

    let mut payload = vec![0_u32; rows.len() * payload_width];
    if cores < 2 || rows.len() < PARALLEL_GROUPING {
        group_rows_payload(
            rows.numbers(0..rows.len()),
            arity,
            column,
            payload_columns,
            first,
            0,
            &mut starts[..groups],
            &mut payload,
        );
        starts[groups] = u32::try_from(rows.len()).expect("fewer than 2^32 rows");
        return (starts, payload);
    }

    let mut shift = GROUP_RANGE_SHIFT;
    while groups.div_ceil(1 << shift) > MOST_GROUP_RANGES {
        shift += 1;
    }
    let ranges = groups.div_ceil(1 << shift);
    let range_of = |row: &[u32]| group_of(row) >> shift;
    let size = rows.len().div_ceil(cores * 4);
    let blocks: Vec<Range<usize>> = (0..rows.len())
        .step_by(size)
        .map(|start| start..(start + size).min(rows.len()))
        .collect();
    // How many rows of each block each range has.
    let counts: Vec<Vec<usize>> = blocks
        .par_iter()
        .map(|block| {
            let mut counts = vec![0; ranges];
            for row in rows.each(block.clone()) {
                counts[range_of(row)] += 1;
            }
            counts
        })
        .collect();
    // Each range's rows start after the ranges before, its blocks' rows one after another.
    let mut range_starts = Vec::with_capacity(ranges + 1);
    let mut total = 0;
    for range in 0..ranges {
        range_starts.push(total);
        total += counts.iter().map(|counts| counts[range]).sum::<usize>();
    }
    range_starts.push(total);

    // Stage only `[key_in_range, payload...]` (width = 1 + payload_width <= arity).
    let staged_width = 1 + payload_width;
    let mut by_range = vec![0_u32; rows.len() * staged_width];
    {
        let mut parts: Vec<Vec<&mut [u32]>> =
            blocks.iter().map(|_| Vec::with_capacity(ranges)).collect();
        let mut rest: &mut [u32] = &mut by_range;
        for range in 0..ranges {
            for (parts, counts) in parts.iter_mut().zip(&counts) {
                let (part, after) =
                    std::mem::take(&mut rest).split_at_mut(counts[range] * staged_width);
                parts.push(part);
                rest = after;
            }
        }
        parts
            .into_par_iter()
            .zip(&blocks)
            .for_each(|(mut parts, block)| {
                let mut filled = vec![0; ranges];
                if let [val_col] = *payload_columns {
                    for row in rows.each(block.clone()) {
                        let key = row[column] - first;
                        let range = (key as usize) >> shift;
                        let at = filled[range];
                        parts[range][at] = key;
                        parts[range][at + 1] = row[val_col];
                        filled[range] = at + 2;
                    }
                } else {
                    for row in rows.each(block.clone()) {
                        let key = row[column] - first;
                        let range = (key as usize) >> shift;
                        let at = filled[range];
                        parts[range][at] = key;
                        for (i, &col) in payload_columns.iter().enumerate() {
                            parts[range][at + 1 + i] = row[col];
                        }
                        filled[range] = at + staged_width;
                    }
                }
            });
    }

    let mut outs: Vec<&mut [u32]> = Vec::with_capacity(ranges);
    let mut rest: &mut [u32] = &mut payload;
    for range in 0..ranges {
        let len = range_starts[range + 1] - range_starts[range];
        let (out, after) = std::mem::take(&mut rest).split_at_mut(len * payload_width);
        outs.push(out);
        rest = after;
    }
    starts[..groups]
        .par_chunks_mut(1 << shift)
        .zip(outs)
        .enumerate()
        .for_each(|(range, (starts, out))| {
            let input = &by_range
                [range_starts[range] * staged_width..range_starts[range + 1] * staged_width];
            let base = u32::try_from(range << shift).expect("group range fits in u32");
            let offset = u32::try_from(range_starts[range]).expect("fewer than 2^32 rows");
            group_staged_payload(input, payload_width, base, offset, starts, out);
        });
    starts[groups] = u32::try_from(rows.len()).expect("fewer than 2^32 rows");
    (starts, payload)
}

/// Groups raw `numbers` (`arity` wide) by `column` (`- first`) into `out` storing only
/// `payload_columns`.
#[allow(clippy::too_many_arguments)]
fn group_rows_payload(
    numbers: &[u32],
    arity: usize,
    column: usize,
    payload_columns: &[usize],
    first: u32,
    offset: u32,
    starts: &mut [u32],
    out: &mut [u32],
) {
    let payload_width = payload_columns.len();
    for row in numbers.chunks_exact(arity) {
        starts[(row[column] - first) as usize] += 1;
    }
    let mut total = offset;
    for start in starts.iter_mut() {
        let count = *start;
        *start = total;
        total += count;
    }
    let mut next = starts.to_vec();
    if let [val_col] = *payload_columns {
        for row in numbers.chunks_exact(arity) {
            let at = &mut next[(row[column] - first) as usize];
            out[(*at - offset) as usize] = row[val_col];
            *at += 1;
        }
    } else {
        for row in numbers.chunks_exact(arity) {
            let at = &mut next[(row[column] - first) as usize];
            let dst = &mut out[(*at - offset) as usize * payload_width..][..payload_width];
            for (slot, &col) in dst.iter_mut().zip(payload_columns) {
                *slot = row[col];
            }
            *at += 1;
        }
    }
}

/// Groups staged `[key_minus_first, payload...]` rows (`1 + payload_width` wide) within
/// one range `[base..]` into payload-only `out`.
fn group_staged_payload(
    staged: &[u32],
    payload_width: usize,
    base: u32,
    offset: u32,
    starts: &mut [u32],
    out: &mut [u32],
) {
    let staged_width = 1 + payload_width;
    for row in staged.chunks_exact(staged_width) {
        starts[(row[0] - base) as usize] += 1;
    }
    let mut total = offset;
    for start in starts.iter_mut() {
        let count = *start;
        *start = total;
        total += count;
    }
    let mut next = starts.to_vec();
    if payload_width == 1 {
        for &[key, val] in staged.as_chunks::<2>().0 {
            let at = &mut next[(key - base) as usize];
            out[(*at - offset) as usize] = val;
            *at += 1;
        }
    } else {
        for row in staged.chunks_exact(staged_width) {
            let at = &mut next[(row[0] - base) as usize];
            let dst = &mut out[(*at - offset) as usize * payload_width..][..payload_width];
            dst.copy_from_slice(&row[1..]);
            *at += 1;
        }
    }
}

/// The grouping by `columns` in `groupings`, built from `rows` and kept if there's none.
fn grouping(groupings: &mut Vec<Arc<Grouped>>, rows: &Rows, columns: &[usize]) -> Arc<Grouped> {
    if let Some(grouped) = groupings
        .iter()
        .find(|grouped| grouped.columns() == columns)
    {
        return Arc::clone(grouped);
    }
    let grouped = Arc::new(Grouped::new(rows, columns.to_vec()));
    groupings.push(Arc::clone(&grouped));
    grouped
}

/// The most bits an evaluation keeps its relations' rows as: 32 MiB of them, and a
/// matrix's two other copies ([`Matrix::size`]).
pub(crate) const BITS: usize = 1 << 28;

/// What a column's position is not, for a number that has none.
const NO_POSITION: u32 = u32::MAX;

/// The numbers a column of a relation's rows can hold, each at a position from 0 up: what
/// its bits are indexed by.
#[derive(Debug, Clone)]
pub(crate) enum Positions {
    /// Every number below this: each is its own position.
    Below(u32),
    /// Some numbers from `first` up: the position of `first + n` is `of[n]`, or
    /// [`NO_POSITION`] if it has none, in the numbers' order; `numbers` holds the number at
    /// each position.
    Some {
        first: u32,
        of: Vec<u32>,
        numbers: Vec<u32>,
    },
}

impl Positions {
    /// The numbers in `numbers` and only those, if they span few enough to index: `None`
    /// if they span more than `most` numbers.
    pub(crate) fn of(numbers: impl Iterator<Item = u32> + Clone, most: usize) -> Option<Self> {
        let (first, last) = numbers.clone().fold((u32::MAX, 0), |(first, last), n| {
            (first.min(n), last.max(n))
        });
        if first > last {
            return Some(Self::Below(0));
        }
        let span = (last - first) as usize + 1;
        if span > most {
            return None;
        }
        let mut of = vec![NO_POSITION; span];
        for number in numbers {
            of[(number - first) as usize] = 0;
        }
        let mut held = Vec::new();
        for (at, position) in (first..).zip(&mut of) {
            if *position == 0 {
                *position = u32::try_from(held.len()).expect("fewer than 2^32 positions");
                held.push(at);
            }
        }
        if first == 0 && held.len() == span {
            return Some(Self::Below(u32::try_from(span).expect("a span below 2^32")));
        }
        Some(Self::Some {
            first,
            of,
            numbers: held,
        })
    }

    /// How many positions there are.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Below(below) => *below as usize,
            Self::Some { numbers, .. } => numbers.len(),
        }
    }

    /// The number at `position`.
    #[inline]
    pub(crate) fn number(&self, position: u32) -> u32 {
        match self {
            Self::Below(_) => position,
            Self::Some { numbers, .. } => numbers[position as usize],
        }
    }

    #[inline]
    pub(crate) fn position(&self, number: u32) -> Option<u32> {
        match self {
            Self::Below(below) => (number < *below).then_some(number),
            Self::Some { first, of, .. } => {
                let position = *of.get(number.checked_sub(*first)? as usize)?;
                (position != NO_POSITION).then_some(position)
            }
        }
    }
}

/// A bit for each row a relation can have: rows of no column, or of one or two numbers,
/// each at a position of its column's. A row's bit is set by whoever finds the row first,
/// on any thread.
#[derive(Debug)]
pub(crate) struct Bits {
    columns: Vec<Positions>,
    words: Vec<AtomicU64>,
}

impl Bits {
    /// How many bits rows whose columns hold `columns`' numbers take: `None` if they can't
    /// be bits, of more than two columns.
    pub(crate) fn size(columns: &[Positions]) -> Option<usize> {
        match columns {
            [] => Some(1),
            [only] => Some(only.len()),
            [first, second] => first.len().checked_mul(second.len()),
            _ => None,
        }
    }

    fn new(columns: Vec<Positions>) -> Self {
        let size = Self::size(&columns).expect("rows of at most two numbers");
        Self {
            columns,
            words: (0..size.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// The bit of `row`, if it has one.
    #[inline]
    pub(crate) fn bit(&self, row: &[u32]) -> Option<usize> {
        match (row, &self.columns[..]) {
            ([], []) => Some(0),
            ([a], [only]) => Some(only.position(*a)? as usize),
            ([a, b], [first, second]) => {
                let (a, b) = (first.position(*a)?, second.position(*b)?);
                Some(a as usize * second.len() + b as usize)
            }
            _ => None,
        }
    }

    /// Whether bit `bit` is set.
    #[inline]
    fn is_set(&self, bit: usize) -> bool {
        self.words[bit / 64].load(Ordering::Relaxed) & (1 << (bit % 64)) != 0
    }

    /// Sets `row`'s bit: whether it wasn't set. `None` if `row` has no bit.
    ///
    /// Most rows a round finds are rows it has: a bit is read before it's set, so cores
    /// that find those only read the words other cores set.
    #[inline]
    fn insert(&self, row: &[u32]) -> Option<bool> {
        let bit = self.bit(row)?;
        let mask = 1 << (bit % 64);
        let word = &self.words[bit / 64];
        if word.load(Ordering::Relaxed) & mask != 0 {
            return Some(false);
        }
        Some(word.fetch_or(mask, Ordering::Relaxed) & mask == 0)
    }

    /// [`Bits::insert`] with a plain read and write: for a core that sets its words' bits
    /// alone, as one staging a run's rows or a part of them does ([`Parts`]). Cores that
    /// set the same word at once would lose each other's bits.
    #[inline]
    fn insert_alone(&self, row: &[u32]) -> Option<bool> {
        let bit = self.bit(row)?;
        let mask = 1 << (bit % 64);
        let word = &self.words[bit / 64];
        let had = word.load(Ordering::Relaxed);
        word.store(had | mask, Ordering::Relaxed);
        Some(had & mask == 0)
    }
}

/// The bytes of a cache line of the cores datafox is tuned for: Apple's M-series'.
const LINE_BYTES: usize = 128;

/// The words of a cache line.
const LINE_WORDS: usize = LINE_BYTES / 8;

/// The most words a row of a [`Matrix`] takes: a row is ORed whole, however few its bits.
const MOST_STRIDE: usize = 1 << 12;

/// Zeroed words, the first of them at the start of a cache line: a matrix's rows start
/// lines apart, so reading one reads no line another row fills.
#[derive(Debug)]
struct Lines {
    words: Vec<u64>,
    /// Where the first line starts in `words`.
    offset: usize,
}

impl Lines {
    fn new(len: usize) -> Self {
        let words = vec![0; len + LINE_WORDS - 1];
        let into_line = words.as_ptr().addr() % LINE_BYTES / 8;
        Self {
            words,
            offset: (LINE_WORDS - into_line) % LINE_WORDS,
        }
    }

    #[inline]
    fn get(&self, range: Range<usize>) -> &[u64] {
        &self.words[self.offset + range.start..self.offset + range.end]
    }

    #[inline]
    fn get_mut(&mut self, range: Range<usize>) -> &mut [u64] {
        &mut self.words[self.offset + range.start..self.offset + range.end]
    }

    /// The first `len` words, from the first line.
    fn all_mut(&mut self, len: usize) -> &mut [u64] {
        &mut self.words[self.offset..self.offset + len]
    }
}

/// The positions of the bits set in `words`, in order.
#[inline]
pub(crate) fn ones(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(at, &word)| {
        let mut word = word;
        std::iter::from_fn(move || {
            (word != 0).then(|| {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                at * 64 + bit
            })
        })
    })
}

/// A relation of two columns as a matrix of bits: a row for each number its first column
/// can hold, with a bit for each number its second can, so a rule that takes all of one
/// row into another ORs words ([`StagedMatrix::or_row`]).
///
/// Its bits are those of the rows committed before the round, and `delta`'s those the last
/// round committed: neither changes while a round reads them, so cores read their words
/// as they are, not as atomics. A round stages what it finds in a [`StagedMatrix`].
#[derive(Debug)]
pub(crate) struct Matrix {
    /// Whether rows index column 1 and bits index column 0 (for column-0 pass-through rules).
    transposed: bool,
    /// The row-key column's numbers: a row each (column 0 normally, column 1 when transposed).
    rows: Positions,
    /// The carried column's numbers: a bit each (column 1 normally, column 0 when transposed).
    columns: Positions,
    /// The words of a row: enough for the carried column's bits, a whole number of lines
    /// when that's at most an eighth more.
    stride: usize,
    /// Number of 64-word (4,096-bit) summary chunks per row when `stride > 64`; `0` for
    /// narrow matrices (`stride <= 64`) where unconditional NEON word-ORs beat summary
    /// mask branching.
    summary_stride: usize,
    full: Lines,
    delta: Lines,
    full_summary: Vec<u64>,
    delta_summary: Vec<u64>,
    /// A bit for each row: whether the last round committed bits to it.
    changed: Vec<u64>,
    /// For each bit of a row, the row of its number, or [`NO_POSITION`]: the carried column
    /// holds numbers the row column does when a rule follows a row's bits to rows.
    column_rows: Vec<u32>,
    /// A bit for each bit of a row: whether the last round committed bits to its number's
    /// row.
    changed_columns: Vec<u64>,
}

impl Matrix {
    /// The words of a row of `columns` bits.
    fn stride(columns: usize) -> usize {
        let words = columns.div_ceil(64).max(1);
        let lines = words.next_multiple_of(LINE_WORDS);
        if (lines - words) * 8 <= words {
            lines
        } else if words > 1 {
            words.next_multiple_of(2)
        } else {
            words
        }
    }

    /// How many bits a matrix of rows whose columns hold `columns`' numbers takes, of each
    /// of its three copies (the rows committed, the last round's, and those a round stages):
    /// `None` if they aren't of two columns, or its rows would be too long to OR whole.
    pub(crate) fn size(columns: &[Positions], transposed: bool) -> Option<usize> {
        let [first, second] = columns else {
            return None;
        };
        let (rows, cols) = if transposed {
            (second, first)
        } else {
            (first, second)
        };
        let stride = Self::stride(cols.len());
        if stride > MOST_STRIDE {
            return None;
        }
        rows.len().checked_mul(stride * 64)
    }

    fn new(columns: [Positions; 2], transposed: bool) -> Self {
        let [first, second] = columns;
        let (rows, cols) = if transposed {
            (second, first)
        } else {
            (first, second)
        };
        let stride = Self::stride(cols.len());
        let summary_stride = if stride > 64 { stride.div_ceil(64) } else { 0 };
        let words = rows.len() * stride;
        let summaries = rows.len() * summary_stride;
        let column_rows = (0..cols.len())
            .map(|bit| {
                let number = cols.number(u32::try_from(bit).expect("fewer than 2^32 columns"));
                rows.position(number).unwrap_or(NO_POSITION)
            })
            .collect();
        Self {
            transposed,
            stride,
            summary_stride,
            full: Lines::new(words),
            delta: Lines::new(words),
            full_summary: vec![0; summaries],
            delta_summary: vec![0; summaries],
            changed: vec![0; rows.len().div_ceil(64)],
            column_rows,
            changed_columns: vec![0; stride],
            rows,
            columns: cols,
        }
    }

    #[inline]
    pub(crate) fn transposed(&self) -> bool {
        self.transposed
    }

    /// A bit for each bit of a row: whether the last round committed bits to the row of its
    /// number.
    #[inline]
    pub(crate) fn changed_columns(&self) -> &[u64] {
        &self.changed_columns
    }

    /// The first numbers of the rows the last round committed bits to, in order.
    #[inline]
    pub(crate) fn changed_numbers(&self) -> impl Iterator<Item = u32> + '_ {
        ones(&self.changed).map(|row| {
            self.rows
                .number(u32::try_from(row).expect("fewer than 2^32 rows"))
        })
    }

    /// How many rows the last round committed bits to.
    pub(crate) fn changed_rows(&self) -> usize {
        self.changed
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// The row of `number`, of the first column: `None` if no row of the relation has it.
    #[inline]
    pub(crate) fn row_of(&self, number: u32) -> Option<u32> {
        self.rows.position(number)
    }

    /// The number of the second column whose bit `bit` is.
    #[inline]
    pub(crate) fn column_number(&self, bit: usize) -> u32 {
        self.columns
            .number(u32::try_from(bit).expect("fewer than 2^32 columns"))
    }

    /// The row and bit of `row`, of two numbers, if it has them.
    #[inline]
    fn place(&self, row: &[u32]) -> Option<(u32, usize)> {
        let [a, b] = *row else {
            return None;
        };
        let (row_num, col_num) = if self.transposed { (b, a) } else { (a, b) };
        Some((
            self.rows.position(row_num)?,
            self.columns.position(col_num)? as usize,
        ))
    }

    #[inline]
    fn words(&self, row: u32) -> Range<usize> {
        let start = row as usize * self.stride;
        start..start + self.stride
    }

    #[inline]
    fn summary_range(&self, row: u32) -> Range<usize> {
        let start = row as usize * self.summary_stride;
        start..start + self.summary_stride
    }

    #[inline]
    fn full_summary(&self, row: u32) -> &[u64] {
        &self.full_summary[self.summary_range(row)]
    }

    #[inline]
    fn delta_summary(&self, row: u32) -> &[u64] {
        &self.delta_summary[self.summary_range(row)]
    }

    /// The bits of `row`, committed before the round.
    #[inline]
    pub(crate) fn row(&self, row: u32) -> &[u64] {
        self.full.get(self.words(row))
    }

    /// The bits the last round committed to `row`: `None` if it committed none.
    #[inline]
    pub(crate) fn delta_row(&self, row: u32) -> Option<&[u64]> {
        let at = row as usize;
        (self.changed[at / 64] & (1 << (at % 64)) != 0).then(|| self.delta.get(self.words(row)))
    }

    /// Whether it has `row`: whether it was committed before the round, or, if `delta`, by
    /// the last round.
    #[inline]
    pub(crate) fn has(&self, row: &[u32], delta: bool) -> bool {
        let Some((row, bit)) = self.place(row) else {
            return false;
        };
        let words = if delta {
            match self.delta_row(row) {
                Some(words) => words,
                None => return false,
            }
        } else {
            self.row(row)
        };
        words[bit / 64] & (1 << (bit % 64)) != 0
    }

    /// Adds `row`, committed: whether it's new. `None` if it has no place.
    fn insert(&mut self, row: &[u32]) -> Option<bool> {
        let (row, bit) = self.place(row)?;
        let range = self.words(row);
        let word_idx = bit / 64;
        let word = &mut self.full.get_mut(range)[word_idx];
        let mask = 1 << (bit % 64);
        let new = *word & mask == 0;
        *word |= mask;
        if new && self.summary_stride > 0 {
            let sum_start = row as usize * self.summary_stride;
            self.full_summary[sum_start + word_idx / 64] |= 1 << (word_idx % 64);
        }
        Some(new)
    }

    /// Adds `row` as both committed and part of the just-finished round's delta.
    fn insert_delta(&mut self, row: &[u32]) {
        let (row, bit) = self.place(row).expect("checked before promotion");
        let range = self.words(row);
        let word_idx = bit / 64;
        let mask = 1 << (bit % 64);
        self.full.get_mut(range.clone())[word_idx] |= mask;
        self.delta.get_mut(range)[word_idx] |= mask;
        if self.summary_stride > 0 {
            let sum_at = row as usize * self.summary_stride + word_idx / 64;
            let sum_mask = 1 << (word_idx % 64);
            self.full_summary[sum_at] |= sum_mask;
            self.delta_summary[sum_at] |= sum_mask;
        }
        let at = row as usize;
        self.changed[at / 64] |= 1 << (at % 64);
    }

    fn refresh_changed_columns(&mut self) {
        self.changed_columns.fill(0);
        for (bit, &row) in self.column_rows.iter().enumerate() {
            let at = row as usize;
            if row != NO_POSITION && self.changed[at / 64] & (1 << (at % 64)) != 0 {
                self.changed_columns[bit / 64] |= 1 << (bit % 64);
            }
        }
    }

    /// Commits what `staged` took: the rows it ORed whole and the bits it set, those of
    /// them it doesn't have. Their bits are set, they're the delta the next round reads,
    /// and a row of numbers is added to `rows` for each, a row of the matrix at a time, in
    /// order. Empties `staged`.
    ///
    /// What was taken is ORed from the rows as the round read them, then committed: each a
    /// pass with a part of the rows on each core, if the words taken are many.
    fn commit(&mut self, staged: &mut StagedMatrix, rows: &mut Rows) {
        let mut taken = std::mem::take(&mut staged.taken);
        taken.push(std::mem::take(&mut staged.own));
        let stride = self.stride;
        let words = taken.iter().map(Taken::words).sum::<usize>() * stride;
        let cores = rayon::current_num_threads();
        let parallel = cores > 1 && words >= PARALLEL_WORDS;
        let parts = MatrixParts::new(self.rows.len(), if parallel { cores * 2 } else { 1 });
        if parallel {
            taken.par_iter_mut().for_each(|taken| taken.group(&parts));
        } else {
            taken.iter_mut().for_each(|taken| taken.group(&parts));
        }
        let len = self.rows.len() * stride;
        let summary_stride = self.summary_stride;
        let (per, per_sum, bitmap) = (
            parts.rows * stride,
            parts.rows * summary_stride,
            parts.rows / 64,
        );
        let matrix = &*self;
        let or_part =
            |part: usize, words: &mut [u64], summaries: &mut [u64], marked: &mut [u64]| {
                let first = part * parts.rows;
                if summary_stride == 0 {
                    let mut row = |into: u32| {
                        let at = into as usize - first;
                        marked[at / 64] |= 1 << (at % 64);
                        at * stride..(at + 1) * stride
                    };
                    for taken in &taken {
                        for &(into, from) in taken.full.of(part) {
                            or(&mut words[row(into)], matrix.row(from));
                        }
                        for &(into, from) in taken.delta.of(part) {
                            or(&mut words[row(into)], matrix.delta.get(matrix.words(from)));
                        }
                        for &(into, bit) in taken.bits.of(part) {
                            words[row(into).start + bit as usize / 64] |= 1 << (bit % 64);
                        }
                    }
                    return;
                }
                for taken in &taken {
                    for &(into, from) in taken.full.of(part) {
                        let at = into as usize - first;
                        marked[at / 64] |= 1 << (at % 64);
                        or_with_summary(
                            &mut words[at * stride..(at + 1) * stride],
                            &mut summaries[at * summary_stride..(at + 1) * summary_stride],
                            matrix.row(from),
                            matrix.full_summary(from),
                        );
                    }
                    for &(into, from) in taken.delta.of(part) {
                        let at = into as usize - first;
                        marked[at / 64] |= 1 << (at % 64);
                        or_with_summary(
                            &mut words[at * stride..(at + 1) * stride],
                            &mut summaries[at * summary_stride..(at + 1) * summary_stride],
                            matrix.delta.get(matrix.words(from)),
                            matrix.delta_summary(from),
                        );
                    }
                    for &(into, bit) in taken.bits.of(part) {
                        let at = into as usize - first;
                        marked[at / 64] |= 1 << (at % 64);
                        let word_idx = bit as usize / 64;
                        words[at * stride + word_idx] |= 1 << (bit % 64);
                        summaries[at * summary_stride + word_idx / 64] |= 1 << (word_idx % 64);
                    }
                }
            };
        if parallel {
            if summary_stride == 0 {
                staged
                    .words
                    .all_mut(len)
                    .par_chunks_mut(per)
                    .zip(staged.marked.par_chunks_mut(bitmap))
                    .enumerate()
                    .for_each(|(part, (words, marked))| or_part(part, words, &mut [], marked));
            } else {
                staged
                    .words
                    .all_mut(len)
                    .par_chunks_mut(per)
                    .zip(staged.summary.par_chunks_mut(per_sum))
                    .zip(staged.marked.par_chunks_mut(bitmap))
                    .enumerate()
                    .for_each(|(part, ((words, summaries), marked))| {
                        or_part(part, words, summaries, marked);
                    });
            }
        } else {
            or_part(
                0,
                staged.words.all_mut(len),
                &mut staged.summary,
                &mut staged.marked,
            );
        }
        drop(taken);
        let Self {
            transposed,
            rows: numbers,
            columns,
            full,
            delta,
            full_summary,
            delta_summary,
            changed,
            column_rows,
            changed_columns,
            ..
        } = self;
        let transposed = *transposed;
        let positions = [&*numbers, &*columns];
        if parallel {
            if staged.found.len() < parts.count {
                staged.found.resize_with(parts.count, Vec::new);
            }
            let found = &mut staged.found[..parts.count];
            if summary_stride == 0 {
                full.all_mut(len)
                    .par_chunks_mut(per)
                    .zip(delta.all_mut(len).par_chunks_mut(per))
                    .zip(staged.words.all_mut(len).par_chunks_mut(per))
                    .zip(changed.par_chunks_mut(bitmap))
                    .zip(staged.marked.par_chunks_mut(bitmap))
                    .zip(found.par_iter_mut())
                    .enumerate()
                    .for_each(
                        |(at, (((((full, delta), staged), changed), marked), found))| {
                            let words = CommitWords {
                                full,
                                delta,
                                staged,
                                full_sum: &mut [],
                                delta_sum: &mut [],
                                staged_sum: &mut [],
                                changed,
                                marked,
                            };
                            found.clear();
                            let mut push = |row: [u32; 2]| found.extend(row);
                            commit_rows(
                                at * parts.rows,
                                stride,
                                0,
                                transposed,
                                words,
                                positions,
                                &mut push,
                            );
                        },
                    );
            } else {
                full.all_mut(len)
                    .par_chunks_mut(per)
                    .zip(delta.all_mut(len).par_chunks_mut(per))
                    .zip(staged.words.all_mut(len).par_chunks_mut(per))
                    .zip(full_summary.par_chunks_mut(per_sum))
                    .zip(delta_summary.par_chunks_mut(per_sum))
                    .zip(staged.summary.par_chunks_mut(per_sum))
                    .zip(changed.par_chunks_mut(bitmap))
                    .zip(staged.marked.par_chunks_mut(bitmap))
                    .zip(found.par_iter_mut())
                    .enumerate()
                    .for_each(
                        |(
                            at,
                            (
                                (
                                    (
                                        (
                                            ((((full, delta), staged), full_sum), delta_sum),
                                            staged_sum,
                                        ),
                                        changed,
                                    ),
                                    marked,
                                ),
                                found,
                            ),
                        )| {
                            let words = CommitWords {
                                full,
                                delta,
                                staged,
                                full_sum,
                                delta_sum,
                                staged_sum,
                                changed,
                                marked,
                            };
                            found.clear();
                            let mut push = |row: [u32; 2]| found.extend(row);
                            commit_rows(
                                at * parts.rows,
                                stride,
                                summary_stride,
                                transposed,
                                words,
                                positions,
                                &mut push,
                            );
                        },
                    );
            }
            // Each part's rows, after the part's before it.
            let added: usize = found.iter().map(Vec::len).sum();
            let mut rest = rows.grow(added / 2);
            let mut into = Vec::with_capacity(found.len());
            for found in found.iter() {
                let (part, after) = rest.split_at_mut(found.len());
                into.push(part);
                rest = after;
            }
            into.into_par_iter()
                .zip(found.par_iter())
                .for_each(|(into, found)| into.copy_from_slice(found));
        } else {
            let words = CommitWords {
                full: full.all_mut(len),
                delta: delta.all_mut(len),
                staged: staged.words.all_mut(len),
                full_sum: full_summary,
                delta_sum: delta_summary,
                staged_sum: &mut staged.summary,
                changed,
                marked: &mut staged.marked,
            };
            commit_rows(
                0,
                stride,
                summary_stride,
                transposed,
                words,
                positions,
                &mut |row| rows.push(&row),
            );
        }
        changed_columns.fill(0);
        for (bit, &row) in column_rows.iter().enumerate() {
            let at = row as usize;
            if row != NO_POSITION && changed[at / 64] & (1 << (at % 64)) != 0 {
                changed_columns[bit / 64] |= 1 << (bit % 64);
            }
        }
    }
}

/// The fewest words of rows a round staged into a matrix that cores commit at once: 4 MiB.
const PARALLEL_WORDS: usize = 1 << 19;

/// ORs `from` into `into`, a word at a time: the compiler ORs several at once.
#[inline]
fn or(into: &mut [u64], from: &[u64]) {
    for (into, &from) in into.iter_mut().zip(from) {
        *into |= from;
    }
}

/// ORs `from` into `into` using per-row word-summary masks so sparse rows touch only
/// non-zero words while dense rows run a plain auto-vectorizable loop.
#[inline]
fn or_with_summary(into: &mut [u64], into_sum: &mut [u64], from: &[u64], from_sum: &[u64]) {
    if let ([dst_m], [src_m]) = (&mut *into_sum, from_sum) {
        let mut mask = *src_m;
        if mask == 0 {
            return;
        }
        *dst_m |= mask;
        if (mask.count_ones() as usize) * 4 >= into.len() {
            or(into, from);
        } else {
            while mask != 0 {
                let w = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                into[w] |= from[w];
            }
        }
        return;
    }
    for (chunk, (dst_m, &src_m)) in into_sum.iter_mut().zip(from_sum).enumerate() {
        let mut mask = src_m;
        if mask == 0 {
            continue;
        }
        *dst_m |= mask;
        let base = chunk * 64;
        let end = (base + 64).min(into.len());
        if (mask.count_ones() as usize) * 4 >= end - base {
            or(&mut into[base..end], &from[base..end]);
        } else {
            while mask != 0 {
                let w = base + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                into[w] |= from[w];
            }
        }
    }
}

/// The words of some rows of a matrix, from the first of a part: of its three copies, their
/// word-summary masks, and a bit for each row of whether the last round changed it and
/// whether the round staged it.
struct CommitWords<'w> {
    full: &'w mut [u64],
    delta: &'w mut [u64],
    staged: &'w mut [u64],
    full_sum: &'w mut [u64],
    delta_sum: &'w mut [u64],
    staged_sum: &'w mut [u64],
    changed: &'w mut [u64],
    marked: &'w mut [u64],
}

/// Commits the rows of `words`, from row `first` of a matrix of rows `stride` words
/// apart, whose first and second columns hold the numbers of `positions`: hands `push` a
/// row of numbers for each bit new to them, in order.
fn commit_rows(
    first: usize,
    stride: usize,
    summary_stride: usize,
    transposed: bool,
    words: CommitWords<'_>,
    positions: [&Positions; 2],
    push: &mut impl FnMut([u32; 2]),
) {
    let CommitWords {
        full,
        delta,
        staged,
        full_sum,
        delta_sum,
        staged_sum,
        changed,
        marked,
    } = words;
    let [numbers, columns] = positions;
    if summary_stride == 0 {
        // Narrow matrix (stride <= 64): plain auto-vectorizable branchless NEON loops.
        for row in ones(changed) {
            delta[row * stride..(row + 1) * stride].fill(0);
        }
        changed.fill(0);
        for row in ones(marked) {
            let range = row * stride..(row + 1) * stride;
            let mut any = 0;
            for ((staged, full), delta) in staged[range.clone()]
                .iter_mut()
                .zip(&mut full[range.clone()])
                .zip(&mut delta[range.clone()])
            {
                let new = *staged & !*full;
                *full |= new;
                *delta = new;
                *staged = 0;
                any |= new;
            }
            if any == 0 {
                continue;
            }
            changed[row / 64] |= 1 << (row % 64);
            let number = numbers.number(u32::try_from(first + row).expect("fewer than 2^32 rows"));
            for bit in ones(&delta[range]) {
                let column = u32::try_from(bit).expect("fewer than 2^32 columns");
                let col_num = columns.number(column);
                if transposed {
                    push([col_num, number]);
                } else {
                    push([number, col_num]);
                }
            }
        }
        marked.fill(0);
        return;
    }
    // Wide matrix (stride > 64): touch only non-zero 64-word blocks via summary masks.
    for row in ones(changed) {
        let off = row * stride;
        let sum_range = row * summary_stride..(row + 1) * summary_stride;
        for (chunk, mask_slot) in delta_sum[sum_range].iter_mut().enumerate() {
            let mut mask = *mask_slot;
            if mask == 0 {
                continue;
            }
            *mask_slot = 0;
            let base = chunk * 64;
            let end = (base + 64).min(stride);
            if (mask.count_ones() as usize) * 4 >= end - base {
                delta[off + base..off + end].fill(0);
            } else {
                while mask != 0 {
                    let w = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    delta[off + w] = 0;
                }
            }
        }
    }
    changed.fill(0);
    for row in ones(marked) {
        let off = row * stride;
        let sum_off = row * summary_stride;
        let mut any = 0_u64;
        for chunk in 0..summary_stride {
            let mut mask = staged_sum[sum_off + chunk];
            if mask == 0 {
                continue;
            }
            staged_sum[sum_off + chunk] = 0;
            let base = chunk * 64;
            let end = (base + 64).min(stride);
            let mut new_mask = 0_u64;
            if (mask.count_ones() as usize) * 4 >= end - base {
                for local in 0..(end - base) {
                    let w = off + base + local;
                    let st = staged[w];
                    staged[w] = 0;
                    let fl = full[w];
                    let new = st & !fl;
                    if new != 0 {
                        full[w] = fl | new;
                        delta[w] = new;
                        new_mask |= 1 << local;
                    }
                }
            } else {
                while mask != 0 {
                    let local = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let w = off + base + local;
                    let st = staged[w];
                    staged[w] = 0;
                    let fl = full[w];
                    let new = st & !fl;
                    if new != 0 {
                        full[w] = fl | new;
                        delta[w] = new;
                        new_mask |= 1 << local;
                    }
                }
            }
            if new_mask != 0 {
                full_sum[sum_off + chunk] |= new_mask;
                delta_sum[sum_off + chunk] = new_mask;
                any |= new_mask;
            }
        }
        if any == 0 {
            continue;
        }
        changed[row / 64] |= 1 << (row % 64);
        let number = numbers.number(u32::try_from(first + row).expect("fewer than 2^32 rows"));
        for chunk in 0..summary_stride {
            let mut mask = delta_sum[sum_off + chunk];
            let base = chunk * 64;
            while mask != 0 {
                let local = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let w = base + local;
                let mut word = delta[off + w];
                while word != 0 {
                    let bit = w * 64 + word.trailing_zeros() as usize;
                    word &= word - 1;
                    let column = u32::try_from(bit).expect("fewer than 2^32 columns");
                    let col_num = columns.number(column);
                    if transposed {
                        push([col_num, number]);
                    } else {
                        push([number, col_num]);
                    }
                }
            }
        }
    }
    marked.fill(0);
}

/// How the rows of a matrix are split into parts that cores stage and commit at once, one
/// each: whole words of its bitmaps of rows, so no two cores write the same word.
#[derive(Debug, Clone, Copy)]
struct MatrixParts {
    /// The rows of each part, a multiple of 64.
    rows: usize,
    count: usize,
}

impl MatrixParts {
    fn new(rows: usize, count: usize) -> Self {
        let per = rows.div_ceil(count.max(1)).next_multiple_of(64).max(64);
        Self {
            rows: per,
            count: rows.div_ceil(per).max(1),
        }
    }

    /// The part row `row` is in.
    #[inline]
    fn of(&self, row: u32) -> usize {
        row as usize / self.rows
    }
}

/// Pairs of a row of a matrix and another number, in the order found until they're put
/// together by the part of the matrix their rows are in.
#[derive(Debug, Default)]
struct Pairs {
    pairs: Vec<(u32, u32)>,
    /// Where each part's pairs start, and the last's end: empty until they're put together.
    starts: Vec<usize>,
}

impl Pairs {
    fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Puts the pairs together by the part of `parts` their rows are in, each part's in
    /// the order found: a counting sort.
    fn group(&mut self, parts: &MatrixParts) {
        self.starts.clear();
        if parts.count == 1 {
            self.starts.extend([0, self.pairs.len()]);
            return;
        }
        self.starts.resize(parts.count + 1, 0);
        for &(row, _) in &self.pairs {
            self.starts[parts.of(row) + 1] += 1;
        }
        for part in 0..parts.count {
            self.starts[part + 1] += self.starts[part];
        }
        let mut next = self.starts.clone();
        let mut grouped = vec![(0, 0); self.pairs.len()];
        for &pair in &self.pairs {
            let at = &mut next[parts.of(pair.0)];
            grouped[*at] = pair;
            *at += 1;
        }
        self.pairs = grouped;
    }

    /// The pairs of part `part`, once put together.
    #[inline]
    fn of(&self, part: usize) -> &[(u32, u32)] {
        &self.pairs[self.starts[part]..self.starts[part + 1]]
    }
}

/// What a round found of rows of a relation kept as a matrix, on one core: what its
/// commit ORs and sets, a part of the matrix on each core.
#[derive(Debug, Default)]
pub(crate) struct Taken {
    /// Rows of the matrix ORed whole into rows of it, as they were before the round: the
    /// row into, the row from.
    full: Pairs,
    /// What the last round added to rows of the matrix, ORed whole into rows of it.
    delta: Pairs,
    /// Bits: the row, the bit.
    bits: Pairs,
    /// Rows of the matrix taken whole as rows of a number with no row of it: the number,
    /// the row from, and whether only what the last round added to it.
    beyond: Vec<(u32, u32, bool)>,
    /// Rows of numbers the matrix has no place for.
    other: Vec<[u32; 2]>,
}

impl Taken {
    /// How many rows it took whole.
    pub(crate) fn len(&self) -> usize {
        self.full.len() + self.delta.len() + self.beyond.len()
    }

    /// How many rows it ORs, and words it sets, of rows of the matrix.
    fn words(&self) -> usize {
        self.full.len() + self.delta.len() + self.bits.len().div_ceil(64)
    }

    /// Takes the row of `key` of `matrix` (what the last round added to it, if `delta`) as
    /// rows whose first number is `target`'s: whether it has any.
    #[inline]
    pub(crate) fn take(&mut self, matrix: &Matrix, target: u32, key: u32, delta: bool) -> bool {
        let Some(from) = matrix.row_of(key) else {
            return false;
        };
        if delta && matrix.delta_row(from).is_none() {
            return false;
        }
        match (matrix.row_of(target), delta) {
            (Some(into), false) => self.full.pairs.push((into, from)),
            (Some(into), true) => self.delta.pairs.push((into, from)),
            (None, _) => self.beyond.push((target, from, delta)),
        }
        true
    }

    /// Takes the rows of `matrix` whose first numbers the bits of `words`, a row of it, are
    /// (only those whose rows the last round added to, if `changed`) as rows whose first
    /// number is `target`'s; only what the last round added to them, if `delta`: how many.
    #[inline]
    pub(crate) fn take_keys(
        &mut self,
        matrix: &Matrix,
        target: u32,
        words: &[u64],
        changed: bool,
        delta: bool,
    ) -> usize {
        let into = matrix.row_of(target);
        let mask = matrix.changed_columns();
        let mut took = 0;
        for (at, &word) in words.iter().enumerate() {
            let mut word = if changed { word & mask[at] } else { word };
            while word != 0 {
                let bit = at * 64 + word.trailing_zeros() as usize;
                word &= word - 1;
                let from = matrix.column_rows[bit];
                // A key with no row has none to take, nor one the last round added none to.
                if from == NO_POSITION || (delta && !changed && matrix.delta_row(from).is_none()) {
                    continue;
                }
                match (into, delta) {
                    (Some(into), false) => self.full.pairs.push((into, from)),
                    (Some(into), true) => self.delta.pairs.push((into, from)),
                    (None, _) => self.beyond.push((target, from, delta)),
                }
                took += 1;
            }
        }
        took
    }

    /// Takes the row of `key` of `matrix` (what the last round added to it, if `delta`) as
    /// rows whose first numbers the bits of `words`, a row of it, are: how many.
    #[inline]
    pub(crate) fn take_targets(
        &mut self,
        matrix: &Matrix,
        words: &[u64],
        key: u32,
        delta: bool,
    ) -> usize {
        let Some(from) = matrix.row_of(key) else {
            return 0;
        };
        if delta && matrix.delta_row(from).is_none() {
            return 0;
        }
        let mut took = 0;
        for bit in ones(words) {
            let into = matrix.column_rows[bit];
            if into == NO_POSITION {
                self.beyond.push((matrix.column_number(bit), from, delta));
            } else if delta {
                self.delta.pairs.push((into, from));
            } else {
                self.full.pairs.push((into, from));
            }
            took += 1;
        }
        took
    }

    /// Takes `row`, of two numbers.
    #[inline]
    pub(crate) fn push(&mut self, matrix: &Matrix, row: &[u32]) {
        match matrix.place(row) {
            Some((into, bit)) => {
                let bit = u32::try_from(bit).expect("fewer than 2^32 columns");
                self.bits.pairs.push((into, bit));
            }
            None => self.other.push([row[0], row[1]]),
        }
    }

    fn group(&mut self, parts: &MatrixParts) {
        self.full.group(parts);
        self.delta.group(parts);
        self.bits.group(parts);
    }
}

/// What a round stages into a [`Matrix`]: the rows and bits cores took, then, at commit,
/// their words, laid out as the matrix's, so whether a bit is new is found once a row.
#[derive(Debug)]
pub(crate) struct StagedMatrix {
    words: Lines,
    /// Per-row word-summary mask of non-zero staged words.
    summary: Vec<u64>,
    /// A bit for each row: whether it has bits staged.
    marked: Vec<u64>,
    /// What cores took, as they found it.
    taken: Vec<Taken>,
    /// What this core took, one row at a time.
    own: Taken,
    /// The rows of numbers each part of the last commit on every core added: kept, so that
    /// a commit allocates none a commit did before.
    found: Vec<Vec<u32>>,
}

impl StagedMatrix {
    fn new(matrix: &Matrix) -> Self {
        let rows = matrix.rows.len();
        Self {
            words: Lines::new(rows * matrix.stride),
            summary: vec![0; rows * matrix.summary_stride],
            marked: vec![0; rows.div_ceil(64)],
            taken: Vec::new(),
            own: Taken::default(),
            found: Vec::new(),
        }
    }

    /// The rows of numbers that `matrix` has no place for of what it took, each once at
    /// most: as they were before the round, for those of rows taken whole.
    fn beyond(&mut self, matrix: &Matrix) -> Vec<[u32; 2]> {
        let mut rows = Vec::new();
        for taken in self.taken.iter_mut().chain([&mut self.own]) {
            for (target, from, delta) in taken.beyond.drain(..) {
                let words = if delta {
                    matrix.delta.get(matrix.words(from))
                } else {
                    matrix.row(from)
                };
                rows.extend(ones(words).map(|bit| [target, matrix.column_number(bit)]));
            }
            rows.append(&mut taken.other);
        }
        rows
    }
}

/// A row of at most two numbers, as one: what [`hash_row`] hashes.
#[inline]
fn pack(row: &[u32]) -> u64 {
    match *row {
        [] => 0,
        [a] => u64::from(a),
        [a, b] => u64::from(a) | (u64::from(b) << 32),
        _ => unreachable!("only rows of two numbers or fewer are packed"),
    }
}

/// Whether two rows have the same numbers: a comparison of a few, not a call to compare
/// memory.
#[inline]
fn same(a: &[u32], b: &[u32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a == b)
}

/// Rows by their hash, each once.
#[derive(Debug, Clone)]
enum Hashed {
    /// Rows of at most two numbers, each packed into one: found without reading the rows.
    Packed(HashTable<u64>),
    /// Rows of more: their positions among the relation's rows.
    Positions(HashTable<u32>),
}

impl Hashed {
    fn new(arity: usize, capacity: usize) -> Self {
        if arity <= 2 {
            Self::Packed(HashTable::with_capacity(capacity))
        } else {
            Self::Positions(HashTable::with_capacity(capacity))
        }
    }

    /// Whether it has `row`, whose [`hash_row`] is `hash`, of `rows`.
    #[inline]
    fn contains(&self, rows: &Rows, hash: u64, row: &[u32]) -> bool {
        match self {
            Self::Packed(packed) => {
                let row = pack(row);
                packed.find(hash, |&other| other == row).is_some()
            }
            Self::Positions(positions) => positions
                .find(hash, |&at| same(rows.row(at as usize), row))
                .is_some(),
        }
    }

    /// Adds the row at `at` of `rows`, whose [`hash_row`] is `hash`, known not to be in.
    #[inline]
    fn insert_new(&mut self, rows: &Rows, hash: u64, at: usize) {
        match self {
            Self::Packed(packed) => {
                packed.insert_unique(hash, pack(rows.row(at)), |&other| fold(other));
            }
            Self::Positions(positions) => {
                let at = u32::try_from(at).expect("fewer than 2^32 rows");
                positions.insert_unique(hash, at, |&at| hash_row(rows.row(at as usize)));
            }
        }
    }

    fn reserve(&mut self, rows: &Rows, additional: usize) {
        match self {
            Self::Packed(packed) => packed.reserve(additional, |&other| fold(other)),
            Self::Positions(positions) => {
                positions.reserve(additional, |&at| hash_row(rows.row(at as usize)));
            }
        }
    }
}

/// Minimum rows committed before a deferred [`Matrix`] is allocated and populated.
const MATRIX_PROMOTE_ROWS: usize = 1_000;

/// About what a row of two numbers takes hashed: the row, its hash's slot and its chains.
const HASHED_ROW_BYTES: usize = 16;

/// The bit matrices a [`Matrix`] keeps: its rows and the last round's delta.
const MATRIX_COPIES: usize = 2;

/// Minimum rows committed before a deferred [`Bits`] is allocated and populated: scales
/// with bitset size (1 row per 256 bytes of bitset), clamped to `2_048..=8_192`.
fn bits_promote_rows(planned_bytes: usize) -> usize {
    (planned_bytes / 256).clamp(2_048, 8_192)
}

/// A large bitset or matrix deferred until the relation actually grows enough rows to
/// justify its upfront allocation.
#[derive(Debug)]
enum PlannedBits {
    Bits {
        columns: Vec<Positions>,
        promote_at: usize,
    },
    Matrix {
        columns: [Positions; 2],
        transposed: bool,
        promote_at: usize,
    },
}

/// A derived relation: each row once, with what its lookups read.
#[derive(Debug)]
pub(crate) struct Table {
    rows: Rows,
    /// A bit for each row it can have, while every row it has fits them: then `hashed`
    /// has none.
    bits: Option<Bits>,
    /// Its rows as a matrix of bits, for a rule that takes whole rows of it, while every
    /// row it has fits: then it has no `bits`, and `hashed` has none.
    matrix: Option<Matrix>,
    /// Deferred large bitset/matrix promoted once enough rows are committed.
    planned: Option<PlannedBits>,
    /// Each row, by its hash, when it has no bits.
    hashed: Hashed,
    /// By the columns a lookup knows while it grows, kept up to date as rows are added.
    chains: Vec<Chains>,
    /// By the columns a lookup knows once it's complete: built when one first needs it,
    /// and only then.
    groupings: Vec<Arc<Grouped>>,
}

impl Table {
    /// An empty relation of rows of `arity` numbers, kept as bits while each of its rows'
    /// numbers has a position of its column's `bits`, if it has them.
    pub(crate) fn new(arity: usize, bits: Option<Vec<Positions>>) -> Self {
        debug_assert!(bits.as_ref().is_none_or(|columns| columns.len() == arity));
        Self {
            rows: Rows::new(arity),
            bits: bits.map(Bits::new),
            matrix: None,
            planned: None,
            hashed: Hashed::new(arity, 0),
            chains: Vec::new(),
            groupings: Vec::new(),
        }
    }

    /// An empty relation that starts as a hash table and promotes to [`Bits`] once enough
    /// rows are committed, avoiding upfront allocation for sparse/empty recursive relations.
    pub(crate) fn lazy_bits(arity: usize, columns: Vec<Positions>) -> Self {
        debug_assert_eq!(columns.len(), arity);
        let planned_bytes = Bits::size(&columns).unwrap_or(0).div_ceil(8);
        Self {
            planned: Some(PlannedBits::Bits {
                columns,
                promote_at: bits_promote_rows(planned_bytes),
            }),
            ..Self::new(arity, None)
        }
    }

    /// An empty relation of two columns, kept as a matrix of bits while each of its rows'
    /// numbers has a position of its column's `columns`.
    pub(crate) fn matrix(columns: [Positions; 2], transposed: bool) -> Self {
        Self {
            matrix: Some(Matrix::new(columns, transposed)),
            ..Self::new(2, None)
        }
    }

    /// An empty relation of two columns that starts as a hash table and promotes to a
    /// [`Matrix`] once enough rows are committed.
    pub(crate) fn lazy_matrix(columns: [Positions; 2], transposed: bool) -> Self {
        Self {
            planned: Some(PlannedBits::Matrix {
                columns,
                transposed,
                promote_at: MATRIX_PROMOTE_ROWS,
            }),
            ..Self::new(2, None)
        }
    }

    /// Defers its planned [`Bits`] or [`Matrix`] until its rows would take a hash table
    /// at least as much memory as the bits will: for bits planned past what an evaluation
    /// allocates up front, which a sparse relation never reaches.
    pub(crate) fn when_dense(mut self) -> Self {
        match &mut self.planned {
            Some(PlannedBits::Bits {
                columns,
                promote_at,
            }) => {
                let bytes = Bits::size(columns).unwrap_or(usize::MAX).div_ceil(8);
                *promote_at = (*promote_at).max(bytes / HASHED_ROW_BYTES);
            }
            Some(PlannedBits::Matrix {
                columns,
                transposed,
                promote_at,
            }) => {
                let bytes = Matrix::size(columns, *transposed)
                    .unwrap_or(usize::MAX)
                    .div_ceil(8)
                    .saturating_mul(MATRIX_COPIES);
                *promote_at = (*promote_at).max(bytes / HASHED_ROW_BYTES);
            }
            None => {}
        }
        self
    }

    /// Promotes a deferred [`Bits`] or [`Matrix`] once enough rows exist, populating it
    /// from existing rows (and `delta` as the last round's delta for a [`Matrix`]).
    /// If any existing row does not fit the planned positions, drops the plan and stays
    /// hashed.
    pub(crate) fn maybe_promote(&mut self, delta: Range<usize>) {
        let Some(planned) = self.planned.as_ref() else {
            return;
        };
        let threshold = match planned {
            PlannedBits::Bits { promote_at, .. } => *promote_at,
            PlannedBits::Matrix { promote_at, .. } => *promote_at,
        };
        if self.rows.len() < threshold {
            return;
        }
        let Some(planned) = self.planned.take() else {
            return;
        };
        match planned {
            PlannedBits::Bits { columns, .. } => {
                let fits = self.rows.each(0..self.rows.len()).all(|row| {
                    columns
                        .iter()
                        .zip(row)
                        .all(|(positions, &number)| positions.position(number).is_some())
                });
                if !fits {
                    return;
                }
                let bits = Bits::new(columns);
                for row in self.rows.each(0..self.rows.len()) {
                    bits.insert_alone(row)
                        .expect("every row was checked to fit planned bits");
                }
                self.bits = Some(bits);
                self.hashed = Hashed::new(self.rows.arity(), 0);
            }
            PlannedBits::Matrix {
                columns: [col0, col1],
                transposed,
                ..
            } => {
                let fits = self
                    .rows
                    .each(0..self.rows.len())
                    .all(|row| col0.position(row[0]).is_some() && col1.position(row[1]).is_some());
                if !fits {
                    return;
                }
                let mut matrix = Matrix::new([col0, col1], transposed);
                for row in self.rows.each(0..delta.start) {
                    matrix.insert(row);
                }
                for row in self.rows.each(delta) {
                    matrix.insert_delta(row);
                }
                matrix.refresh_changed_columns();
                self.matrix = Some(matrix);
                self.hashed = Hashed::new(self.rows.arity(), 0);
                self.chains.clear();
            }
        }
    }

    /// Its matrix of bits, if it keeps one.
    #[inline]
    pub(crate) fn as_matrix(&self) -> Option<&Matrix> {
        self.matrix.as_ref()
    }

    pub(crate) fn rows(&self) -> &Rows {
        &self.rows
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    #[cfg(test)]
    pub(crate) fn bits_bytes(&self) -> usize {
        let bits = self.bits.as_ref().map_or(0, |bits| {
            bits.words.len() * std::mem::size_of::<AtomicU64>()
        });
        let matrix = self.matrix.as_ref().map_or(0, |matrix| {
            (matrix.full.words.len() + matrix.delta.words.len()) * std::mem::size_of::<u64>()
        });
        bits + matrix
    }

    /// Its rows, without what finds them.
    pub(crate) fn into_rows(self) -> Rows {
        self.rows
    }

    /// Adds `row`, known not to be in it, to its rows and their chains: not to what tells
    /// whether it has a row.
    fn append(&mut self, row: &[u32]) {
        debug_assert!(
            self.groupings.is_empty(),
            "a relation is grouped once it's complete"
        );
        let at = u32::try_from(self.rows.len()).expect("fewer than 2^32 rows");
        self.rows.push(row);
        for chains in &mut self.chains {
            chains.add(&self.rows, at);
        }
    }

    /// Keeps its rows by their hash from now on: a row it's to have doesn't fit its bits.
    fn give_up_bits(&mut self) {
        if self.bits.take().is_none() && self.matrix.take().is_none() {
            return;
        }
        let mut hashed = Hashed::new(self.rows.arity(), self.rows.len());
        for at in 0..self.rows.len() {
            hashed.insert_new(&self.rows, hash_row(self.rows.row(at)), at);
        }
        self.hashed = hashed;
    }

    /// Whether it has `row`, or a core staged it this round and set its bit: it only
    /// reads, so cores can ask at once.
    #[inline]
    pub(crate) fn has(&self, row: &[u32]) -> bool {
        if let Some(matrix) = &self.matrix {
            return matrix.has(row, false);
        }
        match &self.bits {
            // Every row it has fits its bits.
            Some(bits) => bits.bit(row).is_some_and(|bit| bits.is_set(bit)),
            None => self.hashed.contains(&self.rows, hash_row(row), row),
        }
    }

    /// How a round's rows of it are split into `count` parts that cores stage at once,
    /// one each: see [`Parts`].
    pub(crate) fn parts(&self, count: usize) -> Parts {
        let words = self
            .bits
            .as_ref()
            .map_or(0, |bits| bits.words.len().div_ceil(count).max(1));
        let shared = self
            .bits
            .as_ref()
            .is_some_and(|bits| bits.words.len() >= SHARED_WORDS);
        Parts {
            count,
            words,
            shared,
        }
    }

    /// Finds `row`, which a core found this round, for `found`, its rows: unless the
    /// relation has it, or a core found it first.
    #[inline]
    pub(crate) fn find(&self, parts: &Parts, found: &mut Candidates, row: &[u32]) {
        if parts.shared
            && let Some(bits) = &self.bits
            && let Some(new) = bits.insert(row)
        {
            if new {
                found.unique.push(row);
            }
            return;
        }
        if !self.has(row) {
            found.push(parts.of(self, row), row);
        }
    }

    /// Adds `row`: whether it's new.
    pub(crate) fn insert(&mut self, row: &[u32]) -> bool {
        if let Some(matrix) = &mut self.matrix {
            if let Some(new) = matrix.insert(row) {
                if new {
                    self.append(row);
                }
                return new;
            }
            self.give_up_bits();
        }
        if let Some(bits) = &self.bits {
            if let Some(new) = bits.insert_alone(row) {
                if new {
                    self.append(row);
                }
                return new;
            }
            self.give_up_bits();
        }
        let hash = hash_row(row);
        if self.hashed.contains(&self.rows, hash, row) {
            return false;
        }
        self.append(row);
        self.hashed
            .insert_new(&self.rows, hash, self.rows.len() - 1);
        true
    }

    /// Makes room for `rows` more rows.
    fn reserve(&mut self, rows: usize) {
        self.rows.reserve(rows);
        if self.bits.is_none() && self.matrix.is_none() {
            self.hashed.reserve(&self.rows, rows);
        }
        for chains in &mut self.chains {
            chains.previous.reserve(rows);
        }
    }

    /// The index of the chains by `columns`, built if there are none yet: what
    /// [`Table::chains`] reads.
    /// The position of its chains by `columns`, made if it has none: a key of one number
    /// below `limit` found by indexing.
    pub(crate) fn chained(&mut self, columns: &[usize], limit: u32) -> usize {
        if let Some(at) = self
            .chains
            .iter()
            .position(|chains| chains.columns() == columns)
        {
            return at;
        }
        self.chains
            .push(Chains::new(columns.to_vec(), &self.rows, limit));
        self.chains.len() - 1
    }

    pub(crate) fn chains(&self, at: usize) -> &Chains {
        &self.chains[at]
    }

    /// Its rows grouped by `columns`, once it's complete: built the first time.
    pub(crate) fn grouped(&mut self, columns: &[usize]) -> Arc<Grouped> {
        grouping(&mut self.groupings, &self.rows, columns)
    }

    /// Marks it complete: no row is added after, so what finds rows as they're added goes.
    pub(crate) fn complete(&mut self) {
        self.chains = Vec::new();
        self.hashed = Hashed::new(self.rows.arity(), 0);
        self.bits = None;
        self.matrix = None;
        self.planned = None;
    }

    /// Per-column position codecs for this table in tuple column order, if known (whether
    /// materialized as a `Matrix`, `Bits`, or deferred in `PlannedBits`).
    #[cfg(feature = "gpu")]
    pub(crate) fn column_positions(&self) -> Option<Vec<&Positions>> {
        if let Some(matrix) = &self.matrix {
            return if matrix.transposed {
                Some(vec![&matrix.columns, &matrix.rows])
            } else {
                Some(vec![&matrix.rows, &matrix.columns])
            };
        }
        if let Some(bits) = &self.bits {
            return Some(bits.columns.iter().collect());
        }
        match &self.planned {
            Some(PlannedBits::Matrix {
                columns: [c0, c1], ..
            }) => Some(vec![c0, c1]),
            Some(PlannedBits::Bits { columns, .. }) => Some(columns.iter().collect()),
            None => None,
        }
    }

    /// Replaces the table's rows with a complete, deduplicated set computed off-CPU and
    /// marks the table complete.
    #[cfg(feature = "gpu")]
    pub(crate) fn replace_complete_rows(&mut self, rows: Rows) {
        debug_assert_eq!(rows.arity(), self.rows.arity());
        self.rows = rows;
        self.complete();
    }
}

/// How a round's rows of a relation are split into parts that cores stage at once, one
/// each: a row its bits fit, by the range of words its bit is in, so no two cores set bits
/// of the same word; any other, by its hash, so no two parts have the same row.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Parts {
    count: usize,
    /// How many words of its bits each part has: none, if it has no bits.
    words: usize,
    /// Whether cores set the bits of the rows they find as they find them: when the
    /// relation's bits are many, so cores seldom set bits of the same word at once, and
    /// a row found again this round is dropped when it is, not staged.
    shared: bool,
}

/// The fewest words of bits whose rows cores set as they find them ([`Parts`]): 4 MiB.
const SHARED_WORDS: usize = 1 << 19;

impl Parts {
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// The part `row` of `table` is in.
    #[inline]
    pub(crate) fn of(&self, table: &Table, row: &[u32]) -> usize {
        if self.words > 0
            && let Some(bits) = &table.bits
            && let Some(bit) = bits.bit(row)
        {
            return (bit / 64 / self.words).min(self.count - 1);
        }
        // The high bits: the hash tables a part keeps place rows by the low ones.
        usize::try_from(hash_row(row) >> 40).expect("24 bits fit") % self.count
    }
}

/// The rows one core found in a round that their relation didn't have when the round
/// began, by the part of the relation each is in: what [`Staged::stage_found`] stages.
#[derive(Debug)]
pub(crate) struct Candidates {
    arity: usize,
    /// Each part's rows, one after another, and how many.
    parts: Vec<(Vec<u32>, usize)>,
    /// The rows whose bits this core set: no other core found them first.
    unique: Rows,
}

impl Candidates {
    pub(crate) fn new(arity: usize, parts: usize) -> Self {
        Self {
            arity,
            parts: vec![(Vec::new(), 0); parts],
            unique: Rows::new(arity),
        }
    }

    /// The rows whose bits this core set as it found them.
    pub(crate) fn unique(&self) -> &Rows {
        &self.unique
    }

    #[inline]
    pub(crate) fn push(&mut self, part: usize, row: &[u32]) {
        let (numbers, len) = &mut self.parts[part];
        numbers.extend_from_slice(row);
        *len += 1;
    }

    /// The rows of part `part`, in the order found.
    pub(crate) fn rows(&self, part: usize) -> Each<'_> {
        let (numbers, len) = &self.parts[part];
        Each::new(numbers, self.arity, *len)
    }
}

/// Summary of the numbers in one column of a [`Stored`] relation: one past the largest
/// `< NUMBERED` integer in the column, and whether any `>= NUMBERED` value appears.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ColumnRange {
    pub(crate) bound: u32,
    pub(crate) has_numbered: bool,
}

impl ColumnRange {
    #[inline]
    pub(crate) fn record(&mut self, number: u32) {
        if number < NUMBERED {
            self.bound = self.bound.max(number + 1);
        } else {
            self.has_numbered = true;
        }
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        self.bound = self.bound.max(other.bound);
        self.has_numbered |= other.has_numbered;
    }
}

/// A store's relation, of one arity: its rows as numbers, and the groupings evaluations
/// built of them, kept for the evaluations after.
#[derive(Debug)]
pub(crate) struct Stored {
    rows: Rows,
    column_ranges: OnceLock<Vec<ColumnRange>>,
    groupings: Mutex<Vec<Arc<Grouped>>>,
}

impl Clone for Stored {
    /// Its rows: the groupings evaluations built are built again for the copy.
    fn clone(&self) -> Self {
        let column_ranges = self
            .column_ranges
            .get()
            .cloned()
            .map(OnceLock::from)
            .unwrap_or_default();
        Self {
            rows: self.rows.clone(),
            column_ranges,
            groupings: Mutex::default(),
        }
    }
}

impl Stored {
    pub(crate) fn new(rows: Rows) -> Self {
        Self {
            rows,
            column_ranges: OnceLock::new(),
            groupings: Mutex::default(),
        }
    }

    pub(crate) fn with_column_ranges(rows: Rows, ranges: Vec<ColumnRange>) -> Self {
        debug_assert_eq!(ranges.len(), rows.arity(), "one range per column");
        Self {
            rows,
            column_ranges: OnceLock::from(ranges),
            groupings: Mutex::default(),
        }
    }

    /// Adds the `len` rows in `numbers`, merging `ranges` into the cached column summaries:
    /// groupings built before are built again.
    pub(crate) fn extend(&mut self, numbers: &[u32], len: usize, ranges: &[ColumnRange]) {
        self.rows.extend(numbers, len);
        if let Some(existing) = self.column_ranges.get_mut() {
            for (current, &added) in existing.iter_mut().zip(ranges) {
                current.merge(added);
            }
        }
        self.groupings
            .get_mut()
            .expect("groupings are never locked across a panic")
            .clear();
    }

    pub(crate) fn rows(&self) -> &Rows {
        &self.rows
    }

    /// Per-column bounds and dictionary-number flags: precomputed on load/build, or computed
    /// once lazily if a later layered evaluation reads this relation.
    pub(crate) fn column_ranges(&self) -> &[ColumnRange] {
        self.column_ranges.get_or_init(|| {
            let arity = self.rows.arity();
            let mut ranges = vec![ColumnRange::default(); arity];
            for row in self.rows.each(0..self.rows.len()) {
                for (range, &number) in ranges.iter_mut().zip(row) {
                    range.record(number);
                }
            }
            ranges
        })
    }

    /// One past the largest `< NUMBERED` integer in any column of this relation.
    pub(crate) fn bound(&self) -> u32 {
        self.column_ranges()
            .iter()
            .map(|range| range.bound)
            .max()
            .unwrap_or(0)
    }

    /// Its rows grouped by `columns`: built the first time an evaluation asks.
    ///
    /// It's built without the lock: building it may wait for other cores, which may take
    /// up an evaluation that asks for it in the meantime.
    pub(crate) fn grouped(&self, columns: &[usize]) -> Arc<Grouped> {
        let lock = || {
            self.groupings
                .lock()
                .expect("groupings are never locked across a panic")
        };
        let found = |groupings: &[Arc<Grouped>]| {
            groupings
                .iter()
                .find(|grouped| grouped.columns() == columns)
                .map(Arc::clone)
        };
        if let Some(grouped) = found(&lock()) {
            return grouped;
        }
        let built = Arc::new(Grouped::new(&self.rows, columns.to_vec()));
        let mut groupings = lock();
        if let Some(grouped) = found(&groupings) {
            return grouped;
        }
        groupings.push(Arc::clone(&built));
        built
    }
}

/// The fewest rows a last commit tells apart on more than one core.
const PARALLEL_COMMIT: usize = 1 << 16;

/// Adds each of `staged`'s rows to `rows` that neither has before it, in the order staged,
/// on every core.
///
/// Rows are put in parts by their hash, each part's in the order staged: a core finds
/// which of a part's rows are repeats, of a row before them or of one `rows` has. Then
/// each block of `staged` copies the others into its part of the rows added.
fn add_distinct(rows: &mut Rows, staged: &Rows) {
    let arity = staged.arity();
    let cores = rayon::current_num_threads();
    let parts = (cores * 4).next_power_of_two().min(256);
    // The high bits, which a part's hash table doesn't place rows by.
    let part_of = |hash: u64| (hash >> 48) as usize & (parts - 1);
    let blocks = |len: usize| -> Vec<Range<usize>> {
        let size = len.div_ceil(cores * 4).max(1);
        (0..len)
            .step_by(size)
            .map(|start| start..(start + size).min(len))
            .collect()
    };
    // Each block's rows by part, with their hashes: a part reads a row only to tell it
    // from another of the same hash.
    let by_part = |of: &Rows| -> Vec<Vec<Vec<(u32, u64)>>> {
        blocks(of.len())
            .into_par_iter()
            .map(|block| {
                let mut by_part = vec![Vec::new(); parts];
                for at in block {
                    let hash = hash_row(of.row(at));
                    let at = u32::try_from(at).expect("fewer than 2^32 rows");
                    by_part[part_of(hash)].push((at, hash));
                }
                by_part
            })
            .collect()
    };
    let known = by_part(rows);
    let found = by_part(staged);
    let repeats: Vec<Vec<u32>> = (0..parts)
        .into_par_iter()
        .map(|part| {
            // Sized for every row of the part at once: growing would read them all again.
            let size =
                |of: &[Vec<Vec<(u32, u64)>>]| of.iter().map(|by_part| by_part[part].len()).sum();
            let mut has: HashTable<u32> = HashTable::with_capacity(size(&known));
            for &(at, hash) in known.iter().flat_map(|by_part| &by_part[part]) {
                has.insert_unique(hash, at, |&at| hash_row(rows.row(at as usize)));
            }
            let mut seen: HashTable<u32> = HashTable::with_capacity(size(&found));
            let mut repeats = Vec::new();
            for &(at, hash) in found.iter().flat_map(|by_part| &by_part[part]) {
                let row = || staged.row(at as usize);
                let repeat = has
                    .find(hash, |&other| rows.row(other as usize) == row())
                    .is_some()
                    || seen
                        .find(hash, |&other| staged.row(other as usize) == row())
                        .is_some();
                if repeat {
                    repeats.push(at);
                } else {
                    seen.insert_unique(hash, at, |&at| hash_row(staged.row(at as usize)));
                }
            }
            repeats
        })
        .collect();
    let mut keep = vec![true; staged.len()];
    for &at in repeats.iter().flatten() {
        keep[at as usize] = false;
    }
    let blocks = blocks(staged.len());
    let kept: Vec<usize> = blocks
        .par_iter()
        .map(|block| keep[block.clone()].iter().filter(|&&keep| keep).count())
        .collect();
    let mut rest = rows.grow(kept.iter().sum());
    let mut outs = Vec::with_capacity(blocks.len());
    for &kept in &kept {
        let (out, after) = std::mem::take(&mut rest).split_at_mut(kept * arity);
        outs.push(out);
        rest = after;
    }
    blocks.into_par_iter().zip(outs).for_each(|(block, out)| {
        let mut next = 0;
        for at in block {
            if keep[at] {
                out[next..next + arity].copy_from_slice(staged.row(at));
                next += arity;
            }
        }
    });
}

/// The rows a round finds that its relation doesn't have: each once.
#[derive(Debug)]
pub(crate) struct Staged {
    rows: Rows,
    /// The rows staged that their relation has no bits for, by their hash.
    hashed: Hashed,
    /// Whether a row didn't fit the bits its relation has: it gives them up on commit.
    overflowed: bool,
    /// Whether it keeps every row its relation's bits don't fit, found again or not, until
    /// its last commit drops the rows found before: for a relation that a stratum which
    /// isn't recursive derives, whose rules run once.
    collect: bool,
    /// What a round stages into its relation's matrix, if it keeps one: the rows that fit.
    matrix: Option<StagedMatrix>,
}

impl Staged {
    pub(crate) fn new(arity: usize) -> Self {
        Self {
            rows: Rows::new(arity),
            hashed: Hashed::new(arity, 0),
            overflowed: false,
            collect: false,
            matrix: None,
        }
    }

    /// Stages rows that fit `table`'s matrix, if it keeps one, into a matrix of its own.
    pub(crate) fn stage_matrix(&mut self, table: &Table) {
        self.matrix = table.matrix.as_ref().map(StagedMatrix::new);
    }

    /// Clears any staged rows and matrix scratch after an off-CPU fixpoint completes.
    #[cfg(feature = "gpu")]
    pub(crate) fn clear(&mut self) {
        self.rows = Rows::new(self.rows.arity());
        self.hashed = Hashed::new(self.rows.arity(), 0);
        self.overflowed = false;
        self.matrix = None;
    }

    /// What it takes of its relation's matrix, one row at a time.
    #[inline]
    pub(crate) fn taken(&mut self) -> &mut Taken {
        &mut self
            .matrix
            .as_mut()
            .expect("rows are taken whole of a matrix, into one")
            .own
    }

    /// Stages what cores took of its relation's matrix.
    pub(crate) fn add_taken(&mut self, taken: impl IntoIterator<Item = Taken>) {
        self.matrix
            .as_mut()
            .expect("rows taken of a matrix are staged into one")
            .taken
            .extend(taken);
    }

    /// Commits what it took of `table`'s matrix, if it keeps one, after staging, a row at a
    /// time, what of that the matrix has no place for.
    fn commit_matrix(&mut self, table: &mut Table) {
        let (Some(matrix), Some(staged)) = (&mut table.matrix, &mut self.matrix) else {
            return;
        };
        let beyond = staged.beyond(matrix);
        matrix.commit(staged, &mut table.rows);
        for row in &beyond {
            // Every row the table has fits its matrix: these aren't among them.
            self.overflowed = true;
            self.stage_hashed(table, row);
        }
    }

    /// Keeps every row its relation's bits don't fit, found again or not, from now on if
    /// `collect`: then [`Staged::commit_last`] drops those found before, at once.
    pub(crate) fn collect(&mut self, collect: bool) {
        self.collect = collect;
    }

    /// Stages `row` for `table`, unless either has it: whether it's new. A row its bits
    /// fit is marked in them now, so the round finds it new once. A row of a matrix is
    /// told apart when it's committed: whether it's new to the matrix.
    #[inline]
    pub(crate) fn stage(&mut self, table: &Table, row: &[u32]) -> bool {
        if let (Some(matrix), Some(staged)) = (&table.matrix, &mut self.matrix) {
            // Taken now, and told apart from the matrix's rows when it's committed.
            staged.own.push(matrix, row);
            return !matrix.has(row, false);
        }
        if let Some(bits) = &table.bits {
            if let Some(new) = bits.insert_alone(row) {
                if new {
                    self.rows.push(row);
                }
                return new;
            }
            // Every row the table has fits its bits: this one isn't among them.
            self.overflowed = true;
        }
        if self.collect {
            self.rows.push(row);
            return true;
        }
        self.stage_hashed(table, row)
    }

    /// Stages `row`, which `table`'s bits don't fit if it has any, unless either has it.
    fn stage_hashed(&mut self, table: &Table, row: &[u32]) -> bool {
        let hash = hash_row(row);
        if table.bits.is_none() && table.hashed.contains(&table.rows, hash, row) {
            return false;
        }
        if self.hashed.contains(&self.rows, hash, row) {
            return false;
        }
        self.rows.push(row);
        self.hashed
            .insert_new(&self.rows, hash, self.rows.len() - 1);
        true
    }

    /// Stages `row`, which `table` didn't have when the round began, as part of `staged`,
    /// what the round staged before the run that found it, unless either has it: for one
    /// part of the round's rows ([`Parts`]), which no other core stages.
    #[inline]
    pub(crate) fn stage_found(&mut self, table: &Table, staged: &Staged, row: &[u32]) {
        if let Some(bits) = &table.bits {
            if let Some(new) = bits.insert_alone(row) {
                if new {
                    self.rows.push(row);
                }
                return;
            }
            self.overflowed = true;
        }
        if self.collect {
            self.rows.push(row);
            return;
        }
        let hash = hash_row(row);
        if staged.hashed.contains(&staged.rows, hash, row)
            || self.hashed.contains(&self.rows, hash, row)
        {
            return;
        }
        self.rows.push(row);
        self.hashed
            .insert_new(&self.rows, hash, self.rows.len() - 1);
    }

    /// Stages `rows`, new to its relation, whose bits a core set, after what it has.
    pub(crate) fn extend_unique(&mut self, rows: &Rows) {
        self.rows.extend(&rows.numbers, rows.len());
    }

    /// Stages what `part` staged of a part of the round's rows of `table`, after what it
    /// has: none of them, as `part` checked.
    pub(crate) fn absorb_part(&mut self, table: &Table, part: Self) {
        self.overflowed |= part.overflowed;
        if table.bits.is_some() && !part.overflowed || self.collect {
            // No row of it is found by its hash: its rows, at once.
            self.rows.extend(&part.rows.numbers, part.rows.len());
            return;
        }
        self.rows.reserve(part.rows.len());
        for row in part.rows.each(0..part.rows.len()) {
            self.rows.push(row);
            let hashed = table
                .bits
                .as_ref()
                .is_none_or(|bits| bits.bit(row).is_none());
            if hashed && !self.collect {
                let at = self.rows.len() - 1;
                self.hashed.insert_new(&self.rows, hash_row(row), at);
            }
        }
    }

    /// Whether it collects rows ([`Staged::collect`]).
    pub(crate) fn collects(&self) -> bool {
        self.collect
    }

    /// Stages `count` rows, `numbers` one after another, each known to be new to its
    /// relation and to what it staged.
    pub(crate) fn push_new_rows(&mut self, numbers: &[u32], count: usize) {
        self.rows.extend(numbers, count);
    }

    /// Stages `row`, known to be new to its relation and to what it staged.
    pub(crate) fn push_new(&mut self, row: &[u32]) {
        debug_assert!(
            self.matrix.is_none(),
            "rows staged into a matrix are its bits"
        );
        self.rows.push(row);
    }

    /// Adds each row it has to `table`, which has none of them and is complete after,
    /// and empties it: the rows only, as nothing stages into `table` again to find a row
    /// of it by its numbers.
    ///
    /// Rows it collected ([`Staged::collect`]) are added once each, unless `table` has
    /// them: what finds them is sized for every row at once, so it never grows.
    pub(crate) fn commit_last(&mut self, table: &mut Table) {
        // The rows that fit its matrix, then those that don't, which no row it has is.
        self.commit_matrix(table);
        self.matrix = None;
        let many = self.rows.len() >= PARALLEL_COMMIT && self.rows.arity() > 0;
        if self.collect
            && (table.bits.is_none() || self.overflowed)
            && many
            && rayon::current_num_threads() > 1
        {
            add_distinct(&mut table.rows, &self.rows);
        } else if self.collect && (table.bits.is_none() || self.overflowed) {
            let arity = self.rows.arity();
            let mut seen = Hashed::new(arity, table.len() + self.rows.len());
            for at in 0..table.len() {
                seen.insert_new(&table.rows, hash_row(table.rows.row(at)), at);
            }
            table.rows.reserve(self.rows.len());
            for row in self.rows.each(0..self.rows.len()) {
                let hash = hash_row(row);
                if !seen.contains(&table.rows, hash, row) {
                    table.rows.push(row);
                    seen.insert_new(&table.rows, hash, table.rows.len() - 1);
                }
            }
        } else {
            table.rows.extend(&self.rows.numbers, self.rows.len());
        }
        self.rows.clear();
        self.hashed = Hashed::new(self.rows.arity(), 0);
        self.overflowed = false;
        self.collect = false;
    }

    /// Adds each row it has to `table`, which has none of them, in the order staged, and
    /// empties it: returns the positions the rows were added at.
    ///
    /// The next round stages about as many rows as this one did: a table that size grows
    /// little, and stays as near the cache as this round's, where the largest round's
    /// table, kept, wouldn't for the smaller rounds after it.
    pub(crate) fn commit(&mut self, table: &mut Table) -> Range<usize> {
        let start = table.len();
        self.commit_matrix(table);
        if self.overflowed {
            // The rows its matrix had, the round's among them, are found by hash from now.
            table.give_up_bits();
            self.matrix = None;
        }
        let unhashed = table.len();
        table.reserve(self.rows.len());
        table.rows.extend(&self.rows.numbers, self.rows.len());
        let end = table.len();
        let Table {
            rows,
            bits,
            matrix,
            hashed,
            chains,
            ..
        } = table;
        for chains in chains {
            for at in start..end {
                chains.add(rows, u32::try_from(at).expect("fewer than 2^32 rows"));
            }
        }
        if bits.is_none() && matrix.is_none() {
            for at in unhashed..end {
                hashed.insert_new(rows, hash_row(rows.row(at)), at);
            }
        }
        self.hashed = Hashed::new(self.rows.arity(), self.rows.len());
        self.rows.clear();
        self.overflowed = false;
        start..table.len()
    }
}

/// Rows, each once, numbered in the order first added: an aggregate's groups, by their
/// keys.
#[derive(Debug)]
pub(crate) struct Keys {
    rows: Rows,
    positions: HashTable<u32>,
}

impl Keys {
    pub(crate) fn new(arity: usize) -> Self {
        Self {
            rows: Rows::new(arity),
            positions: HashTable::new(),
        }
    }

    /// The number of `row`, adding it if it's new: and whether it is.
    #[inline]
    pub(crate) fn position(&mut self, row: &[u32]) -> (u32, bool) {
        let hash = hash_row(row);
        let rows = &self.rows;
        if let Some(&at) = self
            .positions
            .find(hash, |&at| same(rows.row(at as usize), row))
        {
            return (at, false);
        }
        let at = u32::try_from(self.rows.len()).expect("fewer than 2^32 keys");
        self.rows.push(row);
        let rows = &self.rows;
        self.positions
            .insert_unique(hash, at, |&at| hash_row(rows.row(at as usize)));
        (at, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::NUMBERED;

    fn rows(arity: usize, all: &[&[u32]]) -> Rows {
        let mut rows = Rows::new(arity);
        for row in all {
            rows.push(row);
        }
        rows
    }

    fn has(table: &Table, row: &[u32]) -> bool {
        table.rows().each(0..table.len()).any(|other| other == row)
    }

    #[test]
    fn a_row_is_kept_once_as_bits_or_by_its_hash() {
        for bits in [Some(vec![Positions::Below(4); 2]), None] {
            let mut table = Table::new(2, bits);
            assert!(table.insert(&[1, 2]));
            assert!(!table.insert(&[1, 2]));
            assert!(table.insert(&[2, 1]));
            assert_eq!(table.len(), 2);
            let mut staged = Staged::new(2);
            assert!(!staged.stage(&table, &[2, 1]), "the table has it");
            assert!(staged.stage(&table, &[3, 3]));
            assert!(!staged.stage(&table, &[3, 3]), "staged once");
            assert_eq!(staged.commit(&mut table), 2..3);
            assert!(has(&table, &[3, 3]));
        }
    }

    #[test]
    fn bits_past_the_budget_wait_until_hashing_would_take_as_much_memory() {
        let columns = [Positions::Below(4096), Positions::Below(4096)];
        let bytes = Matrix::size(&columns, false).unwrap() / 8 * MATRIX_COPIES;
        let dense_at = bytes / HASHED_ROW_BYTES;
        assert!(dense_at > MATRIX_PROMOTE_ROWS);
        let mut table = Table::lazy_matrix(columns, false).when_dense();
        let mut row = 0_u32;
        let mut grow = |table: &mut Table, to: usize| {
            let start = table.len();
            while table.len() < to {
                table.insert(&[row / 4096, row % 4096]);
                row += 1;
            }
            table.maybe_promote(start..table.len());
        };
        grow(&mut table, dense_at - 1);
        assert!(table.as_matrix().is_none(), "still sparse: hashed");
        grow(&mut table, dense_at);
        assert!(table.as_matrix().is_some(), "dense: a matrix");
        assert_eq!(table.len(), dense_at);
        assert!(has(&table, &[0, 0]) && !table.insert(&[0, 0]));
    }

    #[test]
    fn a_row_its_bits_dont_fit_gives_them_up() {
        let mut table = Table::new(1, Some(vec![Positions::Below(8)]));
        table.insert(&[7]);
        let mut staged = Staged::new(1);
        assert!(
            staged.stage(&table, &[NUMBERED + 1]),
            "a dictionary's number"
        );
        assert!(!staged.stage(&table, &[NUMBERED + 1]));
        assert!(staged.stage(&table, &[9]), "past the bound");
        assert!(staged.stage(&table, &[5]));
        assert_eq!(staged.commit(&mut table), 1..4);
        assert!(table.bits.is_none(), "kept by hash from now on");
        for row in [[7], [NUMBERED + 1], [9], [5]] {
            assert!(!table.insert(&row), "{row:?} is in");
        }
        assert!(table.insert(&[6]));
    }

    #[test]
    fn a_column_of_some_numbers_holds_each_at_a_position_in_their_order() {
        let objects = [905, 7, 300, 7];
        let positions = Positions::of(objects.into_iter(), 1 << 20).unwrap();
        assert_eq!(positions.len(), 3);
        assert_eq!(
            [7, 300, 905, 8, 6, 906].map(|number| positions.position(number)),
            [Some(0), Some(1), Some(2), None, None, None]
        );
        assert!(
            Positions::of([0, 1_000_000].into_iter(), 1000).is_none(),
            "too far apart"
        );
        assert!(matches!(
            Positions::of([2, 0, 1].into_iter(), 1000),
            Some(Positions::Below(3))
        ));
        let mut table = Table::new(2, Some(vec![Positions::Below(1000), positions]));
        assert!(table.insert(&[999, 905]));
        assert!(table.insert(&[0, 7]));
        assert!(!table.insert(&[999, 905]));
        assert!(table.bits.is_some(), "every row so far has a bit");
        let mut staged = Staged::new(2);
        assert!(staged.stage(&table, &[3, 8]), "a number with no position");
        staged.commit(&mut table);
        assert!(table.bits.is_none(), "kept by hash from then on");
        for row in [[999, 905], [0, 7], [3, 8]] {
            assert!(!table.insert(&row), "{row:?} is in");
        }
    }

    #[test]
    fn a_matrix_commits_the_rows_taken_into_it_once_a_row_at_a_time() {
        let firsts = Positions::of([5, 9, 2].into_iter(), 100).unwrap();
        let mut table = Table::matrix([firsts, Positions::Below(130)], false);
        assert!(table.insert(&[5, 1]));
        assert!(table.insert(&[5, 129]));
        assert!(!table.insert(&[5, 1]));
        let mut staged = Staged::new(2);
        staged.stage_matrix(&table);
        assert!(
            staged.taken().take(table.as_matrix().unwrap(), 9, 5, false),
            "5's row into 9's"
        );
        assert!(
            !staged.taken().take(table.as_matrix().unwrap(), 9, 3, false),
            "3 has no row"
        );
        assert!(
            !staged.taken().take(table.as_matrix().unwrap(), 9, 5, true),
            "nothing the last round added"
        );
        assert!(staged.stage(&table, &[2, 64]));
        assert!(staged.stage(&table, &[2, 64]), "told apart when committed");
        assert!(!staged.stage(&table, &[5, 1]), "committed");
        assert_eq!(staged.commit(&mut table), 2..5);
        let rows: Vec<Vec<u32>> = table
            .rows()
            .each(0..table.len())
            .map(<[u32]>::to_vec)
            .collect();
        // Committed a row of the matrix at a time, in their numbers' order.
        assert_eq!(rows, [[5, 1], [5, 129], [2, 64], [9, 1], [9, 129]]);
        let matrix = table.as_matrix().unwrap();
        let row = |number| matrix.row_of(number).unwrap();
        assert!(matrix.delta_row(row(5)).is_none(), "nothing new");
        let added = |number| ones(matrix.delta_row(row(number)).unwrap()).collect::<Vec<_>>();
        assert_eq!(added(9), [1, 129]);
        assert_eq!(added(2), [64]);
        assert_eq!(
            ones(matrix.changed_columns()).collect::<Vec<_>>(),
            [2, 9],
            "the columns whose numbers' rows changed"
        );
        assert!(matrix.has(&[9, 129], true) && !matrix.has(&[5, 1], true));
        // Many rows taken, of what the last round added, on every core if it has many.
        for _ in 0..PARALLEL_WORDS {
            assert!(staged.taken().take(table.as_matrix().unwrap(), 5, 2, true));
        }
        // A row that doesn't fit its matrix gives it up: 7 has no row.
        assert!(staged.taken().take(table.as_matrix().unwrap(), 7, 2, true));
        assert_eq!(staged.commit(&mut table), 5..7);
        assert!(table.as_matrix().is_none(), "kept by hash from then on");
        let added: Vec<&[u32]> = table.rows().each(5..7).collect();
        assert_eq!(added, [[5, 64], [7, 64]], "the matrix's, then the others");
        for row in [[5, 1], [2, 64], [9, 129], [5, 64], [7, 64]] {
            assert!(!table.insert(&row), "{row:?} is in");
        }
    }

    #[test]
    fn rows_taken_on_every_core_commit_as_on_one() {
        use std::collections::BTreeSet;
        let mut table = Table::matrix([Positions::Below(1000), Positions::Below(256)], false);
        let mut expected: BTreeSet<[u32; 2]> = BTreeSet::new();
        for row in 0..1000 {
            table.insert(&[row, row * 7 % 256]);
            expected.insert([row, row * 7 % 256]);
        }
        let before = expected.clone();
        let mut staged = Staged::new(2);
        staged.stage_matrix(&table);
        // Enough rows taken for a part of the matrix on each core, some many times.
        let mut taken = vec![Taken::default(), Taken::default()];
        let matrix = table.as_matrix().unwrap();
        let rounds = PARALLEL_WORDS / (1000 * matrix.stride) + 1;
        for round in 0..rounds as u32 {
            for row in 0..1000 {
                let key = (row * 13 + round) % 1000;
                taken[row as usize % 2].take(matrix, row, key, false);
                expected.insert([row, key * 7 % 256]);
            }
        }
        for row in 0..1000 {
            staged.stage(&table, &[row, (row + 1) % 256]);
            expected.insert([row, (row + 1) % 256]);
        }
        staged.add_taken(taken);
        assert_eq!(staged.commit(&mut table), 1000..expected.len());
        let added: Vec<[u32; 2]> = table
            .rows()
            .each(1000..table.len())
            .map(|row| [row[0], row[1]])
            .collect();
        let mut sorted = added.clone();
        sorted.sort_unstable();
        assert_eq!(added, sorted, "a row of the matrix at a time, in order");
        let new: BTreeSet<[u32; 2]> = expected.difference(&before).copied().collect();
        assert_eq!(added.into_iter().collect::<BTreeSet<_>>(), new);
        let matrix = table.as_matrix().unwrap();
        for [row, column] in &new {
            assert!(matrix.has(&[*row, *column], true), "{row} {column} is new");
        }
    }

    #[test]
    fn a_matrix_of_whole_lines_starts_each_row_on_a_line() {
        let table = Table::matrix([Positions::Below(10), Positions::Below(3804)], false);
        let matrix = table.as_matrix().unwrap();
        for row in 0..10 {
            let words = matrix.row(row);
            assert_eq!(words.len(), 64, "60 words, to whole lines");
            assert_eq!(words.as_ptr().addr() % LINE_BYTES, 0, "row {row}");
        }
        assert_eq!(Matrix::stride(1), 1);
        assert_eq!(Matrix::stride(130), 4, "lines would more than double it");
    }

    #[test]
    fn a_last_commit_of_many_rows_adds_each_once_in_the_order_staged() {
        let mut table = Table::new(3, None);
        assert!(table.insert(&[7, 7, 7]));
        let mut staged = Staged::new(3);
        staged.collect(true);
        let mut expected = vec![vec![7, 7, 7]];
        let mut seen = std::collections::HashSet::from([vec![7, 7, 7]]);
        for at in 0..(3 * PARALLEL_COMMIT as u32) {
            // Every third row is one staged before, and one is the table's.
            let row = if at % 3 == 2 {
                [at / 3, 1, 2]
            } else {
                [at, at % 5, 9]
            };
            let row = if at == 1000 { [7, 7, 7] } else { row };
            assert!(staged.stage(&table, &row));
            if seen.insert(row.to_vec()) {
                expected.push(row.to_vec());
            }
        }
        staged.commit_last(&mut table);
        let rows: Vec<Vec<u32>> = table
            .rows()
            .each(0..table.len())
            .map(<[u32]>::to_vec)
            .collect();
        assert_eq!(rows, expected);
    }

    #[test]
    fn rows_of_many_numbers_are_found_by_their_positions() {
        let mut table = Table::new(3, None);
        assert!(table.insert(&[1, 2, 3]));
        assert!(!table.insert(&[1, 2, 3]));
        let mut staged = Staged::new(3);
        assert!(!staged.stage(&table, &[1, 2, 3]));
        assert!(staged.stage(&table, &[3, 2, 1]));
        staged.commit(&mut table);
        assert!(!table.insert(&[3, 2, 1]));
    }

    #[test]
    fn a_relation_of_no_columns_holds_one_row_at_most() {
        for bits in [Some(Vec::new()), None] {
            let mut table = Table::new(0, bits);
            assert!(table.insert(&[]));
            assert!(!table.insert(&[]));
            assert_eq!(table.rows().each(0..table.len()).count(), 1);
        }
    }

    #[test]
    fn chains_find_a_keys_rows_in_a_range_newest_first() {
        // Keys found by indexing, by hash past the limit, and by hash only.
        for limit in [16, 2, 0] {
            let mut table = Table::new(2, None);
            table.insert(&[1, 10]);
            table.insert(&[2, 20]);
            let chains = table.chained(&[0], limit);
            table.insert(&[1, 11]);
            table.insert(&[1, 12]);
            table.insert(&[2, 21]);
            let rows = table.rows();
            let walk = |key, range| -> Vec<usize> {
                table.chains(chains).walk(rows, &[key], range).collect()
            };
            assert_eq!(walk(1, 0..5), [3, 2, 0], "limit {limit}");
            assert_eq!(walk(1, 1..3), [2], "limit {limit}");
            assert_eq!(walk(1, 3..4), [3], "limit {limit}");
            assert_eq!(walk(2, 0..5), [4, 1], "limit {limit}");
            assert!(walk(9, 0..5).is_empty(), "limit {limit}");
        }
    }

    #[test]
    fn many_rows_grouped_on_every_core_keep_each_groups_rows_in_the_order_added() {
        let mut numbers = Vec::new();
        let mut state = 11_u64;
        for at in 0..(3 * PARALLEL_GROUPING as u32) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let key = 100 + u32::try_from(state >> 47).expect("17 bits") % 70_000;
            numbers.extend([at, key]);
        }
        let len = numbers.len() / 2;
        let rows = Rows::from_numbers(2, numbers, len);
        let by_key = Grouped::new(&rows, vec![1]);
        assert!(matches!(by_key.by, By::Number { first: 100.. }));
        assert_eq!(by_key.payload_columns(), &[0]);
        let mut expected: std::collections::BTreeMap<u32, Vec<u32>> =
            std::collections::BTreeMap::new();
        for row in rows.each(0..rows.len()) {
            expected.entry(row[1]).or_default().push(row[0]);
        }
        for (key, payload) in &expected {
            assert_eq!(
                by_key.lookup_payload(&[*key]),
                payload.as_slice(),
                "key {key}"
            );
            assert_eq!(
                by_key.lookup_payload_1(*key),
                payload.as_slice(),
                "key {key}"
            );
        }
        assert!(by_key.lookup_payload(&[99]).is_empty());
        assert!(by_key.lookup_payload(&[70_100]).is_empty());
        let total: usize = expected.keys().map(|&key| by_key.count(&[key])).sum();
        assert_eq!(total, rows.len());
    }

    #[test]
    fn a_grouping_finds_a_keys_rows_in_the_order_added() {
        let pairs = rows(2, &[&[3, 1], &[1, 2], &[3, 3], &[0, 4]]);
        let by_first = Grouped::new(&pairs, vec![0]);
        assert!(
            matches!(by_first.by, By::Number { .. }),
            "small numbers group directly"
        );
        assert_eq!(by_first.lookup_payload(&[3]), [1, 3]);
        assert_eq!(by_first.lookup_payload(&[1]), [2]);
        assert!(by_first.lookup_payload(&[2]).is_empty());
        assert!(by_first.lookup_payload(&[99]).is_empty());
        let both = Grouped::new(&pairs, vec![0, 1]);
        assert_eq!(both.payload_width(), 0);
        assert!(both.contains(&[3, 3]));
        assert_eq!(both.count(&[3, 3]), 1);
        assert!(!both.contains(&[3, 2]));
        let sparse = rows(1, &[&[NUMBERED + 5], &[7], &[NUMBERED + 5]]);
        let by_number = Grouped::new(&sparse, vec![0]);
        assert!(
            matches!(by_number.by, By::Hash { .. }),
            "numbers far apart hash"
        );
        assert_eq!(by_number.count(&[NUMBERED + 5]), 2);
        assert_eq!(by_number.count(&[7]), 1);
        assert_eq!(by_number.count(&[8]), 0);
        let symbols = rows(
            2,
            &[&[NUMBERED + 9, 1], &[NUMBERED + 7, 2], &[NUMBERED + 9, 3]],
        );
        let by_symbol = Grouped::new(&symbols, vec![0]);
        assert!(
            matches!(by_symbol.by, By::Number { first } if first == NUMBERED + 7),
            "a dictionary's numbers, one after another, group by indexing"
        );
        assert_eq!(by_symbol.lookup_payload(&[NUMBERED + 9]), [1, 3]);
        assert!(by_symbol.lookup_payload(&[NUMBERED + 8]).is_empty());
        assert!(
            by_symbol.lookup_payload(&[NUMBERED]).is_empty(),
            "below the first"
        );
        assert!(
            by_symbol.lookup_payload(&[NUMBERED + 99]).is_empty(),
            "past the last"
        );
    }

    #[test]
    fn keys_are_numbered_in_the_order_first_added() {
        let mut keys = Keys::new(2);
        assert_eq!(keys.position(&[5, 6]), (0, true));
        assert_eq!(keys.position(&[1, 2]), (1, true));
        assert_eq!(keys.position(&[5, 6]), (0, false));
        assert_eq!(keys.position(&[1, 2]), (1, false));
    }

    #[test]
    fn transposed_and_wide_summary_matrices_commit_exact_rows() {
        // 1. Transposed matrix (rows = col 1, bits = col 0).
        let mut table = Table::matrix([Positions::Below(20), Positions::Below(20)], true);
        let mut staged = Staged::new(2);
        staged.stage_matrix(&table);
        staged.stage(&table, &[3, 7]);
        staged.stage(&table, &[5, 7]);
        let added = staged.commit(&mut table);
        assert_eq!(added.len(), 2);
        assert!(table.as_matrix().expect("matrix").has(&[3, 7], true));
        assert!(table.as_matrix().expect("matrix").has(&[5, 7], true));
        let matrix = table.as_matrix().expect("matrix");
        let taken = staged.taken();
        // Copy row 7 (which carries column-0 bits {3, 5}) into row 9 -> (3, 9) and (5, 9).
        assert!(taken.take(matrix, 9, 7, true));
        let added2 = staged.commit(&mut table);
        assert_eq!(added2.len(), 2);
        let mut got: Vec<[u32; 2]> = table
            .rows()
            .each(0..table.len())
            .map(|r| [r[0], r[1]])
            .collect();
        got.sort();
        assert_eq!(got, vec![[3, 7], [3, 9], [5, 7], [5, 9]]);

        // 2. Wide matrix (5,000 columns -> stride > 64 -> exercises word-summary masks).
        let mut wide = Table::matrix([Positions::Below(8), Positions::Below(5_000)], false);
        let wide_matrix = wide.as_matrix().expect("wide matrix");
        assert!(wide_matrix.stride > 64);
        assert!(wide_matrix.summary_stride >= 2);
        let mut wstaged = Staged::new(2);
        wstaged.stage_matrix(&wide);
        wstaged.stage(&wide, &[0, 12]);
        wstaged.stage(&wide, &[0, 4_500]);
        let w1 = wstaged.commit(&mut wide);
        assert_eq!(w1.len(), 2);
        let wm = wide.as_matrix().expect("wide matrix");
        assert!(wstaged.taken().take(wm, 1, 0, true));
        let w2 = wstaged.commit(&mut wide);
        assert_eq!(w2.len(), 2);
        assert!(wide.as_matrix().expect("wide").has(&[1, 12], true));
        assert!(wide.as_matrix().expect("wide").has(&[1, 4_500], true));
    }

    /// The plans and representations `specs/representation.spock` starts a table with.
    #[derive(Clone, Copy, Debug)]
    enum Start {
        Hashed,
        Bits,
        Matrix,
        PlannedBits,
        PlannedMatrix,
    }

    /// Runs semi-naive transitive closure over `edge` on a table started as `start`, as
    /// `Evaluation::solve` and `Evaluation::commit` do, and writes each step for `spock
    /// trace specs/representation.spock --model three_nodes`: a line of JSON each.
    fn representation_trace(edge: &[[u32; 2]], start: Start, order: u64) -> Vec<String> {
        const NODES: u32 = 3;
        const FITS: u32 = 2;
        const PROMOTE: usize = 2;
        const MAX_DERIVATIONS: usize = 2;
        let fits = || [Positions::Below(FITS), Positions::Below(FITS)];
        let mut table = match start {
            Start::Hashed => Table::new(2, None),
            Start::Bits => Table::new(2, Some(fits().to_vec())),
            Start::Matrix => Table::matrix(fits(), false),
            Start::PlannedBits => Table::lazy_bits(2, fits().to_vec()),
            Start::PlannedMatrix => Table::lazy_matrix(fits(), false),
        };
        match &mut table.planned {
            Some(PlannedBits::Bits { promote_at, .. } | PlannedBits::Matrix { promote_at, .. }) => {
                *promote_at = PROMOTE;
            }
            None => {}
        }
        let mut staged = Staged::new(2);
        staged.stage_matrix(&table);

        let pairs = |rows: &Rows, range: Range<usize>| -> Vec<[u32; 2]> {
            rows.each(range).map(|row| [row[0], row[1]]).collect()
        };
        let state = |table: &Table, done: bool| {
            let all = pairs(table.rows(), 0..table.len());
            let mut distinct = all.clone();
            distinct.sort_unstable();
            distinct.dedup();
            serde_json::json!({
                "rows": distinct,
                "twice": distinct.len() != all.len(),
                "has_bits": table.bits.is_some(),
                "has_matrix": table.matrix.is_some(),
                "planned": match table.planned {
                    None => "NoPlan",
                    Some(PlannedBits::Bits { .. }) => "PlanBits",
                    Some(PlannedBits::Matrix { .. }) => "PlanMatrix",
                },
                "phase": if done { "Done" } else { "Stage" },
            })
        };
        let mut init = state(&table, false);
        init["edge"] = serde_json::json!(edge);
        let mut lines = vec![serde_json::json!({ "state": init }).to_string()];

        // A round's derivations, each pair at most MAX_DERIVATIONS times, in an order
        // `order` picks.
        let mut derivations: Vec<[u32; 2]> = edge.to_vec();
        let mut shuffle = order;
        // A closure of three nodes takes a few rounds: more is a bug the trace shows.
        for _round in 0..32 {
            for i in (1..derivations.len()).rev() {
                shuffle = shuffle
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                derivations.swap(i, (shuffle >> 33) as usize % (i + 1));
            }
            for pair in &derivations {
                staged.stage(&table, pair);
                lines.push(
                    serde_json::json!({
                        "action": "stage",
                        "args": [pair],
                        "state": state(&table, false),
                    })
                    .to_string(),
                );
            }
            let was_matrix = table.as_matrix().is_some();
            let added = staged.commit(&mut table);
            if !added.is_empty() {
                table.maybe_promote(added.clone());
            }
            if table.as_matrix().is_some() && !was_matrix {
                staged.stage_matrix(&table);
            }
            let done = added.is_empty();
            lines.push(
                serde_json::json!({ "action": "commit", "args": [], "state": state(&table, done) })
                    .to_string(),
            );
            if done {
                return lines;
            }
            let delta = pairs(table.rows(), added);
            derivations = (0..NODES)
                .flat_map(|x| (0..NODES).map(move |z| [x, z]))
                .flat_map(|[x, z]| {
                    let found = (0..NODES)
                        .filter(|&y| delta.contains(&[x, y]) && edge.contains(&[y, z]))
                        .count();
                    std::iter::repeat_n([x, z], found.min(MAX_DERIVATIONS))
                })
                .collect();
        }
        lines
    }

    /// Every graph of three nodes, from every start, in two orders: the traces `spock
    /// trace` checks against `specs/representation.spock`, written to
    /// `$SPOCK_TRACE_DIR/representation` when it's set (`specs/trace.sh`).
    #[test]
    fn representation_traces_follow_the_spec() {
        let all: Vec<[u32; 2]> = (0..3).flat_map(|x| (0..3).map(move |z| [x, z])).collect();
        let dir = std::env::var_os("SPOCK_TRACE_DIR")
            .map(|dir| std::path::PathBuf::from(dir).join("representation"));
        if let Some(dir) = &dir {
            std::fs::create_dir_all(dir).expect("a trace directory");
        }
        let starts = [
            Start::Hashed,
            Start::Bits,
            Start::Matrix,
            Start::PlannedBits,
            Start::PlannedMatrix,
        ];
        for graph in 0_u32..(1 << all.len()) {
            let edge: Vec<[u32; 2]> = (0..all.len())
                .filter(|&i| graph & (1 << i) != 0)
                .map(|i| all[i])
                .collect();
            for start in starts {
                for order in [1, 2] {
                    let lines = representation_trace(&edge, start, u64::from(graph) * 7 + order);
                    if let Some(dir) = &dir {
                        let path = dir.join(format!("{graph:03}-{start:?}-{order}.jsonl"));
                        std::fs::write(path, lines.join("\n") + "\n").expect("a trace");
                    }
                }
            }
        }
    }
}
