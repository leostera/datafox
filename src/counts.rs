//! Counting how many distinct numbers each key of one number has, a range of keys at a
//! time: what a count by a key of one column does over numbers.

use rayon::prelude::*;

/// The fewest keys a range has, `1 << RANGE_SHIFT`: their counts, four bytes each, stay in
/// the cache while the range is counted.
const RANGE_SHIFT: u32 = 14;

/// The most ranges solutions are put by.
const MOST_RANGES: usize = 4096;

/// The most solutions a range's buffer holds before it starts another: growing it
/// further would copy what it has.
const CHUNK: usize = 4096;

/// A range's solutions, in the order added: full chunks, then the last.
#[derive(Debug, Default)]
struct Buffer {
    full: Vec<Vec<u64>>,
    last: Vec<u64>,
}

impl Buffer {
    #[inline]
    fn push(&mut self, pair: u64) {
        if self.last.len() == CHUNK {
            let full = std::mem::replace(&mut self.last, Vec::with_capacity(CHUNK));
            self.full.push(full);
        }
        self.last.push(pair);
    }

    fn chunks(&self) -> impl Iterator<Item = &[u64]> {
        self.full
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(self.last.as_slice()))
    }
}

/// The solutions of a count of one number's distinct values by a key of one number, each
/// key below a limit: put by the range of keys each is in, so each range is counted on its
/// own, in the cache, and at once with the others.
#[derive(Debug)]
pub(crate) struct Counts {
    /// Where a solution holds its key.
    key: usize,
    /// Where a solution holds the number it counts.
    counted: usize,
    limit: u32,
    /// Each range has `1 << shift` keys.
    shift: u32,
    /// Of each range, its solutions, in the order added: each the key, in the high half,
    /// and the number counted, in the low.
    ranges: Vec<Buffer>,
}

impl Counts {
    /// No solutions yet of a count by the key at `key` of the number at `counted`, keys
    /// below `limit`.
    pub(crate) fn new(key: usize, counted: usize, limit: u32) -> Self {
        let mut shift = RANGE_SHIFT;
        while (limit as usize).div_ceil(1 << shift) > MOST_RANGES {
            shift += 1;
        }
        let ranges = (limit as usize).div_ceil(1 << shift);
        Self {
            key,
            counted,
            limit,
            shift,
            ranges: (0..ranges).map(|_| Buffer::default()).collect(),
        }
    }

    /// Adds `solution`, unless its key isn't below the limit: whether it added it.
    #[inline]
    pub(crate) fn add(&mut self, solution: &[u32]) -> bool {
        let key = solution[self.key];
        if key >= self.limit {
            return false;
        }
        let pair = (u64::from(key) << 32) | u64::from(solution[self.counted]);
        self.ranges[(key >> self.shift) as usize].push(pair);
        true
    }

    /// A row for each key a solution of `counts` had, of `row` of the key and how many
    /// distinct numbers its solutions counted, in the keys' order, each range's rows one
    /// after another: and the largest count. `counts` are what cores found, each with its
    /// own, of the same count.
    pub(crate) fn finish(
        counts: &[Self],
        row: impl Fn(u32, u32) -> [u32; 2] + Sync,
    ) -> (Vec<Vec<u32>>, u32) {
        let Some(first) = counts.first() else {
            return (Vec::new(), 0);
        };
        debug_assert!(
            counts
                .iter()
                .all(|other| other.limit == first.limit && other.shift == first.shift),
            "every core counts the same ranges"
        );
        let shift = first.shift;
        let ranges: Vec<(Vec<u32>, u32)> = (0..first.ranges.len())
            .into_par_iter()
            .map(|range| {
                let solutions: Vec<&[u64]> = counts
                    .iter()
                    .flat_map(|counts| counts.ranges[range].chunks())
                    .collect();
                let base = u32::try_from(range << shift).expect("a key below 2^32");
                let mut rows = Vec::new();
                let mut largest = 0;
                for (key, count) in count_range(&solutions, base, 1 << shift) {
                    rows.extend_from_slice(&row(key, count));
                    largest = largest.max(count);
                }
                (rows, largest)
            })
            .collect();
        let largest = ranges
            .iter()
            .map(|(_, largest)| *largest)
            .max()
            .unwrap_or(0);
        (ranges.into_iter().map(|(rows, _)| rows).collect(), largest)
    }
}

/// The key of a pair of [`Counts`]: its high half.
#[inline]
fn key_of(pair: u64) -> u32 {
    u32::try_from(pair >> 32).expect("a key is the high half")
}

/// The number a pair of [`Counts`] counts: its low half.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn counted_of(pair: u64) -> u32 {
    pair as u32
}

/// Each key of a range's `solutions`, `span` keys from `base`, and how many distinct
/// numbers its solutions counted, in the keys' order.
fn count_range(solutions: &[&[u64]], base: u32, span: usize) -> Vec<(u32, u32)> {
    let len: usize = solutions.iter().map(|part| part.len()).sum();
    let mut counted = Vec::new();
    if len == 0 {
        return counted;
    }
    let len = u32::try_from(len).expect("fewer than 2^32 solutions");
    if span > 4 * len as usize {
        // Few solutions for so many keys: sorting them is cheaper than counting by key.
        let mut pairs = solutions.concat();
        pairs.sort_unstable();
        pairs.dedup();
        counted.extend(pairs.chunk_by(|a, b| key_of(*a) == key_of(*b)).map(|run| {
            (
                key_of(run[0]),
                u32::try_from(run.len()).expect("below 2^32"),
            )
        }));
        return counted;
    }
    let at = |pair: u64| (key_of(pair) - base) as usize;
    // Of each key, where its numbers end; then, as they're put, where they start: the next
    // key's start is where they end.
    let mut ends = vec![0_u32; span + 1];
    for &pair in solutions.iter().copied().flatten() {
        ends[at(pair)] += 1;
    }
    let mut total = 0;
    for end in &mut ends[..span] {
        total += *end;
        *end = total;
    }
    ends[span] = len;
    let mut numbers = vec![0_u32; len as usize];
    for &pair in solutions.iter().copied().flatten() {
        let end = &mut ends[at(pair)];
        *end -= 1;
        numbers[*end as usize] = counted_of(pair);
    }
    for (key, bounds) in (base..).zip(ends.windows(2)) {
        let (start, end) = (bounds[0] as usize, bounds[1] as usize);
        if start < end {
            counted.push((key, distinct(&mut numbers[start..end])));
        }
    }
    counted
}

/// How many distinct numbers `numbers` has: it may sort them.
fn distinct(numbers: &mut [u32]) -> u32 {
    let len = numbers.len();
    if len <= 8 {
        // Most keys have a few numbers: count each that no earlier one is, all eight
        // compared without a branch. Past the last, each is the last again, seen before.
        let Some(last) = len.checked_sub(1) else {
            return 0;
        };
        let few: [u32; 8] = std::array::from_fn(|at| numbers[at.min(last)]);
        let mut distinct = 1;
        for at in 1..8 {
            let seen = few[..at]
                .iter()
                .fold(false, |seen, &earlier| seen | (earlier == few[at]));
            distinct += u32::from(!seen);
        }
        return distinct;
    }
    numbers.sort_unstable();
    let repeats = numbers.windows(2).filter(|pair| pair[0] == pair[1]).count();
    u32::try_from(len - repeats).expect("fewer than 2^32 numbers")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What each key counted, by sorting every pair: what [`Counts`] answers.
    fn by_sorting(pairs: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut pairs = pairs.to_vec();
        pairs.sort_unstable();
        pairs.dedup();
        pairs
            .chunk_by(|a, b| a.0 == b.0)
            .map(|run| (run[0].0, u32::try_from(run.len()).expect("few")))
            .collect()
    }

    fn counted(pairs: &[(u32, u32)], limit: u32, cores: usize) -> Vec<(u32, u32)> {
        let mut counts: Vec<Counts> = (0..cores).map(|_| Counts::new(0, 1, limit)).collect();
        for (at, &(key, number)) in pairs.iter().enumerate() {
            assert!(counts[at % cores].add(&[key, number]));
        }
        let (ranges, largest) = Counts::finish(&counts, |key, count| [key, count]);
        let numbers = ranges.concat();
        let (pairs, _) = numbers.as_chunks::<2>();
        let rows: Vec<(u32, u32)> = pairs.iter().map(|&[key, count]| (key, count)).collect();
        assert_eq!(largest, rows.iter().map(|row| row.1).max().unwrap_or(0));
        rows
    }

    #[test]
    fn each_key_counts_its_distinct_numbers_once_in_the_keys_order() {
        // Keys in many ranges, a number seen twice by one key, and keys with many numbers.
        let mut pairs = Vec::new();
        let mut state = 7_u64;
        for _ in 0..50_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let key = u32::try_from(state >> 44).expect("20 bits") % 100_000;
            let number = u32::try_from(state >> 58).expect("6 bits");
            pairs.push((key, number));
        }
        pairs.extend((0..40).map(|number| (99_999, number % 30)));
        let expected = by_sorting(&pairs);
        assert_eq!(counted(&pairs, 100_000, 1), expected);
        assert_eq!(counted(&pairs, 100_000, 3), expected);
    }

    #[test]
    fn a_few_keys_spread_over_many_are_counted_by_sorting() {
        let pairs = [(5, 1), (1 << 30, 2), (5, 1), (5, 3), (1 << 29, 0)];
        assert_eq!(counted(&pairs, 1 << 31, 2), by_sorting(&pairs));
    }

    #[test]
    fn distinct_numbers_are_counted_once_however_many_and_wherever_repeated() {
        for numbers in [
            &[][..],
            &[3],
            &[3, 3],
            &[3, 4],
            &[1, 2, 1, 2, 1, 2, 1, 2],
            &[8, 7, 6, 5, 4, 3, 2, 1],
            &[5, 5, 5, 5, 5, 5, 5, 6],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[9, 9, 1, 1, 2, 2, 3, 3, 4, 4, 9],
        ] {
            let mut sorted = numbers.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            let expected = u32::try_from(sorted.len()).expect("few");
            assert_eq!(distinct(&mut numbers.to_vec()), expected, "{numbers:?}");
        }
    }

    #[test]
    fn a_key_past_the_limit_is_not_added() {
        let mut counts = Counts::new(0, 1, 10);
        assert!(counts.add(&[9, 1]));
        assert!(!counts.add(&[10, 1]));
        let (ranges, largest) = Counts::finish(&[counts], |key, count| [count, key]);
        assert_eq!((ranges.concat(), largest), (vec![1, 9], 1));
    }
}
