//! Facts read from text straight into numbers, on every core: what
//! [`crate::InMemoryStorage::load_facts`] reads.
//!
//! The text is split into parts at line breaks, one or more for each core. A core reads a
//! part's rows into numbers: an integer in `0..2^31` is its own number, and the part
//! numbers any other value itself, from `2^31` up. Then the store's dictionary numbers
//! the values every part found, on every core, and each part's rows read those numbers.

use rayon::prelude::*;

use crate::numbers::{Dictionary, Found, NUMBERED, Unnumbered, hash_integer, hash_text};
use crate::table::ColumnRange;

/// What a column of facts holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FactColumn {
    /// An integer, as [`crate::Value::Integer`]: digits, after a `-` if it's negative.
    Integer,
    /// Text, as [`crate::Value::String`]: any but a tab or a line break.
    Symbol,
}

/// Why facts couldn't be read from a text: what's wrong, and on which line.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("line {line}: {problem}")]
pub struct LoadError {
    /// The line, from 1.
    pub line: usize,
    pub problem: String,
}

/// The least a core reads at once: a smaller text is read by fewer cores.
const PART: usize = 1 << 18;

/// The rows of `text`'s lines, as numbers, the values that aren't their own numbered by
/// `dictionary`, and per-column number ranges.
///
/// # Errors
/// If a line doesn't have a column for each of `columns`, separated by tabs, or a column
/// of integers holds something else, or a column of symbols isn't UTF-8.
pub(crate) fn rows(
    dictionary: &mut Dictionary,
    columns: &[FactColumn],
    text: &[u8],
) -> Result<(Vec<u32>, usize, Vec<ColumnRange>), LoadError> {
    let has_symbols = columns.contains(&FactColumn::Symbol);
    let parts = parts(text, has_symbols);
    let base = dictionary.end();
    let read: Vec<Part<'_>> = {
        let dict: &Dictionary = &*dictionary;
        parts
            .par_iter()
            .map(|range| read(columns, &text[range.clone()], dict, base))
            .collect::<Result<_, (usize, String)>>()
            // The first error of the text, not of the part that failed first.
            .or_else(|_| first_error(columns, text, &parts, dict, base))?
    };
    let mut found = Vec::with_capacity(read.len());
    let mut numbered = Vec::with_capacity(read.len());
    let mut column_ranges = vec![ColumnRange::default(); columns.len()];
    let (mut rows, mut total) = (0, 0);
    let mut any_new = false;
    for part in read {
        rows += part.rows;
        for (merged, range) in column_ranges.iter_mut().zip(part.column_ranges) {
            merged.merge(range);
        }
        total += part.numbers.len();
        any_new |= !part.found.is_empty();
        found.push(part.found);
        numbered.push(part.numbers);
    }
    let map = any_new.then(|| dictionary.number_found(&found));

    // Single-pass parallel copy (+ remap for any newly interned values >= `base`).
    if numbered.len() == 1 {
        let mut only = numbered.pop().expect("one part");
        if let Some(map) = &map {
            let local_map = &map[0];
            for number in &mut only {
                if *number >= base {
                    *number = local_map[(*number - base) as usize];
                }
            }
        }
        return Ok((only, rows, column_ranges));
    }

    let mut all = vec![0_u32; total];
    let mut slices = Vec::with_capacity(numbered.len());
    let mut rest = all.as_mut_slice();
    for part in &numbered {
        let (slice, after) = rest.split_at_mut(part.len());
        slices.push(slice);
        rest = after;
    }
    if let Some(map) = &map {
        slices
            .into_par_iter()
            .zip(&numbered)
            .zip(map)
            .for_each(|((dst, src), local_map)| {
                for (out, &number) in dst.iter_mut().zip(src) {
                    *out = if number >= base {
                        local_map[(number - base) as usize]
                    } else {
                        number
                    };
                }
            });
    } else {
        slices
            .into_par_iter()
            .zip(&numbered)
            .for_each(|(dst, src)| dst.copy_from_slice(src));
    }
    Ok((all, rows, column_ranges))
}

/// The ranges of `text` its cores read: whole lines, at least [`PART`] bytes each but the
/// last, a few for each core (fewer chunks for symbol files to reduce cross-part duplicate
/// interning while keeping every core busy).
fn parts(text: &[u8], has_symbols: bool) -> Vec<std::ops::Range<usize>> {
    let cores = rayon::current_num_threads();
    let per_core = if has_symbols { 2 } else { 4 };
    let size = (text.len() / (cores * per_core)).max(PART);
    let mut parts = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + size).min(text.len());
        if end < text.len() {
            end = text[end..]
                .iter()
                .position(|&byte| byte == b'\n')
                .map_or(text.len(), |at| end + at + 1);
        }
        parts.push(start..end);
        start = end;
    }
    parts
}

/// The line `at`, a position in `text`, is on, from 1.
fn line_at(text: &[u8], at: usize) -> usize {
    text[..at].iter().filter(|&&byte| byte == b'\n').count() + 1
}

/// The first error in `text`'s parts, which one of them has.
fn first_error<T>(
    columns: &[FactColumn],
    text: &[u8],
    parts: &[std::ops::Range<usize>],
    dictionary: &Dictionary,
    base: u32,
) -> Result<T, LoadError> {
    for range in parts {
        if let Err((at, problem)) = read(columns, &text[range.clone()], dictionary, base) {
            return Err(LoadError {
                line: line_at(text, range.start + at),
                problem,
            });
        }
    }
    unreachable!("a part of the text has an error")
}

/// A part of a text, read.
struct Part<'t> {
    /// Its rows: a number below [`NUMBERED`] is the integer it is; `NUMBERED..base` is an
    /// already-interned dictionary entry; `base..` is a value new to the dictionary, stored
    /// in `found` at `number - base`.
    numbers: Vec<u32>,
    rows: usize,
    found: Found<'t>,
    /// Per-column bounds and dictionary-number flags.
    column_ranges: Vec<ColumnRange>,
}

/// The rows of `text`, whole lines: or where in it a line goes wrong, and how.
fn read<'t>(
    columns: &[FactColumn],
    text: &'t [u8],
    dictionary: &Dictionary,
    base: u32,
) -> Result<Part<'t>, (usize, String)> {
    let dict_has_entries = !dictionary.is_empty();
    let symbols = columns
        .iter()
        .filter(|&&column| column == FactColumn::Symbol)
        .count();
    // Estimate new symbols conservatively when the dictionary is already populated.
    let found_cap = if symbols == 0 {
        0
    } else if dict_has_entries {
        (text.len() / 64 * symbols / columns.len().max(1)).min(65_536)
    } else {
        text.len() / 16 * symbols / columns.len().max(1)
    };
    let mut part = Part {
        numbers: Vec::with_capacity(text.len() / 6),
        rows: 0,
        found: Found::with_capacity(found_cap),
        column_ranges: vec![ColumnRange::default(); columns.len()],
    };
    let mut at = 0;
    while at < text.len() {
        let line = at;
        for (column, kind) in columns.iter().enumerate() {
            let last = column + 1 == columns.len();
            let number = match kind {
                FactColumn::Integer => {
                    let number =
                        integer(text, &mut at, &mut part, dictionary, dict_has_entries, base)
                            .ok_or_else(|| {
                                (line, "a column of integers holds something else".to_owned())
                            })?;
                    part.column_ranges[column].record(number);
                    number
                }
                FactColumn::Symbol => {
                    let start = at;
                    let slice = &text[at..];
                    let rel = slice
                        .iter()
                        .position(|&byte| byte == b'\t' || byte == b'\n')
                        .unwrap_or(slice.len());
                    at += rel;
                    let mut end = at;
                    if last && end > start && text[end - 1] == b'\r' {
                        end -= 1;
                    }
                    let symbol = std::str::from_utf8(&text[start..end])
                        .map_err(|_| (line, "a symbol isn't UTF-8".to_owned()))?;
                    part.column_ranges[column].has_numbered = true;
                    let unnumbered = Unnumbered::text(symbol);
                    let hash = hash_text(symbol);
                    if dict_has_entries
                        && let Some(existing) = dictionary.find_unnumbered(hash, unnumbered)
                    {
                        existing
                    } else {
                        part.found.number_from(base, unnumbered, hash)
                    }
                }
            };
            part.numbers.push(number);
            let separator = text.get(at).copied();
            match (last, separator) {
                (false, Some(b'\t')) => at += 1,
                (true, None) => {}
                (true, Some(b'\n')) => at += 1,
                (true, Some(b'\r')) if text.get(at + 1) == Some(&b'\n') => at += 2,
                (false, _) => return Err((line, too_few(columns.len(), column + 1))),
                (true, Some(_)) => {
                    return Err((line, format!("more than {} columns", columns.len())));
                }
            }
        }
        if columns.is_empty() {
            at = text[at..]
                .iter()
                .position(|&byte| byte == b'\n')
                .map_or(text.len(), |end| at + end + 1);
        }
        part.rows += 1;
    }
    Ok(part)
}

fn too_few(expected: usize, found: usize) -> String {
    format!("{found} columns, not {expected}")
}

/// Reads an integer at `at` of `text`: its number, which `part` gives it if it isn't its
/// own. `None` if there's no integer at `at`, or one too large for 64 bits.
#[inline]
fn integer<'t>(
    text: &'t [u8],
    at: &mut usize,
    part: &mut Part<'t>,
    dictionary: &Dictionary,
    dict_has_entries: bool,
    base: u32,
) -> Option<u32> {
    let bytes = &text[*at..];
    let first = *bytes.first()?;
    let (negative, digits) = if first == b'-' {
        (true, &bytes[1..])
    } else {
        (false, bytes)
    };
    let mut value: u64 = 0;
    let mut consumed = 0;
    // Up to 18 decimal digits cannot overflow u64 (`999_999_999_999_999_999 < u64::MAX / 10`).
    let fast_limit = digits.len().min(18);
    while consumed < fast_limit {
        let digit = digits[consumed].wrapping_sub(b'0');
        if digit > 9 {
            break;
        }
        value = value * 10 + u64::from(digit);
        consumed += 1;
    }
    if consumed == 18 {
        while consumed < digits.len() {
            let digit = digits[consumed].wrapping_sub(b'0');
            if digit > 9 {
                break;
            }
            value = value.checked_mul(10)?.checked_add(u64::from(digit))?;
            consumed += 1;
        }
    }
    if consumed == 0 {
        return None;
    }
    *at += usize::from(negative) + consumed;
    if !negative && value < u64::from(NUMBERED) {
        // Below 2^31: fits.
        #[allow(clippy::cast_possible_truncation)]
        return Some(value as u32);
    }
    let integer = if negative {
        0_i64.checked_sub_unsigned(value)?
    } else {
        i64::try_from(value).ok()?
    };
    let unnumbered = Unnumbered::Integer(integer);
    let hash = hash_integer(integer);
    if dict_has_entries && let Some(existing) = dictionary.find_unnumbered(hash, unnumbered) {
        return Some(existing);
    }
    Some(part.found.number_from(base, unnumbered, hash))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Value;

    fn load(columns: &[FactColumn], text: &str) -> Result<(Vec<Value>, usize), LoadError> {
        let mut dictionary = Dictionary::default();
        let (numbers, rows, ranges) = rows(&mut dictionary, columns, text.as_bytes())?;
        let bound = ranges.iter().map(|range| range.bound).max().unwrap_or(0);
        let values = numbers
            .iter()
            .map(|&number| {
                if number < NUMBERED {
                    assert!(number < bound, "below the bound");
                    Value::integer(i64::from(number))
                } else {
                    dictionary.value(number).expect("numbered").clone()
                }
            })
            .collect();
        Ok((values, rows))
    }

    #[test]
    fn each_line_is_a_row_of_its_columns() {
        use FactColumn::{Integer, Symbol};
        let (values, rows) = load(&[Integer, Symbol], "1\tone\n-2\ttwo words\r\n3\t\n").unwrap();
        assert_eq!(rows, 3);
        assert_eq!(
            values,
            [
                Value::integer(1),
                Value::string("one"),
                Value::integer(-2),
                Value::string("two words"),
                Value::integer(3),
                Value::string(""),
            ]
        );
        let (values, _) = load(&[Integer], &format!("{}\n{}", i64::MAX, 1_u64 << 31)).unwrap();
        assert_eq!(values, [Value::integer(i64::MAX), Value::integer(1 << 31)]);
    }

    #[test]
    fn a_line_that_isnt_a_row_is_an_error_with_its_number() {
        use FactColumn::{Integer, Symbol};
        let error = |columns: &[FactColumn], text: &str| load(columns, text).unwrap_err();
        assert_eq!(error(&[Integer, Integer], "1\t2\n3\n").line, 2);
        assert_eq!(error(&[Integer], "1\n2\t3\n").line, 2);
        assert_eq!(error(&[Integer], "1\nx\n").line, 2);
        assert_eq!(
            error(&[Integer], "1\n\n").line,
            2,
            "an empty line has no integer"
        );
        assert_eq!(error(&[Integer], "99999999999999999999\n").line, 1);
        assert_eq!(error(&[Symbol, Integer], "a\t-\n").line, 1);
    }

    #[test]
    fn a_text_read_by_every_core_is_read_as_one_would() {
        use FactColumn::{Integer, Symbol};
        let lines = 200_000;
        let text: String = (0..lines)
            .map(|n| format!("{}\tsym{}\t{}\n", n % 977, n % 5003, -(n as i64)))
            .collect();
        assert!(parts(text.as_bytes(), true).len() > 1, "read in parts");
        let (values, rows) = load(&[Integer, Symbol, Integer], &text).unwrap();
        assert_eq!(rows, lines);
        for (n, row) in values.chunks(3).enumerate() {
            let expected = [
                Value::integer((n % 977) as i64),
                Value::string(format!("sym{}", n % 5003)),
                Value::integer(-(n as i64)),
            ];
            assert_eq!(row, expected, "line {}", n + 1);
        }
        let broken = text.replacen("sym4", "sym\t4", 1) + "1\tx\n";
        let error = load(&[Integer, Symbol, Integer], &broken).unwrap_err();
        assert_eq!(error.line, 5, "the first line that's wrong");
    }

    #[test]
    fn subsequent_loads_reuse_populated_dictionary_across_existing_and_new_symbols() {
        use FactColumn::Symbol;
        let mut dictionary = Dictionary::default();
        let first_text: String = (0..50_000)
            .map(|n| format!("sym{}\tfile{}\n", n % 4000, n % 500))
            .collect();
        let (first_nums, first_rows, _) =
            rows(&mut dictionary, &[Symbol, Symbol], first_text.as_bytes()).unwrap();
        assert_eq!(first_rows, 50_000);

        // Second load mixes already-interned symbols and newly introduced symbols across parts.
        let second_text: String = (0..80_000)
            .map(|n| {
                if n % 10 == 0 {
                    format!("brand_new_{}\tfile{}\n", n, n % 500)
                } else {
                    format!("sym{}\tfile{}\n", n % 4000, n % 500)
                }
            })
            .collect();
        let (second_nums, second_rows, _) =
            rows(&mut dictionary, &[Symbol, Symbol], second_text.as_bytes()).unwrap();
        assert_eq!(second_rows, 80_000);
        // Existing symbols keep the exact IDs from the first load.
        assert_eq!(second_nums[2], first_nums[2]);
        assert_eq!(second_nums[3], first_nums[3]);
        // New symbols decode back to their exact strings.
        assert_eq!(
            dictionary.value(second_nums[0]),
            Some(&Value::string("brand_new_0"))
        );
        assert_eq!(
            dictionary.value(second_nums[20]),
            Some(&Value::string("brand_new_10"))
        );
    }
}
