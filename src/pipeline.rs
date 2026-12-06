//! Bodies run over numbers, a batch of rows at a time.
//!
//! A plan's steps ([`crate::body::Plan`]) become operations over rows of numbers
//! ([`crate::numbers`]). Each operation reads the batches the one before it writes and
//! writes batches of its own: a join, a row for each row of its relation that agrees with
//! each it reads; a negation or a test, the rows that pass it. A row holds only the slots
//! something after it reads. A full batch goes on to the next operation, and the last
//! operation's go to a sink, so a body's solutions come in the order a depth-first run
//! finds them, and the interpreter's dispatch is paid once a batch rather than once a row.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use crate::body::{self, Arg, Plan, Step};
use crate::builtins::Known;
use crate::numbers::Numbering;
use crate::table::{Each, Grouped, Rows, Stored, Table, ones};
use crate::{BinaryOperator, BinaryRelation, Error, OperatorOutcome, Result, Value};

/// How many numbers a batch holds: its rows fit the nearest cache.
const BATCH_NUMBERS: usize = 4096;

/// Where an atom's rows are.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Relation {
    /// A store's relation, by its position among the evaluation's.
    Store(usize),
    /// A relation an earlier stratum derived, by its number: complete.
    Complete(usize),
    /// A relation of the stratum being evaluated, by its number: it grows each round.
    Growing(usize),
    /// None: no relation has rows of the atom.
    Nothing,
}

/// What a pipeline is built against: where each atom's rows are, and what finds them.
// semguard: -rust/single-impl-trait -- a pipeline reads relations through it, so it doesn't depend on dense, which runs pipelines
pub(crate) trait Relations {
    fn numbering(&self) -> &Numbering;
    /// Where the rows of `atom` are.
    fn relation(&mut self, atom: &body::Atom) -> Relation;
    /// The rows of a store's or a complete relation, grouped by `columns`.
    fn grouped(&mut self, relation: Relation, columns: &[usize]) -> Arc<Grouped>;
    /// The index of the chains by `columns` of the growing relation `number`.
    fn chained(&mut self, number: usize, columns: &[usize]) -> usize;
    /// Whether the growing relation `number` keeps its rows as a matrix of bits, and if
    /// so, whether it is transposed (row = column 1, bit = column 0).
    fn matrix(&self, number: usize) -> Option<bool>;
}

/// What a pipeline runs over: the relations it reads, which don't change while it runs.
pub(crate) struct Context<'a> {
    pub(crate) store: &'a [Arc<Stored>],
    pub(crate) tables: &'a [Table],
    /// The rows the last round added to the relation the delta atom reads.
    pub(crate) delta: Range<usize>,
    pub(crate) numbering: &'a Numbering,
}

/// Rows of numbers, `width` each, one after another.
pub(crate) struct Batch {
    width: usize,
    numbers: Vec<u32>,
    len: usize,
    capacity: usize,
}

impl Batch {
    fn new(width: usize) -> Self {
        let capacity = (BATCH_NUMBERS / width.max(1)).max(64);
        Self {
            width,
            numbers: Vec::with_capacity(capacity * width),
            len: 0,
            capacity,
        }
    }

    /// One row of no slots: what a body's first step reads.
    fn unit() -> Self {
        let mut unit = Self::new(0);
        unit.len = 1;
        unit
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Each row, in order.
    pub(crate) fn rows(&self) -> Each<'_> {
        Each::new(&self.numbers, self.width, self.len)
    }

    /// Adds a row of `input`'s numbers at `carry`, then `read`'s at `take`.
    #[inline]
    fn push(&mut self, input: &[u32], carry: &[usize], read: &[u32], take: &[usize]) {
        self.numbers.extend(carry.iter().map(|&at| input[at]));
        self.numbers.extend(take.iter().map(|&column| read[column]));
        self.len += 1;
    }

    #[inline]
    fn push_grouped(
        &mut self,
        input: &[u32],
        carry: &[usize],
        key: &[u32],
        payload: &[u32],
        take: &[GroupedCol],
    ) {
        self.numbers.extend(carry.iter().map(|&at| input[at]));
        self.numbers
            .extend(take.iter().map(|&col| col.get(key, payload)));
        self.len += 1;
    }

    #[inline]
    fn push_pair(&mut self, a: u32, b: u32) {
        self.numbers.push(a);
        self.numbers.push(b);
        self.len += 1;
    }

    #[inline]
    fn push_triple(&mut self, a: u32, b: u32, c: u32) {
        self.numbers.push(a);
        self.numbers.push(b);
        self.numbers.push(c);
        self.len += 1;
    }

    fn is_full(&self) -> bool {
        self.len >= self.capacity
    }

    /// How many more rows it holds before it's full.
    fn room(&self) -> usize {
        self.capacity.saturating_sub(self.len)
    }

    /// Adds `count` rows, `numbers` one after another, each as wide as it is.
    fn extend(&mut self, numbers: &[u32], count: usize) {
        debug_assert_eq!(numbers.len(), count * self.width, "whole rows");
        self.numbers.extend_from_slice(numbers);
        self.len += count;
    }

    fn clear(&mut self) {
        self.numbers.clear();
        self.len = 0;
    }
}

/// A batch for each operation of a pipeline, empty between runs: reused by the runs of one
/// core.
pub(crate) struct Batches(Vec<Batch>);

/// Hands a full batch on: to the next operation, or to the sink.
type Flush<'f> = dyn FnMut(&Batch) -> Result<()> + 'f;

/// Where a number of a key comes from.
#[derive(Clone)]
enum Part {
    /// The number at a position of the row read.
    Position(usize),
    /// A constant's.
    Number(u32),
    /// An expression's value's: none, if no value has a number, and then no row has it.
    Computed(Expr),
}

impl Part {
    #[inline]
    fn number(&self, row: &[u32], numbering: &Numbering) -> Option<u32> {
        match self {
            Self::Position(at) => Some(row[*at]),
            Self::Number(number) => Some(*number),
            Self::Computed(expr) => match expr.eval(row, numbering) {
                Evaluated::Value(value) => numbering.find(&value),
                Evaluated::NoResult | Evaluated::Ungrounded => None,
            },
        }
    }
}

/// The numbers of a key, from `row`: `false` if one has none, so no row has the key.
#[inline]
fn fill(parts: &[Part], row: &[u32], numbering: &Numbering, key: &mut Vec<u32>) -> bool {
    key.clear();
    for part in parts {
        match part.number(row, numbering) {
            Some(number) => key.push(number),
            None => return false,
        }
    }
    true
}

/// An expression over a row's numbers, read as values.
#[derive(Clone)]
enum Expr {
    Position(usize),
    Constant(Value),
    /// `_`, where a builtin reads a value: an error, if it's ever evaluated.
    Wildcard,
    Op {
        operator: BinaryOperator,
        left: Box<Expr>,
        right: Box<Expr>,
    },
}

enum Evaluated<'v> {
    Value(Cow<'v, Value>),
    NoResult,
    Ungrounded,
}

impl Expr {
    fn eval<'v>(&'v self, row: &[u32], numbering: &'v Numbering) -> Evaluated<'v> {
        match self {
            Self::Position(at) => Evaluated::Value(numbering.value(row[*at])),
            Self::Constant(value) => Evaluated::Value(Cow::Borrowed(value)),
            Self::Wildcard => Evaluated::Ungrounded,
            Self::Op {
                operator,
                left,
                right,
            } => match (left.eval(row, numbering), right.eval(row, numbering)) {
                (Evaluated::NoResult, _) | (_, Evaluated::NoResult) => Evaluated::NoResult,
                (Evaluated::Ungrounded, _) | (_, Evaluated::Ungrounded) => Evaluated::Ungrounded,
                (Evaluated::Value(left), Evaluated::Value(right)) => {
                    match operator.evaluate(&left, &right) {
                        OperatorOutcome::Value(value) => Evaluated::Value(Cow::Owned(value)),
                        OperatorOutcome::NoResult => Evaluated::NoResult,
                    }
                }
            },
        }
    }
}

/// How an operation reads its relation's rows.
enum Read {
    /// None: a constant of the atom no row has, or no relation.
    Nothing,
    /// Every row of a store's relation.
    Store(usize),
    /// Every row of a complete derived relation.
    Complete(usize),
    /// A key's rows of a store's or a complete relation.
    Grouped(Arc<Grouped>),
    /// A growing relation's rows: the last round's, or every one before this round.
    Growing { number: usize, delta: bool },
    /// A key's rows of a growing relation, by its chains.
    Chained {
        number: usize,
        chains: usize,
        delta: bool,
    },
    /// The rows of a growing relation kept as a matrix that have a first number: its row's
    /// bits, the last round's or every one before this round; if `changed`, only those
    /// whose second number's own row the last round added to.
    Row {
        number: usize,
        delta: bool,
        changed: bool,
    },
    /// Whether a growing relation kept as a matrix has a row: its bit.
    Bit { number: usize, delta: bool },
    /// The first numbers of the rows the last round added to a growing relation kept as a
    /// matrix, each once: of rows whose other numbers nothing reads.
    Keys { number: usize },
}

impl Read {
    /// Hands `each` the rows that have `key`, until it says to stop.
    #[inline]
    fn each(
        &self,
        key: &[u32],
        context: &Context<'_>,
        each: &mut impl FnMut(&[u32]) -> Result<bool>,
    ) -> Result<()> {
        let growing = |number: usize, delta: bool| {
            let table = &context.tables[number];
            let range = if delta {
                context.delta.clone()
            } else {
                0..table.len()
            };
            (table, range)
        };
        match self {
            Self::Nothing => {}
            Self::Store(at) => {
                let rows = context.store[*at].rows();
                for row in rows.each(0..rows.len()) {
                    if each(row)? {
                        break;
                    }
                }
            }
            Self::Complete(number) => {
                let rows = context.tables[*number].rows();
                for row in rows.each(0..rows.len()) {
                    if each(row)? {
                        break;
                    }
                }
            }
            Self::Grouped(_) => {
                unreachable!("grouped reads are handled via payload-only accessors")
            }
            Self::Growing { number, delta } => {
                let (table, range) = growing(*number, *delta);
                for row in table.rows().each(range) {
                    if each(row)? {
                        break;
                    }
                }
            }
            Self::Chained {
                number,
                chains,
                delta,
            } => {
                let (table, range) = growing(*number, *delta);
                let rows = table.rows();
                for at in table.chains(*chains).walk(rows, key, range) {
                    if each(rows.row(at))? {
                        break;
                    }
                }
            }
            Self::Row {
                number,
                delta,
                changed,
            } => {
                let matrix = context.tables[*number]
                    .as_matrix()
                    .expect("a relation read by its rows' bits keeps them");
                let Some(row) = matrix.row_of(key[0]) else {
                    return Ok(());
                };
                let words = if *delta {
                    match matrix.delta_row(row) {
                        Some(words) => words,
                        None => return Ok(()),
                    }
                } else {
                    matrix.row(row)
                };
                let transposed = matrix.transposed();
                let mut read = if transposed { [0, key[0]] } else { [key[0], 0] };
                let bit_col = usize::from(!transposed);
                if *changed {
                    let masked = words.iter().zip(matrix.changed_columns());
                    for (at, (&word, &mask)) in masked.enumerate() {
                        let mut word = word & mask;
                        while word != 0 {
                            read[bit_col] =
                                matrix.column_number(at * 64 + word.trailing_zeros() as usize);
                            word &= word - 1;
                            if each(&read)? {
                                return Ok(());
                            }
                        }
                    }
                    return Ok(());
                }
                for bit in ones(words) {
                    read[bit_col] = matrix.column_number(bit);
                    if each(&read)? {
                        break;
                    }
                }
            }
            Self::Bit { number, delta } => {
                let matrix = context.tables[*number]
                    .as_matrix()
                    .expect("a relation read by its rows' bits keeps them");
                if matrix.has(key, *delta) {
                    each(key)?;
                }
            }
            Self::Keys { number } => {
                let matrix = context.tables[*number]
                    .as_matrix()
                    .expect("a relation read by its rows' bits keeps them");
                let transposed = matrix.transposed();
                for number in matrix.changed_numbers() {
                    // The carried column, which nothing reads, is any.
                    let row = if transposed { [0, number] } else { [number, 0] };
                    if each(&row)? {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    /// The rows it reads, if it reads them in order, whatever the key: a relation's, or a
    /// range of a growing one's.
    fn scan<'a>(&self, context: &Context<'a>) -> Option<(&'a Rows, Range<usize>)> {
        match self {
            Self::Store(at) => {
                let rows = context.store[*at].rows();
                Some((rows, 0..rows.len()))
            }
            Self::Complete(number) => {
                let rows = context.tables[*number].rows();
                Some((rows, 0..rows.len()))
            }
            Self::Growing { number, delta } => {
                let table = &context.tables[*number];
                let range = if *delta {
                    context.delta.clone()
                } else {
                    0..table.len()
                };
                Some((table.rows(), range))
            }
            Self::Nothing
            | Self::Grouped(_)
            | Self::Chained { .. }
            | Self::Row { .. }
            | Self::Bit { .. }
            | Self::Keys { .. } => None,
        }
    }

    /// Whether a row has `key`.
    fn any(&self, key: &[u32], context: &Context<'_>) -> Result<bool> {
        if let Self::Grouped(grouped) = self {
            return Ok(grouped.contains(key));
        }
        let mut found = false;
        self.each(key, context, &mut |_| {
            found = true;
            Ok(true)
        })?;
        Ok(found)
    }
}

/// Where a column of a [`Grouped`] relation lives: either in the lookup `key` or in the
/// stored non-key `payload`.
#[derive(Clone, Copy)]
enum GroupedCol {
    Key(usize),
    Payload(usize),
}

impl GroupedCol {
    fn resolve(grouped: &Grouped, column: usize) -> Self {
        if let Some(at) = grouped.columns().iter().position(|&c| c == column) {
            Self::Key(at)
        } else {
            let at = grouped
                .payload_columns()
                .iter()
                .position(|&c| c == column)
                .expect("every column of a grouped relation is a key or payload column");
            Self::Payload(at)
        }
    }

    #[inline]
    fn get(self, key: &[u32], payload: &[u32]) -> u32 {
        match self {
            Self::Key(at) => key[at],
            Self::Payload(at) => payload[at],
        }
    }
}

/// The rows of each row read and each row of a relation that agrees with it.
struct Join {
    read: Read,
    /// The numbers it reads its relation by, in the order of their columns.
    key: Vec<Part>,
    /// Columns that must hold the number an earlier column of the same row does:
    /// `(column, earlier)`.
    same: Vec<(usize, usize)>,
    /// The positions of the row read that go on, in order.
    carry: Vec<usize>,
    /// The columns of the relation's row that go on, after them.
    take: Vec<usize>,
    /// Pre-resolved `same` pairs for payload-only [`Read::Grouped`] lookups.
    grouped_same: Vec<(GroupedCol, GroupedCol)>,
    /// Pre-resolved `take` columns for payload-only [`Read::Grouped`] lookups.
    grouped_take: Vec<GroupedCol>,
    /// Nothing after it reads what it binds: one row that agrees is enough.
    exists: bool,
}

impl Join {
    fn run(
        &self,
        input: &Batch,
        out: &mut Batch,
        context: &Context<'_>,
        flush: &mut Flush<'_>,
    ) -> Result<()> {
        if let Read::Grouped(grouped) = &self.read {
            return self.run_grouped(grouped, input, out, context, flush);
        }
        let mut key = Vec::with_capacity(self.key.len());
        for row in input.rows() {
            if !fill(&self.key, row, context.numbering, &mut key) {
                continue;
            }
            self.read.each(&key, context, &mut |read| {
                if !self
                    .same
                    .iter()
                    .all(|&(at, earlier)| read[at] == read[earlier])
                {
                    return Ok(false);
                }
                out.push(row, &self.carry, read, &self.take);
                if out.is_full() {
                    flush(out)?;
                    out.clear();
                }
                Ok(self.exists)
            })?;
        }
        if out.len() > 0 {
            flush(out)?;
            out.clear();
        }
        Ok(())
    }

    fn run_grouped(
        &self,
        grouped: &Grouped,
        input: &Batch,
        out: &mut Batch,
        context: &Context<'_>,
        flush: &mut Flush<'_>,
    ) -> Result<()> {
        // Fast path: 1-col key from Position, 1-col payload, single payload take, no `same`.
        if self.same.is_empty()
            && !self.exists
            && grouped.payload_width() == 1
            && let [Part::Position(k_pos)] = self.key.as_slice()
            && let [GroupedCol::Payload(0)] = self.grouped_take.as_slice()
        {
            match self.carry.as_slice() {
                [] => {
                    for row in input.rows() {
                        let mut vals = grouped.lookup_payload_1(row[*k_pos]);
                        while !vals.is_empty() {
                            let take = vals.len().min(out.room().max(1));
                            out.extend(&vals[..take], take);
                            vals = &vals[take..];
                            if out.is_full() {
                                flush(out)?;
                                out.clear();
                            }
                        }
                    }
                }
                [c0] => {
                    let c0 = *c0;
                    for row in input.rows() {
                        let a = row[c0];
                        for &b in grouped.lookup_payload_1(row[*k_pos]) {
                            out.push_pair(a, b);
                            if out.is_full() {
                                flush(out)?;
                                out.clear();
                            }
                        }
                    }
                }
                [c0, c1] => {
                    let (c0, c1) = (*c0, *c1);
                    for row in input.rows() {
                        let (a, b) = (row[c0], row[c1]);
                        for &c in grouped.lookup_payload_1(row[*k_pos]) {
                            out.push_triple(a, b, c);
                            if out.is_full() {
                                flush(out)?;
                                out.clear();
                            }
                        }
                    }
                }
                _ => {
                    for row in input.rows() {
                        for &val in grouped.lookup_payload_1(row[*k_pos]) {
                            out.push_grouped(row, &self.carry, &[], &[val], &self.grouped_take);
                            if out.is_full() {
                                flush(out)?;
                                out.clear();
                            }
                        }
                    }
                }
            }
            if out.len() > 0 {
                flush(out)?;
                out.clear();
            }
            return Ok(());
        }

        let pw = grouped.payload_width();
        let mut key = Vec::with_capacity(self.key.len());
        for row in input.rows() {
            if !fill(&self.key, row, context.numbering, &mut key) {
                continue;
            }
            if pw == 0 {
                let count = if self.exists {
                    usize::from(grouped.contains(&key))
                } else {
                    grouped.count(&key)
                };
                if count > 0
                    && self
                        .grouped_same
                        .iter()
                        .all(|&(at, earlier)| at.get(&key, &[]) == earlier.get(&key, &[]))
                {
                    for _ in 0..count {
                        out.push_grouped(row, &self.carry, &key, &[], &self.grouped_take);
                        if out.is_full() {
                            flush(out)?;
                            out.clear();
                        }
                    }
                }
                continue;
            }
            let payload = grouped.lookup_payload(&key);
            for p_row in payload.chunks_exact(pw) {
                if !self
                    .grouped_same
                    .iter()
                    .all(|&(at, earlier)| at.get(&key, p_row) == earlier.get(&key, p_row))
                {
                    continue;
                }
                out.push_grouped(row, &self.carry, &key, p_row, &self.grouped_take);
                if out.is_full() {
                    flush(out)?;
                    out.clear();
                }
                if self.exists {
                    break;
                }
            }
        }
        if out.len() > 0 {
            flush(out)?;
            out.clear();
        }
        Ok(())
    }

    /// The rows of `rows` in `range` that agree with it, as the first operation, which
    /// reads one row of no slots: a part of what it reads, for one core.
    fn scan(
        &self,
        rows: &Rows,
        range: Range<usize>,
        out: &mut Batch,
        flush: &mut Flush<'_>,
    ) -> Result<()> {
        let whole = self.same.is_empty()
            && !self.exists
            && self.take.len() == rows.arity()
            && self
                .take
                .iter()
                .enumerate()
                .all(|(at, &column)| at == column);
        if whole {
            // Each row goes on as it is: as many at once as a batch holds.
            let mut start = range.start;
            while start < range.end {
                let end = (start + out.room().max(1)).min(range.end);
                out.extend(rows.numbers(start..end), end - start);
                if out.is_full() {
                    flush(out)?;
                    out.clear();
                }
                start = end;
            }
        } else {
            self.scan_rows(rows, range, out, flush)?;
        }
        if out.len() > 0 {
            flush(out)?;
            out.clear();
        }
        Ok(())
    }

    /// [`Join::scan`], a row at a time.
    fn scan_rows(
        &self,
        rows: &Rows,
        range: Range<usize>,
        out: &mut Batch,
        flush: &mut Flush<'_>,
    ) -> Result<()> {
        for read in rows.each(range) {
            if !self
                .same
                .iter()
                .all(|&(at, earlier)| read[at] == read[earlier])
            {
                continue;
            }
            out.push(&[], &[], read, &self.take);
            if out.is_full() {
                flush(out)?;
                out.clear();
            }
            if self.exists {
                break;
            }
        }
        Ok(())
    }
}

/// The rows read that no row of a relation agrees with.
struct Not {
    read: Read,
    key: Vec<Part>,
    carry: Vec<usize>,
}

impl Not {
    fn run(
        &self,
        input: &Batch,
        out: &mut Batch,
        context: &Context<'_>,
        flush: &mut Flush<'_>,
    ) -> Result<()> {
        if let Read::Grouped(grouped) = &self.read
            && let [Part::Position(k_pos)] = self.key.as_slice()
        {
            let k_pos = *k_pos;
            for row in input.rows() {
                if grouped.contains_1(row[k_pos]) {
                    continue;
                }
                out.push(row, &self.carry, &[], &[]);
                if out.is_full() {
                    flush(out)?;
                    out.clear();
                }
            }
            if out.len() > 0 {
                flush(out)?;
                out.clear();
            }
            return Ok(());
        }
        let mut key = Vec::with_capacity(self.key.len());
        for row in input.rows() {
            let found = fill(&self.key, row, context.numbering, &mut key)
                && self.read.any(&key, context)?;
            if found {
                continue;
            }
            out.push(row, &self.carry, &[], &[]);
            if out.is_full() {
                flush(out)?;
                out.clear();
            }
        }
        if out.len() > 0 {
            flush(out)?;
            out.clear();
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum StringCheck {
    StartsWith,
    EndsWith,
    Contains,
}

impl StringCheck {
    #[inline]
    fn matches(self, haystack: &str, needle: &str) -> bool {
        match self {
            Self::StartsWith => haystack.starts_with(needle),
            Self::EndsWith => haystack.ends_with(needle),
            Self::Contains => haystack.contains(needle),
        }
    }
}

/// What a test checks of its two sides.
enum Check {
    /// That they're the same value: their numbers are the same.
    Same,
    /// That they're different values.
    Different,
    /// Whether the left side, a string, matches a pattern compiled once (`negated:
    /// false`), or doesn't. `None` if the pattern isn't a regex, which nothing matches.
    Regex {
        regex: Option<regex::Regex>,
        negated: bool,
    },
    /// Builtin string match (`startsWith`, `endsWith`, `contains`, and negated forms)
    /// evaluated directly on dictionary string slices with zero heap allocation.
    StringMatch { kind: StringCheck, negated: bool },
    /// What the relation says.
    Relation(BinaryRelation),
}

/// The rows read that pass a builtin's test.
struct Filter {
    name: String,
    check: Check,
    left: Expr,
    right: Expr,
    carry: Vec<usize>,
}

impl Filter {
    /// The number of a side that is a slot or a constant with one, so a test of sameness
    /// compares numbers: `None` if it's anything else.
    #[inline]
    fn number(side: &Expr, row: &[u32], numbering: &Numbering) -> Option<Option<u32>> {
        match side {
            Expr::Position(at) => Some(Some(row[*at])),
            Expr::Constant(value) => Some(numbering.find(value)),
            Expr::Wildcard | Expr::Op { .. } => None,
        }
    }

    fn holds(&self, row: &[u32], numbering: &Numbering) -> Result<bool> {
        if let Check::Same | Check::Different = self.check
            && let (Some(left), Some(right)) = (
                Self::number(&self.left, row, numbering),
                Self::number(&self.right, row, numbering),
            )
        {
            // A constant without a number is no row's value: it's only the same as itself.
            let same = match (left, right) {
                (Some(left), Some(right)) => left == right,
                (None, None) => self.values_same(row, numbering),
                _ => false,
            };
            return Ok(same == matches!(self.check, Check::Same));
        }
        // Zero-allocation fast path for regex and string prefix/suffix/contains checks
        // directly against dictionary string entries.
        if let Check::Regex { regex, negated } = &self.check
            && let Expr::Position(at) = &self.left
            && !matches!(self.right, Expr::Wildcard | Expr::Op { .. })
        {
            return Ok(numbering
                .with_str(row[*at], |haystack| {
                    let matches = regex.as_ref().is_some_and(|re| re.is_match(haystack));
                    matches != *negated
                })
                .unwrap_or(false));
        }
        if let Check::StringMatch { kind, negated } = self.check {
            match (&self.left, &self.right) {
                (Expr::Position(at), Expr::Constant(Value::String(needle))) => {
                    return Ok(numbering
                        .with_str(row[*at], |haystack| {
                            kind.matches(haystack, needle) != negated
                        })
                        .unwrap_or(false));
                }
                (Expr::Position(left_at), Expr::Position(right_at)) => {
                    return Ok(numbering
                        .with_str(row[*left_at], |haystack| {
                            numbering
                                .with_str(row[*right_at], |needle| {
                                    kind.matches(haystack, needle) != negated
                                })
                                .unwrap_or(false)
                        })
                        .unwrap_or(false));
                }
                (Expr::Constant(Value::String(haystack)), Expr::Position(at)) => {
                    return Ok(numbering
                        .with_str(row[*at], |needle| kind.matches(haystack, needle) != negated)
                        .unwrap_or(false));
                }
                _ => {}
            }
        }
        let (left, right) = match (
            self.left.eval(row, numbering),
            self.right.eval(row, numbering),
        ) {
            (Evaluated::NoResult, _) | (_, Evaluated::NoResult) => return Ok(false),
            (Evaluated::Ungrounded, _) | (_, Evaluated::Ungrounded) => {
                return Err(Error::UngroundedBuiltin {
                    name: self.name.clone(),
                });
            }
            (Evaluated::Value(left), Evaluated::Value(right)) => (left, right),
        };
        Ok(match &self.check {
            Check::Same => left == right,
            Check::Different => left != right,
            Check::Regex { regex, negated } => match left.as_ref() {
                Value::String(haystack) => {
                    let matches = regex.as_ref().is_some_and(|regex| regex.is_match(haystack));
                    matches != *negated
                }
                Value::Integer(_) => false,
            },
            Check::StringMatch { kind, negated } => match (left.as_ref(), right.as_ref()) {
                (Value::String(haystack), Value::String(needle)) => {
                    kind.matches(haystack, needle) != *negated
                }
                _ => false,
            },
            Check::Relation(relation) => relation.evaluate(&left, &right).is_match(),
        })
    }

    fn values_same(&self, row: &[u32], numbering: &Numbering) -> bool {
        match (
            self.left.eval(row, numbering),
            self.right.eval(row, numbering),
        ) {
            (Evaluated::Value(left), Evaluated::Value(right)) => left == right,
            _ => false,
        }
    }

    fn run(
        &self,
        input: &Batch,
        out: &mut Batch,
        context: &Context<'_>,
        flush: &mut Flush<'_>,
    ) -> Result<()> {
        for row in input.rows() {
            if !self.holds(row, context.numbering)? {
                continue;
            }
            out.push(row, &self.carry, &[], &[]);
            if out.is_full() {
                flush(out)?;
                out.clear();
            }
        }
        if out.len() > 0 {
            flush(out)?;
            out.clear();
        }
        Ok(())
    }
}

enum Op {
    Join(Join),
    Not(Not),
    Filter(Filter),
}

/// A plan's steps as operations over rows of numbers.
pub(crate) struct Pipeline {
    ops: Vec<Op>,
    /// The width of each operation's rows.
    widths: Vec<usize>,
    /// Where each slot is in the rows the sink reads, if they hold it.
    positions: Vec<Option<usize>>,
}

/// The slots `step` reads of what steps before it bound.
fn reads(step: &Step) -> Vec<usize> {
    let mut slots = Vec::new();
    match step {
        Step::Scan { atom, .. } | Step::Not(atom) => {
            for arg in &atom.args {
                match arg {
                    Arg::Bound(slot) => slots.push(*slot),
                    Arg::Expr(expr) | Arg::Key(_, expr) => expr.reads(&mut slots),
                    Arg::Const(_) | Arg::Bind(_) | Arg::Same(_) | Arg::Any => {}
                }
            }
        }
        Step::Test { left, right, .. } => {
            left.reads(&mut slots);
            right.reads(&mut slots);
        }
    }
    slots
}

/// Builds a pipeline's operations, one step at a time, over the slots its rows hold.
struct Builder<'b> {
    relations: &'b mut dyn Relations,
    /// The slots of the rows the step being built reads, in order.
    layout: Vec<usize>,
}

impl Builder<'_> {
    fn position(&self, slot: usize) -> usize {
        self.layout
            .iter()
            .position(|&held| held == slot)
            .expect("a slot a step reads is in the rows it reads")
    }

    fn expr(&self, expr: &body::Expr) -> Expr {
        match expr {
            body::Expr::Slot(slot) => Expr::Position(self.position(*slot)),
            body::Expr::Value(value) => Expr::Constant(value.clone()),
            body::Expr::Wildcard => Expr::Wildcard,
            body::Expr::Op {
                operator,
                left,
                right,
            } => Expr::Op {
                operator: operator.clone(),
                left: Box::new(self.expr(left)),
                right: Box::new(self.expr(right)),
            },
        }
    }

    /// A key's part from `expr`: `None` if it's a constant no row has.
    fn part(&self, expr: &body::Expr) -> Option<Part> {
        match expr {
            body::Expr::Slot(slot) => Some(Part::Position(self.position(*slot))),
            body::Expr::Value(value) => self.relations.numbering().find(value).map(Part::Number),
            _ => Some(Part::Computed(self.expr(expr))),
        }
    }

    fn constant(&self, value: &Value) -> Option<Part> {
        self.relations.numbering().find(value).map(Part::Number)
    }

    /// How `atom` is read by `columns`, its known ones: `Nothing` if `nothing`.
    fn read(&mut self, atom: &body::Atom, columns: &[usize], nothing: bool) -> Read {
        if nothing {
            return Read::Nothing;
        }
        match self.relations.relation(atom) {
            Relation::Nothing => Read::Nothing,
            Relation::Store(at) if columns.is_empty() => Read::Store(at),
            Relation::Complete(number) if columns.is_empty() => Read::Complete(number),
            complete @ (Relation::Store(_) | Relation::Complete(_)) => {
                Read::Grouped(self.relations.grouped(complete, columns))
            }
            Relation::Growing(number)
                if atom.delta
                    && self.relations.matrix(number).is_some_and(|transposed| {
                        matches!(
                            (transposed, atom.args.as_slice()),
                            (false, [Arg::Bind(_), Arg::Any]) | (true, [Arg::Any, Arg::Bind(_)])
                        )
                    }) =>
            {
                Read::Keys { number }
            }
            Relation::Growing(number) if columns.is_empty() => Read::Growing {
                number,
                delta: atom.delta,
            },
            Relation::Growing(number)
                if self
                    .relations
                    .matrix(number)
                    .is_some_and(|transposed| columns == [usize::from(transposed)]) =>
            {
                Read::Row {
                    number,
                    delta: atom.delta,
                    changed: false,
                }
            }
            Relation::Growing(number)
                if self.relations.matrix(number).is_some() && columns == [0, 1] =>
            {
                Read::Bit {
                    number,
                    delta: atom.delta,
                }
            }
            Relation::Growing(number) => Read::Chained {
                number,
                chains: self.relations.chained(number, columns),
                delta: atom.delta,
            },
        }
    }

    /// The positions of the rows read that go on, and their slots: those `after` needs.
    fn carry(&self, after: &[bool]) -> (Vec<usize>, Vec<usize>) {
        self.layout
            .iter()
            .enumerate()
            .filter(|&(_, &slot)| after[slot])
            .map(|(at, &slot)| (at, slot))
            .unzip()
    }

    fn join(&mut self, atom: &body::Atom, exists: bool, after: &[bool]) -> Op {
        let (carry, mut layout) = self.carry(after);
        let mut columns = Vec::new();
        let mut key = Vec::new();
        let mut nothing = false;
        let mut same = Vec::new();
        let mut take = Vec::new();
        // The column that first binds each slot this atom binds.
        let mut bound_at: Vec<(usize, usize)> = Vec::new();
        for (column, arg) in atom.args.iter().enumerate() {
            let binds = match arg {
                Arg::Const(value) => {
                    columns.push(column);
                    match self.constant(value) {
                        Some(part) => key.push(part),
                        None => nothing = true,
                    }
                    None
                }
                Arg::Bound(slot) => {
                    columns.push(column);
                    key.push(Part::Position(self.position(*slot)));
                    None
                }
                Arg::Expr(expr) => {
                    columns.push(column);
                    match self.part(expr) {
                        Some(part) => key.push(part),
                        None => nothing = true,
                    }
                    None
                }
                Arg::Key(slot, expr) => {
                    columns.push(column);
                    match self.part(expr) {
                        Some(part) => key.push(part),
                        None => nothing = true,
                    }
                    Some(*slot)
                }
                Arg::Bind(slot) => Some(*slot),
                Arg::Same(slot) => {
                    let earlier = bound_at
                        .iter()
                        .find(|(bound, _)| bound == slot)
                        .map(|&(_, column)| column)
                        .expect("a slot is bound by an earlier column of its atom");
                    same.push((column, earlier));
                    None
                }
                Arg::Any => None,
            };
            if let Some(slot) = binds {
                bound_at.push((slot, column));
                if after[slot] && !layout.contains(&slot) {
                    take.push(column);
                    layout.push(slot);
                }
            }
        }
        let read = self.read(atom, &columns, nothing);
        let (grouped_same, grouped_take) = match &read {
            Read::Grouped(grouped) => (
                same.iter()
                    .map(|&(at, earlier)| {
                        (
                            GroupedCol::resolve(grouped, at),
                            GroupedCol::resolve(grouped, earlier),
                        )
                    })
                    .collect(),
                take.iter()
                    .map(|&col| GroupedCol::resolve(grouped, col))
                    .collect(),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        self.layout = layout;
        Op::Join(Join {
            read,
            key,
            same,
            carry,
            take,
            grouped_same,
            grouped_take,
            exists,
        })
    }

    fn not(&mut self, atom: &body::Atom, after: &[bool]) -> Op {
        let (carry, layout) = self.carry(after);
        let mut columns = Vec::new();
        let mut key = Vec::new();
        let mut nothing = false;
        for (column, arg) in atom.args.iter().enumerate() {
            let part = match arg {
                Arg::Const(value) => self.constant(value),
                Arg::Bound(slot) => Some(Part::Position(self.position(*slot))),
                Arg::Expr(expr) => self.part(expr),
                Arg::Any => continue,
                Arg::Bind(_) | Arg::Same(_) | Arg::Key(..) => {
                    unreachable!("a negated atom binds nothing")
                }
            };
            columns.push(column);
            match part {
                Some(part) => key.push(part),
                None => nothing = true,
            }
        }
        let read = self.read(atom, &columns, nothing);
        self.layout = layout;
        Op::Not(Not { read, key, carry })
    }

    fn filter(
        &mut self,
        name: &str,
        test: &body::Test,
        left: &body::Expr,
        right: &body::Expr,
        after: &[bool],
    ) -> Op {
        let (carry, layout) = self.carry(after);
        let check = match test {
            body::Test::Regex { regex, negated } => Check::Regex {
                regex: regex.clone(),
                negated: *negated,
            },
            body::Test::Relation(relation) => match relation.kind() {
                Known::Equality => Check::Same,
                Known::Inequality => Check::Different,
                Known::StartsWith { negated } => Check::StringMatch {
                    kind: StringCheck::StartsWith,
                    negated,
                },
                Known::EndsWith { negated } => Check::StringMatch {
                    kind: StringCheck::EndsWith,
                    negated,
                },
                Known::Contains { negated } => Check::StringMatch {
                    kind: StringCheck::Contains,
                    negated,
                },
                Known::Opaque | Known::Regex { .. } => Check::Relation(relation.clone()),
            },
        };
        let (left, right) = (self.expr(left), self.expr(right));
        self.layout = layout;
        Op::Filter(Filter {
            name: name.to_owned(),
            check,
            left,
            right,
            carry,
        })
    }
}

impl Pipeline {
    /// `plan`'s steps as operations over numbers, whose rows hold what later steps read and
    /// `sink`, the slots its answers read.
    pub(crate) fn new(plan: &Plan, sink: &[usize], relations: &mut dyn Relations) -> Self {
        let steps: Vec<&Step> = plan.steps().iter().collect();
        Self::of_steps(&steps, plan.slots(), sink, relations)
    }

    /// Makes its last operation, which reads the rows of relation `number`, kept as a
    /// matrix, by their first number, read only those whose second number's row the last
    /// round added to, if that's `slot`'s, which the sink reads: whether it does.
    pub(crate) fn only_changed(&mut self, number: usize, slot: usize, transposed: bool) -> bool {
        let Some(position) = self.positions.get(slot).copied().flatten() else {
            return false;
        };
        let Some(Op::Join(join)) = self.ops.last_mut() else {
            return false;
        };
        let carried_col = usize::from(!transposed);
        let carried = position
            .checked_sub(join.carry.len())
            .and_then(|at| join.take.get(at))
            == Some(&carried_col);
        match &mut join.read {
            Read::Row {
                number: read,
                delta: false,
                changed,
            } if *read == number && carried && join.same.is_empty() => {
                *changed = true;
                true
            }
            _ => false,
        }
    }

    /// [`Pipeline::new`] of some of a plan's steps, the first, over its `slots`.
    pub(crate) fn of_steps(
        steps: &[&Step],
        slots: usize,
        sink: &[usize],
        relations: &mut dyn Relations,
    ) -> Self {
        // What each step's rows must hold: what it and the steps after it read, and the sink.
        let mut needed = vec![vec![false; slots]; steps.len() + 1];
        for &slot in sink {
            needed[steps.len()][slot] = true;
        }
        for (at, step) in steps.iter().enumerate().rev() {
            needed[at] = needed[at + 1].clone();
            for slot in reads(step) {
                needed[at][slot] = true;
            }
        }
        let mut builder = Builder {
            relations,
            layout: Vec::new(),
        };
        let mut ops = Vec::with_capacity(steps.len());
        let mut widths = Vec::with_capacity(steps.len());
        for (at, step) in steps.iter().enumerate() {
            let after = &needed[at + 1];
            ops.push(match step {
                Step::Scan { atom, exists } => builder.join(atom, *exists, after),
                Step::Not(atom) => builder.not(atom, after),
                Step::Test {
                    name,
                    test,
                    left,
                    right,
                } => builder.filter(name, test, left, right, after),
            });
            widths.push(builder.layout.len());
        }
        let positions = (0..slots)
            .map(|slot| builder.layout.iter().position(|&held| held == slot))
            .collect();
        Self {
            ops,
            widths,
            positions,
        }
    }

    /// Where the rows the sink reads hold `slot`.
    ///
    /// # Panics
    /// If `slot` isn't one the pipeline was built for the sink to read.
    pub(crate) fn position(&self, slot: usize) -> usize {
        self.positions[slot].expect("the sink reads the slots it was built for")
    }

    /// Runs the pipeline over `context`, handing `sink` each batch of its solutions.
    ///
    /// # Errors
    /// If a builtin reads `_`, or `sink` fails.
    pub(crate) fn run(&self, context: &Context<'_>, sink: &mut Flush<'_>) -> Result<()> {
        if let Some(rows) = self.first_scan(context) {
            return self.run_part(context, rows, &mut self.batches(), sink);
        }
        let mut batches: Vec<Batch> = self.widths.iter().map(|&width| Batch::new(width)).collect();
        push(&self.ops, &mut batches, context, sink, &Batch::unit())
    }

    /// The rows its first operation reads, if it reads them in order whatever it's
    /// handed: then cores can read parts of them at once ([`Pipeline::run_part`]).
    pub(crate) fn first_scan(&self, context: &Context<'_>) -> Option<Range<usize>> {
        match self.ops.first()? {
            Op::Join(join) if join.key.is_empty() && !join.exists => {
                join.read.scan(context).map(|(_, range)| range)
            }
            _ => None,
        }
    }

    /// A batch for each of its operations: what [`Pipeline::run_part`] writes into.
    pub(crate) fn batches(&self) -> Batches {
        Batches(self.widths.iter().map(|&width| Batch::new(width)).collect())
    }

    /// Runs the pipeline over the rows in `part` of those its first operation reads, part
    /// of [`Pipeline::first_scan`]'s, writing into `batches`, the pipeline's, and handing
    /// `sink` each batch of their solutions.
    ///
    /// # Errors
    /// If a builtin reads `_`, or `sink` fails.
    pub(crate) fn run_part(
        &self,
        context: &Context<'_>,
        part: Range<usize>,
        batches: &mut Batches,
        sink: &mut Flush<'_>,
    ) -> Result<()> {
        let Some((Op::Join(first), ops)) = self.ops.split_first() else {
            unreachable!("a pipeline that reads in parts starts with a join");
        };
        let (rows, _) = first
            .read
            .scan(context)
            .expect("a pipeline that reads in parts reads its first relation in order");
        let (out, batches) = batches
            .0
            .split_first_mut()
            .expect("a batch for each operation");
        let mut flush = |full: &Batch| push(ops, batches, context, sink, full);
        first.scan(rows, part, out, &mut flush)
    }

    /// If the pipeline is a single unconditional scan of a relation (no joins, filters,
    /// `same` checks, or `exists`), returns its backing [`Rows`] and the column-to-position
    /// mapping `take` so callers (such as [`crate::counts::Counts`]) can read `rows`
    /// directly without copying through a [`Batch`].
    pub(crate) fn direct_scan<'a>(&self, context: &Context<'a>) -> Option<(&'a Rows, &[usize])> {
        let [Op::Join(first)] = self.ops.as_slice() else {
            return None;
        };
        if !first.key.is_empty() || !first.same.is_empty() || first.exists {
            return None;
        }
        let (rows, _) = first.read.scan(context)?;
        Some((rows, &first.take))
    }

    /// Compiles a fused direct-to-sink plan for common 1–3 step pipelines whose first
    /// operation is a scan, avoiding intermediate [`Batch`] copies and `Vec` allocations.
    pub(crate) fn fused_project(
        &self,
        head: &[Option<usize>],
        consts: &[u32],
    ) -> Option<FusedPlan> {
        let (Op::Join(first), rest) = self.ops.split_first()? else {
            return None;
        };
        if !first.key.is_empty() || !first.same.is_empty() || first.exists {
            return None;
        }
        let resolve_head = |map: &dyn Fn(usize) -> FusedVal| -> Option<FusedHead> {
            let resolve_one = |i: usize| match head[i] {
                Some(pos) => map(pos),
                None => FusedVal::Const(consts[i]),
            };
            match head.len() {
                1 => Some(FusedHead::One(resolve_one(0))),
                2 => Some(FusedHead::Two(resolve_one(0), resolve_one(1))),
                3 => Some(FusedHead::Three(
                    resolve_one(0),
                    resolve_one(1),
                    resolve_one(2),
                )),
                _ => None,
            }
        };

        match rest {
            [] => {
                let out = resolve_head(&|pos| FusedVal::Src(first.take[pos]))?;
                Some(FusedPlan(FusedKind::Scan { out }))
            }
            [Op::Not(not)] => {
                let Read::Grouped(grouped) = &not.read else {
                    return None;
                };
                let [Part::Position(k_pos)] = not.key.as_slice() else {
                    return None;
                };
                let key_col = first.take[*k_pos];
                let out = resolve_head(&|pos| FusedVal::Src(first.take[not.carry[pos]]))?;
                Some(FusedPlan(FusedKind::AntiJoin {
                    key_col,
                    grouped: Arc::clone(grouped),
                    out,
                }))
            }
            [Op::Join(second)] => {
                let (key_col, grouped, map_pos) = fused_grouped_join(first, second)?;
                let out = resolve_head(&map_pos)?;
                Some(FusedPlan(FusedKind::JoinGrouped {
                    key_col,
                    grouped,
                    filter: None,
                    out,
                }))
            }
            [Op::Join(second), Op::Filter(filter)] => {
                let want_same = match filter.check {
                    Check::Same => true,
                    Check::Different => false,
                    _ => return None,
                };
                let (Expr::Position(l_pos), Expr::Position(r_pos)) = (&filter.left, &filter.right)
                else {
                    return None;
                };
                let (key_col, grouped, map_pos) = fused_grouped_join(first, second)?;
                let left = map_pos(*l_pos);
                let right = map_pos(*r_pos);
                let out = resolve_head(&|pos| map_pos(filter.carry[pos]))?;
                Some(FusedPlan(FusedKind::JoinGrouped {
                    key_col,
                    grouped,
                    filter: Some((left, right, want_same)),
                    out,
                }))
            }
            _ => None,
        }
    }

    /// Executes a pre-analyzed [`FusedPlan`] over `part` of the first scan's rows.
    #[inline]
    pub(crate) fn run_fused_part(
        &self,
        plan: &FusedPlan,
        context: &Context<'_>,
        part: Range<usize>,
        emit: &mut impl FnMut(&[u32]),
    ) {
        let Some(Op::Join(first)) = self.ops.first() else {
            unreachable!("fused plan starts with a scan join");
        };
        let (rows, _) = first
            .read
            .scan(context)
            .expect("fused plan reads its first relation in order");
        match &plan.0 {
            FusedKind::Scan { out } => {
                for src in rows.each(part) {
                    out.emit(src, 0, emit);
                }
            }
            FusedKind::AntiJoin {
                key_col,
                grouped,
                out,
            } => {
                let key_col = *key_col;
                for src in rows.each(part) {
                    if !grouped.contains_1(src[key_col]) {
                        out.emit(src, 0, emit);
                    }
                }
            }
            FusedKind::JoinGrouped {
                key_col,
                grouped,
                filter: None,
                out,
            } => {
                let key_col = *key_col;
                for src in rows.each(part) {
                    for &val in grouped.lookup_payload_1(src[key_col]) {
                        out.emit(src, val, emit);
                    }
                }
            }
            FusedKind::JoinGrouped {
                key_col,
                grouped,
                filter: Some((left, right, want_same)),
                out,
            } => {
                let key_col = *key_col;
                let (left, right, want_same) = (*left, *right, *want_same);
                for src in rows.each(part) {
                    for &val in grouped.lookup_payload_1(src[key_col]) {
                        if (left.get(src, val) == right.get(src, val)) == want_same {
                            out.emit(src, val, emit);
                        }
                    }
                }
            }
        }
    }
}

/// Source of one output number in a [`FusedPlan`].
#[derive(Clone, Copy)]
enum FusedVal {
    Src(usize),
    Val,
    Const(u32),
}

impl FusedVal {
    #[inline]
    fn get(self, src: &[u32], val: u32) -> u32 {
        match self {
            Self::Src(col) => src[col],
            Self::Val => val,
            Self::Const(number) => number,
        }
    }
}

#[derive(Clone, Copy)]
enum FusedHead {
    One(FusedVal),
    Two(FusedVal, FusedVal),
    Three(FusedVal, FusedVal, FusedVal),
}

impl FusedHead {
    #[inline]
    fn emit(self, src: &[u32], val: u32, emit: &mut impl FnMut(&[u32])) {
        match self {
            Self::One(a) => emit(&[a.get(src, val)]),
            Self::Two(a, b) => emit(&[a.get(src, val), b.get(src, val)]),
            Self::Three(a, b, c) => emit(&[a.get(src, val), b.get(src, val), c.get(src, val)]),
        }
    }
}

/// A pre-analyzed direct-to-sink loop for common 1–3 step pipelines.
pub(crate) struct FusedPlan(FusedKind);

enum FusedKind {
    Scan {
        out: FusedHead,
    },
    AntiJoin {
        key_col: usize,
        grouped: Arc<Grouped>,
        out: FusedHead,
    },
    JoinGrouped {
        key_col: usize,
        grouped: Arc<Grouped>,
        filter: Option<(FusedVal, FusedVal, bool)>,
        out: FusedHead,
    },
}

fn fused_grouped_join<'a>(
    first: &'a Join,
    second: &'a Join,
) -> Option<(usize, Arc<Grouped>, impl Fn(usize) -> FusedVal + 'a)> {
    let Read::Grouped(grouped) = &second.read else {
        return None;
    };
    if !second.same.is_empty() || second.exists || grouped.payload_width() != 1 {
        return None;
    }
    let [Part::Position(k_pos)] = second.key.as_slice() else {
        return None;
    };
    let key_col = first.take[*k_pos];
    let map_pos = move |pos: usize| {
        if pos < second.carry.len() {
            FusedVal::Src(first.take[second.carry[pos]])
        } else {
            match second.grouped_take[pos - second.carry.len()] {
                GroupedCol::Key(0) => FusedVal::Src(key_col),
                GroupedCol::Payload(0) => FusedVal::Val,
                _ => unreachable!("1-col key and 1-col payload"),
            }
        }
    };
    Some((key_col, Arc::clone(grouped), map_pos))
}

/// Runs `input` through `ops`, each writing into its batch of `batches`, and the last
/// handing its batches to `sink`.
fn push(
    ops: &[Op],
    batches: &mut [Batch],
    context: &Context<'_>,
    sink: &mut Flush<'_>,
    input: &Batch,
) -> Result<()> {
    let Some((op, ops)) = ops.split_first() else {
        return sink(input);
    };
    let (out, batches) = batches
        .split_first_mut()
        .expect("a batch for each operation");
    let mut flush = |full: &Batch| push(ops, batches, context, sink, full);
    match op {
        Op::Join(join) => join.run(input, out, context, &mut flush),
        Op::Not(not) => not.run(input, out, context, &mut flush),
        Op::Filter(filter) => filter.run(input, out, context, &mut flush),
    }
}
