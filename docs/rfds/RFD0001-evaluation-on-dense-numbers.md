# RFD0001 - Evaluation on dense numbers

- Feature Name: `dense_evaluation`
- Status: Draft
- Author: `leostera`
- Start Date: `2026-11-30`
- Updated: `2026-11-30`
- Discussion PR: `TBD`
- Tracking Issue: `TBD`

## Summary

datafox evaluates a program over `Value`s: a 16-byte enum for each value, a heap `Vec`
for each tuple, and for each lookup a hash of values and two pointer hops. On one thread,
the fastest engine on each of `bench`'s workloads evaluates it 1.4–10× faster
than datafox does, and a hand-written ceiling over dense numbers and bitsets evaluates it
3.2–54× faster than that engine. This RFD proposes that datafox evaluate on
dense numbers: each value an id from a dictionary, each relation kept in the shape its
rules read it (a bitset, a bitset per row, rows grouped by key, or flat rows of ids), and
a step that moves a whole row of bits when a variable only passes through a rule. The
public API stays as it is. The target is the ceiling: evaluation within 2× of it on every
workload, on one thread, before using more threads.

## Motivation

### Where datafox stands

Evaluation in ms, by each engine's clock, median of 3 runs on mac_studio:

| Workload, size l | datafox | Fastest engine | Ceiling | datafox ÷ fastest | Fastest ÷ ceiling |
|---|---:|---|---:|---:|---:|
| tc-chain | 257.7 | 179.5 (Ascent) | 4.6 | 1.4× | 38.7× |
| tc-random | 649.7 | 223.8 (Ascent) | 37.8 | 2.9× | 5.9× |
| reach | 11,517.8 | 1,142.0 (datafrog) | 340.9 | 10.1× | 3.4× |
| sg | 854.7 | 326.3 (datafrog) | 24.3 | 2.6× | 13.4× |
| andersen | 12,441.3 | 1,895.9 (Ascent) | 209.1 | 6.6× | 9.1× |
| unreachable | 6,524.2 | 630.5 (datafrog) | 198.2 | 10.3× | 3.2× |
| degrees | 7,771.3 | 2,636.7 (Ascent) | 48.7 | 2.9× | 54.2× |
| code | 7,207.2 | 1,269.9 (Ascent) | 100.1 | 5.7× | 12.7× |

"Fastest" is the fastest of Ascent, Crepe, datafrog and Nemo by their own clocks around
evaluating. Soufflé reports no such clock; its wall time is above Ascent's on every point.
datafox is current `main` (`2e04249`), which indexes a store's facts only when a lookup
needs it (`49a15b3`), grows derived relations without hashing them again (`a63c41d`),
and stages each round into the tables the round before grew (`65774fc`).

### Where the time goes

Profiles of `run-datafox` on `main` (laptop, shares of samples), from reach, transitive
closure, same generation, Andersen, degrees and code:

- Checking whether a derived tuple is new (`Relation::contains`) takes 23–33% on reach,
  transitive closure and Andersen: a hash probe, then the tuple's `Vec` header, then its
  values.
- Hashing values (`hash_values`) takes 6–17%. A string hashes its bytes.
- malloc takes 5–30%: a `Vec` for each new tuple, each staged tuple, each key of an index
  and each group of an aggregate.
- In degrees, the hash set that counts distinct values for `count` takes 24%: it holds
  `(group, aggregate, &Value)`, one entry for each of 4M solutions.

A tuple of two integers takes 56 bytes in two places, a 24-byte `Vec` header in the
relation and a 32-byte block on the heap, and two dependent cache misses to read. As two
`u32` ids it takes 8 bytes in one place.

### What the hardware allows

`bench/src/bin/run-ceiling.rs` solves each workload by hand, by the rounds of semi-naive
evaluation, with the data structures its values allow. Every value is a dense number, a
set of them is a bitset, a binary relation over a small domain is a bitset per row, and a
join reads an array of rows grouped by key. It reads the same files with the other Rust
runners' loader, and gives Soufflé's answers on every point.

Neither Ascent nor datafrog is near it. An Ascent index is a `HashMap<K, Vec<usize>>`
over Rust tuples (ascent 0.8.1, `src/internal.rs:90`), a heap `Vec` for each key, as in
datafox. A datafrog relation is a sorted `Vec` of tuples, joined by galloping merges
(datafrog 2.0.1, `src/lib.rs:39`, `src/join.rs:114`). Both pay for each tuple, where the
ceiling's set operations pay for each word of 64.

### What "100× faster" can mean

- **Evaluation, on one thread:** as fast as the ceiling, which is 3.2–54×
  faster than the fastest engine today. Not 100× on these workloads.
- **Wall time:** bound by reading text. The ceiling spends 535 of reach l's 882 ms
  reading and parsing tab-separated files, by its own clock. 100× in wall time needs facts already
  loaded (a server, a snapshot), or loading on every core.
- **Less work:** 100× and more is real where datafox can do less work than the others.
  An update that changes a few facts can be answered by maintaining the results instead
  of computing them again: Soufflé, Ascent and datafrog have no incremental mode. A query
  with bound arguments can be answered by demand (magic sets) instead of the whole
  relation.

This RFD is about the first: the ceiling on one thread. Threads, updates and demand build
on it, in RFDs of their own.

## How it's measured

`bench` (`bench/README.md`) runs each engine as a process, on one thread, 3 measured runs
after an unmeasured one, and reports medians. Soufflé's interpreter is the oracle: every
engine's answers are compared with its before the engine is timed. Results are JSON files
under `bench/results/`: `full-1-mac_studio-12563c8.json` for every engine, and
`full-1-rerun-2e04249.json` for datafox at `main` and the ceiling. The rerun's file names
the compiler that built its runners, Homebrew's rustc 1.100. full-1's file predates that
record; its runners were built from the same login shell, whose rustc is the same one.
Numbers are from mac_studio (Apple M1 Ultra) unless they say they're from the laptop.

## Goals

- Evaluation within 2× of the ceiling on every workload of `bench`, sizes m and l, on one
  thread.
- The same answers: every test, `oracle`'s random programs against Soufflé, and anvil's
  checks (`fast_compare` answers differ 0 on every target).
- No evaluation in anvil slower than today's. anvil runs thousands of small ones, where
  fixed costs dominate.
- No change that breaks a caller of the public API.

## Non-goals

- More than one thread. Threads multiply what one thread does, so they come after.
- Incremental maintenance, and evaluation by demand: RFDs of their own, on this core.
- Parsing text faster. A way to load facts without a `Vec` for each is in scope; the
  runners' parser isn't.
- Generating native code. The ceiling's lead comes from its data structures, which a JIT
  wouldn't change.

## Guide-level explanation

Nothing changes for a caller of datafox but how long it takes. Inside, an evaluation works
on numbers:

- **The dictionary** numbers each distinct value 0, 1, 2, … in the order the evaluation
  first sees it. Two values are equal exactly when their numbers are.
- **A relation** holds rows of numbers, in the shape its rules read it:
  - a **bitset**, for one column: whether 42 is reached is one bit;
  - a **bit matrix**, a bitset for each value of its first column, for two columns whose
    values are few enough;
  - **grouped rows**, for a relation that is complete before its rules run (a store's
    facts, a lower stratum's relations): the rows with the same key, next to each other,
    found by one lookup;
  - **flat rows**, with a hash set over them, for anything else.
- **A step** of a rule reads the shape it's given: a delta's rows, a key's group, a row's
  bits. When a variable only goes from one bit matrix to the head, as `a` does in
  `pointsTo(p, a) :- assign(p, q), pointsTo(q, a)`, the step ORs the whole row into the
  head's: 64 tuples a word.

### Example: reachability

```prolog
reach(X) :- source(X).
reach(Y) :- reach(X), edge(X, Y).
```

The dictionary numbers the nodes. `edge` is the store's, complete before the rules run:
its rows are grouped by `X`. `reach` has one column: a bitset, and its rows in the order
their bits were set. A round reads the rows the last round added; for each `X` it reads
the group of `X`'s edges and sets each `Y`'s bit, and a bit that wasn't set is a row for
the next round. That is the ceiling's loop, which takes 341 ms on reach l (4M nodes, 16M
edges), where datafrog takes 1,142 and datafox today 11,518.

### Example: Andersen's analysis

```prolog
pointsTo(P, A) :- addressOf(P, A).
pointsTo(P, A) :- assign(P, Q), pointsTo(Q, A).
pointsTo(P, A) :- load(P, Q), pointsTo(Q, R), pointsTo(R, A).
pointsTo(R, A) :- store(P, Q), pointsTo(P, R), pointsTo(Q, A).
```

`pointsTo`'s second column only ever holds what `addressOf`'s does, 3,804 objects at size
l: numbered by their own dictionary, a row of `pointsTo` is 60 words. The second rule
runs as `row(P) |= Δrow(Q)` for each `assign(P, Q)`, 60 word operations instead of a probe
for each of up to 3,804 tuples. The ceiling takes 209 ms at l, Ascent 1,896, datafox
today 12,441.

### For a store

A `FactStore` keeps working as it does: the evaluation numbers each value it reads from
`scan`. A store that already keeps its facts as numbers, as `InMemoryStorage` will, hands
them over by a new method that other stores needn't implement. `InMemoryStorage` gains a
way to load rows of values without a `Vec` for each.

## Reference-level explanation

### Architecture and boundaries

- `dictionary.rs`: values to ids and back.
- `relation.rs`: the shapes, each with its membership test, its rows in the order added,
  and its indexes.
- `body.rs`: plans as today (order by estimates, filters as early as their variables are
  bound, semi-joins), over slots of ids, with a step for each shape.
- `compiled.rs`: strata and rounds as today, over relations of ids; it picks each
  relation's shape before a stratum runs.
- `storage.rs` and `program.rs`: the boundaries, where values come in and answers go out.

### Data model and interfaces

**Ids.** `Id(u32)`. The dictionary holds `values: Vec<Value>`, a hash table from value to
id, and `small: Vec<Id>`, the ids of the integers `0..small.len()`: a node numbered `i`
is found by an index rather than a hash. Decoding is `values[id]`.

**Shapes.**

| Shape | For | Membership | Index |
|---|---|---|---|
| `Bits` | one column | a bit | none needed |
| `BitMatrix` | two columns, rows × columns within the budget | a bit | the row is the index by the first column |
| `Grouped` | a relation complete before its stratum runs | a hash of the row's ids | rows grouped by key columns (CSR), one array per set of key columns, built on first use |
| `Rows` | anything else | a hash of the row's ids | key hash to a chain of positions, in one arena |

Every shape also keeps its rows in the order they were added, so a round's delta is a
range, and the relation's tuples can be listed.

**Column dictionaries.** A bit matrix's second column is numbered by its own dictionary
when every value it can hold comes from known store columns. Which columns those are
follows from the rules: a head column takes its values from the body columns its variable
is bound by, and a fixpoint over the program's columns finds, for each derived column, the
store columns (and constants) its values come from. If a builtin computes the value, the
column has no such bound, and the relation is `Rows`.

**Steps.**

- `Scan`: a range of a relation's rows (the delta, or all).
- `Lookup`: a key's group or chain.
- `Bit`: a bit's test, as a filter or, negated, as an antijoin.
- `Ones`: a row's bits, binding a slot to each.
- `Row`: the pass-through case. When the head's last column is a variable bound by one
  body atom over a bit matrix, and no other clause reads it, the step ORs that atom's row
  (or its delta row) into the head's staged row, minus what the head already has.
- `Test`: builtins, as today. They read decoded values, and the dictionary numbers what
  they compute.

**Stores.** `FactStore` gains `fn numbered(&self) -> Option<&Numbered> { None }`:
the store's dictionary and its relations as rows of ids. When it returns one, the
evaluation's dictionary starts from the store's, so the store's ids need no translation.
Otherwise every value bound from `scan` is numbered as it's read.

**Answers.** `Derived::tuples` still returns `&[FactTuple]`. A relation's tuples are
decoded the first time they're asked for, and kept, so a caller that only asks for `len`
decodes nothing. `Layered` scans read the same tuples. `DatafoxClient::eval` hands its
callback `&[&Value]` decoded from the dictionary, which outlives the call.

### Lifecycle and failure semantics

An evaluation owns its dictionary and its relations, and drops them when it returns
`Derived`. A shape is chosen before a stratum runs and doesn't change during it, except
that a bit matrix whose budget would be exceeded is copied into `Rows`, once. Errors are
today's: a builtin's type error, an arity mismatch, an unsafe rule.

### Invariants

- Within an evaluation, each value has one id, and two values are equal exactly when their
  ids are. Ids are never compared across dictionaries.
- A relation holds each row once, whatever its shape.
- A round's delta is exactly the rows first added in the round before.
- Every answer decodes to the values the `Value` engine answers: the oracle and the tests
  check it.

### Compatibility and migration

No public API breaks. Additions: `FactStore::numbered`, with a default, and a way to load
`InMemoryStorage` without a `Vec` for each fact. Answers read through `Derived::tuples`
are held twice: as rows and as tuples. The `Value` engine is removed when this one answers
everything, a clean cutover with no second engine kept.

### Security, privacy, and observability

No new trust boundary: an evaluation's numbers never leave it. `PlanShown` gains each
relation's shape, logged at debug as plans are now, so a slow evaluation shows which
relations fell back to `Rows`.

### Rollout and validation

In slices, each on its own branch, merged once it's faster on mac_studio and answers the
same everywhere:

1. The dictionary, `Rows` for derived relations, and steps over ids; stores numbered as
   they're scanned.
2. `Grouped` for complete relations, and chained indexes for growing ones.
3. `Bits`, `BitMatrix`, column dictionaries, and the `Row` step.
4. `FactStore::numbered`: `InMemoryStorage` keeps its facts as numbers, and loads without
   a `Vec` for each.

Each slice runs `cargo gc test`, `oracle --cases 2000`, anvil's `fast_compare` on its 7
targets and its project rules (answers differ 0), `bench run` on mac_studio against the
slice before, and the A/B of anvil's targets, 9 interleaved rounds.

## Drawbacks

- Values cross a boundary both ways: numbered as they come in from a store, decoded as
  answers go out. A program that spends its time in builtins, as anvil's regex rules do,
  gains little, and pays for numbering.
- A bit matrix over a sparse domain wastes memory. The budget bounds it, and a relation
  that doesn't fit is `Rows`.
- Choosing a shape is a new decision the engine can get wrong. `Rows` is always correct,
  only slower.
- More kinds of steps in the executor.

## Rationale and alternatives

### Proposed design

The ceiling says the gap is data structures, and this puts them in the engine, chosen
from what the program and the store say about each relation.

### Simpler or narrower approach

Keep `Value`s and store tuples flat, with no `Vec` for each. That removes a pointer hop
and most allocations. By estimate it gains 1.5–2×, still an order of magnitude from the
ceiling.

### Other alternatives considered

- **Native code (Ascent's macros, Soufflé's C++, a JIT):** datafox reads its programs when
  it runs, and the fastest compiled engine is itself 3.2–54× from the ceiling.
- **Sorted relations and merge joins, as datafrog:** 3.2–70× from the ceiling here.
- **BDDs, as bddbddb:** compact for pointer analyses with structure, unpredictable for the
  rest.

### Do nothing

datafox stays 1.4–10× behind the fastest engine, and 17–160× behind the ceiling.

## Prior art

- **bddbddb** (Whaley and Lam, PLDI 2004): Datalog over BDDs, with declared finite
  domains and every value numbered. Domains and numbering made large pointer analyses
  tractable.
- **Soufflé:** numbers symbols in a symbol table, and keeps relations in B-trees or in
  bries, tries whose leaves are bitmaps.
- **Andersen solvers** with difference propagation over bitsets (Pearce, Kelly and
  Hankin, SCAM 2003; Hardekopf and Lin, PLDI 2007): the ceiling's Andersen, a flow
  carrying only what's new.
- **Column stores** (MonetDB, DuckDB): dictionary-encoded columns, and operators over
  vectors of numbers.
- **datafrog and Ascent:** as above.

## Unresolved questions

### Before acceptance

1. **What "100×" is measured on.** (a) Evaluation on one thread, against the fastest
   engine on each workload, bounded by the ceiling. (b) Wall time on every core. (c)
   Updates, maintained incrementally. Recommended: (a) for this RFD, then (b) and (c) in
   their own.
2. **Where the dictionary lives.** (a) In each evaluation. (b) In the environment, across
   evaluations: anvil numbers the same strings in thousands of evaluations. (c) In the
   store. Recommended: (a), with (c) through `FactStore::numbered`.
3. **The order of a relation's tuples.** Today they're listed in the order found, which
   isn't documented. A bitset lists its rows by id unless it keeps them in the order
   added, as proposed. Recommended: keep the order added, and document it as unspecified.

### During implementation

- The bit matrix budget, the hash of a row of ids, and the chain arena's layout.
- When a column dictionary pays for itself.

### Out of scope

- Threads, incremental maintenance, evaluation by demand, and faster parsing.

## Future possibilities

- Threads: a round's delta split across cores, each staging its own rows.
- Incremental maintenance on the same shapes: counting, or DRed for deletions.
- Magic sets, for queries with bound arguments.
- A snapshot format: a store's numbers saved, and loaded by mapping the file.
