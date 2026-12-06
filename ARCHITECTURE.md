# Architecture

This document covers how datafox is put together: what each part does, where it lives,
and the rules the parts keep. For what datafox is for and how to use it, see the
[README](README.md). For why it's built this way, see the RFDs in [docs/rfds](docs/rfds).

## Bird's-eye view

Text and facts go in, and answers come out.

```text
source --parse--> Query, Program --plan, compile--> PreparedQuery, compiled program
                                                             |
facts ----------> a store: FactStore or Storage -------------+--evaluate--> answers, Derived
```

- **Parsing** turns text into syntax trees. A `Query` is clauses, and a `Program` is
  facts, rules and queries. A parse error carries `Diagnostic`s, each with the span of
  the text it's about.
- **Planning** turns a query into a `PreparedQuery`. This is plain data: the query's
  variables, predicates and constants are interned, and its clauses are ordered by what
  the store estimates. A prepared query names the builtins it needs and binds them from
  the prelude only when it runs, so it can be stored and loaded somewhere else.
- **Compiling** splits a program into strata: groups of relations that depend on each
  other, in an order where negation and aggregation read only strata already finished.
  Each rule's body becomes steps over numbered slots. An environment with a planning
  cache keeps what it compiled, so a program or a query is compiled once, however many
  stores it's evaluated over.
- **Evaluating** answers a query depth first, and evaluates a program bottom up,
  semi-naively, stratum by stratum, to a fixpoint. What a program derives is a `Derived`.
  `Layered` puts a `Derived` over the store, so that queries read both.

A store comes in one of two kinds. A `FactStore` answers scans of its relations directly
and estimates how many rows a scan finds. `InMemoryStorage` is one. A `Storage` answers
requests for facts asynchronously, as streams, in batches. `DatafoxClient::stream`,
`eval_streaming` and `evaluate_streaming` read through it, asking for facts by what each
body has bound, a batch at a time.

## Code map

All of the crate is in `src/`.

| Module | What's there |
| --- | --- |
| `lib.rs`, `error.rs` | The public API, its macros, and `Error`. |
| `parser.rs`, `ast.rs`, `diagnostic.rs`, `pretty.rs` | The syntax: parsing, syntax trees (atoms, queries, rules, `Program` and its strata), diagnostics with spans, and formatting back to text. |
| `value.rs`, `term.rs`, `substitution.rs`, `unify.rs` | Values, terms, and bindings of variables to values. |
| `storage.rs` | `FactStore`, `Storage`, `InMemoryStorage` and `NumberedFacts`. |
| `universe.rs` | A read-only snapshot over a `Storage`. |
| `lookups.rs` | What one evaluation already asked its store, so a lookup asked again isn't asked twice. |
| `client.rs` | `DatafoxClient`, `DatafoxConfig`, `DatafoxEnvironment`, and the storage for prepared queries and compiled programs. |
| `plan.rs` | `Planner` and `PreparedQuery`. |
| `evaluator.rs` | Answering queries: on one thread, on several, or streamed from a `Storage`. |
| `builtins.rs` | The prelude's builtins: relations such as `<` and `startsWith`, operators such as `+`, and ambient facts. |
| `program.rs` | `evaluate` and its variants: the dense evaluation when the store is numbered, the evaluation over values otherwise. |
| `derived.rs` | What a program derived (`Derived`), and the stores that layer it over another (`Layered`, `LayeredStorage`). |
| `compiled.rs` | A compiled program, evaluated over values, and the choice of which evaluator runs. |
| `body.rs` | Bodies compiled to steps over numbered slots: their order, and how they run. |
| `relation.rs` | Relations derived over values. |
| `numbers.rs`, `load.rs` | Values as numbers, and reading text straight into numbers. |
| `dense.rs` | A compiled program, evaluated over numbers: strata, rounds, sinks and aggregates. |
| `pipeline.rs` | Bodies run over numbers, a batch of rows at a time. |
| `table.rs` | Relations of numbers: rows, chains, groups, bits, bit matrices and staging. |
| `counts.rs` | Counting distinct numbers per key, a range of keys at a time, on every core. |

Outside `src/`:

- `bench/` holds the benchmarks and the oracle. It's a Cargo workspace of its own, so the
  engines it compares against stay out of datafox's build
  ([bench/README.md](bench/README.md)).
- `fuzz/` holds libFuzzer targets for the parser and the evaluator
  ([fuzz/README.md](fuzz/README.md)).
- `examples/profile_datafox.rs` is a query to profile.
- `docs/rfds/` holds the designs.

## Queries

`DatafoxClient::eval` compiles a query's body to steps over numbered slots (`body.rs`),
once if the environment has a planning cache, and runs them depth first over the store.
A slot is a reference to a value that the store, the derived relations, the prelude or the
plan holds. Finding a solution allocates nothing, and an answer copies only the values it
keeps.

Each evaluation orders a body by what the store holds:

- a builtin or a negated atom runs as soon as its variables are bound;
- a body starts from the positive atom that the store estimates smallest;
- after that, the next atom is one that joins what's already bound. The one with the most
  columns bound goes first, then the one with the most constants, then the one estimated
  smallest, then the one written first. Joining comes first because a small atom that
  doesn't join multiplies everything after it.

Two rewrites make bodies cheaper:

- **Equality as a key.** Take `(Above + 1) = Line`, where `Line` is first bound by the
  next atom. The expression becomes a column that atom is looked up by, rather than a
  filter after it.
- **Semi-join.** In a rule, a positive atom whose bindings neither a later step nor the
  head reads stops at its first match. A query's answers are every solution, so a query's
  atoms don't.

On several threads (`DatafoxConfig::parallel`), a query is planned into a
`PreparedQuery` and run a clause at a time. Once a clause has at least `seed_threshold`
partial solutions to extend, they're shared out across the pool.

## Programs

`evaluate` evaluates a program's strata in order. Within a stratum, evaluation is
semi-naive. Each round, a rule runs once for each atom in its body whose relation the
stratum derives, and that atom reads only the tuples the round before added. The other
atoms read every tuple. A stratum is done when a round adds nothing.
`evaluate(.., Some(&["out"]))` evaluates only the strata that `out` needs.

There are two evaluators. Which one runs depends on the store:

- **Over numbers**, when the store keeps its facts as numbers (`FactStore::numbered`, as
  `InMemoryStorage` does). This is the fast one, described below and in
  [RFD0001](docs/rfds/RFD0001-evaluation-on-dense-numbers.md).
- **Over values**, for any other store, and for a program that derives a relation the
  prelude also has facts of. Its relations (`relation.rs`) hold each tuple once. They're
  only ever appended to, so what a round added is a range of them. They're indexed by the
  columns a body looks them up by, the first time a lookup needs that.

### Evaluation over numbers

- **Numbers.** Every value is a `u32`. An integer in `0..2^31` is its own number, and any
  other value is numbered by the store's dictionary, from `2^31` up (`numbers.rs`). Two
  values are the same exactly when their numbers are. So evaluation compares, hashes and
  stores numbers. It reads a value only where a builtin needs it, and decodes a relation
  back to values only when something reads it as tuples.
- **Loading.** `InMemoryStorage::load_facts` reads tab-separated text straight into
  numbers, on every core (`load.rs`). The text is split into parts at line breaks, and
  each core numbers the values in its own part. Then the dictionary numbers what all the
  parts found.
- **Relations shaped for the rules that read them** (`table.rs`):
  - `Rows`: a relation's rows, as one array of numbers, in the order they were added.
  - `Table`: a relation being derived. It holds each row once, with chained indexes that
    are kept up to date as rows are added, so lookups work while it grows.
  - Bits: a relation whose columns hold few enough numbers keeps a bit for each row it
    could have, so finding out whether a row is new is a bit test, not a hash lookup.
  - `Matrix`: a relation of two columns that a rule takes whole rows of, as
    `p(X, A) :- e(X, Y), p(Y, A)` takes `Y`'s. It's a row of bits for each number of the
    first column, and each row starts on a 128-byte cache line when that costs at most an
    eighth more words. The rule ORs `Y`'s row into `X`'s, a word at a time, instead of
    deriving each of its rows.
  - `Grouped`: a complete relation, such as a store's or one an earlier stratum derived,
    grouped by the columns a body looks it up by.
  - `Staged`: what a round found that its relation doesn't have yet. It's committed at
    the end of the round and becomes the next round's delta.
- **Pipelines** (`pipeline.rs`). A rule's planned steps become operations over batches of
  rows of numbers: joins, negations and tests. A row holds only the slots that something
  after it reads, so the interpreter dispatches once per batch, not once per row. The last
  operation hands its rows to a sink: the head's projection, an aggregate, or a matrix's
  row ORs.
- **Every core.** A round's work is split into parts, which run at once on rayon's pool
  (`dense.rs`). Each core stages what it finds on its own, and the commit at the end of
  the round merges what they staged. Where cores share a relation's bits, they set them
  with atomic ORs. A matrix's commit gives each core its own range of rows, so no two
  cores write the same word. Counts and groupings for aggregates are also built on every
  core (`counts.rs`).

## Rules the code keeps

- **Every evaluator gives the same answers**, on any number of threads. Tests compare the
  two evaluators and thread counts, and `bench/`'s oracle compares datafox with Soufflé.
- **Evaluation only reads its store.** A store doesn't change while an evaluation runs,
  so what it answered stays true (`lookups.rs` relies on this). What a program derives
  lives in `Derived`.
- **Within a stratum, relations only grow.** A round's new tuples are the ones added since
  the round before.
- **A hash only finds things.** It doesn't need to resist an adversary, so it's a fast
  one. Every lookup compares what it finds with what it looks for, so a collision costs
  time, never a wrong answer.
- **No `unsafe` code.** `lib.rs` forbids it. Vector instructions come from the compiler,
  out of plain loops over words, and alignment comes from laying rows out in whole cache
  lines.
- **The crate stands alone.** Integrations go through `FactStore`, `Storage` and adapters,
  never through a particular backend.
- **Parsing, syntax trees, storage and evaluation stay separate.** A parser change doesn't
  reach the evaluator except through the syntax trees.
- **Errors are typed.** `Error` says what went wrong, with context. `LoadError` gives the
  line of the text that couldn't be read.
