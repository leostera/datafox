# datafox

`datafox` is a small Datalog parser and streaming query engine for querying caller-owned facts.

It was built for lintbook rule evaluation, but the crate is standalone: provide facts through a store, parse read-only queries, and evaluate substitutions through a `DatafoxClient`.

```toml
[dependencies]
datafox = "0.1"
```

```rust
use datafox::{DatafoxClient, DatafoxConfig, InMemoryStorage, Value, parse_query};

fn main() -> datafox::Result<()> {
    let storage = InMemoryStorage::from_facts([(
        "edge".to_string(),
        vec![
            vec![Value::integer(1), Value::integer(2)],
            vec![Value::integer(2), Value::integer(3)],
        ],
    )]);

    let query = parse_query("edge(From, 2)")?;
    let datafox = DatafoxClient::new(DatafoxConfig::new(&storage))?;
    let results = datafox.eval(&query)?.collect::<Vec<_>>();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].lookup("From"), Some(&Value::integer(1)));
    Ok(())
}
```

## Query Syntax

| Form | Example |
| --- | --- |
| Atom | `edge(From, To)` |
| Variable | `Name` |
| String constant | `"dbg!"` |
| Integer constant | `42` |
| Wildcard | `_` |
| Conjunction | `node(Node), text(Node, Text)` |
| Negation | `node(Node), !test(Node)` |
| Query set | `node(Node); edge(From, To)` |
| Quoted predicate | `'local://schema/name'(Entity, Value)` |
| Binary expression | `(Line + 1) = 42` |
| Comment | `% to the end of the line` |

Builtins are available as clauses:

| Builtin | Example |
| --- | --- |
| Equality and order | `Start < End`, `A = B`, `A != B` |
| String matching | `startsWith(Name, "lint")` |
| Negative string matching | `notContains(Text, "dbg!")`, `!startsWith(Name, "test")` |
| Regex matching | `matchesRegex(Text, "^dbg!")` |
| Temporal aliases | `before(Start, End)`, `after(End, Start)` |
| Arithmetic operators | `(X + 1) = Y`, `(X * 2) > 10`, `(X - 1) = 0`, `(X / 2) = 4` |

Negated atoms and builtin arguments must be grounded by earlier clauses. Evaluation is read-only and snapshot-oriented; facts are supplied by the caller.

## Programs

A program is facts and rules, then queries. Facts and rules end with `.`; rules may be
recursive, and a head may aggregate (`count`, `sum`, `min`, `max`) a body variable,
grouped by its other terms:

```prolog
layer("http", 3).
layer("store", 1).

path(X, Y) :- edge(X, Y).
path(X, Z) :- path(X, Y), edge(Y, Z).
out(X, count(Y)) :- edge(X, Y).

path(1, Y); out(X, N), N > 10
```

`evaluate` computes the program's relations over a store to a fixpoint (semi-naive,
bottom up by strata), and `Layered` puts them over the store, so queries read both:

```rust
use datafox::{DatafoxClient, DatafoxConfig, Layered, evaluate, parse_program};

let program = parse_program(source)?;
let derived = evaluate(&program, &storage, None)?;
let layered = Layered::new(&storage, &derived);
let datafox = DatafoxClient::new(DatafoxConfig::new(&layered))?;
for query in &program.queries {
    for substitution in datafox.eval(query)? {
        println!("{substitution}");
    }
}
```

- Every head variable, and every variable of a negated atom, must be bound by a positive
  atom of the body.
- A rule may negate, or aggregate over, only relations that don't depend on its own:
  otherwise evaluation fails with `NotStratifiable`, naming both relations.
- `evaluate(&program, &storage, Some(&["out"]))` computes only the relations `out` needs.
- A `Layered` store is a store, so programs layer: a library's relations under a rule's.

Configure the runtime profile up front:

```rust
let datafox = DatafoxClient::new(DatafoxConfig::new(&storage)
    .parallel()
    .threads(4)
    .seed_threshold(1024))?;

for substitution in datafox.eval(&query)? {
    println!("{substitution}");
}
```

For hot paths, prepare once and evaluate the validated prepared query repeatedly:

```rust
let prepared = datafox.prepare(&query)?;
for substitution in datafox.eval_prepared(&prepared)? {
    println!("{substitution}");
}
```

Prepared queries are pure data, so they can be serialized and loaded later. The runtime
binds relation and operator names from the active prelude when evaluation starts.

Use an environment with prepared query storage when many clients should share prepared
queries:

```rust
use datafox::{DatafoxEnvironment, InMemoryPreparedQueryStorage};

let environment = DatafoxEnvironment::builder()
    .with_prepared_query_storage(InMemoryPreparedQueryStorage::unbounded())
    .build();
let prepared = environment.prepare(&query)?;
let datafox = environment.client(DatafoxConfig::new(&storage))?;
let results = datafox.eval_prepared(&prepared)?.collect::<Vec<_>>();
```

Implement `PreparedQueryStorage` to persist prepared plans in another backend. The
storage key includes the prepared-query format version and the source query, while
the prepared query remains pure serializable data.

An environment with prepared query storage also keeps what it compiled: each program
`evaluate_in` evaluates, and each query `eval` answers, is compiled once, however many
stores it's evaluated over. Keep one environment for as long as its programs and
queries are.

When only some variables matter, `eval_distinct` answers with each distinct binding of
them, and is faster: only their values are copied, and a clause whose bindings neither
they nor a later clause read stops at its first match.

```rust
let query = parse_query("defined(Symbol, File), calls(Symbol, _)")?;
for values in datafox.eval_distinct(&query, &["File"])? {
    println!("{:?}", values[0]);
}
```

## How evaluation runs

Over a `FactStore`, a query's or a rule's body is compiled to steps over numbered
slots and run depth first: a solution binds references into one frame, so finding one
allocates nothing, and an answer or a new tuple copies only what it keeps. Each
evaluation orders a body by the store it reads:

- a builtin or a negated atom runs as soon as its variables are bound;
- a body starts from the atom the store estimates smallest, then goes on with atoms
  that join what's bound, the most bound first, then the smallest;
- `(Above + 1) = Line`, where `Line` is first bound by the next atom, becomes a column
  that atom is looked up by;
- in a rule, or in `eval_distinct`, an atom whose bindings nothing after it reads
  stops at its first match.

Rules are evaluated semi-naively by strata. Derived relations are append-only: a round's
new tuples are a range of them, and they're indexed by the columns a body knows when it
reads them.

Add a prelude when the evaluator should see ambient facts, custom relations, or custom expression operators:

```rust
use datafox::{BinaryOperator, DatafoxClient, DatafoxConfig, Prelude, Value};

let prelude = Prelude::new()
    .with_fact("threshold", vec![Value::integer(10)])
    .with_operator(BinaryOperator::from_option("plusTen", |left, right| match (left, right) {
        (Value::Integer(left), Value::Integer(right)) => Some(Value::integer(left + right + 10)),
        _ => None,
    }));

let datafox = DatafoxClient::new(DatafoxConfig::new(&storage).with_prelude(prelude))?;
```
