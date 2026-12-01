# datafox

**Ask questions of your data in Datalog, from Rust, and get the answers fast.**

datafox is a Datalog engine you embed in your program. You give it facts, such as the
edges of a graph, the symbols of a codebase or the variables of a program, and rules
that say what follows from them. Then you ask questions: what reaches what, what points
to what, what's never used. datafox finds every answer, fast.

- **Fast.** On one thread, at the largest size of each of our benchmarks, datafox is up
  to 11.6× faster than the fastest of Soufflé, Ascent, Crepe, datafrog and Nemo, and at
  worst level with it. On every core, it's 3–23× faster than they are on one
  ([numbers](#performance)). It reads your program when it runs, so there's no code to
  generate and no build step.
- **Correct.** Before timing anything, every benchmark run checks datafox's answers
  against Soufflé's. An oracle also compares the two on thousands of random programs.
- **Works on your data.** Load facts from tab-separated text on every core, 16 million
  edges (278 MB) in 68 ms, or answer from your own store by implementing a trait.
- **Expressive.** Recursion, stratified negation, aggregates (`count`, `sum`, `min`,
  `max`), arithmetic, comparisons, and string and regex tests.
- **Made to embed.** You can cache and serialize prepared queries, and add facts,
  relations and operators of your own. Errors are typed, a parse error points at the
  text it's about, and the crate has no `unsafe` code.

## Quick start

```toml
[dependencies]
datafox = { git = "https://github.com/leostera/datafox" }
```

The evaluator measured below is on `main`. Version 0.1.0 on crates.io predates it.
datafox needs Rust 1.85 or later.

```rust
use datafox::{
    DatafoxClient, DatafoxConfig, InMemoryStorage, Layered, Value, evaluate, parse_program,
};

fn main() -> datafox::Result<()> {
    // Facts: a small graph, kept in memory.
    let edges = [(1, 2), (2, 3), (3, 4)];
    let storage = InMemoryStorage::from_facts([(
        "edge".to_string(),
        edges
            .iter()
            .map(|&(from, to)| vec![Value::integer(from), Value::integer(to)])
            .collect(),
    )]);

    // Rules say what follows from the facts. The query after them asks the question.
    let program = parse_program(
        "path(X, Y) :- edge(X, Y).
         path(X, Z) :- path(X, Y), edge(Y, Z).
         path(1, To)",
    )?;

    // Evaluate the rules, then answer the query over the facts and what the rules derived.
    let derived = evaluate(&program, &storage, None)?;
    let layered = Layered::new(&storage, &derived);
    let datafox = DatafoxClient::new(DatafoxConfig::new(&layered))?;
    let mut reachable: Vec<Value> = datafox
        .eval(&program.queries[0])?
        .filter_map(|answer| answer.lookup("To").cloned())
        .collect();
    reachable.sort();

    assert_eq!(reachable, [2, 3, 4].map(Value::integer));
    Ok(())
}
```

## Writing programs

A program has facts and rules, followed by the queries to answer:

```prolog
% Facts: what's true. A program may state some of its own, next to the store's.
layer("http", 3).
layer("store", 1).

% Rules: what follows. A rule may be recursive.
path(X, Y) :- edge(X, Y).
path(X, Z) :- path(X, Y), edge(Y, Z).

% Negation, of a relation that doesn't depend on the rule's own.
unreachable(X) :- node(X), !path(1, X).

% An aggregate in the head, grouped by the head's other terms.
out(X, count(Y)) :- edge(X, Y).

% Queries come last, separated by `;`.
path(1, Y); out(X, N), N > 10; layer(Name, Level), startsWith(Name, "ht")
```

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
| Aggregate, in a rule's head | `out(X, count(Y))`, also `sum`, `min` and `max` |
| Comment | `% to the end of the line` |

| Builtin | Example |
| --- | --- |
| Equality and order | `A = B`, `A != B`, `Start < End`, `Start <= End`, `End > Start`, `End >= Start` |
| The same, by name | `eq(A, B)`, `lt(A, B)`, `lte(A, B)`, `gt(A, B)`, `gte(A, B)` |
| Order in time | `before(Start, End)`, `after(End, Start)` |
| Text | `startsWith(Name, "lint")`, `endsWith(Name, ".rs")`, `contains(Text, "dbg!")` |
| Text, negated | `notStartsWith(Name, "test")`, `notEndsWith(Name, ".rs")`, `notContains(Text, "dbg!")`, `!startsWith(Name, "test")` |
| Regular expressions | `matchesRegex(Text, "^dbg!")`, `notMatchesRegex(Text, "^dbg!")` |
| Arithmetic | `(X + 1) = Y`, `(X - 1) = 0`, `(X * 2) > 10`, `(X / 2) = 4` |

The rules a program must follow:

- Every variable in a rule's head, and every variable in a negated atom or a builtin,
  must first be bound by a positive atom.
- A rule may negate, or aggregate over, only relations that don't depend on its own.
  Otherwise evaluation fails with `NotStratifiable`, which names both relations.
- A relation has one arity everywhere it's used.

## Using datafox from Rust

| To | Use |
| --- | --- |
| Answer a query over your facts | `parse_query`, then `DatafoxClient::eval` |
| Evaluate rules, then query what they derive | `parse_program`, `evaluate`, then `Layered` |
| Evaluate only what some relations need | `evaluate(&program, &store, Some(&["out"]))` |
| Load facts from tab-separated text, on every core | `InMemoryStorage::load_facts` |
| Answer from your own store | implement `FactStore`, or `Storage` to stream facts asynchronously |
| Prepare a query once and run it many times | `DatafoxClient::prepare`, then `eval_prepared`. A `PreparedQuery` can be serialized. |
| Compile a program once for many stores | one `DatafoxEnvironment` with a `PlanningCache`, then `evaluate_in` |
| Add facts, relations and operators of your own | `Prelude` |
| Answer a query on several threads | `DatafoxConfig::parallel()` and `.threads(n)` |
| Get each answer as it's found | `DatafoxClient::stream` |
| Write queries back out, formatted | `format_query`, `format_queries` |

`Layered` is itself a store, so programs can build on each other: a library's relations
under the relations of your rules.

`evaluate` and `load_facts` use rayon's thread pool, which has every core by default.
To use fewer, set `RAYON_NUM_THREADS` or call them inside a pool's `install`.

`InMemoryStorage` keeps its facts as numbers, which makes it the fastest store to
evaluate over. A store of your own goes through the same API.

### Load facts from text

```rust
use datafox::{FactColumn, InMemoryStorage, evaluate, parse_program};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // One fact a line, with tabs between columns, as in Soufflé's `.facts` files.
    let edges = "1\t2\n2\t3\n3\t4\n"; // or std::fs::read("edge.facts")?
    let mut storage = InMemoryStorage::new();
    storage.load_facts(
        "edge",
        &[FactColumn::Integer, FactColumn::Integer],
        edges.as_bytes(),
    )?;

    let program = parse_program(
        "path(X, Y) :- edge(X, Y).
         path(X, Z) :- path(X, Y), edge(Y, Z).",
    )?;
    let derived = evaluate(&program, &storage, None)?;
    assert_eq!(derived.len("path"), 6);
    Ok(())
}
```

If a line is malformed, `load_facts` returns a `LoadError` with the line number and
loads none of the text.

### Compile once, evaluate over many stores

A `DatafoxEnvironment` with a planning cache compiles each program and query once, however
many stores you evaluate them over. Keep one for as long as your programs live.

```rust
use datafox::{
    DatafoxEnvironment, InMemoryStorage, PlanningCache, Value, evaluate_in, parse_program,
};

fn main() -> datafox::Result<()> {
    let program = parse_program(
        "path(X, Y) :- edge(X, Y).
         path(X, Z) :- path(X, Y), edge(Y, Z).",
    )?;
    let environment = DatafoxEnvironment::builder()
        .with_planning_cache(PlanningCache::unbounded())
        .build();

    // Chains of 1, 2 and 3 edges: the program is compiled for the first, and reused.
    for length in 1..=3 {
        let edges = (0..length)
            .map(|node| vec![Value::integer(node), Value::integer(node + 1)])
            .collect();
        let storage = InMemoryStorage::from_facts([("edge".to_string(), edges)]);
        let derived = evaluate_in(&environment, &program, &storage, None)?;
        assert_eq!(derived.len("path"), (length * (length + 1) / 2) as usize);
    }
    Ok(())
}
```

### Add your own facts and operators

A prelude holds what every query may use, whatever the store: facts, relations such as
`startsWith`, and operators such as `+`.

```rust
use datafox::{
    BinaryOperator, DatafoxClient, DatafoxConfig, InMemoryStorage, Prelude, Value,
    parse_query,
};

fn main() -> datafox::Result<()> {
    let prelude = Prelude::new()
        .with_fact("limit", [Value::integer(20)])
        .with_operator(BinaryOperator::from_option("plusTen", |left, right| {
            match (left, right) {
                (Value::Integer(left), Value::Integer(right)) => {
                    Some(Value::integer(left + right + 10))
                }
                _ => None,
            }
        }));
    let storage = InMemoryStorage::from_facts([(
        "size".to_string(),
        vec![
            vec![Value::string("small"), Value::integer(3)],
            vec![Value::string("large"), Value::integer(30)],
        ],
    )]);

    let datafox = DatafoxClient::new(DatafoxConfig::new(&storage).with_prelude(prelude))?;
    let query = parse_query("size(Name, Size), limit(Limit), (Size plusTen 0) > Limit")?;
    let names: Vec<Value> = datafox
        .eval(&query)?
        .filter_map(|answer| answer.lookup("Name").cloned())
        .collect();

    assert_eq!(names, [Value::string("large")]);
    Ok(())
}
```

## Performance

Time to answer at the largest size of each benchmark, in ms. That's from starting the
process to having the answer: reading the facts, evaluating the program, and printing how
many answers there are. Each time is the median of 3 runs on a Mac Studio (M1 Ultra, 20
cores), at commit `3c55d32`, while the machine was also running other work.

| Benchmark, largest size | Fastest other engine, 1 thread | datafox, 1 thread | datafox, every core |
| --- | --- | --- | --- |
| Transitive closure of a 2,000-node chain | 172.5, Ascent | 42.3, 4.1× faster | 42.9, 4.0× faster |
| Transitive closure of a random graph, 2,000 nodes | 231.2, Ascent | 91.0, 2.5× faster | 73.7, 3.1× faster |
| Reachability in a random graph, 4M nodes and 16M edges | 1,702.4, datafrog | 1,379.5, 1.2× faster | 188.5, 9.0× faster |
| Same generation in a binary tree of depth 11 | 347.1, datafrog | 131.5, 2.6× faster | 68.5, 5.1× faster |
| Andersen's points-to analysis, 40,000 variables | 2,062.3, Ascent | 178.2, 11.6× faster | 117.4, 17.6× faster |
| Unreachable nodes, 4M nodes and 8M edges | 990.0, datafrog | 1,013.6, 1.0× slower | 155.1, 6.4× faster |
| Out-degrees, a count and a max, 4M nodes | 3,382.3, Ascent | 604.7, 5.6× faster | 147.5, 22.9× faster |
| Unused and cross-file symbols in code, 2M symbols | 3,794.6, Ascent | 2,917.5, 1.3× faster | 460.1, 8.2× faster |

The other engines ran on one thread. Homebrew's Soufflé has no OpenMP, and Ascent, Crepe
and datafrog ran their sequential evaluators. So the last column compares datafox on every
core with the others on one, not like with like. Ascent, Crepe and datafrog compile each
program into their binary, while datafox and Soufflé's interpreter read it when they run.

At the smallest sizes, starting threads can cost more than it saves. The smallest random
graph takes datafox 8.6 ms on one thread and 18.7 ms on every core. The smallest code
benchmark takes datafox 39.4 ms on one thread, 1.1× slower than Ascent's 36.2.
[bench/README.md](bench/README.md) describes the benchmarks and how they're measured, and
[bench/results](bench/results) has every engine's numbers at every size.

## Correct answers

Before a benchmark times an engine, it compares that engine's answers with Soufflé's, as
sets of rows. A point whose answers differ isn't a result. `oracle` generates random
programs and facts, with joins, recursion, negation, comparisons and arithmetic, and
checks that datafox gives Soufflé's answers on each one. When they disagree, it shrinks
the program to a small failing case. Both are described in
[bench/README.md](bench/README.md). The parser and evaluator are also fuzzed
([fuzz/README.md](fuzz/README.md)).

## Learn more

- **API reference:** `cargo doc -p datafox --open`, or [docs.rs](https://docs.rs/datafox)
  for the released version.
- **[ARCHITECTURE.md](ARCHITECTURE.md):** how datafox works inside, and where each part
  lives.
- **[CONTRIBUTING.md](CONTRIBUTING.md):** how to build, test, benchmark and send changes.
- **[docs/rfds](docs/rfds):** the designs behind it, with the measurements that shaped
  them.

## License

MIT. See [LICENSE](LICENSE).
