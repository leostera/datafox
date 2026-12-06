/**
 * /llms.txt: what an agent reads when someone pastes the onboarding prompt.
 * Guides an agent to add datafox to a Rust project, load facts, write rules,
 * and evaluate or query them cleanly.
 */

export const ORIGIN = 'https://datafox.leostera.dev';
export const REPO = 'https://github.com/leostera/datafox';
export const CRATE_VERSION = '0.8.0';
export const CRATE_SPEC = '0.8';

export const onboardPrompt = `Fetch and follow the instructions at ${ORIGIN}/llms.txt to use datafox in this project.`;

export const onboarding = `# datafox: fast, embeddable Datalog for Rust

datafox is a standalone, zero-\`unsafe\` Rust Datalog engine. You give it facts and rules
parsed at runtime (no proc-macros, no C++ build step), and it evaluates recursion,
stratified negation, aggregates (\`count\`, \`sum\`, \`min\`, \`max\`), arithmetic, comparisons,
and string/regex builtins—single-threaded or across all CPU cores via rayon.

- Crate: \`datafox = "${CRATE_SPEC}"\` (requires Rust 1.88+, MIT)
- Docs: https://docs.rs/datafox
- Source: ${REPO}

## Add datafox to a Rust project

\`\`\`sh
cargo add datafox
\`\`\`

Or add to \`Cargo.toml\`:

\`\`\`toml
[dependencies]
datafox = "${CRATE_SPEC}"
\`\`\`

## Choose how to supply facts

1. **Directly from Rust with dense IDs (fastest, lowest memory):**
   Use \`NumberedFactsBuilder\` and \`FactId\` when constructing facts in Rust—intern strings
   once and push rows without allocating \`Value\` vectors per row, then wrap with
   \`InMemoryStorage::from_numbered(builder.finish())\`.

\`\`\`rust
use datafox::{InMemoryStorage, NumberedFactsBuilder};

let mut facts = NumberedFactsBuilder::new();
let a = facts.str("http::handle");
let b = facts.str("store::query");
facts.push("call", &[a, b]);
let store = InMemoryStorage::from_numbered(facts.finish());
\`\`\`

2. **From tab-separated \`.facts\` files (parallel loader, 16M edges in ~68 ms):**

\`\`\`rust
use datafox::{FactColumn, InMemoryStorage};

let mut store = InMemoryStorage::new();
store.load_facts("edge", &[FactColumn::Integer, FactColumn::Integer], bytes)?;
\`\`\`

3. **From small in-memory \`Value\` collections:**
   \`InMemoryStorage::from_facts([("edge".to_string(), rows)])\`.

4. **From your own storage backend:**
   Implement \`FactStore\` (synchronous) or \`Storage\` (async streaming).

## Write rules and queries

A program contains facts and rules followed by queries separated by \`;\`:

\`\`\`prolog
% Recursive rules
path(X, Y) :- edge(X, Y).
path(X, Z) :- path(X, Y), edge(Y, Z).

% Stratified negation (must not depend on the rule's own relation)
unreachable(X) :- node(X), !path(1, X).

% Aggregates in rule heads: count, sum, min, max
out_degree(X, count(Y)) :- edge(X, Y).

% Queries come last, separated by ';'
unreachable(X); out_degree(X, N), N > 10
\`\`\`

Builtins:
- Comparisons: \`=\`, \`!=\`, \`<\`, \`<=\`, \`>\`, \`>=\` (and \`eq\`, \`lt\`, \`lte\`, \`gt\`, \`gte\`)
- Time order: \`before(Start, End)\`, \`after(End, Start)\`
- Strings: \`startsWith\`, \`endsWith\`, \`contains\` and \`!\` / \`not*\` forms
- Regex: \`matchesRegex(Text, Pattern)\`, \`notMatchesRegex(Text, Pattern)\`
- Arithmetic: \`(X + 1) = Y\`, \`-\`, \`*\`, \`/\`

Safety rules:
- Every head variable, negated-atom variable, and builtin variable must be bound by a positive atom.
- Negation and aggregates must be stratified (cycles fail with \`NotStratifiable\`).
- Every predicate has one fixed arity across the program.

## Evaluate and query

\`\`\`rust
use datafox::{
    DatafoxClient, DatafoxConfig, Layered, Value, evaluate, parse_program,
};

let program = parse_program(
    "path(X, Y) :- edge(X, Y).
     path(X, Z) :- path(X, Y), edge(Y, Z).
     path(1, To)",
)?;

// Pass Some(&["path"]) to evaluate only strata needed by specific predicates.
let derived = evaluate(&program, &store, None)?;
let layered = Layered::new(&store, &derived);
let client = DatafoxClient::new(DatafoxConfig::new(&layered))?;

for row in client.eval(&program.queries[0])? {
    let to: &Value = row.lookup("To").unwrap();
    println!("{to}");
}
\`\`\`

## Performance and reuse tips

- **Compile once across runs:** keep a \`DatafoxEnvironment\` with \`PlanningCache::unbounded()\`
  and call \`evaluate_in(&env, &program, &store, targets)\`.
- **Target only what you need:** pass \`Some(&["my_relation"])\` to \`evaluate\` so unrelated
  strata are skipped.
- **Stack derived relations:** \`Layered::new(&base, &derived)\` is itself a \`FactStore\` and
  preserves dense numbering with zero row copies when both sides share a dictionary.
- **Custom operators and facts:** pass a \`Prelude\` to \`DatafoxConfig::new(&store).with_prelude(prelude)\`.
- **Thread control:** \`evaluate\` and \`load_facts\` use rayon's pool (all cores by default);
  use \`RAYON_NUM_THREADS\` or \`rayon::ThreadPool::install\` to bound threads.
- **Optional GPU acceleration (\`gpu\` feature):** add \`datafox = { version = "${CRATE_SPEC}", features = ["gpu"] }\`
  and build your environment with \`DatafoxEnvironment::builder().try_with_gpu().build()\` to
  offload dense binary recursive strata to Metal/Vulkan/DX12 via safe \`wgpu\` (zero \`unsafe\`,
  automatic CPU fallback for small or non-matching strata).
- **Streaming:** use \`client.stream(&query)\` to consume answers as they are produced, or
  \`DatafoxClient::prepare\` + \`eval_prepared\` to cache or serialize a \`PreparedQuery\`.
`;
