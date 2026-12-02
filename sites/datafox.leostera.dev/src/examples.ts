/**
 * Four steps showing how datafox embeds in a Rust program: loading facts, writing rules,
 * evaluating & querying, and caching or extending the engine.
 */
import { esc } from './html.ts';

export interface Example {
  id: string;
  name: string;
  caption: string;
  title: string;
  lang: 'rust' | 'datalog';
  code: string;
}

export const EXAMPLES: Example[] = [
  {
    id: 'facts',
    name: 'Load facts',
    caption: 'from tab-separated files on every core, or straight from Rust.',
    title: 'src/load.rs',
    lang: 'rust',
    code: `use datafox::{FactColumn, InMemoryStorage, NumberedFactsBuilder};

// 1. Load tab-separated .facts files in parallel (16M edges in 68 ms).
let mut store = InMemoryStorage::new();
store.load_facts(
    "edge",
    &[FactColumn::Integer, FactColumn::Integer],
    std::fs::read("edge.facts")?.as_slice(),
)?;

// 2. Or build dense-numbered facts directly from Rust structs.
let mut facts = NumberedFactsBuilder::new();
let a = facts.str("http::handle");
let b = facts.str("store::query");
facts.push("call", &[a, b]);
let store = InMemoryStorage::from_numbered(facts.finish());`,
  },
  {
    id: 'rules',
    name: 'Write rules',
    caption: 'recursion, stratified negation, aggregates, and string or regex builtins.',
    title: 'analysis.dfx',
    lang: 'datalog',
    code: `% Facts can live in the store or right in the program.
entry("main").

% Recursive reachability over your graph.
path(X, Y) :- edge(X, Y).
path(X, Z) :- path(X, Y), edge(Y, Z).

% Stratified negation: what no entry point can reach.
unreachable(X) :- node(X), !entry(X), !path(E, X), entry(E).

% Aggregates in rule heads: count, sum, min, max.
out_degree(X, count(Y)) :- edge(X, Y).

% Queries follow the rules, separated by ';'.
unreachable(X); out_degree(X, N), N > 10, !startsWith(X, "test_")`,
  },
  {
    id: 'eval',
    name: 'Evaluate & query',
    caption: 'parse at runtime, derive what follows, and read typed answers.',
    title: 'src/main.rs',
    lang: 'rust',
    code: `use datafox::{
    DatafoxClient, DatafoxConfig, Layered, Value, evaluate, parse_program,
};

let program = parse_program(
    "path(X, Y) :- edge(X, Y).
     path(X, Z) :- path(X, Y), edge(Y, Z).
     path(1, To)",
)?;

// Evaluate the rules, then layer what they derive over the base facts.
let derived = evaluate(&program, &store, None)?;
let layered = Layered::new(&store, &derived);
let client = DatafoxClient::new(DatafoxConfig::new(&layered))?;

let reachable: Vec<Value> = client
    .eval(&program.queries[0])?
    .filter_map(|row| row.lookup("To").cloned())
    .collect();`,
  },
  {
    id: 'embed',
    name: 'Cache & extend',
    caption: 'compile once for many stores, or plug in custom operators and stores.',
    title: 'src/env.rs',
    lang: 'rust',
    code: `use datafox::{
    BinaryOperator, DatafoxEnvironment, PlanningCache, Prelude, Value,
    evaluate_in,
};

// Compile programs once and reuse the plan across snapshots.
let env = DatafoxEnvironment::builder()
    .with_planning_cache(PlanningCache::unbounded())
    .build();
let derived = evaluate_in(&env, &program, &store, Some(&["path"]))?;

// Add domain facts and operators with a Prelude.
let prelude = Prelude::new()
    .with_fact("limit", [Value::integer(20)])
    .with_operator(BinaryOperator::from_option("plusTen", |l, r| match (l, r) {
        (Value::Integer(a), Value::Integer(b)) => Some(Value::integer(a + b + 10)),
        _ => None,
    }));`,
  },
];

const RUST_KEYWORDS =
  /\b(use|let|mut|fn|pub|match|Some|None|for|in|if|else|return|struct|impl)\b/g;

/** Lightweight, deterministic syntax painting for Rust and Datalog snippets. */
export function paint(code: string, lang: 'rust' | 'datalog'): string {
  let inString = false;
  return code
    .split('\n')
    .map((line) => {
      const escaped = esc(line);
      if (lang === 'datalog') {
        if (/^\s*%/.test(line)) return `<span class="c">${escaped}</span>`;
        return escaped
          .replace(/&quot;[^&]*&quot;/g, '<span class="s">$&</span>')
          .replace(/(:-|\bcount\b|\bsum\b|\bmin\b|\bmax\b)/g, '<span class="k">$1</span>');
      }
      if (inString) {
        const close = escaped.indexOf('&quot;');
        if (close < 0) return `<span class="s">${escaped}</span>`;
        inString = false;
        const head = `<span class="s">${escaped.slice(0, close + 6)}</span>`;
        return head + escaped.slice(close + 6);
      }
      const commentIdx = escaped.indexOf('//');
      const codePart = commentIdx >= 0 ? escaped.slice(0, commentIdx) : escaped;
      const commentPart =
        commentIdx >= 0 ? `<span class="c">${escaped.slice(commentIdx)}</span>` : '';
      const strings: string[] = [];
      let masked = codePart.replace(/&quot;(?:[^&]|&(?!quot;))*?&quot;/g, (m) => {
        strings.push(`<span class="s">${m}</span>`);
        return `\u0000${strings.length - 1}\u0000`;
      });
      const openIdx = masked.indexOf('&quot;');
      if (openIdx >= 0) {
        inString = true;
        strings.push(`<span class="s">${masked.slice(openIdx)}</span>`);
        masked = `${masked.slice(0, openIdx)}\u0000${strings.length - 1}\u0000`;
      }
      const highlighted = masked
        .replace(RUST_KEYWORDS, '<span class="k">$1</span>')
        .replace(/\u0000(\d+)\u0000/g, (_, idx) => strings[Number(idx)]!);
      return highlighted + commentPart;
    })
    .join('\n');
}
