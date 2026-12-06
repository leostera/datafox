# @leostera/datafox

Fast, streaming, embeddable Datalog for Node.js and Bun: the [datafox](https://datafox.leostera.dev)
engine as a native addon. It evaluates on every core, and on the GPU (Metal, Vulkan, DX12) when you
ask it to.

```sh
npm install @leostera/datafox
```

Prebuilt for macOS (arm64, x64), Linux (x64, arm64; glibc and musl) and Windows (x64): no Rust
toolchain needed.

```js
import { Datafox, parse } from '@leostera/datafox';

// Rules say what follows from the facts. The query after them asks the question.
const program = parse(`
  path(X, Y) :- edge(X, Y).
  path(X, Z) :- path(X, Y), edge(Y, Z).
  path(1, To)
`);

const datafox = new Datafox();
const derived = await datafox.evaluate(program, {
  edge: [[1, 2], [2, 3], [3, 4]],
});

derived.size('path');            // 6
derived.rows('path');            // [[1, 2], [2, 3], ...]
derived.answers(0);              // [{ To: 2 }, { To: 3 }, { To: 4 }]
derived.query('path(X, 4)');     // [{ X: 3 }, { X: 2 }, { X: 1 }]
```

## API

- `parse(source)` parses a program's facts, rules and queries, and throws if it doesn't parse or
  can't be stratified. `check(source)` returns the problems instead, each with its message and
  byte span.
- `new Datafox({ gpu })` makes an engine. With `gpu: true` it opens the GPU in the background,
  once, and uses it for large recursive strata; everything else runs on the CPU, with the same
  answers. Keep one around rather than opening the GPU again for each evaluation.
- `datafox.evaluate(program, facts?)` evaluates off the JavaScript thread and resolves to what the
  program derives. `evaluateSync` blocks until it's done. Without `facts`, a program runs over the
  facts it states itself. A relation holds the `facts` you pass of it, the program's own facts
  of it, and what its rules derive from them all.
- `derived.size(relation)`, `derived.rows(relation)`, `derived.answers(index)` for the program's
  queries, and `derived.query(text)` for any other query, over the facts and what was derived.
  Rows and answers come in no particular order: sort them if you need one.

Facts are rows of values. A value is a string, an integer `number` (up to
`Number.MAX_SAFE_INTEGER`) or a `bigint` (any 64-bit integer); integers come back as numbers when
they fit, bigints otherwise.

## Building from source

```sh
cd bindings/node
npm install
npm run build   # napi build --platform --release --features gpu
npm test        # node --test; bun test works too
```

MIT licensed.
