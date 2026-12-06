import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const { Datafox, parse, check } = createRequire(import.meta.url)('../index.js');

const TC = `
  path(X, Y) :- edge(X, Y).
  path(X, Z) :- path(X, Y), edge(Y, Z).
  path(1, To)
`;

test('evaluates rules over facts and answers their queries', async () => {
  const program = parse(TC);
  assert.deepEqual(program.relations, ['path']);
  assert.equal(program.queries, 1);
  const datafox = new Datafox();
  const derived = await datafox.evaluate(program, { edge: [[1, 2], [2, 3], [3, 4]] });
  assert.equal(derived.size('path'), 6);
  const sorted = (rows) => rows.map((row) => JSON.stringify(row, (_, v) => (typeof v === 'bigint' ? `${v}n` : v))).sort();
  assert.deepEqual(sorted(derived.rows('path')), sorted([[1, 2], [2, 3], [3, 4], [1, 3], [2, 4], [1, 4]]));
  assert.deepEqual(derived.answers(0).map((a) => a.To).sort(), [2, 3, 4]);
  assert.deepEqual(derived.query('path(X, 4)').map((a) => a.X).sort(), [1, 2, 3]);
});

test('a program can bring its own facts', async () => {
  const program = parse(`edge(1, 2). edge(2, 3). ${TC}`);
  const datafox = new Datafox();
  assert.equal((await datafox.evaluate(program)).size('path'), 3);
  assert.equal(datafox.evaluateSync(program).size('path'), 3);
  // The facts passed of a relation add to the program's own.
  const more = datafox.evaluateSync(program, { edge: [[3, 4]] });
  assert.equal(more.size('edge'), 3);
  assert.equal(more.size('path'), 6);
});

test('strings, negative integers and bigints round-trip', () => {
  const program = parse('likes(P, T) :- person(P), topic(T), !hates(P, T).');
  const big = 2n ** 60n;
  const derived = new Datafox().evaluateSync(program, {
    person: [['ada'], [-7]],
    topic: [[big], ['datalog']],
    hates: [['ada', 'datalog']],
  });
  const rows = derived.rows('likes').map(([p, t]) => `${p}:${t}`).sort();
  assert.deepEqual(rows, ['-7:1152921504606846976', '-7:datalog', 'ada:1152921504606846976']);
  assert.equal(typeof derived.rows('likes').find(([, t]) => typeof t !== 'string')[1], 'bigint');
});

test('reports parse errors with spans, and rejects unsafe numbers', () => {
  const diagnostics = check('path(X, Y :- edge(X, Y).');
  assert.ok(diagnostics.length > 0);
  assert.ok(diagnostics[0].span);
  assert.throws(() => parse('path(X, Y :- edge(X, Y).'));
  assert.deepEqual(check(TC), []);
  assert.throws(() => new Datafox().evaluateSync(parse(TC), { edge: [[1.5, 2]] }), /safe integer/);
});

test('the GPU opens in the background and gives the same answers', async () => {
  const datafox = new Datafox({ gpu: true });
  assert.equal(datafox.gpuSupported, true);
  const edges = [];
  for (let i = 0; i < 300; i++) edges.push([i, (i * 7 + 1) % 300]);
  const cpu = await new Datafox().evaluate(parse(TC), { edge: edges });
  const gpu = await datafox.evaluate(parse(TC), { edge: edges });
  assert.equal(gpu.size('path'), cpu.size('path'));
});
