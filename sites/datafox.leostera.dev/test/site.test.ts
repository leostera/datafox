import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { BENCHMARK } from '../src/benchmark.ts';
import { EXAMPLES, paint } from '../src/examples.ts';
import { esc } from '../src/html.ts';
import { faviconSvg } from '../src/mark.ts';
import { CRATE_VERSION } from '../src/onboarding.ts';
import { barComparisonCard, formatRatio, formatTime } from '../src/results.ts';
import { handle } from '../src/worker.ts';

test('the landing page names datafox, uses the right tagline, shows every walkthrough tab, and links llms.txt', async () => {
  const res = handle(new Request('https://datafox.leostera.dev/'))!;
  expect(res.status).toBe(200);
  expect(res.headers.get('content-security-policy')).toContain("style-src 'self'");
  const page = await res.text();
  expect(page).toContain('<h1 id="title">datafox</h1>');
  expect(page).toContain('fast, streaming, embeddable datalog engine');
  for (const ex of EXAMPLES) expect(page).toContain(`role="tabpanel" id="panel-${ex.id}"`);
  expect(page).toContain('https://datafox.leostera.dev/llms.txt');
  expect(page).toContain('cargo add datafox');
  expect(page).not.toContain('style="');
});

test('llms.txt tells an agent how to add datafox, load facts, write rules, and evaluate', async () => {
  const res = handle(new Request('https://datafox.leostera.dev/llms.txt'))!;
  expect(res.status).toBe(200);
  expect(res.headers.get('content-type')).toContain('text/plain');
  const text = await res.text();
  for (const section of [
    '## Add datafox to a Rust project',
    '## Choose how to supply facts',
    '## Write rules and queries',
    '## Evaluate and query',
    'NumberedFactsBuilder',
    'DatafoxEnvironment',
  ]) {
    expect(text).toContain(section);
  }
});

test('static assets return null from handle, and pages only allow GET and HEAD', async () => {
  expect(handle(new Request('https://datafox.leostera.dev/site.css'))).toBeNull();
  expect(handle(new Request('https://datafox.leostera.dev/', { method: 'POST' }))!.status).toBe(
    405,
  );
  expect(
    await handle(new Request('https://datafox.leostera.dev/', { method: 'HEAD' }))!.text(),
  ).toBe('');
});

test('code examples are escaped and syntax-painted safely', () => {
  expect(paint('// <note>', 'rust')).toBe('<span class="c">// &lt;note&gt;</span>');
  expect(paint('let x = "a & b";', 'rust')).toBe(
    '<span class="k">let</span> x = <span class="s">&quot;a &amp; b&quot;</span>;',
  );
  expect(paint('% comment', 'datalog')).toBe('<span class="c">% comment</span>');
  expect(paint('out(X, count(Y)) :- edge(X, Y).', 'datalog')).toContain(
    '<span class="k">count</span>',
  );
});

test('the page includes every workload, capability, and provenance commit', async () => {
  const page = await handle(new Request('https://datafox.leostera.dev/'))!.text();
  for (const w of BENCHMARK.workloads) expect(page).toContain(esc(w.name));
  for (const c of BENCHMARK.capabilities) expect(page).toContain(esc(c.feature));
  for (const commit of BENCHMARK.provenance.commits) expect(page).toContain(commit);
});

test('bar comparison card renders thread and GPU panels with SVG bars and ratios', () => {
  const card = barComparisonCard(BENCHMARK);
  expect(card).toContain('data-mode-panel="par"');
  expect(card).toContain('data-mode-panel="1t" hidden');
  expect(card).toContain('data-mode-panel="gpu" hidden');
  expect(card).toContain('data-mode="gpu"');
  expect(card).toContain('GPU vs CPU');
  expect(card).toContain('20.0× faster');
  expect(card).toContain('15.1× faster');
  expect(card).toContain('10.7× faster');
  expect(card).toContain('8.7× faster');
  expect(card).toContain('5.0× faster');
  expect(card).toContain('3.7× faster');
  expect(card).toContain('2.3× faster');
  expect(card).toContain('2.0× faster');
  expect(card).toContain('1.3× faster');
  expect(card).toContain('CPU fallback');
  expect(card).not.toContain('slower');
  expect(card).not.toContain('style="');
});

test('formatting helpers render times and ratios cleanly', () => {
  expect(formatTime(42.3)).toBe('42.3 ms');
  expect(formatTime(134.1)).toBe('134 ms');
  expect(formatTime(1702.4)).toBe('1.70 s');
  expect(formatTime(15731)).toBe('15.7 s');
  expect(formatRatio(3134.4, 134.1)).toEqual({ label: '23.4× faster', slower: false });
  expect(formatRatio(990.0, 1013.6)).toEqual({ label: '1.0× slower', slower: true });
});

test('crate version matches Cargo.toml and public/favicon.svg matches mark.ts', () => {
  const cargoToml = readFileSync(join(import.meta.dir, '../../../Cargo.toml'), 'utf8');
  expect(cargoToml).toContain(`version = "${CRATE_VERSION}"`);
  const favicon = readFileSync(join(import.meta.dir, '../public/favicon.svg'), 'utf8');
  expect(favicon).toBe(faviconSvg());
});
