/**
 * The datafox landing page: warm paper, fox mark, 1-click agent onboarding and install,
 * twig-style horizontal bar chart of speedups, interactive Rust/Datalog walkthrough,
 * full multi-engine table, capability comparison, and correctness notes.
 */
import { BENCHMARK } from './benchmark.ts';
import { EXAMPLES, paint } from './examples.ts';
import { esc } from './html.ts';
import { foxMark } from './mark.ts';
import { CRATE_SPEC, onboardPrompt, ORIGIN, REPO } from './onboarding.ts';
import {
  barComparisonCard,
  capabilityTable,
  engineTable,
  provenance,
} from './results.ts';

const AGENTS = ['pi', 'claude', 'codex', 'opencode'];

const INSTALLS = [
  { id: 'cargo', label: 'cargo', cmd: 'cargo add datafox' },
  { id: 'toml', label: 'Cargo.toml', cmd: `datafox = "${CRATE_SPEC}"` },
];

export const TAGLINE = 'fast, streaming, embeddable datalog engine';
export const DESCRIPTION =
  'Give it facts—a graph, a codebase, a program’s variables—and rules that say what follows. Ask questions and stream every answer, fast. Parsed at runtime, no code generation, no unsafe.';

export function landing(): string {
  const marks = AGENTS.map(
    (agent) => `<img src="/logos/${agent}.svg" width="22" height="22" alt="">`,
  ).join('');
  const installTabs = INSTALLS.map(
    (item, i) =>
      `<button type="button" class="install-tab" data-install-cmd="${esc(item.cmd)}" aria-pressed="${i === 0}">${esc(item.label)}</button>`,
  ).join('');
  const tabs = EXAMPLES.map(
    (ex, i) =>
      `<button type="button" role="tab" id="tab-${ex.id}" aria-controls="panel-${ex.id}" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}"><span class="n">${i + 1}</span><span><b>${esc(ex.name)}</b> ${esc(ex.caption)}</span></button>`,
  ).join('\n      ');
  const panels = EXAMPLES.map(
    (ex, i) => `<figure class="panel editor" role="tabpanel" id="panel-${ex.id}" aria-labelledby="tab-${ex.id}"${i === 0 ? '' : ' hidden'}>
        <div class="chrome" aria-hidden="true"><i></i><i></i><i></i><span>${esc(ex.title)}</span></div>
        <pre>${paint(ex.code, ex.lang)}</pre>
      </figure>`,
  ).join('\n      ');

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#fbf8f4" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#161211" media="(prefers-color-scheme: dark)">
<meta name="description" content="${esc(DESCRIPTION)}">
<meta property="og:title" content="datafox: ${esc(TAGLINE)}">
<meta property="og:description" content="${esc(DESCRIPTION)}">
<meta property="og:type" content="website">
<meta property="og:url" content="${ORIGIN}/">
<meta property="og:image" content="${ORIGIN}/og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<link rel="stylesheet" href="/site.css">
<script src="/site.js" defer></script>
<title>datafox: ${esc(TAGLINE)}</title>
</head>
<body>
<a class="github-link" href="${REPO}" aria-label="datafox on GitHub" title="datafox on GitHub"><img src="/github.svg" width="24" height="24" alt=""></a>
<div class="page">
<header class="hero">
  ${foxMark(84)}
  <h1 id="title">datafox</h1>
  <p class="tagline">${esc(TAGLINE)}</p>
  <p class="description">${esc(DESCRIPTION)}</p>
  <div class="actions">
    <div class="onboard-action">
      <button class="onboard" type="button" data-copy="${esc(onboardPrompt)}" data-toast="Prompt copied: paste it into your agent">
        <span>Use datafox with your agent</span><span class="marks">${marks}</span>
      </button>
      <p class="copy-toast" role="status" hidden></p>
    </div>
    <div class="install" aria-label="Install datafox">
      <div class="install-tabs" role="group" aria-label="Install method">${installTabs}</div>
      <div class="install-cmd-wrap">
        <code class="install-cmd">${esc(INSTALLS[0]!.cmd)}</code>
        <button type="button" class="install-copy" data-copy="${esc(INSTALLS[0]!.cmd)}" data-toast="Copied">Copy</button>
        <p class="copy-toast" role="status" hidden></p>
      </div>
    </div>
  </div>
</header>
<main>
  <section class="benchmarks" aria-label="Time to answer compared with the fastest other Datalog engine">
${barComparisonCard(BENCHMARK)}
  </section>
  <section class="results shots" aria-labelledby="walkthrough">
    <h2 id="walkthrough">From facts to answers, in Rust</h2>
    <p>Load facts from tab-separated text or Rust structs, write rules with recursion, negation and aggregates, and evaluate or stream answers in-process—no macro recompile, no build step.</p>
    <div class="turn">
      <div class="steps" role="tablist" aria-orientation="vertical" aria-label="Walkthrough steps">
      ${tabs}
      </div>
      <div class="screen">
      ${panels}
      </div>
    </div>
  </section>
  <section class="results" aria-labelledby="speed">
    <h2 id="speed">Every engine, side by side</h2>
    <p>End-to-end wall clock at the largest size of each benchmark: starting the process, loading facts, evaluating rules, and printing the answer count. Each engine is shown at its fastest working thread count.</p>
${engineTable(BENCHMARK)}
    <p class="note">${provenance(BENCHMARK)}</p>
${BENCHMARK.notes.map((note) => `    <p class="note">${esc(note)}</p>`).join('\n')}
  </section>
  <section class="results" aria-labelledby="caps">
    <h2 id="caps">What’s built in</h2>
    <p>A Datalog engine you can embed directly in a Rust binary without shipping a C++ compiler or recompiling when rules change. ✓ supported; ◐ partial; — not supported.</p>
${capabilityTable(BENCHMARK)}
  </section>
  <section class="results" aria-labelledby="correct">
    <h2 id="correct">Verified against Soufflé</h2>
    <p>Before timing anything, every benchmark compares each engine’s derived relations against Soufflé’s as sets of rows—a run whose answers differ isn’t a result. Alongside the benchmarks, <code>oracle</code> generates tens of thousands of random programs with recursion, negation, comparisons and arithmetic, checks datafox against Soufflé, and shrinks any disagreement to a minimal reproducer. The parser and evaluator are continuously fuzzed, and the core adaptive dense representation theorems are mechanized in Lean 4 with zero <code>sorry</code>.</p>
    <p class="learn-links"><a href="/paper.pdf">Systems Paper (PDF)</a> · <a href="/add-datalog.pdf">Adaptive Dense Paper (PDF)</a> · <a href="${REPO}/tree/main/formal">Lean 4 proofs</a> · <a href="https://docs.rs/datafox">API docs</a> · <a href="${REPO}/blob/main/ARCHITECTURE.md">Architecture</a> · <a href="${REPO}/tree/main/bench">Benchmark harness</a></p>
  </section>
</main>
<footer>
  <p>made with &lt;3 by <a href="https://github.com/leostera">@leostera</a> at <a href="https://cloudflare.com">@cloudflare</a></p>
  <p class="links"><a href="${REPO}">GitHub</a> · <a href="https://crates.io/crates/datafox">crates.io</a> · <a href="https://docs.rs/datafox">docs.rs</a> · <a href="/paper.pdf">Paper</a> · <a href="/add-datalog.pdf">Theory</a> · <a href="/llms.txt">llms.txt</a></p>
</footer>
</div>
</body>
</html>`;
}
