/**
 * Renders the twig-style horizontal bar comparison card, full engine table,
 * capability comparison table, and provenance note.
 */
import type { BenchmarkData, CapabilityCell, EngineCell, EngineId, Workload } from './benchmark.ts';
import { esc } from './html.ts';
import { REPO } from './onboarding.ts';

function inline(text: string): string {
  return esc(text).replace(/`([^`]+)`/g, '<code>$1</code>');
}

export function formatTime(ms: number): string {
  if (ms < 100) return `${ms.toFixed(1)} ms`;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
}

export function formatRatio(otherMs: number, datafoxMs: number): { label: string; slower: boolean } {
  if (datafoxMs <= otherMs) {
    const ratio = otherMs / datafoxMs;
    return { label: `${ratio.toFixed(1)}× faster`, slower: false };
  }
  const ratio = datafoxMs / otherMs;
  return { label: `${ratio.toFixed(1)}× slower`, slower: true };
}

/** A bar as SVG, sized with an attribute so strict CSP (style-src 'self') needs no inline styles. */
function svgBar(kind: 'other' | 'us', pct: number): string {
  return `<svg class="bar-track" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect class="bar-fill ${kind}" width="${pct.toFixed(2)}" height="10"/></svg>`;
}

function barRows(workloads: Workload[], mode: 'par' | '1t'): string {
  return workloads
    .map((w) => {
      const dfMs = mode === 'par' ? w.datafoxPar.ms : w.datafox1T;
      const dfLabel = mode === 'par' ? `datafox ${w.datafoxPar.threads}T` : 'datafox 1T';
      const otherLabel = `${w.fastestOther.label} ${w.fastestOther.threads}T`;
      const maxMs = Math.max(dfMs, w.fastestOther.ms);
      const otherPct = Math.max(1.5, (w.fastestOther.ms / maxMs) * 100);
      const dfPct = Math.max(1.5, (dfMs / maxMs) * 100);
      const ratio = formatRatio(w.fastestOther.ms, dfMs);
      return `    <div class="bar-group">
      <div class="bar-head">
        <span class="bar-title"><b>${esc(w.name)}</b> <small>${esc(w.scale)}</small></span>
        <span class="bar-badge${ratio.slower ? ' slower' : ''}">${esc(ratio.label)}</span>
      </div>
      <div class="bar-row">
        <span class="bar-engine">${esc(otherLabel)}</span>
        ${svgBar('other', otherPct)}
        <span class="bar-val">${formatTime(w.fastestOther.ms)}</span>
      </div>
      <div class="bar-row">
        <span class="bar-engine us-label">${esc(dfLabel)}</span>
        ${svgBar('us', dfPct)}
        <span class="bar-val us-val">${formatTime(dfMs)}</span>
      </div>
    </div>`;
    })
    .join('\n');
}

function gpuBarRows(workloads: Workload[]): string {
  // Show GPU-offloaded workloads first (sorted by speedup), followed by automatic CPU-fallback workloads.
  const ordered = [...workloads].sort((a, b) => {
    const offDiff = Number(b.gpuEval.offloaded) - Number(a.gpuEval.offloaded);
    if (offDiff !== 0) return offDiff;
    return b.gpuEval.cpuMs / b.gpuEval.gpuMs - a.gpuEval.cpuMs / a.gpuEval.gpuMs;
  });
  return ordered
    .map((w) => {
      const { cpuMs, gpuMs, offloaded } = w.gpuEval;
      const maxMs = Math.max(cpuMs, gpuMs);
      const cpuPct = Math.max(1.5, (cpuMs / maxMs) * 100);
      const gpuPct = Math.max(1.5, (gpuMs / maxMs) * 100);
      const ratio = formatRatio(cpuMs, gpuMs);
      const badge = offloaded ? ratio.label : 'CPU fallback';
      const badgeCls = offloaded ? (ratio.slower ? ' slower' : '') : ' fallback';
      const gpuLabel = offloaded ? 'datafox GPU' : 'datafox GPU (CPU)';
      return `    <div class="bar-group">
      <div class="bar-head">
        <span class="bar-title"><b>${esc(w.name)}</b> <small>${esc(w.scale)}</small></span>
        <span class="bar-badge${badgeCls}">${esc(badge)}</span>
      </div>
      <div class="bar-row">
        <span class="bar-engine">datafox CPU 20T</span>
        ${svgBar('other', cpuPct)}
        <span class="bar-val">${formatTime(cpuMs)}</span>
      </div>
      <div class="bar-row">
        <span class="bar-engine us-label">${esc(gpuLabel)}</span>
        ${svgBar('us', gpuPct)}
        <span class="bar-val us-val">${formatTime(gpuMs)}</span>
      </div>
    </div>`;
    })
    .join('\n');
}

/** Interactive twig-style horizontal bar card comparing datafox against the fastest other engine and CPU vs GPU. */
export function barComparisonCard(b: BenchmarkData): string {
  return `  <div class="mode-switch-wrap">
    <div class="mode-switch" role="group" aria-label="datafox execution mode">
      <button type="button" class="mode-btn" data-mode="par" aria-pressed="true">16–20 threads</button>
      <button type="button" class="mode-btn" data-mode="1t" aria-pressed="false">1 thread</button>
      <button type="button" class="mode-btn" data-mode="gpu" aria-pressed="false">GPU vs CPU</button>
    </div>
  </div>
  <figure class="bench-card">
    <figcaption class="bench-card-head">
      <span class="bench-card-title" data-mode-title="cpu">Time to answer</span>
      <span class="bench-card-title" data-mode-title="gpu" hidden>GPU vs CPU evaluation</span>
      <a class="bench-card-sub" data-mode-sub="cpu" href="#speed">Fastest other = 100%</a>
      <span class="bench-card-sub" data-mode-sub="gpu" hidden>Warm eval · datafox CPU 20T = 100%</span>
    </figcaption>
    <p class="sr">Each benchmark compares datafox’s wall-clock time to answer against the fastest of Soufflé, Ascent, Crepe, datafrog and Nemo at its best thread count, or warm GPU evaluation via wgpu against 20-core CPU evaluation.</p>
    <div class="bar-panel" data-mode-panel="par">
${barRows(b.workloads, 'par')}
    </div>
    <div class="bar-panel" data-mode-panel="1t" hidden>
${barRows(b.workloads, '1t')}
    </div>
    <div class="bar-panel" data-mode-panel="gpu" hidden>
${gpuBarRows(b.workloads)}
      <p class="gpu-panel-note"><code>--features gpu</code> (safe <code>wgpu</code> on Metal, Apple M1 Ultra 64 GPU cores, warm <code>DatafoxEnvironment</code>, median of 5 runs, exact parity). 6 of 8 workloads run on GPU (matrix, bilinear, frontier &amp; distinct-count CSR kernels); sequential chains and string/join strata fall back to CPU automatically.</p>
    </div>
  </figure>`;
}

const OTHER_ENGINES: Exclude<EngineId, 'datafox'>[] = [
  'souffle-compiled',
  'souffle',
  'ascent',
  'crepe',
  'datafrog',
  'nemo',
];

function renderEngineCell(cell: EngineCell, isFastestOther: boolean): string {
  if (cell.kind === 'ok') {
    const cls = isFastestOther ? 'num best-other' : 'num';
    const sub = cell.variant ? `${cell.threads}T · ${cell.variant}` : `${cell.threads}T`;
    return `<td class="${cls}">${formatTime(cell.ms)}<small>${esc(sub)}</small></td>`;
  }
  return `<td class="num muted">—<small>${esc(cell.note)}</small></td>`;
}

export function engineTable(b: BenchmarkData): string {
  const head = OTHER_ENGINES.map((id) => `<th scope="col" class="num">${esc(b.engineLabels[id])}</th>`).join('');
  const rows = b.workloads
    .map((w) => {
      const cells = OTHER_ENGINES.map((id) =>
        renderEngineCell(w.engines[id], w.fastestOther.engine === id),
      ).join('');
      return `<tr><th scope="row">${esc(w.name)}<small>${esc(w.scale)}</small></th><td class="num us">${formatTime(w.datafoxPar.ms)}<small>${w.datafoxPar.threads}T</small></td><td class="num us-soft">${formatTime(w.datafox1T)}<small>1T</small></td>${cells}</tr>`;
    })
    .join('\n');
  return `<div class="scroll"><table class="speed">
<thead><tr><th scope="col">Benchmark</th><th scope="col" class="num us">datafox<small>16–20T</small></th><th scope="col" class="num">datafox<small>1T</small></th>${head}</tr></thead>
<tbody>
${rows}
</tbody>
</table></div>`;
}

const CAP_ENGINES: Exclude<EngineId, 'souffle-compiled'>[] = [
  'datafox',
  'souffle',
  'ascent',
  'crepe',
  'datafrog',
  'nemo',
];

const CAP_MARKS: Record<CapabilityCell, { mark: string; says: string }> = {
  yes: { mark: '✓', says: 'supported' },
  some: { mark: '◐', says: 'partial' },
  no: { mark: '—', says: 'not supported' },
};

export function capabilityTable(b: BenchmarkData): string {
  const head = CAP_ENGINES.map(
    (id) =>
      `<th scope="col"${id === 'datafox' ? ' class="us"' : ''}>${esc(b.engineLabels[id])}</th>`,
  ).join('');
  const rows = b.capabilities
    .map((row) => {
      const cells = CAP_ENGINES.map((id) => {
        const entry = row.cells[id];
        const { mark, says } = CAP_MARKS[entry.cell];
        const cls = `${entry.cell}${id === 'datafox' ? ' us' : ''}`;
        return `<td class="${cls}"><span aria-hidden="true">${mark}</span><span class="sr">${says}</span>${entry.note ? `<small>${esc(entry.note)}</small>` : ''}</td>`;
      }).join('');
      return `<tr><th scope="row">${esc(row.feature)}<small>${inline(row.detail)}</small></th>${cells}</tr>`;
    })
    .join('\n');
  return `<div class="scroll"><table class="caps">
<thead><tr><th scope="col">Capability</th>${head}</tr></thead>
<tbody>
${rows}
</tbody>
</table></div>`;
}

export function provenance(b: BenchmarkData): string {
  const p = b.provenance;
  const commits = p.commits.map((c) => `<code>${esc(c)}</code>`).join(', ');
  return `Measured on ${esc(p.machine)} (${esc(p.cpu)}, ${p.cores} cores, ${p.memoryGb} GB, ${esc(p.os)}), median of ${p.runs} runs, verified against Soufflé before timing · commits ${commits} · <a href="${REPO}/tree/main/bench/results">raw JSON results</a>.`;
}
