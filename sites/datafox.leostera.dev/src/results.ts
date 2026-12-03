/**
 * Renders the twig-style horizontal bar comparison card, full engine table,
 * capability comparison table, and provenance note.
 */
import { type BenchmarkData, type CapabilityCell, type EngineCell, type EngineId, type Workload, XL_TIMEOUT_MS } from './benchmark.ts';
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
function svgBar(kind: 'other' | 'us' | 'us-soft', pct: number): string {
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
  return workloads
    .map((w) => {
      const { fastestOther: other, cpu, gpu } = w.xl;
      const otherMs = other ? other.ms : XL_TIMEOUT_MS;
      const maxMs = Math.max(otherMs, cpu.ms, gpu.ms);
      const pct = (ms: number) => Math.max(1.5, (ms / maxMs) * 100);
      const ratio = formatRatio(otherMs, gpu.ms);
      const badge = other ? ratio.label : `> ${ratio.label}`;
      const otherLabel = other ? `${other.label} ${other.threads}T` : 'all others';
      const otherVal = other ? formatTime(other.ms) : `> ${XL_TIMEOUT_MS / 60_000} min`;
      return `    <div class="bar-group">
      <div class="bar-head">
        <span class="bar-title"><b>${esc(w.name)}</b> <small>${esc(w.xl.scale)}</small></span>
        <span class="bar-badge${ratio.slower ? ' slower' : ''}">${esc(badge)}</span>
      </div>
      <div class="bar-row">
        <span class="bar-engine">${esc(otherLabel)}</span>
        ${svgBar('other', pct(otherMs))}
        <span class="bar-val">${esc(otherVal)}</span>
      </div>
      <div class="bar-row">
        <span class="bar-engine us-label">${esc(`datafox CPU ${cpu.threads}T`)}</span>
        ${svgBar('us-soft', pct(cpu.ms))}
        <span class="bar-val">${formatTime(cpu.ms)}</span>
      </div>
      <div class="bar-row">
        <span class="bar-engine us-label">${esc(`datafox GPU ${gpu.threads}T`)}</span>
        ${svgBar('us', pct(gpu.ms))}
        <span class="bar-val us-val">${formatTime(gpu.ms)}</span>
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
      <button type="button" class="mode-btn" data-mode="gpu" aria-pressed="false">GPU, 10× data</button>
    </div>
  </div>
  <figure class="bench-card">
    <figcaption class="bench-card-head">
      <span class="bench-card-title" data-mode-title="cpu">Time to answer</span>
      <span class="bench-card-title" data-mode-title="gpu" hidden>Time to answer at 10× size l, with GPU</span>
      <a class="bench-card-sub" data-mode-sub="cpu" href="#speed">Fastest other = 100%</a>
      <a class="bench-card-sub" data-mode-sub="gpu" href="#speed" hidden>Slowest = 100%</a>
    </figcaption>
    <p class="sr">Each benchmark compares datafox’s wall-clock time to answer against the fastest of Soufflé, Ascent, Crepe, datafrog and Nemo at its best thread count, or, at ten times the data, datafox on the GPU via wgpu and on the CPU, each starting fresh.</p>
    <div class="bar-panel" data-mode-panel="par">
${barRows(b.workloads, 'par')}
    </div>
    <div class="bar-panel" data-mode-panel="1t" hidden>
${barRows(b.workloads, '1t')}
    </div>
    <div class="bar-panel" data-mode-panel="gpu" hidden>
${gpuBarRows(b.workloads)}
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
