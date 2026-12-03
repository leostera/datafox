/**
 * Benchmark numbers from bench/results on mac_studio (Apple M1 Ultra, 20 cores, 128 GB),
 * median of 3 runs at the largest size (l) of each workload. Every engine is checked against
 * Soufflé's answers before timing.
 *
 * Sources in the repository:
 * - bench/results/full-2-mac_studio-3c55d32-1.json
 * - bench/results/fair-mac_studio-8d40a5c-16.json
 * - bench/results/fair-mac_studio-8d40a5c-all.json
 * - bench/results/fair-mac_studio-5313cb4-compiled-all.json
 */

export type EngineId =
  | 'datafox'
  | 'souffle-compiled'
  | 'souffle'
  | 'ascent'
  | 'crepe'
  | 'datafrog'
  | 'nemo';

export type EngineCell =
  | { kind: 'ok'; ms: number; threads: number; variant?: string }
  | { kind: 'timeout'; note: string }
  | { kind: 'unsupported'; note: string };

export interface Workload {
  id: string;
  name: string;
  scale: string;
  datafox1T: number;
  datafoxPar: { ms: number; threads: number };
  /** Warm-environment evaluation time (ms) on CPU 20T vs optional --features gpu (wgpu on Metal). */
  gpuEval: { cpuMs: number; gpuMs: number; offloaded: boolean };
  /** Fastest other engine at its best working thread count. */
  fastestOther: { engine: EngineId; label: string; ms: number; threads: number };
  /** Every engine's fastest working result at size l. */
  engines: Record<Exclude<EngineId, 'datafox'>, EngineCell>;
}

export type CapabilityCell = 'yes' | 'some' | 'no';

export interface CapabilityRow {
  feature: string;
  detail: string;
  cells: Record<Exclude<EngineId, 'souffle-compiled'>, { cell: CapabilityCell; note?: string }>;
}

export interface BenchmarkData {
  provenance: {
    machine: string;
    cpu: string;
    cores: number;
    memoryGb: number;
    os: string;
    runs: number;
    commits: string[];
    sources: string[];
  };
  engineLabels: Record<EngineId, string>;
  workloads: Workload[];
  capabilities: CapabilityRow[];
  notes: string[];
}

export const BENCHMARK: BenchmarkData = {
  provenance: {
    machine: 'Mac Studio',
    cpu: 'Apple M1 Ultra',
    cores: 20,
    memoryGb: 128,
    os: 'macOS 26.5',
    runs: 3,
    commits: ['3c55d32', '8d40a5c', '5313cb4', 'caf9b67'],
    sources: [
      'bench/results/full-2-mac_studio-3c55d32-1.json',
      'bench/results/fair-mac_studio-8d40a5c-16.json',
      'bench/results/fair-mac_studio-8d40a5c-all.json',
      'bench/results/fair-mac_studio-5313cb4-compiled-all.json',
    ],
  },
  engineLabels: {
    datafox: 'datafox',
    'souffle-compiled': 'Soufflé (C++)',
    souffle: 'Soufflé',
    ascent: 'Ascent',
    crepe: 'Crepe',
    datafrog: 'datafrog',
    nemo: 'Nemo',
  },
  workloads: [
    {
      id: 'degrees',
      name: 'Out-degrees',
      scale: 'count + max, 4M nodes',
      datafox1T: 523.5,
      datafoxPar: { ms: 156.4, threads: 16 },
      gpuEval: { cpuMs: 46.6, gpuMs: 9.4, offloaded: true },
      fastestOther: { engine: 'ascent', label: 'Ascent', ms: 3134.4, threads: 20 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 14556.8, threads: 1 },
        souffle: { kind: 'ok', ms: 14844.5, threads: 16 },
        ascent: { kind: 'ok', ms: 3134.4, threads: 20, variant: 'ascent_par!' },
        crepe: { kind: 'unsupported', note: 'no aggregates' },
        datafrog: { kind: 'unsupported', note: 'no aggregates' },
        nemo: { kind: 'ok', ms: 16727.4, threads: 1 },
      },
    },
    {
      id: 'andersen',
      name: 'Andersen’s points-to',
      scale: '40,000 variables',
      datafox1T: 167.2,
      datafoxPar: { ms: 87.5, threads: 16 },
      gpuEval: { cpuMs: 80.0, gpuMs: 40.8, offloaded: true },
      fastestOther: { engine: 'souffle-compiled', label: 'Soufflé (C++)', ms: 1322.7, threads: 20 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 1322.7, threads: 20 },
        souffle: { kind: 'ok', ms: 2436.1, threads: 16 },
        ascent: { kind: 'ok', ms: 1424.8, threads: 16, variant: 'ascent_par!' },
        crepe: { kind: 'ok', ms: 8195.3, threads: 1 },
        datafrog: { kind: 'ok', ms: 11451.1, threads: 1 },
        nemo: { kind: 'timeout', note: '> 5 min' },
      },
    },
    {
      id: 'tc-random',
      name: 'Transitive closure (random)',
      scale: '2,000-node graph',
      datafox1T: 17.9,
      datafoxPar: { ms: 18.5, threads: 16 },
      gpuEval: { cpuMs: 11.9, gpuMs: 8.9, offloaded: true },
      fastestOther: { engine: 'ascent', label: 'Ascent', ms: 231.2, threads: 1 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 341.8, threads: 20 },
        souffle: { kind: 'ok', ms: 474.8, threads: 20 },
        ascent: { kind: 'ok', ms: 231.2, threads: 1 },
        crepe: { kind: 'ok', ms: 617.0, threads: 1 },
        datafrog: { kind: 'ok', ms: 280.1, threads: 1 },
        nemo: { kind: 'ok', ms: 2459.9, threads: 1 },
      },
    },
    {
      id: 'code',
      name: 'Code analysis',
      scale: 'unused + cross-file, 2M symbols',
      datafox1T: 2316.4,
      datafoxPar: { ms: 355.1, threads: 20 },
      gpuEval: { cpuMs: 95.9, gpuMs: 95.3, offloaded: false },
      fastestOther: { engine: 'ascent', label: 'Ascent', ms: 3794.6, threads: 1 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 15082.9, threads: 20 },
        souffle: { kind: 'ok', ms: 15187.5, threads: 20 },
        ascent: { kind: 'ok', ms: 3794.6, threads: 1 },
        crepe: { kind: 'ok', ms: 8364.6, threads: 1 },
        datafrog: { kind: 'unsupported', note: 'no negation' },
        nemo: { kind: 'ok', ms: 15006.5, threads: 1 },
      },
    },
    {
      id: 'reach',
      name: 'Graph reachability',
      scale: '4M nodes, 16M edges',
      datafox1T: 1046.2,
      datafoxPar: { ms: 195.5, threads: 16 },
      gpuEval: { cpuMs: 44.2, gpuMs: 19.6, offloaded: true },
      fastestOther: { engine: 'datafrog', label: 'datafrog', ms: 1702.4, threads: 1 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 15731.0, threads: 20 },
        souffle: { kind: 'ok', ms: 15952.3, threads: 16 },
        ascent: { kind: 'ok', ms: 2850.5, threads: 20, variant: 'ascent_par!' },
        crepe: { kind: 'ok', ms: 10654.8, threads: 1 },
        datafrog: { kind: 'ok', ms: 1702.4, threads: 1 },
        nemo: { kind: 'ok', ms: 18390.7, threads: 1 },
      },
    },
    {
      id: 'tc-chain',
      name: 'Transitive closure (chain)',
      scale: '2,000-node chain',
      datafox1T: 27.1,
      datafoxPar: { ms: 26.2, threads: 16 },
      gpuEval: { cpuMs: 21.5, gpuMs: 21.3, offloaded: false },
      fastestOther: { engine: 'ascent', label: 'Ascent', ms: 172.5, threads: 1 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 558.2, threads: 1 },
        souffle: { kind: 'ok', ms: 762.6, threads: 1 },
        ascent: { kind: 'ok', ms: 172.5, threads: 1 },
        crepe: { kind: 'ok', ms: 358.3, threads: 1 },
        datafrog: { kind: 'ok', ms: 322.0, threads: 1 },
        nemo: { kind: 'ok', ms: 87829.0, threads: 1 },
      },
    },
    {
      id: 'unreachable',
      name: 'Unreachable nodes',
      scale: '4M nodes, 8M edges',
      datafox1T: 597.6,
      datafoxPar: { ms: 144.1, threads: 16 },
      gpuEval: { cpuMs: 69.4, gpuMs: 30.7, offloaded: true },
      fastestOther: { engine: 'datafrog', label: 'datafrog', ms: 990.0, threads: 1 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 8090.8, threads: 20 },
        souffle: { kind: 'ok', ms: 8187.8, threads: 20 },
        ascent: { kind: 'ok', ms: 1798.3, threads: 1 },
        crepe: { kind: 'ok', ms: 7709.5, threads: 1 },
        datafrog: { kind: 'ok', ms: 990.0, threads: 1 },
        nemo: { kind: 'ok', ms: 11084.1, threads: 1 },
      },
    },
    {
      id: 'sg',
      name: 'Same generation',
      scale: 'binary tree, depth 11',
      datafox1T: 112.4,
      datafoxPar: { ms: 68.0, threads: 16 },
      gpuEval: { cpuMs: 54.7, gpuMs: 14.7, offloaded: true },
      fastestOther: { engine: 'souffle-compiled', label: 'Soufflé (C++)', ms: 306.6, threads: 20 },
      engines: {
        'souffle-compiled': { kind: 'ok', ms: 306.6, threads: 20 },
        souffle: { kind: 'ok', ms: 620.2, threads: 20 },
        ascent: { kind: 'ok', ms: 358.0, threads: 1 },
        crepe: { kind: 'ok', ms: 1414.4, threads: 1 },
        datafrog: { kind: 'ok', ms: 347.1, threads: 1 },
        nemo: { kind: 'ok', ms: 3226.7, threads: 1 },
      },
    },
  ],
  capabilities: [
    {
      feature: 'Runtime programs',
      detail: 'Parse and evaluate user-supplied rules without recompiling',
      cells: {
        datafox: { cell: 'yes', note: 'parsed at runtime' },
        souffle: { cell: 'yes', note: 'interpreter or C++' },
        ascent: { cell: 'no', note: 'Rust proc-macro' },
        crepe: { cell: 'no', note: 'Rust proc-macro' },
        datafrog: { cell: 'no', note: 'manual loops' },
        nemo: { cell: 'yes', note: 'rule parser' },
      },
    },
    {
      feature: 'Embeds as a Rust crate',
      detail: 'Call straight from Rust with typed errors and values',
      cells: {
        datafox: { cell: 'yes', note: 'zero unsafe' },
        souffle: { cell: 'no', note: 'C++ CLI / SWIG' },
        ascent: { cell: 'yes' },
        crepe: { cell: 'yes' },
        datafrog: { cell: 'yes' },
        nemo: { cell: 'yes', note: 'CLI-first' },
      },
    },
    {
      feature: 'Multi-core evaluation',
      detail: 'Scales across CPU cores automatically',
      cells: {
        datafox: { cell: 'yes', note: 'rayon' },
        souffle: { cell: 'some', note: 'OpenMP' },
        ascent: { cell: 'yes', note: 'ascent_par!' },
        crepe: { cell: 'no' },
        datafrog: { cell: 'no' },
        nemo: { cell: 'no' },
      },
    },
    {
      feature: 'Stratified negation',
      detail: 'Exclude facts derived in lower strata, e.g. `!path(1, X)`',
      cells: {
        datafox: { cell: 'yes' },
        souffle: { cell: 'yes' },
        ascent: { cell: 'yes' },
        crepe: { cell: 'yes' },
        datafrog: { cell: 'some', note: 'manual antijoin' },
        nemo: { cell: 'yes' },
      },
    },
    {
      feature: 'Aggregates',
      detail: 'Grouped `count`, `sum`, `min`, and `max` in rule heads',
      cells: {
        datafox: { cell: 'yes' },
        souffle: { cell: 'yes' },
        ascent: { cell: 'yes' },
        crepe: { cell: 'no' },
        datafrog: { cell: 'no' },
        nemo: { cell: 'yes' },
      },
    },
    {
      feature: 'String & regex builtins',
      detail: '`startsWith`, `endsWith`, `contains`, `matchesRegex`',
      cells: {
        datafox: { cell: 'yes' },
        souffle: { cell: 'yes' },
        ascent: { cell: 'yes', note: 'Rust exprs' },
        crepe: { cell: 'yes', note: 'Rust exprs' },
        datafrog: { cell: 'yes', note: 'Rust closures' },
        nemo: { cell: 'yes' },
      },
    },
    {
      feature: 'Custom store & streaming',
      detail: 'Query your own storage trait and stream answers as found',
      cells: {
        datafox: { cell: 'yes', note: 'FactStore + stream' },
        souffle: { cell: 'some', note: 'custom I/O' },
        ascent: { cell: 'no' },
        crepe: { cell: 'no' },
        datafrog: { cell: 'no' },
        nemo: { cell: 'some', note: 'CSV / Parquet' },
      },
    },
    {
      feature: 'Optional GPU compute',
      detail: 'Offload dense matrix, bilinear, frontier & count strata via safe wgpu (Metal / Vulkan / DX12)',
      cells: {
        datafox: { cell: 'yes', note: 'gpu feature' },
        souffle: { cell: 'no' },
        ascent: { cell: 'no' },
        crepe: { cell: 'no' },
        datafrog: { cell: 'no' },
        nemo: { cell: 'no' },
      },
    },
  ],
  notes: [
    'Every benchmark time is end-to-end wall clock (starting the process, loading facts, evaluating rules, printing the answer count). Ascent, Crepe and datafrog compile each program into their binary, and Soufflé (C++) compiles it to C++; datafox and Soufflé’s interpreter parse and plan the program at runtime.',
    'With --features gpu and a warm DatafoxEnvironment on the same Mac Studio (M1 Ultra, 64 GPU cores, wgpu on Metal, median of 5 runs), 6 of 8 workloads accelerate by 1.3× to 5.0× over 20-core CPU with exact parity: out-degrees (46.6 → 9.4 ms, 5.0×), same-generation (54.7 → 14.7 ms, 3.7×), reachability (44.2 → 19.6 ms, 2.3×), unreachable (69.4 → 30.7 ms, 2.3×), Andersen’s (80.0 → 40.8 ms, 2.0×, 32.4× faster than compiled Soufflé), and random-graph TC (11.9 → 8.9 ms, 1.3×); sequential chains and string/join strata fall back to CPU automatically.',
    'On 16 and 20 threads, Soufflé 2.5 crashed on tc-chain (and Andersen in the interpreter), so the table shows its fastest working thread count. Nemo timed out at 5 minutes on Andersen.',
    'At the smallest sizes, starting threads can cost more than it saves: on 1 thread datafox runs the smallest random graph in 8.6 ms (15.7 ms on 16), and the smallest code benchmark in 39.4 ms (1.1× slower than Ascent’s 36.2 ms).',
  ],
};
