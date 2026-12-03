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
  /** At ten times size l (xl): every engine's end-to-end wall clock in a fresh process. */
  xl: XlResult;
  /** Fastest other engine at its best working thread count. */
  fastestOther: { engine: EngineId; label: string; ms: number; threads: number };
  /** Every engine's fastest working result at size l. */
  engines: Record<Exclude<EngineId, 'datafox'>, EngineCell>;
}

export interface XlResult {
  scale: string;
  /** Fastest other engine at its best thread count, or `null` if every one timed out. */
  fastestOther: { engine: EngineId; label: string; ms: number; threads: number } | null;
  /** datafox on the CPU, at its faster of 16 and 20 threads. */
  cpu: { ms: number; threads: number };
  /** datafox with --features gpu (wgpu on Metal), paying the GPU's startup, at its faster of 16 and 20 threads. */
  gpu: { ms: number; threads: number };
}

/** How long the other engines had at size xl before they were stopped. */
export const XL_TIMEOUT_MS = 300_000;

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
    commits: ['3c55d32', '8d40a5c', '5313cb4', 'caf9b67', 'a572477'],
    sources: [
      'bench/results/full-2-mac_studio-3c55d32-1.json',
      'bench/results/fair-mac_studio-8d40a5c-16.json',
      'bench/results/fair-mac_studio-8d40a5c-all.json',
      'bench/results/fair-mac_studio-5313cb4-compiled-all.json',
      'bench/results/xl-peers-mac_studio-16.json',
      'bench/results/xl-peers-mac_studio-1.json',
      'bench/results/xl-datafox-gpu0-mac_studio-a572477-16.json',
      'bench/results/xl-datafox-gpu0-mac_studio-a572477-20.json',
      'bench/results/xl-datafox-gpu1-mac_studio-a572477-16.json',
      'bench/results/xl-datafox-gpu1-mac_studio-a572477-20.json',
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
      xl: {
        scale: '40M nodes, 160M edges',
        fastestOther: { engine: 'ascent', label: 'Ascent', ms: 36858.9, threads: 16 },
        cpu: { ms: 1626.0, threads: 20 },
        gpu: { ms: 1573.2, threads: 16 },
      },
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
      xl: {
        scale: '400,000 variables',
        fastestOther: null,
        cpu: { ms: 354920.9, threads: 16 },
        gpu: { ms: 7995.3, threads: 16 },
      },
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
      xl: {
        scale: '20,000-node graph',
        fastestOther: { engine: 'datafrog', label: 'datafrog', ms: 33064.8, threads: 1 },
        cpu: { ms: 748.0, threads: 20 },
        gpu: { ms: 170.8, threads: 20 },
      },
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
      xl: {
        scale: '20M symbols',
        fastestOther: { engine: 'ascent', label: 'Ascent', ms: 61092.1, threads: 1 },
        cpu: { ms: 5122.7, threads: 20 },
        gpu: { ms: 5818.5, threads: 16 },
      },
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
      xl: {
        scale: '40M nodes, 160M edges',
        fastestOther: { engine: 'datafrog', label: 'datafrog', ms: 19381.1, threads: 1 },
        cpu: { ms: 2229.7, threads: 20 },
        gpu: { ms: 1496.7, threads: 16 },
      },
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
      xl: {
        scale: '20,000-node chain',
        fastestOther: { engine: 'ascent', label: 'Ascent', ms: 33244.4, threads: 1 },
        cpu: { ms: 2307.6, threads: 16 },
        gpu: { ms: 2322.8, threads: 16 },
      },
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
      xl: {
        scale: '40M nodes, 80M edges',
        fastestOther: { engine: 'datafrog', label: 'datafrog', ms: 11006.2, threads: 1 },
        cpu: { ms: 1504.1, threads: 20 },
        gpu: { ms: 958.1, threads: 20 },
      },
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
      xl: {
        scale: 'binary tree, depth 14',
        fastestOther: { engine: 'souffle-compiled', label: 'Soufflé (C++)', ms: 18766.9, threads: 16 },
        cpu: { ms: 5838.7, threads: 20 },
        gpu: { ms: 889.2, threads: 20 },
      },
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
    'At ten times size l, every engine runs once in a fresh process, and datafox with --features gpu opens the GPU (wgpu on Metal, 64 cores) in every run, as an embedder would. Every other engine was stopped after 5 minutes, and none finished Andersen’s; datafox took 8.0 s on the GPU and 355 s on the CPU. The GPU helps recursive joins most: same generation 5.84 → 0.89 s, random-graph TC 748 → 171 ms, Andersen’s 44× faster; chains and string joins stay on the CPU.',
    'On 16 and 20 threads, Soufflé 2.5 crashed on tc-chain (and Andersen in the interpreter), so the table shows its fastest working thread count. Nemo timed out at 5 minutes on Andersen.',
    'At the smallest sizes, starting threads can cost more than it saves: on 1 thread datafox runs the smallest random graph in 8.6 ms (15.7 ms on 16), and the smallest code benchmark in 39.4 ms (1.1× slower than Ascent’s 36.2 ms).',
  ],
};
