# datafox benchmarks and oracles

How fast is datafox at evaluating Datalog, against the other engines people use, and does
it give the same answers? This crate answers both:

- `bench` runs every engine on every workload, as a process, checks each engine's answers
  against Soufflé's, and saves every measurement to `results/`.
- `oracle` generates random programs and facts, and checks datafox's answers against
  Soufflé's on each.

It's its own Cargo workspace, so the engines it compares against stay out of datafox's
build.

## Engines

| Engine | What runs | Version |
|---|---|---|
| `datafox` | `run-datafox`: facts into an `InMemoryStorage`, then `evaluate_in` | this repository |
| `souffle` | Soufflé's interpreter, `souffle -jN program.dl` | `$SOUFFLE`, or `souffle` on the `PATH` |
| `souffle-compiled` | Soufflé's C++ (`souffle -jN -g`), compiled with `c++ -O3` and `$SOUFFLE_CXXFLAGS`, run with `-jN` | as `souffle` |
| `ascent` | `run-ascent`: the programs compiled in with `ascent!`, on one thread | `Cargo.lock` |
| `ascent-par` | `run-ascent-par`: the same programs, compiled in with `ascent_par!`, on a rayon pool of N | `Cargo.lock` |
| `crepe` | `run-crepe`: the programs compiled in with `crepe!`; no aggregates | `Cargo.lock` |
| `datafrog` | `run-datafrog`: the joins written by hand, for the recursive graph programs | `Cargo.lock` |
| `nemo` | Nemo's `nmo`, from `$NMO` or the `PATH` | `nmo --version` |
| `ceiling` | `run-ceiling`: not an engine, each workload by hand over dense numbers, bitsets and grouped arrays | this repository |

Soufflé's interpreter, on one thread, is the oracle: every engine's answers are compared
with its. With 16 or 20 threads on a Mac Studio, Soufflé 2.5's interpreter sometimes
crashes with a segmentation fault; on one, it never has.

## Workloads

Each program is written once per engine: `workloads/<program>/program.dl` (Soufflé),
`program.dfx` (datafox), and Rust in `src/bin/run-*.rs`. `bench list` prints every
workload and the parameters of each size.

| Workload | Program | Sizes (s, m, l) |
|---|---|---|
| `tc-chain` | transitive closure | chains of 500, 1,000 and 2,000 nodes |
| `tc-random` | transitive closure | random graphs, 500 to 2,000 nodes, 2 edges a node |
| `reach` | reachability from 10 sources | random graphs, 100k to 4M nodes, 4 edges a node |
| `sg` | same generation | complete binary trees of depth 9, 10 and 11 |
| `andersen` | Andersen's points-to analysis | 10k, 20k and 40k variables (0.3M to 4M points-to tuples) |
| `unreachable` | reachability, then stratified negation | random graphs, 100k to 4M nodes, 2 edges a node |
| `degrees` | count and max aggregates | random graphs, 100k to 4M nodes, 4 edges a node |
| `code` | joins over symbols, negation, a prefix test | 50k to 2M symbols |

Datasets are generated from their parameters and a fixed seed (`src/workload.rs`,
`src/data.rs`), into `data/` (not committed): every machine gets the same facts, and each
results file records each dataset's row counts and fingerprint.

## What a run measures

For each workload, size and engine, the harness:

1. runs the oracle once, on one thread, writing its outputs;
2. runs the engine once, writing its outputs, and compares them with the oracle's as sets
   of rows: a point whose answers differ is marked, and its timings aren't a result;
3. runs the engine `--warmup` times unmeasured, then `--runs` times measured, each run a
   fresh process that reads the facts, evaluates the program, and prints each output's
   size.

Each measured run records:

- wall time, from spawning the process to reaping it, by the harness's monotonic clock;
- user and system CPU time, and peak RSS, from `wait4`;
- for the Rust engines, their own clock around reading the facts (`loadMs`) and
  evaluating (`evalMs`). Soufflé reports neither, so its wall time also includes reading
  and compiling the program.

`bench report` prints the median wall time and evaluation time of each point, and the
wall time of one datafox column over each other engine's (`--against` picks another
column), with their geometric mean. Given several results files, it reads each file's
engines as more columns, labelling an engine two files have by the commit each ran.

Every engine runs on one thread unless `--threads N` (or `--threads all`, for every
core) says otherwise. Then Soufflé runs with `-jN`, which uses one thread unless it was
built with OpenMP (Homebrew's isn't), and the Rust runners get a rayon pool of N, which
datafox's evaluator and `ascent-par` use. `souffle-compiled`'s C++ is written with `-jN`
too: Soufflé only writes parallel loops when `-j` isn't 1. `souffle-compiled`'s `compileMs` is the one-off cost of
compiling the program to a binary, not part of its runs. A run that takes longer than
`--timeout` is killed and the point marked as timed out.

## Running it

```sh
cd bench
cargo gc build --release
./target/release/bench run --machine mac_studio            # everything, 5 runs each
./target/release/bench run --workloads tc-chain,reach --sizes s,m --engines datafox,souffle
./target/release/bench run --engines datafox --threads all  # datafox on every core
./target/release/bench report results/<run>.json           # Markdown tables from a run
./target/release/bench report results/a.json results/b.json # b's engines as more columns
./target/release/oracle --cases 1000                       # datafox against Soufflé
```

Soufflé must be on the `PATH` (`brew install souffle`), or `$SOUFFLE` must name it.
Homebrew's bottle has a second copy of Soufflé's headers in `include/souffle/souffle`,
which breaks `souffle -o`; the harness compiles Soufflé's C++ itself against a copy of the
headers without it.

Homebrew's Soufflé is built without OpenMP, so it runs on one thread whatever `-j` says. To
compare engines on every core, build Soufflé with OpenMP and point the harness at it:

```sh
brew install libomp mcpp bison cmake
curl -LO https://github.com/souffle-lang/souffle/archive/refs/tags/2.5.tar.gz
tar xzf 2.5.tar.gz && cd souffle-2.5
OMP=$(brew --prefix libomp)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/souffle-omp \
  -DSOUFFLE_DOMAIN_64BIT=ON -DSOUFFLE_GIT=OFF -DSOUFFLE_ENABLE_TESTING=OFF \
  -DBISON_EXECUTABLE=$(brew --prefix bison)/bin/bison \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$OMP/include" -DOpenMP_CXX_LIB_NAMES=omp \
  -DOpenMP_omp_LIBRARY=$OMP/lib/libomp.dylib
cmake --build build -j && cmake --install build

export SOUFFLE=$HOME/souffle-omp/bin/souffle
export SOUFFLE_CXXFLAGS="-Xpreprocessor -fopenmp -I$OMP/include -L$OMP/lib -lomp"
```

`souffle --version` then lists `openmp` among its options, and results files say `with
OpenMP` in Soufflé's version. A Soufflé with OpenMP needs `$SOUFFLE_CXXFLAGS` to compile
its C++ with it too, or `souffle-compiled` fails rather than run on one thread.

Each run writes `results/<timestamp>-<machine>-<commit>.json` after every point, so an
interrupted run keeps what it measured. The file carries the schema version, the commit
and whether the tree was dirty, the machine, each engine's version, the configuration,
and notes on the method.

## The oracle

`oracle` generates programs in the language datafox and Soufflé share: joins, repeated
variables, constants, wildcards, recursion (mutual recursion when nothing is negated),
stratified negation, comparisons and `X + 1`. Facts are small random relations over a
small domain. A case where the two disagree, or where datafox fails, is shrunk (rules,
literals and facts removed while it still fails) and saved under `oracle-failures/`.

## Caveats

- Numbers from a laptop measure the laptop: claims come from runs on a quiet machine,
  named in the results file.
- Every engine reads the same tab-separated files, but each with its own loader: the
  Rust runners' loaders are part of this crate, and are part of the wall time.
- A Rust runner is as fast as the compiler that built it: each one's version in a results
  file names that compiler, and runs built by different compilers don't compare.
- Ascent, Crepe and datafrog compile their programs in; datafox and Soufflé's interpreter
  read them when they run, which is what datafox is for.
- `ceiling` is what an engine could reach, not one: each workload solved by hand, by the
  rounds of semi-naive evaluation, with the data structures its values allow (every value
  a dense number, a set of them a bitset, a small binary relation a bitset per row). It
  shares the other Rust runners' loader.
- The datasets are synthetic. They're chosen to stress what each program stresses, not to
  look like any real input.
