# Contributing to datafox

Thanks for helping. This document covers how to build and test datafox, how to show that a
change keeps its answers the same and makes it faster, and how to send the change.
[ARCHITECTURE.md](ARCHITECTURE.md) covers how datafox works inside.

## Before you start

A small fix can go straight to a pull request. A change to how datafox works, such as
how it evaluates, stores or plans, the language it reads, or its public API, starts as an
RFD: a short design document in [docs/rfds](docs/rfds). Copy
[RFD0000-template.md](docs/rfds/RFD0000-template.md) to the next free number, and say
what the change is for, what it costs, and how you'll measure it.

## Build and test

datafox needs Rust 1.88 or later. These are the checks CI runs:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo test --doc
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo +1.88 check --all-targets
```

`cargo test --doc` also runs the README's examples, so keep each one a complete program
that passes.

## Keep the answers the same

Every change has to keep datafox's answers exactly the same. Tests are the first check.
For anything that touches evaluation, also run the two checks that compare datafox with
Soufflé. Both need Soufflé on the `PATH` (`brew install souffle`), and both are in
`bench/`, a Cargo workspace of its own:

```sh
cd bench
cargo build --release

# Random programs and facts: datafox's answers against Soufflé's, on every case.
./target/release/oracle --cases 2000 --seed 7 --jobs 8

# Every workload at every size, on every core: each point must say "same answers".
./target/release/bench run --engines datafox --sizes s,m,l --threads all \
  --runs 1 --warmup 0 --name check
rm results/check.json
```

Use a seed the oracle hasn't been run with, so each run tries new programs. When the oracle
finds a difference, it shrinks the case and saves it under `oracle-failures/`. Turn that
case into a test that fails before your fix.

A fix comes with a test that fails without it. To run the fuzzers, see
[fuzz/README.md](fuzz/README.md).

## Make it faster

A change made for speed comes with numbers that show it. [bench/README.md](bench/README.md)
describes the workloads, what each run measures, and the method.

- Measure against a named baseline, usually the commit before yours, on the same machine
  and with the same compiler.
- Alternate the two builds, run after run, and compare medians. Report absolute times, not
  only ratios.
- Quote numbers from a quiet machine, and name it. A laptop's numbers are fine for finding
  a direction, but say they're from a laptop.
- Profile before guessing. `samply record --rate 20000` gets enough samples from a short
  run.
- Commit any results file that a commit message, an RFD or the README cites to
  `bench/results/`.

## Code

- **The crate stands alone.** Integrations go through `FactStore`, `Storage` and
  adapters, never through a particular backend.
- **Parsing, syntax trees, storage and evaluation stay separate.**
- **Errors are typed**, with enough context to act on. User input never panics.
- **No `unsafe` code.** `lib.rs` forbids it. For speed, write plain loops over words and
  let the compiler vectorize them.
- **The public API only grows.** Extend it in ways that keep callers compiling. Anything
  that breaks them needs an RFD.
- **Doc comments use plain English.** Say what a thing is and why it exists, not how it's
  spelled.

## Commits

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org), with a
scope where one fits: `perf(evaluation): …`, `fix(storage): …`, `feat(bench): …`,
`docs(rfd): …`. The subject says what changes, in plain words. The body says why, and how
you know:

- for a speed change, the machine, the runs and the times before and after;
- the tests you added, and the seeds the oracle ran with.

## Releases

Every release is a new minor version, such as 0.2.0 after 0.1.0. There are no patch
releases. A release sets the version in `Cargo.toml` and the README's install line, and the
same version in `bindings/node/Cargo.toml` and `bindings/node/package.json`, publishes the
crate, and tags the commit it was published from. Pushing the `vX.Y.0` tag builds the Node
addon for every platform and publishes `@leostera/datafox` to npm (the `Node` workflow).

npm installs each platform's binary through the package's `optionalDependencies`, which the
repository doesn't list: the lockfile can't name binaries of a version not yet published.
`npm publish` adds them in `prepublishOnly` (`napi prepublish`, which also publishes the
platform packages), then `scripts/check-package.mjs` stops the publish if any target is
missing. Never publish with `--ignore-scripts` without running both by hand: the package would
install, then fail to load.
