//! Runs a workload's program on Ascent, compiled in with `ascent_par!`, on rayon's pool: as
//! many threads as `RAYON_NUM_THREADS` says, or every core.

#![allow(clippy::all)] // `ascent_par!` expands to code clippy has opinions about.

use ascent::ascent_par;

datafox_bench::ascent_runner!(ascent_par, "ascent-par");
