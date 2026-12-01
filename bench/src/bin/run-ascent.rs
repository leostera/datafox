//! Runs a workload's program on Ascent, compiled in with `ascent!`, on one thread.

#![allow(clippy::all)] // `ascent!` expands to code clippy has opinions about.

use ascent::ascent;

datafox_bench::ascent_runner!(ascent, "ascent");
