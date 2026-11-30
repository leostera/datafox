//! Benchmarks and differential oracles for datafox, against other Datalog engines.
//!
//! - [`workload`]: the programs and datasets every engine runs.
//! - [`data`]: generating datasets, and reading and writing facts as Soufflé does.
//! - [`runner`]: what an engine runner is asked and answers.
//! - [`results`]: the results files the harness writes.

pub mod data;
pub mod results;
pub mod rng;
pub mod runner;
pub mod workload;
