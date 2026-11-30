//! The results file a benchmark run writes: every measurement, raw, with what it takes to
//! rerun and trust it.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Bumped when the format changes: readers handle every version up to this one.
pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Results {
    pub schema_version: u32,
    /// When the run started, in UTC.
    pub generated_at: String,
    pub git: Git,
    pub machine: Machine,
    /// Each engine's version, as it reports it or as `Cargo.lock` pins it.
    pub engines: BTreeMap<String, String>,
    pub config: Config,
    /// How the numbers were measured, for whoever reads them later.
    pub notes: Vec<String>,
    pub points: Vec<Point>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Git {
    pub commit: String,
    pub dirty: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Machine {
    /// A name for the machine, given on the command line, rather than its hostname.
    pub label: String,
    pub os: String,
    pub cpu: String,
    pub cores: usize,
    pub memory_bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Config {
    pub workloads: Vec<String>,
    pub sizes: Vec<String>,
    pub engines: Vec<String>,
    /// Measured runs of each point.
    pub runs: usize,
    /// Unmeasured runs before them.
    pub warmup: usize,
    pub threads: usize,
    /// A run taking longer is stopped, and the point marked as timed out.
    pub timeout_s: u64,
    /// The engine whose answers every other engine's are compared with.
    pub oracle: String,
}

/// One engine on one workload at one size.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Point {
    pub workload: String,
    pub size: String,
    pub dataset: serde_json::Value,
    /// The dataset's rows, by relation.
    pub input_rows: BTreeMap<String, u64>,
    pub dataset_fingerprint: String,
    pub engine: String,
    pub status: Status,
    /// How its answers compare with the oracle's.
    pub verification: Verification,
    /// Tuples of each output relation.
    pub sizes: BTreeMap<String, u64>,
    /// Compiling the program, for engines that compile it before running it.
    pub compile_ms: Option<f64>,
    pub runs: Vec<Run>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Status {
    Ok,
    /// The engine doesn't implement the program.
    Unsupported,
    /// A run took longer than the timeout.
    Timeout,
    Failed {
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Verification {
    /// Every output relation has the oracle's tuples.
    Same,
    /// Some output relation doesn't.
    Different { relations: Vec<Mismatch> },
    /// This engine is the oracle.
    Oracle,
    /// There was nothing to compare with, or nothing to compare.
    NotChecked { why: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Mismatch {
    pub relation: String,
    pub only_oracle: u64,
    pub only_engine: u64,
    /// A few tuples only the oracle has.
    pub oracle_samples: Vec<String>,
    /// A few tuples only this engine has.
    pub engine_samples: Vec<String>,
}

/// One measured run of an engine, as a process.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Run {
    /// From starting the process to reaping it, by the harness's monotonic clock.
    pub wall_ms: f64,
    /// CPU time the process spent, from `wait4`.
    pub user_ms: f64,
    pub sys_ms: f64,
    pub max_rss_bytes: u64,
    /// Phases by the engine's own clock, when it reports them.
    pub load_ms: Option<f64>,
    pub eval_ms: Option<f64>,
}

impl Results {
    /// Writes the results to `path`, whole or not at all.
    ///
    /// # Errors
    /// If the file can't be written.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let partial = path.with_extension("json.partial");
        fs::write(&partial, serde_json::to_vec_pretty(self)?)?;
        fs::rename(partial, path)
    }

    /// The results in `path`.
    ///
    /// # Errors
    /// If it can't be read, or isn't a results file of a known version.
    pub fn load(path: &Path) -> io::Result<Self> {
        let results: Self = serde_json::from_slice(&fs::read(path)?)?;
        if results.schema_version > SCHEMA_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "schema version {} is newer than this reader",
                    results.schema_version
                ),
            ));
        }
        Ok(results)
    }
}

/// The current time in UTC, as `2026-11-30T11:07:00Z`.
pub fn now_utc() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is after 1970")
        .as_secs();
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    let (year, month, day) = civil_from_days(i64::try_from(days).expect("days fit"));
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// The calendar date `days` days after 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = u32::try_from(doy - (153 * mp + 2) / 5 + 1).expect("a day of the month");
    let month = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).expect("a month");
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::civil_from_days;

    #[test]
    fn days_are_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(civil_from_days(20_031), (2024, 11, 4));
    }
}
