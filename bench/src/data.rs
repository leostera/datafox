//! Datasets as Soufflé reads them: a directory with a tab-separated `<relation>.facts` file
//! for each relation, generated from a [`Dataset`]'s parameters alone.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::rng::Rng;
use crate::workload::Dataset;

/// What a generated dataset holds.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Manifest {
    /// The [`Dataset`] it was generated from, as JSON.
    pub dataset: serde_json::Value,
    /// Rows of each relation.
    pub rows: BTreeMap<String, u64>,
    /// FNV-1a of every file's bytes, in the order of `rows`.
    pub fingerprint: String,
}

/// The directory a dataset is generated in, under `root`: named by its parameters, so
/// workloads over the same dataset share it.
pub fn directory(root: &Path, dataset: &Dataset) -> PathBuf {
    let name = match *dataset {
        Dataset::Chain { nodes } => format!("chain-n{nodes}"),
        Dataset::Random { nodes, edges, seed } => format!("random-n{nodes}-e{edges}-s{seed:x}"),
        Dataset::BinaryTree { depth } => format!("binary-tree-d{depth}"),
        Dataset::Pointers {
            variables,
            address_of,
            assign,
            load,
            store,
            seed,
        } => format!("pointers-v{variables}-a{address_of}-as{assign}-l{load}-st{store}-s{seed:x}"),
        Dataset::Code { symbols, seed } => format!("code-s{symbols}-s{seed:x}"),
    };
    root.join(name)
}

/// The dataset's directory under `root`, generating it unless it's there already.
///
/// # Errors
/// If a file can't be written.
pub fn ensure(root: &Path, dataset: &Dataset) -> io::Result<(PathBuf, Manifest)> {
    let dir = directory(root, dataset);
    let manifest_path = dir.join("manifest.json");
    let wanted = serde_json::to_value(dataset).expect("a dataset is JSON");
    if let Ok(text) = fs::read_to_string(&manifest_path)
        && let Ok(manifest) = serde_json::from_str::<Manifest>(&text)
        && manifest.dataset == wanted
    {
        return Ok((dir, manifest));
    }
    fs::create_dir_all(&dir)?;
    let mut files = Files::new(&dir);
    generate(dataset, &mut files)?;
    let manifest = files.finish(wanted)?;
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
    Ok((dir, manifest))
}

fn generate(dataset: &Dataset, files: &mut Files) -> io::Result<()> {
    match *dataset {
        Dataset::Chain { nodes } => {
            let edges = (1..nodes).map(|to| (to - 1, to));
            graph(files, nodes, edges)
        }
        Dataset::Random { nodes, edges, seed } => {
            let mut rng = Rng::new(seed);
            let edges = distinct_pairs(&mut rng, edges, |rng| {
                let from = rng.below(nodes);
                let to = rng.below(nodes);
                (from != to).then_some((from, to))
            });
            graph(files, nodes, edges.into_iter())
        }
        Dataset::BinaryTree { depth } => {
            let nodes = (1u64 << (depth + 1)) - 1;
            files.pairs("parent", (1..nodes).map(|child| ((child - 1) / 2, child)))
        }
        Dataset::Pointers {
            variables,
            address_of,
            assign,
            load,
            store,
            seed,
        } => {
            let mut rng = Rng::new(seed);
            for (relation, count) in [
                ("addressOf", address_of),
                ("assign", assign),
                ("load", load),
                ("store", store),
            ] {
                let pairs = distinct_pairs(&mut rng, count, |rng| {
                    let to = rng.below(variables);
                    let from = rng.below(variables);
                    (to != from).then_some((to, from))
                });
                files.pairs(relation, pairs.into_iter())?;
            }
            Ok(())
        }
        Dataset::Code { symbols, seed } => code(files, symbols, seed),
    }
}

fn graph(files: &mut Files, nodes: u64, edges: impl Iterator<Item = (u64, u64)>) -> io::Result<()> {
    files.pairs("edge", edges)?;
    files.singles("node", 0..nodes)?;
    files.singles("source", 0..nodes.min(10))
}

fn code(files: &mut Files, symbols: u64, seed: u64) -> io::Result<()> {
    let mut rng = Rng::new(seed);
    let file_count = (symbols / 50).max(1);
    let defined: Vec<u64> = (0..symbols).map(|_| rng.below(file_count)).collect();
    files.rows(
        "defined",
        defined
            .iter()
            .enumerate()
            .map(|(symbol, file)| format!("s{symbol}\tf{file}")),
    )?;
    let names: Vec<bool> = (0..symbols).map(|_| rng.one_in(10)).collect();
    files.rows(
        "name",
        names.iter().enumerate().map(|(symbol, &test)| {
            let prefix = if test { "test_" } else { "fn_" };
            format!("s{symbol}\t{prefix}{symbol}")
        }),
    )?;
    let uses = distinct_pairs(&mut rng, symbols * 3, |rng| {
        Some((rng.below(file_count), rng.below(symbols)))
    });
    files.rows(
        "uses",
        uses.into_iter()
            .map(|(file, symbol)| format!("f{file}\ts{symbol}")),
    )
}

/// `count` distinct pairs drawn with `draw` (which may refuse one), in the order drawn.
fn distinct_pairs(
    rng: &mut Rng,
    count: u64,
    mut draw: impl FnMut(&mut Rng) -> Option<(u64, u64)>,
) -> Vec<(u64, u64)> {
    let count = usize::try_from(count).expect("a dataset fits in memory");
    let mut seen = FxHashSet::with_capacity_and_hasher(count, Default::default());
    let mut pairs = Vec::with_capacity(count);
    while pairs.len() < count {
        if let Some(pair) = draw(rng)
            && seen.insert(pair)
        {
            pairs.push(pair);
        }
    }
    pairs
}

/// The files of a dataset being written, and what's been written to them.
struct Files {
    dir: PathBuf,
    rows: BTreeMap<String, u64>,
    hashes: BTreeMap<String, u64>,
}

impl Files {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_owned(),
            rows: BTreeMap::new(),
            hashes: BTreeMap::new(),
        }
    }

    fn pairs(&mut self, name: &str, pairs: impl Iterator<Item = (u64, u64)>) -> io::Result<()> {
        self.rows(name, pairs.map(|(a, b)| format!("{a}\t{b}")))
    }

    fn singles(&mut self, name: &str, values: impl Iterator<Item = u64>) -> io::Result<()> {
        self.rows(name, values.map(|value| value.to_string()))
    }

    fn rows(&mut self, name: &str, rows: impl Iterator<Item = String>) -> io::Result<()> {
        let mut out = BufWriter::new(File::create(self.dir.join(format!("{name}.facts")))?);
        let (mut count, mut hash) = (0u64, Fnv::new());
        for row in rows {
            out.write_all(row.as_bytes())?;
            out.write_all(b"\n")?;
            hash.write(row.as_bytes());
            hash.write(b"\n");
            count += 1;
        }
        out.flush()?;
        self.rows.insert(name.to_owned(), count);
        self.hashes.insert(name.to_owned(), hash.0);
        Ok(())
    }

    fn finish(self, dataset: serde_json::Value) -> io::Result<Manifest> {
        let mut all = Fnv::new();
        for hash in self.hashes.values() {
            all.write(&hash.to_le_bytes());
        }
        Ok(Manifest {
            dataset,
            rows: self.rows,
            fingerprint: format!("{:016x}", all.0),
        })
    }
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// The rows of `<dir>/<name>.facts`, each split at its tabs.
///
/// # Errors
/// If the file can't be read.
pub fn read_rows(dir: &Path, name: &str) -> io::Result<String> {
    fs::read_to_string(dir.join(format!("{name}.facts")))
}

/// Each row of `text`'s columns.
pub fn rows(text: &str) -> impl Iterator<Item = std::str::Split<'_, char>> {
    text.lines().map(|line| line.split('\t'))
}

/// The pairs of numbers of `<dir>/<name>.facts`.
///
/// # Errors
/// If the file can't be read, or a row isn't two numbers.
pub fn read_pairs(dir: &Path, name: &str) -> io::Result<Vec<(u32, u32)>> {
    let text = read_rows(dir, name)?;
    text.lines()
        .map(|line| {
            let (a, b) = line.split_once('\t').ok_or_else(|| bad(name, line))?;
            Ok((number(name, a)?, number(name, b)?))
        })
        .collect()
}

/// The numbers of `<dir>/<name>.facts`, one a row.
///
/// # Errors
/// If the file can't be read, or a row isn't a number.
pub fn read_singles(dir: &Path, name: &str) -> io::Result<Vec<u32>> {
    let text = read_rows(dir, name)?;
    text.lines().map(|line| number(name, line)).collect()
}

fn number(name: &str, text: &str) -> io::Result<u32> {
    text.parse().map_err(|_| bad(name, text))
}

fn bad(name: &str, row: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{name}.facts: bad row {row:?}"),
    )
}

/// Symbols as numbers, the way Soufflé keeps them, and back.
#[derive(Default)]
pub struct Symbols {
    numbers: FxHashMap<String, u32>,
    names: Vec<String>,
}

impl Symbols {
    pub fn number(&mut self, name: &str) -> u32 {
        if let Some(&number) = self.numbers.get(name) {
            return number;
        }
        let number = u32::try_from(self.names.len()).expect("fewer than 2^32 symbols");
        self.numbers.insert(name.to_owned(), number);
        self.names.push(name.to_owned());
        number
    }

    pub fn name(&self, number: u32) -> &str {
        &self.names[number as usize]
    }

    /// The number of `name`, if it's a symbol.
    pub fn find(&self, name: &str) -> Option<u32> {
        self.numbers.get(name).copied()
    }

    /// The pairs of symbols of `<dir>/<name>.facts`, as numbers.
    ///
    /// # Errors
    /// If the file can't be read, or a row isn't two columns.
    pub fn read_pairs(&mut self, dir: &Path, name: &str) -> io::Result<Vec<(u32, u32)>> {
        let text = read_rows(dir, name)?;
        text.lines()
            .map(|line| {
                let (a, b) = line.split_once('\t').ok_or_else(|| bad(name, line))?;
                Ok((self.number(a), self.number(b)))
            })
            .collect()
    }
}

/// Writes `rows` as `<dir>/<name>.csv`, tab-separated, the way Soufflé writes an output.
///
/// # Errors
/// If the file can't be written.
pub fn write_rows<R: AsRef<str>>(
    dir: &Path,
    name: &str,
    rows: impl IntoIterator<Item = R>,
) -> io::Result<()> {
    let mut out = BufWriter::new(File::create(dir.join(format!("{name}.csv")))?);
    for row in rows {
        out.write_all(row.as_ref().as_bytes())?;
        out.write_all(b"\n")?;
    }
    out.flush()
}
