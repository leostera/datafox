//! What the benchmark runs: Datalog programs every engine implements, and the datasets
//! each runs over, at fixed sizes and seeds.

use serde::Serialize;

/// A column's type, as Soufflé declares it: `number` (64-bit) or `symbol`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Column {
    Number,
    Symbol,
}

/// A relation a program reads or derives.
#[derive(Debug, Serialize)]
pub struct Relation {
    pub name: &'static str,
    pub columns: &'static [Column],
}

/// A Datalog program, written once for each engine: `workloads/<name>/program.dl` for
/// Soufflé, `program.dfx` for datafox, `program.rls` for Nemo, and Rust for the engines
/// that compile their programs in.
#[derive(Debug, Serialize)]
pub struct Program {
    pub name: &'static str,
    /// What it reads: a dataset writes each as `<name>.facts`.
    pub inputs: &'static [Relation],
    /// What it derives, and what each engine's answers are compared on.
    pub outputs: &'static [Relation],
}

use Column::{Number, Symbol};

const fn relation(name: &'static str, columns: &'static [Column]) -> Relation {
    Relation { name, columns }
}

const EDGE: Relation = relation("edge", &[Number, Number]);
const SOURCE: Relation = relation("source", &[Number]);
const NODE: Relation = relation("node", &[Number]);

/// Transitive closure: every path in a graph.
pub const TC: Program = Program {
    name: "tc",
    inputs: &[EDGE],
    outputs: &[relation("path", &[Number, Number])],
};

/// The nodes reachable from a source.
pub const REACH: Program = Program {
    name: "reach",
    inputs: &[EDGE, SOURCE],
    outputs: &[relation("reach", &[Number])],
};

/// Same generation: nodes as far from a common ancestor as each other.
pub const SG: Program = Program {
    name: "sg",
    inputs: &[relation("parent", &[Number, Number])],
    outputs: &[relation("sg", &[Number, Number])],
};

/// Andersen's points-to analysis.
pub const ANDERSEN: Program = Program {
    name: "andersen",
    inputs: &[
        relation("addressOf", &[Number, Number]),
        relation("assign", &[Number, Number]),
        relation("load", &[Number, Number]),
        relation("store", &[Number, Number]),
    ],
    outputs: &[relation("pointsTo", &[Number, Number])],
};

/// Reachability, then the nodes it doesn't reach: stratified negation.
pub const UNREACHABLE: Program = Program {
    name: "unreachable",
    inputs: &[NODE, EDGE, SOURCE],
    outputs: &[
        relation("reach", &[Number]),
        relation("unreachable", &[Number]),
    ],
};

/// Each node's out-degree, and the largest: aggregates.
pub const DEGREES: Program = Program {
    name: "degrees",
    inputs: &[EDGE],
    outputs: &[
        relation("outdeg", &[Number, Number]),
        relation("maxout", &[Number]),
    ],
};

/// Joins over symbols, with negation and a prefix test, shaped like a code analysis:
/// unused definitions, test names, and uses across files.
pub const CODE: Program = Program {
    name: "code",
    inputs: &[
        relation("defined", &[Symbol, Symbol]),
        relation("uses", &[Symbol, Symbol]),
        relation("name", &[Symbol, Symbol]),
    ],
    outputs: &[
        relation("unused", &[Symbol, Symbol]),
        relation("testName", &[Symbol]),
        relation("crossFile", &[Symbol, Symbol, Symbol]),
    ],
};

pub const PROGRAMS: &[&Program] = &[&TC, &REACH, &SG, &ANDERSEN, &UNREACHABLE, &DEGREES, &CODE];

/// The facts a program runs over, generated from these parameters alone.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Dataset {
    /// `0 -> 1 -> ... -> nodes - 1`.
    Chain { nodes: u64 },
    /// `edges` distinct edges between distinct nodes, uniformly at random; every node,
    /// and nodes `0..10` as the sources.
    Random { nodes: u64, edges: u64, seed: u64 },
    /// A complete binary tree with `depth + 1` levels, node `i` the parent of `2i + 1`
    /// and `2i + 2`.
    BinaryTree { depth: u32 },
    /// A program's pointer statements over `variables` variables, each kind between
    /// distinct variables chosen uniformly at random.
    Pointers {
        variables: u64,
        address_of: u64,
        assign: u64,
        load: u64,
        store: u64,
        seed: u64,
    },
    /// `symbols` definitions over `symbols / 50` files, each symbol used 3 times on
    /// average from random files, and a tenth named `test_…`.
    Code { symbols: u64, seed: u64 },
}

/// A program over datasets of growing size.
#[derive(Debug)]
pub struct Workload {
    pub name: &'static str,
    pub program: &'static Program,
    pub sizes: &'static [(&'static str, Dataset)],
}

const SEED: u64 = 0x00da_7af0;

/// Pointer statements over `variables` variables. Points-to sets grow with the square of
/// the variables, and jump past a threshold in these proportions: 10,000 variables give
/// about 0.3M points-to tuples, and 40,000 about 4M.
const fn pointers(variables: u64) -> Dataset {
    Dataset::Pointers {
        variables,
        address_of: variables / 10,
        assign: variables * 8 / 10,
        load: variables / 10,
        store: variables / 10,
        seed: SEED,
    }
}

pub const WORKLOADS: &[Workload] = &[
    Workload {
        name: "tc-chain",
        program: &TC,
        sizes: &[
            ("s", Dataset::Chain { nodes: 500 }),
            ("m", Dataset::Chain { nodes: 1_000 }),
            ("l", Dataset::Chain { nodes: 2_000 }),
            ("xl", Dataset::Chain { nodes: 20_000 }),
        ],
    },
    Workload {
        name: "tc-random",
        program: &TC,
        sizes: &[
            (
                "s",
                Dataset::Random {
                    nodes: 500,
                    edges: 1_000,
                    seed: SEED,
                },
            ),
            (
                "m",
                Dataset::Random {
                    nodes: 1_000,
                    edges: 2_000,
                    seed: SEED,
                },
            ),
            (
                "l",
                Dataset::Random {
                    nodes: 2_000,
                    edges: 4_000,
                    seed: SEED,
                },
            ),
            (
                "xl",
                Dataset::Random {
                    nodes: 20_000,
                    edges: 40_000,
                    seed: SEED,
                },
            ),
        ],
    },
    Workload {
        name: "reach",
        program: &REACH,
        sizes: &[
            (
                "s",
                Dataset::Random {
                    nodes: 100_000,
                    edges: 400_000,
                    seed: SEED,
                },
            ),
            (
                "m",
                Dataset::Random {
                    nodes: 1_000_000,
                    edges: 4_000_000,
                    seed: SEED,
                },
            ),
            (
                "l",
                Dataset::Random {
                    nodes: 4_000_000,
                    edges: 16_000_000,
                    seed: SEED,
                },
            ),
            (
                "xl",
                Dataset::Random {
                    nodes: 40_000_000,
                    edges: 160_000_000,
                    seed: SEED,
                },
            ),
        ],
    },
    Workload {
        name: "sg",
        program: &SG,
        sizes: &[
            ("s", Dataset::BinaryTree { depth: 9 }),
            ("m", Dataset::BinaryTree { depth: 10 }),
            ("l", Dataset::BinaryTree { depth: 11 }),
            ("xl", Dataset::BinaryTree { depth: 14 }),
        ],
    },
    Workload {
        name: "andersen",
        program: &ANDERSEN,
        sizes: &[
            ("s", pointers(10_000)),
            ("m", pointers(20_000)),
            ("l", pointers(40_000)),
            ("xl", pointers(400_000)),
        ],
    },
    Workload {
        name: "unreachable",
        program: &UNREACHABLE,
        sizes: &[
            (
                "s",
                Dataset::Random {
                    nodes: 100_000,
                    edges: 200_000,
                    seed: SEED,
                },
            ),
            (
                "m",
                Dataset::Random {
                    nodes: 1_000_000,
                    edges: 2_000_000,
                    seed: SEED,
                },
            ),
            (
                "l",
                Dataset::Random {
                    nodes: 4_000_000,
                    edges: 8_000_000,
                    seed: SEED,
                },
            ),
            (
                "xl",
                Dataset::Random {
                    nodes: 40_000_000,
                    edges: 80_000_000,
                    seed: SEED,
                },
            ),
        ],
    },
    Workload {
        name: "degrees",
        program: &DEGREES,
        sizes: &[
            (
                "s",
                Dataset::Random {
                    nodes: 100_000,
                    edges: 400_000,
                    seed: SEED,
                },
            ),
            (
                "m",
                Dataset::Random {
                    nodes: 1_000_000,
                    edges: 4_000_000,
                    seed: SEED,
                },
            ),
            (
                "l",
                Dataset::Random {
                    nodes: 4_000_000,
                    edges: 16_000_000,
                    seed: SEED,
                },
            ),
            (
                "xl",
                Dataset::Random {
                    nodes: 40_000_000,
                    edges: 160_000_000,
                    seed: SEED,
                },
            ),
        ],
    },
    Workload {
        name: "code",
        program: &CODE,
        sizes: &[
            (
                "s",
                Dataset::Code {
                    symbols: 50_000,
                    seed: SEED,
                },
            ),
            (
                "m",
                Dataset::Code {
                    symbols: 500_000,
                    seed: SEED,
                },
            ),
            (
                "l",
                Dataset::Code {
                    symbols: 2_000_000,
                    seed: SEED,
                },
            ),
            (
                "xl",
                Dataset::Code {
                    symbols: 20_000_000,
                    seed: SEED,
                },
            ),
        ],
    },
];

/// The workload named `name`.
pub fn workload(name: &str) -> Option<&'static Workload> {
    WORKLOADS.iter().find(|workload| workload.name == name)
}

/// The program named `name`.
pub fn program(name: &str) -> Option<&'static Program> {
    PROGRAMS
        .iter()
        .copied()
        .find(|program| program.name == name)
}
