//! A program compiled for evaluation over a [`FactStore`]: its strata, and each rule's body
//! over numbered slots. An environment with a planning cache compiles a program once, and
//! evaluates it over every store it's given.
//!
//! Each stratum is evaluated semi-naively. A relation's tuples are only ever appended, so
//! what a round added is a range of them: the round after reads that range through one
//! atom at a time. A rule's head is projected from a solution's slots, and a tuple is
//! copied only when it's new.

use std::hash::{BuildHasher, Hash};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use hashbrown::HashTable;
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::body::{Body, Keep, Reader, Source, run};
use crate::program::{Derived, Heads, body_query};
use crate::relation::hash_values;
use crate::{
    DatafoxEnvironment, FactStore, FactTuple, HeadTerm, Prelude, Program, Query, Result, Term,
    Value,
};

/// A program, compiled.
pub(crate) struct CompiledProgram {
    /// The prelude its builtins are bound from.
    prelude: Prelude,
    /// The relations it defines, in the order of their numbers.
    predicates: Vec<String>,
    strata: Vec<Stratum>,
}

struct Stratum {
    /// Its relations, and their numbers.
    relations: Vec<(String, usize)>,
    /// The program's facts of them.
    facts: Vec<(usize, FactTuple)>,
    rules: Vec<CompiledRule>,
}

struct CompiledRule {
    /// The rule's position in the program.
    rule: usize,
    /// The number of its head's relation.
    head: usize,
    /// Its head's terms, unless it aggregates.
    projection: Option<Vec<Projected>>,
    /// The slots the head reads.
    kept: Vec<usize>,
    body: Body,
    /// The atoms of its body that read a relation of its own stratum, and the number of
    /// that relation: each reads the last round's tuples in a round of its own.
    recursive: Vec<(usize, usize)>,
}

/// A head term, from a solution's slots.
enum Projected {
    Slot(usize),
    Const(Value),
}

impl CompiledProgram {
    /// Compiles `program`, planning each rule's body in `environment`.
    ///
    /// # Errors
    /// As [`Program::strata`], or if a body can't be planned.
    pub(crate) fn new(environment: &DatafoxEnvironment, program: &Program) -> Result<Self> {
        let strata = program.strata()?;
        let predicates: Vec<String> = program.defined().into_iter().map(str::to_owned).collect();
        let numbers: FxHashMap<&str, usize> = predicates
            .iter()
            .enumerate()
            .map(|(number, predicate)| (predicate.as_str(), number))
            .collect();
        let prelude = environment.prelude();
        let source = |predicate: &str| {
            numbers
                .get(predicate)
                .map_or(Source::Store, |&number| Source::Derived(number))
        };
        let mut compiled = Vec::with_capacity(strata.len());
        for stratum in strata {
            let relations: Vec<(String, usize)> = stratum
                .iter()
                .map(|predicate| (predicate.clone(), numbers[predicate.as_str()]))
                .collect();
            let facts = program
                .facts
                .iter()
                .filter(|fact| stratum.contains(&fact.predicate))
                .map(|fact| {
                    let tuple = fact.args.iter().filter_map(Term::const_value).cloned();
                    (numbers[fact.predicate.as_str()], tuple.collect())
                })
                .collect();
            let mut rules = Vec::new();
            for (at, rule) in program.rules.iter().enumerate() {
                if !stratum.contains(&rule.head.predicate) {
                    continue;
                }
                let prepared = environment.prepare(&body_query(&rule.body)?)?;
                let body = Body::lower(&prepared.bind(prelude)?, &source);
                let slot = |variable: &str| {
                    body.slot(variable)
                        .expect("a safe rule binds its head's variables in its body")
                };
                let aggregates = rule
                    .head
                    .args
                    .iter()
                    .any(|term| matches!(term, HeadTerm::Aggregate { .. }));
                let projection = (!aggregates).then(|| {
                    rule.head
                        .args
                        .iter()
                        .map(|term| match term {
                            HeadTerm::Term(Term::Var(variable)) => Projected::Slot(slot(variable)),
                            HeadTerm::Term(term) => Projected::Const(
                                term.const_value()
                                    .cloned()
                                    .expect("a head's terms are checked in strata"),
                            ),
                            HeadTerm::Aggregate { .. } => unreachable!("it doesn't aggregate"),
                        })
                        .collect::<Vec<_>>()
                });
                let kept = match &projection {
                    Some(terms) => terms
                        .iter()
                        .filter_map(|term| match term {
                            Projected::Slot(slot) => Some(*slot),
                            Projected::Const(_) => None,
                        })
                        .collect(),
                    // An aggregate reads the body's distinct solutions: every slot.
                    None => (0..body.names().len()).collect(),
                };
                let recursive = body
                    .derived_atoms()
                    .filter(|(_, number)| relations.iter().any(|(_, own)| own == number))
                    .collect();
                rules.push(CompiledRule {
                    rule: at,
                    head: numbers[rule.head.predicate.as_str()],
                    projection,
                    kept,
                    body,
                    recursive,
                });
            }
            compiled.push(Stratum {
                relations,
                facts,
                rules,
            });
        }
        Ok(Self {
            prelude: prelude.clone(),
            predicates,
            strata: compiled,
        })
    }

    /// Evaluates the relations `wanted` need (every one, if `None`) over `store`.
    ///
    /// # Errors
    /// If a body can't be evaluated.
    pub(crate) fn evaluate<S: FactStore + ?Sized>(
        &self,
        program: &Program,
        store: &S,
        wanted: Option<&[&str]>,
    ) -> Result<Derived> {
        let needed = wanted.map(|wanted| program.needed(wanted.iter().copied()));
        let mut derived = Derived::numbered(self.predicates.len());
        let mut staged: Vec<Staged> = self.predicates.iter().map(|_| Staged::default()).collect();
        for stratum in &self.strata {
            if needed.as_ref().is_some_and(|needed| {
                !stratum
                    .relations
                    .iter()
                    .any(|(predicate, _)| needed.contains(predicate))
            }) {
                continue;
            }
            for (predicate, number) in &stratum.relations {
                derived.name(*number, predicate);
            }
            for (number, tuple) in &stratum.facts {
                derived.relation_mut(*number).insert(tuple.clone());
            }
            let mut round = Round {
                program,
                prelude: &self.prelude,
                store,
                derived: &mut derived,
                staged: &mut staged,
            };
            round.evaluate(stratum)?;
        }
        Ok(derived)
    }
}

/// One stratum's evaluation.
struct Round<'r, S: FactStore + ?Sized> {
    program: &'r Program,
    prelude: &'r Prelude,
    store: &'r S,
    derived: &'r mut Derived,
    staged: &'r mut [Staged],
}

impl<S: FactStore + ?Sized> Round<'_, S> {
    fn evaluate(&mut self, stratum: &Stratum) -> Result<()> {
        for rule in &stratum.rules {
            self.solve(rule, None)?;
        }
        let mut added = self.commit(stratum);
        let recursive = stratum.rules.iter().any(|rule| !rule.recursive.is_empty());
        while recursive && added.iter().any(|(_, range)| !range.is_empty()) {
            for rule in &stratum.rules {
                for &(at, number) in &rule.recursive {
                    let Some((_, range)) = added.iter().find(|(own, _)| *own == number) else {
                        continue;
                    };
                    if !range.is_empty() {
                        self.solve(rule, Some((at, range.clone())))?;
                    }
                }
            }
            added = self.commit(stratum);
        }
        Ok(())
    }

    /// Stages the head tuples `rule`'s body gives, with the atom at `delta` reading only
    /// that range of its relation's tuples.
    fn solve(&mut self, rule: &CompiledRule, delta: Option<(usize, Range<usize>)>) -> Result<()> {
        let keep = Keep::Slots(&rule.kept);
        let plan = {
            let (store, derived, prelude) = (self.store, &*self.derived, self.prelude);
            let delta_rows = delta.as_ref().map_or(0, |(_, range)| range.len());
            let mut estimate =
                |predicate: &str, source: &Source, delta: bool, pattern: &[Option<Value>]| {
                    match source {
                        Source::Derived(_) if delta => delta_rows,
                        Source::Derived(number) => derived.relation(*number).len(),
                        Source::Store => {
                            store.estimate(predicate, pattern).rows
                                + prelude.facts().estimate(predicate, pattern).rows
                        }
                    }
                };
            rule.body.plan(
                delta.as_ref().map(|(at, _)| *at),
                keep,
                prelude,
                &mut estimate,
            )?
        };
        for (number, columns) in plan.indexes() {
            self.derived.relation_mut(number).prepare(columns);
        }
        let derived = &*self.derived;
        let reader = Reader {
            store: self.store,
            prelude: self.prelude.facts(),
            derived: Some(derived.relations()),
            delta: delta.map_or(0..0, |(_, range)| range),
        };
        let relation = derived.relation(rule.head);
        let staged = &mut self.staged[rule.head];
        match &rule.projection {
            Some(projection) => {
                let mut values: Vec<&Value> = Vec::with_capacity(projection.len());
                run(&plan, &reader, &mut |frame| {
                    values.clear();
                    values.extend(projection.iter().map(|term| match term {
                        Projected::Slot(slot) => frame[*slot],
                        Projected::Const(value) => value,
                    }));
                    let hash = hash_values(values.iter().copied());
                    if !relation.contains(hash, &values) {
                        staged.add(hash, &values);
                    }
                    Ok(())
                })
            }
            None => {
                let rule_ast = &self.program.rules[rule.rule];
                let mut heads = Heads::new(rule_ast);
                let body = &rule.body;
                run(&plan, &reader, &mut |frame| {
                    heads.add(&|variable| {
                        let slot = body.slot(variable).expect("a safe rule binds its head");
                        frame[slot].clone()
                    });
                    Ok(())
                })?;
                for tuple in heads.finish()? {
                    let values: Vec<&Value> = tuple.iter().collect();
                    let hash = hash_values(values.iter().copied());
                    if !relation.contains(hash, &values) {
                        staged.add(hash, &values);
                    }
                }
                Ok(())
            }
        }
    }

    /// Adds what was staged to each relation of `stratum`: returns the tuples each was
    /// added, by its number.
    fn commit(&mut self, stratum: &Stratum) -> Vec<(usize, Range<usize>)> {
        stratum
            .relations
            .iter()
            .map(|&(_, number)| {
                let staged = std::mem::take(&mut self.staged[number]);
                let relation = self.derived.relation_mut(number);
                let start = relation.len();
                for (hash, tuple) in staged.tuples {
                    relation.push_new(hash, tuple);
                }
                (number, start..relation.len())
            })
            .collect()
    }
}

/// The new tuples of a relation a round found, each once, until they're added to it.
#[derive(Default)]
struct Staged {
    tuples: Vec<(u64, FactTuple)>,
    members: HashTable<u32>,
}

impl Staged {
    /// Stages `values`, whose [`hash_values`] is `hash`, unless they already are.
    fn add(&mut self, hash: u64, values: &[&Value]) {
        let tuples = &self.tuples;
        let same = |&at: &u32| {
            let (_, tuple) = &tuples[at as usize];
            tuple.iter().zip(values).all(|(a, b)| a == *b)
        };
        if self.members.find(hash, same).is_some() {
            return;
        }
        let at = u32::try_from(self.tuples.len()).expect("fewer than 2^32 tuples in a round");
        self.members
            .insert_unique(hash, at, |&at| tuples[at as usize].0);
        self.tuples
            .push((hash, values.iter().map(|&value| value.clone()).collect()));
    }
}

/// What was compiled of a program or a query, by its hash: each with what it was compiled
/// from, and the prelude it was compiled with.
type ByHash<K, V> = FxHashMap<u64, Vec<(K, Prelude, Arc<V>)>>;

/// The programs and queries an environment compiled.
#[derive(Default)]
pub(crate) struct Compiled {
    programs: Mutex<ByHash<Program, CompiledProgram>>,
    queries: Mutex<ByHash<Query, Body>>,
}

/// What `compiled` has of `key` with `prelude`, compiling it with `compile` if nothing.
fn cached<K: Hash + Eq + Clone, V>(
    compiled: &Mutex<ByHash<K, V>>,
    key: &K,
    prelude: &Prelude,
    compile: impl FnOnce() -> Result<V>,
) -> Result<Arc<V>> {
    let lock = || {
        compiled
            .lock()
            .expect("what's compiled is never locked across a panic")
    };
    let hash = FxBuildHasher.hash_one(key);
    let found = lock().get(&hash).and_then(|same_hash| {
        same_hash
            .iter()
            .find(|(known, with, _)| with.same(prelude) && known == key)
            .map(|(_, _, value)| Arc::clone(value))
    });
    if let Some(value) = found {
        return Ok(value);
    }
    // Compiled without the lock: another thread may compile it too, and both are the same.
    let value = Arc::new(compile()?);
    lock()
        .entry(hash)
        .or_default()
        .push((key.clone(), prelude.clone(), Arc::clone(&value)));
    Ok(value)
}

impl Compiled {
    /// `program` compiled in `environment`, compiling it if it wasn't yet.
    ///
    /// # Errors
    /// As [`CompiledProgram::new`].
    pub(crate) fn program(
        &self,
        environment: &DatafoxEnvironment,
        program: &Program,
    ) -> Result<Arc<CompiledProgram>> {
        cached(&self.programs, program, environment.prelude(), || {
            CompiledProgram::new(environment, program)
        })
    }

    /// `query`'s body, compiled in `environment`, compiling it if it wasn't yet.
    ///
    /// # Errors
    /// If it can't be planned.
    pub(crate) fn query(
        &self,
        environment: &DatafoxEnvironment,
        query: &Query,
    ) -> Result<Arc<Body>> {
        cached(&self.queries, query, environment.prelude(), || {
            compile_query(environment, query)
        })
    }
}

/// `query`'s body, every atom reading the store.
///
/// # Errors
/// If it can't be planned.
pub(crate) fn compile_query(environment: &DatafoxEnvironment, query: &Query) -> Result<Body> {
    let prepared = environment.prepare(query)?;
    Ok(Body::lower(&prepared.bind(environment.prelude())?, &|_| {
        Source::Store
    }))
}
