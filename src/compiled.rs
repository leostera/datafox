//! A program compiled for evaluation over a [`FactStore`]: its strata, and each rule's body
//! over numbered slots. An environment with a planning cache compiles a program once, and
//! evaluates it over every store it's given.
//!
//! Each stratum is evaluated semi-naively. A relation's tuples are only ever appended, so
//! what a round added is a range of them: the round after reads that range through one
//! atom at a time. A rule's head is projected from a solution's slots, and a tuple is
//! copied only when it's new.

use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::body::{Body, Keep, Plan, Reader, Source, run};
use crate::program::{Derived, Heads, body_query};
use crate::relation::{Distinct, Relation, hash_values};
use crate::{
    DatafoxEnvironment, FactStore, FactTuple, HeadTerm, Prelude, Program, Query, Result, Rule,
    Term, Value,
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
                let body = match &projection {
                    Some(terms) => body.keeping(Keep::Slots(
                        terms
                            .iter()
                            .filter_map(|term| match term {
                                Projected::Slot(slot) => Some(*slot),
                                Projected::Const(_) => None,
                            })
                            .collect(),
                    )),
                    // An aggregate reads the body's distinct solutions: every slot.
                    None => body,
                };
                let recursive = body
                    .derived_atoms()
                    .filter(|(_, number)| relations.iter().any(|(_, own)| own == number))
                    .collect();
                rules.push(CompiledRule {
                    rule: at,
                    head: numbers[rule.head.predicate.as_str()],
                    projection,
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
        let mut staged: Vec<Distinct> = self
            .predicates
            .iter()
            .map(|_| Distinct::default())
            .collect();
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
            let mut fixpoint = Fixpoint {
                program,
                prelude: &self.prelude,
                store,
                derived: &mut derived,
                staged: &mut staged,
            };
            fixpoint.evaluate(stratum)?;
        }
        Ok(derived)
    }
}

/// A stratum evaluated to its fixpoint.
struct Fixpoint<'r, S: FactStore + ?Sized> {
    program: &'r Program,
    prelude: &'r Prelude,
    store: &'r S,
    derived: &'r mut Derived,
    staged: &'r mut [Distinct],
}

impl<S: FactStore + ?Sized> Fixpoint<'_, S> {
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
        let plan = self.plan(rule, delta.as_ref())?;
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
        let head = Head {
            relation: derived.relation(rule.head),
            staged: &mut self.staged[rule.head],
        };
        match &rule.projection {
            Some(projection) => head.project(&plan, &reader, projection),
            None => head.aggregate(&plan, &reader, &self.program.rules[rule.rule], &rule.body),
        }
    }

    /// `rule`'s plan for this round, ordered by what the store and the relations hold.
    fn plan(
        &self,
        rule: &CompiledRule,
        delta: Option<&(usize, Range<usize>)>,
    ) -> Result<Arc<Plan>> {
        let (store, derived, prelude) = (self.store, &*self.derived, self.prelude);
        let delta_rows = delta.map_or(0, |(_, range)| range.len());
        let mut estimate =
            |predicate: &str, source: &Source, delta: bool, pattern: &[Option<Value>]| match source
            {
                Source::Derived(_) if delta => delta_rows,
                Source::Derived(number) => derived.relation(*number).len(),
                Source::Store => {
                    store.estimate(predicate, pattern).rows
                        + prelude.facts().estimate(predicate, pattern).rows
                }
            };
        rule.body
            .plan(delta.map(|(at, _)| *at), prelude, &mut estimate)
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
                for (hash, tuple) in staged.into_tuples() {
                    relation.push_new(hash, tuple);
                }
                (number, start..relation.len())
            })
            .collect()
    }
}

/// A rule's head relation, as a round finds its tuples: those it doesn't have are staged.
struct Head<'h> {
    relation: &'h Relation,
    staged: &'h mut Distinct,
}

impl Head<'_> {
    /// Stages a tuple of `projection` from each solution of `plan`.
    fn project<'a, S: FactStore + ?Sized>(
        mut self,
        plan: &'a Plan,
        reader: &Reader<'a, S>,
        projection: &'a [Projected],
    ) -> Result<()> {
        let mut values: Vec<&Value> = Vec::with_capacity(projection.len());
        run(plan, reader, &mut |frame| {
            values.clear();
            values.extend(projection.iter().map(|term| match term {
                Projected::Slot(slot) => frame[*slot],
                Projected::Const(value) => value,
            }));
            self.stage(&values);
            Ok(())
        })
    }

    /// Stages the tuples `rule`'s aggregating head gives `plan`'s solutions.
    fn aggregate<S: FactStore + ?Sized>(
        mut self,
        plan: &Plan,
        reader: &Reader<'_, S>,
        rule: &Rule,
        body: &Body,
    ) -> Result<()> {
        let mut heads = Heads::new(rule);
        run(plan, reader, &mut |frame| {
            heads.add(&|variable| {
                let slot = body.slot(variable).expect("a safe rule binds its head");
                frame[slot].clone()
            });
            Ok(())
        })?;
        for tuple in heads.finish()? {
            let values: Vec<&Value> = tuple.iter().collect();
            self.stage(&values);
        }
        Ok(())
    }

    /// Stages `values`, unless the relation has them.
    fn stage(&mut self, values: &[&Value]) {
        let hash = hash_values(values.iter().copied());
        if !self.relation.contains(hash, values) {
            self.staged.insert(hash, values);
        }
    }
}

/// What was compiled of a program or a query, by its hash: each with what it was compiled
/// from, and the prelude it was compiled with.
type ByHash<K, V> = FxHashMap<u64, Vec<(K, Prelude, Arc<V>)>>;

/// A query, and the variables its answers read (every one, if `None`).
type QueryKey = (Query, Option<Vec<String>>);

/// The programs and queries an environment compiled.
#[derive(Default)]
pub(crate) struct Compiled {
    programs: Mutex<ByHash<Program, CompiledProgram>>,
    queries: Mutex<ByHash<QueryKey, Body>>,
}

/// What `compiled` has with `prelude` of the key that hashes to `hash` and `is` says it
/// is, compiling it with `compile` if nothing, and keeping it under `key()`.
fn cached<K, V>(
    compiled: &Mutex<ByHash<K, V>>,
    hash: u64,
    is: impl Fn(&K) -> bool,
    key: impl FnOnce() -> K,
    prelude: &Prelude,
    compile: impl FnOnce() -> Result<V>,
) -> Result<Arc<V>> {
    let lock = || {
        compiled
            .lock()
            .expect("what's compiled is never locked across a panic")
    };
    let found = lock().get(&hash).and_then(|same_hash| {
        same_hash
            .iter()
            .find(|(known, with, _)| with.same(prelude) && is(known))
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
        .push((key(), prelude.clone(), Arc::clone(&value)));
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
        cached(
            &self.programs,
            FxBuildHasher.hash_one(program),
            |known| known == program,
            || program.clone(),
            environment.prelude(),
            || CompiledProgram::new(environment, program),
        )
    }

    /// `query`'s body, its answers reading `variables` (every one, if `None`), compiled in
    /// `environment`, compiling it if it wasn't yet.
    ///
    /// # Errors
    /// If it can't be planned.
    pub(crate) fn query(
        &self,
        environment: &DatafoxEnvironment,
        query: &Query,
        variables: Option<&[&str]>,
    ) -> Result<Arc<Body>> {
        let is = |(known, read): &QueryKey| {
            let same_variables = match (read, variables) {
                (None, None) => true,
                (Some(read), Some(variables)) => read.iter().eq(variables.iter()),
                _ => false,
            };
            same_variables && known == query
        };
        let key = || {
            let read = variables.map(|read| read.iter().map(|&name| name.to_owned()).collect());
            (query.clone(), read)
        };
        cached(
            &self.queries,
            FxBuildHasher.hash_one((query, variables)),
            is,
            key,
            environment.prelude(),
            || compile_query(environment, query, variables),
        )
    }
}

/// `query`'s body, every atom reading the store, its answers reading `variables` (every
/// one, if `None`).
///
/// # Errors
/// If it can't be planned.
pub(crate) fn compile_query(
    environment: &DatafoxEnvironment,
    query: &Query,
    variables: Option<&[&str]>,
) -> Result<Body> {
    let prepared = environment.prepare(query)?;
    let body = Body::lower(&prepared.bind(environment.prelude())?, &|_| Source::Store);
    let Some(variables) = variables else {
        return Ok(body);
    };
    let slots = variables
        .iter()
        .filter_map(|name| body.slot(name))
        .collect();
    Ok(body.keeping(Keep::Slots(slots)))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::{
        BinaryRelation, DatafoxClient, DatafoxConfig, DatafoxEnvironment, FactEstimate, FactStore,
        FactTuple, InMemoryStorage, Layered, Prelude, Result, Value, evaluate, evaluate_in,
        parse_program,
    };

    /// A store that counts the tuples read from it.
    struct Counting {
        facts: InMemoryStorage,
        read: AtomicUsize,
    }

    impl Counting {
        fn new(facts: impl IntoIterator<Item = (&'static str, Vec<FactTuple>)>) -> Self {
            let facts = facts
                .into_iter()
                .map(|(predicate, tuples)| (predicate.to_owned(), tuples));
            Self {
                facts: InMemoryStorage::from_facts(facts),
                read: AtomicUsize::new(0),
            }
        }

        fn read(&self) -> usize {
            self.read.load(Ordering::Relaxed)
        }
    }

    impl FactStore for Counting {
        type Scan<'store, 'pattern>
            = Box<dyn Iterator<Item = &'store FactTuple> + 'store>
        where
            Self: 'store;

        fn scan<'store, 'pattern>(
            &'store self,
            predicate: &str,
            pattern: &'pattern [Option<Value>],
        ) -> Self::Scan<'store, 'pattern> {
            let found = self.facts.facts_matching(predicate, pattern);
            Box::new(found.into_iter().inspect(|_| {
                self.read.fetch_add(1, Ordering::Relaxed);
            }))
        }

        fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
            self.facts.estimate(predicate, pattern)
        }
    }

    fn ints(values: &[i64]) -> FactTuple {
        values.iter().copied().map(Value::integer).collect()
    }

    fn sorted(derived: &crate::Derived, predicate: &str) -> Vec<FactTuple> {
        let mut tuples = derived.tuples(predicate).to_vec();
        tuples.sort();
        tuples
    }

    #[test]
    fn an_atom_whose_bindings_nothing_reads_stops_at_its_first_match() -> Result<()> {
        // Each `a` has ten `b`s: `has(X)` needs one.
        let b = (1..=3)
            .flat_map(|x| (0..10).map(move |y| ints(&[x, y])))
            .collect();
        let store = Counting::new([("a", vec![ints(&[1]), ints(&[2]), ints(&[3])]), ("b", b)]);
        let program = parse_program("has(X) :- a(X), b(X, Y).")?;
        let derived = evaluate(&program, &store, None)?;
        assert_eq!(
            sorted(&derived, "has"),
            [ints(&[1]), ints(&[2]), ints(&[3])]
        );
        // Three `a`s, and one `b` for each: a scan that kept going would read thirty.
        assert_eq!(store.read(), 3 + 3);
        let all = DatafoxClient::new(DatafoxConfig::new(&store))?
            .eval(&crate::parse_query("a(X), b(X, Y)")?)?
            .count();
        assert_eq!(all, 30, "a query keeps every binding: no semi-join");
        Ok(())
    }

    #[test]
    fn distinct_answers_read_only_their_variables() -> Result<()> {
        let b = (1..=3)
            .flat_map(|x| (0..10).map(move |y| ints(&[x, y])))
            .collect();
        let store = Counting::new([("a", vec![ints(&[1]), ints(&[2]), ints(&[3])]), ("b", b)]);
        let environment = DatafoxEnvironment::builder()
            .with_planning_cache(crate::PlanningCache::unbounded())
            .build();
        let client = DatafoxClient::new(DatafoxConfig::new(&store).with_environment(environment))?;
        let query = crate::parse_query("a(X), b(X, Y)")?;
        let found = client.eval_distinct(&query, &["X", "Z"])?;
        let expected: Vec<Vec<Option<Value>>> = (1..=3)
            .map(|x| vec![Some(Value::integer(x)), None])
            .collect();
        assert_eq!(found, expected, "each `X` once, and `Z` isn't the query's");
        assert_eq!(store.read(), 3 + 3, "one `b` for each `X`: `Y` isn't read");
        let pairs = client.eval_distinct(&query, &["Y", "X"])?;
        assert_eq!(
            pairs.len(),
            30,
            "a body is compiled for what its answers read"
        );
        assert_eq!(pairs[0].len(), 2);
        Ok(())
    }

    #[test]
    fn an_equality_with_a_fresh_variable_is_a_key_to_look_up_by() -> Result<()> {
        let lines = (1..=100).map(|line| ints(&[line])).collect();
        let store = Counting::new([("line", lines)]);
        let program = parse_program("next(A, B) :- line(A), line(B), (A + 1) = B.")?;
        let derived = evaluate(&program, &store, None)?;
        assert_eq!(derived.len("next"), 99);
        // One scan of `line`, then one lookup per line, each matching at most one: not a
        // hundred lines per line.
        assert!(store.read() <= 200, "read {} tuples", store.read());
        Ok(())
    }

    #[test]
    fn an_equality_the_prelude_redefines_is_tested_not_looked_up_by() -> Result<()> {
        let store = Counting::new([("n", vec![ints(&[1]), ints(&[2])])]);
        let prelude = Prelude::new()
            .with_relation(BinaryRelation::from_bool("=", |left, right| left != right));
        let environment = DatafoxEnvironment::builder().with_prelude(prelude).build();
        let program = parse_program("other(A, B) :- n(A), n(B), A = B.")?;
        let derived = evaluate_in(&environment, &program, &store, None)?;
        assert_eq!(sorted(&derived, "other"), [ints(&[1, 2]), ints(&[2, 1])]);
        Ok(())
    }

    #[test]
    fn a_compiled_regex_reads_strings_and_an_invalid_one_matches_nothing() -> Result<()> {
        let text = |text: &str| vec![Value::string(text)];
        let store = InMemoryStorage::from_facts([(
            "text".to_owned(),
            vec![text("todo: x"), text("done"), vec![Value::integer(7)]],
        )]);
        let program = parse_program(
            "todo(T) :- text(T), matchesRegex(T, \"^todo\").\n\
             rest(T) :- text(T), notMatchesRegex(T, \"^todo\").\n\
             broken(T) :- text(T), matchesRegex(T, \"[\").\n\
             not_broken(T) :- text(T), notMatchesRegex(T, \"[\").",
        )?;
        let derived = evaluate(&program, &store, None)?;
        assert_eq!(sorted(&derived, "todo"), [text("todo: x")]);
        assert_eq!(
            sorted(&derived, "rest"),
            [text("done")],
            "an integer isn't a string"
        );
        assert!(derived.tuples("broken").is_empty());
        assert_eq!(
            sorted(&derived, "not_broken"),
            [text("done"), text("todo: x")]
        );
        Ok(())
    }

    #[test]
    fn mutually_recursive_relations_reach_a_fixpoint() -> Result<()> {
        let edges = vec![ints(&[1, 2]), ints(&[2, 3]), ints(&[3, 4]), ints(&[4, 5])];
        let store = InMemoryStorage::from_facts([("edge".to_owned(), edges)]);
        let program = parse_program(
            "odd(X, Y) :- edge(X, Y).\n\
             odd(X, Z) :- even(X, Y), edge(Y, Z).\n\
             even(X, Z) :- odd(X, Y), edge(Y, Z).",
        )?;
        let derived = evaluate(&program, &store, None)?;
        let odd = [[1, 2], [1, 4], [2, 3], [2, 5], [3, 4], [4, 5]].map(|t| ints(&t));
        assert_eq!(sorted(&derived, "odd"), odd);
        let even = [[1, 3], [1, 5], [2, 4], [3, 5]].map(|t| ints(&t));
        assert_eq!(sorted(&derived, "even"), even);
        Ok(())
    }

    #[test]
    fn a_program_compiled_once_is_evaluated_over_each_store() -> Result<()> {
        let environment = DatafoxEnvironment::builder()
            .with_planning_cache(crate::PlanningCache::unbounded())
            .build();
        let program = parse_program("big(X) :- n(X), X > 1.")?;
        for top in [3, 5] {
            let store = InMemoryStorage::from_facts([(
                "n".to_owned(),
                (1..=top).map(|n| ints(&[n])).collect(),
            )]);
            let derived = evaluate_in(&environment, &program, &store, None)?;
            assert_eq!(derived.len("big"), usize::try_from(top - 1).unwrap());
            let layered = Layered::new(&store, &derived);
            let found = DatafoxClient::new(DatafoxConfig::new(&layered))?
                .eval(&crate::parse_query("big(X), !n(X)")?)?
                .count();
            assert_eq!(found, 0);
        }
        Ok(())
    }
}
