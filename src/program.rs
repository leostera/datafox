//! Programs: facts and rules evaluated over a store's facts to a fixpoint, then queries.
//!
//! A program's relations are the least fixpoint of its rules over its facts and the
//! store's. Rules may be recursive; a rule may negate, or aggregate over, only relations
//! that don't depend on it (stratification). Evaluation is semi-naive: each round, a rule
//! is evaluated once per recursive atom in its body, that atom reading only the tuples the
//! previous round added.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::derived::{LayeredStorage, delta_name};
use crate::relation::Relations;
use crate::{
    Aggregate, Atom, Clause, DatafoxClient, DatafoxConfig, DatafoxEnvironment, Derived, Error,
    FactStore, FactTuple, HeadTerm, Program, Result, Rule, Storage, Term, Value, body_query,
};

/// Evaluates the relations `wanted` need (every one the program defines, if `None`) over
/// `store`, to a fixpoint.
///
/// A relation the program defines holds the store's facts of it, the program's facts of
/// it, and what its rules derive from them all.
///
/// # Errors
/// As [`Program::strata`], or if a rule's body can't be evaluated.
pub fn evaluate<S: FactStore + ?Sized>(
    program: &Program,
    store: &S,
    wanted: Option<&[&str]>,
) -> Result<Derived> {
    evaluate_in(&DatafoxEnvironment::new(), program, store, wanted)
}

/// [`evaluate`], with `environment`'s prelude and its prepared queries: a planning cache
/// kept across evaluations plans each rule's body once, however many stores it's
/// evaluated over.
///
/// # Errors
/// As [`evaluate`].
pub fn evaluate_in<S: FactStore + ?Sized>(
    environment: &DatafoxEnvironment,
    program: &Program,
    store: &S,
    wanted: Option<&[&str]>,
) -> Result<Derived> {
    let compiled = environment.compiled(program)?;
    match store.numbered() {
        Some(facts) if !compiled.derives_prelude_facts() => crate::dense::evaluate(
            &compiled,
            program,
            facts,
            wanted,
            #[cfg(feature = "gpu")]
            environment.gpu(),
        ),
        _ => compiled.evaluate(program, store, wanted),
    }
}

/// [`evaluate`], over a [`Storage`]: the store's relations are asked for by what each
/// rule's body binds, a batch at a time, and streamed; only what the program derives is
/// held in memory.
///
/// # Errors
/// As [`evaluate`], or if the storage fails.
pub async fn evaluate_streaming<S: Storage + ?Sized>(
    program: &Program,
    storage: &S,
    wanted: Option<&[&str]>,
) -> Result<Derived> {
    let strata = program.strata()?;
    let needed = wanted.map(|wanted| program.needed(wanted.iter().copied()));
    let mut derived = Derived::default();
    for stratum in strata {
        if needed
            .as_ref()
            .is_some_and(|needed| !stratum.iter().any(|p| needed.contains(p)))
        {
            continue;
        }
        derived.start(program, &stratum);
        // A relation the program defines starts with the storage's facts of it, as with
        // its own: a program adds to what the storage holds of a relation.
        for predicate in &stratum {
            let arity = crate::compiled::arity(program, predicate);
            let mut tuples = storage
                .get_facts_matching(predicate, vec![None; arity])
                .await?;
            while let Some(tuple) = tuples.recv().await {
                let tuple = tuple?;
                if tuple.len() == arity {
                    derived.insert(predicate, tuple);
                }
            }
        }
        let rules = stratum_rules(program, &stratum);
        let mut added = Vec::new();
        for rule in &rules {
            added.push((
                rule.head.predicate.as_str(),
                solve_streaming(rule, &rule.body, storage, &derived).await?,
            ));
        }
        let mut delta = commit(&mut derived, added);
        while !delta.is_empty() {
            derived.delta = delta;
            let mut added = Vec::new();
            // The planner orders the streamed bodies by the storage's estimates.
            for (rule, body) in delta_bodies(&rules, &stratum, &|_, _| false) {
                added.push((
                    rule.head.predicate.as_str(),
                    solve_streaming(rule, &body, storage, &derived).await?,
                ));
            }
            delta = commit(&mut derived, added);
        }
        derived.delta = Relations::default();
    }
    Ok(derived)
}

/// The rules that define the relations of `stratum`.
fn stratum_rules<'p>(program: &'p Program, stratum: &[String]) -> Vec<&'p Rule> {
    program
        .rules
        .iter()
        .filter(|rule| stratum.contains(&rule.head.predicate))
        .collect()
}

/// Each rule of a recursive stratum once per recursive atom in its body, that atom reading
/// the last round's tuples: a semi-naive round. Empty if no rule is recursive.
///
/// An atom `first` says the last round added fewer tuples to than the body's first atom
/// matches goes first: the round starts from what's new, rather than finding it in
/// everything else.
fn delta_bodies<'p>(
    rules: &[&'p Rule],
    stratum: &[String],
    first: &dyn Fn(&str, &Atom) -> bool,
) -> Vec<(&'p Rule, Vec<Clause>)> {
    let mut bodies = Vec::new();
    for rule in rules {
        for (position, clause) in rule.body.iter().enumerate() {
            let Clause::Atom(atom) = clause else {
                continue;
            };
            if !stratum.contains(&atom.predicate) {
                continue;
            }
            let delta = Clause::Atom(Atom {
                predicate: delta_name(&atom.predicate),
                args: atom.args.clone(),
            });
            let mut body = rule.body.clone();
            let written_first = rule.body[..position]
                .iter()
                .find_map(|clause| match clause {
                    Clause::Atom(atom) => Some(atom),
                    _ => None,
                });
            if written_first.is_some_and(|written| first(&delta_name(&atom.predicate), written)) {
                body.remove(position);
                body.insert(0, delta);
            } else {
                body[position] = delta;
            }
            bodies.push((*rule, body));
        }
    }
    bodies
}

/// Adds tuples to what was derived; returns the ones that were new, under their delta names.
fn commit(derived: &mut Derived, added: Vec<(&str, Vec<FactTuple>)>) -> Relations {
    let mut delta = Relations::default();
    for (predicate, tuples) in added {
        let name = delta_name(predicate);
        for tuple in tuples {
            if derived.insert(predicate, tuple.clone()) {
                delta.entry(&name).insert(tuple);
            }
        }
    }
    delta
}

/// The head tuples `body` gives `rule` over a [`Storage`]: the body's solutions are
/// streamed into the heads.
async fn solve_streaming<S: Storage + ?Sized>(
    rule: &Rule,
    body: &[Clause],
    storage: &S,
    derived: &Derived,
) -> Result<Vec<FactTuple>> {
    let layered = LayeredStorage::new(storage, derived);
    let client = DatafoxClient::new(DatafoxConfig::new(&layered).serial())?;
    let mut heads = Heads::new(rule);
    client
        .stream(&body_query(body)?, &mut |solution| {
            heads.add(&|variable| {
                solution
                    .lookup(variable)
                    .cloned()
                    .expect("a safe rule binds its head")
            });
            Ok(())
        })
        .await?;
    heads.finish()
}

/// A rule's head tuples, from its body's solutions one at a time. An aggregating head
/// groups the body's distinct solutions by the head's other terms; each aggregate gets its
/// variable's value in every solution of the group.
pub(crate) struct Heads<'r> {
    rule: &'r Rule,
    /// The variables of the body's positive atoms: what makes two solutions distinct.
    variables: Vec<&'r str>,
    tuples: Vec<FactTuple>,
    distinct: HashSet<Vec<Value>>,
    groups: BTreeMap<Vec<Value>, Vec<Vec<Value>>>,
}

impl<'r> Heads<'r> {
    pub(crate) fn new(rule: &'r Rule) -> Self {
        let variables: BTreeSet<&str> = rule.positive_atoms().flat_map(Atom::variables).collect();
        Self {
            rule,
            variables: variables.into_iter().collect(),
            tuples: Vec::new(),
            distinct: HashSet::new(),
            groups: BTreeMap::new(),
        }
    }

    /// Adds a solution: the value it binds `variable` to is `bound(variable)`.
    pub(crate) fn add(&mut self, bound: &dyn Fn(&str) -> Value) {
        if !self.rule.head.is_aggregate() {
            let tuple = self
                .rule
                .head
                .args
                .iter()
                .map(|term| match term {
                    HeadTerm::Term(Term::Var(variable)) => bound(variable),
                    HeadTerm::Term(term) => term.const_value().cloned().expect("checked in strata"),
                    HeadTerm::Aggregate { .. } => unreachable!("not an aggregate"),
                })
                .collect();
            self.tuples.push(tuple);
            return;
        }
        if !self
            .distinct
            .insert(self.variables.iter().map(|v| bound(v)).collect())
        {
            return;
        }
        let mut key = Vec::new();
        let mut values = Vec::new();
        for term in &self.rule.head.args {
            match term {
                HeadTerm::Term(Term::Var(variable)) => key.push(bound(variable)),
                HeadTerm::Term(term) => key.push(term.const_value().cloned().expect("checked")),
                HeadTerm::Aggregate { variable, .. } => values.push(bound(variable)),
            }
        }
        let group = self
            .groups
            .entry(key)
            .or_insert_with(|| vec![Vec::new(); values.len()]);
        for (slot, value) in group.iter_mut().zip(values) {
            slot.push(value);
        }
    }

    pub(crate) fn finish(self) -> Result<Vec<FactTuple>> {
        if !self.rule.head.is_aggregate() {
            return Ok(self.tuples);
        }
        let mut tuples = Vec::new();
        for (key, group) in self.groups {
            let mut key = key.into_iter();
            let mut aggregates = group.into_iter();
            let mut tuple = Vec::with_capacity(self.rule.head.args.len());
            for term in &self.rule.head.args {
                match term {
                    HeadTerm::Aggregate { aggregate, .. } => {
                        let values = aggregates.next().expect("one per aggregate");
                        tuple.push(fold(*aggregate, &self.rule.head.predicate, values)?);
                    }
                    HeadTerm::Term(_) => tuple.push(key.next().expect("one per term")),
                }
            }
            tuples.push(tuple);
        }
        Ok(tuples)
    }
}

/// An aggregate of a group's values, one per solution.
fn fold(aggregate: Aggregate, predicate: &str, values: Vec<Value>) -> Result<Value> {
    if aggregate == Aggregate::Count {
        let distinct: BTreeSet<Value> = values.into_iter().collect();
        return Ok(Value::integer(
            i64::try_from(distinct.len()).unwrap_or(i64::MAX),
        ));
    }
    let integers = values
        .into_iter()
        .map(|value| match value {
            Value::Integer(n) => Ok(n),
            Value::String(_) => Err(Error::InvalidProgram {
                message: format!(
                    "`{}` in a head of `{predicate}` reads integers",
                    aggregate.as_str()
                ),
            }),
        })
        .collect::<Result<Vec<i64>>>()?;
    let folded = match aggregate {
        Aggregate::Sum => integers.iter().sum(),
        Aggregate::Min => integers.iter().copied().min().unwrap_or(0),
        Aggregate::Max => integers.iter().copied().max().unwrap_or(0),
        Aggregate::Count => unreachable!("counted above"),
    };
    Ok(Value::integer(folded))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{InMemoryStorage, Layered, Substitution, parse_program};

    #[test]
    fn a_rounds_new_tuples_go_first_when_theyre_fewer_than_what_the_body_starts_with() -> Result<()>
    {
        let program = parse_program("reaches(A, C) :- edge(A, B), reaches(B, C).")?;
        let rules: Vec<&Rule> = program.rules.iter().collect();
        let stratum = ["reaches".to_owned()];
        let first = |body: &[Clause]| match &body[0] {
            Clause::Atom(atom) => atom.predicate.clone(),
            _ => String::new(),
        };
        let fewer = delta_bodies(&rules, &stratum, &|_, _| true);
        assert_eq!(first(&fewer[0].1), delta_name("reaches"));
        let more = delta_bodies(&rules, &stratum, &|_, _| false);
        assert_eq!(first(&more[0].1), "edge");
        Ok(())
    }

    #[test]
    fn a_planning_cache_plans_a_program_once_over_every_store() -> Result<()> {
        let program = parse_program(
            "reaches(A, B) :- edge(A, B).\nreaches(A, C) :- edge(A, B), reaches(B, C).",
        )?;
        let cache = crate::PlanningCache::unbounded();
        let environment = DatafoxEnvironment::builder()
            .with_planning_cache(cache.clone())
            .build();
        let first = evaluate_in(&environment, &program, &store(), None)?;
        let planned = cache.len()?;
        assert!(planned > 0);
        let other = InMemoryStorage::from_facts([(
            "edge".to_owned(),
            vec![vec![Value::integer(7), Value::integer(8)]],
        )]);
        let second = evaluate_in(&environment, &program, &other, None)?;
        assert_eq!(cache.len()?, planned, "nothing planned again");
        assert_eq!(
            first.len("reaches"),
            evaluate(&program, &store(), None)?.len("reaches")
        );
        assert_eq!(second.len("reaches"), 1);
        Ok(())
    }

    fn store() -> InMemoryStorage {
        let edge = |a: i64, b: i64| vec![Value::integer(a), Value::integer(b)];
        InMemoryStorage::from_facts([(
            "edge".to_owned(),
            vec![edge(1, 2), edge(2, 3), edge(3, 4), edge(4, 2), edge(5, 6)],
        )])
    }

    /// The answers to the program's queries, over `store` and what it derives, as text.
    /// The program's answers over `store`, which must be the same evaluated in memory and
    /// streamed from a [`Storage`].
    fn answers(source: &str, store: &InMemoryStorage) -> Result<Vec<String>> {
        let program = parse_program(source)?;
        let derived = evaluate(&program, store, None)?;
        let layered = Layered::new(store, &derived);
        let client = DatafoxClient::new(DatafoxConfig::new(&layered))?;
        let mut found = Vec::new();
        for query in &program.queries {
            for solution in client.eval(query)? {
                found.push(show(&solution));
            }
        }
        found.sort();
        let streamed = tokio::runtime::Runtime::new()
            .expect("a runtime")
            .block_on(streamed_answers(&program, store))?;
        assert_eq!(streamed, found, "streamed from a Storage");
        Ok(found)
    }

    async fn streamed_answers(program: &Program, store: &InMemoryStorage) -> Result<Vec<String>> {
        let derived = evaluate_streaming(program, store, None).await?;
        let layered = LayeredStorage::new(store, &derived);
        let client = DatafoxClient::new(DatafoxConfig::new(&layered))?;
        let mut found = Vec::new();
        for query in &program.queries {
            client
                .stream(query, &mut |solution| {
                    found.push(show(&solution));
                    Ok(())
                })
                .await?;
        }
        found.sort();
        Ok(found)
    }

    fn show(solution: &Substitution) -> String {
        let mut bindings: Vec<String> = solution
            .iter()
            .map(|(name, value)| match value {
                Value::String(text) => format!("{name}={text}"),
                Value::Integer(number) => format!("{name}={number}"),
            })
            .collect();
        bindings.sort();
        bindings.join(" ")
    }

    /// A store that hands out its facts as values only: what makes an evaluation read by
    /// value, rather than over numbers.
    struct ByValue(InMemoryStorage);

    impl FactStore for ByValue {
        type Scan<'store, 'pattern>
            = <InMemoryStorage as FactStore>::Scan<'store, 'pattern>
        where
            Self: 'store;

        fn scan<'store, 'pattern>(
            &'store self,
            predicate: &str,
            pattern: &'pattern [Option<Value>],
        ) -> Self::Scan<'store, 'pattern> {
            self.0.scan(predicate, pattern)
        }

        fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> crate::FactEstimate {
            self.0.estimate(predicate, pattern)
        }
    }

    /// Each relation's tuples, sorted as text: the same however a program was evaluated.
    fn relations(derived: &Derived, predicates: &[&str]) -> Vec<String> {
        let mut shown = Vec::new();
        for predicate in predicates {
            let mut tuples: Vec<String> = derived
                .tuples(predicate)
                .iter()
                .map(|tuple| format!("{predicate}{tuple:?}"))
                .collect();
            tuples.sort();
            shown.extend(tuples);
        }
        shown
    }

    /// `source`'s relations over `facts`: evaluated over numbers, by value and streamed,
    /// which must all agree.
    fn every_way(
        source: &str,
        facts: Vec<(&str, Vec<FactTuple>)>,
        predicates: &[&str],
    ) -> Result<Vec<String>> {
        let program = parse_program(source)?;
        let store = InMemoryStorage::from_facts(
            facts
                .into_iter()
                .map(|(predicate, tuples)| (predicate.to_owned(), tuples)),
        );
        let numbered = relations(&evaluate(&program, &store, None)?, predicates);
        let by_value = relations(
            &evaluate(&program, &ByValue(store.clone()), None)?,
            predicates,
        );
        assert_eq!(by_value, numbered, "by value");
        let streamed = tokio::runtime::Runtime::new()
            .expect("a runtime")
            .block_on(evaluate_streaming(&program, &store, None))?;
        assert_eq!(relations(&streamed, predicates), numbered, "streamed");
        Ok(numbered)
    }

    fn pair(a: i64, b: i64) -> FactTuple {
        vec![Value::integer(a), Value::integer(b)]
    }

    #[test]
    fn a_program_adds_its_facts_to_the_stores_of_the_same_relation() -> Result<()> {
        let found = every_way(
            "edge(1, 2). edge(2, 3).\n\
             path(X, Y) :- edge(X, Y).\n\
             path(X, Z) :- path(X, Y), edge(Y, Z).",
            vec![("edge", vec![pair(3, 4)])],
            &["edge", "path"],
        )?;
        let expected = [
            "edge[Integer(1), Integer(2)]",
            "edge[Integer(2), Integer(3)]",
            "edge[Integer(3), Integer(4)]",
        ];
        assert_eq!(&found[..3], expected);
        assert_eq!(found.len() - 3, 6, "every path over all three edges");
        Ok(())
    }

    #[test]
    fn a_relation_its_rules_derive_starts_with_the_stores_facts_of_it() -> Result<()> {
        // `path` is derived, and the store holds one already: the rules go on from it.
        let found = every_way(
            "path(X, Y) :- edge(X, Y).\n\
             path(X, Z) :- path(X, Y), edge(Y, Z).\n\
             far(X) :- path(X, 3).",
            vec![
                ("edge", vec![pair(1, 2), pair(2, 3)]),
                ("path", vec![pair(9, 1)]),
            ],
            &["path", "far"],
        )?;
        assert!(found.contains(&"path[Integer(9), Integer(1)]".to_owned()));
        assert!(found.contains(&"path[Integer(9), Integer(3)]".to_owned()));
        assert!(found.contains(&"far[Integer(9)]".to_owned()));
        assert_eq!(found.iter().filter(|t| t.starts_with("path")).count(), 6);
        Ok(())
    }

    #[test]
    fn a_stores_facts_of_another_arity_are_another_relation() -> Result<()> {
        let found = every_way(
            "edge(1, 2).\nreach(X) :- edge(X, _).",
            vec![("edge", vec![vec![Value::integer(7)], pair(3, 4)])],
            &["reach"],
        )?;
        assert_eq!(found, ["reach[Integer(1)]", "reach[Integer(3)]"]);
        Ok(())
    }

    #[test]
    fn recursion_reaches_a_fixpoint() -> Result<()> {
        let found = answers(
            "path(X, Y) :- edge(X, Y).\n\
             path(X, Z) :- path(X, Y), edge(Y, Z).\n\
             path(1, Y)",
            &store(),
        )?;
        assert_eq!(found, ["Y=2", "Y=3", "Y=4"]);
        Ok(())
    }

    #[test]
    fn facts_and_rules_come_before_the_queries() -> Result<()> {
        let program = parse_program(
            "% layers\nlayer(\"http\", 3).\nlayer(\"store\", 1).\n\
             above(A, B) :- layer(A, X), layer(B, Y), X > Y.\n\
             above(A, B); layer(A, 3)",
        )?;
        assert_eq!(program.facts.len(), 2);
        assert_eq!(program.rules.len(), 1);
        assert_eq!(program.queries.len(), 2);
        let found = answers(
            "layer(\"http\", 3). layer(\"store\", 1).\n\
             above(A, B) :- layer(A, X), layer(B, Y), X > Y.\n\
             above(A, B)",
            &store(),
        )?;
        assert_eq!(found, ["A=http B=store"]);
        Ok(())
    }

    #[test]
    fn a_query_alone_is_still_a_program() -> Result<()> {
        let program = parse_program("edge(X, Y), !edge(Y, X), X > 1; edge(5, Y)")?;
        assert!(program.facts.is_empty() && program.rules.is_empty());
        assert_eq!(program.queries.len(), 2);
        Ok(())
    }

    #[test]
    fn negation_reads_a_lower_stratum() -> Result<()> {
        let found = answers(
            "path(X, Y) :- edge(X, Y).\n\
             path(X, Z) :- path(X, Y), edge(Y, Z).\n\
             node(X) :- edge(X, _).\n\
             node(Y) :- edge(_, Y).\n\
             unreachable(Y) :- node(Y), !path(1, Y).\n\
             unreachable(Y)",
            &store(),
        )?;
        assert_eq!(found, ["Y=1", "Y=5", "Y=6"]);
        Ok(())
    }

    #[test]
    fn a_negation_in_a_cycle_is_an_error_that_names_it() {
        let program = parse_program("p(X) :- edge(X, _), !q(X).\nq(X) :- p(X).\np(X)").unwrap();
        let err = evaluate(&program, &store(), None).unwrap_err();
        assert!(
            matches!(&err, Error::NotStratifiable { predicate, depends_on } if predicate == "p" && depends_on == "q"),
            "{err}"
        );
    }

    #[test]
    fn a_head_variable_the_body_does_not_bind_is_unsafe() {
        let program = parse_program("p(X, Y) :- edge(X, _).\np(X, Y)").unwrap();
        assert!(matches!(
            evaluate(&program, &store(), None),
            Err(Error::UnsafeRule { variable, .. }) if variable == "Y"
        ));
        let negated = parse_program("p(X) :- edge(X, _), !edge(Z, X).\np(X)").unwrap();
        assert!(matches!(
            evaluate(&negated, &store(), None),
            Err(Error::UnsafeRule { variable, .. }) if variable == "Z"
        ));
    }

    #[test]
    fn a_relation_used_with_two_arities_is_an_error() {
        let program = parse_program("p(X) :- edge(X, _).\np(X, Y)").unwrap();
        assert!(matches!(program.strata(), Err(Error::ArityMismatch { .. })));
    }

    #[test]
    fn aggregates_group_by_the_other_terms() -> Result<()> {
        let found = answers(
            "out(X, count(Y)) :- edge(X, Y).\n\
             per_edge(sum(Y)) :- edge(X, Y).\n\
             per_target(sum(Y)) :- edge(_, Y).\n\
             low(min(Y)) :- edge(_, Y).\n\
             high(max(Y)) :- edge(_, Y).\n\
             out(X, N), N > 0; per_edge(E); per_target(T); low(L); high(H)",
            &store(),
        )?;
        // An aggregate reads the body's distinct solutions, over its named variables: each
        // edge is a solution of `edge(X, Y)` (2 + 3 + 4 + 2 + 6), but `edge(_, Y)` has one
        // solution per target (2 + 3 + 4 + 6).
        assert_eq!(
            found,
            [
                "E=17", "H=6", "L=2", "N=1 X=1", "N=1 X=2", "N=1 X=3", "N=1 X=4", "N=1 X=5", "T=15"
            ]
        );
        Ok(())
    }

    #[test]
    fn a_count_counts_distinct_values_and_a_sum_adds_distinct_solutions() -> Result<()> {
        // 1 reaches 4 two ways, through 2 and through 3; 2 and 3 both go on to 5.
        let store = InMemoryStorage::from_facts([(
            "edge".to_owned(),
            [(1, 2), (1, 3), (2, 4), (3, 4), (4, 5)]
                .into_iter()
                .map(|(from, to)| vec![Value::integer(from), Value::integer(to)])
                .collect(),
        )]);
        let found = answers(
            "two(X, count(Z)) :- edge(X, Y), edge(Y, Z).\n\
             via(X, Z, count(Y), sum(Y), min(Y), max(Y)) :- edge(X, Y), edge(Y, Z).\n\
             far(sum(Z)) :- edge(_, Y), edge(Y, Z).\n\
             tagged(hop, X, count(Y)) :- edge(X, Y).\n\
             two(X, N); via(X, Z, C, S, L, H); far(F); tagged(T, X, M)",
            &store,
        )?;
        assert_eq!(
            found,
            [
                // `far` adds 4 + 4 + 5: the solutions of `Y, Z` are distinct, not its `Z`s.
                "C=1 H=4 L=4 S=4 X=2 Z=5",
                "C=1 H=4 L=4 S=4 X=3 Z=5",
                "C=2 H=3 L=2 S=5 X=1 Z=4",
                "F=13",
                "M=1 T=hop X=2",
                "M=1 T=hop X=3",
                "M=1 T=hop X=4",
                "M=2 T=hop X=1",
                // Two paths from 1 reach one `Z`.
                "N=1 X=1",
                "N=1 X=2",
                "N=1 X=3",
            ]
        );
        Ok(())
    }

    #[test]
    fn a_sum_of_a_string_is_an_error() {
        let store =
            InMemoryStorage::from_facts([("name".to_owned(), vec![vec![Value::string("a")]])]);
        let program = parse_program("total(sum(N)) :- name(N).\ntotal(T)").unwrap();
        let failed = evaluate(&program, &store, None);
        assert!(
            matches!(&failed, Err(Error::InvalidProgram { message }) if message.contains("reads integers")),
            "{failed:?}"
        );
    }

    #[test]
    fn an_aggregate_over_its_own_relation_is_not_stratifiable() {
        let program = parse_program("p(X, count(Y)) :- edge(X, Y), p(Y, _).\np(X, N)").unwrap();
        assert!(matches!(
            program.strata(),
            Err(Error::NotStratifiable { .. })
        ));
    }

    #[test]
    fn only_what_is_wanted_is_evaluated() -> Result<()> {
        let program = parse_program(
            "path(X, Y) :- edge(X, Y).\n\
             path(X, Z) :- path(X, Y), edge(Y, Z).\n\
             out(X, count(Y)) :- edge(X, Y).",
        )?;
        let derived = evaluate(&program, &store(), Some(&["out"]))?;
        assert!(derived.defines("out"));
        assert!(!derived.defines("path"));
        Ok(())
    }

    #[test]
    fn programs_layer() -> Result<()> {
        let base = store();
        let lib =
            parse_program("path(X, Y) :- edge(X, Y).\npath(X, Z) :- path(X, Y), edge(Y, Z).")?;
        let lib_derived = evaluate(&lib, &base, None)?;
        let over = Layered::new(&base, &lib_derived);
        let rule = parse_program("cyclic(X) :- path(X, X).\ncyclic(X)")?;
        let derived = evaluate(&rule, &over, None)?;
        let top = Layered::new(&over, &derived);
        let client = DatafoxClient::new(DatafoxConfig::new(&top))?;
        let mut found: Vec<String> = client.eval(&rule.queries[0])?.map(|s| show(&s)).collect();
        found.sort();
        assert_eq!(found, ["X=2", "X=3", "X=4"]);
        Ok(())
    }
}
