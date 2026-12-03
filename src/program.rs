//! Programs: facts and rules evaluated over a store's facts to a fixpoint, then queries.
//!
//! A program's relations are the least fixpoint of its rules over its facts and the
//! store's. Rules may be recursive; a rule may negate, or aggregate over, only relations
//! that don't depend on it (stratification). Evaluation is semi-naive: each round, a rule
//! is evaluated once per recursive atom in its body, that atom reading only the tuples the
//! previous round added.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use async_trait::async_trait;

use crate::numbers::{Dictionary, Numbering};
use crate::relation::{Relation, RelationScan, Relations};
use crate::table::{Rows, Stored};
use crate::{
    Atom, Clause, DatafoxClient, DatafoxConfig, DatafoxEnvironment, Error, FactEstimate,
    FactRequest, FactRequestMode, FactStore, FactTuple, NumberedFacts, Query, Result, Storage,
    TaggedTupleStream, Term, TupleStream, Value, finished_stream,
};

/// A program: facts, rules, and the queries to answer over them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Program {
    /// Ground atoms.
    pub facts: Vec<Atom>,
    pub rules: Vec<Rule>,
    pub queries: Vec<Query>,
}

/// `head :- body.`
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rule {
    pub head: Head,
    pub body: Vec<Clause>,
}

/// A rule's head: an atom whose terms may aggregate a body variable.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Head {
    pub predicate: String,
    pub args: Vec<HeadTerm>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeadTerm {
    Term(Term),
    /// `count(X)`: over the body's distinct solutions (its named variables' bindings; `_`
    /// isn't one), grouped by the head's other terms.
    Aggregate {
        aggregate: Aggregate,
        variable: String,
    },
}

/// What an aggregate computes over a group's distinct solutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Aggregate {
    /// How many distinct values the variable takes.
    Count,
    /// The sum of the variable's integer values, one per solution.
    Sum,
    Min,
    Max,
}

impl Aggregate {
    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "count" => Some(Self::Count),
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
        }
    }
}

impl Head {
    /// The head as a fact: every term a constant.
    pub(crate) fn into_fact(self) -> std::result::Result<Atom, String> {
        let mut args = Vec::with_capacity(self.args.len());
        for term in self.args {
            match term {
                HeadTerm::Term(term @ Term::Const(_)) => args.push(term),
                _ => return Err(format!("a fact of `{}` must be ground", self.predicate)),
            }
        }
        Atom::new(self.predicate, args).map_err(|err| err.to_string())
    }

    fn is_aggregate(&self) -> bool {
        self.args
            .iter()
            .any(|term| matches!(term, HeadTerm::Aggregate { .. }))
    }
}

impl Rule {
    pub(crate) fn positive_atoms(&self) -> impl Iterator<Item = &Atom> {
        self.body.iter().filter_map(|clause| match clause {
            Clause::Atom(atom) => Some(atom),
            _ => None,
        })
    }

    /// Every predicate the body reads, and whether through a negation.
    fn dependencies(&self) -> impl Iterator<Item = (&str, bool)> {
        self.body.iter().filter_map(|clause| match clause {
            Clause::Atom(atom) => Some((atom.predicate.as_str(), false)),
            Clause::Negated(atom) => Some((atom.predicate.as_str(), true)),
            Clause::Builtin { .. } => None,
        })
    }
}

impl Program {
    /// Every predicate the program defines, by its facts or its rules' heads.
    pub fn defined(&self) -> BTreeSet<&str> {
        self.facts
            .iter()
            .map(|fact| fact.predicate.as_str())
            .chain(self.rules.iter().map(|rule| rule.head.predicate.as_str()))
            .collect()
    }

    /// Every predicate the program's rules and queries read, defined by it or not.
    pub fn used(&self) -> BTreeSet<String> {
        let rules = self
            .rules
            .iter()
            .flat_map(Rule::dependencies)
            .map(|(p, _)| p.to_owned());
        let queries =
            self.queries
                .iter()
                .flat_map(Query::clauses)
                .filter_map(|clause| match clause {
                    Clause::Atom(atom) | Clause::Negated(atom) => Some(atom.predicate),
                    Clause::Builtin { .. } => None,
                });
        rules.chain(queries).collect()
    }

    /// Adds `other`'s facts, rules and queries to this program's.
    pub fn extend(&mut self, other: Self) {
        self.facts.extend(other.facts);
        self.rules.extend(other.rules);
        self.queries.extend(other.queries);
    }

    /// The arity of each relation the program defines or reads, as it first uses it.
    ///
    /// # Errors
    /// If a relation is used with two arities.
    pub fn arities(&self) -> Result<BTreeMap<String, usize>> {
        let mut arities = BTreeMap::new();
        let mut note = |predicate: &str, arity: usize| -> Result<()> {
            match arities.get(predicate) {
                Some(&expected) if expected != arity => Err(Error::ArityMismatch {
                    predicate: predicate.to_owned(),
                    expected,
                    found: arity,
                }),
                Some(_) => Ok(()),
                None => {
                    arities.insert(predicate.to_owned(), arity);
                    Ok(())
                }
            }
        };
        for fact in &self.facts {
            note(&fact.predicate, fact.args.len())?;
        }
        for rule in &self.rules {
            note(&rule.head.predicate, rule.head.args.len())?;
        }
        let bodies = self.rules.iter().flat_map(|rule| rule.body.iter());
        let queries: Vec<Clause> = self.queries.iter().flat_map(Query::clauses).collect();
        for clause in bodies.chain(queries.iter()) {
            if let Clause::Atom(atom) | Clause::Negated(atom) = clause {
                note(&atom.predicate, atom.args.len())?;
            }
        }
        Ok(arities)
    }

    /// Checks that every rule is safe and the program stratifies, and returns its strata:
    /// groups of mutually recursive predicates, each after every group it depends on.
    ///
    /// # Errors
    /// If a head or negated variable isn't bound by a positive atom, a head isn't a
    /// variable, a constant or an aggregate, a predicate is defined both by an aggregate
    /// rule and otherwise, or a predicate depends on itself through a negation or an
    /// aggregate.
    pub fn strata(&self) -> Result<Vec<Vec<String>>> {
        self.arities()?;
        for rule in &self.rules {
            check_safe(rule)?;
        }
        let mut aggregated = HashSet::new();
        let mut plain = HashSet::new();
        for rule in &self.rules {
            if rule.head.is_aggregate() {
                aggregated.insert(rule.head.predicate.as_str());
            } else {
                plain.insert(rule.head.predicate.as_str());
            }
        }
        for fact in &self.facts {
            plain.insert(fact.predicate.as_str());
        }
        if let Some(both) = aggregated.intersection(&plain).next() {
            return Err(Error::InvalidProgram {
                message: format!(
                    "`{both}` is defined both by a rule that aggregates and by other rules or facts"
                ),
            });
        }

        let defined = self.defined();
        let names: Vec<&str> = defined.iter().copied().collect();
        let index: HashMap<&str, usize> = names.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        // Edges from a head to what its body reads, among defined predicates; `true` when
        // the dependency can't be in the head's own stratum.
        let mut edges: Vec<Vec<(usize, bool)>> = vec![Vec::new(); names.len()];
        for rule in &self.rules {
            let head = index[rule.head.predicate.as_str()];
            let aggregate = rule.head.is_aggregate();
            for (predicate, negated) in rule.dependencies() {
                if let Some(&to) = index.get(predicate) {
                    edges[head].push((to, negated || aggregate));
                }
            }
        }
        let components = tarjan(&edges);
        let mut component_of = vec![0; names.len()];
        for (c, members) in components.iter().enumerate() {
            for &member in members {
                component_of[member] = c;
            }
        }
        for (from, targets) in edges.iter().enumerate() {
            for &(to, strict) in targets {
                if strict && component_of[from] == component_of[to] {
                    return Err(Error::NotStratifiable {
                        predicate: names[from].to_owned(),
                        depends_on: names[to].to_owned(),
                    });
                }
            }
        }
        // Tarjan returns components with every dependency before its dependents.
        Ok(components
            .into_iter()
            .map(|members| members.into_iter().map(|m| names[m].to_owned()).collect())
            .collect())
    }

    /// The predicates `wanted` depend on, themselves included, through the program's rules.
    pub fn needed<'a>(&self, wanted: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
        let mut needed = BTreeSet::new();
        let mut stack: Vec<String> = wanted.into_iter().map(str::to_owned).collect();
        while let Some(predicate) = stack.pop() {
            if !needed.insert(predicate.clone()) {
                continue;
            }
            for rule in self
                .rules
                .iter()
                .filter(|rule| rule.head.predicate == predicate)
            {
                stack.extend(rule.dependencies().map(|(p, _)| p.to_owned()));
            }
        }
        needed
    }
}

fn check_safe(rule: &Rule) -> Result<()> {
    let bound: HashSet<&str> = rule.positive_atoms().flat_map(Atom::variables).collect();
    let unsafe_variable = |variable: &str| Error::UnsafeRule {
        predicate: rule.head.predicate.clone(),
        variable: variable.to_owned(),
    };
    for term in &rule.head.args {
        match term {
            HeadTerm::Term(Term::Var(variable)) | HeadTerm::Aggregate { variable, .. } => {
                if !bound.contains(variable.as_str()) {
                    return Err(unsafe_variable(variable));
                }
            }
            HeadTerm::Term(Term::Const(_)) => {}
            HeadTerm::Term(other) => {
                return Err(Error::InvalidProgram {
                    message: format!(
                        "a head of `{}` has `{other}`: a head's terms are variables, constants or aggregates",
                        rule.head.predicate
                    ),
                });
            }
        }
    }
    for clause in &rule.body {
        if let Clause::Negated(atom) = clause
            && let Some(variable) = atom.variables().into_iter().find(|v| !bound.contains(v))
        {
            return Err(unsafe_variable(variable));
        }
    }
    Ok(())
}

/// Strongly connected components, each after every component it has an edge to.
fn tarjan(edges: &[Vec<(usize, bool)>]) -> Vec<Vec<usize>> {
    struct State<'a> {
        edges: &'a [Vec<(usize, bool)>],
        index: Vec<Option<usize>>,
        low: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        next: usize,
        components: Vec<Vec<usize>>,
    }
    fn visit(state: &mut State<'_>, node: usize) {
        state.index[node] = Some(state.next);
        state.low[node] = state.next;
        state.next += 1;
        state.stack.push(node);
        state.on_stack[node] = true;
        for &(to, _) in &state.edges[node] {
            match state.index[to] {
                None => {
                    visit(state, to);
                    state.low[node] = state.low[node].min(state.low[to]);
                }
                Some(index) if state.on_stack[to] => {
                    state.low[node] = state.low[node].min(index);
                }
                Some(_) => {}
            }
        }
        if Some(state.low[node]) == state.index[node] {
            let mut component = Vec::new();
            loop {
                let member = state.stack.pop().expect("on the stack");
                state.on_stack[member] = false;
                component.push(member);
                if member == node {
                    break;
                }
            }
            component.sort_unstable();
            state.components.push(component);
        }
    }
    let mut state = State {
        edges,
        index: vec![None; edges.len()],
        low: vec![0; edges.len()],
        on_stack: vec![false; edges.len()],
        stack: Vec::new(),
        next: 0,
        components: Vec::new(),
    };
    for node in 0..edges.len() {
        if state.index[node].is_none() {
            visit(&mut state, node);
        }
    }
    state.components
}

/// The relations a program derived, over the store it was evaluated on.
#[derive(Debug, Default)]
pub struct Derived {
    relations: Relations,
    /// The tuples the last round added, under their delta names, while a stratum is
    /// evaluated.
    delta: Relations,
    /// What an evaluation over numbers derived, if one did: its relations, where
    /// `relations` has none.
    numbers: Option<Box<DerivedNumbers>>,
}

/// What an evaluation over numbers derived: each relation's rows of numbers, decoded into
/// tuples of values the first time something reads them as tuples.
pub(crate) struct DerivedNumbers {
    dictionary: Arc<Dictionary>,
    numbers: FxHashMap<String, usize>,
    tables: Vec<Arc<Stored>>,
    decoded: Vec<OnceLock<Relation>>,
    bound: u32,
}

impl DerivedNumbers {
    /// The relations `rows`, numbered by `numbering`, each named by `names`.
    pub(crate) fn new(
        numbering: Numbering,
        names: impl IntoIterator<Item = (String, usize)>,
        rows: Vec<Rows>,
        bound: u32,
    ) -> Self {
        let dictionary = numbering.into_dictionary();
        let tables: Vec<Arc<Stored>> = rows
            .into_iter()
            .map(|rows| Arc::new(Stored::new(rows)))
            .collect();
        let decoded = tables.iter().map(|_| OnceLock::new()).collect();
        Self {
            dictionary,
            numbers: names.into_iter().collect(),
            tables,
            decoded,
            bound,
        }
    }

    fn number(&self, predicate: &str) -> Option<usize> {
        self.numbers.get(predicate).copied()
    }

    /// Layers these derived relations over `base`, sharing `Arc<Stored>` relations and the
    /// dictionary chain without copying rows or decoding values. Returns `None` if `self`
    /// was not derived from `base`'s dictionary.
    fn layer_over(&self, base: &NumberedFacts) -> Option<NumberedFacts> {
        if !self.dictionary.extends(base.dictionary()) {
            return None;
        }
        let mut relations = base.relations().clone();
        for (predicate, &number) in &self.numbers {
            let stored = &self.tables[number];
            if stored.rows().is_empty() {
                relations.remove(predicate);
            } else {
                relations.insert(predicate.clone(), vec![Arc::clone(stored)]);
            }
        }
        Some(NumberedFacts::from_parts(
            Arc::clone(&self.dictionary),
            relations,
            base.bound().max(self.bound),
        ))
    }

    /// The relation numbered `number`, as tuples of values.
    fn relation(&self, number: usize) -> &Relation {
        self.decoded[number].get_or_init(|| {
            let rows = self.tables[number].rows();
            let tuples = rows
                .each(0..rows.len())
                .map(|row| {
                    row.iter()
                        .map(|&number| self.dictionary.decode(number).into_owned())
                        .collect()
                })
                .collect();
            Relation::read_only(rows.arity(), tuples)
        })
    }
}

impl std::fmt::Debug for DerivedNumbers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let sizes: BTreeMap<&str, usize> = self
            .numbers
            .iter()
            .map(|(predicate, &number)| (predicate.as_str(), self.tables[number].rows().len()))
            .collect();
        f.debug_struct("DerivedNumbers")
            .field("relations", &sizes)
            .finish_non_exhaustive()
    }
}

/// The name a recursive atom reads the last round's tuples under.
fn delta_name(predicate: &str) -> String {
    format!("\u{0}delta\u{0}{predicate}")
}

impl Derived {
    /// What a compiled program derives: `relations` relations, empty, numbered as it
    /// numbers them, each defined once it's [`Derived::name`]d.
    pub(crate) fn numbered(relations: usize) -> Self {
        Self {
            relations: Relations::numbered(relations),
            delta: Relations::default(),
            numbers: None,
        }
    }

    /// What an evaluation over numbers derived.
    pub(crate) fn of_numbers(numbers: DerivedNumbers) -> Self {
        Self {
            numbers: Some(Box::new(numbers)),
            ..Self::default()
        }
    }

    /// Defines `predicate` as the relation numbered `number`.
    pub(crate) fn name(&mut self, number: usize, predicate: &str) {
        self.relations.name(number, predicate);
    }

    pub(crate) fn relations(&self) -> &Relations {
        &self.relations
    }

    pub(crate) fn relation(&self, number: usize) -> &Relation {
        self.relations.by_number(number)
    }

    pub(crate) fn relation_mut(&mut self, number: usize) -> &mut Relation {
        self.relations.by_number_mut(number)
    }

    /// Whether the program defines `predicate`.
    pub fn defines(&self, predicate: &str) -> bool {
        match &self.numbers {
            Some(numbers) => numbers.number(predicate).is_some(),
            None => self.relations.number(predicate).is_some(),
        }
    }

    /// The tuples of `predicate`, if the program defines it.
    pub fn tuples(&self, predicate: &str) -> &[FactTuple] {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(&[], |number| numbers.relation(number).tuples()),
            None => self.relations.get(predicate).map_or(&[], Relation::tuples),
        }
    }

    /// How many tuples `predicate` has.
    pub fn len(&self, predicate: &str) -> usize {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(0, |number| numbers.tables[number].rows().len()),
            None => self.tuples(predicate).len(),
        }
    }

    /// The tuples of `predicate` that match `pattern`.
    fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> RelationScan<'store, 'pattern> {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(RelationScan::Empty, |number| {
                    numbers.relation(number).scan(pattern)
                }),
            None => self.relations.scan(predicate, pattern),
        }
    }

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        match &self.numbers {
            Some(numbers) => numbers
                .number(predicate)
                .map_or(FactEstimate::exact(0), |number| {
                    numbers.relation(number).estimate(pattern)
                }),
            None => self.relations.estimate(predicate, pattern),
        }
    }

    fn define(&mut self, predicate: &str) {
        self.relations.define(predicate);
    }

    /// Defines the relations of `stratum`, with the program's facts of them.
    fn start(&mut self, program: &Program, stratum: &[String]) {
        for predicate in stratum {
            self.define(predicate);
        }
        for fact in program
            .facts
            .iter()
            .filter(|f| stratum.contains(&f.predicate))
        {
            let tuple = fact
                .args
                .iter()
                .filter_map(Term::const_value)
                .cloned()
                .collect();
            self.insert(&fact.predicate, tuple);
        }
    }

    /// Adds `tuple` to `predicate`; returns whether it's new.
    fn insert(&mut self, predicate: &str, tuple: FactTuple) -> bool {
        self.relations.entry(predicate).insert(tuple)
    }
}

/// A store of derived relations over another store: a predicate the program defines is
/// read from what it derived, any other from the store below.
pub struct Layered<'a, S: FactStore + ?Sized> {
    below: &'a S,
    derived: &'a Derived,
    numbered: OnceLock<Option<NumberedFacts>>,
}

impl<'a, S: FactStore + ?Sized> Layered<'a, S> {
    pub fn new(below: &'a S, derived: &'a Derived) -> Self {
        Self {
            below,
            derived,
            numbered: OnceLock::new(),
        }
    }
}

/// A scan of a layered store: from what was derived, or from the store below.
pub enum LayeredScan<'store, 'pattern, B> {
    Derived(RelationScan<'store, 'pattern>),
    Below(B),
}

impl<'store, B: Iterator<Item = &'store FactTuple>> Iterator for LayeredScan<'store, '_, B> {
    type Item = &'store FactTuple;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Derived(scan) => scan.next(),
            Self::Below(scan) => scan.next(),
        }
    }
}

impl<S: FactStore + ?Sized> FactStore for Layered<'_, S> {
    type Scan<'store, 'pattern>
        = LayeredScan<'store, 'pattern, S::Scan<'store, 'pattern>>
    where
        Self: 'store;

    fn scan<'store, 'pattern>(
        &'store self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> Self::Scan<'store, 'pattern> {
        if predicate.starts_with('\u{0}') {
            LayeredScan::Derived(self.derived.delta.scan(predicate, pattern))
        } else if self.derived.defines(predicate) {
            LayeredScan::Derived(self.derived.scan(predicate, pattern))
        } else {
            LayeredScan::Below(self.below.scan(predicate, pattern))
        }
    }

    fn numbered(&self) -> Option<&NumberedFacts> {
        self.numbered
            .get_or_init(|| {
                let base = self.below.numbered()?;
                let derived = self.derived.numbers.as_deref()?;
                derived.layer_over(base)
            })
            .as_ref()
    }

    fn estimate(&self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        if predicate.starts_with('\u{0}') {
            self.derived.delta.estimate(predicate, pattern)
        } else if self.derived.defines(predicate) {
            self.derived.estimate(predicate, pattern)
        } else {
            self.below.estimate(predicate, pattern)
        }
    }
}

/// [`Layered`], as a [`Storage`]: what was derived from memory, the rest asked of the
/// storage below.
pub struct LayeredStorage<'a, S: Storage + ?Sized> {
    below: &'a S,
    derived: &'a Derived,
}

impl<'a, S: Storage + ?Sized> LayeredStorage<'a, S> {
    pub fn new(below: &'a S, derived: &'a Derived) -> Self {
        Self { below, derived }
    }

    /// The relations in memory that hold `predicate`, if they do.
    fn in_memory(&self, predicate: &str) -> Option<InMemory<'_>> {
        if predicate.starts_with('\u{0}') {
            Some(InMemory::Delta(&self.derived.delta))
        } else if self.derived.defines(predicate) {
            Some(InMemory::Derived(self.derived))
        } else {
            None
        }
    }
}

/// Where a layered storage's relations in memory are.
#[derive(Clone, Copy)]
enum InMemory<'a> {
    /// A round's new tuples, under their delta names.
    Delta(&'a Relations),
    Derived(&'a Derived),
}

impl<'a> InMemory<'a> {
    fn scan<'pattern>(
        self,
        predicate: &str,
        pattern: &'pattern [Option<Value>],
    ) -> RelationScan<'a, 'pattern> {
        match self {
            Self::Delta(relations) => relations.scan(predicate, pattern),
            Self::Derived(derived) => derived.scan(predicate, pattern),
        }
    }

    fn estimate(self, predicate: &str, pattern: &[Option<Value>]) -> FactEstimate {
        match self {
            Self::Delta(relations) => relations.estimate(predicate, pattern),
            Self::Derived(derived) => derived.estimate(predicate, pattern),
        }
    }
}

/// The tuples of `relations` a request asks for.
fn answer(relations: InMemory<'_>, request: &FactRequest) -> Vec<FactTuple> {
    let pattern = request.pattern_options();
    let limit = match request.mode {
        FactRequestMode::Tuples => request.hints.limit,
        FactRequestMode::Exists => Some(request.hints.limit.unwrap_or(1)),
    };
    relations
        .scan(&request.predicate, &pattern)
        .take(limit.unwrap_or(usize::MAX))
        .cloned()
        .collect()
}

#[async_trait]
impl<S: Storage + ?Sized> Storage for LayeredStorage<'_, S> {
    fn estimate_matches(&self, predicate: &str, pattern: &[Option<Value>]) -> Option<FactEstimate> {
        match self.in_memory(predicate) {
            Some(relations) => Some(relations.estimate(predicate, pattern)),
            None => self.below.estimate_matches(predicate, pattern),
        }
    }

    async fn get_facts(&self, request: FactRequest) -> Result<TupleStream> {
        match self.in_memory(&request.predicate) {
            Some(relations) => Ok(finished_stream(
                answer(relations, &request).into_iter().map(Ok).collect(),
            )),
            None => self.below.get_facts(request).await,
        }
    }

    async fn get_facts_many(&self, requests: Vec<FactRequest>) -> Result<TaggedTupleStream> {
        let mut found = Vec::new();
        let mut below = Vec::new();
        for (index, request) in requests.into_iter().enumerate() {
            match self.in_memory(&request.predicate) {
                Some(relations) => found.extend(
                    answer(relations, &request)
                        .into_iter()
                        .map(|tuple| Ok((index, tuple))),
                ),
                None => below.push((index, request)),
            }
        }
        if below.is_empty() {
            return Ok(finished_stream(found));
        }
        let (indexes, requests): (Vec<usize>, Vec<FactRequest>) = below.into_iter().unzip();
        let mut streamed = self.below.get_facts_many(requests).await?;
        if found.is_empty() && indexes.iter().enumerate().all(|(at, index)| at == *index) {
            return Ok(streamed);
        }
        // Some of the batch came from memory: the rest is renumbered as it streams.
        let (tx, rx) = tokio::sync::mpsc::channel(found.len().max(64));
        tokio::spawn(async move {
            for item in found {
                if tx.send(item).await.is_err() {
                    return;
                }
            }
            while let Some(item) = streamed.recv().await {
                let item = item.map(|(at, tuple)| (indexes[at], tuple));
                if tx.send(item).await.is_err() {
                    return;
                }
            }
        });
        Ok(rx)
    }
}

/// Evaluates the relations `wanted` need (every one the program defines, if `None`) over
/// `store`, to a fixpoint.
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
    environment.compiled(program)?.evaluate(
        program,
        store,
        wanted,
        #[cfg(feature = "gpu")]
        environment.gpu(),
    )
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

pub(crate) fn body_query(body: &[Clause]) -> Result<Query> {
    match body {
        [Clause::Atom(atom)] => Ok(Query::single(atom.clone())),
        _ => Query::multi(body.to_vec()),
    }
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
    use crate::{InMemoryStorage, Substitution, parse_program};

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
