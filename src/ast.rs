use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::Term;
use crate::error::{Error, Result};

/// A predicate applied to a list of terms.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Atom {
    pub predicate: String,
    pub args: Vec<Term>,
}

impl Atom {
    pub fn new(predicate: impl Into<String>, args: Vec<Term>) -> Result<Self> {
        let predicate = predicate.into();
        if predicate.is_empty() {
            return Err(Error::EmptyPredicate);
        }
        Ok(Self { predicate, args })
    }

    pub fn is_ground(&self) -> bool {
        self.args.iter().all(Term::is_const)
    }

    pub fn variables(&self) -> Vec<&str> {
        self.args
            .iter()
            .flat_map(Term::variables)
            .collect::<Vec<_>>()
    }
}

impl std::fmt::Display for Atom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let args = self
            .args
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "{}({args})", self.predicate)
    }
}

/// One clause in a query body.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Clause {
    Atom(Atom),
    Negated(Atom),
    Builtin { name: String, args: Vec<Term> },
}

impl Clause {
    pub fn atom(atom: Atom) -> Self {
        Self::Atom(atom)
    }

    pub fn negated(atom: Atom) -> Self {
        Self::Negated(atom)
    }

    pub fn builtin(name: impl Into<String>, args: Vec<Term>) -> Self {
        Self::Builtin {
            name: name.into(),
            args,
        }
    }

    pub fn variables(&self) -> Vec<&str> {
        match self {
            Self::Atom(atom) | Self::Negated(atom) => atom.variables(),
            Self::Builtin { args, .. } => args.iter().flat_map(Term::variables).collect(),
        }
    }
}

/// A read-only Datalog query.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Query {
    Single(Atom),
    Multi(Vec<Clause>),
}

impl Query {
    pub fn single(atom: Atom) -> Self {
        Self::Single(atom)
    }

    pub fn multi(clauses: Vec<Clause>) -> Result<Self> {
        if clauses.is_empty() {
            return Err(Error::EmptyQuery);
        }
        Ok(Self::Multi(clauses))
    }

    pub fn clauses(&self) -> Vec<Clause> {
        match self {
            Self::Single(atom) => vec![Clause::Atom(atom.clone())],
            Self::Multi(clauses) => clauses.clone(),
        }
    }
}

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

    pub(crate) fn is_aggregate(&self) -> bool {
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

/// `body` as a query: one atom, or several clauses.
pub(crate) fn body_query(body: &[Clause]) -> Result<Query> {
    match body {
        [Clause::Atom(atom)] => Ok(Query::single(atom.clone())),
        _ => Query::multi(body.to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use crate::{Atom, Clause, Query, Result, Term, Value};

    #[test]
    fn atom_requires_a_non_empty_predicate() {
        assert!(Atom::new("", vec![]).is_err());
    }

    #[test]
    fn atom_formats_like_datalog() -> Result<()> {
        let atom = Atom::new(
            "spotify:displayName",
            vec![
                Term::variable("Album")?,
                Term::constant(Value::string("2112")),
            ],
        )?;

        assert_eq!(atom.to_string(), "spotify:displayName(Album, \"2112\")");
        Ok(())
    }

    #[test]
    fn atom_reports_when_it_is_ground() -> Result<()> {
        let ground = Atom::new(
            "edge",
            vec![
                Term::constant(Value::integer(1)),
                Term::constant(Value::integer(2)),
            ],
        )?;
        let non_ground = Atom::new("edge", vec![Term::variable("X")?, Term::wildcard()])?;

        assert!(ground.is_ground());
        assert!(!non_ground.is_ground());
        Ok(())
    }

    #[test]
    fn query_multi_requires_at_least_one_clause() {
        assert!(Query::multi(vec![]).is_err());
    }

    #[test]
    fn query_clauses_expose_single_and_multi_shapes() -> Result<()> {
        let atom = Atom::new("person", vec![Term::variable("X")?])?;
        let single = Query::single(atom.clone());
        let multi = Query::multi(vec![Clause::atom(atom.clone())])?;

        assert_eq!(single.clauses(), vec![Clause::atom(atom.clone())]);
        assert_eq!(multi.clauses(), vec![Clause::atom(atom)]);
        Ok(())
    }

    #[test]
    fn clause_collects_variables() -> Result<()> {
        let clause = Clause::builtin(
            "=",
            vec![Term::variable("X")?, Term::constant(Value::integer(42))],
        );

        assert_eq!(clause.variables(), vec!["X"]);
        Ok(())
    }
}
