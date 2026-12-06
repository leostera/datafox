//! Bodies compiled to steps over numbered slots, and run depth first.
//!
//! A body's variables are numbered once, when it's compiled. Each evaluation orders its
//! clauses by what the store holds, then runs the steps of that order over one frame of
//! slots: a slot is a reference to a value the store, the derived relations, the prelude
//! or the plan holds, so a solution is found without allocating, and an answer copies only
//! the values it keeps.
//!
//! Ordering:
//! - a builtin or a negated atom runs as soon as its variables are bound;
//! - a body starts from the positive atom the store estimates smallest;
//! - then the next is an atom that joins what's bound (one with a bound variable, or none
//!   unbound), with the most columns bound (by a variable or an expression of them), then
//!   the most constants, then the one estimated smallest, then the one written first.
//!   Joining comes first, as a small atom that doesn't join multiplies everything after it.
//!
//! Two rewrites:
//! - **Equality as a key.** `(Above + 1) = Line`, where `Line` is first bound by the atom
//!   going next, makes the expression a column that atom is looked up by, rather than a
//!   filter after it.
//! - **Semi-join.** A positive atom whose bindings no later step and no answer reads stops
//!   at its first match: the answers it gives are the same, each found once.

use std::borrow::Cow;
use std::hash::{BuildHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use rustc_hash::FxBuildHasher;

use crate::builtins::Known;
use crate::plan::{ExecutablePlan, PlannedClause, PlannedTerm};
use crate::relation::{Columns, KEYED_COLUMNS, Relations};
use crate::{
    BinaryOperator, BinaryRelation, Error, FactStore, InMemoryStorage, OperatorOutcome, Prelude,
    Result, Value,
};

/// Where an atom's tuples are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Source {
    /// The store the body is evaluated over.
    Store,
    /// A relation the program being evaluated derives, by its number.
    Derived(usize),
}

/// A positive atom whose arguments are all plain variable slots: used by the GPU stratum
/// recognizer to inspect simple relational rules.
#[cfg(feature = "gpu")]
pub(crate) struct SimpleAtom<'a> {
    pub(crate) predicate: &'a str,
    pub(crate) source: &'a Source,
    pub(crate) args: Vec<usize>,
}

/// A term over slots.
#[derive(Clone)]
enum Term {
    Var(usize),
    Const(Value),
    Wildcard,
    Call {
        operator: BinaryOperator,
        left: Box<Term>,
        right: Box<Term>,
    },
}

impl Term {
    /// How many times it reads `slot`.
    fn mentions(&self, slot: usize) -> usize {
        match self {
            Self::Var(held) => usize::from(*held == slot),
            Self::Call { left, right, .. } => left.mentions(slot) + right.mentions(slot),
            Self::Const(_) | Self::Wildcard => 0,
        }
    }

    fn has_wildcard(&self) -> bool {
        match self {
            Self::Wildcard => true,
            Self::Call { left, right, .. } => left.has_wildcard() || right.has_wildcard(),
            Self::Var(_) | Self::Const(_) => false,
        }
    }

    fn is_bound(&self, bound: &[bool]) -> bool {
        match self {
            Self::Var(slot) => bound[*slot],
            Self::Call { left, right, .. } => left.is_bound(bound) && right.is_bound(bound),
            Self::Const(_) | Self::Wildcard => true,
        }
    }

    /// The expression of a term whose variables are bound.
    fn expr(&self) -> Expr {
        match self {
            Self::Var(slot) => Expr::Slot(*slot),
            Self::Const(value) => Expr::Value(value.clone()),
            Self::Wildcard => Expr::Wildcard,
            Self::Call {
                operator,
                left,
                right,
            } => Expr::Op {
                operator: operator.clone(),
                left: Box::new(left.expr()),
                right: Box::new(right.expr()),
            },
        }
    }
}

#[derive(Clone)]
enum Clause {
    Atom {
        predicate: String,
        source: Source,
        args: Vec<Term>,
    },
    Negated {
        predicate: String,
        source: Source,
        args: Vec<Term>,
    },
    Test {
        name: String,
        relation: BinaryRelation,
        left: Term,
        right: Term,
    },
}

impl Clause {
    /// How many times it reads `slot`.
    fn mentions(&self, slot: usize) -> usize {
        match self {
            Self::Atom { args, .. } | Self::Negated { args, .. } => {
                args.iter().map(|arg| arg.mentions(slot)).sum()
            }
            Self::Test { left, right, .. } => left.mentions(slot) + right.mentions(slot),
        }
    }

    /// Whether it only keeps or drops what's bound: a builtin, or a negated atom.
    fn is_filter(&self) -> bool {
        !matches!(self, Self::Atom { .. })
    }

    /// Whether it can run once `bound` is: every variable a filter reads is bound, and
    /// every variable of an atom's expressions.
    fn is_ready(&self, bound: &[bool]) -> bool {
        match self {
            Self::Atom { args, .. } => args
                .iter()
                .all(|arg| matches!(arg, Term::Var(_)) || arg.is_bound(bound)),
            Self::Negated { args, .. } => args.iter().all(|arg| arg.is_bound(bound)),
            Self::Test { left, right, .. } => left.is_bound(bound) && right.is_bound(bound),
        }
    }

    /// How much of a positive atom is known once `bound` is, as atoms are ordered by it:
    /// whether it joins what's bound (or binds nothing new), then how many of its columns
    /// are bound variables or expressions of them, then how many are constants.
    fn known(&self, bound: &[bool]) -> (bool, usize, usize) {
        let Self::Atom { args, .. } = self else {
            unreachable!("only positive atoms are ordered")
        };
        let variable = |arg: &&Term| !matches!(arg, Term::Wildcard | Term::Const(_));
        let joined = args
            .iter()
            .filter(variable)
            .filter(|arg| arg.is_bound(bound))
            .count();
        let constants = args
            .iter()
            .filter(|arg| matches!(arg, Term::Const(_)))
            .count();
        let connected = joined > 0 || !args.iter().any(|arg| variable(&arg));
        (connected, joined, constants)
    }

    fn name(&self) -> String {
        match self {
            Self::Atom { predicate, .. } => predicate.clone(),
            Self::Negated { predicate, .. } => format!("!{predicate}"),
            Self::Test { name, .. } => name.clone(),
        }
    }
}

/// A body, compiled: its clauses over numbered slots, and the plans it was run with.
pub(crate) struct Body {
    clauses: Vec<Clause>,
    /// Each slot's variable.
    names: Vec<String>,
    /// The slots its answers read: what its plans' semi-joins keep.
    keep: Keep,
    /// The plans of the orders the body has run in, by [`PlanKey`].
    plans: Mutex<Vec<(PlanKey, Arc<Plan>)>>,
}

/// What a plan is the plan of: which atom reads only the last round's tuples, and the
/// order atoms were picked in.
#[derive(Clone, PartialEq, Eq)]
struct PlanKey {
    delta: Option<usize>,
    picks: Vec<usize>,
}

/// Which slots an answer reads.
#[derive(Clone)]
pub(crate) enum Keep {
    /// Every one, and every solution is an answer.
    All,
    /// These, and answers that read the same values are the same answer.
    Slots(Vec<usize>),
}

/// The number of rows an atom of a predicate may match: where it reads, whether only the
/// last round's tuples, and its pattern of constants.
pub(crate) type Estimate<'e> = dyn FnMut(&str, &Source, bool, &[Option<Value>]) -> usize + 'e;

impl Body {
    /// The columns of its positive atoms that hold `slot`'s value: each atom's predicate,
    /// where it reads it, its arity, and the column.
    pub(crate) fn columns_of(&self, slot: usize) -> Vec<(&str, &Source, usize, usize)> {
        let mut columns = Vec::new();
        for clause in &self.clauses {
            let Clause::Atom {
                predicate,
                source,
                args,
            } = clause
            else {
                continue;
            };
            for (column, arg) in args.iter().enumerate() {
                if matches!(arg, Term::Var(held) if *held == slot) {
                    columns.push((predicate.as_str(), source, args.len(), column));
                }
            }
        }
        columns
    }

    /// The positive atom of relation `number` whose `column` (0 or 1), of two, holds `slot`,
    /// which no other clause reads: the atom a head of `number` whose `column` term is
    /// `slot` can take whole rows of. Its other column must be a constant, or a variable
    /// another positive atom binds, so it can run last.
    pub(crate) fn carried(&self, number: usize, slot: usize, column: usize) -> Option<usize> {
        debug_assert!(column < 2, "carried column is 0 or 1");
        if self
            .clauses
            .iter()
            .map(|clause| clause.mentions(slot))
            .sum::<usize>()
            != 1
        {
            return None;
        }
        let at = self.clauses.iter().position(|clause| {
            matches!(
                clause,
                Clause::Atom { source: Source::Derived(of), args, .. }
                    if *of == number && args.len() == 2 && matches!(args[column], Term::Var(held) if held == slot)
            )
        })?;
        let Clause::Atom { args, .. } = &self.clauses[at] else {
            unreachable!("the clause found is an atom")
        };
        let key_col = 1 - column;
        let keyed = match &args[key_col] {
            Term::Const(_) => true,
            Term::Var(key) => self.clauses.iter().enumerate().any(|(other, clause)| {
                other != at && matches!(clause, Clause::Atom { .. }) && clause.mentions(*key) > 0
            }),
            Term::Wildcard | Term::Call { .. } => false,
        };
        keyed.then_some(at)
    }

    /// Returns all clauses as positive variable-only atoms, or `None` if the body contains
    /// any negation, builtin test, constant, wildcard, or operator call.
    #[cfg(feature = "gpu")]
    pub(crate) fn simple_atoms(&self) -> Option<Vec<SimpleAtom<'_>>> {
        let mut atoms = Vec::with_capacity(self.clauses.len());
        for clause in &self.clauses {
            let Clause::Atom {
                predicate,
                source,
                args,
            } = clause
            else {
                return None;
            };
            let mut slots = Vec::with_capacity(args.len());
            for arg in args {
                let Term::Var(slot) = arg else {
                    return None;
                };
                slots.push(*slot);
            }
            atoms.push(SimpleAtom {
                predicate: predicate.as_str(),
                source,
                args: slots,
            });
        }
        Some(atoms)
    }

    /// `plan`'s clauses, in its order, each atom reading where `source` says its predicate
    /// is, and every slot read by its answers until [`Body::keeping`] says otherwise.
    pub(crate) fn lower(plan: &ExecutablePlan<'_>, source: &dyn Fn(&str) -> Source) -> Self {
        let term = |term: &PlannedTerm| lower_term(plan, term);
        let clauses = plan
            .clauses()
            .iter()
            .map(|clause| match clause {
                PlannedClause::Atom(atom) => {
                    let predicate = plan.predicate_name(atom.predicate);
                    Clause::Atom {
                        predicate: predicate.to_owned(),
                        source: source(predicate),
                        args: atom.args.iter().map(term).collect(),
                    }
                }
                PlannedClause::Negated(atom) => {
                    let predicate = plan.predicate_name(atom.predicate);
                    Clause::Negated {
                        predicate: predicate.to_owned(),
                        source: source(predicate),
                        args: atom.args.iter().map(term).collect(),
                    }
                }
                PlannedClause::Relation(relation) => {
                    let [left, right] = relation.args.as_slice() else {
                        unreachable!("a builtin has two arguments: checked when planned")
                    };
                    Clause::Test {
                        name: relation.name.clone(),
                        relation: relation.relation.clone(),
                        left: term(left),
                        right: term(right),
                    }
                }
            })
            .collect();
        let names = (0..plan.variable_count())
            .map(|slot| {
                plan.variable_name(crate::plan::VariableId::from_index(slot))
                    .to_owned()
            })
            .collect();
        Self {
            clauses,
            names,
            keep: Keep::All,
            plans: Mutex::default(),
        }
    }

    /// The body, its answers reading only `keep`.
    pub(crate) fn keeping(self, keep: Keep) -> Self {
        debug_assert!(
            self.plans.lock().is_ok_and(|plans| plans.is_empty()),
            "what answers read is set before the body is planned"
        );
        Self { keep, ..self }
    }

    /// Each slot's variable.
    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    /// The slot of `variable`, if the body has it.
    pub(crate) fn slot(&self, variable: &str) -> Option<usize> {
        self.names.iter().position(|name| name == variable)
    }

    /// The positions of the positive atoms that read a relation the program derives, and
    /// its number.
    pub(crate) fn derived_atoms(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.clauses
            .iter()
            .enumerate()
            .filter_map(|(at, clause)| match clause {
                Clause::Atom {
                    source: Source::Derived(number),
                    ..
                } => Some((at, *number)),
                _ => None,
            })
    }

    /// Each positive or negated atom that reads a store relation, as `(predicate, arity)`.
    pub(crate) fn store_atoms(&self) -> impl Iterator<Item = (&str, usize)> + '_ {
        self.clauses.iter().filter_map(|clause| match clause {
            Clause::Atom {
                predicate,
                source: Source::Store,
                args,
            }
            | Clause::Negated {
                predicate,
                source: Source::Store,
                args,
            } => Some((predicate.as_str(), args.len())),
            _ => None,
        })
    }

    /// The plan of the body for this evaluation: in the order `estimate` makes best, with
    /// the atom at `delta` reading only the last round's tuples, and the one at `last`, if
    /// there's one, after every other. Planned once per order.
    ///
    /// # Errors
    /// If no order binds every clause's variables before it runs.
    pub(crate) fn plan(
        &self,
        delta: Option<usize>,
        last: Option<usize>,
        prelude: &Prelude,
        estimate: &mut Estimate<'_>,
    ) -> Result<Arc<Plan>> {
        let key = PlanKey {
            delta,
            picks: self.order(delta, last, estimate)?,
        };
        let mut plans = self
            .plans
            .lock()
            .expect("plans are never locked across a panic");
        if let Some((_, plan)) = plans.iter().find(|(known, _)| *known == key) {
            return Ok(Arc::clone(plan));
        }
        let plan = Arc::new(self.build(&key, prelude));
        tracing::debug!(plan = %PlanShown { plan: &plan, names: &self.names }, "planned a body");
        plans.push((key, Arc::clone(&plan)));
        Ok(plan)
    }

    /// The positive atoms, in the order they run: see the module's documentation. The atom
    /// at `last`, if there's one, runs after every other.
    fn order(
        &self,
        delta: Option<usize>,
        last: Option<usize>,
        estimate: &mut Estimate<'_>,
    ) -> Result<Vec<usize>> {
        let mut bound = vec![false; self.names.len()];
        let mut left: Vec<usize> = (0..self.clauses.len())
            .filter(|&at| !self.clauses[at].is_filter() && Some(at) != last)
            .collect();
        let mut rows: Vec<Option<usize>> = vec![None; self.clauses.len()];
        let mut rows_of = |at: usize| {
            let Clause::Atom {
                predicate,
                source,
                args,
            } = &self.clauses[at]
            else {
                unreachable!("only atoms are ordered")
            };
            *rows[at].get_or_insert_with(|| {
                estimate(predicate, source, delta == Some(at), &constants(args))
            })
        };
        let mut picks = Vec::with_capacity(left.len());
        while !left.is_empty() {
            let ready = |position: &usize| self.clauses[left[*position]].is_ready(&bound);
            // A body starts from the atom estimated smallest: nothing is known of any.
            let starting = picks.is_empty();
            let known =
                |position: usize| (!starting).then(|| self.clauses[left[position]].known(&bound));
            let most = (0..left.len()).filter(ready).map(known).max();
            // Only atoms tied on what's known are told apart by the store's estimates, and
            // the one written first of those estimated the same.
            let mut best: Option<usize> = None;
            for position in (0..left.len()).filter(ready) {
                if Some(known(position)) != most {
                    continue;
                }
                best = match best {
                    Some(first) if rows_of(left[first]) <= rows_of(left[position]) => Some(first),
                    _ => Some(position),
                };
            }
            let Some(position) = best else {
                return Err(Error::UngroundedBuiltin {
                    name: self.clauses[left[0]].name(),
                });
            };
            let at = left.remove(position);
            if let Clause::Atom { args, .. } = &self.clauses[at] {
                for arg in args {
                    if let Term::Var(slot) = arg {
                        bound[*slot] = true;
                    }
                }
            }
            picks.push(at);
        }
        picks.extend(last);
        Ok(picks)
    }

    /// The steps of the order `key` names.
    fn build(&self, key: &PlanKey, prelude: &Prelude) -> Plan {
        let mut bound = vec![false; self.names.len()];
        let mut filters: Vec<usize> = (0..self.clauses.len())
            .filter(|&at| self.clauses[at].is_filter())
            .collect();
        let mut steps = Vec::with_capacity(self.clauses.len());
        let mut picks = key.picks.iter();
        loop {
            if let Some(position) = filters
                .iter()
                .position(|&at| self.clauses[at].is_ready(&bound))
            {
                let at = filters.remove(position);
                steps.push(self.filter_step(at, &bound, prelude));
                continue;
            }
            let Some(&at) = picks.next() else { break };
            let Clause::Atom {
                predicate,
                source,
                args,
            } = &self.clauses[at]
            else {
                unreachable!("a pick is a positive atom")
            };
            let keys = equality_keys(&self.clauses, &mut filters, args, &bound);
            let mut binds_here = vec![false; self.names.len()];
            let args: Vec<Arg> = args
                .iter()
                .map(|arg| match arg {
                    Term::Const(value) => Arg::Const(value.clone()),
                    Term::Wildcard => Arg::Any,
                    Term::Var(slot) if bound[*slot] => Arg::Bound(*slot),
                    Term::Var(slot) if binds_here[*slot] => Arg::Same(*slot),
                    Term::Var(slot) => {
                        binds_here[*slot] = true;
                        match keys.iter().find(|(var, _)| var == slot) {
                            Some((_, expr)) => Arg::Key(*slot, expr.clone()),
                            None => Arg::Bind(*slot),
                        }
                    }
                    call @ Term::Call { .. } => Arg::Expr(call.expr()),
                })
                .collect();
            for (slot, binds) in binds_here.into_iter().enumerate() {
                bound[slot] |= binds;
            }
            let mut atom = Atom::new(predicate, source.clone(), args, prelude);
            atom.delta = key.delta == Some(at);
            steps.push(Step::Scan {
                atom,
                exists: false,
            });
        }
        debug_assert!(
            filters.is_empty(),
            "every filter runs once its variables are"
        );
        mark_semi_joins(&mut steps, &self.keep, self.names.len());
        Plan {
            steps,
            slots: self.names.len(),
        }
    }

    fn filter_step(&self, at: usize, bound: &[bool], prelude: &Prelude) -> Step {
        match &self.clauses[at] {
            Clause::Negated {
                predicate,
                source,
                args,
            } => {
                let args = args
                    .iter()
                    .map(|arg| match arg {
                        Term::Const(value) => Arg::Const(value.clone()),
                        Term::Wildcard => Arg::Any,
                        Term::Var(slot) => {
                            debug_assert!(bound[*slot], "a negated atom's variables are bound");
                            Arg::Bound(*slot)
                        }
                        call @ Term::Call { .. } => Arg::Expr(call.expr()),
                    })
                    .collect();
                Step::Not(Atom::new(predicate, source.clone(), args, prelude))
            }
            Clause::Test {
                name,
                relation,
                left,
                right,
            } => Step::Test {
                name: name.clone(),
                test: Test::new(relation, right),
                left: left.expr(),
                right: right.expr(),
            },
            Clause::Atom { .. } => unreachable!("a filter isn't a positive atom"),
        }
    }
}

/// An atom's pattern of constants: what it's estimated by.
fn constants(args: &[Term]) -> Vec<Option<Value>> {
    args.iter()
        .map(|arg| match arg {
            Term::Const(value) => Some(value.clone()),
            _ => None,
        })
        .collect()
}

/// The equalities between a variable the atom of `args` binds first and terms already
/// bound, taken out of `filters`: each such variable, and what it equals.
fn equality_keys(
    clauses: &[Clause],
    filters: &mut Vec<usize>,
    args: &[Term],
    bound: &[bool],
) -> Vec<(usize, Expr)> {
    let fresh_once = |slot: usize| {
        !bound[slot]
            && args
                .iter()
                .filter(|arg| matches!(arg, Term::Var(s) if *s == slot))
                .count()
                == 1
    };
    let mut keys: Vec<(usize, Expr)> = Vec::new();
    filters.retain(|&at| {
        let Clause::Test {
            relation,
            left,
            right,
            ..
        } = &clauses[at]
        else {
            return true;
        };
        if !relation.is_equality() {
            return true;
        }
        for (var, other) in [(left, right), (right, left)] {
            if let Term::Var(slot) = var
                && fresh_once(*slot)
                && !keys.iter().any(|(keyed, _)| keyed == slot)
                && !other.has_wildcard()
                && other.is_bound(bound)
            {
                keys.push((*slot, other.expr()));
                return false;
            }
        }
        true
    });
    keys
}

/// Marks each scan none of whose bindings a later step or an answer reads. When answers
/// read every slot, none is: each solution is an answer, and a semi-join would drop some
/// of those that are the same.
fn mark_semi_joins(steps: &mut [Step], keep: &Keep, slots: usize) {
    let Keep::Slots(kept) = keep else {
        return;
    };
    let mut read_later = vec![false; slots];
    for &slot in kept {
        read_later[slot] = true;
    }
    for step in steps.iter_mut().rev() {
        let mut reads = Vec::new();
        match step {
            Step::Scan { atom, exists } => {
                *exists = atom.args.iter().all(|arg| match arg {
                    Arg::Bind(slot) | Arg::Key(slot, _) => !read_later[*slot],
                    _ => true,
                });
                atom.reads(&mut reads);
            }
            Step::Not(atom) => atom.reads(&mut reads),
            Step::Test { left, right, .. } => {
                left.reads(&mut reads);
                right.reads(&mut reads);
            }
        }
        for slot in reads {
            read_later[slot] = true;
        }
    }
}

fn lower_term(plan: &ExecutablePlan<'_>, term: &PlannedTerm) -> Term {
    match term {
        PlannedTerm::Var(variable) => Term::Var(variable.index()),
        PlannedTerm::Const(value) => Term::Const(plan.value(*value).clone()),
        PlannedTerm::Wildcard => Term::Wildcard,
        PlannedTerm::Call { operator, args, .. } => {
            let [left, right] = args.as_slice() else {
                unreachable!("an operator has two arguments: checked when planned")
            };
            Term::Call {
                operator: operator.clone(),
                left: Box::new(lower_term(plan, left)),
                right: Box::new(lower_term(plan, right)),
            }
        }
    }
}

/// An expression whose variables are bound.
#[derive(Clone)]
pub(crate) enum Expr {
    Value(Value),
    Slot(usize),
    /// `_`, where a builtin reads a value: an error, if it's ever evaluated.
    Wildcard,
    Op {
        operator: BinaryOperator,
        left: Box<Expr>,
        right: Box<Expr>,
    },
}

enum Evaluated<'v> {
    Value(Cow<'v, Value>),
    NoResult,
    Ungrounded,
}

impl Expr {
    fn eval<'v>(&'v self, frame: &[&'v Value]) -> Evaluated<'v> {
        match self {
            Self::Value(value) => Evaluated::Value(Cow::Borrowed(value)),
            Self::Slot(slot) => Evaluated::Value(Cow::Borrowed(frame[*slot])),
            Self::Wildcard => Evaluated::Ungrounded,
            Self::Op {
                operator,
                left,
                right,
            } => match (left.eval(frame), right.eval(frame)) {
                (Evaluated::NoResult, _) | (_, Evaluated::NoResult) => Evaluated::NoResult,
                (Evaluated::Ungrounded, _) | (_, Evaluated::Ungrounded) => Evaluated::Ungrounded,
                (Evaluated::Value(left), Evaluated::Value(right)) => {
                    match operator.evaluate(&left, &right) {
                        OperatorOutcome::Value(value) => Evaluated::Value(Cow::Owned(value)),
                        OperatorOutcome::NoResult => Evaluated::NoResult,
                    }
                }
            },
        }
    }

    /// The value, if it has one.
    fn value<'v>(&'v self, frame: &[&'v Value]) -> Option<Cow<'v, Value>> {
        match self.eval(frame) {
            Evaluated::Value(value) => Some(value),
            Evaluated::NoResult | Evaluated::Ungrounded => None,
        }
    }

    pub(crate) fn reads(&self, into: &mut Vec<usize>) {
        match self {
            Self::Slot(slot) => into.push(*slot),
            Self::Op { left, right, .. } => {
                left.reads(into);
                right.reads(into);
            }
            Self::Value(_) | Self::Wildcard => {}
        }
    }
}

/// A column of an atom, as a step reads it.
#[derive(Clone)]
pub(crate) enum Arg {
    Const(Value),
    /// A slot an earlier step bound.
    Bound(usize),
    /// A slot this step binds.
    Bind(usize),
    /// A slot bound by an earlier column of this atom: the column must equal it.
    Same(usize),
    Any,
    Expr(Expr),
    /// A slot this step binds to a column it's looked up by: `Line` of
    /// `(Above + 1) = Line`.
    Key(usize, Expr),
}

/// An atom as a step reads it.
pub(crate) struct Atom {
    pub(crate) predicate: String,
    pub(crate) source: Source,
    pub(crate) args: Vec<Arg>,
    /// The columns known before it's read, for a derived relation's index.
    columns: Columns,
    /// Whether the prelude has facts of it.
    pub(crate) prelude: bool,
    /// Whether it reads only the last round's tuples of its relation.
    pub(crate) delta: bool,
}

impl Atom {
    fn new(predicate: &str, source: Source, args: Vec<Arg>, prelude: &Prelude) -> Self {
        let columns = args
            .iter()
            .take(KEYED_COLUMNS)
            .enumerate()
            .filter(|(_, arg)| {
                matches!(
                    arg,
                    Arg::Const(_) | Arg::Bound(_) | Arg::Expr(_) | Arg::Key(..)
                )
            })
            .fold(0, |columns, (column, _)| columns | (1 << column));
        Self {
            predicate: predicate.to_owned(),
            source,
            args,
            columns,
            prelude: prelude.facts().has(predicate),
            delta: false,
        }
    }

    /// A step that tests whether its relation has a row whose `key_col` column holds its
    /// own `key_col` column's value: what a body runs before the atom, as soon as that's bound.
    pub(crate) fn key_exists(&self, key_col: usize) -> Step {
        let mut args = vec![Arg::Any; self.args.len()];
        args[key_col] = self.args[key_col].clone();
        Step::Scan {
            atom: Self {
                predicate: self.predicate.clone(),
                source: self.source.clone(),
                columns: self.columns & (1 << key_col),
                args,
                prelude: self.prelude,
                delta: self.delta,
            },
            exists: true,
        }
    }

    /// A step that reads the `key_col` numbers of the rows of its relation, the last round's
    /// if it reads those, each once, binding the slot its `key_col` column holds: what a body
    /// runs first, when they're fewer than what the step that binds that slot reads.
    pub(crate) fn key_numbers(&self, key_col: usize) -> Option<Step> {
        let Arg::Bound(slot) = self.args[key_col] else {
            return None;
        };
        let mut args = vec![Arg::Any; self.args.len()];
        args[key_col] = Arg::Bind(slot);
        Some(Step::Scan {
            atom: Self {
                predicate: self.predicate.clone(),
                source: self.source.clone(),
                columns: 0,
                args,
                prelude: self.prelude,
                delta: self.delta,
            },
            exists: false,
        })
    }

    fn reads(&self, into: &mut Vec<usize>) {
        for arg in &self.args {
            match arg {
                Arg::Bound(slot) | Arg::Same(slot) => into.push(*slot),
                Arg::Expr(expr) | Arg::Key(_, expr) => expr.reads(into),
                Arg::Const(_) | Arg::Bind(_) | Arg::Any => {}
            }
        }
    }

    /// The pattern a store is asked: `false` if no tuple can match it, as a key has no
    /// value.
    fn pattern(&self, frame: &[&Value], into: &mut Vec<Option<Value>>) -> bool {
        into.clear();
        for arg in &self.args {
            into.push(match arg {
                Arg::Const(value) => Some(value.clone()),
                Arg::Bound(slot) => Some(frame[*slot].clone()),
                Arg::Expr(expr) => expr.value(frame).map(Cow::into_owned),
                Arg::Key(_, expr) => match expr.value(frame) {
                    Some(value) => Some(value.into_owned()),
                    None => return false,
                },
                Arg::Bind(_) | Arg::Same(_) | Arg::Any => None,
            });
        }
        true
    }

    /// The hash of the known columns, as a derived relation's index has it; `None` if a
    /// column has no value, so no tuple matches.
    fn key(&self, frame: &[&Value]) -> Option<u64> {
        let mut hasher = FxBuildHasher.build_hasher();
        for (column, arg) in self.args.iter().enumerate().take(KEYED_COLUMNS) {
            if self.columns & (1 << column) == 0 {
                continue;
            }
            match arg {
                Arg::Const(value) => value.hash(&mut hasher),
                Arg::Bound(slot) => frame[*slot].hash(&mut hasher),
                Arg::Expr(expr) | Arg::Key(_, expr) => expr.value(frame)?.hash(&mut hasher),
                Arg::Bind(_) | Arg::Same(_) | Arg::Any => {
                    unreachable!("only known columns are keys")
                }
            }
        }
        Some(hasher.finish())
    }

    /// Whether `tuple` agrees with what's bound, binding the slots this step binds.
    fn unify<'v>(&'v self, tuple: &'v [Value], frame: &mut [&'v Value]) -> Result<bool> {
        if tuple.len() != self.args.len() {
            return Err(Error::ArityMismatch {
                predicate: self.predicate.clone(),
                expected: self.args.len(),
                found: tuple.len(),
            });
        }
        for (arg, value) in self.args.iter().zip(tuple) {
            let agrees = match arg {
                Arg::Const(expected) => expected == value,
                Arg::Bound(slot) | Arg::Same(slot) => frame[*slot] == value,
                Arg::Bind(slot) => {
                    frame[*slot] = value;
                    true
                }
                Arg::Any => true,
                Arg::Expr(expr) => expr.value(frame).is_some_and(|found| *found == *value),
                Arg::Key(slot, expr) => {
                    let agrees = expr.value(frame).is_some_and(|found| *found == *value);
                    frame[*slot] = value;
                    agrees
                }
            };
            if !agrees {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

pub(crate) enum Step {
    Scan {
        atom: Atom,
        /// Nothing after it reads what it binds: one tuple that agrees is enough.
        exists: bool,
    },
    Not(Atom),
    Test {
        name: String,
        test: Test,
        left: Expr,
        right: Expr,
    },
}

impl Step {
    /// The step reading `slot`, which it binds, as bound before it: for a step that runs
    /// after one that binds it. `None` if it binds it as it's looked up by an expression.
    pub(crate) fn with_bound(&self, slot: usize) -> Option<Step> {
        let Step::Scan { atom, exists } = self else {
            return None;
        };
        let mut args = Vec::with_capacity(atom.args.len());
        for arg in &atom.args {
            args.push(match arg {
                Arg::Bind(bound) | Arg::Same(bound) if *bound == slot => Arg::Bound(slot),
                Arg::Key(bound, _) if *bound == slot => return None,
                arg => arg.clone(),
            });
        }
        let columns = args
            .iter()
            .take(KEYED_COLUMNS)
            .enumerate()
            .filter(|(_, arg)| {
                matches!(
                    arg,
                    Arg::Const(_) | Arg::Bound(_) | Arg::Expr(_) | Arg::Key(..)
                )
            })
            .fold(0, |columns, (column, _)| columns | (1 << column));
        Some(Step::Scan {
            atom: Atom {
                predicate: atom.predicate.clone(),
                source: atom.source.clone(),
                args,
                columns,
                prelude: atom.prelude,
                delta: atom.delta,
            },
            exists: *exists,
        })
    }
}

/// What a builtin step tests.
pub(crate) enum Test {
    /// Calls the relation.
    Relation(BinaryRelation),
    /// Whether a string matches a constant pattern (`negated: false`), or doesn't:
    /// compiled once. `None` if the pattern isn't a regex, which no string matches.
    Regex {
        regex: Option<regex::Regex>,
        negated: bool,
    },
}

impl Test {
    /// The test of `relation` on `left` and `right`, compiled if it's a known one.
    fn new(relation: &BinaryRelation, right: &Term) -> Self {
        match (relation.kind(), right) {
            (Known::Regex { negated }, Term::Const(Value::String(pattern))) => Self::Regex {
                regex: crate::builtins::regex(pattern),
                negated,
            },
            _ => Self::Relation(relation.clone()),
        }
    }

    fn holds(&self, left: &Value, right: &Value) -> bool {
        match self {
            Self::Relation(relation) => relation.evaluate(left, right).is_match(),
            Self::Regex { regex, negated } => match left {
                Value::String(haystack) => {
                    let matches = regex.as_ref().is_some_and(|regex| regex.is_match(haystack));
                    matches != *negated
                }
                Value::Integer(_) => false,
            },
        }
    }
}

/// A body's steps, in one order.
pub(crate) struct Plan {
    steps: Vec<Step>,
    slots: usize,
}

impl Plan {
    pub(crate) fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// How many slots its frame has: one for each of the body's variables.
    pub(crate) fn slots(&self) -> usize {
        self.slots
    }

    /// Each derived relation it reads by known columns, and those columns: the indexes it
    /// needs prepared before it runs.
    pub(crate) fn indexes(&self) -> impl Iterator<Item = (usize, Columns)> + '_ {
        self.steps.iter().filter_map(|step| match step {
            Step::Scan { atom, .. } | Step::Not(atom) => match atom.source {
                Source::Derived(number) if atom.columns != 0 => Some((number, atom.columns)),
                _ => None,
            },
            Step::Test { .. } => None,
        })
    }
}

/// A plan, as its steps and the variables they bind (`X`), read (`=X`) or look up by
/// (`X:key`): `?` before a semi-join, `Δ` before an atom that reads the last round's tuples.
struct PlanShown<'p> {
    plan: &'p Plan,
    names: &'p [String],
}

impl std::fmt::Display for PlanShown<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = |slot: &usize| &self.names[*slot];
        let atom = |f: &mut std::fmt::Formatter<'_>, atom: &Atom| {
            let args: Vec<String> = atom
                .args
                .iter()
                .map(|arg| match arg {
                    Arg::Const(value) => value.to_string(),
                    Arg::Bound(slot) | Arg::Same(slot) => format!("={}", name(slot)),
                    Arg::Bind(slot) => name(slot).clone(),
                    Arg::Key(slot, _) => format!("{}:key", name(slot)),
                    Arg::Any => "_".to_owned(),
                    Arg::Expr(_) => "(..)".to_owned(),
                })
                .collect();
            let delta = if atom.delta { "Δ" } else { "" };
            write!(f, "{delta}{}({})", atom.predicate, args.join(", "))
        };
        for (at, step) in self.plan.steps.iter().enumerate() {
            if at > 0 {
                f.write_str(", ")?;
            }
            match step {
                Step::Scan {
                    atom: scanned,
                    exists,
                } => {
                    if *exists {
                        f.write_str("?")?;
                    }
                    atom(f, scanned)?;
                }
                Step::Not(negated) => {
                    f.write_str("!")?;
                    atom(f, negated)?;
                }
                Step::Test { name, .. } => write!(f, "{name}(..)")?,
            }
        }
        Ok(())
    }
}

/// Where a plan's atoms are read from.
pub(crate) struct Reader<'a, S: FactStore + ?Sized> {
    pub(crate) store: &'a S,
    pub(crate) prelude: &'a InMemoryStorage,
    /// The relations the program being evaluated derives, if one is.
    pub(crate) derived: Option<&'a Relations>,
    /// Which tuples of its relation are the last round's, for the atom that reads only
    /// those.
    pub(crate) delta: Range<usize>,
}

/// A frame's unbound slots: never read, as a plan reads a slot only after binding it.
static UNBOUND: Value = Value::Integer(0);

/// Runs `plan`, handing `answer` the slots of each solution.
///
/// # Errors
/// If a store's tuple doesn't have its atom's arity, a builtin reads `_`, or `answer` fails.
pub(crate) fn run<'a, S, F>(plan: &'a Plan, reader: &Reader<'a, S>, answer: &mut F) -> Result<()>
where
    S: FactStore + ?Sized,
    F: FnMut(&[&'a Value]) -> Result<()> + ?Sized,
{
    let mut frame: Vec<&'a Value> = vec![&UNBOUND; plan.slots];
    let mut patterns: Vec<Vec<Option<Value>>> = plan.steps.iter().map(|_| Vec::new()).collect();
    let mut run = Run {
        plan,
        reader,
        answer,
    };
    run.step(0, &mut frame, &mut patterns)
}

/// What a step does with each tuple it may match: whether to stop there.
type Each<'e, 'a, R> = dyn FnMut(&mut R, &'a [Value], &mut [&'a Value]) -> Result<bool> + 'e;

struct Run<'r, 'a, S: FactStore + ?Sized, F: ?Sized> {
    plan: &'a Plan,
    reader: &'r Reader<'a, S>,
    answer: &'r mut F,
}

impl<'a, S, F> Run<'_, 'a, S, F>
where
    S: FactStore + ?Sized,
    F: FnMut(&[&'a Value]) -> Result<()> + ?Sized,
{
    fn step(
        &mut self,
        at: usize,
        frame: &mut [&'a Value],
        patterns: &mut [Vec<Option<Value>>],
    ) -> Result<()> {
        let plan = self.plan;
        let Some(step) = plan.steps.get(at) else {
            return (self.answer)(frame);
        };
        let (pattern, patterns) = patterns.split_first_mut().expect("a pattern for each step");
        match step {
            Step::Scan { atom, exists } => {
                let mut each = |run: &mut Self, tuple: &'a [Value], frame: &mut [&'a Value]| {
                    if atom.unify(tuple, frame)? {
                        run.step(at + 1, frame, patterns)?;
                        return Ok(*exists);
                    }
                    Ok(false)
                };
                self.tuples(atom, frame, pattern, &mut each)?;
            }
            Step::Not(atom) => {
                // A negated atom binds nothing: matching a tuple only reads the frame.
                let mut found = false;
                let mut each = |_: &mut Self, tuple: &'a [Value], frame: &mut [&'a Value]| {
                    found = atom.unify(tuple, frame)?;
                    Ok(found)
                };
                self.tuples(atom, frame, pattern, &mut each)?;
                if !found {
                    self.step(at + 1, frame, patterns)?;
                }
            }
            Step::Test {
                name,
                test,
                left,
                right,
            } => {
                let holds = match (left.eval(frame), right.eval(frame)) {
                    (Evaluated::NoResult, _) | (_, Evaluated::NoResult) => false,
                    (Evaluated::Ungrounded, _) | (_, Evaluated::Ungrounded) => {
                        return Err(Error::UngroundedBuiltin { name: name.clone() });
                    }
                    (Evaluated::Value(left), Evaluated::Value(right)) => test.holds(&left, &right),
                };
                if holds {
                    self.step(at + 1, frame, patterns)?;
                }
            }
        }
        Ok(())
    }

    /// Hands `each` the tuples `atom` may match, until it says to stop.
    fn tuples(
        &mut self,
        atom: &'a Atom,
        frame: &mut [&'a Value],
        pattern: &mut Vec<Option<Value>>,
        each: &mut Each<'_, 'a, Self>,
    ) -> Result<()> {
        let reader = self.reader;
        match atom.source {
            Source::Store => {
                if !atom.pattern(frame, pattern) {
                    return Ok(());
                }
                let store: &'a S = reader.store;
                for tuple in store.scan(&atom.predicate, pattern) {
                    if each(self, tuple, frame)? {
                        return Ok(());
                    }
                }
            }
            Source::Derived(number) => {
                let relation = reader
                    .derived
                    .expect("a derived atom is read with the derived relations")
                    .by_number(number);
                let range = if atom.delta {
                    reader.delta.clone()
                } else {
                    0..relation.len()
                };
                let tuples = relation.tuples();
                if atom.columns == 0 {
                    for tuple in &tuples[range] {
                        if each(self, tuple, frame)? {
                            return Ok(());
                        }
                    }
                } else {
                    let Some(key) = atom.key(frame) else {
                        return Ok(());
                    };
                    let ixs = relation
                        .keyed(atom.columns, key, range)
                        .expect("a plan's indexes are prepared before it runs");
                    for &ix in ixs {
                        if each(self, &tuples[ix as usize], frame)? {
                            return Ok(());
                        }
                    }
                }
            }
        }
        if atom.prelude {
            if !atom.pattern(frame, pattern) {
                return Ok(());
            }
            let prelude: &'a InMemoryStorage = reader.prelude;
            for tuple in prelude.scan(&atom.predicate, pattern) {
                if each(self, tuple, frame)? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}
