use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex};
use std::vec::IntoIter;
#[cfg(test)]
use tokio::sync::mpsc;
#[cfg(test)]
use tracing::debug;

use crate::body::{Body, Reader, Source, run};
use crate::lookups::{Answering, Lookups};
use crate::plan::{
    ExecutablePlan, PlannedAtom, PlannedClause, PlannedRelation, PlannedTerm, VariableId,
};
use crate::relation::Distinct;
use crate::{
    AtomRole, Error, FactRequest, FactRequestMode, FactStore, FactTuple, OperatorOutcome, Plan,
    Prelude, Result, Storage, Substitution, Value,
};

#[cfg(test)]
use crate::{Atom, Clause, Query, Term, Universe};
#[cfg(test)]
pub type SubstitutionStream = mpsc::Receiver<Result<Substitution>>;

#[cfg(test)]
const DEFAULT_STREAM_BUFFER: usize = 64;
const DEFAULT_PARALLEL_SEED_THRESHOLD: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationStrategy {
    Serial,
    Parallel { seed_threshold: usize },
}

impl EvaluationStrategy {
    pub(crate) fn parallel_default() -> Self {
        Self::Parallel {
            seed_threshold: DEFAULT_PARALLEL_SEED_THRESHOLD,
        }
    }
}

/// Iterator over substitutions produced by an evaluator run.
pub struct Evaluation {
    substitutions: IntoIter<Substitution>,
}

impl Evaluation {
    fn new(substitutions: Vec<Substitution>) -> Self {
        Self {
            substitutions: substitutions.into_iter(),
        }
    }
}

#[derive(Clone)]
struct PlanSeed {
    bindings: Vec<Option<Value>>,
}

impl PlanSeed {
    fn new(variable_count: usize) -> Self {
        Self {
            bindings: vec![None; variable_count],
        }
    }

    fn lookup(&self, variable: VariableId) -> Option<&Value> {
        self.bindings.get(variable.index())?.as_ref()
    }

    fn bind(&mut self, variable: VariableId, value: Value) -> bool {
        let slot = &mut self.bindings[variable.index()];
        match slot {
            Some(existing) => existing == &value,
            None => {
                *slot = Some(value);
                true
            }
        }
    }

    fn into_substitution(self, plan: &ExecutablePlan<'_>) -> Substitution {
        Substitution::from_bindings(self.bindings.into_iter().enumerate().filter_map(
            |(index, value)| {
                value.map(|value| {
                    (
                        plan.variable_name(VariableId::from_index(index))
                            .to_string(),
                        value,
                    )
                })
            },
        ))
    }
}

impl Iterator for Evaluation {
    type Item = Substitution;

    fn next(&mut self) -> Option<Self::Item> {
        self.substitutions.next()
    }
}

/// Query evaluator bound to a fact store and runtime strategy.
#[derive(Clone)]
pub(crate) struct Evaluator<'store, S: FactStore + ?Sized> {
    storage: &'store S,
    prelude: Prelude,
    strategy: EvaluationStrategy,
    pool: Option<Arc<ThreadPool>>,
}

/// Builder for configuring an [`Evaluator`].
pub(crate) struct EvaluatorBuilder<'store, S: FactStore + ?Sized> {
    storage: Option<&'store S>,
    prelude: Prelude,
    strategy: EvaluationStrategy,
    threads: Option<usize>,
}

impl<'store, S: FactStore + ?Sized> EvaluatorBuilder<'store, S> {
    pub(crate) fn with_store(mut self, storage: &'store S) -> Self {
        self.storage = Some(storage);
        self
    }

    pub(crate) fn with_prelude(mut self, prelude: Prelude) -> Self {
        self.prelude = prelude;
        self
    }

    pub(crate) fn serial(mut self) -> Self {
        self.strategy = EvaluationStrategy::Serial;
        self
    }

    pub(crate) fn parallel(mut self) -> Self {
        self.strategy = EvaluationStrategy::parallel_default();
        self
    }

    pub(crate) fn seed_threshold(mut self, seed_threshold: usize) -> Self {
        if matches!(self.strategy, EvaluationStrategy::Serial) {
            self = self.parallel();
        }
        self.strategy = EvaluationStrategy::Parallel { seed_threshold };
        self
    }

    pub(crate) fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }

    pub(crate) fn build(self) -> Result<Evaluator<'store, S>> {
        let storage = self.storage.ok_or_else(|| Error::EvaluatorBuild {
            message: "missing storage; call `with_store` before `build`".to_string(),
        })?;

        match self.strategy {
            EvaluationStrategy::Serial => Ok(Evaluator {
                storage,
                prelude: self.prelude,
                strategy: self.strategy,
                pool: None,
            }),
            EvaluationStrategy::Parallel { .. } => {
                let mut builder = ThreadPoolBuilder::new();
                if let Some(threads) = self.threads {
                    builder = builder.num_threads(threads);
                }
                let pool = builder.build().map_err(|error| Error::EvaluatorBuild {
                    message: error.to_string(),
                })?;
                Ok(Evaluator {
                    storage,
                    prelude: self.prelude,
                    strategy: self.strategy,
                    pool: Some(Arc::new(pool)),
                })
            }
        }
    }
}

impl<S: FactStore + ?Sized> Default for EvaluatorBuilder<'_, S> {
    fn default() -> Self {
        Self {
            storage: None,
            prelude: Prelude::new(),
            strategy: EvaluationStrategy::Serial,
            threads: None,
        }
    }
}

impl<'store, S: FactStore + ?Sized> Evaluator<'store, S> {
    pub(crate) fn builder() -> EvaluatorBuilder<'store, S> {
        EvaluatorBuilder::default()
    }

    pub(crate) fn new(
        storage: &'store S,
        prelude: Prelude,
        strategy: EvaluationStrategy,
        threads: Option<usize>,
    ) -> Result<Self> {
        let mut builder = Self::builder().with_store(storage).with_prelude(prelude);
        builder = match strategy {
            EvaluationStrategy::Serial => builder.serial(),
            EvaluationStrategy::Parallel { seed_threshold } => {
                builder.parallel().seed_threshold(seed_threshold)
            }
        };
        if let Some(threads) = threads {
            builder = builder.threads(threads);
        }
        builder.build()
    }

    pub(crate) fn eval_plan(&self, plan: &Plan) -> Result<Evaluation> {
        let executable = plan.bind(&self.prelude)?;
        let EvaluationStrategy::Parallel { seed_threshold } = self.strategy else {
            return self.eval_body(&Body::lower(&executable, &|_| Source::Store));
        };
        let Some(pool) = &self.pool else {
            return Err(Error::EvaluatorBuild {
                message: "parallel strategy was configured without a worker pool".to_string(),
            });
        };
        let seeds = pool.install(|| {
            Self::evaluate_plan_parallel(self.storage, &self.prelude, &executable, seed_threshold)
        })?;
        let substitutions = seeds
            .into_iter()
            .map(|seed| seed.into_substitution(&executable))
            .collect();
        Ok(Evaluation::new(substitutions))
    }

    /// The distinct bindings of `variables` that answer `body`, on this thread, each as the
    /// values of `variables` in order: `None` for one `body` doesn't have.
    pub(crate) fn eval_distinct(
        &self,
        body: &Body,
        variables: &[&str],
    ) -> Result<Vec<Vec<Option<Value>>>> {
        let slots: Vec<Option<usize>> = variables.iter().map(|name| body.slot(name)).collect();
        let kept: Vec<usize> = slots.iter().flatten().copied().collect();
        let mut distinct = Distinct::default();
        self.run_body(body, &mut |frame| {
            distinct.insert_projected(frame, &kept);
            Ok(())
        })?;
        let answers = distinct.into_tuples().into_iter().map(|(_, tuple)| {
            let mut tuple = tuple.into_iter();
            slots
                .iter()
                .map(|slot| slot.and_then(|_| tuple.next()))
                .collect()
        });
        Ok(answers.collect())
    }

    /// Evaluates `body`, on this thread: every solution, each with every variable it binds.
    pub(crate) fn eval_body(&self, body: &Body) -> Result<Evaluation> {
        let names = body.names();
        let mut substitutions = Vec::new();
        self.run_body(body, &mut |frame| {
            let bindings = names
                .iter()
                .cloned()
                .zip(frame.iter().map(|&value| value.clone()));
            substitutions.push(Substitution::from_bindings(bindings));
            Ok(())
        })?;
        Ok(Evaluation::new(substitutions))
    }

    /// Runs `body` over the store, handing `answer` each solution's slots.
    fn run_body(&self, body: &Body, answer: &mut dyn FnMut(&[&Value]) -> Result<()>) -> Result<()> {
        let (storage, prelude) = (self.storage, &self.prelude);
        let mut estimate = |predicate: &str, _: &Source, _: bool, pattern: &[Option<Value>]| {
            storage.estimate(predicate, pattern).rows
                + prelude.facts().estimate(predicate, pattern).rows
        };
        let plan = body.plan(None, prelude, &mut estimate)?;
        let reader = Reader {
            store: storage,
            prelude: prelude.facts(),
            derived: None,
            delta: 0..0,
        };
        run(&plan, &reader, answer)
    }

    #[cfg(test)]
    pub(crate) async fn query<T>(universe: &Universe<T>, atom: &Atom) -> Result<SubstitutionStream>
    where
        T: Storage + Clone + Send + Sync + 'static,
    {
        Self::evaluate_query(universe.clone(), Query::single(atom.clone())).await
    }

    #[cfg(test)]
    pub(crate) async fn evaluate<T>(
        universe: &Universe<T>,
        query: &Query,
    ) -> Result<SubstitutionStream>
    where
        T: Storage + Clone + Send + Sync + 'static,
    {
        Self::evaluate_query(universe.clone(), query.clone()).await
    }

    #[cfg(test)]
    async fn evaluate_query<T>(universe: Universe<T>, query: Query) -> Result<SubstitutionStream>
    where
        T: Storage + Clone + Send + Sync + 'static,
    {
        match &query {
            Query::Single(_) | Query::Multi(_) => {}
        }

        let (tx, rx) = mpsc::channel(DEFAULT_STREAM_BUFFER);
        tokio::spawn(async move {
            debug!("starting query evaluation task");
            let result = match query {
                Query::Single(atom) => {
                    Self::evaluate_positive_clauses(&universe, vec![Clause::atom(atom)]).await
                }
                Query::Multi(clauses) => Self::evaluate_positive_clauses(&universe, clauses).await,
            };

            match result {
                Ok(substitutions) => {
                    for substitution in substitutions {
                        if tx.send(Ok(substitution)).await.is_err() {
                            return;
                        }
                    }
                }
                Err(error) => {
                    let _ = tx.send(Err(error)).await;
                }
            }
        });

        Ok(rx)
    }

    #[cfg(test)]
    async fn evaluate_positive_clauses<T>(
        universe: &Universe<T>,
        clauses: Vec<Clause>,
    ) -> Result<Vec<Substitution>>
    where
        T: Storage + Clone + Send + Sync + 'static,
    {
        debug!(clause_count = clauses.len(), "evaluating positive clauses");
        let prelude = Prelude::new();
        let mut seeds = vec![Substitution::new()];

        for clause in clauses {
            let atom = match clause {
                Clause::Atom(atom) => atom,
                Clause::Negated(atom) => {
                    let mut next_seeds = Vec::new();
                    for seed in seeds {
                        for variable in atom.variables() {
                            if !seed.contains(variable) {
                                return Err(Error::UngroundedBuiltin {
                                    name: format!("!{}", atom.predicate),
                                });
                            }
                        }

                        let matches =
                            Self::query_atom_matches(universe, &prelude, &atom, &seed).await?;
                        if matches.is_empty() {
                            next_seeds.push(seed);
                        }
                    }
                    debug!(
                        predicate = %atom.predicate,
                        seed_count = next_seeds.len(),
                        "advanced negated clause evaluation"
                    );
                    seeds = next_seeds;
                    continue;
                }
                Clause::Builtin { name, args } => {
                    let mut next_seeds = Vec::new();
                    for seed in seeds {
                        if Self::evaluate_builtin_clause(&name, &args, &seed, &prelude)? {
                            next_seeds.push(seed);
                        }
                    }
                    debug!(
                        builtin = %name,
                        seed_count = next_seeds.len(),
                        "advanced builtin clause evaluation"
                    );
                    seeds = next_seeds;
                    continue;
                }
            };

            let mut next_seeds = Vec::new();
            for seed in seeds {
                let mut matches =
                    Self::query_atom_matches(universe, &prelude, &atom, &seed).await?;
                next_seeds.append(&mut matches);
            }
            debug!(seed_count = next_seeds.len(), predicate = %atom.predicate, "advanced clause evaluation");
            seeds = next_seeds;
        }

        Ok(seeds)
    }

    fn evaluate_plan_parallel(
        storage: &(impl FactStore + ?Sized),
        prelude: &Prelude,
        plan: &ExecutablePlan<'_>,
        seed_threshold: usize,
    ) -> Result<Vec<PlanSeed>> {
        let mut seeds = vec![PlanSeed::new(plan.variable_count())];

        for clause in plan.clauses() {
            if seeds.len() < seed_threshold {
                seeds = Self::advance_planned_clause(storage, prelude, plan, clause, seeds)?;
                continue;
            }

            seeds = Self::advance_planned_clause_parallel(storage, prelude, plan, clause, seeds)?;
        }

        Ok(seeds)
    }

    fn advance_planned_clause(
        storage: &(impl FactStore + ?Sized),
        prelude: &Prelude,
        plan: &ExecutablePlan<'_>,
        clause: &PlannedClause,
        seeds: Vec<PlanSeed>,
    ) -> Result<Vec<PlanSeed>> {
        match clause {
            PlannedClause::Atom(atom) => {
                let mut next_seeds = Vec::new();
                for seed in seeds {
                    next_seeds.extend(Self::query_planned_atom_matches(
                        storage, prelude, plan, atom, &seed,
                    )?);
                }
                Ok(next_seeds)
            }
            PlannedClause::Negated(atom) => {
                let mut next_seeds = Vec::new();
                for seed in seeds {
                    let matches =
                        Self::query_planned_atom_matches(storage, prelude, plan, atom, &seed)?;
                    if matches.is_empty() {
                        next_seeds.push(seed);
                    }
                }
                Ok(next_seeds)
            }
            PlannedClause::Relation(relation) => {
                let mut next_seeds = Vec::new();
                for seed in seeds {
                    if evaluate_planned_relation(relation, &seed, plan)? {
                        next_seeds.push(seed);
                    }
                }
                Ok(next_seeds)
            }
        }
    }

    fn advance_planned_clause_parallel(
        storage: &(impl FactStore + ?Sized),
        prelude: &Prelude,
        plan: &ExecutablePlan<'_>,
        clause: &PlannedClause,
        seeds: Vec<PlanSeed>,
    ) -> Result<Vec<PlanSeed>> {
        match clause {
            PlannedClause::Atom(atom) => seeds
                .into_par_iter()
                .map(|seed| Self::query_planned_atom_matches(storage, prelude, plan, atom, &seed))
                .collect::<Result<Vec<_>>>()
                .map(flatten_chunks),
            PlannedClause::Negated(atom) => seeds
                .into_par_iter()
                .map(|seed| {
                    let matches =
                        Self::query_planned_atom_matches(storage, prelude, plan, atom, &seed)?;
                    Ok(matches.is_empty().then_some(seed))
                })
                .collect::<Result<Vec<_>>>()
                .map(flatten_options),
            PlannedClause::Relation(relation) => seeds
                .into_par_iter()
                .map(|seed| {
                    evaluate_planned_relation(relation, &seed, plan)
                        .map(|keep| keep.then_some(seed))
                })
                .collect::<Result<Vec<_>>>()
                .map(flatten_options),
        }
    }

    fn query_planned_atom_matches(
        storage: &(impl FactStore + ?Sized),
        prelude: &Prelude,
        plan: &ExecutablePlan<'_>,
        atom: &PlannedAtom,
        seed: &PlanSeed,
    ) -> Result<Vec<PlanSeed>> {
        let predicate = plan.predicate_name(atom.predicate);
        let pattern = planned_atom_to_pattern(atom, seed, plan)?;
        let mut substitutions = Vec::new();

        for tuple in storage.scan(predicate, &pattern) {
            if let Some(substitution) = match_planned_atom(seed, atom, tuple, plan)? {
                substitutions.push(substitution);
            }
        }

        for tuple in prelude.facts().scan(predicate, &pattern) {
            if let Some(substitution) = match_planned_atom(seed, atom, tuple, plan)? {
                substitutions.push(substitution);
            }
        }

        Ok(substitutions)
    }

    #[cfg(test)]
    fn evaluate_builtin_clause(
        name: &str,
        args: &[Term],
        seed: &Substitution,
        prelude: &Prelude,
    ) -> Result<bool> {
        let [left, right] = args else {
            return Err(Error::BuiltinArityMismatch {
                name: name.to_string(),
                expected: 2,
                found: args.len(),
            });
        };

        let Some(relation) = prelude.relation(name) else {
            return Err(Error::UnsupportedBuiltin {
                name: name.to_string(),
            });
        };

        let left = evaluate_term(left, seed, prelude)?;
        let right = evaluate_term(right, seed, prelude)?;

        match (left, right) {
            (EvaluatedTerm::Value(left), EvaluatedTerm::Value(right)) => {
                Ok(relation.evaluate(&left, &right).is_match())
            }
            (EvaluatedTerm::NoResult, _) | (_, EvaluatedTerm::NoResult) => Ok(false),
            (EvaluatedTerm::Ungrounded, _) | (_, EvaluatedTerm::Ungrounded) => {
                Err(Error::UngroundedBuiltin {
                    name: name.to_string(),
                })
            }
        }
    }

    #[cfg(test)]
    async fn query_atom_matches<T>(
        universe: &Universe<T>,
        prelude: &Prelude,
        atom: &Atom,
        seed: &Substitution,
    ) -> Result<Vec<Substitution>>
    where
        T: Storage + Clone + Send + Sync + 'static,
    {
        let pattern = atom_to_pattern(atom, seed, prelude)?;
        let mut tuples = universe
            .get_facts_matching(&atom.predicate, pattern)
            .await?;
        let mut substitutions = Vec::new();

        while let Some(tuple) = tuples.recv().await {
            let tuple = tuple?;
            if let Some(substitution) = match_atom(seed, atom, &tuple, prelude)? {
                substitutions.push(substitution);
            }
        }

        debug!(
            match_count = substitutions.len(),
            "matched atom against storage"
        );
        Ok(substitutions)
    }
}

pub(crate) async fn eval_plan_streaming<S>(
    storage: &S,
    prelude: &Prelude,
    plan: &Plan,
) -> Result<Evaluation>
where
    S: Storage + ?Sized,
{
    let mut substitutions = Vec::new();
    stream_plan(storage, prelude, plan, &mut |substitution| {
        substitutions.push(substitution);
        Ok(())
    })
    .await?;
    Ok(Evaluation::new(substitutions))
}

/// How many bindings go on from one clause to the next at once, and so how many lookups a
/// store is asked for in one request.
pub(crate) const BATCH: usize = 256;

/// What answers go to as they're found.
pub type Answer<'a> = dyn FnMut(Substitution) -> Result<()> + Send + 'a;

/// Evaluates `plan` over `storage`, handing each answer to `answer` as it's found.
///
/// A clause's matches go on to the next clause in batches of [`BATCH`] while the stream
/// they came from waits, so what the evaluation holds at once is bounded by the batch and
/// the query's length, not by the size of any relation it reads. The lookups a batch needs
/// are asked for in one request ([`Storage::get_facts_many`]).
pub(crate) async fn stream_plan<S>(
    storage: &S,
    prelude: &Prelude,
    plan: &Plan,
    answer: &mut Answer<'_>,
) -> Result<()>
where
    S: Storage + ?Sized,
{
    let executable = plan.bind(prelude)?;
    let pipeline = Pipeline {
        storage,
        prelude,
        plan: &executable,
        lookups: Mutex::default(),
    };
    let root = vec![PlanSeed::new(executable.variable_count())];
    pipeline.run(0, root, answer).await
}

/// A plan being evaluated over a store, clause by clause.
struct Pipeline<'a, S: Storage + ?Sized> {
    storage: &'a S,
    prelude: &'a Prelude,
    plan: &'a ExecutablePlan<'a>,
    /// What the store answered: never locked across an await.
    lookups: Mutex<Lookups>,
}

/// A batch's lookups of one clause that weren't kept: each distinct pattern once, and which
/// of the batch's seeds asked it.
#[derive(Default)]
struct Asked {
    patterns: Vec<Vec<Option<Value>>>,
    seeds: Vec<Vec<usize>>,
}

/// A batch's lookups of one clause: each seed's kept answer, by its index in the batch, and
/// what is to be asked.
struct BatchLookups {
    kept: Vec<(usize, Arc<[FactTuple]>)>,
    asked: Asked,
}

type Step<'b> = std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + 'b>>;

impl<'a, S: Storage + ?Sized> Pipeline<'a, S> {
    /// Takes `seeds`, at most [`BATCH`] bindings of the clauses before `clause`, through
    /// `clause` and the ones after it.
    fn run<'b>(
        &'b self,
        clause: usize,
        seeds: Vec<PlanSeed>,
        answer: &'b mut Answer<'_>,
    ) -> Step<'b>
    where
        'a: 'b,
    {
        Box::pin(async move {
            let Some(planned) = self.plan.clauses().get(clause) else {
                for seed in seeds {
                    answer(seed.into_substitution(self.plan))?;
                }
                return Ok(());
            };
            let next = clause + 1;
            match planned {
                PlannedClause::Relation(relation) => {
                    let mut kept = Vec::with_capacity(seeds.len());
                    for seed in seeds {
                        if evaluate_planned_relation(relation, &seed, self.plan)? {
                            kept.push(seed);
                        }
                    }
                    if !kept.is_empty() {
                        self.run(next, kept, answer).await?;
                    }
                }
                PlannedClause::Negated(atom) => {
                    let found = self.matched(clause, atom, &seeds).await?;
                    let kept: Vec<PlanSeed> = seeds
                        .into_iter()
                        .zip(found)
                        .filter_map(|(seed, found)| (!found).then_some(seed))
                        .collect();
                    if !kept.is_empty() {
                        self.run(next, kept, answer).await?;
                    }
                }
                PlannedClause::Atom(atom) => {
                    let BatchLookups { kept, asked } = self.lookups(clause, atom, &seeds)?;
                    let mut matched = Vec::new();
                    for (index, tuples) in kept {
                        for tuple in tuples.iter() {
                            if let Some(seed) =
                                match_planned_atom(&seeds[index], atom, tuple, self.plan)?
                            {
                                matched.push(seed);
                                if matched.len() == BATCH {
                                    self.run(next, std::mem::take(&mut matched), answer).await?;
                                }
                            }
                        }
                    }
                    if !asked.patterns.is_empty() {
                        let requests = self.requests(atom, &asked.patterns, AtomRole::Positive);
                        let mut answering: Vec<Answering> =
                            asked.patterns.iter().map(|_| Answering::new()).collect();
                        let mut tuples = self.storage.get_facts_many(requests).await?;
                        while let Some(found) = tuples.recv().await {
                            let (request, tuple) = found?;
                            answering[request].push(&tuple);
                            for &index in &asked.seeds[request] {
                                if let Some(seed) =
                                    match_planned_atom(&seeds[index], atom, &tuple, self.plan)?
                                {
                                    matched.push(seed);
                                    if matched.len() == BATCH {
                                        self.run(next, std::mem::take(&mut matched), answer)
                                            .await?;
                                    }
                                }
                            }
                        }
                        self.keep(clause, asked.patterns, answering);
                    }
                    for seed in &seeds {
                        for tuple in self.prelude_facts(atom, seed)? {
                            if let Some(seed) = match_planned_atom(seed, atom, &tuple, self.plan)? {
                                matched.push(seed);
                            }
                        }
                    }
                    if !matched.is_empty() {
                        self.run(next, matched, answer).await?;
                    }
                }
            }
            Ok(())
        })
    }

    /// Whether each of `seeds` matches `atom`, the clause at `clause`: what a negated atom
    /// asks.
    async fn matched(
        &self,
        clause: usize,
        atom: &PlannedAtom,
        seeds: &[PlanSeed],
    ) -> Result<Vec<bool>> {
        let mut found = vec![false; seeds.len()];
        let BatchLookups { kept, asked } = self.lookups(clause, atom, seeds)?;
        for (index, tuples) in kept {
            for tuple in tuples.iter() {
                if match_planned_atom(&seeds[index], atom, tuple, self.plan)?.is_some() {
                    found[index] = true;
                    break;
                }
            }
        }
        if !asked.patterns.is_empty() {
            let requests = self.requests(atom, &asked.patterns, AtomRole::Negated);
            let mut answering: Vec<Answering> =
                asked.patterns.iter().map(|_| Answering::new()).collect();
            let mut tuples = self.storage.get_facts_many(requests).await?;
            while let Some(tuple) = tuples.recv().await {
                let (request, tuple) = tuple?;
                answering[request].push(&tuple);
                for &index in &asked.seeds[request] {
                    if match_planned_atom(&seeds[index], atom, &tuple, self.plan)?.is_some() {
                        found[index] = true;
                    }
                }
            }
            self.keep(clause, asked.patterns, answering);
        }
        for (index, seed) in seeds.iter().enumerate() {
            if found[index] {
                continue;
            }
            for tuple in self.prelude_facts(atom, seed)? {
                if match_planned_atom(seed, atom, &tuple, self.plan)?.is_some() {
                    found[index] = true;
                    break;
                }
            }
        }
        Ok(found)
    }

    /// Each of `seeds`' lookup of `atom`, the clause at `clause`: answered from what was
    /// kept, or to be asked, once for all the seeds that bind the same values.
    fn lookups(
        &self,
        clause: usize,
        atom: &PlannedAtom,
        seeds: &[PlanSeed],
    ) -> Result<BatchLookups> {
        let lookups = self
            .lookups
            .lock()
            .expect("lookups are never locked across a panic");
        let mut kept = Vec::new();
        let mut asked = Asked::default();
        let mut by_pattern: FxHashMap<Vec<Option<Value>>, usize> = FxHashMap::default();
        for (index, seed) in seeds.iter().enumerate() {
            let pattern = planned_atom_to_pattern(atom, seed, self.plan)?;
            if let Some(tuples) = lookups.get(clause, &pattern) {
                kept.push((index, tuples));
                continue;
            }
            match by_pattern.entry(pattern) {
                Entry::Occupied(request) => asked.seeds[*request.get()].push(index),
                Entry::Vacant(request) => {
                    asked.patterns.push(request.key().clone());
                    asked.seeds.push(vec![index]);
                    request.insert(asked.seeds.len() - 1);
                }
            }
        }
        Ok(BatchLookups { kept, asked })
    }

    /// Keeps what each of `patterns`, the clause at `clause`'s, was answered, if it's small.
    fn keep(&self, clause: usize, patterns: Vec<Vec<Option<Value>>>, answers: Vec<Answering>) {
        let mut lookups = self
            .lookups
            .lock()
            .expect("lookups are never locked across a panic");
        for (pattern, answer) in patterns.into_iter().zip(answers) {
            if let Some(tuples) = answer.finish() {
                lookups.keep(clause, pattern, tuples);
            }
        }
    }

    /// One request per pattern: `atom`'s tuples matching it.
    fn requests(
        &self,
        atom: &PlannedAtom,
        patterns: &[Vec<Option<Value>>],
        role: AtomRole,
    ) -> Vec<FactRequest> {
        let predicate = self.plan.predicate_name(atom.predicate);
        let groups = planned_atom_equality_groups(atom);
        patterns
            .iter()
            .map(|pattern| {
                FactRequest::matching(predicate, pattern.clone())
                    .with_role(role)
                    .with_equality_groups(groups.clone())
                    .with_mode(match role {
                        AtomRole::Positive => FactRequestMode::Tuples,
                        AtomRole::Negated => FactRequestMode::Exists,
                    })
            })
            .collect()
    }

    /// The prelude's facts for `atom`, with what `seed` binds.
    fn prelude_facts(&self, atom: &PlannedAtom, seed: &PlanSeed) -> Result<Vec<Vec<Value>>> {
        let predicate = self.plan.predicate_name(atom.predicate);
        let pattern = planned_atom_to_pattern(atom, seed, self.plan)?;
        Ok(self
            .prelude
            .facts()
            .scan(predicate, &pattern)
            .cloned()
            .collect())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum EvaluatedTerm {
    Value(Value),
    Ungrounded,
    NoResult,
}

fn planned_atom_equality_groups(atom: &PlannedAtom) -> Vec<Vec<usize>> {
    let mut groups = Vec::new();
    for (index, term) in atom.args.iter().enumerate() {
        let PlannedTerm::Var(variable) = term else {
            continue;
        };

        if atom.args[..index]
            .iter()
            .any(|term| matches!(term, PlannedTerm::Var(other) if other == variable))
        {
            continue;
        }

        let group = atom
            .args
            .iter()
            .enumerate()
            .filter_map(|(candidate_index, term)| {
                matches!(term, PlannedTerm::Var(other) if other == variable)
                    .then_some(candidate_index)
            })
            .collect::<Vec<_>>();
        if group.len() > 1 {
            groups.push(group);
        }
    }
    groups
}

fn planned_atom_to_pattern(
    atom: &PlannedAtom,
    seed: &PlanSeed,
    plan: &ExecutablePlan<'_>,
) -> Result<Vec<Option<Value>>> {
    atom.args
        .iter()
        .map(|term| match evaluate_planned_term(term, seed, plan)? {
            EvaluatedTerm::Value(value) => Ok(Some(value)),
            EvaluatedTerm::Ungrounded | EvaluatedTerm::NoResult => Ok(None),
        })
        .collect()
}

fn match_planned_atom(
    seed: &PlanSeed,
    atom: &PlannedAtom,
    tuple: &[Value],
    plan: &ExecutablePlan<'_>,
) -> Result<Option<PlanSeed>> {
    if atom.args.len() != tuple.len() {
        return Err(Error::ArityMismatch {
            predicate: plan.predicate_name(atom.predicate).to_string(),
            expected: atom.args.len(),
            found: tuple.len(),
        });
    }

    let mut current = seed.clone();
    for (term, value) in atom.args.iter().zip(tuple) {
        match term {
            PlannedTerm::Const(expected) if plan.value(*expected) != value => return Ok(None),
            PlannedTerm::Const(_) | PlannedTerm::Wildcard => {}
            PlannedTerm::Var(variable) => {
                if !current.bind(*variable, value.clone()) {
                    return Ok(None);
                }
            }
            PlannedTerm::Call { .. } => match evaluate_planned_term(term, &current, plan)? {
                EvaluatedTerm::Value(expected) if expected != *value => return Ok(None),
                EvaluatedTerm::Value(_) => {}
                EvaluatedTerm::Ungrounded | EvaluatedTerm::NoResult => return Ok(None),
            },
        }
    }

    Ok(Some(current))
}

fn evaluate_planned_relation(
    relation: &PlannedRelation,
    seed: &PlanSeed,
    plan: &ExecutablePlan<'_>,
) -> Result<bool> {
    let [left, right] = relation.args.as_slice() else {
        return Err(Error::BuiltinArityMismatch {
            name: relation.name.clone(),
            expected: 2,
            found: relation.args.len(),
        });
    };

    let left = evaluate_planned_term(left, seed, plan)?;
    let right = evaluate_planned_term(right, seed, plan)?;

    match (left, right) {
        (EvaluatedTerm::Value(left), EvaluatedTerm::Value(right)) => {
            Ok(relation.relation.evaluate(&left, &right).is_match())
        }
        (EvaluatedTerm::NoResult, _) | (_, EvaluatedTerm::NoResult) => Ok(false),
        (EvaluatedTerm::Ungrounded, _) | (_, EvaluatedTerm::Ungrounded) => {
            Err(Error::UngroundedBuiltin {
                name: relation.name.clone(),
            })
        }
    }
}

fn evaluate_planned_term(
    term: &PlannedTerm,
    seed: &PlanSeed,
    plan: &ExecutablePlan<'_>,
) -> Result<EvaluatedTerm> {
    match term {
        PlannedTerm::Const(value) => Ok(EvaluatedTerm::Value(plan.value(*value).clone())),
        PlannedTerm::Var(variable) => Ok(seed
            .lookup(*variable)
            .cloned()
            .map(EvaluatedTerm::Value)
            .unwrap_or(EvaluatedTerm::Ungrounded)),
        PlannedTerm::Wildcard => Ok(EvaluatedTerm::Ungrounded),
        PlannedTerm::Call {
            name,
            operator,
            args,
        } => {
            let [left, right] = args.as_slice() else {
                return Err(Error::BuiltinArityMismatch {
                    name: name.clone(),
                    expected: 2,
                    found: args.len(),
                });
            };
            let left = evaluate_planned_term(left, seed, plan)?;
            let right = evaluate_planned_term(right, seed, plan)?;

            match (left, right) {
                (EvaluatedTerm::NoResult, _) | (_, EvaluatedTerm::NoResult) => {
                    Ok(EvaluatedTerm::NoResult)
                }
                (EvaluatedTerm::Ungrounded, _) | (_, EvaluatedTerm::Ungrounded) => {
                    Ok(EvaluatedTerm::Ungrounded)
                }
                (EvaluatedTerm::Value(left), EvaluatedTerm::Value(right)) => {
                    match operator.evaluate(&left, &right) {
                        OperatorOutcome::Value(value) => Ok(EvaluatedTerm::Value(value)),
                        OperatorOutcome::NoResult => Ok(EvaluatedTerm::NoResult),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn atom_to_pattern(
    atom: &Atom,
    seed: &Substitution,
    prelude: &Prelude,
) -> Result<Vec<Option<Value>>> {
    atom.args
        .iter()
        .map(|term| match evaluate_term(term, seed, prelude)? {
            EvaluatedTerm::Value(value) => Ok(Some(value)),
            EvaluatedTerm::Ungrounded | EvaluatedTerm::NoResult => Ok(None),
        })
        .collect()
}

#[cfg(test)]
fn match_atom(
    seed: &Substitution,
    atom: &Atom,
    tuple: &[Value],
    prelude: &Prelude,
) -> Result<Option<Substitution>> {
    if atom.args.len() != tuple.len() {
        return Err(Error::ArityMismatch {
            predicate: atom.predicate.clone(),
            expected: atom.args.len(),
            found: tuple.len(),
        });
    }

    let mut current = seed.clone();
    for (term, value) in atom.args.iter().zip(tuple) {
        match term {
            Term::Const(expected) if expected != value => return Ok(None),
            Term::Const(_) | Term::Wildcard => {}
            Term::Var(variable) => match current.lookup(variable) {
                Some(existing) if existing != value => return Ok(None),
                Some(_) => {}
                None => current = current.bind(variable.clone(), value.clone()),
            },
            Term::Call { .. } => match evaluate_term(term, &current, prelude)? {
                EvaluatedTerm::Value(expected) if expected != *value => return Ok(None),
                EvaluatedTerm::Value(_) => {}
                EvaluatedTerm::Ungrounded | EvaluatedTerm::NoResult => return Ok(None),
            },
        }
    }

    Ok(Some(current))
}

#[cfg(test)]
fn evaluate_term(term: &Term, seed: &Substitution, prelude: &Prelude) -> Result<EvaluatedTerm> {
    match term {
        Term::Const(value) => Ok(EvaluatedTerm::Value(value.clone())),
        Term::Var(variable) => Ok(seed
            .lookup(variable)
            .cloned()
            .map(EvaluatedTerm::Value)
            .unwrap_or(EvaluatedTerm::Ungrounded)),
        Term::Wildcard => Ok(EvaluatedTerm::Ungrounded),
        Term::Call { name, args } => {
            let [left, right] = args.as_slice() else {
                return Err(Error::BuiltinArityMismatch {
                    name: name.clone(),
                    expected: 2,
                    found: args.len(),
                });
            };
            let left = evaluate_term(left, seed, prelude)?;
            let right = evaluate_term(right, seed, prelude)?;

            match (left, right) {
                (EvaluatedTerm::NoResult, _) | (_, EvaluatedTerm::NoResult) => {
                    Ok(EvaluatedTerm::NoResult)
                }
                (EvaluatedTerm::Ungrounded, _) | (_, EvaluatedTerm::Ungrounded) => {
                    Ok(EvaluatedTerm::Ungrounded)
                }
                (EvaluatedTerm::Value(left), EvaluatedTerm::Value(right)) => {
                    let Some(operator) = prelude.operator(name) else {
                        return Err(Error::UnsupportedBuiltin { name: name.clone() });
                    };
                    match operator.evaluate(&left, &right) {
                        OperatorOutcome::Value(value) => Ok(EvaluatedTerm::Value(value)),
                        OperatorOutcome::NoResult => Ok(EvaluatedTerm::NoResult),
                    }
                }
            }
        }
    }
}

fn flatten_chunks<T>(chunks: Vec<Vec<T>>) -> Vec<T> {
    let total_len = chunks.iter().map(Vec::len).sum();
    let mut values = Vec::with_capacity(total_len);
    for mut chunk in chunks {
        values.append(&mut chunk);
    }
    values
}

fn flatten_options<T>(values: Vec<Option<T>>) -> Vec<T> {
    values.into_iter().flatten().collect()
}

#[cfg(test)]
mod pipeline_tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use tokio::sync::mpsc;

    use super::BATCH;
    use crate::{
        DatafoxClient, DatafoxConfig, FactEstimate, FactRequest, Result, Storage,
        TaggedTupleStream, TupleStream, Value, finished_stream, parse_query,
    };

    /// `big(N)` for N in 0..BIG, produced lazily; `small(N, N)` for even N;
    /// `tens(N, N % 10)`, only looked up. Records what it was asked for, and when `big` was
    /// done.
    #[derive(Default, Clone)]
    struct Recording {
        events: Arc<Mutex<Vec<String>>>,
        batches: Arc<Mutex<Vec<usize>>>,
    }

    const BIG: i64 = 1000;

    #[async_trait]
    impl Storage for Recording {
        fn estimate_matches(
            &self,
            predicate: &str,
            pattern: &[Option<Value>],
        ) -> Option<FactEstimate> {
            let bound = pattern.iter().any(Option::is_some);
            Some(match (predicate, bound) {
                ("big", _) => FactEstimate::exact(BIG as usize),
                (_, true) => FactEstimate::upper_bound(1),
                // `small` answers only lookups: a scan would be the most expensive.
                (_, false) => FactEstimate::upper_bound(BIG as usize * 2),
            })
        }

        async fn get_facts(&self, request: FactRequest) -> Result<TupleStream> {
            let pattern = request.pattern_options();
            match request.predicate.as_str() {
                "big" => {
                    if let [Some(Value::Integer(n))] = &pattern[..] {
                        let found = (0..BIG).contains(n).then(|| Ok(vec![Value::integer(*n)]));
                        return Ok(finished_stream(found.into_iter().collect()));
                    }
                    let (tx, rx) = mpsc::channel(16);
                    let events = Arc::clone(&self.events);
                    tokio::spawn(async move {
                        for n in 0..BIG {
                            if tx.send(Ok(vec![Value::integer(n)])).await.is_err() {
                                return;
                            }
                        }
                        events.lock().unwrap().push("big done".to_owned());
                    });
                    Ok(rx)
                }
                "tens" => {
                    self.events.lock().unwrap().push("tens asked".to_owned());
                    let found = match &pattern[..] {
                        [Some(Value::Integer(n)), _] if (0..BIG).contains(n) => {
                            vec![Ok(vec![Value::integer(*n), Value::integer(n % 10)])]
                        }
                        _ => Vec::new(),
                    };
                    Ok(finished_stream(found))
                }
                _ => {
                    self.events.lock().unwrap().push("small asked".to_owned());
                    let n = match &pattern[..] {
                        [Some(Value::Integer(n)), None] | [None, Some(Value::Integer(n))] => {
                            Some(*n)
                        }
                        [Some(Value::Integer(a)), Some(Value::Integer(b))] if a == b => Some(*a),
                        _ => None,
                    };
                    let tuples = match n {
                        Some(n) if n % 2 == 0 => {
                            vec![Ok(vec![Value::integer(n), Value::integer(n)])]
                        }
                        _ => Vec::new(),
                    };
                    Ok(finished_stream(tuples))
                }
            }
        }

        async fn get_facts_many(&self, requests: Vec<FactRequest>) -> Result<TaggedTupleStream> {
            self.batches.lock().unwrap().push(requests.len());
            if requests.len() == 1 {
                let mut tuples = self.get_facts(requests.into_iter().next().unwrap()).await?;
                let (tx, rx) = mpsc::channel(16);
                tokio::spawn(async move {
                    while let Some(tuple) = tuples.recv().await {
                        if tx.send(tuple.map(|tuple| (0, tuple))).await.is_err() {
                            return;
                        }
                    }
                });
                return Ok(rx);
            }
            let mut found = Vec::new();
            for (index, request) in requests.into_iter().enumerate() {
                let mut tuples = self.get_facts(request).await?;
                while let Some(tuple) = tuples.recv().await {
                    found.push(tuple.map(|tuple| (index, tuple)));
                }
            }
            Ok(finished_stream(found))
        }
    }

    async fn answers(storage: &Recording) -> Result<usize> {
        let client = DatafoxClient::new(DatafoxConfig::new(storage))?;
        let mut count = 0;
        client
            .stream(&parse_query("big(X), small(X, Y)")?, &mut |_| {
                count += 1;
                Ok(())
            })
            .await?;
        Ok(count)
    }

    #[tokio::test]
    async fn a_clause_s_matches_go_on_before_its_stream_ends() -> Result<()> {
        let storage = Recording::default();
        assert_eq!(answers(&storage).await?, 500);
        let events = storage.events.lock().unwrap().clone();
        let first_small = events.iter().position(|e| e == "small asked").unwrap();
        let big_done = events.iter().position(|e| e == "big done").unwrap();
        assert!(
            first_small < big_done,
            "`small` was asked for while `big` still streamed"
        );
        Ok(())
    }

    #[tokio::test]
    async fn the_clause_the_storage_estimates_smallest_goes_first() -> Result<()> {
        let storage = Recording::default();
        let client = DatafoxClient::new(DatafoxConfig::new(&storage))?;
        let mut found = Vec::new();
        client
            .stream(&parse_query("big(X), small(X, 4)")?, &mut |answer| {
                found.push(answer.lookup("X").cloned());
                Ok(())
            })
            .await?;
        assert_eq!(found, [Some(Value::integer(4))]);
        let events = storage.events.lock().unwrap().clone();
        assert_eq!(events.first().map(String::as_str), Some("small asked"));
        assert!(
            !events.iter().any(|e| e == "big done"),
            "`big` wasn't scanned"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_lookup_is_asked_of_the_store_once() -> Result<()> {
        let storage = Recording::default();
        let client = DatafoxClient::new(DatafoxConfig::new(&storage))?;
        let (mut answers, mut missing) = (0, 0);
        client
            .stream(
                &parse_query("big(X), tens(X, T), small(T, Y), !small(X, Y)")?,
                &mut |_| {
                    answers += 1;
                    Ok(())
                },
            )
            .await?;
        client
            .stream(
                &parse_query("big(X), tens(X, T), !small(T, T)")?,
                &mut |_| {
                    missing += 1;
                    Ok(())
                },
            )
            .await?;
        // `small(T, Y)` for the even T, but not `small(X, Y)` for the X in 0..10.
        assert_eq!(answers, 500 - 5);
        assert_eq!(missing, 500);
        let events = storage.events.lock().unwrap().clone();
        let asked = |what: &str| events.iter().filter(|e| *e == what).count();
        // Each query asks `tens` once per X; `small(T, ..)`, positive or negated, once
        // per T; `!small(X, Y)` once per X with an even T.
        assert_eq!(asked("tens asked"), 2 * BIG as usize);
        assert_eq!(asked("small asked"), 10 + 500 + 10);
        Ok(())
    }

    #[tokio::test]
    async fn lookups_are_asked_for_a_batch_at_a_time() -> Result<()> {
        let storage = Recording::default();
        answers(&storage).await?;
        let batches = storage.batches.lock().unwrap().clone();
        // One request for all of `big`, then `small`'s lookups, BATCH at a time.
        assert_eq!(batches[0], 1);
        assert_eq!(batches[1..].iter().sum::<usize>(), BIG as usize);
        assert!(batches[1..].iter().all(|&n| n <= BATCH));
        assert_eq!(batches.len() - 1, (BIG as usize).div_ceil(BATCH));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{Evaluator, SubstitutionStream};
    use crate::{
        BinaryOperator, Clause, DatafoxClient, DatafoxConfig, InMemoryStorage, OperatorOutcome,
        Prelude, Query, Result, Universe, Value, parse_query,
    };

    async fn collect_results(
        mut stream: SubstitutionStream,
    ) -> crate::Result<Vec<crate::Substitution>> {
        let mut results = Vec::new();
        while let Some(result) = stream.recv().await {
            results.push(result?);
        }
        Ok(results)
    }

    #[tokio::test]
    async fn evaluator_streams_single_goal_matches() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "spotify:displayName".to_string(),
            vec![
                vec![Value::from("spotify:album:2112"), Value::from("2112")],
                vec![Value::from("spotify:album:signals"), Value::from("Signals")],
            ],
        )]));
        let atom = crate::atom!(
            "spotify:displayName",
            vec![crate::var!("Album"), crate::lit!(Value::from("2112"))]
        );

        let results =
            collect_results(Evaluator::<InMemoryStorage>::query(&universe, &atom).await?).await?;

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].lookup("Album"),
            Some(&Value::from("spotify:album:2112"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_can_run_parsed_single_goal_queries() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![vec![Value::integer(1), Value::integer(2)]],
        )]));
        let query = parse_query("edge(X, 2)")?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(1)));
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_streams_multi_goal_conjunctive_matches() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([
            (
                "spotify:byArtist".to_string(),
                vec![
                    vec![
                        Value::from("spotify:album:2112"),
                        Value::from("spotify:artist:rush"),
                    ],
                    vec![
                        Value::from("spotify:album:fragile"),
                        Value::from("spotify:artist:yes"),
                    ],
                ],
            ),
            (
                "spotify:displayName".to_string(),
                vec![
                    vec![Value::from("spotify:artist:rush"), Value::from("Rush")],
                    vec![Value::from("spotify:artist:yes"), Value::from("Yes")],
                ],
            ),
        ]));
        let query = Query::multi(vec![
            Clause::atom(crate::atom!(
                "spotify:byArtist",
                vec![crate::var!("Album"), crate::var!("Artist")]
            )),
            Clause::atom(crate::atom!(
                "spotify:displayName",
                vec![crate::var!("Artist"), crate::lit!(Value::from("Rush"))]
            )),
        ])?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].lookup("Album"),
            Some(&Value::from("spotify:album:2112"))
        );
        assert_eq!(
            results[0].lookup("Artist"),
            Some(&Value::from("spotify:artist:rush"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_streams_empty_results_for_unsatisfied_multi_goal_queries() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::integer(2), Value::integer(3)],
            ],
        )]));
        let query = Query::multi(vec![
            Clause::atom(crate::atom!(
                "edge",
                vec![crate::var!("X"), crate::var!("Y")]
            )),
            Clause::atom(crate::atom!(
                "edge",
                vec![crate::var!("Y"), crate::lit!(Value::integer(99))]
            )),
        ])?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert!(results.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_supports_safe_negation() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([
            (
                "person".to_string(),
                vec![vec![Value::string("geddy")], vec![Value::string("alex")]],
            ),
            ("bassist".to_string(), vec![vec![Value::string("geddy")]]),
        ]));
        let query = parse_query(r#"person(Name), !bassist(Name)"#)?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("Name"), Some(&Value::string("alex")));
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_requires_negated_variables_to_be_bound() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::new());
        let query = Query::multi(vec![Clause::negated(crate::atom!(
            "edge",
            vec![crate::var!("X"), crate::var!("Y")]
        ))])?;

        let error = match Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await {
            Ok(mut stream) => match stream.recv().await {
                Some(Err(error)) => error,
                other => panic!("expected ungrounded negation, got {other:?}"),
            },
            Err(error) => error,
        };

        assert_eq!(
            error,
            crate::Error::UngroundedBuiltin {
                name: "!edge".to_string(),
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_filters_results_with_infix_comparison_builtins() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "gcal:startedAt".to_string(),
            vec![
                vec![
                    Value::string("gcal:event:one"),
                    Value::string("2026-01-01 22:00:00"),
                ],
                vec![
                    Value::string("gcal:event:two"),
                    Value::string("2026-01-03 08:00:00"),
                ],
            ],
        )]));
        let query = parse_query(
            "gcal:startedAt(Event, Start), Start > \"2026-01-01\", Start < \"2026-01-02\"",
        )?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].lookup("Event"),
            Some(&Value::string("gcal:event:one"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_supports_equality_builtins() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(1), Value::integer(1)],
                vec![Value::integer(1), Value::integer(2)],
            ],
        )]));
        let query = parse_query("edge(X, Y), X = Y")?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(1)));
        assert_eq!(results[0].lookup("Y"), Some(&Value::integer(1)));
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_supports_not_equal() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "edge".to_string(),
            vec![
                vec![Value::integer(1), Value::integer(1)],
                vec![Value::integer(1), Value::integer(2)],
                vec![Value::string("a"), Value::integer(1)],
            ],
        )]));
        let query = parse_query("edge(X, Y), X != Y")?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(1)));
        assert_eq!(results[0].lookup("Y"), Some(&Value::integer(2)));
        assert_eq!(results[1].lookup("X"), Some(&Value::string("a")));
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_supports_named_string_builtins() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "spotify:displayName".to_string(),
            vec![
                vec![Value::string("spotify:artist:rush"), Value::string("Rush")],
                vec![Value::string("spotify:artist:yes"), Value::string("Yes")],
            ],
        )]));
        let query = parse_query(
            r#"spotify:displayName(Artist, Name), startsWith(Name, "Ru"), endsWith(Name, "sh"), contains(Name, "us"), matchesRegex(Name, "^R.*h$")"#,
        )?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].lookup("Artist"),
            Some(&Value::string("spotify:artist:rush"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_supports_negative_named_string_builtins() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "displayName".to_string(),
            vec![
                vec![Value::string("rush"), Value::string("Rush")],
                vec![Value::string("yes"), Value::string("Yes")],
            ],
        )]));
        let query = parse_query(
            r#"displayName(Artist, Name), notStartsWith(Name, "Ru"), notEndsWith(Name, "sh"), notContains(Name, "us"), notMatchesRegex(Name, "^R")"#,
        )?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("Artist"), Some(&Value::string("yes")));
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_supports_temporal_alias_builtins() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::from_facts([(
            "gcal:startedAt".to_string(),
            vec![
                vec![
                    Value::string("gcal:event:one"),
                    Value::string("2026-01-01 22:00:00"),
                ],
                vec![
                    Value::string("gcal:event:two"),
                    Value::string("2026-01-03 08:00:00"),
                ],
            ],
        )]));
        let query = parse_query(
            r#"gcal:startedAt(Event, Start), after(Start, "2026-01-01"), before(Start, "2026-01-02")"#,
        )?;

        let results =
            collect_results(Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await?)
                .await?;

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].lookup("Event"),
            Some(&Value::string("gcal:event:one"))
        );
        Ok(())
    }

    #[test]
    fn evaluator_supports_default_arithmetic_operators() -> Result<()> {
        let storage = InMemoryStorage::from_facts([(
            "value".to_string(),
            vec![
                vec![Value::integer(1)],
                vec![Value::integer(2)],
                vec![Value::integer(3)],
            ],
        )]);
        let query = parse_query("value(X), (X + 1) = 4, (X * 2) > 5, (X - 1) = 2, (X / 1) = 3")?;

        let results = DatafoxClient::new(DatafoxConfig::new(&storage))?
            .eval(&query)?
            .collect::<Vec<_>>();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(3)));
        Ok(())
    }

    #[test]
    fn evaluator_exposes_plan_and_eval_plan() -> Result<()> {
        let storage = InMemoryStorage::from_facts([(
            "value".to_string(),
            vec![vec![Value::integer(1)], vec![Value::integer(2)]],
        )]);
        let datafox = DatafoxClient::new(DatafoxConfig::new(&storage))?;
        let query = parse_query("value(X), X > 1")?;
        let plan = datafox.plan(&query)?;

        let results = datafox.eval_plan(&plan)?.collect::<Vec<_>>();

        assert_eq!(plan.variable_names().collect::<Vec<_>>(), vec!["X"]);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(2)));
        Ok(())
    }

    #[test]
    fn planner_orders_relations_after_their_required_facts() -> Result<()> {
        let storage = InMemoryStorage::from_facts([(
            "value".to_string(),
            vec![vec![Value::integer(1)], vec![Value::integer(2)]],
        )]);
        let query = parse_query("X > 1, value(X)")?;

        let results = DatafoxClient::new(DatafoxConfig::new(&storage))?
            .eval(&query)?
            .collect::<Vec<_>>();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(2)));
        Ok(())
    }

    #[test]
    fn planner_rejects_queries_with_no_safe_ordering() -> Result<()> {
        let storage = InMemoryStorage::new();
        let query = Query::multi(vec![Clause::builtin(
            ">",
            vec![crate::var!("X"), crate::lit!(Value::integer(1))],
        )])?;

        let error = match DatafoxClient::new(DatafoxConfig::new(&storage))?.plan(&query) {
            Ok(_) => panic!("unsafe query"),
            Err(error) => error,
        };

        assert_eq!(
            error,
            crate::Error::UngroundedBuiltin {
                name: ">".to_string(),
            }
        );
        Ok(())
    }

    #[test]
    fn arithmetic_operators_treat_divide_by_zero_as_no_result() -> Result<()> {
        let storage =
            InMemoryStorage::from_facts([("value".to_string(), vec![vec![Value::integer(2)]])]);
        let query = parse_query("value(X), (X / 0) = 1")?;

        let results = DatafoxClient::new(DatafoxConfig::new(&storage))?
            .eval(&query)?
            .collect::<Vec<_>>();

        assert!(results.is_empty());
        Ok(())
    }

    #[test]
    fn evaluator_can_read_facts_from_the_prelude() -> Result<()> {
        let storage = InMemoryStorage::from_facts([(
            "value".to_string(),
            vec![
                vec![Value::integer(1)],
                vec![Value::integer(2)],
                vec![Value::integer(3)],
            ],
        )]);
        let prelude = Prelude::new().with_fact("threshold", vec![Value::integer(2)]);
        let query = parse_query("value(X), threshold(T), X > T")?;

        let results = DatafoxClient::new(DatafoxConfig::new(&storage).with_prelude(prelude))?
            .eval(&query)?
            .collect::<Vec<_>>();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(3)));
        assert_eq!(results[0].lookup("T"), Some(&Value::integer(2)));
        Ok(())
    }

    #[test]
    fn evaluator_can_use_custom_prelude_operators() -> Result<()> {
        let storage = InMemoryStorage::from_facts([(
            "value".to_string(),
            vec![vec![Value::integer(2)], vec![Value::integer(3)]],
        )]);
        let prelude =
            Prelude::new().with_operator(BinaryOperator::new("plusTen", |left, right| {
                match (left, right) {
                    (Value::Integer(left), Value::Integer(right)) => {
                        OperatorOutcome::Value(Value::integer(left + right + 10))
                    }
                    _ => OperatorOutcome::NoResult,
                }
            }));
        let query = parse_query("value(X), (X plusTen 1) = 14")?;

        let results = DatafoxClient::new(DatafoxConfig::new(&storage).with_prelude(prelude))?
            .eval(&query)?
            .collect::<Vec<_>>();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(3)));
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_requires_ground_builtin_arguments() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::new());
        let query = Query::multi(vec![Clause::builtin(
            "gt",
            vec![
                crate::var!("Start"),
                crate::lit!(Value::string("2026-01-01")),
            ],
        )])?;

        let error = match Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await {
            Ok(mut stream) => match stream.recv().await {
                Some(Err(error)) => error,
                other => panic!("expected ungrounded builtin error, got {other:?}"),
            },
            Err(error) => error,
        };

        assert_eq!(
            error,
            crate::Error::UngroundedBuiltin {
                name: "gt".to_string(),
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn planned_evaluator_matches_source_order_reference_for_safe_queries() -> Result<()> {
        let storage = InMemoryStorage::from_facts([
            (
                "edge".to_string(),
                vec![
                    vec![Value::integer(1), Value::integer(2)],
                    vec![Value::integer(2), Value::integer(3)],
                    vec![Value::integer(3), Value::integer(4)],
                ],
            ),
            (
                "name".to_string(),
                vec![
                    vec![Value::integer(2), Value::string("rush")],
                    vec![Value::integer(3), Value::string("yes")],
                ],
            ),
        ]);
        let query = parse_query(r#"edge(X, Y), name(Y, Name), contains(Name, "s"), Y > 1"#)?;

        let planned = DatafoxClient::new(DatafoxConfig::new(&storage))?
            .eval(&query)?
            .collect::<Vec<_>>();
        let reference = collect_results(
            Evaluator::<InMemoryStorage>::evaluate(&Universe::new(storage), &query).await?,
        )
        .await?;

        assert_eq!(
            normalize_substitutions(planned),
            normalize_substitutions(reference)
        );
        Ok(())
    }

    #[tokio::test]
    async fn evaluator_rejects_unknown_builtins() -> Result<()> {
        let universe = Universe::new(InMemoryStorage::new());
        let query = Query::multi(vec![Clause::builtin(
            "bogusBuiltin",
            vec![
                crate::lit!(Value::string("hello")),
                crate::lit!(Value::string("ell")),
            ],
        )])?;

        let error = match Evaluator::<InMemoryStorage>::evaluate(&universe, &query).await {
            Ok(mut stream) => match stream.recv().await {
                Some(Err(error)) => error,
                other => panic!("expected unsupported builtin error, got {other:?}"),
            },
            Err(error) => error,
        };

        assert_eq!(
            error,
            crate::Error::UnsupportedBuiltin {
                name: "bogusBuiltin".to_string(),
            }
        );
        Ok(())
    }

    #[test]
    fn parallel_evaluator_matches_serial_for_atoms_negation_and_builtins() -> Result<()> {
        let persons = (0..3_000)
            .map(|id| vec![Value::integer(id), Value::string(format!("node-{id}"))])
            .collect::<Vec<_>>();
        let banned = (0..3_000)
            .filter(|id| id % 2 == 0)
            .map(|id| vec![Value::integer(id)])
            .collect::<Vec<_>>();
        let storage = InMemoryStorage::from_facts([
            ("person".to_string(), persons),
            ("banned".to_string(), banned),
        ]);
        let query = parse_query(r#"person(Id, Name), !banned(Id), contains(Name, "1")"#)?;

        let sequential = DatafoxClient::new(DatafoxConfig::new(&storage))?
            .eval(&query)?
            .collect::<Vec<_>>();
        let parallel = DatafoxClient::new(DatafoxConfig::new(&storage).parallel())?
            .eval(&query)?
            .collect::<Vec<_>>();

        assert!(!parallel.is_empty());
        assert_eq!(
            normalize_substitutions(sequential),
            normalize_substitutions(parallel)
        );
        Ok(())
    }

    fn normalize_substitutions(
        mut substitutions: Vec<crate::Substitution>,
    ) -> Vec<Vec<(String, Value)>> {
        let mut normalized = substitutions
            .drain(..)
            .map(|substitution| {
                substitution
                    .bindings()
                    .map(|(name, value)| (name.to_string(), value.clone()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        normalized.sort();
        normalized
    }

    proptest! {
        #[test]
        fn evaluator_never_panics_on_parser_output(source in "[A-Za-z0-9_():,;!<>=\\\"' ?.-]{0,256}") {
            if let Ok(queries) = crate::parse_queries(&source) {
                let storage = InMemoryStorage::from_facts([
                    (
                        "edge".to_string(),
                        vec![
                            vec![Value::integer(1), Value::integer(2)],
                            vec![Value::integer(2), Value::integer(3)],
                            vec![Value::integer(3), Value::integer(3)],
                        ],
                    ),
                    (
                        "displayName".to_string(),
                        vec![
                            vec![Value::string("rush"), Value::string("Rush")],
                            vec![Value::string("yes"), Value::string("Yes")],
                        ],
                    ),
                    (
                        "text".to_string(),
                        vec![
                            vec![Value::string("node-1"), Value::string("dbg!")],
                            vec![Value::string("node-2"), Value::string("println!")],
                        ],
                    ),
                ]);

                let datafox = DatafoxClient::new(DatafoxConfig::new(&storage)).expect("datafox");
                for query in queries.into_iter().take(16) {
                    let _ = datafox.eval(&query);
                }
            }
        }
    }
}
