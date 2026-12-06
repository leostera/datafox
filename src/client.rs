use std::collections::BTreeMap;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use serde::{Deserialize, Serialize};

use crate::body::Body;
use crate::compiled::{Compiled, CompiledProgram, Planning, compile_query};
use crate::evaluator::{Answer, Evaluator, eval_plan_streaming, stream_plan};
#[cfg(feature = "gpu")]
use crate::gpu::GpuAccelerator;
use crate::{
    Error, Evaluation, EvaluationStrategy, FactStore, InMemoryStorage,
    PREPARED_QUERY_FORMAT_VERSION, Plan, Planner, Prelude, PreparedQuery, Program, Query, Result,
    Storage, Value,
};

#[derive(Clone, Default)]
pub struct DatafoxEnvironment {
    prelude: Prelude,
    prepared_query_storage: Option<Arc<dyn PreparedQueryStorage>>,
    /// The programs it compiled, with a planning cache: each is compiled once.
    compiled: Option<Arc<Compiled>>,
    /// Optional GPU compute accelerator shared across evaluations in this environment.
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<GpuAccelerator>>,
}

impl std::fmt::Debug for DatafoxEnvironment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("DatafoxEnvironment");
        debug
            .field("prelude", &self.prelude)
            .field(
                "prepared_query_storage",
                &self.prepared_query_storage.is_some(),
            )
            .field("compiled", &self.compiled.is_some());
        #[cfg(feature = "gpu")]
        debug.field("gpu", &self.gpu);
        debug.finish()
    }
}

impl DatafoxEnvironment {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn builder() -> DatafoxEnvironmentBuilder {
        DatafoxEnvironmentBuilder::default()
    }

    pub fn prepare(&self, query: &Query) -> Result<Arc<PreparedQuery>> {
        if let Some(storage) = &self.prepared_query_storage {
            let key = PreparedQueryKey::new(query.clone());
            if let Some(prepared) = storage.get(&key)? {
                prepared.validate_for_prelude(&self.prelude)?;
                return Ok(prepared);
            }

            let prepared = Arc::new(self.prepare_uncached(query)?);
            storage.insert(key, Arc::clone(&prepared))?;
            return Ok(prepared);
        }

        Ok(Arc::new(self.prepare_uncached(query)?))
    }

    pub fn client<'store, S: ?Sized>(
        &self,
        mut config: DatafoxConfig<'store, S>,
    ) -> Result<DatafoxClient<'store, S>> {
        config.environment = self.clone();
        DatafoxClient::new(config)
    }

    pub fn prelude(&self) -> &Prelude {
        &self.prelude
    }

    /// Returns the attached GPU accelerator, if configured.
    #[cfg(feature = "gpu")]
    pub fn gpu(&self) -> Option<&GpuAccelerator> {
        self.gpu.as_deref()
    }

    /// `program`, compiled: once, with a planning cache.
    pub(crate) fn compiled(&self, program: &Program) -> Result<Arc<CompiledProgram>> {
        let prepare = |query: &Query| self.prepare(query);
        let planning = Planning {
            prelude: &self.prelude,
            prepare: &prepare,
        };
        match &self.compiled {
            Some(compiled) => compiled.program(planning, program),
            None => Ok(Arc::new(CompiledProgram::new(planning, program)?)),
        }
    }

    /// `query`'s body, compiled: once, with a planning cache.
    pub(crate) fn compiled_query(&self, query: &Query) -> Result<Arc<Body>> {
        let prepare = |query: &Query| self.prepare(query);
        let planning = Planning {
            prelude: &self.prelude,
            prepare: &prepare,
        };
        match &self.compiled {
            Some(compiled) => compiled.query(planning, query),
            None => Ok(Arc::new(compile_query(planning, query)?)),
        }
    }

    fn set_prepared_query_storage(&mut self, storage: Arc<dyn PreparedQueryStorage>) {
        self.prepared_query_storage = Some(storage);
        self.compiled = Some(Arc::default());
    }

    fn prepare_uncached(&self, query: &Query) -> Result<PreparedQuery> {
        Planner::for_prelude(&self.prelude).plan(query)
    }
}

#[derive(Default, Debug)]
pub struct DatafoxEnvironmentBuilder {
    environment: DatafoxEnvironment,
}

impl DatafoxEnvironmentBuilder {
    pub fn with_prelude(mut self, prelude: Prelude) -> Self {
        self.environment.prelude = prelude;
        self
    }

    pub fn with_prepared_query_storage<S>(mut self, storage: S) -> Self
    where
        S: PreparedQueryStorage + 'static,
    {
        self.environment
            .set_prepared_query_storage(Arc::new(storage));
        self
    }

    pub fn with_planning_cache(self, planning_cache: PlanningCache) -> Self {
        self.with_prepared_query_storage(planning_cache)
    }

    /// Attaches a pre-initialized [`GpuAccelerator`] to accelerate eligible dense recursive
    /// strata on the GPU.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, gpu: Arc<GpuAccelerator>) -> Self {
        self.environment.gpu = Some(gpu);
        self
    }

    /// Initializes the default [`GpuAccelerator`] and attaches it to the environment.
    ///
    /// # Errors
    /// Returns [`Error::Gpu`] if no compatible GPU adapter is found or shader compilation fails.
    #[cfg(feature = "gpu")]
    pub fn try_with_gpu(self) -> Result<Self> {
        let gpu = Arc::new(GpuAccelerator::new()?);
        Ok(self.with_gpu(gpu))
    }

    pub fn build(self) -> DatafoxEnvironment {
        self.environment
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PreparedQueryKey {
    format_version: u32,
    query: Query,
}

impl PreparedQueryKey {
    pub fn new(query: Query) -> Self {
        Self {
            format_version: PREPARED_QUERY_FORMAT_VERSION,
            query,
        }
    }

    pub fn format_version(&self) -> u32 {
        self.format_version
    }

    pub fn query(&self) -> &Query {
        &self.query
    }
}

pub trait PreparedQueryStorage: Send + Sync {
    fn get(&self, key: &PreparedQueryKey) -> Result<Option<Arc<PreparedQuery>>>;

    fn insert(&self, key: PreparedQueryKey, prepared: Arc<PreparedQuery>) -> Result<()>;
}

/// Prepared queries in memory, shared: read at once by every evaluation using them.
#[derive(Clone, Debug, Default)]
pub struct InMemoryPreparedQueryStorage {
    inner: Arc<RwLock<BTreeMap<PreparedQueryKey, Arc<PreparedQuery>>>>,
}

pub type PlanningCache = InMemoryPreparedQueryStorage;

impl InMemoryPreparedQueryStorage {
    pub fn unbounded() -> Self {
        Self::default()
    }

    pub fn len(&self) -> Result<usize> {
        Ok(self.read()?.len())
    }

    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.read()?.is_empty())
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, PreparedQueries>> {
        self.inner.read().map_err(poisoned)
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, PreparedQueries>> {
        self.inner.write().map_err(poisoned)
    }
}

type PreparedQueries = BTreeMap<PreparedQueryKey, Arc<PreparedQuery>>;

fn poisoned(error: impl std::fmt::Display) -> Error {
    Error::PreparedQueryStorage {
        message: format!("prepared query storage lock poisoned: {error}"),
    }
}

impl PreparedQueryStorage for InMemoryPreparedQueryStorage {
    fn get(&self, key: &PreparedQueryKey) -> Result<Option<Arc<PreparedQuery>>> {
        Ok(self.read()?.get(key).cloned())
    }

    fn insert(&self, key: PreparedQueryKey, prepared: Arc<PreparedQuery>) -> Result<()> {
        self.write()?.entry(key).or_insert(prepared);
        Ok(())
    }
}

pub struct DatafoxConfig<'store, S: ?Sized = crate::InMemoryStorage> {
    storage: &'store S,
    environment: DatafoxEnvironment,
    strategy: EvaluationStrategy,
    threads: Option<usize>,
}

impl<S: ?Sized> std::fmt::Debug for DatafoxConfig<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DatafoxConfig")
            .field("environment", &self.environment)
            .field("strategy", &self.strategy)
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

impl<'store, S: ?Sized> DatafoxConfig<'store, S> {
    pub fn new(storage: &'store S) -> Self {
        Self {
            storage,
            environment: DatafoxEnvironment::new(),
            strategy: EvaluationStrategy::Serial,
            threads: None,
        }
    }

    pub fn with_environment(mut self, environment: DatafoxEnvironment) -> Self {
        self.environment = environment;
        self
    }

    pub fn with_prelude(mut self, prelude: Prelude) -> Self {
        self.environment.prelude = prelude;
        self
    }

    pub fn with_prepared_query_storage<P>(mut self, storage: P) -> Self
    where
        P: PreparedQueryStorage + 'static,
    {
        self.environment
            .set_prepared_query_storage(Arc::new(storage));
        self
    }

    pub fn with_planning_cache(self, planning_cache: PlanningCache) -> Self {
        self.with_prepared_query_storage(planning_cache)
    }

    pub fn serial(mut self) -> Self {
        self.strategy = EvaluationStrategy::Serial;
        self
    }

    pub fn parallel(mut self) -> Self {
        self.strategy = EvaluationStrategy::parallel_default();
        self
    }

    pub fn seed_threshold(mut self, seed_threshold: usize) -> Self {
        self.strategy = EvaluationStrategy::Parallel { seed_threshold };
        self
    }

    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }
}

pub struct DatafoxClient<'store, S: ?Sized = crate::InMemoryStorage> {
    storage: &'store S,
    environment: DatafoxEnvironment,
    strategy: EvaluationStrategy,
    threads: Option<usize>,
}

impl<S: ?Sized> std::fmt::Debug for DatafoxClient<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DatafoxClient")
            .field("environment", &self.environment)
            .field("strategy", &self.strategy)
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

impl<'store, S: ?Sized> DatafoxClient<'store, S> {
    pub fn new(config: DatafoxConfig<'store, S>) -> Result<Self> {
        Ok(Self {
            storage: config.storage,
            environment: config.environment,
            strategy: config.strategy,
            threads: config.threads,
        })
    }

    pub fn from_store(storage: &'store S) -> Result<Self> {
        Self::new(DatafoxConfig::new(storage))
    }

    pub fn planner(&self) -> Planner<'_, S>
    where
        S: FactStore,
    {
        Planner::new(self.storage, &self.environment.prelude)
    }

    pub fn prepare(&self, query: &Query) -> Result<Arc<PreparedQuery>> {
        self.environment.prepare(query)
    }

    pub fn plan(&self, query: &Query) -> Result<Plan> {
        Ok((*self.prepare(query)?).clone())
    }

    pub fn eval(&self, query: &Query) -> Result<Evaluation>
    where
        S: FactStore,
    {
        if self.strategy == EvaluationStrategy::Serial {
            let body = self.environment.compiled_query(query)?;
            if let Some(facts) = self.storage.numbered() {
                return crate::dense::evaluate_query(&body, &self.environment.prelude, facts);
            }
            return self.evaluator()?.eval_body(&body);
        }
        let prepared = self.prepare(query)?;
        self.eval_prepared(&prepared)
    }

    fn evaluator(&self) -> Result<Evaluator<'store, S>>
    where
        S: FactStore,
    {
        Evaluator::new(
            self.storage,
            self.environment.prelude.clone(),
            self.strategy,
            self.threads,
        )
    }

    pub fn eval_prepared(&self, prepared: &PreparedQuery) -> Result<Evaluation>
    where
        S: FactStore,
    {
        self.evaluator()?.eval_plan(prepared)
    }

    pub fn eval_plan(&self, plan: &Plan) -> Result<Evaluation>
    where
        S: FactStore,
    {
        self.eval_prepared(plan)
    }

    pub async fn eval_streaming(&self, query: &Query) -> Result<Evaluation>
    where
        S: Storage,
    {
        let prepared = self.prepare(query)?;
        self.eval_prepared_streaming(&prepared).await
    }

    pub async fn eval_prepared_streaming(&self, prepared: &PreparedQuery) -> Result<Evaluation>
    where
        S: Storage,
    {
        eval_plan_streaming(self.storage, &self.environment.prelude, prepared).await
    }

    pub async fn eval_plan_streaming(&self, plan: &Plan) -> Result<Evaluation>
    where
        S: Storage,
    {
        self.eval_prepared_streaming(plan).await
    }

    /// Answers `query` over the storage, handing each answer to `answer` as it's found: what
    /// the evaluation holds at once is bounded, not the answers' number or the relations'
    /// sizes.
    ///
    /// # Errors
    /// If the query can't be planned, the storage fails, or `answer` does.
    pub async fn stream(&self, query: &Query, answer: &mut Answer<'_>) -> Result<()>
    where
        S: Storage,
    {
        let estimator = |predicate: &str, pattern: &[Option<Value>]| {
            self.storage
                .estimate_matches(predicate, pattern)
                .map_or(0, |estimate| estimate.rows)
        };
        let prepared = Planner::<InMemoryStorage>::for_prelude(&self.environment.prelude)
            .with_estimator(&estimator)
            .plan(query)?;
        stream_plan(self.storage, &self.environment.prelude, &prepared, answer).await
    }

    pub fn environment(&self) -> &DatafoxEnvironment {
        &self.environment
    }

    pub fn strategy(&self) -> EvaluationStrategy {
        self.strategy
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use tokio::sync::mpsc;

    use crate::{
        DatafoxClient, DatafoxConfig, DatafoxEnvironment, FactRequest, FactTuple,
        InMemoryPreparedQueryStorage, InMemoryStorage, PreparedQueryKey, Result, Storage,
        TupleStream, Value, matches_pattern, parse_query,
    };

    #[test]
    fn prepared_query_storage_reuses_prepared_queries() -> Result<()> {
        let prepared_query_storage = InMemoryPreparedQueryStorage::unbounded();
        let environment = DatafoxEnvironment::builder()
            .with_prepared_query_storage(prepared_query_storage.clone())
            .build();
        let query = parse_query("value(X), X > 1")?;

        let first = environment.prepare(&query)?;
        let second = environment.prepare(&query)?;

        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(prepared_query_storage.len()?, 1);
        Ok(())
    }

    #[test]
    fn prepared_query_keys_are_serializable() -> Result<()> {
        let query = parse_query("value(X), X > 1")?;
        let key = PreparedQueryKey::new(query);

        let encoded = serde_json::to_string(&key).expect("encoded key");
        let decoded: PreparedQueryKey = serde_json::from_str(&encoded).expect("decoded key");

        assert_eq!(decoded, key);
        Ok(())
    }

    #[test]
    fn eval_and_eval_prepared_match() -> Result<()> {
        let storage = InMemoryStorage::from_facts([(
            "value".to_string(),
            vec![vec![Value::integer(1)], vec![Value::integer(2)]],
        )]);
        let environment = DatafoxEnvironment::builder()
            .with_prepared_query_storage(InMemoryPreparedQueryStorage::unbounded())
            .build();
        let datafox =
            DatafoxClient::new(DatafoxConfig::new(&storage).with_environment(environment))?;
        let query = parse_query("value(X), X > 1")?;
        let prepared = datafox.prepare(&query)?;

        let direct = datafox.eval(&query)?.collect::<Vec<_>>();
        let prepared = datafox.eval_prepared(&prepared)?.collect::<Vec<_>>();

        assert_eq!(direct, prepared);
        Ok(())
    }

    #[derive(Clone)]
    struct StreamingOnlyStorage {
        facts: Vec<FactTuple>,
        requests: Arc<Mutex<Vec<FactRequest>>>,
    }

    #[async_trait]
    impl Storage for StreamingOnlyStorage {
        async fn get_facts(&self, request: FactRequest) -> Result<TupleStream> {
            self.requests
                .lock()
                .expect("requests lock")
                .push(request.clone());
            let pattern = request.pattern_options();
            let (tx, rx) = mpsc::channel(4);
            if request.predicate == "value" {
                for tuple in &self.facts {
                    if matches_pattern(&pattern, tuple) {
                        tx.send(Ok(tuple.clone())).await.expect("receiver is open");
                    }
                }
            }
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn eval_streaming_uses_storage_trait_without_fact_store() -> Result<()> {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let storage = StreamingOnlyStorage {
            facts: vec![vec![Value::integer(1)], vec![Value::integer(2)]],
            requests: Arc::clone(&requests),
        };
        let datafox = DatafoxClient::new(DatafoxConfig::new(&storage))?;
        let query = parse_query("value(X), X > 1")?;

        let results = datafox.eval_streaming(&query).await?.collect::<Vec<_>>();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].lookup("X"), Some(&Value::integer(2)));
        let requests = requests.lock().expect("requests lock");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].predicate, "value");
        assert_eq!(requests[0].pattern_options(), vec![None]);
        assert_eq!(requests[0].hints.role, crate::AtomRole::Positive);
        Ok(())
    }
}
