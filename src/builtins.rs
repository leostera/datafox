use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use regex::Regex;
use rustc_hash::FxHashMap;

use crate::{FactTuple, InMemoryStorage, Value};

type BinaryRelationFn = dyn Fn(&Value, &Value) -> RelationOutcome + Send + Sync;
type BinaryOperatorFn = dyn Fn(&Value, &Value) -> OperatorOutcome + Send + Sync;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationOutcome {
    Match,
    NoMatch,
}

impl RelationOutcome {
    pub fn from_bool(matches: bool) -> Self {
        if matches { Self::Match } else { Self::NoMatch }
    }

    pub fn is_match(self) -> bool {
        matches!(self, Self::Match)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OperatorOutcome {
    Value(Value),
    NoResult,
}

impl OperatorOutcome {
    pub fn value(value: impl Into<Value>) -> Self {
        Self::Value(value.into())
    }

    pub fn no_result() -> Self {
        Self::NoResult
    }
}

impl std::fmt::Debug for BinaryRelation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BinaryRelation")
            .field("name", &self.name)
            .field("known", &self.known)
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub struct BinaryRelation {
    name: String,
    relation: Arc<BinaryRelationFn>,
    /// What the relation is known to be, if it's one of the default prelude's that a
    /// body is compiled to run without calling it.
    known: Known,
}

/// A default relation a compiled body runs itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Known {
    Opaque,
    /// Holds exactly when its arguments are the same value: `=` and `eq`. A body may look
    /// an atom up by it instead of testing after it.
    Equality,
    /// Holds exactly when its arguments are different values: `!=`.
    Inequality,
    /// `matchesRegex` (`negated: false`) or `notMatchesRegex`: whether a string matches a
    /// pattern. A body compiles a constant pattern once.
    Regex {
        negated: bool,
    },
    /// `startsWith` (`negated: false`) or `notStartsWith`.
    StartsWith {
        negated: bool,
    },
    /// `endsWith` (`negated: false`) or `notEndsWith`.
    EndsWith {
        negated: bool,
    },
    /// `contains` (`negated: false`) or `notContains`.
    Contains {
        negated: bool,
    },
}

impl BinaryRelation {
    pub fn new(
        name: impl Into<String>,
        relation: impl Fn(&Value, &Value) -> RelationOutcome + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            relation: Arc::new(relation),
            known: Known::Opaque,
        }
    }

    fn known(self, known: Known) -> Self {
        Self { known, ..self }
    }

    pub(crate) fn kind(&self) -> Known {
        self.known
    }

    pub(crate) fn is_equality(&self) -> bool {
        self.known == Known::Equality
    }

    pub fn from_bool(
        name: impl Into<String>,
        relation: impl Fn(&Value, &Value) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self::new(name, move |left, right| {
            RelationOutcome::from_bool(relation(left, right))
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn evaluate(&self, left: &Value, right: &Value) -> RelationOutcome {
        (self.relation)(left, right)
    }
}

impl std::fmt::Debug for BinaryOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BinaryOperator")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub struct BinaryOperator {
    name: String,
    operator: Arc<BinaryOperatorFn>,
}

impl BinaryOperator {
    pub fn new(
        name: impl Into<String>,
        operator: impl Fn(&Value, &Value) -> OperatorOutcome + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            operator: Arc::new(operator),
        }
    }

    pub fn from_option(
        name: impl Into<String>,
        operator: impl Fn(&Value, &Value) -> Option<Value> + Send + Sync + 'static,
    ) -> Self {
        Self::new(name, move |left, right| {
            operator(left, right)
                .map(OperatorOutcome::Value)
                .unwrap_or(OperatorOutcome::NoResult)
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn evaluate(&self, left: &Value, right: &Value) -> OperatorOutcome {
        (self.operator)(left, right)
    }
}

/// The builtins and facts every query may use. A prelude is shared: cloning one is a
/// count, and only a prelude being changed is copied. The default one is built once.
#[derive(Clone, Debug)]
pub struct Prelude(Arc<Builtins>);

#[derive(Clone, Debug)]
struct Builtins {
    facts: InMemoryStorage,
    relations: BTreeMap<String, BinaryRelation>,
    operators: BTreeMap<String, BinaryOperator>,
}

/// The default prelude: building it costs more than many small evaluations.
static DEFAULT: LazyLock<Prelude> = LazyLock::new(|| {
    Prelude::empty()
        .with_relations(default_relations())
        .with_operators(default_operators())
});

impl Prelude {
    pub fn new() -> Self {
        DEFAULT.clone()
    }

    pub fn empty() -> Self {
        Self(Arc::new(Builtins {
            facts: InMemoryStorage::new(),
            relations: BTreeMap::new(),
            operators: BTreeMap::new(),
        }))
    }

    fn builtins(&mut self) -> &mut Builtins {
        Arc::make_mut(&mut self.0)
    }

    pub fn with_fact(
        mut self,
        predicate: impl Into<String>,
        tuple: impl IntoIterator<Item = Value>,
    ) -> Self {
        self.builtins()
            .facts
            .insert(predicate, tuple.into_iter().collect());
        self
    }

    pub fn with_facts(mut self, facts: impl IntoIterator<Item = (String, Vec<FactTuple>)>) -> Self {
        let builtins = self.builtins();
        for (predicate, tuples) in facts {
            for tuple in tuples {
                builtins.facts.insert(predicate.clone(), tuple);
            }
        }
        self
    }

    pub fn with_relation(mut self, relation: BinaryRelation) -> Self {
        self.builtins()
            .relations
            .insert(relation.name().to_string(), relation);
        self
    }

    pub fn with_relations(mut self, relations: impl IntoIterator<Item = BinaryRelation>) -> Self {
        for relation in relations {
            self = self.with_relation(relation);
        }
        self
    }

    pub fn with_operator(mut self, operator: BinaryOperator) -> Self {
        self.builtins()
            .operators
            .insert(operator.name().to_string(), operator);
        self
    }

    pub fn with_operators(mut self, operators: impl IntoIterator<Item = BinaryOperator>) -> Self {
        for operator in operators {
            self = self.with_operator(operator);
        }
        self
    }

    /// Whether `other` is this prelude, not a copy that may have changed.
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn facts(&self) -> &InMemoryStorage {
        &self.0.facts
    }

    pub(crate) fn relation(&self, name: &str) -> Option<&BinaryRelation> {
        self.0.relations.get(name)
    }

    pub(crate) fn operator(&self, name: &str) -> Option<&BinaryOperator> {
        self.0.operators.get(name)
    }
}

impl Default for Prelude {
    fn default() -> Self {
        Self::new()
    }
}

fn default_relations() -> Vec<BinaryRelation> {
    vec![
        BinaryRelation::from_bool("=", |left, right| left == right).known(Known::Equality),
        BinaryRelation::from_bool("eq", |left, right| left == right).known(Known::Equality),
        BinaryRelation::from_bool("!=", |left, right| left != right).known(Known::Inequality),
        BinaryRelation::from_bool("<", |left, right| {
            values_are_ordered_compatibly(left, right) && left < right
        }),
        BinaryRelation::from_bool("lt", |left, right| {
            values_are_ordered_compatibly(left, right) && left < right
        }),
        BinaryRelation::from_bool("<=", |left, right| {
            values_are_ordered_compatibly(left, right) && left <= right
        }),
        BinaryRelation::from_bool("lte", |left, right| {
            values_are_ordered_compatibly(left, right) && left <= right
        }),
        BinaryRelation::from_bool(">", |left, right| {
            values_are_ordered_compatibly(left, right) && left > right
        }),
        BinaryRelation::from_bool("gt", |left, right| {
            values_are_ordered_compatibly(left, right) && left > right
        }),
        BinaryRelation::from_bool(">=", |left, right| {
            values_are_ordered_compatibly(left, right) && left >= right
        }),
        BinaryRelation::from_bool("gte", |left, right| {
            values_are_ordered_compatibly(left, right) && left >= right
        }),
        BinaryRelation::from_bool("before", |left, right| {
            values_are_ordered_compatibly(left, right) && left < right
        }),
        BinaryRelation::from_bool("after", |left, right| {
            values_are_ordered_compatibly(left, right) && left > right
        }),
        BinaryRelation::from_bool("startsWith", |left, right| {
            string_args(left, right).is_some_and(|(haystack, needle)| haystack.starts_with(needle))
        })
        .known(Known::StartsWith { negated: false }),
        BinaryRelation::from_bool("endsWith", |left, right| {
            string_args(left, right).is_some_and(|(haystack, needle)| haystack.ends_with(needle))
        })
        .known(Known::EndsWith { negated: false }),
        BinaryRelation::from_bool("contains", |left, right| {
            string_args(left, right).is_some_and(|(haystack, needle)| haystack.contains(needle))
        })
        .known(Known::Contains { negated: false }),
        BinaryRelation::from_bool("notStartsWith", |left, right| {
            string_args(left, right).is_some_and(|(haystack, needle)| !haystack.starts_with(needle))
        })
        .known(Known::StartsWith { negated: true }),
        BinaryRelation::from_bool("notEndsWith", |left, right| {
            string_args(left, right).is_some_and(|(haystack, needle)| !haystack.ends_with(needle))
        })
        .known(Known::EndsWith { negated: true }),
        BinaryRelation::from_bool("notContains", |left, right| {
            string_args(left, right).is_some_and(|(haystack, needle)| !haystack.contains(needle))
        })
        .known(Known::Contains { negated: true }),
        BinaryRelation::from_bool("matchesRegex", |left, right| {
            string_args(left, right)
                .is_some_and(|(haystack, pattern)| regex_is_match(haystack, pattern))
        })
        .known(Known::Regex { negated: false }),
        BinaryRelation::from_bool("notMatchesRegex", |left, right| {
            string_args(left, right)
                .is_some_and(|(haystack, pattern)| !regex_is_match(haystack, pattern))
        })
        .known(Known::Regex { negated: true }),
    ]
}

fn default_operators() -> Vec<BinaryOperator> {
    vec![
        BinaryOperator::new("+", |left, right| {
            let Some((left, right)) = integer_args(left, right) else {
                return OperatorOutcome::NoResult;
            };
            left.checked_add(right)
                .map(Value::integer)
                .map(OperatorOutcome::Value)
                .unwrap_or(OperatorOutcome::NoResult)
        }),
        BinaryOperator::new("-", |left, right| {
            let Some((left, right)) = integer_args(left, right) else {
                return OperatorOutcome::NoResult;
            };
            left.checked_sub(right)
                .map(Value::integer)
                .map(OperatorOutcome::Value)
                .unwrap_or(OperatorOutcome::NoResult)
        }),
        BinaryOperator::new("*", |left, right| {
            let Some((left, right)) = integer_args(left, right) else {
                return OperatorOutcome::NoResult;
            };
            left.checked_mul(right)
                .map(Value::integer)
                .map(OperatorOutcome::Value)
                .unwrap_or(OperatorOutcome::NoResult)
        }),
        BinaryOperator::new("/", |left, right| {
            let Some((left, right)) = integer_args(left, right) else {
                return OperatorOutcome::NoResult;
            };
            left.checked_div(right)
                .map(Value::integer)
                .map(OperatorOutcome::Value)
                .unwrap_or(OperatorOutcome::NoResult)
        }),
    ]
}

fn values_are_ordered_compatibly(left: &Value, right: &Value) -> bool {
    matches!(
        (left, right),
        (Value::Integer(_), Value::Integer(_)) | (Value::String(_), Value::String(_))
    )
}

fn integer_args(left: &Value, right: &Value) -> Option<(i64, i64)> {
    match (left, right) {
        (Value::Integer(left), Value::Integer(right)) => Some((*left, *right)),
        _ => None,
    }
}

fn string_args<'a>(left: &'a Value, right: &'a Value) -> Option<(&'a str, &'a str)> {
    match (left, right) {
        (Value::String(left), Value::String(right)) => Some((left, right)),
        _ => None,
    }
}

/// How many compiled patterns each thread keeps. A program uses a few; a process that
/// evaluates many programs, each with its own patterns, would otherwise keep every one it
/// ever saw.
const REGEX_CACHE_CAPACITY: usize = 64;

thread_local! {
    static REGEX_CACHE: RefCell<FxHashMap<String, Option<Regex>>> = RefCell::default();
}

/// What `read` says of `pattern`, compiled once per thread while it's among the last
/// `REGEX_CACHE_CAPACITY` patterns: `None` if it isn't a regex, which no string matches.
fn with_regex<T>(pattern: &str, read: impl FnOnce(Option<&Regex>) -> T) -> T {
    REGEX_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if !cache.contains_key(pattern) {
            if cache.len() >= REGEX_CACHE_CAPACITY {
                cache.clear();
            }
            cache.insert(pattern.to_owned(), Regex::new(pattern).ok());
        }
        read(cache[pattern].as_ref())
    })
}

/// `pattern`, compiled; `None` if it isn't a regex. A copy keeps its own search caches:
/// one is made per compiled body, not per match.
pub(crate) fn regex(pattern: &str) -> Option<Regex> {
    with_regex(pattern, |regex| regex.cloned())
}

fn regex_is_match(haystack: &str, pattern: &str) -> bool {
    with_regex(pattern, |regex| {
        regex.is_some_and(|regex| regex.is_match(haystack))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_regex_cache_keeps_a_bounded_number_of_patterns() {
        for i in 0..REGEX_CACHE_CAPACITY * 4 {
            let pattern = format!("^a{{{i}}}$");
            assert!(regex_is_match(&"a".repeat(i), &pattern));
            assert!(!regex_is_match("b", &pattern));
            assert!(REGEX_CACHE.with(|cache| cache.borrow().len()) <= REGEX_CACHE_CAPACITY);
        }
        assert!(
            !regex_is_match("a", "("),
            "an invalid pattern matches nothing"
        );
    }
}
