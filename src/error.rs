use thiserror::Error;

use crate::Diagnostic;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Error {
    #[error("variable names must not be empty")]
    EmptyVariableName,
    #[error("atom predicate names must not be empty")]
    EmptyPredicate,
    #[error("queries must contain at least one clause")]
    EmptyQuery,
    #[error("single-goal queries require exactly one positive atom")]
    InvalidSingleQueryShape,
    #[error("multi-goal queries are not implemented yet")]
    UnsupportedMultiQuery,
    #[error("negated clauses are not implemented yet")]
    UnsupportedNegation,
    #[error("unsupported builtin clause `{name}`")]
    UnsupportedBuiltin { name: String },
    #[error("builtin `{name}` expected {expected} arguments, found {found}")]
    BuiltinArityMismatch {
        name: String,
        expected: usize,
        found: usize,
    },
    #[error("builtin `{name}` expected {expected}")]
    BuiltinTypeMismatch { name: String, expected: String },
    #[error("builtin `{name}` requires ground arguments before it can be evaluated")]
    UngroundedBuiltin { name: String },
    #[error("arity mismatch for predicate `{predicate}`: expected {expected}, found {found}")]
    ArityMismatch {
        predicate: String,
        expected: usize,
        found: usize,
    },
    #[error(
        "`{predicate}` depends on `{depends_on}` through a negation or an aggregate, in a cycle: the program can't be stratified"
    )]
    NotStratifiable {
        predicate: String,
        depends_on: String,
    },
    #[error("in a rule for `{predicate}`, `{variable}` isn't bound by a positive atom")]
    UnsafeRule { predicate: String, variable: String },
    #[error("invalid program: {message}")]
    InvalidProgram { message: String },
    #[error("query parse failed")]
    Parse { diagnostics: Vec<Diagnostic> },
    #[error("failed to build evaluator: {message}")]
    EvaluatorBuild { message: String },
    #[error("prepared query storage failed: {message}")]
    PreparedQueryStorage { message: String },
    #[error("unsupported prepared query format version {found}; expected {expected}")]
    PreparedQueryFormat { expected: u32, found: u32 },
    #[error("invalid prepared query: {message}")]
    InvalidPreparedQuery { message: String },
    #[cfg(feature = "gpu")]
    #[error("gpu accelerator failed: {message}")]
    Gpu { message: String },
}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use crate::{Diagnostic, Error, Span};

    #[test]
    fn parse_errors_preserve_diagnostics() {
        let error = Error::Parse {
            diagnostics: vec![
                Diagnostic::new("expected `)`")
                    .with_span(Span::new(4, 5))
                    .with_found(","),
            ],
        };

        match error {
            Error::Parse { diagnostics } => {
                assert_eq!(diagnostics.len(), 1);
                assert_eq!(diagnostics[0].message, "expected `)`");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
