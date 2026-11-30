//! The patterns `matchesRegex` and `notMatchesRegex` test, compiled.
//!
//! The regex crate's lazy DFA can't decide a Unicode word boundary (`\b`, `\B`, `\<`,
//! `\>` and their halves) past a non-ASCII byte: it gives up there, and the search runs
//! again in the PikeVM, many times slower. Code comments are such text, and patterns
//! read them with `\b` throughout.
//!
//! So a pattern with a Unicode word boundary is also compiled without any, which the DFA
//! decides on any text. Taking an assertion away only lets more text match: text that
//! pattern doesn't match, the pattern doesn't either. Most text matches neither, and
//! the DFA alone decides it.

use regex::Regex;
use regex_automata::meta;
use regex_syntax::hir::{Capture, Hir, HirKind, Look, Repetition};

/// A pattern, compiled.
#[derive(Debug, Clone)]
pub(crate) struct Matcher {
    regex: Regex,
    /// `regex` without its Unicode word boundaries, if it has any: it matches all the
    /// text `regex` does.
    relaxed: Option<meta::Regex>,
}

impl Matcher {
    /// `pattern`, compiled; `None` if it isn't a regex.
    pub(crate) fn new(pattern: &str) -> Option<Self> {
        let regex = Regex::new(pattern).ok()?;
        Some(Self {
            regex,
            relaxed: relaxed(pattern),
        })
    }

    /// Whether the pattern matches somewhere in `text`.
    pub(crate) fn is_match(&self, text: &str) -> bool {
        let ruled_out = self
            .relaxed
            .as_ref()
            .is_some_and(|relaxed| !relaxed.is_match(text));
        !ruled_out && self.regex.is_match(text)
    }
}

/// `pattern` without its Unicode word boundaries, compiled: `None` if it has none, or if
/// it doesn't compile without them.
fn relaxed(pattern: &str) -> Option<meta::Regex> {
    let hir = regex_syntax::parse(pattern).ok()?;
    if !hir.properties().look_set().contains_word_unicode() {
        return None;
    }
    meta::Regex::builder()
        .build_from_hir(&without_unicode_word_boundaries(hir))
        .ok()
}

/// `hir` with each Unicode word boundary matching the empty string, as if it always held.
fn without_unicode_word_boundaries(hir: Hir) -> Hir {
    match hir.into_kind() {
        HirKind::Look(look) if is_unicode_word_boundary(look) => Hir::empty(),
        HirKind::Look(look) => Hir::look(look),
        HirKind::Empty => Hir::empty(),
        HirKind::Literal(literal) => Hir::literal(literal.0),
        HirKind::Class(class) => Hir::class(class),
        HirKind::Repetition(Repetition {
            min,
            max,
            greedy,
            sub,
        }) => Hir::repetition(Repetition {
            min,
            max,
            greedy,
            sub: Box::new(without_unicode_word_boundaries(*sub)),
        }),
        HirKind::Capture(Capture { index, name, sub }) => Hir::capture(Capture {
            index,
            name,
            sub: Box::new(without_unicode_word_boundaries(*sub)),
        }),
        HirKind::Concat(subs) => Hir::concat(
            subs.into_iter()
                .map(without_unicode_word_boundaries)
                .collect(),
        ),
        HirKind::Alternation(subs) => Hir::alternation(
            subs.into_iter()
                .map(without_unicode_word_boundaries)
                .collect(),
        ),
    }
}

fn is_unicode_word_boundary(look: Look) -> bool {
    matches!(
        look,
        Look::WordUnicode
            | Look::WordUnicodeNegate
            | Look::WordStartUnicode
            | Look::WordEndUnicode
            | Look::WordStartHalfUnicode
            | Look::WordEndHalfUnicode
    )
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Patterns with every kind of word boundary, as rules write them.
    const PATTERNS: &[&str] = &[
        r"\bfoo\b",
        r"\Bfoo",
        r"foo\B",
        r"\<foo\>",
        r"\b{start}foo\b{end}",
        r"\b{start-half}foo\b{end-half}",
        r"(?i)^(todo|fixme|xxx)\b\S*\s*(\S+\s*){0,2}$",
        r"(?i)\b(basically|simply|just)\b",
        r"^\s*(//|#)\s*\w+\(.*\)\s*;?\s*$",
        r"(?-u:\b)foo(?-u:\b)",
        r"\b\d+\b|é\b",
        r"(\bx\b)*y",
    ];

    #[test]
    fn a_pattern_matches_the_text_the_regex_crate_matches() {
        let texts = [
            "foo",
            "a foo b",
            "afoob",
            "é foo é",
            "éfooé",
            "日本foo",
            "x foo, 🦊",
            "TODO: fix later",
            "todo",
            "todoé later",
            "Fixme ünïcödé",
            "it's basically done",
            "basicallyé",
            "  // call(it);",
            "  # ÿ(a)",
            "42 é",
            "é",
            "x x xy",
            "",
        ];
        for pattern in PATTERNS {
            let matcher = Matcher::new(pattern).expect("a regex");
            let regex = Regex::new(pattern).expect("a regex");
            for text in texts {
                assert_eq!(
                    matcher.is_match(text),
                    regex.is_match(text),
                    "{pattern:?} on {text:?}"
                );
            }
        }
    }

    #[test]
    fn only_a_pattern_with_a_unicode_word_boundary_is_compiled_again() {
        assert!(Matcher::new(r"\bfoo").expect("a regex").relaxed.is_some());
        assert!(Matcher::new(r"^foo$").expect("a regex").relaxed.is_none());
        let ascii = Matcher::new(r"(?-u:\b)foo").expect("a regex");
        assert!(ascii.relaxed.is_none(), "the DFA decides an ASCII boundary");
        assert!(Matcher::new(r"(\bfoo").is_none(), "not a regex");
    }

    proptest! {
        #[test]
        fn any_text_matches_as_the_regex_crate_says(
            pattern in proptest::sample::select(PATTERNS),
            text in "[a-zé日 _.,;()/#0-9🦊\n-]{0,24}|(?i)(todo|fixme|foo|x|basically)[ é,a-z]{0,8}",
        ) {
            let matcher = Matcher::new(pattern).expect("a regex");
            let regex = Regex::new(pattern).expect("a regex");
            prop_assert_eq!(matcher.is_match(&text), regex.is_match(&text));
        }
    }
}
