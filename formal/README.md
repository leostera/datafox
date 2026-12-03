# Mechanized Meta-Theory (`AdaptiveDense`)

Lean 4 mechanization (zero `sorry`, zero external dependencies, Lean `4.36.0`) of the
theorems in [*Origin-Guided Adaptive Representations and Pass-Through Word-OR Lifting
for Unannotated Datalog*](https://datafox.leostera.dev/add-datalog.pdf), extended to
cover `datafox v0.4.0` (transposed column-0 `Matrix` carry and 64-word row-summary masks).

## Modules & Theorems

| Paper Result | Lean 4 Module | Mechanized Theorem(s) |
|---|---|---|
| Core stratified Datalog semantics | `AdaptiveDense/Basic.lean` | `evalN`, `Derives`, `evalN_mono` |
| Theorem 1 (Origin Soundness) | `AdaptiveDense/Origins.lean` | `origin_sound` |
| Corollary 1 (Codec Coverage) | `AdaptiveDense/Origins.lean` | `codec_below_coverage`, `codec_compact_coverage` |
| Theorem 2 (Pass-Through Lifting, col-1 & col-0) | `AdaptiveDense/Lifting.lean` | `lifting_equiv` |
| Theorem 3 (`changed_columns` Pruning) | `AdaptiveDense/Lifting.lean` | `changed_cols_sound` |
| Theorem 3b (64-Word Summary Mask OR) | `AdaptiveDense/Lifting.lean` | `word_summary_or_equiv` |
| Theorem 4 (Lazy Promotion Invariant) | `AdaptiveDense/Lazy.lean` | `promote_preserves_repInv`, `promote_preserves_semantics` |
| Proposition 1 (Sparse Zero-Alloc & At-Most-Once) | `AdaptiveDense/Lazy.lean` | `sparse_zero_bit_alloc`, `promote_leaves_lazy`, `promote_idempotent` |

## Verify Locally

```bash
cd formal
lake build
lake env leanchecker AdaptiveDense
```

Every theorem depends only on Lean's standard axioms (`propext`, `Classical.choice`,
`Quot.sound`; `changed_cols_sound` uses no axioms at all) and zero `sorryAx`.
