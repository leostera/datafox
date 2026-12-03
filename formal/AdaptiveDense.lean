import AdaptiveDense.Basic
import AdaptiveDense.Origins
import AdaptiveDense.Lifting
import AdaptiveDense.Lazy

/-!
# Adaptive Dense Datalog — Mechanized Meta-Theory

Root module exporting all definitions and theorems formalized from
*Origin-Guided Adaptive Representations and Pass-Through Word-OR Lifting for
Unannotated Datalog* (`https://datafox.leostera.dev/add-datalog.pdf`), extended
to cover `datafox v0.4.0` (symmetric column-0 transposed matrices and 64-word
summary masks).

Main theorems:
- `AdaptiveDense.origin_sound` (Theorem 1: Static column-origin soundness)
- `AdaptiveDense.codec_below_coverage` & `AdaptiveDense.codec_compact_coverage`
  (Corollary 1: `Below` and `Compact` codec coverage)
- `AdaptiveDense.lifting_equiv` (Theorem 2: Pass-through word-OR lifting equivalence
  for both standard column-1 and transposed column-0 matrices)
- `AdaptiveDense.changed_cols_sound` (Theorem 3: Soundness of `changed_columns` pruning)
- `AdaptiveDense.word_summary_or_equiv` (Theorem 3b: Soundness of 64-word summary masks)
- `AdaptiveDense.promote_preserves_repInv` & `AdaptiveDense.promote_preserves_semantics`
  (Theorem 4: Round-boundary lazy promotion invariant preservation)
- `AdaptiveDense.sparse_zero_bit_alloc` & `AdaptiveDense.promote_idempotent`
  (Proposition 1: Zero dense waste on sparse relations & at-most-once promotion)
-/
