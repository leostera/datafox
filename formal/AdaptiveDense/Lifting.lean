import AdaptiveDense.Origins

/-!
# Syntactic Pass-Through Word-OR Lifting, `changed_columns` Pruning, and Word-Summary Masks

Mechanizes Section 4 of *Origin-Guided Adaptive Representations and Pass-Through
Word-OR Lifting for Unannotated Datalog*, extended to cover `datafox v0.4.0`:
- Standard (`transposed = false`, column-1 carry) and symmetric transposed
  (`transposed = true`, column-0 carry) `Matrix` bit-matrices
- **Theorem 2 (`lifting_equiv`)**: word-OR row staging + commit derives the exact
  same new binary tuples as tuple-at-a-time semi-naive evaluation (both orientations)
- **Theorem 3 (`changed_cols_sound`)**: `changed_columns` bitmask pruning preserves
  the exact staged OR result
- **Theorem 3b (`word_summary_or_equiv`)**: 64-word summary-mask skipping preserves
  bit-for-bit identical row-ORs
-/

namespace AdaptiveDense

/-- Which column of a binary relation is carried as the bit-vector column. -/
inductive CarryCol where
  /-- Standard layout: row = col 0, bits = col 1 (`H(t_0, x) :- Φ, H(t_k, x)`). -/
  | col1
  /-- Transposed layout: row = col 1, bits = col 0 (`H(x, t_1) :- Φ, H(x, t_k)`). -/
  | col0
  deriving DecidableEq, Repr

/-- Maps a logical pair `(a, b)` to `(rowVal, bitVal)` according to `carry`. -/
def orientPair : CarryCol → Val → Val → Val × Val
  | .col1, a, b => (a, b)
  | .col0, a, b => (b, a)

/-- Inverse of `orientPair`: maps `(rowVal, bitVal)` back to logical `(a, b)`. -/
def unorientPair : CarryCol → Val → Val → Val × Val
  | .col1, r, c => (r, c)
  | .col0, r, c => (c, r)

theorem unorient_orient (carry : CarryCol) (a b : Val) :
    unorientPair carry (orientPair carry a b).1 (orientPair carry a b).2 = (a, b) := by
  cases carry <;> rfl

theorem orient_unorient (carry : CarryCol) (r c : Val) :
    orientPair carry (unorientPair carry r c).1 (unorientPair carry r c).2 = (r, c) := by
  cases carry <;> rfl

/-- Abstract bit-matrix table state over row codec `rowCodec` and bit-column codec
    `colCodec`, storing `full` bits, previous-round `delta` bits, `changed` row mask,
    and `changedCols` column mask. -/
structure BitMatrix where
  carry : CarryCol
  rowCodec : Codec
  colCodec : Codec
  full : Nat → Nat → Bool
  delta : Nat → Nat → Bool
  changed : Nat → Bool
  changedCols : Nat → Bool

/-- Whether logical pair `(a, b)` is represented as set in `bits` under `(carry, rowCodec, colCodec)`. -/
def MatrixMem (M : BitMatrix) (bits : Nat → Nat → Bool) (a b : Val) : Prop :=
  let (rv, cv) := orientPair M.carry a b
  ∃ ri ci, M.rowCodec.encode rv = some ri ∧ M.colCodec.encode cv = some ci ∧ bits ri ci = true

/-- Matrix representation invariant (Definition 2(4) of the paper) with respect to
    committed binary relation `R_full` and round-`t` delta `R_delta`. -/
structure MatrixInv (M : BitMatrix) (R_full R_delta : Val → Val → Prop) : Prop where
  full_inDom : ∀ a b, R_full a b →
    let (rv, cv) := orientPair M.carry a b
    M.rowCodec.inDom rv ∧ M.colCodec.inDom cv
  delta_sub_full : ∀ a b, R_delta a b → R_full a b
  full_iff : ∀ a b, MatrixMem M M.full a b ↔ R_full a b
  delta_iff : ∀ a b, MatrixMem M M.delta a b ↔ R_delta a b
  changed_iff : ∀ ri,
    M.changed ri = true ↔ ∃ ci, ci < M.colCodec.width ∧ M.delta ri ci = true
  changedCols_iff : ∀ ci,
    M.changedCols ci = true ↔
      ∃ v ri, M.colCodec.decode ci = some v ∧ M.rowCodec.encode v = some ri ∧ M.changed ri = true
  delta_inBounds : ∀ ri ci, M.delta ri ci = true → ci < M.colCodec.width

/-- A residual body `Φ` emits candidate `(dstRowVal, srcRowVal)` pairs for a carried
    rule `H(head) :- Φ, H(src)` (with the carried variable `x` absent from `Φ`). -/
abbrev ResidualPairs := Val → Val → Prop

/-- Tuple-at-a-time semi-naive derivation of a carried rule reading `R_src`:
    derives logical pair `(a, b)` iff `Φ` emits `(dstRow, srcRow)` with
    `(dstRow, bitVal) = orient(a, b)` and `unorient(srcRow, bitVal) ∈ R_src`. -/
def TupleDerived (carry : CarryCol) (Phi : ResidualPairs) (R_src : Val → Val → Prop)
    (a b : Val) : Prop :=
  let (dstRow, bitVal) := orientPair carry a b
  ∃ srcRow, Phi dstRow srcRow ∧
    let (sa, sb) := unorientPair carry srcRow bitVal
    R_src sa sb

/-- Newly derived tuples in tuple-at-a-time semi-naive evaluation (excluding `R_full`). -/
def TupleNew (carry : CarryCol) (Phi : ResidualPairs) (R_full R_src : Val → Val → Prop)
    (a b : Val) : Prop :=
  TupleDerived carry Phi R_src a b ∧ ¬ R_full a b

/-- Word-level row-OR staging: bit `(ri, ci)` is set in the staged matrix iff there
    exists a residual pair `(dstRow, srcRow)` encoded at `(ri, si)` whose source bit
    `srcBits si ci` is set. -/
def StagedBit (M : BitMatrix) (Phi : ResidualPairs) (srcBits : Nat → Nat → Bool)
    (ri ci : Nat) : Prop :=
  ∃ dstRow srcRow si,
    M.rowCodec.encode dstRow = some ri ∧
    M.rowCodec.encode srcRow = some si ∧
    Phi dstRow srcRow ∧
    srcBits si ci = true

/-- Matrix commit delta: `Δ'[ri, ci] = S[ri, ci] ∧ ¬ F[ri, ci]`. -/
def CommittedNewBit (M : BitMatrix) (Phi : ResidualPairs) (srcBits : Nat → Nat → Bool)
    (ri ci : Nat) : Prop :=
  StagedBit M Phi srcBits ri ci ∧ M.full ri ci = false

/-- Logical tuple `(a, b)` newly committed by matrix word-OR staging + commit. -/
def MatrixCommittedNew (M : BitMatrix) (Phi : ResidualPairs) (srcBits : Nat → Nat → Bool)
    (a b : Val) : Prop :=
  let (rv, cv) := orientPair M.carry a b
  ∃ ri ci, M.rowCodec.encode rv = some ri ∧ M.colCodec.encode cv = some ci ∧
    CommittedNewBit M Phi srcBits ri ci

/-- **Theorem 2 (Semantic Equivalence of Pass-Through Word-OR Lifting — Standard & Transposed).**
    For both standard (`CarryCol.col1`) and transposed (`CarryCol.col0`) `Matrix` layouts,
    provided every destination row emitted by `Φ` lies in `dom(rowCodec)` (guaranteed by
    Corollary 1), word-OR row staging + commit derives the exact same set of new tuples as
    tuple-at-a-time semi-naive evaluation. -/
theorem lifting_equiv
    (M : BitMatrix)
    (R_full R_delta R_src : Val → Val → Prop)
    (srcBits : Nat → Nat → Bool)
    (hinv : MatrixInv M R_full R_delta)
    (hsrc_iff : ∀ a b, MatrixMem M srcBits a b ↔ R_src a b)
    (Phi : ResidualPairs)
    (hdst_inDom : ∀ dst src, Phi dst src → M.rowCodec.inDom dst) :
    ∀ a b,
      MatrixCommittedNew M Phi srcBits a b ↔ TupleNew M.carry Phi R_full R_src a b := by
  intro a b
  constructor
  · -- Forward: matrix-committed new bit implies tuple-at-a-time new tuple
    intro hmat
    unfold MatrixCommittedNew at hmat
    rcases hmat with ⟨ri, ci, hri, hci, ⟨dstRow, srcRow, si, hdst_enc, hsrc_enc, hphi, hbit⟩, hnotFull⟩
    have hdst_eq : (orientPair M.carry a b).1 = dstRow :=
      M.rowCodec.encode_inj hri hdst_enc
    rw [← hdst_eq] at hphi
    constructor
    · -- TupleDerived
      refine ⟨srcRow, hphi, ?_⟩
      cases hcarry : M.carry with
      | col1 =>
        simp only [unorientPair, hcarry] at hci ⊢
        apply (hsrc_iff srcRow b).mp
        simpa [MatrixMem, orientPair, hcarry] using
          (⟨si, ci, hsrc_enc, hci, hbit⟩ : ∃ ri ci, M.rowCodec.encode srcRow = some ri ∧ M.colCodec.encode b = some ci ∧ srcBits ri ci = true)
      | col0 =>
        simp only [unorientPair, hcarry] at hci ⊢
        apply (hsrc_iff a srcRow).mp
        simpa [MatrixMem, orientPair, hcarry] using
          (⟨si, ci, hsrc_enc, hci, hbit⟩ : ∃ ri ci, M.rowCodec.encode srcRow = some ri ∧ M.colCodec.encode a = some ci ∧ srcBits ri ci = true)
    · -- Not already in `R_full`
      intro hfull
      have hmem := (hinv.full_iff a b).mpr hfull
      rcases hmem with ⟨ri', ci', hri', hci', hfullBit⟩
      rw [hri] at hri'; cases hri'
      rw [hci] at hci'; cases hci'
      rw [hfullBit] at hnotFull
      contradiction
  · -- Backward: tuple-at-a-time new tuple implies matrix-committed new bit
    intro ⟨⟨srcRow, hphi, hsrc⟩, hnotFull⟩
    have hsrcMem : ∃ si ci,
        M.rowCodec.encode srcRow = some si ∧
        M.colCodec.encode (orientPair M.carry a b).2 = some ci ∧
        srcBits si ci = true := by
      cases hcarry : M.carry with
      | col1 =>
        simp only [orientPair, unorientPair, hcarry] at hsrc ⊢
        have hm := (hsrc_iff srcRow b).mpr hsrc
        simpa [MatrixMem, orientPair, hcarry] using hm
      | col0 =>
        simp only [orientPair, unorientPair, hcarry] at hsrc ⊢
        have hm := (hsrc_iff a srcRow).mpr hsrc
        simpa [MatrixMem, orientPair, hcarry] using hm
    rcases hsrcMem with ⟨si, ci, hsrc_enc, hci, hbit⟩
    obtain ⟨ri, hri⟩ := hdst_inDom _ _ hphi
    refine ⟨ri, ci, hri, hci, ?_, ?_⟩
    · exact ⟨(orientPair M.carry a b).1, srcRow, si, hri, hsrc_enc, hphi, hbit⟩
    · cases hfb : M.full ri ci with
      | false => rfl
      | true =>
        exfalso
        apply hnotFull
        exact (hinv.full_iff a b).mp ⟨ri, ci, hri, hci, hfb⟩

/-! ### Theorem 3: Soundness of `changed_columns` Pruning -/

/-- Chained-delta join: given a fixed row `qi` of `full`, scan all column positions `cj`
    such that `full qi cj = true`, decode `r = colCodec.decode cj`, look up `ri = rowCodec.encode r`,
    and OR `delta ri` into the staged row. -/
def UnprunedChainedBit (M : BitMatrix) (qi ci : Nat) : Prop :=
  ∃ cj r ri,
    M.full qi cj = true ∧
    M.colCodec.decode cj = some r ∧
    M.rowCodec.encode r = some ri ∧
    M.delta ri ci = true

/-- Pruned chained-delta join using `changedCols`: only visits columns `cj` where
    BOTH `full qi cj = true` AND `changedCols cj = true`. -/
def PrunedChainedBit (M : BitMatrix) (qi ci : Nat) : Prop :=
  ∃ cj r ri,
    M.full qi cj = true ∧
    M.changedCols cj = true ∧
    M.colCodec.decode cj = some r ∧
    M.rowCodec.encode r = some ri ∧
    M.delta ri ci = true

/-- **Theorem 3 (Soundness of `changed_columns` Pruning).**
    Intersecting `F[qi]` with `C_col` yields the exact same set of staged bits as
    scanning every set bit of `F[qi]`. -/
theorem changed_cols_sound
    (M : BitMatrix) (R_full R_delta : Val → Val → Prop)
    (hinv : MatrixInv M R_full R_delta)
    (qi ci : Nat) :
    PrunedChainedBit M qi ci ↔ UnprunedChainedBit M qi ci := by
  constructor
  · intro ⟨cj, r, ri, hf, _, hdec, henc, hdel⟩
    exact ⟨cj, r, ri, hf, hdec, henc, hdel⟩
  · intro ⟨cj, r, ri, hf, hdec, henc, hdel⟩
    have hci_lt : ci < M.colCodec.width := hinv.delta_inBounds ri ci hdel
    have hchg : M.changed ri = true := (hinv.changed_iff ri).mpr ⟨ci, hci_lt, hdel⟩
    have hcc : M.changedCols cj = true :=
      (hinv.changedCols_iff cj).mpr ⟨r, ri, hdec, henc, hchg⟩
    exact ⟨cj, r, ri, hf, hcc, hdec, henc, hdel⟩

/-! ### Theorem 3b: Soundness of 64-Word Row-Summary Masks (v0.4.0) -/

/-- A 64-word summary mask for a source bit-row `src : Nat → Bool` of width `stride`:
    summary bit `blk` is true iff at least one bit in block `[64 * blk, 64 * blk + 64)`
    is set in `src`. -/
def WordSummaryInv (src : Nat → Bool) (summary : Nat → Bool) : Prop :=
  ∀ blk, summary blk = true ↔ ∃ off, off < 64 ∧ src (64 * blk + off) = true

/-- Summary-guided OR into `dst`: skips block `w / 64` whenever `summary (w / 64) = false`. -/
def summaryOrBit (dst src summary : Nat → Bool) (w : Nat) : Bool :=
  if summary (w / 64) then dst w || src w else dst w

/-- **Theorem 3b (Word-Summary Mask Soundness).**
    Under `WordSummaryInv src summary`, summary-guided row-OR produces the exact same
    bits as an unconditional word-by-word OR `dst w || src w`. -/
theorem word_summary_or_equiv (dst src summary : Nat → Bool)
    (hsum : WordSummaryInv src summary) (w : Nat) :
    summaryOrBit dst src summary w = (dst w || src w) := by
  unfold summaryOrBit
  cases hs : summary (w / 64) with
  | true => rfl
  | false =>
    have hsrc_false : src w = false := by
      cases hw : src w with
      | false => rfl
      | true =>
        exfalso
        have hlt : w % 64 < 64 := Nat.mod_lt w (by omega)
        have hdecomp : 64 * (w / 64) + w % 64 = w := Nat.div_add_mod w 64
        have htrue : summary (w / 64) = true :=
          (hsum (w / 64)).mpr ⟨w % 64, hlt, by simpa [hdecomp] using hw⟩
        rw [htrue] at hs
        contradiction
    simp [hsrc_false]

end AdaptiveDense
