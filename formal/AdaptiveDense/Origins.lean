import AdaptiveDense.Basic

/-!
# Static Column-Origin Analysis and Position Codecs

Mechanizes Section 3 of *Origin-Guided Adaptive Representations and Pass-Through
Word-OR Lifting for Unannotated Datalog*:
- Static column-origin extraction rules (`O-Const`, `O-Store`, `O-Derived`, `O-Top`)
- Reflexive-transitive origin closure `OrigReach` and concrete domain `ValOfOrig`
- **Theorem 1 (`origin_sound`)**: every derivable tuple value belongs to `ValOfOrig`
- **Definition 1 (`Codec`)**: `Below(d)` and `Compact(V)` injective codecs
- **Corollary 1 (`codec_coverage`)**: both codecs cover every derivable column value
-/

namespace AdaptiveDense

/-- Predicate that variable `v` is bound by some positive store atom in `body`. -/
def BoundByStore (body : List Atom) (v : Var) : Prop :=
  ∃ a ∈ body, a.kind = .store ∧ ∃ (j : Nat), a.args[j]? = some (Term.var v)

/-- Direct origin relation `orig(q, k)`:
    - `DirectTop P q k`: column `(q, k)` receives `⊤` (rule `O-Top` — an expression
      or aggregate in head column `k`, or an unbound variable).
    - `DirectConst P q k c`: ground constant `c` contributes to `(q, k)` (`O-Const`).
    - `DirectStore P q k e j`: store column `(e, j)` contributes (`O-Store`).
    - `DirectDerived P q k q' j`: derived column `(q', j)` contributes (`O-Derived`,
      ONLY when no store atom binds the head variable — strictly tighter!). -/
def DirectTop (P : Program) (q : Pred) (k : Nat) : Prop :=
  ∃ r ∈ P.rules, r.headPred = q ∧
    (r.headArgs[k]? = some HeadTerm.expr ∨
     ∃ v, r.headArgs[k]? = some (HeadTerm.var v) ∧
       ¬ (∃ a ∈ r.body, ∃ (j : Nat), a.args[j]? = some (Term.var v)))

def DirectConst (P : Program) (q : Pred) (k : Nat) (c : Val) : Prop :=
  (∃ f ∈ P.facts, f.pred = q ∧ f.tuple[k]? = some c) ∨
  (∃ r ∈ P.rules, r.headPred = q ∧ r.headArgs[k]? = some (HeadTerm.const c))

def DirectStore (P : Program) (q : Pred) (k : Nat) (e : Pred) (j : Nat) : Prop :=
  ∃ r ∈ P.rules, r.headPred = q ∧
    ∃ v, r.headArgs[k]? = some (HeadTerm.var v) ∧
      ∃ a ∈ r.body, a.kind = .store ∧ a.pred = e ∧ a.args[j]? = some (Term.var v)

def DirectDerived (P : Program) (q : Pred) (k : Nat) (q' : Pred) (j : Nat) : Prop :=
  ∃ r ∈ P.rules, r.headPred = q ∧
    ∃ v, r.headArgs[k]? = some (HeadTerm.var v) ∧
      ¬ BoundByStore r.body v ∧
      ∃ a ∈ r.body, a.kind = .derived ∧ a.pred = q' ∧ a.args[j]? = some (Term.var v)

/-- Reflexive-transitive reachability along `DirectDerived` edges (`orig*` traversal). -/
inductive OrigReach (P : Program) : Pred → Nat → Pred → Nat → Prop where
  | refl (q : Pred) (k : Nat) : OrigReach P q k q k
  | step {q k q' j q'' l : Nat} :
      DirectDerived P q k q' j →
      OrigReach P q' j q'' l →
      OrigReach P q k q'' l

theorem OrigReach.trans {P : Program} {q₁ k₁ q₂ k₂ q₃ k₃ : Nat}
    (h₁ : OrigReach P q₁ k₁ q₂ k₂) (h₂ : OrigReach P q₂ k₂ q₃ k₃) :
    OrigReach P q₁ k₁ q₃ k₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hstep _ ih => exact OrigReach.step hstep (ih h₂)

/-- `OrigIsTop P q k` holds when `orig*(q, k) = ⊤` (some reachable derived column
    has `DirectTop`). -/
def OrigIsTop (P : Program) (q : Pred) (k : Nat) : Prop :=
  ∃ q' j, OrigReach P q k q' j ∧ DirectTop P q' j

/-- Store columns in `orig*(q, k)`. -/
def OrigStores (P : Program) (q : Pred) (k : Nat) (e : Pred) (j : Nat) : Prop :=
  ∃ q' l, OrigReach P q k q' l ∧ DirectStore P q' l e j

/-- Ground constants in `orig*(q, k)`. -/
def OrigConsts (P : Program) (q : Pred) (k : Nat) (c : Val) : Prop :=
  ∃ q' l, OrigReach P q k q' l ∧ DirectConst P q' l c

/-- Concrete over-approximation `Val(orig*(q, k))`: the union of all reachable
    ground constants and all values appearing in reachable store columns. -/
def ValOfOrig (P : Program) (S : Store) (q : Pred) (k : Nat) (v : Val) : Prop :=
  OrigConsts P q k v ∨
  ∃ e j, OrigStores P q k e j ∧ ∃ u, S e u ∧ u[j]? = some v

/-- Closure property: if `(q', j)` is reachable from `(q, k)` and `orig*(q, k) ≠ ⊤`,
    then `orig*(q', j) ≠ ⊤`. -/
theorem origIsTop_of_reach {P : Program} {q k q' j : Nat}
    (hreach : OrigReach P q k q' j) (hnotTop : ¬ OrigIsTop P q k) :
    ¬ OrigIsTop P q' j := by
  intro ⟨q'', l, hr', htop⟩
  exact hnotTop ⟨q'', l, hreach.trans hr', htop⟩

/-- Closure property: `Val(orig*(q', j)) ⊆ Val(orig*(q, k))` whenever
    `OrigReach P q k q' j`. -/
theorem valOfOrig_mono {P : Program} {S : Store} {q k q' j : Nat} {v : Val}
    (hreach : OrigReach P q k q' j) (hv : ValOfOrig P S q' j v) :
    ValOfOrig P S q k v := by
  rcases hv with ⟨q'', l, hr, hc⟩ | ⟨e, m, ⟨q'', l, hr, hs⟩, u, hsu, huj⟩
  · exact Or.inl ⟨q'', l, hreach.trans hr, hc⟩
  · exact Or.inr ⟨e, m, ⟨q'', l, hreach.trans hr, hs⟩, u, hsu, huj⟩

/-- Inductive step lemma for Theorem 1: every tuple derived at round `n` has each
    non-`⊤` column value inside `ValOfOrig`. -/
theorem origin_sound_round (P : Program) (S : Store) :
    ∀ n q t k v,
      ¬ OrigIsTop P q k →
      evalN P S n q t →
      t[k]? = some v →
      ValOfOrig P S q k v := by
  intro n
  induction n with
  | zero =>
    intro _ _ _ _ _ h
    exact False.elim h
  | succ n ih =>
    intro q t k v hnotTop hstep htk
    rcases hstep with hprev | ⟨f, hf, hfq, hft⟩ | ⟨r, hr, hrq, θ, hbody, hhead⟩
    · exact ih q t k v hnotTop hprev htk
    · -- Base fact: `O-Const`
      subst hfq; subst hft
      exact Or.inl ⟨f.pred, k, OrigReach.refl _ _, Or.inl ⟨f, hf, rfl, htk⟩⟩
    · -- Rule firing: inspect head term at column `k`
      rcases hhead with ⟨hlen, hmatch⟩
      have hklt : k < r.headArgs.length := by
        rw [← hlen]
        cases Nat.lt_or_ge k t.length with
        | inl hlt => exact hlt
        | inr hge =>
          have hnone : t[k]? = none := List.getElem?_eq_none hge
          rw [hnone] at htk
          cases htk
      have hht : r.headArgs[k]? = some r.headArgs[k] := List.getElem?_eq_getElem hklt
      have hm := hmatch k r.headArgs[k] hht
      cases hterm : r.headArgs[k] with
      | const c =>
        rw [hterm] at hht hm
        simp only at hm
        rw [hm] at htk
        have hvc : c = v := Option.some.inj htk
        subst hvc
        exact Or.inl ⟨q, k, OrigReach.refl _ _, Or.inr ⟨r, hr, hrq, hht⟩⟩
      | expr =>
        rw [hterm] at hht
        exfalso
        exact hnotTop ⟨q, k, OrigReach.refl _ _, ⟨r, hr, hrq, Or.inl hht⟩⟩
      | var x =>
        rw [hterm] at hht hm
        simp only at hm
        rw [hm] at htk
        have hvx : θ x = v := Option.some.inj htk
        -- Since `¬ OrigIsTop P q k`, variable `x` must be bound by some positive body atom
        have hbound : ∃ a ∈ r.body, ∃ (j : Nat), a.args[j]? = some (Term.var x) :=
          Classical.byContradiction fun hunbound =>
            hnotTop ⟨q, k, OrigReach.refl _ _, ⟨r, hr, hrq, Or.inr ⟨x, hht, hunbound⟩⟩⟩
        -- Split on whether any store atom binds `x` (`O-Store` takes priority over `O-Derived`)
        by_cases hstore : BoundByStore r.body x
        · -- `O-Store` case
          rcases hstore with ⟨a, ha, hakind, j, haj⟩
          have haholds := hbody a ha
          unfold AtomHolds at haholds
          rw [hakind] at haholds
          have hval : (evalTerms θ a.args)[j]? = some v := by
            have := getElem?_evalTerms θ a.args j (Term.var x) haj
            simpa [evalTerm, hvx] using this
          refine Or.inr ⟨a.pred, j, ⟨q, k, OrigReach.refl _ _, ?_⟩, evalTerms θ a.args, haholds, hval⟩
          exact ⟨r, hr, hrq, x, hht, a, ha, hakind, rfl, haj⟩
        · -- `O-Derived` case
          rcases hbound with ⟨a, ha, j, haj⟩
          have hakind : a.kind = .derived := by
            cases hk : a.kind with
            | store =>
              exfalso
              exact hstore ⟨a, ha, hk, j, haj⟩
            | derived => rfl
          have haholds := hbody a ha
          unfold AtomHolds at haholds
          rw [hakind] at haholds
          have hdirect : DirectDerived P q k a.pred j :=
            ⟨r, hr, hrq, x, hht, hstore, a, ha, hakind, rfl, haj⟩
          have hreach : OrigReach P q k a.pred j :=
            OrigReach.step hdirect (OrigReach.refl _ _)
          have hnotTop' : ¬ OrigIsTop P a.pred j :=
            origIsTop_of_reach hreach hnotTop
          have hval : (evalTerms θ a.args)[j]? = some v := by
            have := getElem?_evalTerms θ a.args j (Term.var x) haj
            simpa [evalTerm, hvx] using this
          have hv' : ValOfOrig P S a.pred j v :=
            ih a.pred (evalTerms θ a.args) j v hnotTop' haholds hval
          exact valOfOrig_mono hreach hv'

/-- **Theorem 1 (Origin Soundness).**
    For any Datalog program `P` and store `S`, if `orig*(q, k) ≠ ⊤`, then every
    derivable tuple `t ∈ q*` satisfies `t[k] ∈ Val(orig*(q, k))`. -/
theorem origin_sound (P : Program) (S : Store) (q : Pred) (t : Tuple) (k : Nat) (v : Val)
    (hnotTop : ¬ OrigIsTop P q k)
    (hder : Derives P S q t)
    (htk : t[k]? = some v) :
    ValOfOrig P S q k v := by
  rcases hder with ⟨n, hn⟩
  exact origin_sound_round P S n q t k v hnotTop hn htk

/-! ### Position Codecs (`Below` and `Compact`) and Corollary 1 -/

/-- A position codec of width `width` mapping values in its domain bijectively to
    `{0, ..., width - 1}`. -/
structure Codec where
  width : Nat
  encode : Val → Option Nat
  decode : Nat → Option Val
  encode_lt : ∀ v i, encode v = some i → i < width
  decode_encode : ∀ v i, encode v = some i → decode i = some v
  encode_decode : ∀ i v, decode i = some v → encode v = some i

/-- Domain predicate `v ∈ dom(π)`. -/
def Codec.inDom (π : Codec) (v : Val) : Prop :=
  ∃ i, π.encode v = some i

/-- Injectivity of `Codec.encode` follows immediately from `decode_encode`. -/
theorem Codec.encode_inj (π : Codec) {v₁ v₂ : Val} {i : Nat}
    (h₁ : π.encode v₁ = some i) (h₂ : π.encode v₂ = some i) : v₁ = v₂ := by
  have d₁ := π.decode_encode v₁ i h₁
  have d₂ := π.decode_encode v₂ i h₂
  rw [d₁] at d₂
  exact Option.some.inj d₂

/-- Identity codec `Below(d)`: `π(v) = v` for `v < d`, undefined otherwise. -/
def Codec.below (d : Nat) : Codec where
  width := d
  encode v := if v < d then some v else none
  decode i := if i < d then some i else none
  encode_lt := by
    intro v i h
    split at h
    · cases h; assumption
    · cases h
  decode_encode := by
    intro v i h
    split at h
    · cases h; simp [*]
    · cases h
  encode_decode := by
    intro i v h
    split at h
    · cases h; simp [*]
    · cases h

/-- Compact codec `Compact(vs)` backed by a duplicate-free list `vs` of domain values. -/
def Codec.compact (vs : List Val) (hnodup : vs.Nodup) : Codec where
  width := vs.length
  encode v := vs.idxOf? v
  decode i := vs[i]?
  encode_lt := by
    intro v i h
    exact (List.idxOf?_eq_some_iff.mp h).1
  decode_encode := by
    intro v i h
    obtain ⟨hlt, hget, _⟩ := List.idxOf?_eq_some_iff.mp h
    rw [List.getElem?_eq_getElem hlt, hget]
  encode_decode := by
    intro i v h
    have hlt : i < vs.length := by
      cases Nat.lt_or_ge i vs.length with
      | inl hlt => exact hlt
      | inr hge =>
        rw [List.getElem?_eq_none hge] at h
        cases h
    rw [List.getElem?_eq_getElem hlt] at h
    have hv : vs[i] = v := Option.some.inj h
    rw [List.idxOf?_eq_some_iff]
    refine ⟨hlt, hv, ?_⟩
    intro j hj heq
    have hne : j ≠ i := Nat.ne_of_lt hj
    have hneq := (List.pairwise_iff_getElem.mp hnodup) j i (Nat.lt_trans hj hlt) hlt hj
    exact hneq (heq.trans hv.symm)

/-- Per-column store bound summary: every value appearing in store column `(e, j)`
    satisfies `v < bound e j`. -/
def StoreBoundsValid (S : Store) (bound : Pred → Nat → Nat) : Prop :=
  ∀ e j u v, S e u → u[j]? = some v → v < bound e j

/-- **Corollary 1a (Identity Codec Coverage).**
    If `orig*(q, k) ≠ ⊤` and `d` upper-bounds every reachable store column and
    ground constant in `orig*(q, k)`, then every derivable value in `(q, k)` lies
    in `dom(Below(d))`. -/
theorem codec_below_coverage (P : Program) (S : Store) (bound : Pred → Nat → Nat)
    (hbounds : StoreBoundsValid S bound)
    (q : Pred) (k : Nat) (d : Nat)
    (hnotTop : ¬ OrigIsTop P q k)
    (hconst : ∀ c, OrigConsts P q k c → c < d)
    (hstore : ∀ e j, OrigStores P q k e j → bound e j ≤ d) :
    ∀ t v, Derives P S q t → t[k]? = some v → (Codec.below d).inDom v := by
  intro t v hder htk
  have hv := origin_sound P S q t k v hnotTop hder htk
  have hlt : v < d := by
    rcases hv with hc | ⟨e, j, hs, u, hsu, huj⟩
    · exact hconst v hc
    · exact Nat.lt_of_lt_of_le (hbounds e j u v hsu huj) (hstore e j hs)
  exact ⟨v, by simp [Codec.below, hlt]⟩

/-- **Corollary 1b (Compact Codec Coverage).**
    If `orig*(q, k) ≠ ⊤` and duplicate-free list `vs` enumerates `Val(orig*(q, k))`,
    then every derivable value in `(q, k)` lies in `dom(Compact(vs))`. -/
theorem codec_compact_coverage (P : Program) (S : Store)
    (q : Pred) (k : Nat) (vs : List Val) (hnodup : vs.Nodup)
    (hnotTop : ¬ OrigIsTop P q k)
    (hcover : ∀ v, ValOfOrig P S q k v → v ∈ vs) :
    ∀ t v, Derives P S q t → t[k]? = some v → (Codec.compact vs hnodup).inDom v := by
  intro t v hder htk
  have hv := origin_sound P S q t k v hnotTop hder htk
  have hmem : v ∈ vs := hcover v hv
  obtain ⟨i, hlt, hget⟩ := List.getElem_of_mem hmem
  have hdec : (Codec.compact vs hnodup).decode i = some v := by
    simp [Codec.compact, List.getElem?_eq_getElem hlt, hget]
  exact ⟨i, (Codec.compact vs hnodup).encode_decode i v hdec⟩

end AdaptiveDense
