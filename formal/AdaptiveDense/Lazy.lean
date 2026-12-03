import AdaptiveDense.Lifting

/-!
# Adaptive Round-Boundary Lazy Promotion (`PlannedBits`)

Mechanizes Section 5 of *Origin-Guided Adaptive Representations and Pass-Through
Word-OR Lifting for Unannotated Datalog*:
- Representation-polymorphic binary table `Table` (`hashed`, `bits`, `matrix`, `lazy`)
- **Definition 2 (`RepInv`)**: table representation invariant at round boundary `t`
- Concrete `maybePromote` transition (`Lazy → Bits / Matrix / Hashed`)
- **Theorem 4 (`promote_preserves_repInv`)**: `maybePromote` preserves `RepInv`
  for every branch (below threshold, out-of-domain fallback, `Bits` backfill,
  and `Matrix` backfill with exact `full`, `delta`, `changed`, and `changedCols`)
- **Proposition 1 (`sparse_zero_bit_alloc` & `promote_at_most_once`)**: sparse
  relations allocate 0 dense bytes, and each relation promotes at most once
-/

namespace AdaptiveDense

/-- Planned dense representation deferred inside `TableState.lazy`. -/
inductive PlannedDense where
  | bits (c0 c1 : Codec)
  | matrix (carry : CarryCol) (rowCodec colCodec : Codec)

/-- The four representation states of a binary table `T_R = (log, deltaStart, state)`. -/
inductive TableState where
  | hashed (mem : Val → Val → Prop)
  | bits (c0 c1 : Codec) (bit : Nat → Nat → Bool)
  | matrix (mat : BitMatrix)
  | lazy (mem : Val → Val → Prop) (plan : PlannedDense) (threshold : Nat)

/-- Representation-polymorphic binary table at the boundary after round `t`:
    `log` is the append-only duplicate-free list of committed pairs `(a, b)`,
    and `deltaStart` marks the start index of round `t`'s delta slice
    `δ_t = log.drop deltaStart`. -/
structure BinaryTable where
  log : List (Val × Val)
  deltaStart : Nat
  state : TableState

/-- The round-`t` delta slice `δ_t = L[n_{t-1} .. n_t)`. -/
def BinaryTable.deltaSlice (T : BinaryTable) : List (Val × Val) :=
  T.log.drop T.deltaStart

/-- Relation membership in `T`'s log (`set(L)`). -/
def BinaryTable.fullRel (T : BinaryTable) (a b : Val) : Prop :=
  (a, b) ∈ T.log

/-- Relation membership in `T`'s round-`t` delta (`set(δ_t)`). -/
def BinaryTable.deltaRel (T : BinaryTable) (a b : Val) : Prop :=
  (a, b) ∈ T.deltaSlice

/-- Whether `T` currently holds an allocated dense bitset or bit-matrix. -/
def BinaryTable.hasDenseAlloc (T : BinaryTable) : Bool :=
  match T.state with
  | .hashed _ => false
  | .lazy _ _ _ => false
  | .bits _ _ _ => true
  | .matrix _ => true

/-- Whether `T` is still in the `lazy` state. -/
def BinaryTable.isLazy (T : BinaryTable) : Bool :=
  match T.state with
  | .lazy _ _ _ => true
  | _ => false

/-- Bitset membership for `TableState.bits`. -/
def BitsMem (c0 c1 : Codec) (bit : Nat → Nat → Bool) (a b : Val) : Prop :=
  ∃ i0 i1, c0.encode a = some i0 ∧ c1.encode b = some i1 ∧ bit i0 i1 = true

/-- **Definition 2 (Table Representation Invariant `RepInv`).**
    Holds at the boundary after round `t` for target relation `R_full` and delta `R_delta`. -/
structure RepInv (T : BinaryTable) (R_full R_delta : Val → Val → Prop) : Prop where
  nodup : T.log.Nodup
  deltaStart_le : T.deltaStart ≤ T.log.length
  log_iff : ∀ a b, T.fullRel a b ↔ R_full a b
  delta_iff : ∀ a b, T.deltaRel a b ↔ R_delta a b
  state_valid :
    match T.state with
    | .hashed mem => ∀ a b, mem a b ↔ R_full a b
    | .lazy mem _ _ => ∀ a b, mem a b ↔ R_full a b
    | .bits c0 c1 bit =>
        (∀ a b, R_full a b → c0.inDom a ∧ c1.inDom b) ∧
        (∀ a b, BitsMem c0 c1 bit a b ↔ R_full a b)
    | .matrix mat => MatrixInv mat R_full R_delta

/-- Check whether every row in `log` lies in the domain of `(c0, c1)`. -/
def allPairsInDom (c0 c1 : Codec) (log : List (Val × Val)) : Bool :=
  log.all fun (a, b) => (c0.encode a).isSome && (c1.encode b).isSome

/-- Check whether every oriented row in `log` lies in `(rowCodec, colCodec)`. -/
def allOrientedInDom (carry : CarryCol) (rowCodec colCodec : Codec) (log : List (Val × Val)) : Bool :=
  log.all fun (a, b) =>
    let (rv, cv) := orientPair carry a b
    (rowCodec.encode rv).isSome && (colCodec.encode cv).isSome

/-- Backfill a `Bits` array from `log`: bit `(i0, i1)` is set iff some `(a, b) ∈ log`
    encodes to `(i0, i1)`. -/
def backfillBits (c0 c1 : Codec) (log : List (Val × Val)) (i0 i1 : Nat) : Bool :=
  log.any fun (a, b) => c0.encode a == some i0 && c1.encode b == some i1

/-- Backfill an oriented bit-matrix array from a pair list `rows`. -/
def backfillMatrix (carry : CarryCol) (rowCodec colCodec : Codec) (rows : List (Val × Val))
    (ri ci : Nat) : Bool :=
  rows.any fun (a, b) =>
    let (rv, cv) := orientPair carry a b
    rowCodec.encode rv == some ri && colCodec.encode cv == some ci

/-- Compute `changed` row mask from `deltaRows`. -/
def backfillChanged (carry : CarryCol) (rowCodec colCodec : Codec) (deltaRows : List (Val × Val))
    (ri : Nat) : Bool :=
  deltaRows.any fun (a, b) =>
    let (rv, cv) := orientPair carry a b
    rowCodec.encode rv == some ri && (colCodec.encode cv).isSome

/-- Compute `changedCols` column mask from `deltaRows`. -/
def backfillChangedCols (carry : CarryCol) (rowCodec colCodec : Codec)
    (deltaRows : List (Val × Val)) (ci : Nat) : Bool :=
  match colCodec.decode ci with
  | none => false
  | some v =>
    match rowCodec.encode v with
    | none => false
    | some ri => backfillChanged carry rowCodec colCodec deltaRows ri

/-- Construct a promoted `BitMatrix` by backfilling `full` from `T.log`, `delta` from
    `T.deltaSlice`, and refreshing `changed` and `changedCols`. -/
def buildPromotedMatrix (carry : CarryCol) (rowCodec colCodec : Codec) (T : BinaryTable) : BitMatrix where
  carry := carry
  rowCodec := rowCodec
  colCodec := colCodec
  full := backfillMatrix carry rowCodec colCodec T.log
  delta := backfillMatrix carry rowCodec colCodec T.deltaSlice
  changed := backfillChanged carry rowCodec colCodec T.deltaSlice
  changedCols := backfillChangedCols carry rowCodec colCodec T.deltaSlice

/-- Round-boundary `Table::maybe_promote` transition (Figure 2 of the paper). -/
def maybePromote (T : BinaryTable) : BinaryTable :=
  match T.state with
  | .lazy mem plan threshold =>
    if T.log.length < threshold then
      T
    else
      match plan with
      | .bits c0 c1 =>
        if allPairsInDom c0 c1 T.log then
          { T with state := .bits c0 c1 (backfillBits c0 c1 T.log) }
        else
          { T with state := .hashed mem }
      | .matrix carry rowCodec colCodec =>
        if allOrientedInDom carry rowCodec colCodec T.log then
          { T with state := .matrix (buildPromotedMatrix carry rowCodec colCodec T) }
        else
          { T with state := .hashed mem }
  | _ => T

/-! ### Helper lemmas for backfilling -/

private theorem mem_drop_implies_mem {α : Type} {xs : List α} {n : Nat} {x : α}
    (h : x ∈ xs.drop n) : x ∈ xs := by
  have heq : xs.take n ++ xs.drop n = xs := List.take_append_drop n xs
  rw [← heq]
  exact List.mem_append_right _ h

private theorem allPairsInDom_true {c0 c1 : Codec} {log : List (Val × Val)}
    (hall : allPairsInDom c0 c1 log = true) {a b : Val} (hmem : (a, b) ∈ log) :
    c0.inDom a ∧ c1.inDom b := by
  unfold allPairsInDom at hall
  rw [List.all_eq_true] at hall
  have h := hall (a, b) hmem
  simp only [Bool.and_eq_true, Option.isSome_iff_exists] at h
  exact h

private theorem allOrientedInDom_true {carry : CarryCol} {rowCodec colCodec : Codec}
    {log : List (Val × Val)}
    (hall : allOrientedInDom carry rowCodec colCodec log = true)
    {a b : Val} (hmem : (a, b) ∈ log) :
    let (rv, cv) := orientPair carry a b
    rowCodec.inDom rv ∧ colCodec.inDom cv := by
  unfold allOrientedInDom at hall
  rw [List.all_eq_true] at hall
  have h := hall (a, b) hmem
  simp only [Bool.and_eq_true, Option.isSome_iff_exists] at h
  exact h

private theorem backfillBits_iff (c0 c1 : Codec) (log : List (Val × Val))
    (hall : allPairsInDom c0 c1 log = true) (a b : Val) :
    BitsMem c0 c1 (backfillBits c0 c1 log) a b ↔ (a, b) ∈ log := by
  constructor
  · intro ⟨i0, i1, h0, h1, hbit⟩
    unfold backfillBits at hbit
    rw [List.any_eq_true] at hbit
    rcases hbit with ⟨⟨a', b'⟩, hmem, hcond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hcond
    have ha : a = a' := c0.encode_inj h0 hcond.1
    have hb : b = b' := c1.encode_inj h1 hcond.2
    subst ha; subst hb
    exact hmem
  · intro hmem
    obtain ⟨⟨i0, h0⟩, ⟨i1, h1⟩⟩ := allPairsInDom_true hall hmem
    refine ⟨i0, i1, h0, h1, ?_⟩
    unfold backfillBits
    rw [List.any_eq_true]
    exact ⟨(a, b), hmem, by simp [h0, h1]⟩

private theorem backfillMatrix_iff (carry : CarryCol) (rowCodec colCodec : Codec)
    (rows : List (Val × Val))
    (hall : ∀ a b, (a, b) ∈ rows →
      let (rv, cv) := orientPair carry a b
      rowCodec.inDom rv ∧ colCodec.inDom cv)
    (M : BitMatrix)
    (hcarry : M.carry = carry) (hrc : M.rowCodec = rowCodec) (hcc : M.colCodec = colCodec)
    (a b : Val) :
    MatrixMem M (backfillMatrix carry rowCodec colCodec rows) a b ↔ (a, b) ∈ rows := by
  unfold MatrixMem
  rw [hcarry, hrc, hcc]
  constructor
  · intro ⟨ri, ci, hri, hci, hbit⟩
    unfold backfillMatrix at hbit
    rw [List.any_eq_true] at hbit
    rcases hbit with ⟨⟨a', b'⟩, hmem, hcond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hcond
    have hr_eq : (orientPair carry a b).1 = (orientPair carry a' b').1 :=
      rowCodec.encode_inj hri hcond.1
    have hc_eq : (orientPair carry a b).2 = (orientPair carry a' b').2 :=
      colCodec.encode_inj hci hcond.2
    have hpair : (a, b) = (a', b') := by
      have h1 := unorient_orient carry a b
      have h2 := unorient_orient carry a' b'
      rw [hr_eq, hc_eq] at h1
      rw [← h1, h2]
    cases hpair
    exact hmem
  · intro hmem
    obtain ⟨⟨ri, hri⟩, ⟨ci, hci⟩⟩ := hall a b hmem
    refine ⟨ri, ci, hri, hci, ?_⟩
    unfold backfillMatrix
    rw [List.any_eq_true]
    refine ⟨(a, b), hmem, ?_⟩
    simp only [Bool.and_eq_true, beq_iff_eq]
    exact ⟨hri, hci⟩

private theorem backfillChanged_iff (carry : CarryCol) (rowCodec colCodec : Codec)
    (deltaRows : List (Val × Val)) (ri : Nat) :
    backfillChanged carry rowCodec colCodec deltaRows ri = true ↔
      ∃ ci, ci < colCodec.width ∧ backfillMatrix carry rowCodec colCodec deltaRows ri ci = true := by
  unfold backfillChanged backfillMatrix
  constructor
  · intro h
    rw [List.any_eq_true] at h
    rcases h with ⟨⟨a, b⟩, hmem, hcond⟩
    simp only [Bool.and_eq_true, beq_iff_eq, Option.isSome_iff_exists] at hcond
    rcases hcond with ⟨hri, ci, hci⟩
    refine ⟨ci, colCodec.encode_lt _ ci hci, ?_⟩
    rw [List.any_eq_true]
    exact ⟨(a, b), hmem, by simp [hri, hci]⟩
  · intro ⟨ci, _, h⟩
    rw [List.any_eq_true] at h
    rcases h with ⟨⟨a, b⟩, hmem, hcond⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at hcond
    rw [List.any_eq_true]
    exact ⟨(a, b), hmem, by simp [hcond.1, hcond.2]⟩

private theorem backfillChangedCols_iff (carry : CarryCol) (rowCodec colCodec : Codec)
    (deltaRows : List (Val × Val)) (ci : Nat) :
    backfillChangedCols carry rowCodec colCodec deltaRows ci = true ↔
      ∃ v ri, colCodec.decode ci = some v ∧ rowCodec.encode v = some ri ∧
        backfillChanged carry rowCodec colCodec deltaRows ri = true := by
  unfold backfillChangedCols
  cases hdec : colCodec.decode ci with
  | none =>
    simp
  | some v =>
    dsimp only
    cases henc : rowCodec.encode v with
    | none =>
      simp [henc]
    | some ri =>
      simp [henc]

private theorem backfillMatrix_inBounds (carry : CarryCol) (rowCodec colCodec : Codec)
    (rows : List (Val × Val)) (ri ci : Nat)
    (h : backfillMatrix carry rowCodec colCodec rows ri ci = true) :
    ci < colCodec.width := by
  unfold backfillMatrix at h
  rw [List.any_eq_true] at h
  rcases h with ⟨⟨a, b⟩, _, hcond⟩
  simp only [Bool.and_eq_true, beq_iff_eq] at hcond
  exact colCodec.encode_lt _ ci hcond.2

/-- **Theorem 4 (Promotion Invariant Preservation).**
    If `RepInv T R_full R_delta` holds after round `t`, then `RepInv (maybePromote T) R_full R_delta`
    also holds, and the underlying log and delta slice are untouched. -/
theorem promote_preserves_repInv
    (T : BinaryTable) (R_full R_delta : Val → Val → Prop)
    (hinv : RepInv T R_full R_delta) :
    RepInv (maybePromote T) R_full R_delta := by
  cases hst : T.state with
  | hashed mem =>
    simpa [maybePromote, hst] using hinv
  | bits c0 c1 bit =>
    simpa [maybePromote, hst] using hinv
  | matrix mat =>
    simpa [maybePromote, hst] using hinv
  | lazy mem plan threshold =>
    unfold maybePromote
    rw [hst]
    dsimp only
    split
    · -- Below threshold: table unchanged
      exact hinv
    · -- At or above threshold: inspect planned dense representation
      cases plan with
      | bits c0 c1 =>
        dsimp only
        split
        · -- Promotion to `Bits` succeeds
          rename_i hall
          refine ⟨hinv.nodup, hinv.deltaStart_le, hinv.log_iff, hinv.delta_iff, ?_⟩
          constructor
          · intro a b hr
            exact allPairsInDom_true hall ((hinv.log_iff a b).mpr hr)
          · intro a b
            rw [backfillBits_iff c0 c1 T.log hall a b]
            exact hinv.log_iff a b
        · -- Out-of-domain fallback to `Hashed`
          refine ⟨hinv.nodup, hinv.deltaStart_le, hinv.log_iff, hinv.delta_iff, ?_⟩
          have hmem := hinv.state_valid
          rw [hst] at hmem
          exact hmem
      | matrix carry rowCodec colCodec =>
        dsimp only
        split
        · -- Promotion to `Matrix` succeeds
          rename_i hall
          refine ⟨hinv.nodup, hinv.deltaStart_le, hinv.log_iff, hinv.delta_iff, ?_⟩
          have hall_delta : ∀ a b, (a, b) ∈ T.deltaSlice →
              let (rv, cv) := orientPair carry a b
              rowCodec.inDom rv ∧ colCodec.inDom cv := fun a b hmem =>
            allOrientedInDom_true hall (mem_drop_implies_mem hmem)
          refine {
            full_inDom := fun a b hr =>
              allOrientedInDom_true hall ((hinv.log_iff a b).mpr hr)
            delta_sub_full := fun a b hd =>
              (hinv.log_iff a b).mp (mem_drop_implies_mem ((hinv.delta_iff a b).mpr hd))
            full_iff := fun a b => by
              change MatrixMem (buildPromotedMatrix carry rowCodec colCodec T)
                (backfillMatrix carry rowCodec colCodec T.log) a b ↔ R_full a b
              rw [backfillMatrix_iff carry rowCodec colCodec T.log
                    (fun a b h => allOrientedInDom_true hall h)
                    (buildPromotedMatrix carry rowCodec colCodec T) rfl rfl rfl a b]
              exact hinv.log_iff a b
            delta_iff := fun a b => by
              change MatrixMem (buildPromotedMatrix carry rowCodec colCodec T)
                (backfillMatrix carry rowCodec colCodec T.deltaSlice) a b ↔ R_delta a b
              rw [backfillMatrix_iff carry rowCodec colCodec T.deltaSlice
                    hall_delta
                    (buildPromotedMatrix carry rowCodec colCodec T) rfl rfl rfl a b]
              exact hinv.delta_iff a b
            changed_iff := fun ri =>
              backfillChanged_iff carry rowCodec colCodec T.deltaSlice ri
            changedCols_iff := fun ci =>
              backfillChangedCols_iff carry rowCodec colCodec T.deltaSlice ci
            delta_inBounds := fun ri ci h =>
              backfillMatrix_inBounds carry rowCodec colCodec T.deltaSlice ri ci h
          }
        · -- Out-of-domain fallback to `Hashed`
          refine ⟨hinv.nodup, hinv.deltaStart_le, hinv.log_iff, hinv.delta_iff, ?_⟩
          have hmem := hinv.state_valid
          rw [hst] at hmem
          exact hmem

/-- **Corollary of Theorem 4 (Log & Delta Preservation).**
    `maybePromote` leaves the committed tuple log and round-`t` delta slice identical,
    so any rule reading `T` (or lifted via Theorem 2 & Theorem 3 after pipeline invalidation)
    derives the exact same round-`t+1` tuples. -/
theorem promote_preserves_semantics (T : BinaryTable) :
    (maybePromote T).log = T.log ∧ (maybePromote T).deltaSlice = T.deltaSlice := by
  cases hst : T.state with
  | hashed _ => simp [maybePromote, hst]
  | bits _ _ _ => simp [maybePromote, hst]
  | matrix _ => simp [maybePromote, hst]
  | lazy _ plan _ =>
    unfold maybePromote
    rw [hst]
    dsimp only
    split
    · exact ⟨rfl, rfl⟩
    · cases plan <;> dsimp only <;> split <;> exact ⟨rfl, rfl⟩

/-! ### Proposition 1: Sparse Memory Savings and At-Most-Once Promotion -/

/-- **Proposition 1a (Zero Dense Waste on Sparse Relations).**
    Whenever a lazy table has fewer than `threshold` committed rows (`|L| < τ`),
    `maybePromote` leaves it unallocated (`hasDenseAlloc = false`). -/
theorem sparse_zero_bit_alloc (T : BinaryTable) (mem : Val → Val → Prop)
    (plan : PlannedDense) (threshold : Nat)
    (hst : T.state = .lazy mem plan threshold)
    (hsparse : T.log.length < threshold) :
    (maybePromote T).hasDenseAlloc = false := by
  simp [maybePromote, hst, hsparse, BinaryTable.hasDenseAlloc]

/-- **Proposition 1b (At-Most-Once Promotion / Idempotence).**
    Once a table reaches threshold (`|L| ≥ τ`), `maybePromote` leaves the `lazy` state
    permanently (`isLazy = false`), and any subsequent `maybePromote` is a no-op. -/
theorem promote_leaves_lazy (T : BinaryTable) (mem : Val → Val → Prop)
    (plan : PlannedDense) (threshold : Nat)
    (hst : T.state = .lazy mem plan threshold)
    (hge : threshold ≤ T.log.length) :
    (maybePromote T).isLazy = false := by
  have hnotlt : ¬ T.log.length < threshold := Nat.not_lt.mpr hge
  unfold maybePromote
  rw [hst]
  dsimp only
  simp only [hnotlt, ↓reduceIte]
  cases plan <;> dsimp only <;> split <;> rfl

theorem promote_nonlazy_noop (T : BinaryTable) (h : T.isLazy = false) :
    maybePromote T = T := by
  cases hst : T.state with
  | hashed _ => simp [maybePromote, hst]
  | bits _ _ _ => simp [maybePromote, hst]
  | matrix _ => simp [maybePromote, hst]
  | lazy _ _ _ => simp [BinaryTable.isLazy, hst] at h

theorem promote_idempotent (T : BinaryTable) :
    maybePromote (maybePromote T) = maybePromote T := by
  cases hst : T.state with
  | hashed _ => simp [maybePromote, hst]
  | bits _ _ _ => simp [maybePromote, hst]
  | matrix _ => simp [maybePromote, hst]
  | lazy mem plan threshold =>
    by_cases hlt : T.log.length < threshold
    · simp [maybePromote, hst, hlt]
    · have hnotlazy := promote_leaves_lazy T mem plan threshold hst (Nat.le_of_not_lt hlt)
      exact promote_nonlazy_noop (maybePromote T) hnotlazy

end AdaptiveDense
