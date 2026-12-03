/-!
# Core Stratified Datalog Model

Models the core dense-universe Datalog syntax and bottom-up semi-naive semantics
formalized in Section 2 of *Origin-Guided Adaptive Representations and
Pass-Through Word-OR Lifting for Unannotated Datalog*.
-/

namespace AdaptiveDense

/-- Tagged dense value universe `U`: integers in `[0, 2^31)` are self-encoded
    and dictionary-numbered values occupy `[2^31, 2^32)`. -/
abbrev Val := Nat

/-- Predicate identifier (extensional store or intensional derived). -/
abbrev Pred := Nat

/-- Variable identifier in a rule. -/
abbrev Var := Nat

/-- A tuple of values. -/
abbrev Tuple := List Val

/-- A term in a Datalog atom: either a variable or a ground constant. -/
inductive Term where
  | var (v : Var)
  | const (c : Val)
  deriving DecidableEq, Repr

/-- Whether a predicate belongs to the extensional store (`E`) or intensional
    derived set (`I`). -/
inductive PredKind where
  | store
  | derived
  deriving DecidableEq, Repr

/-- A positive body atom `Q(t_0, ..., t_{m-1})`. -/
structure Atom where
  kind : PredKind
  pred : Pred
  args : List Term
  deriving DecidableEq, Repr

/-- A range-restricted Datalog rule `H(headArgs) :- body`.
    Head terms that are aggregates or arithmetic expressions are modeled as
    `HeadTerm.expr` (which receives origin `⊤`). -/
inductive HeadTerm where
  | var (v : Var)
  | const (c : Val)
  | expr
  deriving DecidableEq, Repr

structure Rule where
  headPred : Pred
  headArgs : List HeadTerm
  body : List Atom
  deriving DecidableEq, Repr

/-- A ground fact `R(c_0, ..., c_{m-1}) ∈ F`. -/
structure GroundFact where
  pred : Pred
  tuple : Tuple
  deriving DecidableEq, Repr

/-- A Datalog program `P = (F, R)` with ground facts and rules. -/
structure Program where
  facts : List GroundFact
  rules : List Rule
  deriving DecidableEq, Repr

/-- An extensional store `S` mapping each store predicate to its set of tuples. -/
abbrev Store := Pred → Tuple → Prop

/-- An intensional database state mapping each derived predicate to its tuples. -/
abbrev State := Pred → Tuple → Prop

/-- Grounding substitution mapping rule variables to dense values. -/
abbrev Subst := Var → Val

/-- Evaluate a term under a substitution `θ`. -/
def evalTerm (θ : Subst) : Term → Val
  | .var v => θ v
  | .const c => c

/-- Evaluate a list of terms under `θ`. -/
def evalTerms (θ : Subst) (ts : List Term) : Tuple :=
  ts.map (evalTerm θ)

/-- Evaluate a head term when it is a variable or constant. -/
def evalHeadTerm (θ : Subst) : HeadTerm → Option Val
  | .var v => some (θ v)
  | .const c => some c
  | .expr => none

/-- `AtomHolds S I θ a` says ground atom `θ(a)` holds in store `S` / state `I`. -/
def AtomHolds (S : Store) (I : State) (θ : Subst) (a : Atom) : Prop :=
  match a.kind with
  | .store => S a.pred (evalTerms θ a.args)
  | .derived => I a.pred (evalTerms θ a.args)

/-- All positive body atoms hold under `θ`. -/
def BodyHolds (S : Store) (I : State) (θ : Subst) (body : List Atom) : Prop :=
  ∀ a ∈ body, AtomHolds S I θ a

/-- A tuple `t` matches a rule head `headArgs` under `θ`:
    at every column `k`, if `headArgs[k]?` is a variable or constant, `t[k]?` equals
    its evaluation; `expr` columns may take any value. -/
def HeadMatches (θ : Subst) (headArgs : List HeadTerm) (t : Tuple) : Prop :=
  t.length = headArgs.length ∧
  ∀ (k : Nat) (ht : HeadTerm), headArgs[k]? = some ht →
    match ht with
    | HeadTerm.var v => t[k]? = some (θ v)
    | HeadTerm.const c => t[k]? = some c
    | HeadTerm.expr => True

/-- Range restriction: every variable appearing in a rule's head appears in at
    least one positive body atom. -/
def RangeRestricted (P : Program) : Prop :=
  ∀ r ∈ P.rules, ∀ v, HeadTerm.var v ∈ r.headArgs →
    ∃ a ∈ r.body, ∃ (j : Nat), a.args[j]? = some (Term.var v)

/-- Immediate consequence operator `T_P(I)` over store `S`. -/
def step (P : Program) (S : Store) (I : State) (q : Pred) (t : Tuple) : Prop :=
  I q t ∨
  (∃ f ∈ P.facts, f.pred = q ∧ f.tuple = t) ∨
  (∃ r ∈ P.rules, r.headPred = q ∧ ∃ θ, BodyHolds S I θ r.body ∧ HeadMatches θ r.headArgs t)

/-- Round-`n` derived state `R^(n)` starting from the empty intensional state. -/
def evalN (P : Program) (S : Store) : Nat → State
  | 0 => fun _ _ => False
  | n + 1 => step P S (evalN P S n)

/-- Least fixpoint `R*`: tuples derivable in finitely many rounds. -/
def Derives (P : Program) (S : Store) (q : Pred) (t : Tuple) : Prop :=
  ∃ n, evalN P S n q t

/-- Monotonicity of `evalN` in the round index. -/
theorem evalN_mono (P : Program) (S : Store) {m n : Nat} (h : m ≤ n) :
    ∀ q t, evalN P S m q t → evalN P S n q t := by
  induction h with
  | refl => intro _ _ hq; exact hq
  | @step k _ ih =>
    intro q t hq
    exact Or.inl (ih q t hq)

/-- Helper: looking up index `j` in `ts.map f` yields `f` applied to `ts[j]?`. -/
theorem getElem?_evalTerms (θ : Subst) (ts : List Term) (j : Nat) (t : Term)
    (h : ts[j]? = some t) :
    (evalTerms θ ts)[j]? = some (evalTerm θ t) := by
  simp [evalTerms, h]

end AdaptiveDense
