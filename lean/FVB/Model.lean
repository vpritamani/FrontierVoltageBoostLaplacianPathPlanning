import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Max
import Mathlib.Logic.Relation
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# Frontier Voltage Boost: the model

This file states the algorithm exactly as it runs, so that every theorem in this
development is about the algorithm itself and not about an idealisation of it.

* A **map** has finitely many cells. Every cell has four neighbour slots. A slot may
  point back at the cell itself, which is how edge padding at the map border is
  modelled. Some cells are **obstacles**, and one free cell is the **goal**.
* Values live in any linearly ordered field `K` (for example `ℝ` or `ℚ`).
* A sweep replaces every free cell by its neighbour average. The four neighbour values
  are combined by a function `sum4`. Exact arithmetic uses `a + b + c + d`; the
  floating-point file uses rounded partial sums instead.
* Round `r = 1, 2, …` uses the ceiling `r`. It sets every free cell and obstacle to
  the ceiling, keeps frozen cells fixed, runs `nL` sweeps, and then freezes every free
  cell whose value is strictly below `ceiling - ε`.
-/

set_option linter.unusedSectionVars false

namespace FVB

open Finset

/-- A map: four neighbour slots per cell, obstacle cells, and a goal that is not an obstacle. -/
structure Map (V : Type*) where
  nbr : V → Fin 4 → V
  obs : Finset V
  goal : V
  goal_not_obs : goal ∉ obs

/-- The tuning parameters of a run and the arithmetic used by a sweep. -/
structure Params (K : Type*) where
  /-- Jacobi sweeps per round (`n_L`). -/
  nL : ℕ
  /-- Freezing tolerance `ε`. -/
  ε : K
  /-- How a sweep adds the four neighbour values. -/
  sum4 : K → K → K → K → K

/-- The state between rounds: frozen cells, their frozen values, and the round in which
each froze (the goal has round 0). Values of cells that are not frozen are irrelevant. -/
structure State (V K : Type*) where
  S : Finset V
  Φ : V → K
  rnd : V → ℕ

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type*} [Fintype V] [DecidableEq V]
variable (M : Map V) (P : Params K)

/-- Cells that a round updates: neither frozen nor obstacles. -/
def freeCells (S : Finset V) : Finset V :=
  univ.filter (fun x => x ∉ S ∧ x ∉ M.obs)

/-- The neighbour average as computed by a sweep. -/
def avg (u : V → K) (x : V) : K :=
  P.sum4 (u (M.nbr x 0)) (u (M.nbr x 1)) (u (M.nbr x 2)) (u (M.nbr x 3)) / 4

/-- One Jacobi sweep: free cells take their neighbour average; every other cell keeps its
value. -/
def sweep (S : Finset V) (u : V → K) : V → K :=
  fun x => if x ∈ freeCells M S then avg M P u x else u x

/-- The field at the start of a round with ceiling `c`: frozen cells keep their frozen
values, every other cell (free or obstacle) is set to the ceiling. -/
def startField (st : State V K) (c : K) : V → K :=
  fun x => if x ∈ st.S then st.Φ x else c

/-- The field after the `nL` sweeps of a round with ceiling `c`. -/
def field (st : State V K) (c : K) : V → K :=
  (sweep M P st.S)^[P.nL] (startField st c)

/-- Cells that freeze in a round with ceiling `c`: free cells strictly below `c - ε`. -/
def newly (st : State V K) (c : K) : Finset V :=
  (freeCells M st.S).filter (fun x => field M P st c x < c - P.ε)

/-- Round `r` (ceiling `r`) applied to a state. -/
def step (r : ℕ) (st : State V K) : State V K where
  S := st.S ∪ newly M P st (r : K)
  Φ := fun x => if x ∈ st.S then st.Φ x else field M P st (r : K) x
  rnd := fun x => if x ∈ st.S then st.rnd x else r

/-- Before the first round only the goal is frozen, at value 0. -/
def init : State V K where
  S := {M.goal}
  Φ := fun _ => 0
  rnd := fun _ => 0

/-- The state after `r` rounds. -/
def run : ℕ → State V K
  | 0 => init M
  | r + 1 => step M P (r + 1) (run r)

/-- Exact arithmetic for a sweep. -/
def exactSum (a b c d : K) : K := a + b + c + d

/-- The hypotheses on `sum4` used for exact-arithmetic and floating-point results alike:
it is monotone in each argument and exact on the ceilings `n + n + n + n = 4 n`
(for `n = 0` this says that four zeros add to zero). -/
structure GoodSum (sum4 : K → K → K → K → K) : Prop where
  mono : ∀ a b c d a' b' c' d' : K, a ≤ a' → b ≤ b' → c ≤ c' → d ≤ d' →
    sum4 a b c d ≤ sum4 a' b' c' d'
  ceil : ∀ n : ℕ, sum4 (n : K) n n n = 4 * n

/-- Proving a statement for each of the four neighbour slots. -/
theorem fin4_cases {p : Fin 4 → Prop} (h0 : p 0) (h1 : p 1) (h2 : p 2) (h3 : p 3) :
    ∀ i, p i := by
  intro i; fin_cases i <;> assumption

theorem exactSum_good : GoodSum (exactSum : K → K → K → K → K) where
  mono := by intro a b c d a' b' c' d' h1 h2 h3 h4; unfold exactSum; linarith
  ceil := by intro n; unfold exactSum; ring

end FVB
