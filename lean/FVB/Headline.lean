import FVB.Float
import Mathlib.Basic.Real.Basic

/-!
# The headline results, stated over the real numbers

Each theorem here restates a result from the other files with values in `ℝ`, so that the exact
claim can be read in one place. The general versions hold over any ordered field.

Setting: any map with four neighbour slots per cell (a grid with edge padding is one), any
number of sweeps per round `nL`, any tolerance `ε ≥ 0`, after any number of rounds `R`.
"Exact" means a sweep adds the four neighbour values exactly; "floating point" means it adds
them as `fl(fl(fl(a + b) + c) + d)` for a rounding `fl` with unit roundoff `u`
(`u = 2^-53` for IEEE doubles).
-/

set_option linter.unusedSectionVars false

namespace FVB.Headline

open FVB Relation

variable {V : Type*} [Fintype V] [DecidableEq V] {M : Map V} {P : Params ℝ}

/-! ## Exact arithmetic -/

section exact
variable (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε)
include hsum hε

/-- **No local minima.** No nonempty set `C` of frozen cells, away from the goal and all at one
value `m`, has every neighbour inside `C`, unfrozen, or strictly above `m`. (No connectivity is
assumed, so this rules out regional minima of every shape.) -/
theorem no_local_minima (R : ℕ) (C : Finset V) (hne : C.Nonempty) (hCS : C ⊆ (run M P R).S)
    (hgoal : M.goal ∉ C) (m : ℝ) (hval : ∀ x ∈ C, (run M P R).Φ x = m)
    (hmin : ∀ x ∈ C, ∀ i, M.nbr x i ∈ C ∨ M.nbr x i ∉ (run M P R).S ∨
      m < (run M P R).Φ (M.nbr x i)) : False :=
  no_spurious_minimum hsum hε R C hne hCS hgoal m hval hmin

/-- **Every frozen cell other than the goal has a neighbour that is not higher.** -/
theorem has_lower_or_equal_neighbour {R : ℕ} {x : V} (hx : x ∈ (run M P R).S)
    (hxg : x ≠ M.goal) :
    ∃ i, M.nbr x i ≠ x ∧ M.nbr x i ∈ (run M P R).S ∧
      (run M P R).Φ (M.nbr x i) ≤ (run M P R).Φ x :=
  no_strict_local_min hsum hε hx hxg

/-- **Flats are exact ties.** If a frozen cell other than the goal has no strictly lower frozen
neighbour, then all four neighbours are frozen, have exactly its value, and froze no later. -/
theorem flats_are_exact_ties {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hflat : ∀ i, M.nbr x i ∈ (run M P R).S → (run M P R).Φ x ≤ (run M P R).Φ (M.nbr x i)) :
    ∀ i, M.nbr x i ∈ (run M P R).S ∧ (run M P R).Φ (M.nbr x i) = (run M P R).Φ x ∧
      (run M P R).rnd (M.nbr x i) ≤ (run M P R).rnd x :=
  flat_is_exact_tie hsum hε hx hxg hflat

/-- **No flat cell at the frontier.** A frozen cell next to a cell that was not frozen by the
end of its round has a strictly lower frozen neighbour, lower by at least a third of how far the
cell went below its round's threshold `rnd - ε`. -/
theorem frontier_not_flat {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    {i : Fin 4} (hfront : M.nbr x i ∉ (run M P ((run M P R).rnd x)).S) :
    ∃ j, M.nbr x j ∈ (run M P R).S ∧
      (run M P R).Φ (M.nbr x j) ≤ (run M P R).Φ x -
        (((run M P R).rnd x : ℝ) - P.ε - (run M P R).Φ x) / 3 := by
  obtain ⟨j, hj, hle⟩ := frontier_descent_exact hsum hε hx hxg hfront
  exact ⟨j, hj, by linarith⟩

/-- **The planner can always traject.** From every frozen cell there is a path to the goal
through frozen cells, along neighbour slots, on which the frozen value never goes up. -/
theorem can_traject (R : ℕ) {x : V} (hx : x ∈ (run M P R).S) :
    ReflTransGen (DStep M (run M P R)) x M.goal :=
  descent_reaches_goal hsum hε R hx

/-- **Piecewise superharmonic.** At a frozen cell whose neighbours all froze no later than it,
the frozen value is at least the average of the neighbours' frozen values. -/
theorem piecewise_superharmonic' {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hnb : ∀ i, M.nbr x i ∈ (run M P R).S ∧ (run M P R).rnd (M.nbr x i) ≤ (run M P R).rnd x) :
    ((run M P R).Φ (M.nbr x 0) + (run M P R).Φ (M.nbr x 1) + (run M P R).Φ (M.nbr x 2) +
      (run M P R).Φ (M.nbr x 3)) / 4 ≤ (run M P R).Φ x :=
  piecewise_superharmonic_exact hsum hε hx hxg hnb

/-- **The front moves between `D` and `nL` cells per round.** If `D ≤ nL` and `ε < 4^-D`, then
after `r` rounds every cell within `r·D` obstacle-free steps of the goal is frozen, and no cell
farther than `r·nL` steps is. -/
theorem front_speed {D : ℕ} (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : ℝ) ^ D) (r : ℕ) :
    ball M (r * D) ⊆ (run M P r).S ∧ (run M P r).S ⊆ ball M (r * P.nL) :=
  ⟨ball_subset_run hsum hε hDn hDε r, run_subset_ball (goodSum_of_exact hsum) hε r⟩

/-- **Completeness.** If `1 ≤ D ≤ nL` and `ε < 4^-D`, every cell with an obstacle-free path to the
goal is frozen after `|V|` rounds, and the planner can traject from it. -/
theorem finds_every_path {D : ℕ} (hD1 : 1 ≤ D) (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : ℝ) ^ D)
    {s : V} (hs : ReflTransGen (Adj M) s M.goal) :
    s ∈ (run M P (Fintype.card V)).S ∧
      ReflTransGen (DStep M (run M P (Fintype.card V))) s M.goal :=
  fvb_complete hsum hε hD1 hDn hDε hs

/-- **Termination and a correct "no path" answer.** Some round `R ≤ |V|` freezes nothing; at
such a round the frozen set is exactly the set of cells with an obstacle-free path to the goal. -/
theorem stops_with_component {D : ℕ} (hD1 : 1 ≤ D) (hDn : D ≤ P.nL)
    (hDε : P.ε < (1 / 4 : ℝ) ^ D) :
    ∃ R ≤ Fintype.card V, (run M P (R + 1)).S = (run M P R).S ∧
      ∀ s, s ∈ (run M P R).S ↔ ReflTransGen (Adj M) s M.goal := by
  obtain ⟨R, hR, hstall⟩ := exists_stall (M := M) (P := P)
  exact ⟨R, hR, hstall, stall_iff_component hsum hε hD1 hDn hDε hstall⟩

end exact

/-! ## Floating point -/

section float
variable {fl : ℝ → ℝ} {u : ℝ} (hfl : P.sum4 = fl4 fl) (hr : Rounding fl u)
  (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hε : 0 ≤ P.ε)
include hfl hr hu0 hu1 hε

/-- **Floating-point flats are near-ties.** If a frozen cell other than the goal has no strictly
lower frozen neighbour, then in the round `k` in which it froze every neighbour value was within
`12·u·k` above it (about `1.3·10⁻¹⁵·k` for doubles). -/
theorem float_flats_are_near_ties {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hflat : ∀ i, M.nbr x i ∈ (run M P R).S → (run M P R).Φ x ≤ (run M P R).Φ (M.nbr x i)) :
    ∃ k, (run M P R).rnd x = k + 1 ∧ ∀ i,
      (run M P R).Φ x ≤ field M P (run M P k) ((k + 1 : ℕ) : ℝ) (M.nbr x i) ∧
      field M P (run M P k) ((k + 1 : ℕ) : ℝ) (M.nbr x i) ≤
        (run M P R).Φ x + 12 * u * ((k + 1 : ℕ) : ℝ) := by
  obtain ⟨k, hk, h⟩ := float_stuck_cell hfl hr hu0 hu1 hε hx hxg hflat
  exact ⟨k, hk, fun i => ⟨(h i).1, (h i).2.1⟩⟩

/-- **Floating point, frontier.** A frozen cell next to a cell not yet frozen in its round `k`, that
went below the threshold `k - ε` by more than `12·u·k`, has a strictly lower frozen neighbour. -/
theorem float_frontier_not_flat {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    {i : Fin 4} (hfront : M.nbr x i ∉ (run M P ((run M P R).rnd x)).S)
    (hδ : 12 * u * ((run M P R).rnd x : ℝ) < ((run M P R).rnd x : ℝ) - P.ε - (run M P R).Φ x) :
    ∃ j, M.nbr x j ∈ (run M P R).S ∧ (run M P R).Φ (M.nbr x j) < (run M P R).Φ x := by
  obtain ⟨j, hj, hle⟩ := float_frontier_descent hfl hr hu0 hu1 hε hx hxg hfront hδ
  exact ⟨j, hj, by linarith⟩

end float

end FVB.Headline
