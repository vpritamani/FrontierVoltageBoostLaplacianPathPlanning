import FVB.Run

/-!
# No spurious minima, flats are exact ties, and descent reaches the goal

All statements are about the frozen field `Φ` after any number of rounds `R`, with any
number of sweeps per round `nL` and any tolerance `ε ≥ 0`.

* `froze_view`: what a frozen cell's neighbours looked like in the round it froze.
* `stuck_cell` (**Theorem 3(c)**, any arithmetic whose sum undershoots by at most a relative
  `e`): a frozen cell with no strictly lower frozen neighbour has every neighbour within
  `4 e (k+1)` above it, where `k + 1` is its round.
* `flat_is_exact_tie` (**Corollary 1(a)**, exact arithmetic): such a cell ties exactly with
  all four neighbours, all frozen no later than it.
* `no_spurious_minimum` (**Theorem 1**, exact arithmetic): no set of frozen cells away from
  the goal is a regional minimum. No connectivity assumption is needed.
* `no_strict_local_min`: the single-cell special case.
* `descent_reaches_goal` (**Corollary 1(b)**): from every frozen cell there is a path to the
  goal through frozen cells that never goes up (plateau-aware descent).
* `strict_descent_of_certificate`: if every frozen cell other than the goal has a strictly
  lower frozen neighbour, then strictly decreasing descent reaches the goal.
* `piecewise_superharmonic`: the preprint's conjecture. A frozen cell whose neighbours all froze
  no later than it is at least the average of their frozen values (within `e·k` in floating
  point).
-/

set_option linter.unusedSectionVars false

namespace FVB

open Finset Relation

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type*} [Fintype V] [DecidableEq V]
variable {M : Map V} {P : Params K}

/-- `sum4` undershoots the exact sum of nonnegative numbers by at most a relative error `e`.
Exact arithmetic has `e = 0`; recursive summation in floating point has `e ≤ 3u`. -/
def LowerErr (sum4 : K → K → K → K → K) (e : K) : Prop :=
  ∀ a b c d : K, 0 ≤ a → 0 ≤ b → 0 ≤ c → 0 ≤ d → (1 - e) * (a + b + c + d) ≤ sum4 a b c d

theorem lowerErr_exact : LowerErr (exactSum : K → K → K → K → K) 0 := by
  intro a b c d _ _ _ _; simp [exactSum]

/-- **What a cell saw when it froze.** A frozen cell `x` other than the goal froze in some
round `k + 1`, during which it was free. In that round's final field `u`, each neighbour `y`
either was frozen by the end of round `k + 1` and `u y` is its frozen value, or was not frozen by
then and `u y` is at least the threshold `k + 1 - ε`. -/
theorem froze_view (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S)
    (hxg : x ≠ M.goal) :
    ∃ k, (run M P R).rnd x = k + 1 ∧ k + 1 ≤ R ∧
      x ∈ freeCells M (run M P k).S ∧
      (run M P R).Φ x = field M P (run M P k) ((k + 1 : ℕ) : K) x ∧
      (run M P R).Φ x < ((k + 1 : ℕ) : K) - P.ε ∧
      ∀ y, (y ∈ (run M P (k + 1)).S ∧ (run M P R).rnd y ≤ k + 1 ∧
              field M P (run M P k) ((k + 1 : ℕ) : K) y = (run M P R).Φ y) ∨
           (y ∉ (run M P (k + 1)).S ∧
              ((k + 1 : ℕ) : K) - P.ε ≤ field M P (run M P k) ((k + 1 : ℕ) : K) y) := by
  obtain ⟨k, hrnd, hnew, hΦ⟩ := history R hx hxg
  have hkR : k + 1 ≤ R := hrnd ▸ rnd_le R hx
  have hnew' := mem_newly.1 hnew
  refine ⟨k, hrnd, hkR, hnew'.1, hΦ, hΦ ▸ hnew'.2, ?_⟩
  intro y
  by_cases hy : y ∈ (run M P (k + 1)).S
  · left
    refine ⟨hy, (mem_run_iff hkR (run_S_mono hkR hy)).1 hy, ?_⟩
    rw [(run_stable hkR hy).1, run_succ]
    by_cases hy' : y ∈ (run M P k).S
    · rw [step_Φ_of_mem hy', field_eq_iter, iter_of_mem hy']
    · rw [step_Φ_of_not_mem hy']
  · right
    refine ⟨hy, ?_⟩
    rw [run_succ, step_S, mem_union, not_or] at hy
    by_cases ho : y ∈ M.obs
    · rw [field_eq_iter, iter_of_obs hy.1 ho]; linarith
    · have hf : y ∈ freeCells M (run M P k).S := mem_freeCells.2 ⟨hy.1, ho⟩
      have h2 := hy.2
      rw [mem_newly, not_and, not_lt] at h2
      exact h2 hf

/-- **Theorem 3(c), stuck cells (any arithmetic with relative undershoot `e`).**
Let `x ≠ goal` be frozen with no strictly lower frozen neighbour, and let `k + 1` be its round,
with final field `u`. Then every neighbour value `u y` lies in `[Φ x, Φ x + 4 e (k+1)]`, and each
neighbour is either frozen no later than `x` (and `u y` is its frozen value) or not frozen by
then (and `u y ≥ k + 1 - ε`). -/
theorem stuck_cell (hg : GoodSum P.sum4) {e : K} (he : LowerErr P.sum4 e) (he0 : 0 ≤ e)
    (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hstuck : ∀ i, M.nbr x i ∈ (run M P R).S → (run M P R).Φ x ≤ (run M P R).Φ (M.nbr x i)) :
    ∃ k, (run M P R).rnd x = k + 1 ∧
      (run M P R).Φ x < ((k + 1 : ℕ) : K) - P.ε ∧ ∀ i,
      (run M P R).Φ x ≤ field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i) ∧
      field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i) ≤
        (run M P R).Φ x + 4 * e * ((k + 1 : ℕ) : K) ∧
      ((M.nbr x i ∈ (run M P R).S ∧ (run M P R).rnd (M.nbr x i) ≤ k + 1 ∧
          (run M P R).Φ (M.nbr x i) = field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i)) ∨
       (M.nbr x i ∉ (run M P (k + 1)).S ∧
          ((k + 1 : ℕ) : K) - P.ε ≤ field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i))) := by
  obtain ⟨k, hrnd, hkR, hfree, hΦ, hlt, hview⟩ := froze_view hε hx hxg
  refine ⟨k, hrnd, hlt, ?_⟩
  set c : K := ((k + 1 : ℕ) : K) with hc
  set u := field M P (run M P k) c with hu
  have hb : Bounded (run M P k) (k + 1) := run_bounded_succ hg k
  have hlow : ∀ i, (run M P R).Φ x ≤ u (M.nbr x i) := by
    intro i
    rcases hview (M.nbr x i) with ⟨hy, _, hyu⟩ | ⟨_, hyu⟩
    · rw [hyu]; exact hstuck i (run_S_mono hkR hy)
    · linarith
  have hsup : avg M P u x ≤ u x := by
    rw [hu, field_eq_iter]; exact avg_iter_le hg hb hfree _
  have hnn : ∀ y, 0 ≤ u y := fun y => by
    rw [hu, field_eq_iter]; exact iter_nonneg hg hb _ y
  have hle : ∀ y, u y ≤ c := fun y => by
    rw [hu, field_eq_iter]; exact iter_le_ceil hg hb _ y
  have hl0 := hle (M.nbr x 0)
  have hl1 := hle (M.nbr x 1)
  have hl2 := hle (M.nbr x 2)
  have hl3 := hle (M.nbr x 3)
  have h0 := hlow 0
  have h1 := hlow 1
  have h2 := hlow 2
  have h3 := hlow 3
  have hE := he _ _ _ _ (hnn (M.nbr x 0)) (hnn (M.nbr x 1)) (hnn (M.nbr x 2)) (hnn (M.nbr x 3))
  have havg : avg M P u x = P.sum4 (u (M.nbr x 0)) (u (M.nbr x 1)) (u (M.nbr x 2))
      (u (M.nbr x 3)) / 4 := rfl
  rw [havg, ← hΦ] at hsup
  set s := u (M.nbr x 0) + u (M.nbr x 1) + u (M.nbr x 2) + u (M.nbr x 3) with hs
  have hS : s ≤ 4 * c := by linarith
  have heS : e * s ≤ e * (4 * c) := mul_le_mul_of_nonneg_left hS he0
  have hexp : (1 - e) * s = s - e * s := by ring
  have hexp2 : e * (4 * c) = 4 * e * c := by ring
  have htot : s ≤ 4 * (run M P R).Φ x + 4 * e * c := by linarith
  have hup : ∀ i, u (M.nbr x i) ≤ (run M P R).Φ x + 4 * e * c :=
    fin4_cases (by linarith) (by linarith) (by linarith) (by linarith)
  intro i
  refine ⟨hlow i, hup i, ?_⟩
  rcases hview (M.nbr x i) with ⟨hy, hr, hyu⟩ | ⟨hy, hyu⟩
  · exact Or.inl ⟨run_S_mono hkR hy, hr, hyu.symm⟩
  · exact Or.inr ⟨hy, hyu⟩

/-- A stuck cell that touches a cell not yet frozen in its round sits within `ε + 4 e (k+1)`
of the ceiling, i.e. it was right at the freezing threshold. Away from the threshold, flats
can only form strictly inside the frozen region. -/
theorem stuck_frontier_margin (hg : GoodSum P.sum4) {e : K} (he : LowerErr P.sum4 e)
    (he0 : 0 ≤ e) (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hstuck : ∀ i, M.nbr x i ∈ (run M P R).S → (run M P R).Φ x ≤ (run M P R).Φ (M.nbr x i))
    {i : Fin 4} (hfront : M.nbr x i ∉ (run M P ((run M P R).rnd x)).S) :
    ((run M P R).rnd x : K) - P.ε - 4 * e * ((run M P R).rnd x : K) ≤ (run M P R).Φ x := by
  obtain ⟨k, hrnd, _, hall⟩ := stuck_cell hg he he0 hε hx hxg hstuck
  obtain ⟨_, hup, hcase⟩ := hall i
  rw [hrnd] at hfront ⊢
  rcases hcase with ⟨hy, hr, _⟩ | ⟨_, hyu⟩
  · have hkR : k + 1 ≤ R := hrnd ▸ rnd_le R hx
    exact absurd ((mem_run_iff hkR hy).2 hr) hfront
  · linarith

/-- Among four numbers, one of the three other than `a i` is at most their average. -/
theorem exists_le_avg3 (a : Fin 4 → K) :
    ∀ i : Fin 4, ∃ j, 3 * a j ≤ a 0 + a 1 + a 2 + a 3 - a i := by
  refine fin4_cases ?_ ?_ ?_ ?_
  · by_contra h; push Not at h; linarith [h 1, h 2, h 3]
  · by_contra h; push Not at h; linarith [h 0, h 2, h 3]
  · by_contra h; push Not at h; linarith [h 0, h 1, h 3]
  · by_contra h; push Not at h; linarith [h 0, h 1, h 2]

/-- **No flat cell at the frontier (any arithmetic with relative undershoot `e`).** Let `x ≠ goal`
be frozen in round `k`, next to a cell that was not frozen by the end of round `k`. Write
`δ = k - ε - Φ x - 4 e k` (how far `x` went below the threshold, minus the rounding allowance).
If `δ > 0`, then `x` has a frozen neighbour lower than it by at least `δ / 3`. In exact
arithmetic `δ > 0` always holds. -/
theorem frontier_descent (hg : GoodSum P.sum4) {e : K} (he : LowerErr P.sum4 e) (he0 : 0 ≤ e)
    (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    {i : Fin 4} (hfront : M.nbr x i ∉ (run M P ((run M P R).rnd x)).S)
    (hδ : 4 * e * ((run M P R).rnd x : K) < ((run M P R).rnd x : K) - P.ε - (run M P R).Φ x) :
    ∃ j, M.nbr x j ∈ (run M P R).S ∧
      3 * (run M P R).Φ (M.nbr x j) ≤ 3 * (run M P R).Φ x -
        (((run M P R).rnd x : K) - P.ε - (run M P R).Φ x - 4 * e * ((run M P R).rnd x : K)) := by
  obtain ⟨k, hrnd, hkR, hfree, hΦ, hlt, hview⟩ := froze_view hε hx hxg
  rw [hrnd] at hfront hδ ⊢
  set c : K := ((k + 1 : ℕ) : K) with hc
  set u := field M P (run M P k) c with hu
  have hb : Bounded (run M P k) (k + 1) := run_bounded_succ hg k
  have hsup : avg M P u x ≤ u x := by
    rw [hu, field_eq_iter]; exact avg_iter_le hg hb hfree _
  have hnn : ∀ y, 0 ≤ u y := fun y => by
    rw [hu, field_eq_iter]; exact iter_nonneg hg hb _ y
  have hle : ∀ y, u y ≤ c := fun y => by
    rw [hu, field_eq_iter]; exact iter_le_ceil hg hb _ y
  have hl0 := hle (M.nbr x 0)
  have hl1 := hle (M.nbr x 1)
  have hl2 := hle (M.nbr x 2)
  have hl3 := hle (M.nbr x 3)
  have hE := he _ _ _ _ (hnn (M.nbr x 0)) (hnn (M.nbr x 1)) (hnn (M.nbr x 2)) (hnn (M.nbr x 3))
  have havg : avg M P u x = P.sum4 (u (M.nbr x 0)) (u (M.nbr x 1)) (u (M.nbr x 2))
      (u (M.nbr x 3)) / 4 := rfl
  rw [havg, ← hΦ] at hsup
  have hi : c - P.ε ≤ u (M.nbr x i) := by
    rcases hview (M.nbr x i) with ⟨hy, _, _⟩ | ⟨_, hyu⟩
    · exact absurd hy hfront
    · exact hyu
  obtain ⟨j, hj⟩ := exists_le_avg3 (fun j => u (M.nbr x j)) i
  set s := u (M.nbr x 0) + u (M.nbr x 1) + u (M.nbr x 2) + u (M.nbr x 3) with hs
  have hS : s ≤ 4 * c := by linarith
  have heS : e * s ≤ e * (4 * c) := mul_le_mul_of_nonneg_left hS he0
  have hexp : (1 - e) * s = s - e * s := by ring
  have hexp2 : e * (4 * c) = 4 * e * c := by ring
  have htot : s ≤ 4 * (run M P R).Φ x + 4 * e * c := by linarith
  have hjb : 3 * u (M.nbr x j) ≤ 3 * (run M P R).Φ x - (c - P.ε - (run M P R).Φ x - 4 * e * c) := by
    linarith
  rcases hview (M.nbr x j) with ⟨hy, _, hyu⟩ | ⟨_, hyu⟩
  · exact ⟨j, run_S_mono hkR hy, by rw [← hyu]; exact hjb⟩
  · exfalso; linarith

/-- `frontier_descent` in exact arithmetic: a frozen cell next to a cell not frozen by its round
always has a strictly lower frozen neighbour, lower by at least a third of how far the cell
went below the freezing threshold. -/
theorem frontier_descent_exact (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε) {R : ℕ} {x : V}
    (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal) {i : Fin 4}
    (hfront : M.nbr x i ∉ (run M P ((run M P R).rnd x)).S) :
    ∃ j, M.nbr x j ∈ (run M P R).S ∧
      3 * (run M P R).Φ (M.nbr x j) ≤
        3 * (run M P R).Φ x - (((run M P R).rnd x : K) - P.ε - (run M P R).Φ x) := by
  have hlt := Φ_lt_threshold (P := P) R hx hxg
  have h := frontier_descent (goodSum_of_exact hsum) (hsum ▸ lowerErr_exact) le_rfl hε hx hxg
    hfront (by simp only [mul_zero, zero_mul]; linarith)
  simpa only [mul_zero, zero_mul, sub_zero] using h

/-- **Corollary 1(a), flats are exact ties (exact arithmetic).** A frozen cell other than the
goal with no strictly lower frozen neighbour ties exactly with all four neighbours, and all
four froze no later than it. -/
theorem flat_is_exact_tie (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε) {R : ℕ} {x : V}
    (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hstuck : ∀ i, M.nbr x i ∈ (run M P R).S → (run M P R).Φ x ≤ (run M P R).Φ (M.nbr x i)) :
    ∀ i, M.nbr x i ∈ (run M P R).S ∧ (run M P R).Φ (M.nbr x i) = (run M P R).Φ x ∧
      (run M P R).rnd (M.nbr x i) ≤ (run M P R).rnd x := by
  have hg := goodSum_of_exact hsum
  have he : LowerErr P.sum4 0 := hsum ▸ lowerErr_exact
  obtain ⟨k, hrnd, hlt, hall⟩ := stuck_cell hg he le_rfl hε hx hxg hstuck
  intro i
  obtain ⟨hlo, hup, hcase⟩ := hall i
  rcases hcase with ⟨hy, hr, hyu⟩ | ⟨_, hyu⟩
  · refine ⟨hy, ?_, hrnd ▸ hr⟩
    rw [mul_zero, zero_mul, add_zero] at hup
    rw [hyu]; exact le_antisymm hup hlo
  · rw [mul_zero, zero_mul, add_zero] at hup
    exfalso; linarith

/-- **Theorem 1, no spurious minima (exact arithmetic).** After any number of rounds, there is
no nonempty set `C` of frozen cells, all at one value `m` and not containing the goal, such that
every neighbour of `C` is in `C`, not frozen, or strictly above `m`. -/
theorem no_spurious_minimum (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε) (R : ℕ)
    (C : Finset V) (hne : C.Nonempty) (hCS : C ⊆ (run M P R).S) (hgoal : M.goal ∉ C) (m : K)
    (hval : ∀ x ∈ C, (run M P R).Φ x = m)
    (hmin : ∀ x ∈ C, ∀ i, M.nbr x i ∈ C ∨ M.nbr x i ∉ (run M P R).S ∨
      m < (run M P R).Φ (M.nbr x i)) : False := by
  have hg := goodSum_of_exact hsum
  -- the cells of `C` that froze first
  obtain ⟨x0, hx0C, hmin0⟩ := C.exists_min_image (run M P R).rnd hne
  have hx0g : x0 ≠ M.goal := fun h => hgoal (h ▸ hx0C)
  obtain ⟨k, hrnd0, hkR, _, hΦ0, hlt0, _⟩ := froze_view hε (hCS hx0C) hx0g
  set c : K := ((k + 1 : ℕ) : K) with hc
  set u := field M P (run M P k) c with hu
  set C0 := C.filter (fun z => (run M P R).rnd z = k + 1) with hC0
  have hb : Bounded (run M P k) (k + 1) := run_bounded_succ hg k
  have hview0 : ∀ z ∈ C0, z ∈ freeCells M (run M P k).S ∧ (run M P R).Φ z = u z ∧
      (run M P R).Φ z < c - P.ε ∧
      ∀ y, (y ∈ (run M P (k + 1)).S ∧ (run M P R).rnd y ≤ k + 1 ∧ u y = (run M P R).Φ y) ∨
           (y ∉ (run M P (k + 1)).S ∧ c - P.ε ≤ u y) := by
    intro z hz
    obtain ⟨hzC, hzr⟩ := mem_filter.1 hz
    obtain ⟨k', hr', _, hf', hΦ', hlt', hview'⟩ := froze_view hε (hCS hzC)
      (fun h => hgoal (h ▸ hzC))
    have hk : k' = k := by omega
    subst hk
    exact ⟨hf', hΦ', hlt', hview'⟩
  -- `C0` is closed under taking neighbours
  have hclosed : ∀ z ∈ C0, ∀ i, M.nbr z i ∈ C0 := by
    intro z hz
    obtain ⟨hf, hΦz, hltz, hview⟩ := hview0 z hz
    have hzC := (mem_filter.1 hz).1
    have hm : u z = m := hΦz ▸ hval z hzC
    have key : ∀ i, m ≤ u (M.nbr z i) ∧ (u (M.nbr z i) ≤ m → M.nbr z i ∈ C0) := by
      intro i
      rcases hview (M.nbr z i) with ⟨hy, hr, hyu⟩ | ⟨_, hyu⟩
      · have hyR := run_S_mono hkR hy
        rcases hmin z hzC i with hyC | hyS | hgt
        · have hge := hmin0 _ hyC
          have hyC0 : M.nbr z i ∈ C0 := mem_filter.2 ⟨hyC, by omega⟩
          exact ⟨by rw [hyu, hval _ hyC], fun _ => hyC0⟩
        · exact absurd hyR hyS
        · refine ⟨by rw [hyu]; exact hgt.le, fun h => ?_⟩
          rw [hyu] at h; exact absurd h (not_le.2 hgt)
      · have : m < u (M.nbr z i) := by rw [← hval z hzC]; linarith
        exact ⟨this.le, fun h => absurd h (not_le.2 this)⟩
    have hsup : avg M P u z ≤ u z := by
      rw [hu, field_eq_iter]; exact avg_iter_le hg hb hf _
    rw [avg_exact hsum, hm] at hsup
    have h0 := (key 0).1
    have h1 := (key 1).1
    have h2 := (key 2).1
    have h3 := (key 3).1
    exact fin4_cases ((key 0).2 (by linarith)) ((key 1).2 (by linarith))
      ((key 2).2 (by linarith)) ((key 3).2 (by linarith))
  -- on a closed set of free cells the round never moves off the ceiling
  have hconst : ∀ j, ∀ z ∈ C0, iter M P (run M P k) (k + 1) j z = c := by
    intro j
    induction j with
    | zero =>
      intro z hz
      rw [iter_zero, startField_of_not_mem (mem_freeCells.1 (hview0 z hz).1).1]
    | succ j ih =>
      intro z hz
      rw [iter_succ_of_free (hview0 z hz).1]
      exact avg_const hg (fun i => ih _ (hclosed z hz i))
  have hx0C0 : x0 ∈ C0 := mem_filter.2 ⟨hx0C, hrnd0⟩
  have h := hconst P.nL x0 hx0C0
  rw [← field_eq_iter] at h
  rw [hΦ0] at hlt0
  have : u x0 = c := h
  linarith

/-- **No strict local minimum (exact arithmetic).** A frozen cell other than the goal always
has a frozen neighbour (other than itself) whose value is not larger. -/
theorem no_strict_local_min (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε) {R : ℕ} {x : V}
    (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal) :
    ∃ i, M.nbr x i ≠ x ∧ M.nbr x i ∈ (run M P R).S ∧
      (run M P R).Φ (M.nbr x i) ≤ (run M P R).Φ x := by
  by_contra hcon
  push Not at hcon
  apply no_spurious_minimum hsum hε R {x} (singleton_nonempty x) (singleton_subset_iff.2 hx)
    (by simpa [eq_comm] using hxg) ((run M P R).Φ x)
  · intro z hz; rw [mem_singleton.1 hz]
  · intro z hz i
    rw [mem_singleton.1 hz]
    by_cases hself : M.nbr x i = x
    · left; rw [hself]; exact mem_singleton_self x
    · by_cases hS : M.nbr x i ∈ (run M P R).S
      · right; right; exact hcon i hself hS
      · right; left; exact hS

/-! ### Descent -/

/-- One step of plateau-aware descent on a frozen field: move to a frozen neighbour whose value
is not larger. -/
def DStep (M : Map V) (st : State V K) (a b : V) : Prop :=
  b ∈ st.S ∧ (∃ i, M.nbr a i = b) ∧ st.Φ b ≤ st.Φ a

/-- One step of strict descent: move to a frozen neighbour whose value is strictly smaller. -/
def SStep (M : Map V) (st : State V K) (a b : V) : Prop :=
  b ∈ st.S ∧ (∃ i, M.nbr a i = b) ∧ st.Φ b < st.Φ a

theorem DStep_path_le {st : State V K} {x z : V} (h : ReflTransGen (DStep M st) x z) :
    st.Φ z ≤ st.Φ x := by
  induction h with
  | refl => exact le_rfl
  | tail _ hbc ih => exact hbc.2.2.trans ih

theorem DStep_path_mem {st : State V K} {x z : V} (hx : x ∈ st.S)
    (h : ReflTransGen (DStep M st) x z) : z ∈ st.S := by
  induction h with
  | refl => exact hx
  | tail _ hbc _ => exact hbc.1

/-- Number of frozen cells strictly below `x`: the measure that descent decreases. -/
def below (st : State V K) (x : V) : ℕ := (st.S.filter (fun z => st.Φ z < st.Φ x)).card

theorem below_lt {st : State V K} {x z : V} (hz : z ∈ st.S) (hlt : st.Φ z < st.Φ x) :
    below st z < below st x := by
  apply card_lt_card
  rw [Finset.ssubset_iff_of_subset]
  · exact ⟨z, mem_filter.2 ⟨hz, hlt⟩, fun h => lt_irrefl _ (mem_filter.1 h).2⟩
  · intro w hw
    obtain ⟨hwS, hwlt⟩ := mem_filter.1 hw
    exact mem_filter.2 ⟨hwS, hwlt.trans hlt⟩

/-- **Corollary 1(b), the planner can always traject (exact arithmetic).** After any number of
rounds, from every frozen cell there is a path to the goal through frozen cells, along
neighbour slots, on which the frozen value never increases. -/
theorem descent_reaches_goal (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε) (R : ℕ) {x : V}
    (hx : x ∈ (run M P R).S) : ReflTransGen (DStep M (run M P R)) x M.goal := by
  classical
  set st := run M P R with hst
  suffices h : ∀ N, ∀ x ∈ st.S, below st x = N → ReflTransGen (DStep M st) x M.goal from
    h _ x hx rfl
  intro N
  induction N using Nat.strong_induction_on with
  | _ N ih =>
  intro x hx hN
  set C := st.S.filter (fun z => ReflTransGen (DStep M st) x z) with hC
  by_cases hgC : M.goal ∈ C
  · exact (mem_filter.1 hgC).2
  by_cases hlow : ∃ z ∈ C, st.Φ z < st.Φ x
  · obtain ⟨z, hzC, hz⟩ := hlow
    obtain ⟨hzS, hxz⟩ := mem_filter.1 hzC
    exact hxz.trans (ih _ (hN ▸ below_lt hzS hz) z hzS rfl)
  · push Not at hlow
    exfalso
    have hval : ∀ z ∈ C, st.Φ z = st.Φ x := fun z hz =>
      le_antisymm (DStep_path_le (mem_filter.1 hz).2) (hlow z hz)
    apply no_spurious_minimum hsum hε R C ⟨x, mem_filter.2 ⟨hx, ReflTransGen.refl⟩⟩
      (filter_subset _ _) hgC (st.Φ x) hval
    intro z hz i
    by_cases hyS : M.nbr z i ∈ st.S
    · by_cases hle : st.Φ (M.nbr z i) ≤ st.Φ z
      · left
        exact mem_filter.2 ⟨hyS, (mem_filter.1 hz).2.tail ⟨hyS, ⟨i, rfl⟩, hle⟩⟩
      · right; right
        push Not at hle
        rwa [hval z hz] at hle
    · right; left; exact hyS

/-- **Certificate soundness.** For any field (FVB's or not), if every frozen cell other than the
goal has a strictly lower frozen neighbour, then strictly decreasing descent reaches the goal
from every frozen cell. This is the check the experiments run on every solved map. -/
theorem strict_descent_of_certificate (st : State V K)
    (hcert : ∀ x ∈ st.S, x ≠ M.goal → ∃ i, M.nbr x i ∈ st.S ∧ st.Φ (M.nbr x i) < st.Φ x)
    {x : V} (hx : x ∈ st.S) : ReflTransGen (SStep M st) x M.goal := by
  suffices h : ∀ N, ∀ x ∈ st.S, below st x = N → ReflTransGen (SStep M st) x M.goal from
    h _ x hx rfl
  intro N
  induction N using Nat.strong_induction_on with
  | _ N ih =>
  intro x hx hN
  by_cases hxg : x = M.goal
  · rw [hxg]
  obtain ⟨i, hyS, hlt⟩ := hcert x hx hxg
  exact ReflTransGen.head ⟨hyS, ⟨i, rfl⟩, hlt⟩ (ih _ (hN ▸ below_lt hyS hlt) _ hyS rfl)

/-- **Piecewise superharmonicity (the preprint's conjecture), any arithmetic with relative
undershoot `e`.** If every neighbour of a frozen cell `x` froze no later than `x`, then the exact
average of the four neighbours' frozen values is at most `Φ x + e·(round of x)`. With exact
arithmetic (`e = 0`) this is `Δ Φ ≤ 0` at `x`. -/
theorem piecewise_superharmonic (hg : GoodSum P.sum4) {e : K} (he : LowerErr P.sum4 e)
    (he0 : 0 ≤ e) (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hnb : ∀ i, M.nbr x i ∈ (run M P R).S ∧ (run M P R).rnd (M.nbr x i) ≤ (run M P R).rnd x) :
    ((run M P R).Φ (M.nbr x 0) + (run M P R).Φ (M.nbr x 1) + (run M P R).Φ (M.nbr x 2) +
      (run M P R).Φ (M.nbr x 3)) / 4 ≤ (run M P R).Φ x + e * ((run M P R).rnd x : K) := by
  obtain ⟨k, hrnd, hkR, hfree, hΦ, hlt, hview⟩ := froze_view hε hx hxg
  set c : K := ((k + 1 : ℕ) : K) with hc
  set u := field M P (run M P k) c with hu
  have hb : Bounded (run M P k) (k + 1) := run_bounded_succ hg k
  have heq : ∀ i, u (M.nbr x i) = (run M P R).Φ (M.nbr x i) := by
    intro i
    rcases hview (M.nbr x i) with ⟨_, _, hyu⟩ | ⟨hy, _⟩
    · exact hyu
    · exfalso
      apply hy
      exact (mem_run_iff hkR (hnb i).1).2 (hrnd ▸ (hnb i).2)
  have hsup : avg M P u x ≤ u x := by
    rw [hu, field_eq_iter]; exact avg_iter_le hg hb hfree _
  have hnn : ∀ y, 0 ≤ u y := fun y => by
    rw [hu, field_eq_iter]; exact iter_nonneg hg hb _ y
  have hle : ∀ y, u y ≤ c := fun y => by
    rw [hu, field_eq_iter]; exact iter_le_ceil hg hb _ y
  have hE := he _ _ _ _ (hnn (M.nbr x 0)) (hnn (M.nbr x 1)) (hnn (M.nbr x 2)) (hnn (M.nbr x 3))
  have havg : avg M P u x = P.sum4 (u (M.nbr x 0)) (u (M.nbr x 1)) (u (M.nbr x 2))
      (u (M.nbr x 3)) / 4 := rfl
  rw [havg, ← hΦ] at hsup
  rw [hrnd, ← heq 0, ← heq 1, ← heq 2, ← heq 3]
  set s := u (M.nbr x 0) + u (M.nbr x 1) + u (M.nbr x 2) + u (M.nbr x 3) with hs
  have hS : s ≤ 4 * c := by
    linarith [hle (M.nbr x 0), hle (M.nbr x 1), hle (M.nbr x 2), hle (M.nbr x 3)]
  have heS : e * s ≤ e * (4 * c) := mul_le_mul_of_nonneg_left hS he0
  have hexp : (1 - e) * s = s - e * s := by ring
  have hexp2 : e * (4 * c) = 4 * (e * c) := by ring
  have : s / 4 ≤ (run M P R).Φ x + e * c := by
    have : s ≤ 4 * (run M P R).Φ x + 4 * (e * c) := by linarith
    linarith
  exact this

/-- `piecewise_superharmonic` in exact arithmetic: `Δ Φ ≤ 0` at every frozen cell whose
neighbours all froze no later than it. -/
theorem piecewise_superharmonic_exact (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε) {R : ℕ}
    {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal)
    (hnb : ∀ i, M.nbr x i ∈ (run M P R).S ∧ (run M P R).rnd (M.nbr x i) ≤ (run M P R).rnd x) :
    ((run M P R).Φ (M.nbr x 0) + (run M P R).Φ (M.nbr x 1) + (run M P R).Φ (M.nbr x 2) +
      (run M P R).Φ (M.nbr x 3)) / 4 ≤ (run M P R).Φ x := by
  have h := piecewise_superharmonic (goodSum_of_exact hsum) (hsum ▸ lowerErr_exact) le_rfl hε
    hx hxg hnb
  simpa using h

end FVB
