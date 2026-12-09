import FVB.Progress

/-!
# Floating point (Theorem 3)

A sweep in floating point computes `fl(fl(fl(a + b) + c) + d) / 4`, where `fl` rounds to the
nearest representable number. Division by 4 is exact in binary floating point, and the model
leaves it exact. We assume only three things about `fl`:

* it is monotone (true for round-to-nearest);
* it is exact on the integers that occur as ceilings (true for every integer up to `2^53` in
  IEEE double precision; FVB's ceilings are round numbers, far below that);
* on nonnegative numbers it has relative error at most `u` (the unit roundoff, `2^-53` for
  doubles).

Under these assumptions the floating-point sum is a `GoodSum` and undershoots by a relative
error of at most `e = 1 - (1 - u)^3 ≤ 3u`. All of Lemma 1 and the stuck-cell theorem then
apply as they stand:

* **Theorem 3(a)** `iter_succ_le`: the floating-point iterates only go down.
* **Theorem 3(b)** `float_superharmonic`: during a round, every free cell is at least the exact
  average of its neighbours minus `e·n` (with `n` the ceiling).
* **Theorem 3(c)** `float_stuck_cell`: a frozen cell with no strictly lower frozen neighbour
  has all four neighbour values within `12·u·k` above it, where `k` is its round. Such a cell
  touches the unfrozen region only if its value is within `ε + 12·u·k` of the ceiling.
* `run_subset_ball` (Theorem 2, upper half) also holds in floating point.
-/

set_option linter.unusedSectionVars false

namespace FVB

open Finset

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type*} [Fintype V] [DecidableEq V]
variable {M : Map V} {P : Params K}

/-- Recursive summation of four numbers with rounding `fl`. -/
def fl4 (fl : K → K) (a b c d : K) : K := fl (fl (fl (a + b) + c) + d)

/-- What we assume about the rounding function `fl` with unit roundoff `u`. -/
structure Rounding (fl : K → K) (u : K) : Prop where
  mono : Monotone fl
  nat : ∀ k : ℕ, fl (k : K) = k
  rel : ∀ t : K, 0 ≤ t → |fl t - t| ≤ u * t

theorem Rounding.lower {fl : K → K} {u : K} (h : Rounding fl u) {t : K} (ht : 0 ≤ t) :
    (1 - u) * t ≤ fl t := by
  have := (abs_sub_le_iff.1 (h.rel t ht)).2
  linarith

/-- Floating-point summation is monotone and exact on ceilings. -/
theorem fl4_good {fl : K → K} {u : K} (h : Rounding fl u) : GoodSum (fl4 fl) where
  mono := by
    intro a b c d a' b' c' d' h1 h2 h3 h4
    unfold fl4
    apply h.mono
    have h5 : fl (a + b) ≤ fl (a' + b') := h.mono (by linarith)
    have h6 : fl (fl (a + b) + c) ≤ fl (fl (a' + b') + c') := h.mono (by linarith)
    linarith
  ceil := by
    intro n
    unfold fl4
    have e2 : (n : K) + n = ((2 * n : ℕ) : K) := by push_cast; ring
    have e3 : ((2 * n : ℕ) : K) + n = ((3 * n : ℕ) : K) := by push_cast; ring
    have e4 : ((3 * n : ℕ) : K) + n = ((4 * n : ℕ) : K) := by push_cast; ring
    rw [e2, h.nat, e3, h.nat, e4, h.nat]
    push_cast; ring

/-- Recursive summation of four nonnegative numbers undershoots by a relative error of at most
`1 - (1 - u)^3`. -/
theorem fl4_lowerErr {fl : K → K} {u : K} (h : Rounding fl u) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) :
    LowerErr (fl4 fl) (1 - (1 - u) ^ 3) := by
  intro a b c d ha hb hc hd
  unfold fl4
  set v := 1 - u with hv
  have hv0 : 0 ≤ v := by linarith
  have hv1 : v ≤ 1 := by linarith
  have s1 : v * (a + b) ≤ fl (a + b) := h.lower (by linarith)
  have s1n : 0 ≤ fl (a + b) := le_trans (mul_nonneg hv0 (by linarith)) s1
  have s2 : v * (fl (a + b) + c) ≤ fl (fl (a + b) + c) := h.lower (by linarith)
  have s2n : 0 ≤ fl (fl (a + b) + c) := le_trans (mul_nonneg hv0 (by linarith)) s2
  have s3 : v * (fl (fl (a + b) + c) + d) ≤ fl (fl (fl (a + b) + c) + d) := h.lower (by linarith)
  -- push the three bounds through
  have t2 : v * (v * (a + b) + c) ≤ v * (fl (a + b) + c) :=
    mul_le_mul_of_nonneg_left (by linarith) hv0
  have t3 : v * (v * (v * (a + b) + c) + d) ≤ v * (fl (fl (a + b) + c) + d) :=
    mul_le_mul_of_nonneg_left (by linarith) hv0
  have hvv : v ^ 3 ≤ v ^ 2 := pow_le_pow_of_le_one hv0 hv1 (by norm_num)
  have hv2 : v ^ 2 ≤ v := by nlinarith
  have hc' : v ^ 3 * c ≤ v ^ 2 * c := mul_le_mul_of_nonneg_right hvv hc
  have hd' : v ^ 3 * d ≤ v * d := mul_le_mul_of_nonneg_right (hvv.trans hv2) hd
  have hexp : v * (v * (v * (a + b) + c) + d) = v ^ 3 * (a + b) + v ^ 2 * c + v * d := by ring
  have hgoal : (1 - (1 - v ^ 3)) * (a + b + c + d) = v ^ 3 * (a + b) + v ^ 3 * c + v ^ 3 * d := by
    ring
  rw [hgoal]
  linarith

/-- The undershoot `1 - (1 - u)^3` is at most `3u`. -/
theorem err_le_three_u {u : K} (hu1 : u ≤ 1) : 1 - (1 - u) ^ 3 ≤ 3 * u := by
  nlinarith [mul_nonneg (sq_nonneg u) (by linarith : (0 : K) ≤ 3 - u)]

theorem err_nonneg {u : K} (hu0 : 0 ≤ u) (hu1 : u ≤ 1) : 0 ≤ 1 - (1 - u) ^ 3 := by
  have : (1 - u) ^ 3 ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  linarith

section float
variable {fl : K → K} {u : K} (hfl : P.sum4 = fl4 fl) (hr : Rounding fl u)
  (hu0 : 0 ≤ u) (hu1 : u ≤ 1)
include hfl hr

theorem float_good : GoodSum P.sum4 := hfl ▸ fl4_good hr

include hu0 hu1 in
theorem float_lowerErr : LowerErr P.sum4 (1 - (1 - u) ^ 3) := hfl ▸ fl4_lowerErr hr hu0 hu1

/-- **Theorem 3(a).** In floating point the iterates of a round only go down. -/
theorem float_monotone {st : State V K} {n : ℕ} (hb : Bounded st n) (k : ℕ) (y : V) :
    iter M P st n (k + 1) y ≤ iter M P st n k y :=
  iter_succ_le (float_good hfl hr) hb k y

include hu0 hu1 in
/-- **Theorem 3(b).** In floating point, during a round with ceiling `n`, every free cell is at
least the *exact* average of its neighbours minus `3·u·n`. -/
theorem float_superharmonic {st : State V K} {n : ℕ} (hb : Bounded st n) {x : V}
    (hx : x ∈ freeCells M st.S) (k : ℕ) :
    (iter M P st n k (M.nbr x 0) + iter M P st n k (M.nbr x 1) + iter M P st n k (M.nbr x 2) +
      iter M P st n k (M.nbr x 3)) / 4 ≤ iter M P st n k x + 3 * u * n := by
  have hg := float_good hfl hr
  have he := float_lowerErr hfl hr hu0 hu1
  have he3 := err_le_three_u hu1
  have he0 := err_nonneg hu0 hu1
  set e := 1 - (1 - u) ^ 3 with he_def
  have hsup := avg_iter_le hg hb hx k
  have hnn := iter_nonneg (M := M) hg hb k
  have hle := iter_le_ceil (M := M) hg hb k
  have hE := he _ _ _ _ (hnn (M.nbr x 0)) (hnn (M.nbr x 1)) (hnn (M.nbr x 2)) (hnn (M.nbr x 3))
  have havg : avg M P (iter M P st n k) x = P.sum4 (iter M P st n k (M.nbr x 0))
      (iter M P st n k (M.nbr x 1)) (iter M P st n k (M.nbr x 2))
      (iter M P st n k (M.nbr x 3)) / 4 := rfl
  rw [havg] at hsup
  have hl0 := hle (M.nbr x 0)
  have hl1 := hle (M.nbr x 1)
  have hl2 := hle (M.nbr x 2)
  have hl3 := hle (M.nbr x 3)
  set s := iter M P st n k (M.nbr x 0) + iter M P st n k (M.nbr x 1) +
    iter M P st n k (M.nbr x 2) + iter M P st n k (M.nbr x 3) with hs
  have hS : s ≤ 4 * n := by linarith
  have heS : e * s ≤ e * (4 * n) := mul_le_mul_of_nonneg_left hS he0
  have hn0 : (0 : K) ≤ n := Nat.cast_nonneg n
  have he3n : e * n ≤ 3 * u * n := mul_le_mul_of_nonneg_right he3 hn0
  have hexp : (1 - e) * s = s - e * s := by ring
  have hexp2 : e * (4 * n) = 4 * (e * n) := by ring
  linarith

include hu0 hu1 in
/-- **Theorem 3(c).** In floating point, a frozen cell other than the goal with no strictly
lower frozen neighbour has every neighbour value, in the round `k + 1` in which it froze, within
`12·u·(k+1)` above it. Each neighbour is either frozen no later than it, with that value as its
frozen value, or not yet frozen, with value at least `k + 1 - ε`. -/
theorem float_stuck_cell (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S)
    (hxg : x ≠ M.goal)
    (hstuck : ∀ i, M.nbr x i ∈ (run M P R).S → (run M P R).Φ x ≤ (run M P R).Φ (M.nbr x i)) :
    ∃ k, (run M P R).rnd x = k + 1 ∧ ∀ i,
      (run M P R).Φ x ≤ field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i) ∧
      field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i) ≤
        (run M P R).Φ x + 12 * u * ((k + 1 : ℕ) : K) ∧
      ((M.nbr x i ∈ (run M P R).S ∧ (run M P R).rnd (M.nbr x i) ≤ k + 1 ∧
          (run M P R).Φ (M.nbr x i) = field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i)) ∨
       (M.nbr x i ∉ (run M P (k + 1)).S ∧
          ((k + 1 : ℕ) : K) - P.ε ≤ field M P (run M P k) ((k + 1 : ℕ) : K) (M.nbr x i))) := by
  have he3 := err_le_three_u hu1
  have he0 := err_nonneg hu0 hu1
  obtain ⟨k, hrnd, _, hall⟩ := stuck_cell (float_good hfl hr) (float_lowerErr hfl hr hu0 hu1)
    he0 hε hx hxg hstuck
  refine ⟨k, hrnd, fun i => ?_⟩
  obtain ⟨h1, h2, h3⟩ := hall i
  refine ⟨h1, ?_, h3⟩
  have hk : (0 : K) ≤ ((k + 1 : ℕ) : K) := Nat.cast_nonneg _
  have : 4 * (1 - (1 - u) ^ 3) * ((k + 1 : ℕ) : K) ≤ 12 * u * ((k + 1 : ℕ) : K) := by
    apply mul_le_mul_of_nonneg_right _ hk; linarith
  linarith

include hu0 hu1 in
/-- In floating point, a stuck cell that touches the unfrozen region has value within
`ε + 12·u·k` of its round's ceiling `k`. -/
theorem float_stuck_frontier (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S)
    (hxg : x ≠ M.goal)
    (hstuck : ∀ i, M.nbr x i ∈ (run M P R).S → (run M P R).Φ x ≤ (run M P R).Φ (M.nbr x i))
    {i : Fin 4} (hfront : M.nbr x i ∉ (run M P ((run M P R).rnd x)).S) :
    ((run M P R).rnd x : K) - P.ε - 12 * u * ((run M P R).rnd x : K) ≤ (run M P R).Φ x := by
  have he3 := err_le_three_u hu1
  have he0 := err_nonneg hu0 hu1
  have h := stuck_frontier_margin (float_good hfl hr) (float_lowerErr hfl hr hu0 hu1) he0 hε
    hx hxg hstuck hfront
  have hk : (0 : K) ≤ ((run M P R).rnd x : K) := Nat.cast_nonneg _
  have : 4 * (1 - (1 - u) ^ 3) * ((run M P R).rnd x : K) ≤ 12 * u * ((run M P R).rnd x : K) := by
    apply mul_le_mul_of_nonneg_right _ hk; linarith
  linarith

include hu0 hu1 in
/-- **No flat cell at the frontier, floating point.** A frozen cell next to a cell not yet frozen
in its round `k`, which went below the threshold `k - ε` by more than `12·u·k`, has a frozen
neighbour lower than it by at least a third of the excess. -/
theorem float_frontier_descent (hε : 0 ≤ P.ε) {R : ℕ} {x : V} (hx : x ∈ (run M P R).S)
    (hxg : x ≠ M.goal) {i : Fin 4} (hfront : M.nbr x i ∉ (run M P ((run M P R).rnd x)).S)
    (hδ : 12 * u * ((run M P R).rnd x : K) < ((run M P R).rnd x : K) - P.ε - (run M P R).Φ x) :
    ∃ j, M.nbr x j ∈ (run M P R).S ∧
      3 * (run M P R).Φ (M.nbr x j) ≤ 3 * (run M P R).Φ x -
        (((run M P R).rnd x : K) - P.ε - (run M P R).Φ x - 12 * u * ((run M P R).rnd x : K)) := by
  have he3 := err_le_three_u hu1
  have he0 := err_nonneg hu0 hu1
  have hk : (0 : K) ≤ ((run M P R).rnd x : K) := Nat.cast_nonneg _
  have hmul : 4 * (1 - (1 - u) ^ 3) * ((run M P R).rnd x : K) ≤ 12 * u * ((run M P R).rnd x : K) := by
    apply mul_le_mul_of_nonneg_right _ hk; linarith
  obtain ⟨j, hjS, hj⟩ := frontier_descent (float_good hfl hr) (float_lowerErr hfl hr hu0 hu1) he0
    hε hx hxg hfront (by linarith)
  exact ⟨j, hjS, by linarith⟩

/-- In floating point too, after `r` rounds nothing beyond `r * nL` obstacle-free steps from the
goal is frozen, and every frozen cell has an obstacle-free path to the goal. -/
theorem float_run_subset_ball (hε : 0 ≤ P.ε) (r : ℕ) : (run M P r).S ⊆ ball M (r * P.nL) :=
  run_subset_ball (float_good hfl hr) hε r

end float

end FVB
