import FVB.Model

/-!
# One round of sweeps (Lemma 1, Lemma 2, light cone)

Everything here is about a single round: a state `st` and an integer ceiling `n`.
`iter st n k` is the field after `k` sweeps of that round, so `field st n = iter st n nL`.

* **Lemma 1** (any monotone `sum4`, so it also holds for floating point):
  sweeps are monotone, the iterates only go down, they stay between `0` and the ceiling,
  and every free cell is at least the computed average of its neighbours (superharmonic).
* **Light cone** (any monotone `sum4`): after `k` sweeps a cell more than `k` steps from the
  frozen set is still exactly at the ceiling.
* **Lemma 2** (exact arithmetic): a free cell within `d ≤ k` steps of the frozen set is at
  least `(1/4)^d` below the ceiling after `k` sweeps.
-/

set_option linter.unusedSectionVars false

namespace FVB

open Finset

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type*} [Fintype V] [DecidableEq V]
variable {M : Map V} {P : Params K}

/-- The field after `k` sweeps of a round with ceiling `n`. -/
def iter (M : Map V) (P : Params K) (st : State V K) (n : ℕ) (k : ℕ) : V → K :=
  (sweep M P st.S)^[k] (startField st (n : K))

theorem field_eq_iter (st : State V K) (n : ℕ) : field M P st n = iter M P st n P.nL := rfl

theorem mem_freeCells {S : Finset V} {x : V} : x ∈ freeCells M S ↔ x ∉ S ∧ x ∉ M.obs := by
  simp [freeCells]

theorem sweep_of_free {S : Finset V} {u : V → K} {x : V} (hx : x ∈ freeCells M S) :
    sweep M P S u x = avg M P u x := by
  simp [sweep, hx]

theorem sweep_of_not_free {S : Finset V} {u : V → K} {x : V} (hx : x ∉ freeCells M S) :
    sweep M P S u x = u x := by
  simp [sweep, hx]

theorem startField_of_mem {st : State V K} {c : K} {x : V} (hx : x ∈ st.S) :
    startField st c x = st.Φ x := by
  simp [startField, hx]

theorem startField_of_not_mem {st : State V K} {c : K} {x : V} (hx : x ∉ st.S) :
    startField st c x = c := by
  simp [startField, hx]

theorem iter_zero (st : State V K) (n : ℕ) : iter M P st n 0 = startField st (n : K) := rfl

theorem iter_succ (st : State V K) (n k : ℕ) :
    iter M P st n (k + 1) = sweep M P st.S (iter M P st n k) := by
  simp only [iter, Function.iterate_succ_apply']

theorem iter_succ_of_free {st : State V K} {n k : ℕ} {x : V} (hx : x ∈ freeCells M st.S) :
    iter M P st n (k + 1) x = avg M P (iter M P st n k) x := by
  rw [iter_succ, sweep_of_free hx]

/-- Frozen cells and obstacles never change during a round. -/
theorem iter_of_not_free {st : State V K} {n : ℕ} {x : V} (hx : x ∉ freeCells M st.S) :
    ∀ k, iter M P st n k x = startField st (n : K) x := by
  intro k
  induction k with
  | zero => rfl
  | succ k ih => rw [iter_succ, sweep_of_not_free hx, ih]

theorem field_of_not_free {st : State V K} {n : ℕ} {x : V} (hx : x ∉ freeCells M st.S) :
    field M P st n x = startField st (n : K) x :=
  iter_of_not_free hx _

/-- A frozen cell keeps its frozen value throughout a round. -/
theorem iter_of_mem {st : State V K} {n : ℕ} {x : V} (hx : x ∈ st.S) (k : ℕ) :
    iter M P st n k x = st.Φ x := by
  rw [iter_of_not_free (fun h => (mem_freeCells.1 h).1 hx), startField_of_mem hx]

/-- An obstacle sits at the ceiling throughout a round. -/
theorem iter_of_obs {st : State V K} {n : ℕ} {x : V} (hS : x ∉ st.S) (ho : x ∈ M.obs)
    (k : ℕ) : iter M P st n k x = n := by
  rw [iter_of_not_free (fun h => (mem_freeCells.1 h).2 ho), startField_of_not_mem hS]

section good
variable (hg : GoodSum P.sum4)
include hg

/-- The computed average is monotone in the field. -/
theorem avg_mono {u v : V → K} (h : ∀ y, u y ≤ v y) (x : V) :
    avg M P u x ≤ avg M P v x := by
  unfold avg
  apply div_le_div_of_nonneg_right _ (by norm_num)
  exact hg.mono _ _ _ _ _ _ _ _ (h _) (h _) (h _) (h _)

/-- The computed average of a field that is at most the ceiling is at most the ceiling. -/
theorem avg_le_ceil {u : V → K} {n : ℕ} (h : ∀ y, u y ≤ n) (x : V) : avg M P u x ≤ n := by
  have h1 : avg M P u x ≤ avg M P (fun _ => (n : K)) x := avg_mono hg h x
  have h2 : avg M P (fun _ => (n : K)) x = n := by
    simp only [avg]; rw [hg.ceil n]; ring
  linarith

/-- The computed average of the constant ceiling is the ceiling. -/
theorem avg_const {u : V → K} {n : ℕ} {x : V} (h : ∀ i, u (M.nbr x i) = n) :
    avg M P u x = n := by
  simp only [avg, h]; rw [hg.ceil n]; ring

/-- The computed average of a nonnegative field is nonnegative. -/
theorem avg_nonneg {u : V → K} (h : ∀ y, 0 ≤ u y) (x : V) : 0 ≤ avg M P u x := by
  have h1 : avg M P (fun _ => ((0 : ℕ) : K)) x ≤ avg M P u x :=
    avg_mono hg (fun y => by simpa using h y) x
  have h2 : avg M P (fun _ => ((0 : ℕ) : K)) x = 0 := by
    simp only [avg]; rw [hg.ceil 0]; simp
  linarith

/-- **Lemma 1, monotonicity.** A sweep is monotone in the field. -/
theorem sweep_mono {S : Finset V} {u v : V → K} (h : ∀ y, u y ≤ v y) (x : V) :
    sweep M P S u x ≤ sweep M P S v x := by
  by_cases hx : x ∈ freeCells M S
  · rw [sweep_of_free hx, sweep_of_free hx]; exact avg_mono hg h x
  · rw [sweep_of_not_free hx, sweep_of_not_free hx]; exact h x

variable {st : State V K} {n : ℕ}

/-- Frozen values lie between 0 and the ceiling (true for every state reached by a run). -/
def Bounded (st : State V K) (n : ℕ) : Prop := ∀ y ∈ st.S, 0 ≤ st.Φ y ∧ st.Φ y ≤ n

omit hg in
theorem startField_le (hb : Bounded st n) (y : V) : startField st (n : K) y ≤ n := by
  by_cases hy : y ∈ st.S
  · rw [startField_of_mem hy]; exact (hb y hy).2
  · rw [startField_of_not_mem hy]

omit hg in
theorem startField_nonneg (hb : Bounded st n) (y : V) : 0 ≤ startField st (n : K) y := by
  by_cases hy : y ∈ st.S
  · rw [startField_of_mem hy]; exact (hb y hy).1
  · rw [startField_of_not_mem hy]; exact Nat.cast_nonneg n

/-- **Lemma 1, ceiling.** Every iterate is at most the ceiling. -/
theorem iter_le_ceil (hb : Bounded st n) : ∀ k y, iter M P st n k y ≤ n := by
  intro k
  induction k with
  | zero => exact startField_le hb
  | succ k ih =>
    intro y
    by_cases hy : y ∈ freeCells M st.S
    · rw [iter_succ_of_free hy]; exact avg_le_ceil hg ih y
    · rw [iter_of_not_free hy]; exact startField_le hb y

/-- **Lemma 1, nonnegativity.** Every iterate is nonnegative. -/
theorem iter_nonneg (hb : Bounded st n) : ∀ k y, 0 ≤ iter M P st n k y := by
  intro k
  induction k with
  | zero => exact startField_nonneg hb
  | succ k ih =>
    intro y
    by_cases hy : y ∈ freeCells M st.S
    · rw [iter_succ_of_free hy]; exact avg_nonneg hg ih y
    · rw [iter_of_not_free hy]; exact startField_nonneg hb y

/-- **Lemma 1, monotone iterates.** Each sweep can only lower the field. -/
theorem iter_succ_le (hb : Bounded st n) : ∀ k y, iter M P st n (k + 1) y ≤ iter M P st n k y := by
  intro k
  induction k with
  | zero =>
    intro y
    by_cases hy : y ∈ freeCells M st.S
    · rw [iter_succ_of_free hy, iter_zero, startField_of_not_mem (mem_freeCells.1 hy).1]
      exact avg_le_ceil hg (startField_le hb) y
    · rw [iter_of_not_free hy, iter_of_not_free hy]
  | succ k ih =>
    intro y
    have h := sweep_mono (M := M) (S := st.S) hg ih y
    simpa only [iter_succ] using h

theorem iter_anti (hb : Bounded st n) {j k : ℕ} (hjk : j ≤ k) (y : V) :
    iter M P st n k y ≤ iter M P st n j y := by
  induction k, hjk using Nat.le_induction with
  | base => exact le_rfl
  | succ k _ ih => exact (iter_succ_le hg hb k y).trans ih

/-- **Lemma 1, superharmonicity.** At every sweep, every free cell is at least the computed
average of its neighbours. For exact arithmetic this is `Δu ≤ 0`; for floating point it says
the stored value is at least the *rounded* average of the stored neighbour values. -/
theorem avg_iter_le (hb : Bounded st n) {x : V} (hx : x ∈ freeCells M st.S) :
    ∀ k, avg M P (iter M P st n k) x ≤ iter M P st n k x := by
  intro k
  cases k with
  | zero =>
    rw [iter_zero, startField_of_not_mem (mem_freeCells.1 hx).1]
    exact avg_le_ceil hg (startField_le hb) x
  | succ k =>
    rw [iter_succ_of_free hx]
    exact avg_mono hg (iter_succ_le hg hb k) x

end good

/-! ### Distance layers -/

/-- `W A B d`: cells of `A`, plus cells of `B` joined to `A` by at most `d` neighbour steps
through `B`. -/
def W (M : Map V) (A B : Finset V) : ℕ → Finset V
  | 0 => A
  | d + 1 => W M A B d ∪ B.filter (fun x => ∃ i, M.nbr x i ∈ W M A B d)

theorem W_zero (A B : Finset V) : W M A B 0 = A := rfl

theorem mem_W_succ {A B : Finset V} {d : ℕ} {x : V} :
    x ∈ W M A B (d + 1) ↔ x ∈ W M A B d ∨ (x ∈ B ∧ ∃ i, M.nbr x i ∈ W M A B d) := by
  simp [W]

theorem W_subset_succ (A B : Finset V) (d : ℕ) : W M A B d ⊆ W M A B (d + 1) := by
  intro x hx; exact mem_W_succ.2 (Or.inl hx)

theorem W_mono_d (A B : Finset V) {d e : ℕ} (h : d ≤ e) : W M A B d ⊆ W M A B e := by
  induction e, h using Nat.le_induction with
  | base => exact le_rfl
  | succ e _ ih => exact ih.trans (W_subset_succ A B e)

theorem W_mono_A {A A' B : Finset V} (h : A ⊆ A') : ∀ d, W M A B d ⊆ W M A' B d := by
  intro d
  induction d with
  | zero => exact h
  | succ d ih =>
    intro x hx
    rcases mem_W_succ.1 hx with hx | ⟨hB, i, hi⟩
    · exact mem_W_succ.2 (Or.inl (ih hx))
    · exact mem_W_succ.2 (Or.inr ⟨hB, i, ih hi⟩)

theorem W_mono_B {A B B' : Finset V} (h : B ⊆ B') : ∀ d, W M A B d ⊆ W M A B' d := by
  intro d
  induction d with
  | zero => exact le_rfl
  | succ d ih =>
    intro x hx
    rcases mem_W_succ.1 hx with hx | ⟨hB, i, hi⟩
    · exact mem_W_succ.2 (Or.inl (ih hx))
    · exact mem_W_succ.2 (Or.inr ⟨h hB, i, ih hi⟩)

theorem W_subset_union (A B : Finset V) : ∀ d, W M A B d ⊆ A ∪ B := by
  intro d
  induction d with
  | zero => exact subset_union_left
  | succ d ih =>
    intro x hx
    rcases mem_W_succ.1 hx with hx | ⟨hB, _⟩
    · exact ih hx
    · exact mem_union_right _ hB

theorem W_add (A B : Finset V) (a : ℕ) : ∀ b, W M A B (a + b) = W M (W M A B a) B b := by
  intro b
  induction b with
  | zero => rfl
  | succ b ih =>
    rw [← add_assoc]
    ext x
    rw [mem_W_succ, mem_W_succ, ih]

section light
variable (hg : GoodSum P.sum4)
include hg

/-- **Light cone.** After `k` sweeps, a cell outside `W S free k` is still exactly at the
ceiling: information moves at most one cell per sweep. Holds for any monotone `sum4` that
is exact on the ceiling, so it also holds in floating point. -/
theorem iter_eq_ceil_of_not_mem_W {st : State V K} {n : ℕ} :
    ∀ k x, x ∉ W M st.S (freeCells M st.S) k → iter M P st n k x = n := by
  intro k
  induction k with
  | zero =>
    intro x hx
    rw [iter_zero, startField_of_not_mem (by simpa [W_zero] using hx)]
  | succ k ih =>
    intro x hx
    rw [mem_W_succ, not_or, not_and] at hx
    have hxS : x ∉ st.S := fun h => hx.1 (W_mono_d _ _ (Nat.zero_le k) (by simpa [W_zero] using h))
    by_cases hf : x ∈ freeCells M st.S
    · rw [iter_succ_of_free hf]
      apply avg_const hg
      intro i
      apply ih
      intro hi
      exact hx.2 hf ⟨i, hi⟩
    · rw [iter_of_not_free hf, startField_of_not_mem hxS]

end light

section exact
variable (hsum : P.sum4 = exactSum)
include hsum

theorem goodSum_of_exact : GoodSum P.sum4 := hsum ▸ exactSum_good

theorem avg_exact (u : V → K) (x : V) :
    avg M P u x = (u (M.nbr x 0) + u (M.nbr x 1) + u (M.nbr x 2) + u (M.nbr x 3)) / 4 := by
  simp [avg, hsum, exactSum]

/-- **Lemma 2 (exact arithmetic).** Suppose every frozen value is at least 1 below the
ceiling. Then after `k` sweeps, every cell within `d ≤ k` steps of the frozen set is at least
`(1/4)^d` below the ceiling. -/
theorem drop_bound {st : State V K} {n : ℕ}
    (hb : Bounded st n) (hS : ∀ y ∈ st.S, st.Φ y ≤ (n : K) - 1) :
    ∀ k d, d ≤ k → ∀ x ∈ W M st.S (freeCells M st.S) d,
      iter M P st n k x ≤ (n : K) - (1 / 4 : K) ^ d := by
  have hg := goodSum_of_exact hsum
  have hpow : ∀ d : ℕ, (1 / 4 : K) ^ d ≤ 1 := fun d => pow_le_one₀ (by norm_num) (by norm_num)
  have frozen : ∀ k d x, x ∈ st.S → iter M P st n k x ≤ (n : K) - (1 / 4 : K) ^ d := by
    intro k d x hx
    rw [iter_of_mem hx]
    have := hS x hx
    have := hpow d
    linarith
  intro k
  induction k with
  | zero =>
    intro d hd x hx
    have hd0 : d = 0 := Nat.le_zero.1 hd
    subst hd0
    exact frozen 0 0 x (by simpa [W_zero] using hx)
  | succ k ih =>
    intro d hd x hx
    by_cases hxS : x ∈ st.S
    · exact frozen _ _ x hxS
    cases d with
    | zero => exact absurd (by simpa [W_zero] using hx) hxS
    | succ d =>
      have hdk : d ≤ k := Nat.succ_le_succ_iff.1 hd
      rcases mem_W_succ.1 hx with hx' | ⟨hB, i, hi⟩
      · have h1 := ih d hdk x hx'
        have h2 := iter_succ_le (M := M) hg hb k x
        have h3 : (1 / 4 : K) ^ (d + 1) ≤ (1 / 4 : K) ^ d :=
          pow_le_pow_of_le_one (by norm_num) (by norm_num) (Nat.le_succ d)
        linarith
      · rw [iter_succ_of_free hB, avg_exact hsum]
        have hi' := ih d hdk _ hi
        have hc := iter_le_ceil (M := M) hg hb k
        have hp : (1 / 4 : K) ^ (d + 1) = (1 / 4 : K) ^ d / 4 := by rw [pow_succ]; ring
        rw [hp]
        have h0 := hc (M.nbr x 0)
        have h1 := hc (M.nbr x 1)
        have h2 := hc (M.nbr x 2)
        have h3 := hc (M.nbr x 3)
        generalize (1 / 4 : K) ^ d = A at hi' ⊢
        fin_cases i <;> simp at hi' <;> linarith

end exact

end FVB
