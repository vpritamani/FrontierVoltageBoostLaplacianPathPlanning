import FVB.Sweep

/-!
# Facts about whole runs

Bookkeeping that every later proof uses:

* the frozen set only grows, and frozen values and round numbers never change;
* the goal is frozen at value 0 in round 0, and frozen cells are never obstacles;
* a frozen cell other than the goal froze in a definite round `k + 1`, as a free cell whose
  round-`(k+1)` field value was below `k + 1 - ε`, and its frozen value is that field value;
* a frozen cell is in the frozen set after round `r` exactly when its round number is `≤ r`;
* frozen values after `R` rounds lie in `[0, R]`.
-/

set_option linter.unusedSectionVars false

namespace FVB

open Finset

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type*} [Fintype V] [DecidableEq V]
variable {M : Map V} {P : Params K}

theorem mem_newly {st : State V K} {c : K} {x : V} :
    x ∈ newly M P st c ↔ x ∈ freeCells M st.S ∧ field M P st c x < c - P.ε := by
  simp [newly]

theorem newly_subset_free (st : State V K) (c : K) : newly M P st c ⊆ freeCells M st.S :=
  filter_subset _ _

@[simp] theorem step_S (r : ℕ) (st : State V K) :
    (step M P r st).S = st.S ∪ newly M P st (r : K) := rfl

theorem step_Φ_of_mem {r : ℕ} {st : State V K} {x : V} (hx : x ∈ st.S) :
    (step M P r st).Φ x = st.Φ x := by simp [step, hx]

theorem step_rnd_of_mem {r : ℕ} {st : State V K} {x : V} (hx : x ∈ st.S) :
    (step M P r st).rnd x = st.rnd x := by simp [step, hx]

theorem step_Φ_of_not_mem {r : ℕ} {st : State V K} {x : V} (hx : x ∉ st.S) :
    (step M P r st).Φ x = field M P st (r : K) x := by simp [step, hx]

theorem step_rnd_of_not_mem {r : ℕ} {st : State V K} {x : V} (hx : x ∉ st.S) :
    (step M P r st).rnd x = r := by simp [step, hx]

theorem run_zero : run M P 0 = init M := rfl

theorem run_succ (r : ℕ) : run M P (r + 1) = step M P (r + 1) (run M P r) := rfl

theorem mem_run_zero {x : V} : x ∈ (run M P 0).S ↔ x = M.goal := by
  simp [run_zero, init]

/-- The frozen set only grows. -/
theorem run_S_mono {r R : ℕ} (h : r ≤ R) : (run M P r).S ⊆ (run M P R).S := by
  induction R, h using Nat.le_induction with
  | base => exact le_rfl
  | succ R _ ih =>
    rw [run_succ, step_S]
    exact ih.trans subset_union_left

/-- Frozen values and round numbers never change. -/
theorem run_stable {r R : ℕ} (h : r ≤ R) {x : V} (hx : x ∈ (run M P r).S) :
    (run M P R).Φ x = (run M P r).Φ x ∧ (run M P R).rnd x = (run M P r).rnd x := by
  induction R, h using Nat.le_induction with
  | base => exact ⟨rfl, rfl⟩
  | succ R hrR ih =>
    have hxR := run_S_mono hrR hx
    rw [run_succ, step_Φ_of_mem hxR, step_rnd_of_mem hxR]
    exact ih

theorem goal_mem (R : ℕ) : M.goal ∈ (run M P R).S :=
  run_S_mono (Nat.zero_le R) (mem_run_zero.2 rfl)

theorem goal_Φ (R : ℕ) : (run M P R).Φ M.goal = 0 := by
  rw [(run_stable (Nat.zero_le R) (mem_run_zero.2 rfl)).1]; rfl

theorem goal_rnd (R : ℕ) : (run M P R).rnd M.goal = 0 := by
  rw [(run_stable (Nat.zero_le R) (mem_run_zero.2 rfl)).2]; rfl

/-- Frozen cells are never obstacles. -/
theorem not_obs_of_mem (R : ℕ) {x : V} (hx : x ∈ (run M P R).S) : x ∉ M.obs := by
  induction R with
  | zero => rw [mem_run_zero.1 hx]; exact M.goal_not_obs
  | succ R ih =>
    rw [run_succ, step_S, mem_union] at hx
    rcases hx with hx | hx
    · exact ih hx
    · exact (mem_freeCells.1 (newly_subset_free _ _ hx)).2

theorem rnd_le (R : ℕ) {x : V} (hx : x ∈ (run M P R).S) : (run M P R).rnd x ≤ R := by
  induction R with
  | zero => rw [mem_run_zero.1 hx, goal_rnd]
  | succ R ih =>
    rw [run_succ] at hx ⊢
    by_cases h : x ∈ (run M P R).S
    · rw [step_rnd_of_mem h]; exact (ih h).trans (Nat.le_succ R)
    · rw [step_rnd_of_not_mem h]

/-- **History.** A frozen cell other than the goal froze in some round `k + 1`, as a newly
frozen cell of that round, and keeps the field value it had then. -/
theorem history (R : ℕ) {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal) :
    ∃ k, (run M P R).rnd x = k + 1 ∧ x ∈ newly M P (run M P k) ((k + 1 : ℕ) : K) ∧
      (run M P R).Φ x = field M P (run M P k) ((k + 1 : ℕ) : K) x := by
  induction R with
  | zero => exact absurd (mem_run_zero.1 hx) hxg
  | succ R ih =>
    by_cases h : x ∈ (run M P R).S
    · obtain ⟨k, h1, h2, h3⟩ := ih h
      refine ⟨k, ?_, h2, ?_⟩
      · rw [run_succ, step_rnd_of_mem h, h1]
      · rw [run_succ, step_Φ_of_mem h, h3]
    · rw [run_succ, step_S, mem_union] at hx
      refine ⟨R, ?_, hx.resolve_left h, ?_⟩
      · rw [run_succ, step_rnd_of_not_mem h]
      · rw [run_succ, step_Φ_of_not_mem h]

/-- A frozen cell is frozen after round `r` exactly when its round number is at most `r`. -/
theorem mem_run_iff {r R : ℕ} (h : r ≤ R) {x : V} (hx : x ∈ (run M P R).S) :
    x ∈ (run M P r).S ↔ (run M P R).rnd x ≤ r := by
  constructor
  · intro hr
    rw [(run_stable h hr).2]
    exact rnd_le r hr
  · intro hle
    by_cases hg : x = M.goal
    · rw [hg]; exact goal_mem r
    · obtain ⟨k, h1, h2, _⟩ := history R hx hg
      have : x ∈ (run M P (k + 1)).S := by
        rw [run_succ, step_S]; exact mem_union_right _ h2
      exact run_S_mono (by omega) this

/-- A frozen cell other than the goal sits strictly below its round's threshold. -/
theorem Φ_lt_threshold (R : ℕ) {x : V} (hx : x ∈ (run M P R).S) (hxg : x ≠ M.goal) :
    (run M P R).Φ x < ((run M P R).rnd x : K) - P.ε := by
  obtain ⟨k, h1, h2, h3⟩ := history R hx hxg
  rw [h1, h3]
  exact (mem_newly.1 h2).2

/-- After `R` rounds, frozen values lie in `[0, R]`. -/
theorem run_bounded (hg : GoodSum P.sum4) (R : ℕ) : Bounded (run M P R) R := by
  induction R with
  | zero =>
    intro y hy
    rw [mem_run_zero.1 hy, goal_Φ]
    simp
  | succ R ih =>
    intro y hy
    have hb' : Bounded (run M P R) (R + 1) := fun z hz =>
      ⟨(ih z hz).1, by have := (ih z hz).2; push_cast; linarith⟩
    by_cases h : y ∈ (run M P R).S
    · rw [run_succ, step_Φ_of_mem h]
      exact hb' y h
    · rw [run_succ, step_Φ_of_not_mem h, field_eq_iter]
      exact ⟨iter_nonneg hg hb' _ _, iter_le_ceil hg hb' _ _⟩

/-- At the start of round `R + 1`, frozen values are bounded by the new ceiling. -/
theorem run_bounded_succ (hg : GoodSum P.sum4) (R : ℕ) :
    Bounded (run M P R) (R + 1) := fun z hz =>
  ⟨(run_bounded hg R z hz).1, by have := (run_bounded hg R z hz).2; push_cast; linarith⟩

/-- At the start of round `R + 1`, frozen values are at least 1 below the new ceiling. -/
theorem run_le_ceil_sub_one (hg : GoodSum P.sum4) (R : ℕ) :
    ∀ y ∈ (run M P R).S, (run M P R).Φ y ≤ ((R + 1 : ℕ) : K) - 1 := fun z hz => by
  have := (run_bounded hg R z hz).2; push_cast; linarith

end FVB
