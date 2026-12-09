import FVB.Minima

/-!
# Progress, termination and completeness (Theorem 2)

`ball M L` is the set of cells joined to the goal by a path of at most `L` neighbour steps that
avoids obstacles. A cell has an obstacle-free path to the goal (`ReflTransGen (Adj M) s goal`)
exactly when it lies in some `ball M L`.

Let `D ≥ 1` be any number of sweeps with `D ≤ nL` and `ε < (1/4)^D`; the paper takes the
largest such `D` (13 when `ε = 10⁻⁸` and `nL ≥ 13`).

* `ball_subset_run`: after `r` rounds every cell of `ball M (r * D)` is frozen. The front
  advances at least `D` cells per round, so a start at path distance `L` is frozen after
  `⌈L / D⌉` rounds (exact arithmetic).
* `run_subset_ball`: no cell beyond `ball M (r * nL)` is frozen after `r` rounds. The front
  advances at most `nL` cells per round (any monotone arithmetic, so floating point too).
* `exists_stall`: within `|V|` rounds there is a round that freezes nothing.
* `closed_of_stall`, `stall_iff_component`: when a round freezes nothing, the frozen set is
  exactly the set of cells with an obstacle-free path to the goal.
* `fvb_complete`: every cell with an obstacle-free path to the goal is frozen after `|V|`
  rounds, and plateau-aware descent from it reaches the goal.
* `fvb_no_path`: when a round freezes nothing, any start that is still not frozen has no
  obstacle-free path to the goal, so reporting "no path" is correct.
-/

set_option linter.unusedSectionVars false

namespace FVB

open Finset Relation

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type*} [Fintype V] [DecidableEq V]
variable {M : Map V} {P : Params K}

/-- Cells that are not obstacles. -/
def nonobs (M : Map V) : Finset V := univ.filter (· ∉ M.obs)

/-- Cells within `L` obstacle-free steps of the goal. -/
def ball (M : Map V) (L : ℕ) : Finset V := W M {M.goal} (nonobs M) L

/-- An obstacle-free move: from a non-obstacle cell to one of its neighbours. -/
def Adj (M : Map V) (a b : V) : Prop := a ∉ M.obs ∧ ∃ i, M.nbr a i = b

theorem mem_nonobs {x : V} : x ∈ nonobs M ↔ x ∉ M.obs := by simp [nonobs]

theorem freeCells_subset_nonobs (S : Finset V) : freeCells M S ⊆ nonobs M := by
  intro x hx; exact mem_nonobs.2 (mem_freeCells.1 hx).2

/-- A cell with an obstacle-free path to the goal lies in some ball. -/
theorem exists_ball_of_path {s : V} (h : ReflTransGen (Adj M) s M.goal) : ∃ L, s ∈ ball M L := by
  induction h using ReflTransGen.head_induction_on with
  | refl => exact ⟨0, by simp [ball, W_zero]⟩
  | head hac _ ih =>
    obtain ⟨L, hL⟩ := ih
    obtain ⟨hno, i, hi⟩ := hac
    refine ⟨L + 1, mem_W_succ.2 (Or.inr ⟨mem_nonobs.2 hno, i, ?_⟩)⟩
    rw [hi]; exact hL

/-- Every cell of a ball has an obstacle-free path to the goal. -/
theorem path_of_mem_ball : ∀ {L : ℕ} {s : V}, s ∈ ball M L → ReflTransGen (Adj M) s M.goal := by
  intro L
  induction L with
  | zero =>
    intro s hs
    simp [ball, W_zero] at hs
    rw [hs]
  | succ L ih =>
    intro s hs
    rcases mem_W_succ.1 hs with hs | ⟨hB, i, hi⟩
    · exact ih hs
    · exact ReflTransGen.head ⟨mem_nonobs.1 hB, i, rfl⟩ (ih hi)

/-- With the frozen set as the base, walking through non-obstacle cells is the same as walking
through free cells. -/
theorem W_nonobs_subset_free (S : Finset V) :
    ∀ d, W M S (nonobs M) d ⊆ W M S (freeCells M S) d := by
  intro d
  induction d with
  | zero => exact le_rfl
  | succ d ih =>
    intro x hx
    rcases mem_W_succ.1 hx with hx | ⟨hB, i, hi⟩
    · exact mem_W_succ.2 (Or.inl (ih hx))
    · by_cases hxS : x ∈ S
      · exact W_mono_d _ _ (Nat.zero_le _) (by simpa [W_zero] using hxS)
      · exact mem_W_succ.2 (Or.inr ⟨mem_freeCells.2 ⟨hxS, mem_nonobs.1 hB⟩, i, ih hi⟩)

section exact
variable (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε)
include hsum hε

/-- **One round advances the front by `D` cells (exact arithmetic).** If `D ≤ nL` and
`ε < (1/4)^D`, every cell within `D` free steps of the frozen set freezes in the next round. -/
theorem W_subset_next {D : ℕ} (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : K) ^ D) (R : ℕ) :
    W M (run M P R).S (freeCells M (run M P R).S) D ⊆ (run M P (R + 1)).S := by
  have hg := goodSum_of_exact hsum
  intro x hx
  rw [run_succ, step_S]
  by_cases hxS : x ∈ (run M P R).S
  · exact mem_union_left _ hxS
  have hxf : x ∈ freeCells M (run M P R).S := by
    rcases mem_union.1 (W_subset_union _ _ D hx) with h | h
    · exact absurd h hxS
    · exact h
  have hdrop := drop_bound (M := M) hsum (run_bounded_succ hg R) (run_le_ceil_sub_one hg R)
    P.nL D hDn x hx
  rw [← field_eq_iter] at hdrop
  exact mem_union_right _ (mem_newly.2 ⟨hxf, by linarith⟩)

/-- **Theorem 2, lower bound on progress (exact arithmetic).** After `r` rounds, every cell
within `r * D` obstacle-free steps of the goal is frozen. -/
theorem ball_subset_run {D : ℕ} (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : K) ^ D) :
    ∀ r, ball M (r * D) ⊆ (run M P r).S := by
  intro r
  induction r with
  | zero =>
    intro x hx
    simp [ball, W_zero] at hx
    rw [hx]; exact goal_mem 0
  | succ r ih =>
    rw [Nat.succ_mul, ball, W_add]
    calc W M (W M {M.goal} (nonobs M) (r * D)) (nonobs M) D
        ⊆ W M (run M P r).S (nonobs M) D := W_mono_A ih D
      _ ⊆ W M (run M P r).S (freeCells M (run M P r).S) D :=
          W_nonobs_subset_free _ D
      _ ⊆ (run M P (r + 1)).S := W_subset_next hsum hε hDn hDε r

/-- **Completeness with a round count (exact arithmetic).** A start at most `L` obstacle-free
steps from the goal is frozen after any `r` rounds with `L ≤ r * D`, and plateau-aware descent
from it reaches the goal. -/
theorem fvb_complete_rounds {D : ℕ} (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : K) ^ D)
    {L r : ℕ} (hLr : L ≤ r * D) {s : V} (hs : s ∈ ball M L) :
    s ∈ (run M P r).S ∧ ReflTransGen (DStep M (run M P r)) s M.goal := by
  have hsr : s ∈ (run M P r).S := ball_subset_run hsum hε hDn hDε r (W_mono_d _ _ hLr hs)
  exact ⟨hsr, descent_reaches_goal hsum hε r hsr⟩

/-- **A stalled round means the frozen set is closed (exact arithmetic).** If round `R + 1`
freezes nothing, every non-obstacle cell next to a frozen cell is already frozen. -/
theorem closed_of_stall {D : ℕ} (hD1 : 1 ≤ D) (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : K) ^ D)
    {R : ℕ} (hstall : (run M P (R + 1)).S = (run M P R).S) {x : V} (hx : x ∉ M.obs)
    (hnb : ∃ i, M.nbr x i ∈ (run M P R).S) : x ∈ (run M P R).S := by
  by_cases hxS : x ∈ (run M P R).S
  · exact hxS
  have h1 : x ∈ W M (run M P R).S (freeCells M (run M P R).S) 1 := by
    obtain ⟨i, hi⟩ := hnb
    exact mem_W_succ.2 (Or.inr ⟨mem_freeCells.2 ⟨hxS, hx⟩, i, by simpa [W_zero] using hi⟩)
  have := W_subset_next hsum hε hDn hDε R (W_mono_d _ _ hD1 h1)
  rwa [hstall] at this

/-- At a stalled round, every cell with an obstacle-free path to the goal is frozen. -/
theorem path_mem_of_stall {D : ℕ} (hD1 : 1 ≤ D) (hDn : D ≤ P.nL)
    (hDε : P.ε < (1 / 4 : K) ^ D) {R : ℕ} (hstall : (run M P (R + 1)).S = (run M P R).S)
    {s : V} (hs : ReflTransGen (Adj M) s M.goal) : s ∈ (run M P R).S := by
  induction hs using ReflTransGen.head_induction_on with
  | refl => exact goal_mem R
  | head hac _ ih =>
    obtain ⟨hno, i, hi⟩ := hac
    exact closed_of_stall hsum hε hD1 hDn hDε hstall hno ⟨i, hi ▸ ih⟩

/-- **Correct "no path" report (exact arithmetic).** If a round freezes nothing and the start
is still not frozen, the start has no obstacle-free path to the goal. -/
theorem fvb_no_path {D : ℕ} (hD1 : 1 ≤ D) (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : K) ^ D)
    {R : ℕ} (hstall : (run M P (R + 1)).S = (run M P R).S) {s : V}
    (hs : s ∉ (run M P R).S) : ¬ ReflTransGen (Adj M) s M.goal :=
  fun h => hs (path_mem_of_stall hsum hε hD1 hDn hDε hstall h)

end exact

/-- **Upper bound on progress (any monotone arithmetic, including floating point).** After `r`
rounds no cell more than `r * nL` obstacle-free steps from the goal is frozen. -/
theorem run_subset_ball (hg : GoodSum P.sum4) (hε : 0 ≤ P.ε) :
    ∀ r, (run M P r).S ⊆ ball M (r * P.nL) := by
  intro r
  induction r with
  | zero =>
    intro x hx
    rw [mem_run_zero.1 hx]
    simp [ball, W_zero]
  | succ r ih =>
    rw [run_succ, step_S, Nat.succ_mul, ball, W_add]
    apply union_subset
    · exact ih.trans (W_mono_d _ _ (Nat.zero_le _))
    · intro x hx
      obtain ⟨hxf, hlt⟩ := mem_newly.1 hx
      have hW : x ∈ W M (run M P r).S (freeCells M (run M P r).S) P.nL := by
        by_contra hW
        rw [field_eq_iter, iter_eq_ceil_of_not_mem_W hg P.nL x hW] at hlt
        linarith
      exact W_mono_A ih _ (W_mono_B (freeCells_subset_nonobs _) _ hW)

/-- Every frozen cell has an obstacle-free path to the goal. -/
theorem path_of_mem_run (hg : GoodSum P.sum4) (hε : 0 ≤ P.ε) {R : ℕ} {s : V}
    (hs : s ∈ (run M P R).S) : ReflTransGen (Adj M) s M.goal :=
  path_of_mem_ball (run_subset_ball hg hε R hs)

/-- **Termination.** Within `|V|` rounds some round freezes nothing. -/
theorem exists_stall : ∃ R ≤ Fintype.card V, (run M P (R + 1)).S = (run M P R).S := by
  by_contra hcon
  push Not at hcon
  have hgrow : ∀ R, R ≤ Fintype.card V + 1 → R + 1 ≤ ((run M P R).S).card := by
    intro R
    induction R with
    | zero =>
      intro _
      have : (run M P 0).S = {M.goal} := by ext x; simp [mem_run_zero]
      rw [this, card_singleton]
    | succ R ih =>
      intro hR
      have hss : (run M P R).S ⊂ (run M P (R + 1)).S :=
        Finset.ssubset_iff_subset_ne.2 ⟨run_S_mono (Nat.le_succ R), (hcon R (by omega)).symm⟩
      have := card_lt_card hss
      have := ih (by omega)
      omega
  have h1 := hgrow (Fintype.card V + 1) le_rfl
  have h2 := card_le_univ (run M P (Fintype.card V + 1)).S
  omega

section exact
variable (hsum : P.sum4 = exactSum) (hε : 0 ≤ P.ε)
include hsum hε

/-- **At a stall the frozen set is exactly the goal's obstacle-free component.** -/
theorem stall_iff_component {D : ℕ} (hD1 : 1 ≤ D) (hDn : D ≤ P.nL)
    (hDε : P.ε < (1 / 4 : K) ^ D) {R : ℕ} (hstall : (run M P (R + 1)).S = (run M P R).S)
    (s : V) : s ∈ (run M P R).S ↔ ReflTransGen (Adj M) s M.goal :=
  ⟨path_of_mem_run (goodSum_of_exact hsum) hε, path_mem_of_stall hsum hε hD1 hDn hDε hstall⟩

/-- **Theorem 2, completeness (exact arithmetic).** Every cell with an obstacle-free path to the
goal is frozen after `|V|` rounds, and plateau-aware descent from it reaches the goal. -/
theorem fvb_complete {D : ℕ} (hD1 : 1 ≤ D) (hDn : D ≤ P.nL) (hDε : P.ε < (1 / 4 : K) ^ D)
    {s : V} (hs : ReflTransGen (Adj M) s M.goal) :
    s ∈ (run M P (Fintype.card V)).S ∧
      ReflTransGen (DStep M (run M P (Fintype.card V))) s M.goal := by
  obtain ⟨R, hR, hstall⟩ := exists_stall (M := M) (P := P)
  have hsR := path_mem_of_stall hsum hε hD1 hDn hDε hstall hs
  have hsV := run_S_mono hR hsR
  exact ⟨hsV, descent_reaches_goal hsum hε _ hsV⟩

end exact

end FVB
