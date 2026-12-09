import FVB.Float
import Mathlib.Algebra.Order.Field.Rat

/-! Run the Lean model on a small map over `ℚ` and print the frozen field, to compare with an
independent Python implementation of the repo's update rule (exact fractions). -/

open FVB

/-- Four neighbour slots (up, down, left, right) on an `H × W` grid stored row by row,
with edge padding: a slot that would leave the grid points back at the cell itself. -/
def gridNbr (H W : ℕ) (p : Fin (H * W)) (k : Fin 4) : Fin (H * W) :=
  let i := p.val / W
  let j := p.val % W
  let q : ℕ := match k.val with
    | 0 => if 0 < i then p.val - W else p.val
    | 1 => if i + 1 < H then p.val + W else p.val
    | 2 => if 0 < j then p.val - 1 else p.val
    | _ => if j + 1 < W then p.val + 1 else p.val
  if h : q < H * W then ⟨q, h⟩ else p

/-- The map (rows top to bottom, `#` = obstacle, `G` = goal)
```
G . . . .
# # # . .
. . . . .
. . # # .
```
-/
def demo : Map (Fin 20) where
  nbr := gridNbr 4 5
  obs := {5, 6, 7, 17, 18}
  goal := 0
  goal_not_obs := by decide

def demoP : Params ℚ where
  nL := 2
  ε := 1 / 1000
  sum4 := exactSum

def frozenList (R : ℕ) : List (ℕ × ℚ × ℕ) :=
  (List.finRange 20).filterMap fun p =>
    if p ∈ (run demo demoP R).S then
      some (p.val, (run demo demoP R).Φ p, (run demo demoP R).rnd p)
    else none

#eval frozenList 6
