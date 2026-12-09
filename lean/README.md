# FVB in Lean 4: machine-checked correctness of Frontier Voltage Boost

This is a Lean 4 / Mathlib formalization of the discrete correctness claims for Frontier
Voltage Boost (FVB) Laplacian path planning. Every theorem listed below compiles with no
`sorry`. It uses only Lean's three standard axioms (`propext`, `Classical.choice`,
`Quot.sound`); `Examples/Axioms.lean` prints them.

## Build

```bash
# needs elan (https://github.com/leanprover/elan)
cd lean
lake exe cache get     # downloads prebuilt Mathlib
lake build             # checks every proof
lake env lean Examples/Axioms.lean   # prints the axioms each main theorem uses
lake env lean Examples/Sanity.lean   # runs the model on a small map over ℚ
```

The project pins Lean `v4.37.0-rc2` and Mathlib commit `9f5e3ee2`.

## What exactly is modelled

`FVB/Model.lean` states the algorithm as the repo runs it
(`../Algorithms/Frontier Voltage Boost/frontiervoltageboostlaplace.py`, `_solve_phi` and
`_laplace_step`):

| Repo code | Lean model |
|---|---|
| `np.pad(phi, 1, mode='edge')` | each cell has 4 neighbour slots, and a slot that would leave the map points back at the cell |
| `(up + down + left + right) * 0.25` applied to `free` cells only, from the old `phi` (Jacobi) | `sweep`: free cells take `sum4(...)/4` of the previous field, every other cell keeps its value |
| `v_max` starts at 1 and goes up by 1 each round | round `r` uses ceiling `r` |
| `phi[free \| obstacle] = v_max` | `startField`: frozen cells keep their value, every other cell starts at the ceiling |
| `n_l` sweeps, then `s_new = free & (phi < v_max - epsilon)` | `field` = `nL` sweeps; `newly` = free cells strictly below `ceiling - ε` |
| goal pinned to 0 | the goal is frozen at 0 in round 0 |

The model works over any graph with four slots per cell, not only grids, and over any
ordered field (`ℝ`, `ℚ`, …). `Examples/Sanity.lean` runs it over `ℚ` on a 4×5 map with
`nL = 2` and `ε = 1/1000`. Its frozen values match, fraction for fraction, an independent
Python re-implementation of the repo loop in exact arithmetic.

Floating point (`FVB/Float.lean`) uses the same model, with the sum computed as
`fl(fl(fl(a+b)+c)+d)`, the order numpy uses. Three things are assumed about `fl`:

- it is monotone;
- it is exact on integers (IEEE doubles are exact up to 2^53, far above any ceiling);
- it has relative error at most `u` on nonnegative numbers (`u = 2^-53` for doubles).

Multiplying by 0.25 is exact in binary floating point.

## Claims and where they are proved

"Exact" means exact arithmetic. "Any `e`" means any arithmetic whose 4-term sum undershoots
the true sum by at most a relative `e`; exact arithmetic has `e = 0` and floating point has
`e = 1-(1-u)^3 ≤ 3u`. The standing assumptions are any map, any `nL`, any `ε ≥ 0` and any
number of rounds, unless a row says otherwise.

| Claim | Lean name | File | Arithmetic |
|---|---|---|---|
| **No local minima** (Theorem 1): no set of frozen cells away from the goal, at one value, has all outside neighbours strictly higher or unfrozen. No connectivity is assumed. | `no_spurious_minimum`, `Headline.no_local_minima` | Minima | exact |
| Every frozen cell other than the goal has a non-higher frozen neighbour (not itself) | `no_strict_local_min` | Minima | exact |
| **Can traject** (Corollary 1(b)): from every frozen cell, a path through frozen cells to the goal on which `Φ` never rises | `descent_reaches_goal`, `Headline.can_traject` | Minima | exact |
| **Flats are exact ties** (Corollary 1(a)): a frozen cell with no strictly lower neighbour ties exactly with all 4 neighbours, which froze no later | `flat_is_exact_tie` | Minima | exact |
| **No flat cell at the frontier**: a cell next to the unfrozen region has a neighbour lower by at least (its overshoot below `k − ε`)/3 | `frontier_descent_exact`, `Headline.frontier_not_flat` | Minima | exact |
| The same with rounding: holds whenever the overshoot is more than `12·u·k` | `frontier_descent`, `float_frontier_descent` | Minima, Float | any `e` |
| **Piecewise superharmonic** (the preprint's conjecture): where all neighbours froze no later, `avg(neighbours) ≤ Φ` | `piecewise_superharmonic_exact`; `piecewise_superharmonic` (`≤ Φ + e·k`) | Minima | exact; any `e` |
| Certificate check: if every frozen non-goal cell has a strictly lower neighbour, strict descent reaches the goal | `strict_descent_of_certificate` | Minima | any field |
| Lemma 1: sweeps are monotone; iterates go down and stay in `[0, ceiling]`; free cells are superharmonic | `sweep_mono`, `iter_succ_le`, `iter_le_ceil`, `iter_nonneg`, `avg_iter_le` | Sweep | any monotone sum (float too) |
| Light cone: after `k` sweeps, cells more than `k` steps from the frozen set are still exactly at the ceiling | `iter_eq_ceil_of_not_mem_W` | Sweep | any monotone sum |
| Lemma 2: within `d ≤ k` steps of the frozen set, the drop after `k` sweeps is at least `4^-d` | `drop_bound` | Sweep | exact |
| **Front speed**: if `D ≤ nL` and `ε < 4^-D`, after `r` rounds everything within `r·D` steps of the goal is frozen and nothing beyond `r·nL` steps is | `ball_subset_run`, `run_subset_ball`, `Headline.front_speed` | Progress | exact (upper bound: float too) |
| Theorem 2, rounds: a start `L` steps away is frozen within `⌈L/D⌉` rounds, and descent from it reaches the goal | `fvb_complete_rounds` | Progress | exact |
| Theorem 2, completeness: every cell with an obstacle-free path to the goal is frozen within `|V|` rounds | `fvb_complete`, `Headline.finds_every_path` | Progress | exact, `1 ≤ D ≤ nL`, `ε < 4^-D` |
| Termination: some round `≤ |V|` freezes nothing, and then the frozen set is exactly the goal's obstacle-free component | `exists_stall`, `stall_iff_component` | Progress | exact |
| Correct "no path" answer: at such a round, an unfrozen start has no path | `fvb_no_path` | Progress | exact |
| Theorem 3(a) in float: iterates go down | `float_monotone` | Float | float |
| Theorem 3(b) in float: exact `avg(neighbours) ≤ value + 3·u·ceiling` during a round | `float_superharmonic` | Float | float |
| Theorem 3(c) in float: a stuck cell's neighbours are all within `12·u·k` above it | `float_stuck_cell`, `Headline.float_flats_are_near_ties` | Float | float |
| Rounding model: the float sum undershoots by at most `1-(1-u)^3 ≤ 3u` | `fl4_good`, `fl4_lowerErr`, `err_le_three_u` | Float | float |

`FVB/Headline.lean` restates the main results over `ℝ` in one place.

## What the flat-area question comes down to

The preprint conjectures that one can choose `nL` and `ε` so that no flat areas are frozen.
What is now proved:

1. With exact arithmetic, the only flats are exact ties, and they never block descent
   (Corollary 1(a), Corollary 1(b), Theorem 1).
2. With exact arithmetic, a frozen cell at the edge of the frozen region is never flat.
3. With floating point, any flat has all four neighbours within `12·u·k` of it, about
   `1.3e-15·k` for doubles. At the frontier, a flat can sit only within `12·u·k` of the
   threshold `k − ε`.
4. With `ε < 4^-D`, the front advances at least `D` cells per round, so no region is left
   unsolved.

What is **not** proved, and is still open: that for some choice of `nL` and `ε`, floating
point never freezes a near-tie *inside* the frozen region. Theorem 3(c) is the sharp
statement available: such a cell's stencil is flat to `12·u·k`.

We did not find any exact tie on a grid in about 24,000 random and mirror-symmetric small maps
(exact fractions, `nL` from 1 to 4). Whether exact ties can happen on grids at all is open.

## A note for the code

`_solve_phi` loops `while not solved[sy, sx]`, so it never stops when the start has no path
to the goal. `stall_iff_component` and `fvb_no_path` justify a fix: stop and report "no path"
as soon as a round freezes no new cell.

## Not formalized, and why

- **Continuous descent.** This covers Proposition 7 (no spurious minima of the bilinear
  interpolant), Theorem 5 (gradient flow reaches the goal or a patch saddle) and Theorem 6
  (the guarded follower). They need real analysis on the plane. Theorem 5 also rests on the
  Drusvyatskiy–Ioffe–Lewis curve theorem, which is not in Mathlib.
- **Asymptotic statements.** This covers Proposition 8's `√nL·erfc⁻¹(ε)` and exact
  straight-front advance, and Proposition 1's corridor decay and float-flat depth. The
  generic part is formalized: the front moves between `D` and `nL` cells per round.
- **The topological obstruction** (Koditschek–Rimon): saddles are forced in maps with holes.
