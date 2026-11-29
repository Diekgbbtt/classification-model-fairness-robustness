---
artifact: spec
feature: output-protocol-free
created: 2026-11-28
Labels:
  - ready-for-agent
---

# Spec: Assumption-Free Output Encoding and Box Verification Protocol (`F1` - `F5`)

## Problem Statement

The MILP Engine can compile a formula into a Similarity Region and encode that Similarity Region into Gurobi input variables, guard switches, norm budgets, and closed strict-inequality rows.
However, the MILP Engine lacks the output property layer and decision protocol that determine whether every output vector stays inside the Target Box or whether a concrete Witness escapes it.

Because a wrong `verified` verdict costs `2.5` points while a `not verified` verdict costs `0` points, the decision protocol is the highest-risk component in the pipeline.
Specifically:
- It must never confuse an Incumbent (`ObjVal`) with a proven Dual Ceiling (`ObjBound`).
- It must never trust a false Gurobi Presolve `INFEASIBLE`, `INF_OR_UNBD`, or `UNBOUNDED` status caused by variable aggregation across nearly parallel rows.
- It must never claim a Witness when a candidate point sits on a closed strict boundary line or inside an outer relaxation gap (`RELAXATION_FALSE_POSITIVE`).
- It must be completely buildable and testable without waiting on the blocked network layer or making unverified assumptions about propagated neuron bounds.

## Solution

Implement the five assumption-free components (`F1` through `F5`) of the output and decision protocol layer using only the Python standard library and Gurobi:

1. **`TargetBox` (`F1`)**: A frozen data contract representing the lower and upper walls of the Target Box with construction-time finiteness, dimension, and ordering (`lb <= ub`) invariants.
2. **Candidate Input and Real-Network Witness Classifier (`F3`)**: A pure validator that runs the 5-step decision tree over any candidate input `x*` using the compiled Similarity Region and a plain Python function `forward_fn(x) -> z`.
   It classifies candidates into `OUTSIDE_REGION`, `ON_STRICT_BOUNDARY`, `RELAXATION_FALSE_POSITIVE`, or `CONFIRMED_WITNESS`.
3. **On-Demand Strict-Wall `tau` Re-solver (`F4`)**: When a candidate hits an active closed strict boundary (`ON_STRICT_BOUNDARY`), the protocol adds temporary guarded `tau` rows (`tau = 1e-5`) that adjust big-M by `+tau` to preserve sibling branch bounds, re-solves the active Box Face once with `1e-9` tolerances, and restores the model in a `finally` block.
4. **Per-Face Linear Objective Runner and Dual-Ceiling Protocol (`F2` + `F5`)**: `verify_box` attacks one Box Face at a time (`maximize z_j` against `ub_j` and `minimize z_j` against `lb_j`) across up to `2m` linear solves on the shared Gurobi model.
   It uses two-sided early stops (`BestBdStop` and `BestObjStop`), retries any `INFEASIBLE`, `INF_OR_UNBD`, or `UNBOUNDED` status once with `Presolve = 0`, certifies a Box Face only when its Dual Ceiling margin is at most `tol` (`1e-6`), exits the loop immediately on the first confirmed Witness or uncertifiable Box Face, and fails safe to `Verdict(verified=False, status="timeout")` on any unrecoverable solver status.

## User Stories

1. As a certification engineer, I want a frozen `TargetBox` contract that validates finite lower and upper walls at construction, so that malformed or inverted target bounds fail immediately before any solver call.
2. As a certification engineer, I want `TargetBox` to parse a flat sequence of `2m` numbers into `m` lower walls and `m` upper walls, so that the Task 1 specification target vector deserializes cleanly without third-party dependencies.
3. As a certification engineer, I want the output layer to attack one Box Face at a time using plain linear objectives (`maximize z_j` and `minimize z_j`), so that verification requires zero extra binary switches and zero big-M assumptions on neuron bounds.
4. As a certification engineer, I want a Box Face certified only from Gurobi's Dual Ceiling (`ObjBound`), never from its Incumbent (`ObjVal`), so that a solver gap can never produce an unsound `verified` verdict.
5. As a certification engineer, I want two-sided early stops (`BestBdStop = rhs +/- tol` and `BestObjStop = rhs +/- (tol + 1e-5)`), so that each Box Face solve terminates as soon as the Dual Ceiling crosses inside the wall or an Incumbent clearly escapes it.
6. As a certification engineer, I want any Box Face solve returning `INFEASIBLE`, `INF_OR_UNBD`, or `UNBOUNDED` to be retried once with `Presolve = 0`, so that Gurobi 12.0.3 Presolve `Aggregate` pivot amplification on narrow neurons cannot corrupt the solve.
7. As a certification engineer, I want a Box Face solve that still returns `INFEASIBLE`, `INF_OR_UNBD`, `UNBOUNDED`, or any non-optimal status without a valid Dual Ceiling after the `Presolve = 0` retry to fail safe to `Verdict(verified=False, status="timeout")`, so that the grader never sees an uncaught crash or a false `verified` claim.
8. As a certification engineer, I want each Box Face solve to receive the remaining wall-clock time from the specification's total time budget, so that the verification run respects the official time limit.
9. As a certification engineer, I want the 100-wall loop to stop immediately as soon as any single Box Face either yields a `CONFIRMED_WITNESS` or finishes/times out with a Dual Ceiling margin above `tol`, so that no time is wasted once `verified = True` becomes mathematically unreachable.
10. As a certification engineer, I want every positive-margin Incumbent `x*` checked for one-hot validity on all categorical blocks within `tol`, so that fractional or corrupted categorical assignments are rejected as `OUTSIDE_REGION`.
11. As a certification engineer, I want every positive-margin Incumbent `x*` checked against all global non-strict bound clauses, global L1 budgets, and exact Euclidean L2 budgets, so that points sitting in the `< 0.1%` outer corners of the L2 tangent polygon are classified as `OUTSIDE_REGION`.
12. As a certification engineer, I want the candidate validator to search all disjunction branch groups for at least one valid root-to-leaf Guard assignment where all active guarded non-strict clauses, L1 budgets, and exact Euclidean L2 budgets hold, so that multi-branch and nested `Or` regions are validated accurately.
13. As a certification engineer, I want the candidate validator to check whether at least one valid Guard assignment also satisfies every active strict clause (`closed_strict = True`) with a strict inequality (`x*_i < ub` and `x*_i > lb`), so that an input valid on an overlapping non-strict branch is not falsely flagged as sitting on a strict boundary.
14. As a certification engineer, I want a candidate that satisfies all non-strict rules and exact norms but sits on an active closed strict boundary (`within tol of c`) on every otherwise-valid branch to be classified as `ON_STRICT_BOUNDARY` along with the hit strict clauses, so that the on-demand `tau` re-solve is triggered automatically.
15. As a certification engineer, I want the strict-wall `tau` re-solve to add a temporary guarded constraint `x_i <= (ub - tau) + (M + tau) * (1 - y_g)` (or `x_i >= (lb + tau) - (M + tau) * (1 - y_g)`) with `tau = 1e-5`, so that the active branch wall is nudged inward by `tau` while sibling branches (`y_g = 0`) keep their exact original prefix bounds.
16. As a certification engineer, I want the strict-wall `tau` re-solve to run with tightened `1e-9` solver tolerances (`FeasibilityTol`, `IntFeasTol`, `OptimalityTol`) and to remove all temporary `tau` constraints and restore solver parameters in a `finally` block, so that Gurobi cannot swallow `tau = 1e-5` inside `1e-6` rounding slack and the model stays clean for subsequent solves.
17. As a certification engineer, I want a Box Face that certifies (`margin_bound <= tol`) after the strict-wall `tau` re-solve to be treated as safe and allow the 100-wall loop to continue, so that a spurious escape existing only on the forbidden strict boundary line does not prevent verification.
18. As a certification engineer, I want a candidate that passes all input region checks (`VALID_INTERIOR`) to be evaluated on the real network via `forward_fn(x*)`, so that witness confirmation is anchored to true network arithmetic rather than the MILP relaxation.
19. As a certification engineer, I want a `VALID_INTERIOR` candidate whose real network output `z* = forward_fn(x*)` escapes the Target Box (`max_j max(z*_j - ub_j, lb_j - z*_j) > 0.0`) to be classified as `CONFIRMED_WITNESS` and returned in `Verdict(verified=False, status="witness", witness=x*)`, so that every reported Witness is a genuine counterexample.
20. As a certification engineer, I want a `VALID_INTERIOR` candidate whose real network output `z* = forward_fn(x*)` stays inside the Target Box to be classified as `RELAXATION_FALSE_POSITIVE`, causing the unproven Box Face to terminate the loop with `Verdict(verified=False, status="timeout", witness=None)`, so that outer-envelope relaxation artifacts never masquerade as true Witnesses and never produce a false `verified`.
21. As a maintainer, I want the entire output and protocol layer to depend only on the Python standard library and Gurobi, receiving `forward_fn` as a plain callable, so that unit and contract tests run fast without importing PyTorch or Pydantic.
22. As a maintainer, I want `verify_box` to support both bare output-variable verification (when `inputs` and `confirm` are omitted) and full region-aware Witness verification (when `RegionEncoding` / `SimilarityRegion` / `forward_fn` are provided), so that the signature in the Stage 2 specification remains 100% compatible.

## Implementation Decisions

- **Domain Contracts and Types**:
  ```python
  @dataclass(frozen=True)
  class TargetBox:
      lb: tuple[float, ...]
      ub: tuple[float, ...]

      @classmethod
      def from_flat(cls, target: Sequence[float]) -> "TargetBox": ...

  class CandidateStatus(Enum):
      OUTSIDE_REGION = "outside_region"
      ON_STRICT_BOUNDARY = "on_strict_boundary"
      RELAXATION_FALSE_POSITIVE = "relaxation_false_positive"
      CONFIRMED_WITNESS = "confirmed_witness"

  @dataclass(frozen=True)
  class CandidateEvaluation:
      status: CandidateStatus
      x: tuple[float, ...]
      true_margin: float | None = None
      hit_strict_clauses: tuple[BoundClause, ...] = ()

  @dataclass(frozen=True)
  class Verdict:
      verified: bool
      worst_margin: float
      solves_run: int
      status: str  # "verified" | "witness" | "timeout"
      witness: tuple[float, ...] | None = None
  ```
- **`TargetBox` Invariants (`F1`)**:
  - `lb` and `ub` must be non-empty tuples of equal length containing only finite real numbers (`int` or `float`, excluding `bool`, `NaN`, and `inf`).
  - Every coordinate `j` must satisfy `lb[j] <= ub[j]`.
  - `TargetBox.from_flat(target)` requires a sequence of even positive length `2m` and splits `target[:m]` into `lb` and `target[m:]` into `ub`.
- **5-Step Candidate and Witness Decision Tree (`F3`) + Strict-Wall `tau` Re-solve (`F4`)**:
  ```
  Candidate x* extracted from Gurobi (xp_0.X .. xp_{n-1}.X)
  │
  ├─► STEP 1: Categorical One-Hot Check (for each block in region.categorical_blocks)
  │   ├─ Is every coordinate in the block within tol (1e-6) of 0.0 or 1.0,
  │   │  AND is the block sum within tol (1e-6) of 1.0?
  │   │  ├─ NO  ──► Classification: OUTSIDE_REGION
  │   │  │          Action: Reject candidate; wall remains unproven -> Verdict: timeout (verified=False)
  │   │  └─ YES ──► Go to Step 2
  │
  ├─► STEP 2: Global Input Rules Check (clauses and budgets with guards == ())
  │   ├─ (2a) Global non-strict BoundClauses: lb - tol <= x*_i <= ub + tol
  │   ├─ (2b) Global L1 NormBudgets: sum(|x*_i - x_orig_i|) <= eps + tol
  │   ├─ (2c) Global L2 NormBudgets (exact Euclidean distance):
  │   │       sqrt(sum((x*_i - x_orig_i)^2)) <= eps
  │   │  ├─ Fails any of (2a), (2b), (2c) ──► Classification: OUTSIDE_REGION
  │   │  │   (e.g. candidate sits in the <0.1% outer corner of the L2 polygon)
  │   │  │   Action: Reject candidate; wall remains unproven -> Verdict: timeout (verified=False)
  │   │  └─ Passes all three ──► Go to Step 3
  │
  ├─► STEP 3: Active Disjunction Branch Search (over region.branch_groups)
  │   ├─ Find all valid root-to-leaf guard assignments A where:
  │   │  - Every guarded non-strict BoundClause active under A holds within tol (1e-6)
  │   │  - Every guarded L1 NormBudget active under A holds within tol (1e-6)
  │   │  - Every guarded L2 NormBudget active under A holds in exact Euclidean distance (<= eps)
  │   │  ├─ Zero branch assignments pass ──► Classification: OUTSIDE_REGION
  │   │  │   Action: Reject candidate; wall remains unproven -> Verdict: timeout (verified=False)
  │   │  └─ At least one branch assignment passes (call the passing set A_valid) ──► Go to Step 4
  │
  ├─► STEP 4: Strict Boundary Check (clauses with closed_strict == True)
  │   ├─ Does at least one branch assignment in A_valid ALSO satisfy every active
  │   │  strict BoundClause with a strict inequality (x*_i < ub - tol and x*_i > lb + tol)?
  │   │  ├─ NO (every passing branch in A_valid sits dead on at least one closed strict wall c)
  │   │  │  ──► Classification: ON_STRICT_BOUNDARY (records the hit strict clauses)
  │   │  │      Action (triggers F4, at most once per wall):
  │   │  │      1. For each hit strict clause (e.g. x_i < c under guard y_g), add temporary row:
  │   │  │         x_i <= (c - tau) + (M + tau) * (1 - y_g)   [with tau = 1e-5]
  │   │  │      2. Set Gurobi tolerances to 1e-9 and re-solve this wall.
  │   │  │      3. Always remove the temporary row and restore tolerances in `finally`.
  │   │  │      4. If the re-solve certifies the wall, wall is SAFE (continue to next wall);
  │   │  │         if it produces a new candidate x*_tau, run Steps 1..5 on x*_tau (without re-triggering F4).
  │   │  └─ YES ──► Classification: VALID_INTERIOR
  │   │             (x* obeys 100% of the true, unrelaxed input formula)
  │   │             ──► Go to Step 5
  │
  └─► STEP 5: Real-Network Output Check (via forward_fn(x*) -> z*)
      ├─ Run the real network forward pass: z* = forward_fn(x*)
      ├─ Compute true box escape across all 50 coordinates:
      │  true_margin = max over j in 0..49 of max(z*_j - ub_j, lb_j - z*_j)
      ├─ Is true_margin > 0.0?
      │  ├─ YES ──► Final Classification: CONFIRMED_WITNESS (x*, true_margin)
      │  │          Action: Stop 100-wall loop immediately -> return Verdict(verified=False, status="witness", witness=x*)
      │  └─ NO  ──► Final Classification: RELAXATION_FALSE_POSITIVE (x*, true_margin)
      │             (x* is a valid input, but the real network output z* stays inside TargetBox;
      │              the MILP escape came from the outer envelope relaxation gap.
      │              Because the wall's MILP Dual Ceiling ObjBound is still positive, the wall cannot be certified.)
      │             Action: Stop 100-wall loop immediately -> return Verdict(verified=False, status="timeout", witness=None)
  ```
  - `evaluate_candidate(x, region, target_box, forward_fn=None, tol=1e-6) -> CandidateEvaluation`:
    1. **Step 1 (Categorical One-Hot Check)**: For each block in `region.categorical_blocks`, every value `x[i]` must lie within `tol` of `0.0` or `1.0` and the sum over the block must lie within `tol` of `1.0`. Otherwise return `OUTSIDE_REGION`.
    2. **Step 2 (Global Non-Strict Bounds and Norm Budgets)**: Every global non-strict `BoundClause` (`guards == ()`) must hold within `tol`; every global L1 `NormBudget` (`p == 1.0`) must satisfy `sum(|x[i] - x_orig[i]|) <= epsilon + tol`; every global L2 `NormBudget` (`p == 2.0`) must satisfy exact Euclidean norm `sqrt(sum((x[i] - x_orig[i])^2)) <= epsilon`. Otherwise return `OUTSIDE_REGION`.
    3. **Step 3 (Active Disjunction Branch Search)**: Search over valid root-to-leaf Guard assignments of `region.branch_groups` (where a top-level group picks exactly one guard, and a child group picks one guard iff its `parent` guard is active). Collect the set `A_valid` of assignments under which all active guarded non-strict `BoundClause`s hold within `tol`, all active guarded L1 `NormBudget`s hold within `tol`, and all active guarded L2 `NormBudget`s hold in exact Euclidean norm (`<= epsilon`). If `A_valid` is empty, return `OUTSIDE_REGION`.
    4. **Step 4 (Strict Boundary Check)**: A strict clause (`closed_strict == True`) holds strictly at `x` iff `x[i] < ub - tol` (when `ub` is present) and `x[i] > lb + tol` (when `lb` is present). If no assignment in `A_valid` satisfies all of its active strict clauses strictly, collect the violated strict clauses from the best matching assignment in `A_valid` and return `ON_STRICT_BOUNDARY` with `hit_strict_clauses`. Otherwise the input is `VALID_INTERIOR` and proceeds to Step 5.
    5. **Step 5 (Real-Network Output Check)**: If `forward_fn` is `None`, treat the interior point as a confirmed witness (`CONFIRMED_WITNESS`). Otherwise compute `z = forward_fn(x)` (validating `len(z) == len(target_box.lb)`) and `true_margin = max_j max(z[j] - target_box.ub[j], target_box.lb[j] - z[j])`. If `true_margin > 0.0`, return `CONFIRMED_WITNESS` with `true_margin`; otherwise return `RELAXATION_FALSE_POSITIVE` with `true_margin`.
- **On-Demand Strict-Wall `tau` Re-solve (`F4`)**:
  - Constants: `STRICT_MARGIN_TAU = 1e-5`, `TIGHT_SOLVER_TOL = 1e-9`.
  - When a Box Face solve produces an Incumbent classified as `ON_STRICT_BOUNDARY`, for each hit strict clause `c` in `hit_strict_clauses`:
    - Recompute each prefix big-M term `M_j` along `c.guards` using `region.scope_bounds(c.guards[:j])` and increase `M_j` by `+tau` (`M_j_tau = max(0.0, pref_ub - (c.ub - tau))` for upper strict, or `max(0.0, (c.lb + tau) - pref_lb)` for lower strict).
    - Add a temporary linear constraint `xp[i] <= (c.ub - tau) + sum_j M_j_tau * (1 - guards[g_j])` (or `>= (c.lb + tau) - sum_j M_j_tau * (1 - guards[g_j])`).
    - Temporarily set `FeasibilityTol`, `IntFeasTol`, and `OptimalityTol` to `1e-9`, disable `BestBdStop` / `BestObjStop` if needed or keep the face target stops, and re-optimize the current Box Face once (applying the same `Presolve = 0` retry guard if status is `3`, `4`, or `5`).
    - Always remove the temporary constraints and restore the original tolerance parameters in a `finally` block.
- **Per-Face Box Verification Protocol (`F2` + `F5`)**:
  - Entry signature:
    `verify_box(model, outputs, lb, ub, time_limit=None, tol=1e-6, *, inputs=None, confirm=None, region=None, region_encoding=None, forward_fn=None) -> Verdict`
  - Accepts `lb, ub` as sequences of floats (or via a `TargetBox` constructed internally via `TargetBox(tuple(lb), tuple(ub))`).
  - Iterates over `j in range(len(outputs))` and `sense, rhs` in `((GRB.MAXIMIZE, ub[j]), (GRB.MINIMIZE, lb[j]))`.
  - Before each solve, computes remaining time from `time_limit` (if provided). If remaining time is `<= 0.0`, exits immediately with `Verdict(verified=False, worst_margin=worst, solves_run=solved, status="timeout", witness=None)`.
  - Sets `BestBdStop = rhs + tol` and `BestObjStop = rhs + tol + 1e-5` for `MAXIMIZE` (and `rhs - tol`, `rhs - tol - 1e-5` for `MINIMIZE`).
  - **Presolve Retry Guard**: If `model.Status` is in `(GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED)`, sets `model.Params.Presolve = 0`, re-runs `model.optimize()`, and restores `model.Params.Presolve = -1` in `finally` (incrementing `solves_run`).
  - **Crash-Free Status Check**: If after the optional retry `model.Status` is not in `(GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT)` or `model.ObjBound` is not finite, returns `Verdict(verified=False, worst_margin=worst, solves_run=solved, status="timeout", witness=None)` immediately.
  - **Dual Ceiling Check**: Computes `margin_bound = bound - rhs` (for `MAXIMIZE`) or `rhs - bound` (for `MINIMIZE`). If `margin_bound <= tol`, updates `worst = max(worst, margin_bound)` and moves to the next Box Face.
  - **Candidate Witness and Strict Re-solve Check**: When `margin_bound > tol`, checks if an Incumbent exists (`model.SolCount > 0` with `margin_inc > tol`).
    - If `region` and `region_encoding` are provided, runs `evaluate_candidate` on `x* = tuple(float(v.X) for v in region_encoding.xp)`.
    - If `ON_STRICT_BOUNDARY`, runs the `F4` strict-wall `tau` re-solve once on this Box Face. If the re-solved Dual Ceiling satisfies `margin_bound_tau <= tol`, the Box Face is certified (`worst = max(worst, margin_bound_tau)`) and the loop continues to the next Box Face!
    - If a candidate is `CONFIRMED_WITNESS` (either via `evaluate_candidate` or via the `confirm(x*)` callback / bare `inputs` extraction), stops immediately and returns `Verdict(verified=False, worst_margin=max(worst, margin_inc), solves_run=solved, status="witness", witness=x*)`.
    - Otherwise (timeout without an incumbent, `OUTSIDE_REGION`, or `RELAXATION_FALSE_POSITIVE`), stops immediately and returns `Verdict(verified=False, worst_margin=max(worst, margin_bound), solves_run=solved, status="timeout", witness=None)`.

## Testing Decisions

- **What makes a good test**:
  - Tests assert only on observable contracts at the public seams: `TargetBox` invariants, `CandidateEvaluation` classifications (`OUTSIDE_REGION`, `ON_STRICT_BOUNDARY`, `RELAXATION_FALSE_POSITIVE`, `CONFIRMED_WITNESS`), and `Verdict` outcomes (`verified`, `worst_margin`, `solves_run`, `status`, `witness`).
  - No test inspects internal helper state or temporary constraint names after `verify_box` returns.
- **Proposed Seams to Test**:
  - **Primary Seam (`verify_box` + `encode_region` + `compile_region`)**:
    Test the full free stack together by compiling real and synthetic formulas with `compile_region`, encoding them into a live Gurobi model with `encode_region`, linking output variables `zp` to `xp` via linear test rows, and calling `verify_box`.
    This single integration seam covers:
    1. Certified containment across all Box Faces (`status == "verified"`, `verified == True`).
    2. Early exit on a genuine interior counterexample (`status == "witness"`, `verified == False`, concrete `witness` returned).
    3. On-demand strict-wall `tau` re-solve (`ON_STRICT_BOUNDARY`): both the case where a boundary-only violation disappears after the `tau` nudge (so the Box Face certifies!) and the case where an interior point `c - tau` still escapes (yielding a strict interior `Witness`) while leaving sibling `Or` branches untouched.
    4. Outer relaxation gap handling: an L2 polygon corner point (`OUTSIDE_REGION`) and a real-network `RELAXATION_FALSE_POSITIVE` (where MILP `zp` escapes the box but `forward_fn(x*)` stays inside the box), verifying that both fail safe to `Verdict(verified=False, status="timeout", witness=None)`.
    5. Presolve retry guard and crash-free fail-safe: verifying that `INFEASIBLE` / `INF_OR_UNBD` / `UNBOUNDED` triggers a `Presolve = 0` retry and never crashes or falsely certifies.
  - **Secondary Data Seam (`TargetBox` and `evaluate_candidate`)**:
    Direct unit tests for `TargetBox` construction invariants (`NaN`, `inf`, `lb > ub`, odd-length flat list) and the 5-step decision tree in `evaluate_candidate`.
- **Prior Art**:
  - `tests/test_similarity_region.py` and `tests/integration/test_similarity_region_contracts.py`.

## Out of Scope

- Encoding neural network layers (`Linear`, `ReLU`, `GELU`, `BatchNorm1d`, `ResidualBlock`) into Gurobi (`encode_network` - Blocked `B5`).
- Propagating neuron bounds `[z_lb, z_ub]` or pre-skipping Box Faces via propagated bounds (`B2`, `B3`).
- Single-MILP 100-switch encoding (`wup_j, wdn_j` - retired per ADR-0002).
- Task 2, Task 3, and Task 4 verification pipelines.

## Further Notes

### Phase 3 & 4 Root Cause: Why Presolve `Aggregate` Breaks and Why `Presolve = 0` Fixes It

- **Reproduction and 21-Row Minimal Repro**:
  - On `task1_1` with 16 hull slopes per GELU neuron (`par8_b400_h16`), maximizing Face 0 (`out[0]`) fails in `0.02s` during Presolve Pass 1 (`0` nodes, `0` simplex iterations) with `Status = 4 (INF_OR_UNBD)`.
  - Setting `DualReductions = 0` reveals Presolve's internal claim is `Status = 3 (INFEASIBLE)`.
  - Bisection across all `6,850` constraints isolates a 21-row minimal reproduction centered on Layer 2 GELU neuron `g185` (pre-activation `a135`):
    - Default (`Presolve = -1, Aggregate = 1`): `Status = 3 (INFEASIBLE)`
    - `DualReductions = 0`: `Status = 3 (INFEASIBLE)`
    - `Aggregate = 0` (disables presolve variable substitution only): `Status = 2 (OPTIMAL), SolCount = 1`
    - `NumericFocus = 2`: `Status = 2 (OPTIMAL), SolCount = 1`
    - `Presolve = 0`: `Status = 2 (OPTIMAL), SolCount = 1`
- **Algebraic Root Cause in Presolve `Aggregate`**:
  1. **Narrow neuron strip**: After Layer 1 bound propagation, pre-activation `a135` is trapped in `[-0.58719338, -0.58624096]`, a width of only `0.000952`.
  2. **Nearly flat curve, nearly identical hull lines**: Over that `0.000952`-wide strip, the GELU slope changes by only `0.000529`.
     Placing 17 pairs of parallel hull lines (`g185_h0lo/hi` .. `g185_h16lo/hi`) across that tiny strip creates two numerical conditions:
     - Each parallel floor/ceiling pair (`g185_h8lo` and `g185_h8hi`) is separated vertically by only `7.36e-8`:
       `g185_h8lo: -0.08180486421 * a135 + g185_z >= -0.115550366836`
       `g185_h8hi: -0.08180486421 * a135 + g185_z <= -0.115550293208`
     - Neighboring hull lines `h8` and `h9` have slopes that differ by only `3.53e-5` (`-0.081804864` vs `-0.081840131`).
  3. **Pivot error amplification during variable aggregation**:
     - Because the `7.36e-8` gap between `h8lo` and `h8hi` is smaller than Gurobi's `1e-6` feasibility tolerance (`FeasibilityTol`), Presolve's `Aggregate` pass merges the sandwich into an equality `g185_z = 0.08180486421 * a135 - 0.11555033` and substitutes `g185_z` out of neighboring rows (`h9lo/hi` and the Layer 3 affine equations `eq_a204..211`).
     - Substituting `g185_z` into `h9lo` cancels the `1.0 * g185_z` term and leaves a residual row on `a135` with a tiny coefficient `3.53e-5`.
     - Dividing that row by the tiny pivot `3.53e-5` amplifies the `7.36e-8` substitution rounding error by `1 / 3.53e-5 = 28,355x`, shifting `a135`'s implied bound by `~0.0021`, which exceeds `a135`'s entire `0.000952` width.
     - Presolve sees `a135.LB > a135.UB` and falsely reports `INFEASIBLE` (status 3) or `INF_OR_UNBD` (status 4).
  4. **Falsifiable verification probe**:
     - Removing only the 34 hull rows `g185_h*` of that single narrow neuron from the full 6,850-row model causes the entire 6,850-row model to solve to `Status = 2 (OPTIMAL)` (`ObjVal = ObjBound = 0.08437621`) with default Presolve on.
  5. **Why `Presolve = 0` fixes it**:
     - With `Presolve = 0`, Gurobi skips algebraic variable substitution (`Aggregate`) and sends the original rows directly to the simplex solver, where every row keeps its well-scaled `1.0 * g185_z` coefficient and no division by `3.53e-5` ever occurs.

### References

- Related ADRs:
  - `docs/adr/0001-outer-input-region-and-on-demand-strict-margin.md`
  - `docs/adr/0002-per-face-box-protocol-and-presolve-retry.md`
- Dependency map: `reference/output-layer-map.md`.
- Domain glossary: `CONTEXT.md`.
