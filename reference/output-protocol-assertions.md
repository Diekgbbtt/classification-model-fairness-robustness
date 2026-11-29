# Assertions - work-item "Assumption-Free Output Encoding and Box Verification Protocol (F1-F5)"

**Source:** `.scratch/output-protocol-free/SPEC.md`, `reference/output-layer-map.md`, `docs/adr/0001-outer-input-region-and-on-demand-strict-margin.md`, `docs/adr/0002-per-face-box-protocol-and-presolve-retry.md`
**Seams under assertion:**
- **Seam 1 (`TargetBox` in `project_code/encoder/output/protocol.py`)**: `TargetBox(lb, ub)` and `TargetBox.from_flat(target)` construction invariants (`F1`).
- **Seam 2 (`evaluate_candidate` in `project_code/encoder/output/protocol.py`)**: `evaluate_candidate(x, region, target_box, forward_fn=None, tol=1e-6) -> CandidateEvaluation(status, x, true_margin, hit_strict_clauses)` 5-step candidate and witness decision tree (`F3`).
- **Seam 3 (`verify_box` in `project_code/encoder/output/protocol.py` + `encode_region` + `encode_network`)**: `verify_box(model, outputs, lb, ub, time_limit=None, tol=1e-6, *, inputs=None, confirm=None, region=None, region_encoding=None, forward_fn=None) -> Verdict(verified, worst_margin, solves_run, status, witness)` covering per-face linear optimization (`F5`), dual-ceiling certification and `Presolve = 0` retry (`F2`), and on-demand strict-wall `tau` re-solve (`F4`).

---

## Contract predicates (integration)

### C1
- **id**: `C1`
- **seam**: `parse_testcase` (`task_parsing.py`) -> `TargetBox.from_flat` / `TargetBox` (`protocol.py`)
- **delivery semantic**: `success`
- **input**: The 100-float flat target vector from `test_cases/task1/task1_0.toml` (`50` lower walls followed by `50` upper walls), a 1D NumPy `float32`/`float64` array of length `4`, and a degenerate zero-width interval `TargetBox(lb=(0.25, -1.0), ub=(0.25, -1.0))`.
- **observable**: Returns frozen `TargetBox` with `len(lb) == 50`, `len(ub) == 50`, `lb == tuple(float(v) for v in spec.input.target[:50])`, `ub == tuple(float(v) for v in spec.input.target[50:])`, all elements normalized to `float`, and `lb[j] <= ub[j]` holding on every coordinate including zero-width `lb[j] == ub[j]`.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c1_target_box_success_flat_deserialization_and_degenerate_walls`

### C2
- **id**: `C2`
- **seam**: `TargetBox` / `evaluate_candidate` / `verify_box` (`protocol.py`)
- **delivery semantic**: `malformed`
- **input**: Construction and call probes with empty `lb=()`, odd-length flat sequence `(0.0, 1.0, 2.0)`, mismatched lengths `len(lb) != len(ub)`, non-finite values (`nan`, `inf`, `-inf`), `bool` / `np.bool_` bounds (`True`, `False`), non-tuple `lb=[0.0]`, inverted walls `lb=(1.000001,), ub=(1.0,)`, `verify_box` with `len(outputs) != len(lb)`, `evaluate_candidate` with `len(x) != region.n`, and `evaluate_candidate` with `len(forward_fn(x)) != len(target_box.lb)`.
- **observable**: Every malformed call raises `ValueError` or `TypeError` immediately before any Gurobi solve is trusted or any `Verdict` is emitted.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c2_malformed_target_box_candidate_and_verify_box_dimensions`

### C3
- **id**: `C3`
- **seam**: `compile_region` (`compiler.py`) -> `SimilarityRegion` (`region.py`) -> `evaluate_candidate` (`protocol.py`, Steps 1 & 2)
- **delivery semantic**: `malformed`
- **input**: Four out-of-region candidates tested against `evaluate_candidate`: (a) `task1_14.toml` with fractional free categorical block `x[5]=0.5, x[6]=0.5` and with non-unit block sum `x[5]=0.0, x[6]=0.0` (Step 1), (b) `task1_0.toml` with `x[0] = x_orig[0] + 0.4505 + 2e-6` exceeding global non-strict `BoundClause` beyond `tol` (Step 2a), (c) `task1_11.toml` with `|x[1] - x_orig[1]| + |x[2] - x_orig[2]| = 0.5342 + 2e-6` exceeding global `L1` `NormBudget` beyond `tol` (Step 2b), and (d) `2D` `L2` region `||x[0:2] - x_orig[0:2]||_2 <= 1.0` at `(0.7073, 0.7073)` sitting inside the 64-segment MILP tangent polygon but at exact Euclidean norm `1.000273 > 1.0` (Step 2c).
- **observable**: All four candidates return `CandidateEvaluation(status=CandidateStatus.OUTSIDE_REGION, x=..., true_margin=None, hit_strict_clauses=())` without invoking `forward_fn`.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c3_steps_1_and_2_reject_categorical_global_bound_l1_and_l2_polygon_corners`

### C4
- **id**: `C4`
- **seam**: `SimilarityRegion` (`region.py`) -> `evaluate_candidate` (`protocol.py`, Step 3)
- **delivery semantic**: `ordering`
- **input**: A 2-level nested disjunction region with parent group `DisjunctionBranches(guards=(1, 2), parent=None)` and child group `DisjunctionBranches(guards=(3, 4), parent=1)` carrying guarded non-strict `BoundClause`s, a guarded `L1` `NormBudget` on `(1, 3)`, and a guarded `L2` `NormBudget` on `(1, 4)`, constructed in both canonical topological order `(parent_group, child_group)` and non-topological child-first order `(child_group, parent_group)`.
- **observable**: Both group orderings produce identical `CandidateStatus` classifications across all probe points: a point satisfying parent `1` but violating both child branches `(1, 3)` and `(1, 4)` is rejected as `OUTSIDE_REGION` under both orderings, while a point satisfying `(1, 3)` or sibling parent `(2,)` is accepted under both orderings.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c4_step_3_nested_disjunction_and_non_topological_branch_group_order`

### C5
- **id**: `C5`
- **seam**: `SimilarityRegion` (`region.py`) -> `evaluate_candidate` (`protocol.py`, Step 4)
- **delivery semantic**: `empty-valid`
- **input**: Two boundary candidates at Step 4: (a) on `task1_4.toml` (`Branch 1: x[0] < 1.0187`, `Branch 2: x[0] >= 1.0187`), candidate `x` with `x[0] = 1.0187` and all Branch 2 bounds satisfied (so Branch 2 is in `A_valid` with `0` hit strict clauses, an empty-valid hit set), and (b) on a 2-branch region where Branch 1 has strict `x[0] < 0.5` (`guards=(1,)`) and Branch 2 has strict `x[1] < 1.0` (`guards=(2,)`), corner candidate `x* = (0.5, 1.0)` which is valid in closed bounds on both branches (`A_valid = {{1}, {2}}`) and hits `c_1` on Branch 1 and `c_2` on Branch 2.
- **observable**: Probe (a) treats the empty strict-hit tuple on Branch 2 as `VALID_INTERIOR` and proceeds to Step 5 (`hit_strict_clauses == ()`); probe (b) returns `CandidateStatus.ON_STRICT_BOUNDARY` with `hit_strict_clauses == (c_1, c_2)` containing the deterministic union of hit strict clauses across all passing branches in `A_valid`.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c5_step_4_overlapping_non_strict_branch_and_multi_branch_strict_hit_union`

### C6
- **id**: `C6`
- **seam**: `evaluate_candidate` (`protocol.py`, Step 5) -> `verify_box` (`protocol.py`)
- **delivery semantic**: `degradation`
- **input**: A `VALID_INTERIOR` candidate `x*` evaluated with (a) `forward_fn` returning a vector inside `TargetBox` (`true_margin = -0.05 <= 0.0`), (b) `forward_fn` returning a vector on the exact `TargetBox` boundary (`true_margin = 0.0 <= 0.0`), and (c) `forward_fn` returning a vector escaping coordinate `j=0` by `+0.125` (`true_margin = 0.125 > 0.0`).
- **observable**: Cases (a) and (b) classify as `CandidateStatus.RELAXATION_FALSE_POSITIVE` and cause `verify_box` to degrade safely to `Verdict(verified=False, status="timeout", witness=None)` on that unproven wall; case (c) classifies as `CandidateStatus.CONFIRMED_WITNESS` with `true_margin == 0.125` and causes `verify_box` to exit immediately with `Verdict(verified=False, status="witness", witness=x*)`.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c6_step_5_relaxation_false_positive_degradation_vs_confirmed_witness`

### C7
- **id**: `C7`
- **seam**: `encode_region` (`encoder.py`) -> `verify_box` (`protocol.py`, `F4` & `F2` cleanup)
- **delivery semantic**: `duplicate-idempotent`
- **input**: A live Gurobi model for a region with a strict boundary (`closed_strict=True`) where `verify_box` triggers the `F4` temporary `tau` row injection and `1e-9` tolerance tightening, followed by a second identical `verify_box` call on the same mutated `gp.Model` instance, plus a caller constraint added without an explicit `model.update()`.
- **observable**: Both calls return identical `Verdict` values (`verified`, `status`, `solves_run`, `worst_margin`, `witness`); after each call, `model.NumConstrs`, `model.NumVars`, `model.Params.FeasibilityTol`, `model.Params.IntFeasTol`, `model.Params.OptimalityTol`, `model.Params.Presolve`, `model.Params.BestBdStop`, and `model.Params.BestObjStop` match their exact pre-call values with `0` leaked `_tau` constraints; and a pending caller row survives the internal `reset()` and still constrains the model (proved by a follow-up maximize).
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c7_duplicate_idempotent_verify_box_restores_gurobi_model_and_params`

### C8
- **id**: `C8`
- **seam**: `gp.Model` (`gurobipy`) -> `verify_box` (`protocol.py`, `F2` Dual-Ceiling Rule & `F4` `tau` Incumbent Rule)
- **delivery semantic**: `degradation`
- **input**: Two solver-gap scenarios: (a) a wall solve that stops with `ObjVal` inside the box (`margin_inc = -0.1 <= tol`) while the Dual Ceiling `ObjBound` sits outside the box (`margin_bound = +0.5 > tol`), and (b) an `F4` `tau` re-solve that stops with `margin_bound_tau = +0.4 > tol` and an incumbent whose MILP objective on that wall is inside the box (`margin_inc = -0.05 <= tol`) while `forward_fn is None`.
- **observable**: Both scenarios refuse to certify from `ObjVal` and refuse to emit a witness from a non-escaping wall incumbent, returning `Verdict(verified=False, status="timeout", witness=None)`.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c8_dual_ceiling_soundness_and_tau_resolve_non_escaping_incumbent_guard`

### C9
- **id**: `C9`
- **seam**: `gp.Model` (`gurobipy 12.0.3`) -> `_optimize_with_presolve_retry` -> `verify_box` (`protocol.py`, `F2`)
- **delivery semantic**: `degradation`
- **input**: Three models: (a) the 11-row narrow-strip GELU hull sandwich from `task1_1.toml` (`g185` / `a135`) where Gurobi 12.0.3 default Presolve `Aggregate` falsely returns `GRB.INFEASIBLE (3)`, (b) a genuinely contradictory model (`x >= 0.8` and `x <= 0.2`), and (c) an unbounded model (`x in (-inf, inf)`).
- **observable**: Model (a) retries with `model.reset()` and `Presolve = 0`, recovers `GRB.OPTIMAL (2)` on both faces (`solves_run == 4`), and returns `Verdict(verified=True, status="verified")`; models (b) and (c) retry once with `Presolve = 0` (`solves_run == 2`) and degrade without crashing to `Verdict(verified=False, status="timeout", witness=None)`.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c9_presolve_retry_recovery_and_infeasible_unbounded_fail_safe`

### C10
- **id**: `C10`
- **seam**: `compile_region` (`compiler.py`) -> `SimilarityRegion` (`region.py`) -> `encode_region` (`encoder.py`)
- **delivery semantic**: `malformed`
- **input**: Four regions whose feasible set excludes `x_orig`: (a) contradictory global bounds `(x[0] <= 0.0) ∧ (x[0] >= 1.0)` with `x_orig = 0.5`, (b) `x_orig` not one-hot on categorical block `(0, 1)`, and (c) a two-branch disjunction whose branches are `x[0] in [0, 0.2]` and `x[0] in [0.8, 1.0]` while `x_orig[0] = 0.5`.
- **observable**: `encode_region` raises `ValueError` before any solve for (a) `x_orig violates global bound clause`, (b) `x_orig is not one-hot`, and (c) `x_orig does not satisfy any branch of the compiled region`. A valid region still encodes with `xp[0].LB = -0.25` and `xp[0].UB = 0.25`.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c10_encode_region_rejects_a_region_that_excludes_x_orig`

### C11
- **id**: `C11`
- **seam**: `SimilarityRegion` (`region.py`) -> `verify_box` (`protocol.py`, Step 4 without `F4`)
- **delivery semantic**: `degradation`
- **input**: A region with a strict upper wall `x[0] < 0.5` and a linear output `z = xp[0]`, verified with `region` supplied but `region_encoding=None`, against `TargetBox(lb=(-1.0,), ub=(0.25,))`.
- **observable**: The closed outer wrapper lets `z` reach `0.5`, so the wall is not certified. With no guard switches the protocol cannot nudge the strict wall, so it returns `Verdict(verified=False, status="timeout", witness=None)` after exactly `1` solve, instead of certifying or emitting a witness.
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c11_strict_boundary_without_region_encoding_degrades_to_timeout`

### C12
- **id**: `C12`
- **seam**: `verify_box` (`protocol.py`, `F5` time budget)
- **delivery semantic**: `success`
- **input**: A one-coordinate region, a linear output `z = xp[0]`, `TargetBox(lb=(-2.0,), ub=(2.0,))`, and `time_limit=None` on a model whose `Params.TimeLimit` was set to `7.5` beforehand.
- **observable**: The verdict is `verified=True` with `status="verified"` and `solves_run == 2`, and `model.Params.TimeLimit` still equals `7.5` afterwards. `None` means "no wall-clock budget", not "zero budget".
- **yields**: `tests/integration/test_output_protocol_contracts.py::test_c12_none_time_limit_leaves_solver_budget_untouched`

---

## Walkthrough predicates (end-to-end)

### E1
- **id**: `E1`
- **grounds**: Subset 1 - Level 1 & 2 flat continuous `L_inf` refinement and pinned categoricals with all 100 Box Faces certified via Dual Ceiling (`SPEC.md` User Stories 1-5, `test_cases/task1/task1_0.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_0.toml")` -> `compile_region` -> `encode_region` -> `encode_network` -> `verify_box`.
- **input**: `test_cases/task1/task1_0.toml` (`n=14`, `continuous_features=[0..4]`, `categorical_features=[[5,6],[7,8],[9,10],[11,12,13]]`, `L_inf <= 0.4505`, `network="relu_50"`, `reference_verified=True`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch weights `networks/task1_c_network_relu_50.pth`.
- **path**: `compile_region` fuses continuous bounds to `x_orig +- 0.4505` and pins all 4 categorical blocks -> `encode_region` creates `14` continuous `xp` variables and `0` binary region variables -> `encode_network` propagates dual bounds and encodes the 50-neuron ReLU network into `50` output variables -> `verify_box` runs `100` linear face solves (`MAXIMIZE`/`MINIMIZE` on `outputs[0..49]`), certifying every face from `ObjBound` (`margin_bound <= 1e-6`).
- **terminal**: `verdict.verified is True`, `verdict.status == "verified"`, `verdict.solves_run == 100`, `verdict.worst_margin <= 1e-6`, `verdict.witness is None`.
- **observed**: Live Gurobi solves across all 100 Box Faces terminate with `ObjBound` inside `TargetBox`; `task1(spec)` returns `True` matching `spec.general_info.verified is True`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e1_subset1_flat_linf_relu50_all_100_faces_certified_task1_0`

### E2
- **id**: `E2`
- **grounds**: Subset 2 - Level 1 & 2 flat continuous `L_inf` with 2-layer ReLU network early-exiting on a confirmed interior witness (`SPEC.md` User Stories 9, 18, 19, `test_cases/task1/task1_7.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_7.toml")` -> `compile_region` -> `encode_region` -> `encode_network` -> `verify_box`.
- **input**: `test_cases/task1/task1_7.toml` (`n=14`, `L_inf <= 0.0886`, `network="relu_50_50"`, `reference_verified=False`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch weights `networks/task1_c_network_relu_50_50.pth`.
- **path**: `compile_region` -> `encode_region` -> `encode_network` encodes the 2-layer ReLU network -> `verify_box` attacks Box Faces in order until the first violated wall returns an incumbent with `margin_inc > 1e-6` -> `evaluate_candidate` runs Step 1 (categorical one-hot pass) -> Step 2 (global `L_inf` bounds pass) -> Step 3 (no disjunctions) -> Step 4 (`VALID_INTERIOR`) -> Step 5 (`forward_fn(x*)` escapes `TargetBox` with `true_margin > 0.0`, returning `CONFIRMED_WITNESS`) -> `verify_box` exits the 100-wall loop early.
- **terminal**: `verdict.verified is False`, `verdict.status == "witness"`, `1 <= verdict.solves_run < 100`, `verdict.worst_margin > 1e-6`, `verdict.witness is not None` with `len(verdict.witness) == 14`.
- **observed**: `evaluate_candidate(verdict.witness, region, box, forward_fn)` returns `CandidateStatus.CONFIRMED_WITNESS` with `true_margin > 1e-6`, and `formula_holds` confirms `verdict.witness` satisfies the specification formula strictly.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e2_subset2_flat_linf_relu50_50_early_exit_confirmed_witness_task1_7`

### E3
- **id**: `E3`
- **grounds**: Subset 3 - Level 3 free categorical one-hot blocks with GELU network certifying all 100 Box Faces (`SPEC.md` User Stories 4, 10, `test_cases/task1/task1_14.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_14.toml")` -> `compile_region` -> `encode_region` -> `encode_network` -> `verify_box`.
- **input**: `test_cases/task1/task1_14.toml` (`n=14`, free categorical blocks `(5, 6)` and `(9, 10)`, `network="gelu_50"`, `reference_verified=True`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch weights `networks/task1_c_network_gelu_50.pth`.
- **path**: `compile_region` leaves blocks `(5, 6)` and `(9, 10)` unpinned -> `encode_region` creates `4` binary categorical variables with `grp_cat1_sum1` and `grp_cat2_sum1` equality rows -> `encode_network` encodes the 50-neuron GELU layer with 75 curvature-allocated pieces and 18 hull rows per neuron -> `verify_box` certifies all 100 Box Faces via `ObjBound`.
- **terminal**: `region.free_categorical_blocks() == ((5, 6), (9, 10))`, `verdict.verified is True`, `verdict.status == "verified"`, `verdict.solves_run == 100`, `verdict.worst_margin <= 1e-6`, `verdict.witness is None`.
- **observed**: Every Box Face Dual Ceiling sits inside `TargetBox` across all 4 one-hot combinations of blocks `(5, 6)` and `(9, 10)`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e3_subset3_free_categoricals_gelu50_all_faces_certified_task1_14`

### E4
- **id**: `E4`
- **grounds**: Subset 4 - Level 3 free categorical block where a fractional categorical candidate triggers Step 1 `OUTSIDE_REGION` and fails safe (`SPEC.md` User Story 10, Decision Tree Step 1, `test_cases/task1/task1_14.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_14.toml")` -> `compile_region` -> `encode_region` (with categorical variables relaxed to continuous `[0, 1]` and an output row rewarding `xp_5 = 0.5, xp_6 = 0.5`) -> `verify_box`.
- **input**: `test_cases/task1/task1_14.toml` region where `xp_5, xp_6` are relaxed to continuous `[0, 1]` and output `z_0` is maximized at `xp_5 = 0.5, xp_6 = 0.5` past `ub_0 = 0.8`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: Gurobi solves Face 0 (`MAXIMIZE z_0`) and returns incumbent `xp_5 = 0.5, xp_6 = 0.5` with `ObjVal = 1.0 > 0.8` -> `verify_box` passes `cand_x` to `evaluate_candidate` -> Step 1 detects `min(|0.5|, |0.5 - 1.0|) = 0.5 > 1e-6` on block `(5, 6)` and returns `CandidateStatus.OUTSIDE_REGION` -> `verify_box` rejects the candidate and terminates immediately with `status="timeout"`.
- **terminal**: `verdict.verified is False`, `verdict.status == "timeout"`, `verdict.solves_run == 1`, `verdict.witness is None`.
- **observed**: Direct call to `evaluate_candidate` on the extracted Gurobi solution confirms `status == CandidateStatus.OUTSIDE_REGION` at Step 1.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e4_subset4_step1_fractional_categorical_candidate_rejected_task1_14`

### E5
- **id**: `E5`
- **grounds**: Subset 5 - Level 6 `L1` norm budget epigraph encoding with GELU network finding an early-exit confirmed interior witness (`SPEC.md` User Stories 11, 18, 19, `test_cases/task1/task1_11.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_11.toml")` -> `compile_region` -> `encode_region` -> `encode_network` -> `verify_box`.
- **input**: `test_cases/task1/task1_11.toml` (`n=14`, `||x[1:3] - x_orig[1:3]||_1 <= 0.5342`, `network="gelu_50"`, `reference_verified=False`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch weights `networks/task1_l_network_gelu_50.pth`.
- **path**: `compile_region` emits `NormBudget(indices=(1, 2), epsilon=0.5342, p=1.0, guards=())` -> `encode_region` adds epigraph variables `t_1_1, t_1_2` and budget row `l1_k1_le_0.5342` -> `encode_network` encodes the GELU network -> `verify_box` finds an escaping incumbent on Face 0 (`solves_run == 1`) -> `evaluate_candidate` verifies Step 1 (one-hot), Step 2b (`|x*_1 - x0_1| + |x*_2 - x0_2| <= 0.5342 + 1e-6`), Step 4 (`VALID_INTERIOR`), and Step 5 (`CONFIRMED_WITNESS` on the real GELU network).
- **terminal**: `verdict.verified is False`, `verdict.status == "witness"`, `verdict.solves_run == 1`, `verdict.witness is not None`, `sum(abs(verdict.witness[i] - region.x_orig[i]) for i in (1, 2)) <= 0.5342 + 1e-6`.
- **observed**: Real PyTorch network evaluation at `verdict.witness` escapes `TargetBox` with `true_margin > 1e-2`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e5_subset5_l1_norm_budget_gelu50_confirmed_witness_task1_11`

### E6
- **id**: `E6`
- **grounds**: Subset 6 - Level 6 `L2` Euclidean norm budget where a candidate in the `< 0.1%` outer corner of the 64-segment MILP tangent polygon is rejected at Step 2c (`SPEC.md` User Story 11, Decision Tree Step 2c, `test_cases/task3/task3_5.toml`).
- **entry seam**: `parse_testcase("test_cases/task3/task3_5.toml")` -> `compile_region` -> `encode_region` -> diagonal linear output probe -> `verify_box`.
- **input**: `test_cases/task3/task3_5.toml` (`n=104`, `||x[0:6] - x_orig[0:6]||_2 <= 2.79316`), output variable `z_0 = sum_{i=0..5} (xp_i - x_orig[i])`, `TargetBox(lb=(-10.0,), ub=(sqrt(6) * 2.79316,))`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: `encode_region` encodes the 65-point tangent outer polygon (`NumQConstrs == 0`) -> `verify_box` maximizes `z_0` against `ub_0 = sqrt(6) * 2.79316` -> Gurobi lands in the outer tangent polygon corner where `z_0 > ub_0 + 1e-6` -> `evaluate_candidate` runs Step 2c and computes exact Euclidean distance `sqrt(sum((x*_i - x0_i)^2)) > 2.79316`, returning `CandidateStatus.OUTSIDE_REGION` -> `verify_box` rejects the polygon-corner artifact and degrades safely to `status="timeout"`.
- **terminal**: `verdict.verified is False`, `verdict.status == "timeout"`, `verdict.solves_run == 1`, `verdict.witness is None`.
- **observed**: Extracting `cand_x = tuple(v.X for v in enc.xp)` from Gurobi confirms `math.sqrt(sum((cand_x[i] - region.x_orig[i])**2 for i in range(6))) > 2.79316` and `evaluate_candidate(cand_x, region, box).status == CandidateStatus.OUTSIDE_REGION`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e6_subset6_step2c_l2_outer_polygon_corner_rejected_task3_5`

### E7
- **id**: `E7`
- **grounds**: Subset 7 - Level 6 `L2` Euclidean norm budget where a true Euclidean-ball interior escape is confirmed at Step 2c and Step 5 (`SPEC.md` User Stories 11, 19, `test_cases/task3/task3_5.toml`).
- **entry seam**: `parse_testcase("test_cases/task3/task3_5.toml")` -> `compile_region` -> `encode_region` -> axis-aligned linear output probe -> `verify_box`.
- **input**: `test_cases/task3/task3_5.toml` (`||x[0:6] - x_orig[0:6]||_2 <= 2.79316`), output variable `z_0 = xp_0 - x_orig[0]`, `TargetBox(lb=(-10.0,), ub=(2.50,))`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: `verify_box` maximizes `z_0` against `ub_0 = 2.50` -> Gurobi returns an axis-aligned solution `x*` with `x*_0 - x_orig[0] <= 2.79316` and `x*_i == x_orig[i]` for `i in 1..5` -> Step 2c confirms exact Euclidean distance `<= 2.79316` -> Step 5 confirms `true_margin > 0.0` -> `verify_box` returns `CONFIRMED_WITNESS`.
- **terminal**: `verdict.verified is False`, `verdict.status == "witness"`, `verdict.solves_run == 1`, `verdict.witness is not None`, `math.sqrt(sum((verdict.witness[i] - region.x_orig[i])**2 for i in range(6))) <= 2.79316`.
- **observed**: `evaluate_candidate(verdict.witness, region, box, forward_fn)` returns `CandidateStatus.CONFIRMED_WITNESS`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e7_subset7_step2c_l2_interior_witness_confirmed_task3_5`

### E8
- **id**: `E8`
- **grounds**: Subset 8 - Level 5 feature-dependent threshold disjunction with strict inequality closure certifying all 100 Box Faces on the real ReLU network (`SPEC.md` User Stories 4, 12, `test_cases/task1/task1_4.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_4.toml")` -> `compile_region` -> `encode_region` -> `encode_network` -> `verify_box`.
- **input**: `test_cases/task1/task1_4.toml` (`n=35`, disjunction `x[0] < 1.0187` vs `x[0] >= 1.0187`, `network="relu_50"`, `reference_verified=True`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch weights `networks/task1_l_network_relu_50.pth`.
- **path**: `compile_region` creates `DisjunctionBranches(guards=(1, 2), parent=None)` and `BoundClause(0, None, 1.0187, (1,), True)` -> `encode_region` creates `y_1, y_2`, `grp_1_sum1`, and closed strict row `bnd_i0_le_1.0187_cl_g1` -> `encode_network` encodes the 50-neuron ReLU network -> `verify_box` certifies all 100 Box Faces via `ObjBound`.
- **terminal**: `verdict.verified is True`, `verdict.status == "verified"`, `verdict.solves_run == 100`, `verdict.worst_margin <= 1e-6`, `verdict.witness is None`.
- **observed**: Every Box Face certifies across both disjunction branches `y_1 = 1` and `y_2 = 1`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e8_subset8_threshold_disjunction_relu50_all_faces_certified_task1_4`

### E9
- **id**: `E9`
- **grounds**: Subset 9 - Level 5 threshold disjunction where a boundary-only violation on a closed strict wall triggers Step 4 `ON_STRICT_BOUNDARY` and `F4` `tau` re-solve, certifying the Box Face after the `tau = 1e-5` nudge (`SPEC.md` User Stories 14-17, `test_cases/task1/task1_4.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_4.toml")` -> `compile_region` -> `encode_region` -> linear output objective peaking at the strict boundary `xp_0 = 1.0187` on Branch 1 -> `verify_box`.
- **input**: `test_cases/task1/task1_4.toml` region where Branch 1 (`x[0] < 1.0187`) permits `x[2] <= x_orig[2] + 0.6401` while Branch 2 (`x[0] >= 1.0187`) restricts `x[2] <= x_orig[2] + 0.1636`; output `z_0 = (xp_0 - 1.0187) + 10.0 * (xp_2 - x_orig[2])` with `TargetBox(lb=(-20.0,), ub=(6.401 - 0.5e-5,))`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: On Face 0 (`MAXIMIZE z_0`), Gurobi picks Branch 1 at the closed boundary `xp_0 = 1.0187, xp_2 = x_orig[2] + 0.6401` with `z_0 = 6.401 > ub_0 + 1e-6` -> Step 4 classifies `ON_STRICT_BOUNDARY` hitting `BoundClause(0, None, 1.0187, (1,), True)` -> `F4` adds temporary guarded row `xp_0 <= (1.0187 - 1e-5) + (M + 1e-5)*(1 - y_1)` and tightens tolerances to `1e-9` -> re-solve caps Branch 1 at `z_0 = 6.401 - 1e-5 <= ub_0` (while Branch 2 is at most `(2.0297 - 1.0187) + 1.636 = 2.647 <= ub_0`) -> `margin_bound_tau <= 1e-6` certifies Face 0 -> `finally` removes the temporary row -> Face 1 (`MINIMIZE z_0`) certifies -> returns `verified=True`.
- **terminal**: `verdict.verified is True`, `verdict.status == "verified"`, `verdict.solves_run == 3` (`1` initial + `1` `tau` re-solve on `MAXIMIZE` + `1` on `MINIMIZE`), `verdict.witness is None`, `model.NumConstrs == 12` (`11` region rows + `1` output row).
- **observed**: The Box Face that failed on the closed outer wrapper certifies once the forbidden strict boundary line `x[0] = 1.0187` is nudged by `tau = 1e-5`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e9_subset9_step4_f4_strict_boundary_only_escape_certifies_after_tau_task1_4`

### E10
- **id**: `E10`
- **grounds**: Subset 10 - Level 5 threshold disjunction where a candidate hits a closed strict boundary (`ON_STRICT_BOUNDARY`) and the `F4` `tau` re-solve finds a genuine interior witness at `c - tau` (`SPEC.md` User Stories 14-16, 18-19, `test_cases/task1/task1_4.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_4.toml")` -> `compile_region` -> `encode_region` -> linear output objective escaping even at `xp_0 = 1.0187 - 1e-5` -> `verify_box`.
- **input**: Same `task1_4.toml` region and output `z_0 = (xp_0 - 1.0187) + 10.0 * (xp_2 - x_orig[2])`, with `TargetBox(lb=(-20.0,), ub=(6.30,))`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: Initial solve on Face 0 lands on `xp_0 = 1.0187` -> Step 4 classifies `ON_STRICT_BOUNDARY` -> `F4` adds temporary guarded `tau` row with `1e-9` tolerances and re-solves -> Gurobi returns `x*_tau` with `xp_0 == 1.0187 - 1e-5 = 1.01869` and `z_0 == 6.40099 > 6.30` -> `evaluate_candidate` on `x*_tau` passes Step 4 (`1.01869 < 1.0187 - 1e-6`, `VALID_INTERIOR`) and Step 5 (`CONFIRMED_WITNESS`) -> `finally` removes temporary row -> `verify_box` exits with `status="witness"`.
- **terminal**: `verdict.verified is False`, `verdict.status == "witness"`, `verdict.solves_run == 2`, `verdict.witness is not None`, `verdict.witness[0] == pytest.approx(1.0187 - 1e-5, abs=1e-7)`.
- **observed**: `formula_holds` and `evaluate_candidate` both confirm `verdict.witness` strictly satisfies `x[0] < 1.0187 - 1e-6` and escapes `TargetBox`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e10_subset10_step4_f4_strict_boundary_tau_resolve_finds_interior_witness_task1_4`

### E11
- **id**: `E11`
- **grounds**: Subset 11 - Level 4 & 5 guarded categorical equality + strict threshold disjunction where the `F4` `tau` re-solve nudges Branch 1 and hops to sibling Branch 2 whose prefix big-M (`M + tau`) preserves Branch 2's full un-shaved domain (`SPEC.md` User Story 15, ADR-0001, `test_cases/task1/task1_18.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_18.toml")` -> `compile_region` -> `encode_region` -> linear output objective -> `verify_box`.
- **input**: `test_cases/task1/task1_18.toml` (`n=14`, Branch 1: `x[0] < -0.15009` and `x[5:7] = [0.0, 1.0]`; Branch 2: `x[0] >= -0.15009` and free categorical `(5, 6)` with `x[0] <= x_orig[0] + 0.0885 = -0.1115376`). Output `z_0` is constructed so Branch 1 at the closed strict wall `xp_0 = -0.15009` achieves `1.000005`, Branch 1 at `xp_0 = -0.15009 - 1e-5` drops to `0.999995`, and Branch 2 at its upper boundary `(xp_0 = -0.1115376, xp_5 = 1.0, xp_6 = 0.0)` achieves `1.0`, tested against `ub_0 = 0.999992`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: Initial solve picks Branch 1 at `xp_0 = -0.15009` (`z_0 = 1.000005`) -> Step 4 flags `ON_STRICT_BOUNDARY` -> `F4` adds temporary guarded row with `M_tau = M + 1e-5` -> re-solve sees Branch 1 capped at `0.999995` and hops to sibling Branch 2 (`y_2 = 1, xp_5 = 1.0, xp_6 = 0.0`) at `xp_0 = -0.1115376` (`z_0 = 1.0 > 0.999992`) -> Step 4 & Step 5 confirm `CONFIRMED_WITNESS` on Branch 2.
- **terminal**: `verdict.verified is False`, `verdict.status == "witness"`, `verdict.solves_run == 2`, `verdict.witness is not None`, `verdict.witness[0] == pytest.approx(region.x_orig[0] + 0.0885, abs=1e-7)`, `verdict.witness[5] == pytest.approx(1.0)`, `verdict.witness[6] == pytest.approx(0.0)`.
- **observed**: Sibling Branch 2 reaches its exact un-shaved upper bound `x_orig[0] + 0.0885` and flipped categorical state `(1.0, 0.0)` during the `tau` re-solve.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e11_subset11_f4_tau_resolve_hops_to_unshaved_sibling_branch_task1_18`

### E12
- **id**: `E12`
- **grounds**: Subset 12 - Multi-branch simultaneous strict-boundary corner hit where `x*` is valid in closed bounds on two branches (`A_valid = {{1}, {2}}`) and hits a different strict clause on each branch, requiring `F4` to nudge the union of hit strict clauses in one `tau` re-solve (`SPEC.md` User Stories 14-17).
- **entry seam**: `compile_region` -> `encode_region` -> `verify_box`.
- **input**: Formula `"(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ ((x[0] < 0.5 ∧ x[1] <= 1.0) ∨ (x[0] <= 0.5 ∧ x[1] < 1.0))"`, `x_orig=(0.0, 0.0)`, `continuous_features=(0, 1)`, `categorical_features=()`, output `z_0 = xp_0 + xp_1`, `TargetBox(lb=(-5.0,), ub=(1.499995,))`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: Initial solve on Face 0 (`MAXIMIZE z_0`) returns the shared closed corner `x* = (0.5, 1.0)` with `z_0 = 1.50 > 1.499995` -> `evaluate_candidate` finds `A_valid = {{1}, {2}}`, sees Branch 1 hits `x[0] < 0.5` and Branch 2 hits `x[1] < 1.0`, and returns `ON_STRICT_BOUNDARY` with `hit_strict_clauses` containing both strict clauses -> `F4` adds guarded `tau` rows for both clauses (`xp_0 <= 0.49999 + 0.50001*(1 - y_1)` and `xp_1 <= 0.99999 + 0.00001*(1 - y_2)`) -> re-solve caps both branches at `z_0 = 1.49999 <= 1.499995` -> Face 0 and Face 1 certify.
- **terminal**: `verdict.verified is True`, `verdict.status == "verified"`, `verdict.solves_run == 3`, `verdict.witness is None`.
- **observed**: Both branches are nudged in a single `tau` re-solve without branch ping-pong.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e12_subset12_multi_branch_simultaneous_strict_corner_union_certifies`

### E13
- **id**: `E13`
- **grounds**: Subset 13 - Outer-envelope relaxation gap where the MILP relaxation pokes past a Box Face at a `VALID_INTERIOR` input `x*` while the real network output `forward_fn(x*)` stays inside `TargetBox`, triggering Step 5 `RELAXATION_FALSE_POSITIVE` and failing safe to `status="timeout"` (`SPEC.md` User Story 20, Decision Tree Step 5, `test_cases/task1/task1_1.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_1.toml")` -> `compile_region` -> `encode_region` -> outer-envelope relaxed output variable `z_0` + real PyTorch network `forward_fn` -> `verify_box`.
- **input**: `test_cases/task1/task1_1.toml` (`n=14`, `network="gelu_50_50"`, `reference_verified=True`), where MILP output `z_0` has `+0.25` outer-envelope relaxation slack above `ub_0` while `forward_fn` runs the real `task1_c_network_gelu_50_50.pth` network (whose true output stays inside `TargetBox` with margin `<= -3.5e-5`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch weights `networks/task1_c_network_gelu_50_50.pth`.
- **path**: Face 0 (`MAXIMIZE z_0`) terminates with `margin_bound > 1e-6` and `margin_inc > 1e-6` at a valid interior input `x*` -> `evaluate_candidate` passes Steps 1-4 (`VALID_INTERIOR`) and runs Step 5 `forward_fn(x*)` on the real PyTorch network -> `true_margin <= 0.0` classifies `x*` as `CandidateStatus.RELAXATION_FALSE_POSITIVE` -> `verify_box` rejects `x*` as a witness and stops the 100-wall loop immediately with `Verdict(verified=False, status="timeout", witness=None)`.
- **terminal**: `verdict.verified is False`, `verdict.status == "timeout"`, `verdict.solves_run == 1`, `verdict.witness is None`.
- **observed**: `evaluate_candidate(cand_x, region, box, forward_fn)` returns `CandidateStatus.RELAXATION_FALSE_POSITIVE` with `true_margin < 0.0`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e13_subset13_step5_relaxation_false_positive_fails_safe_task1_1`

### E14
- **id**: `E14`
- **grounds**: Subset 14 - Live Gurobi 12.0.3 Presolve `Aggregate` false `INFEASIBLE (3)` on the narrow-strip GELU neuron `g185` (`a135` width `0.000952`) coupled with `task1_1.toml`'s encoded Similarity Region, recovering `GRB.OPTIMAL` via the `Presolve = 0` retry guard (`SPEC.md` User Story 6, Phase 3 & 4 Root Cause, `test_cases/task1/task1_1.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_1.toml")` -> `compile_region` -> `encode_region` -> 11-row `g185` hull-sandwich rows -> `verify_box`.
- **input**: `test_cases/task1/task1_1.toml` encoded region joined with the 11-row `g185` (`a135`) hull sandwich and output `g185_z`, `TargetBox(lb=(-0.20,), ub=(-0.10,))`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`).
- **path**: On Face 0 (`MAXIMIZE g185_z`), default Gurobi Presolve `Aggregate` merges the `7.36e-8` sandwich gap on `g185_h8lo/hi`, divides by the `3.53e-5` neighboring slope difference, and falsely returns `Status = 3 (INFEASIBLE)` -> `_optimize_with_presolve_retry` calls `model.reset()`, sets `Presolve = 0`, and re-optimizes -> Gurobi returns `Status = 2 (OPTIMAL)` with `ObjBound = -0.16350766 <= -0.10` -> Face 1 (`MINIMIZE g185_z`) likewise recovers via `Presolve = 0` with `ObjBound = -0.16358559 >= -0.20` -> `verify_box` returns `verified=True`.
- **terminal**: `verdict.verified is True`, `verdict.status == "verified"`, `verdict.solves_run == 4`, `verdict.witness is None`, `model.Params.Presolve == -1`.
- **observed**: Without the retry guard, Gurobi default presolve returns `GRB.INFEASIBLE (3)`; with the retry guard, both faces prove containment from `ObjBound`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e14_subset14_gurobi_presolve_aggregate_bug_recovery_task1_1`

### E15
- **id**: `E15`
- **grounds**: Subset 15 - Lower-wall (`GRB.MINIMIZE`) witness escape on a single-layer ReLU spec (`test_cases/task1/task1_15.toml`) and 4-way bare-atom disjunction (`test_cases/task3/task3_7.toml`) with wall-clock time-budget exhaustion fail-safe (`SPEC.md` User Stories 3, 8, 9).
- **entry seam**: `parse_testcase` -> `compile_region` -> `encode_region` -> `encode_network` -> `verify_box`.
- **input**: (a) `test_cases/task1/task1_15.toml` (`n=14`, 3-branch disjunction, `network="relu_50"`, `reference_verified=False`), and (b) `test_cases/task3/task3_7.toml` (`n=14`, 4-way bare-atom disjunction `DisjunctionBranches(guards=(1, 2, 3, 4))`) run first with sufficient budget and then with `time_limit=0.0`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch weights `networks/task1_l_network_relu_50.pth`.
- **path**: In (a), `verify_box` certifies Face 0 upper wall (`MAXIMIZE outputs[0] <= ub[0]`) on solve 1, then attacks Face 0 lower wall (`MINIMIZE outputs[0] >= lb[0]`) on solve 2, finds a `VALID_INTERIOR` witness escaping below `lb[0]`, confirms it on the real PyTorch network at Step 5, and exits at `solves_run == 2`; in (b), `task3_7.toml` with `time_limit=0.0` exits before solve 1 with `Verdict(verified=False, solves_run=0, status="timeout", witness=None)`.
- **terminal**: For (a), `verdict.verified is False`, `verdict.status == "witness"`, `verdict.solves_run == 2`, `verdict.witness is not None`; for (b) at `time_limit=0.0`, `verdict.verified is False`, `verdict.status == "timeout"`, `verdict.solves_run == 0`, `verdict.witness is None`.
- **observed**: The real network output at `verdict.witness` in (a) violates the lower wall `z_0 < lb_0 - 1e-6`.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e15_subset15_lower_wall_minimize_witness_and_four_way_or_timeout_task1_15_task3_7`

### E16
- **id**: `E16`
- **grounds**: Subset 16 - Multi-seed accuracy, branch-routing consistency, and region-output invariant sweep across representative corpus subsets (`SPEC.md` User Stories 1-22).
- **entry seam**: Unified pipeline (`compile_region` -> `encode_region` -> `encode_network` / controlled output probes -> `protocol.verify_box`) across the 16 representative corpus subsets and a 5-seed perturbed Target Box sweep.
- **input**: All 16 representative test configurations plus 5 deterministic target-box scale perturbations (`scale in (0.25, 0.5, 1.0, 1.5, 2.0)`) across representative real corpus specs (`task1_0`, `task1_2`, `task1_4`, `task1_7`, `task1_11`, `task1_14`, `task1_15`, `task1_18`, `task3_5`, `task3_7`), replayed across 3 independent trials.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and real PyTorch `.pth` networks.
- **path**: Executes every configuration -> checks all region construct and relationship invariants (`R1..R14`) before and after `verify_box` -> records the exact decision-tree branch taken, verdict status, margin, and solve count -> compares against independent ground-truth oracle evaluations and checks cross-trial determinism.
- **terminal**: `0` unsound `verified` claims (`FP == 0`), `100%` decision-tree branch accuracy across all 16 subsets, `100%` of reported witnesses pass strict `formula_holds` and real-network box escape, and `0.0` cross-trial variance in `verified`, `status`, `solves_run`, and `worst_margin`.
- **observed**: Persisted JSONL evaluation telemetry and summary scoreboard feed the `/measure-experiment-results` quality assessment report.
- **yields**: `tests/e2e/test_output_protocol_walkthroughs.py::test_e16_subset16_multi_seed_accuracy_consistency_and_invariant_sweep`
