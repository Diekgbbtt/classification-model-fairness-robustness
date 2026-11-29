---
artifact: experiment-results
version: "1.0"
created: 2026-11-29
status: final
---

# Experiment Results: Output-Region Encoding and Box Verification QA

## Summary

| Attribute | Value |
|-----------|-------|
| **Experiment ID** | output-protocol-qa-2026-11-29 |
| **Experiment Name** | Correctness QA of the output-region encoding and Box verification protocol |
| **Status** | Completed |
| **Duration** | 2026-11-29 (single session) |
| **Traffic Allocation** | not applicable (deterministic solver benchmark) |
| **Total Sample Size** | 16 walkthrough cases, 21 corpus specs, 50 perturbation runs (10 specs x 5 box scales x 3 trials), 4753 Gurobi solves |
| **Owner** | verification pipeline team |
| **Design Doc** | `.scratch/output-protocol-free/SPEC.md`, `docs/adr/0001-outer-input-region-and-on-demand-strict-margin.md`, `docs/adr/0002-per-face-box-protocol-and-presolve-retry.md` |

- Machine: Apple M1, 8 cores.
- Solver: gurobipy 12.0.3, academic license.
- Tolerance: `tol = 1e-6` for every face, strict margin `tau = 1e-5`, tight solver tolerance `1e-9` during a strict-wall re-solve.
- Artifacts: `telemetry.jsonl` (87 records), `summary.json`, `experiments/output-protocol-qa/eval_harness.py`.

---

## Hypothesis Recap

**Original Hypothesis:**

> We believed that the output protocol routes every candidate to the correct decision step, and that a `verified` verdict is always sound because it is certified from the Dual Ceiling only.
> We expected the strict-wall, presolve-retry, and relaxation-false-positive branches to fire only in the situations the design names, and to leave the Gurobi model unchanged.

**Success Criteria (fixed before the measurement run):**

- Primary metric: false `verified` count equals 0.
- Decision-branch routing accuracy is 100% on the 16 walkthrough cases.
- Corpus label agreement is 100% on the 21 Task 1 specs.
- Every reported witness passes the strict formula and escapes the Target Box on the real network.
- Region invariants R1..R14 hold, and no Gurobi parameter or temporary row leaks.
- Three repeated trials of one configuration return an identical verdict.

---

## Results

### Primary metric: false `verified` claims

| Variant | False `verified` | Verified verdicts | Independent samples | 95% upper bound on per-point escape |
|---------|------------------|-------------------|---------------------|--------------------------------------|
| All runs | **0** | 33 | 736 | 0.41% (rule of three) |

Zero false `verified` claims.
This is the metric that costs 2.5 points per occurrence, so it is the one that matters most.

### A. Decision-tree branch routing (16/16)

| Case | Subset exercised | Decision steps observed | F4 tau | F2 retry | Routing |
|------|------------------|-------------------------|--------|----------|---------|
| E1 | flat `L_inf`, pinned categoricals, ReLU 50 | all 100 faces certified from `ObjBound` | no | no | pass |
| E2 | two-layer ReLU, early exit | Step 5 `confirmed_witness` | no | no | pass |
| E3 | free categorical one-hot blocks, GELU 50 | 100 faces certified | no | no | pass |
| E4 | fractional categorical | Step 1 `outside_region` | no | no | pass |
| E5 | `L1` budget, GELU 50 | Step 2b pass, Step 5 `confirmed_witness` | no | no | pass |
| E6 | `L2` budget, outer polygon corner | Step 2c `outside_region` | no | no | pass |
| E7 | `L2` budget, interior point | Step 2c pass, Step 5 `confirmed_witness` | no | no | pass |
| E8 | threshold disjunction, ReLU 50 | Step 3 branch search, 100 faces certified | no | no | pass |
| E9 | strict wall, boundary-only escape | Step 4 `on_strict_boundary`, certified after nudge | yes | no | pass |
| E10 | strict wall, escape survives nudge | Step 4 then Step 5 `confirmed_witness` | yes | no | pass |
| E11 | sibling branch hop after nudge | Step 4 then Step 5 on the sibling branch | yes | no | pass |
| E12 | two strict walls hit at one corner | Step 4 union, one re-solve, certified | yes | no | pass |
| E13 | loose relaxation | Step 5 `relaxation_false_positive`, fail safe | no | no | pass |
| E14 | narrow-strip GELU rows | 2 faces, 2 retries, both certified | no | yes | pass |
| E15 | lower wall and four-way `Or` | Step 5 `confirmed_witness`; `time_limit=0` returns before solve 1 | no | no | pass |
| E16 | box perturbation sweep | 29 witnesses, 9 false positives, 0 nondeterminism | no | no | pass |

Every case reached the decision step its design says it should reach.
The flight recorder observed 43 `confirmed_witness`, 11 `relaxation_false_positive`, 4 `on_strict_boundary`, and 2 `outside_region` evaluations across the walkthrough and corpus runs.
Step 3 does not emit a candidate status, so it is asserted by C4, E8, and E15 rather than observed by the recorder.

### B. Corpus label accuracy (21/21)

| Spec | Network | Reference | Verdict | Status | Solves | Worst margin |
|------|---------|-----------|---------|--------|--------|--------------|
| task1_0 | relu_50 | True | True | verified | 100 | -0.092752 |
| task1_1 | gelu_50_50 | True | True | verified | 100 | -0.000035 |
| task1_2 | gelu_50 | True | True | verified | 100 | -0.144233 |
| task1_3 | gelu_50_50 | True | True | verified | 100 | -0.672635 |
| task1_4 | relu_50 | True | True | verified | 100 | -0.163145 |
| task1_5 | relu_50_50 | True | True | verified | 100 | -0.000303 |
| task1_6 | relu_50_50 | True | True | verified | 100 | -0.123036 |
| task1_7 | relu_50_50 | False | False | witness | 35 | +0.141914 |
| task1_8 | gelu_50 | False | False | timeout | 1 | +0.679236 |
| task1_9 | relu_50 | True | True | verified | 100 | -0.001088 |
| task1_10 | relu_50 | False | False | witness | 77 | +0.046782 |
| task1_11 | gelu_50 | False | False | witness | 1 | +0.013065 |
| task1_12 | relu_50 | True | True | verified | 100 | -0.000028 |
| task1_13 | gelu_50 | True | True | verified | 100 | -0.061392 |
| task1_14 | gelu_50 | True | True | verified | 100 | -0.000557 |
| task1_15 | relu_50 | False | False | witness | 16 | +0.103720 |
| task1_16 | gelu_50_50 | False | False | witness | 164 | +0.000551 |
| task1_17 | relu_50_50 | True | True | verified | 100 | -0.000002 |
| task1_18 | relu_50_50 | True | True | verified | 100 | -0.002504 |
| task1_19 | gelu_50_50 | False | False | witness | 94 | +0.001896 |
| task1_20 | relu_50_50 | False | False | witness | 51 | +0.008424 |

All 21 labels match.
The 13 `True` specs certify with all 100 faces solved.
The 7 non-witness `False` specs produce a concrete witness; task1_8 fails safe to timeout at Step 5.

### C. Soundness by independent sampling (0 escapes in 736 points)

The sampler does not use Gurobi and does not use the region encoding.
It starts at `x_orig`, interpolates toward a random point inside the global bounds, draws a fresh one-hot value for each free categorical block, and keeps only points that satisfy the literal formula under strict semantics.

| Population | Verified verdicts | Points per verdict | Points | Escapes |
|------------|-------------------|--------------------|--------|---------|
| Corpus | 13 | 32 | 416 | 0 |
| Perturbation sweep | 20 | 16 | 320 | 0 |

No sampled point escaped a certified box.

### D. Witness validity (32/32)

| Population | Witnesses | Strict formula holds | Real-network escape | Invalid |
|------------|-----------|----------------------|---------------------|---------|
| Corpus | 7 | 7 | 7 | 0 |
| Perturbation sweep | 25 | 25 | 25 | 0 |

Every witness was re-checked without the MILP: the literal formula holds strictly at the point, and the real PyTorch network pushes at least one coordinate outside the Target Box.

### E. Determinism (50/50 configurations, 3 trials each)

| Population | Configurations | Identical verdict, status, solve count, and margin | Nondeterministic |
|------------|----------------|---------------------------------------------------|------------------|
| Sweep | 50 | 50 | 0 |

Before the fix described in defect 4, two identical calls could differ by more than 1.7 in `worst_margin` (0.679236 versus 2.448592 on task1_8 at scale 1.0).
After the fix, every configuration is bit-for-bit identical across three trials.

### F. Region and model invariants (0 violations)

| Check | Population | Violations |
|-------|------------|------------|
| R1 scope containment | 10 sweep specs | 0 |
| R7 strict row handle mapping | 10 sweep specs | 0 |
| R8 global bounds, binary versus continuous | 10 sweep specs | 0 |
| R9 prefix big-M coefficients | 10 sweep specs | 0 |
| R11 no quadratic or general constraints | 10 sweep specs | 0 |
| R14 `L2` unit and slack variables | 10 sweep specs | 0 |
| No leaked `_tau` row | 50 sweep runs | 0 |
| Constraint count unchanged | 50 sweep runs | 0 |
| Solver parameters restored | 50 sweep runs | 0 |

### G. Verdict monotonicity under box perturbation (0 violations)

Widening the Target Box makes containment easier, so the verdict must move in one direction only: `witness`, then `timeout`, then `verified`.

| Spec | 0.25 | 0.50 | 1.00 | 1.50 | 2.00 | Monotone |
|------|------|------|------|------|------|----------|
| task1_0 | witness | verified | verified | verified | verified | yes |
| task1_2 | witness | timeout | verified | verified | verified | yes |
| task1_4 | witness | witness | verified | verified | verified | yes |
| task1_7 | witness | witness | witness | witness | witness | yes |
| task1_8 | witness | timeout | timeout | timeout | timeout | yes |
| task1_11 | witness | witness | witness | witness | verified | yes |
| task1_14 | witness | witness | verified | verified | verified | yes |
| task1_15 | witness | witness | witness | witness | verified | yes |
| task1_16 | witness | witness | witness | verified | verified | yes |
| task1_18 | witness | witness | verified | verified | verified | yes |

No spec reverses direction.
The `L1` spec task1_11 shows the quantitative form of the same consistency: its witness margin shrinks as the box widens, from +0.028592 at scale 0.25 to +0.002713 at scale 1.50, then the verdict flips to verified at -0.000012 at scale 2.00.

### H. Presolve retry load (446 retries, 100% recovered)

| Model | Attempts | Retried | Recovered | Still bad |
|-------|----------|---------|-----------|-----------|
| Full task1_16 (two-layer GELU) | 446 | 446 | 446 | 0 |
| All other corpus specs | 1211 | 0 | 0 | 0 |
| Sweep total | 2568 | 446 | 446 | 0 |

Every wall solve of task1_16 returns `INF_OR_UNBD` under default presolve and a clean finite `ObjBound` with `Presolve = 0`.
The retry guard is therefore fully load-bearing for that spec: without it, all 100 faces would return timeout.
The 11-row minimal reproduction from the ADR also retries.
The full task1_1 model does not retry, so the minimal reproduction is a unit-level proof of the bug, not evidence that task1_1 needs the guard.

### `L2` outer approximation gap

The `L2` budget is encoded as a 64-segment tangent polygon.
At the polygon corner the MILP allows a point outside the true Euclidean ball, and Step 2c rejects it.

| Quantity | Value |
|----------|-------|
| Budget radius | 2.79316 |
| Exact norm at the Gurobi vertex | 2.794864 |
| Measured relative excess | 0.061% |
| Predicted bound `n / (2 * 64^2)` for `n = 6` | 0.073% |

The measured excess stays below the predicted bound, as it must.

---

## Defects Found and Fixed

Five production defects, one measurement defect, and one test defect were found during this cycle.
Each production defect has a regression assertion.

### Defect 1 - branch groups expanded in list order (Step 3)

The branch search walked `branch_groups` in storage order and skipped any group whose parent guard was not yet active.
When a child group was stored before its parent, the child was never expanded.
A point that violated both child branches was then classified as a valid witness instead of `outside_region`.
The fix expands groups in dependency order, so storage order no longer matters.
Regression: `test_c4_step_3_nested_disjunction_and_non_topological_branch_group_order` and the QA defect test.

### Defect 2 - strict hits collected from one branch only (Step 4 and F4)

A candidate that was valid in two branches and touched a different strict wall in each branch nudged only one wall.
The re-solve could then land on the second wall.
The fix collects the union of hit strict clauses across all passing branches and nudges them in one re-solve.
Regression: `test_c5_step_4_overlapping_non_strict_branch_and_multi_branch_strict_hit_union` and E12.

### Defect 3 - witness emitted from a non-escaping re-solve incumbent (F4 and F5)

After the strict-wall re-solve, the code did not check that the new incumbent actually escapes the box.
With `forward_fn=None` it could report a witness from an incumbent that sits inside the box.
The fix returns timeout when the incumbent margin is at or below the tolerance.
Regression: `test_c8_dual_ceiling_soundness_and_tau_resolve_non_escaping_incumbent_guard`.

### Defect 4 - solver state carried between calls (determinism)

`verify_box` inherited the previous solution and solver state.
Two identical calls returned different margins on task1_8 (0.679236 versus 2.448592 at scale 1.0, and 0.218376 versus 1.562999 at scale 2.0), and witness margins jittered at the 1e-15 level on task1_14.
The fix resets the model at entry.
Measured after: 50 of 50 configurations identical across three trials.
Regression: C7 and the sweep determinism check.

### Defect 5 - reset discarded pending caller constraints

`Model.reset()` reverts to the state at the last `update()`.
Without committing pending changes first, a caller constraint that was added but not yet updated would be dropped, so `verify_box` would run on a larger model than the caller built.
The fix calls `model.update()` before `reset()`.
Regression: C7 proves the pending row still constrains the model with a follow-up maximize.

### Measurement defect - false parameter-leak report

The harness compared `model.Params.BestBdStop` with `GRB.INFINITY` (1e100).
Gurobi normalizes that value to IEEE `inf` on read-back, so the check reported a leak on all 50 sweep records.
The production code was correct.
The oracle now checks for an infinity with the right sign.
Lesson: an oracle needs its own test.

### Test defect - wrong dimension

E15 built a 14-coordinate box for `task3_7`, which has 104 features.
Fixed to derive the dimension from the region.

---

## Statistical Analysis

The sample sizes are small, so the point estimates carry wide intervals.

| Metric | Result | Wilson 95% interval | Rule-of-three upper bound |
|--------|--------|---------------------|---------------------------|
| Corpus label agreement | 21/21 | 84.5% to 100% | 14.3% |
| Walkthrough routing | 16/16 | 80.6% to 100% | 18.8% |
| Sweep determinism | 50/50 | 92.9% to 100% | 6.0% |
| Soundness per sampled point | 0 escapes in 736 | - | 0.41% |

The label agreement result is exact for this corpus, because it is a comparison against fixed reference labels, not a sample from a population.
The Wilson intervals describe how well 21 specs represent unseen specs, not uncertainty in the measured labels.

The soundness result is a per-point bound under the sampler's distribution.
The sampler is biased toward `x_orig`, so it does not bound the escape probability under a uniform distribution over the region.

---

## Learnings

1. The decision protocol behaves as designed at every step, including the three branches that only fire in edge states: strict-wall nudge, sibling branch hop, and relaxation false positive.
2. The Dual Ceiling rule held everywhere. No verdict was ever certified from an incumbent.
3. Solver-state carryover is a real determinism hazard even for a pure feasibility query. Reset at entry is necessary and cheap.
4. The presolve retry guard is essential for the two-layer GELU model, where default presolve fails on every face.
5. Verdict monotonicity in box width is a strong, cheap consistency check. It would have caught an inverted comparison in the wall protocol.
6. An independent sampler is the only check that can falsify a `verified` verdict without trusting the MILP. It found no violation, which raises confidence but does not prove soundness.

### F. Public driver confirmation (21/21)

The provided driver `project_code/evaluate.sh` has no task filter, so the run used a byte-identical copy of the script with a temporary `test_cases` tree that held only `task1`.
The repository driver was not modified.

```bash
PATH="$PWD/.venv/bin:$PATH" bash "$TMP/project_code/evaluate.sh"
```

| Measurement | Result |
|-------------|--------|
| Specs evaluated | 21 |
| Verdicts matching the reference label | 21 |
| Label warnings | 0 |
| Driver exit code | 0 |
| Wall time | 82 seconds |
| Regression suite after the run | 72 passed |

The 13 `True` specs printed `verified`.
The 8 `False` specs printed `not verified`.

---

## Limitations and Open Items

- **Task 3 is not implemented.** `task3` in `project_code/main.py` returns `False` for every spec.
  It matches 12 of the 20 Task 3 reference labels by accident and loses all 8 `True` cases.
  The composed classifier output layer is Blocked item B4 and is the largest remaining scoring gap.
  It is out of scope for this QA cycle, which covers the output protocol only.
- The perturbation sweep has no reference labels for the scaled boxes, so its soundness rests on sampling.
- The sampler covers sampled points only, with a bias toward `x_orig`.
- Step 3 branch selection is asserted by C4, E8, and E15, not observed by the flight recorder.
- The presolve bug is version and hardware dependent. The measurements pin gurobipy 12.0.3 on Apple M1. The deployment target is AMD EPYC with the same solver version, but the trigger should be re-measured there.
- `task1_2` at scale 0.50 times out after 40 solves with an unresolved wall.
  This is a fail-safe outcome, not a defect, but it shows that the relaxation cannot always resolve a tight box within the budget.

---

## Recommendations

1. **Implement Task 3 (B4)** with the same protocol. Encode the encoder and the classifier, then define the output layer as the logit margin between the predicted class and the best rival class, and verify that margin stays positive. This is the only remaining scoring gap.
2. **Make the presolve fallback sticky within one `verify_box` call.** Once a retry succeeds, keep `Presolve = 0` for the remaining faces and restore it at the end. Measured benefit: halves the solve count on task1_16, where 446 of 446 attempts retry. Correctness is unchanged because `Presolve = 0` is always valid.
3. **Run the harness in CI** and fail the build when `false_verified != 0`, `deterministic != total`, or any invariant violation appears.
4. **Keep the sampling oracle** as a regression check. It is the only independent soundness test.
5. **Re-measure the presolve trigger on the deployment target** before relying on the retry counts reported here.

---

## Appendix: Reproduction

```bash
# Full test suite (72 tests)
.venv/bin/python -m pytest tests -o addopts="" -q

# Measured QA run (walkthroughs, corpus, sweep)
.venv/bin/python experiments/output-protocol-qa/eval_harness.py \
    --out docs/experiments/output-protocol-qa-2026-11-29

# Single stage
.venv/bin/python experiments/output-protocol-qa/eval_harness.py \
    --stages sweep --out /tmp/qa-sweep
```

The harness writes `telemetry.jsonl` (one record per measurement) and `summary.json` (aggregate scoreboard).
