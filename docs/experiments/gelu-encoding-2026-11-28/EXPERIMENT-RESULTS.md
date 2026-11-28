---
artifact: experiment-results
version: "1.0"
created: 2026-11-28
status: draft
---

# Experiment Results: GELU Encoding Coefficient Calibration

## Summary

| Attribute | Value |
|-----------|-------|
| **Experiment ID** | gelu-encoding-2026-11-28 |
| **Experiment Name** | Coefficient calibration for the curvature aware GELU relaxation |
| **Status** | Completed |
| **Duration** | 2026-11-28 (single session, several batches) |
| **Traffic Allocation** | not applicable (deterministic solver benchmark) |
| **Total Sample Size** | 21 task1 specs (9 GELU + 12 ReLU) x 12 configs across batches |
| **Owner** | verification pipeline team |
| **Design Doc** | NOTES.md decisions Q5, Q6, Q7 in this repo |

- Machine: Apple M1, 8 cores. Deployment target: AMD EPYC 9655, 10 cores, 200 GB RAM.
- Solver: gurobipy 12.0.3, academic license.
- Tolerance: verification margin tolerance 1e-6, per spec.

---

## Hypothesis Recap

**Original Hypothesis:**

> We believed that a curvature aware piecewise relaxation of the tanh GELU,
> with sensitivity weighted piece budgets, global hull cuts, and sound
> propagated bounds, would verify every GELU spec whose reference label is
> true inside the official time budget, and produce a fast witness on every
> spec whose reference label is false.

**Success Criteria:**

- Primary metric: specs matching their reference label, out of 9 GELU specs.
- Soundness constraint: zero unsound "verified" claims. A wrong verified costs
  2.5 points; a wrong not verified costs 0.
- Secondary metric: wall time per spec, build time, model size.

---

## Method

- Encoding: per neuron, split the pre-activation interval at the tanh GELU
  inflection points X1, X2 = +-1.418504008790828.
- Per curvature segment, allocate pieces by width weighted by
  (max abs g'' / 8)^(1/3).
- Per piece: chord on the safe side, tangents on the other side.
- Global hull cuts: 1 secant slope plus H evenly spaced slopes covering the
  derivative range, each row an exact supporting line minus 1e-9.
- Propagated bounds: exact MIP min/max per pre-activation neuron, read from
  ObjBound only, or LP relaxation bounds.
- Verification: 2n face solves, maximize/minimize each output coordinate
  against the target bound, two sided stops, early exit on a witness.
- Parallelism: bound solves on 8 worker copies of the model.

---

## Results

### Primary Metric: reference match on 9 GELU specs

Final run, one config over all 21 task1 specs
(results/final-b75-h8.jsonl): **21/21 reference matches**, 57 s total wall
time, slowest single spec 12.0 s (task1_1) against its 80 s budget.

Sweep scoreboard (9 GELU specs):

| Config | Match | Total time (s) | Max build (s) | Max bins | Notes |
|--------|-------|---------------|---------------|----------|-------|
| par8_b75_h8 | **9/9** | 31.1 | 3.2 | 158 | winner |
| par8_b100_h8 | **9/9** | 46.2 | 11.4 | 208 | first perfect config |
| par8_b150_h8 | 8/9 | 83.4 | 40.4 | 308 | task1_3 build overruns 30 s |
| par8_b250_h8 | 8/9 | 156.7 | 63.0 | 508 | task1_3 build overruns |
| par8_b400_h8 | 8/9 | 267.5 | 68.4 | 808 | task1_3 overruns, task1_8 witness slow |
| par8_b150_h8_lp | 8/9 | 90.2 | 47.4 | 308 | LP bounds no faster than MIP here |
| par8_b400_h8_lp | 8/9 | 271.1 | 68.1 | 808 | same |
| par8_b150_max_h8 | 8/9 | 83.4 | 40.5 | 308 | max sensitivity worse than L1 |
| par8_b400_max_h8 | 8/9 | 270.9 | 67.8 | 808 | same |
| par8_h8 (bucket) | 7/9 | 49.2 | 39.3 | 251 | task1_1 witness +1.6e-4 |
| par8_b150_h16 | 8/9 | 94.2 | 47.1 | 308 | presolve hazard, no gain |

**Interpretation:**

- B=75 pieces per GELU layer with L1 sensitivity weighting verifies every
  reference true spec inside its official budget and witnesses every
  reference false spec.
- The budget floor is between 50 and 75: B=50 misses task1_1 by +1.6e-4.
- Larger budgets only slow the exact bound builds until task1_3 misses its
  30 s budget.
- Bucket allocation without the budget rule fails task1_1 by +1.6e-4.
- Max-norm sensitivity weighting is worse than L1 on task1_1:
  margin +7e-7 versus -3.5e-5 at B=75.

### Verified margins for par8_b75_h8

| Spec | Descriptor | Ref | Verdict | Margin | Time (s) | Bins |
|------|------------|-----|---------|--------|----------|------|
| task1_1 | gelu_50_50 | true | verified | -3.5e-5 | 12.1 | 150 |
| task1_2 | gelu_50 | true | verified | -1.4e-1 | 1.1 | 75 |
| task1_3 | gelu_50_50 | true | verified | -6.7e-1 | 7.6 | 158 |
| task1_8 | gelu_50 | false | witness +3.7e-1 | | 0.2 | 104 |
| task1_11 | gelu_50 | false | witness +1.3e-2 | | 0.1 | 75 |
| task1_13 | gelu_50 | true | verified | -6.1e-2 | 0.8 | 75 |
| task1_14 | gelu_50 | true | verified | -5.6e-4 | 1.4 | 79 |
| task1_16 | gelu_50_50 | false | witness +5.5e-4 | | 3.7 | 150 |
| task1_19 | gelu_50_50 | false | witness +1.9e-3 | | 4.0 | 150 |

### Budget floor probe on the two hard specs

| Budget | task1_1 | task1_3 |
|--------|---------|---------|
| 50 | witness +1.6e-4 (fail) | verified -5.7e-1, 4.3 s |
| 75 | verified -3.5e-5, 12.1 s | verified -6.7e-1, 7.6 s |
| 100 | verified -5.1e-6, 12.3 s | verified -7.5e-1, 16.7 s |

### Secondary Metrics

| Config | Total time (s) | Max build (s) | Max bins | Bound caps |
|--------|---------------|---------------|----------|------------|
| par8_b100_h8 | 46.2 | 11.4 | 208 | 0 |
| runner-up group (b150-b400, lp, max) | 83.4-271.1 | 40.4-68.4 | 308-808 | 0 |

- Bound caps are zero everywhere on the GELU corpus: every exact MIP bound
  solve finished inside its 5 s cap.
- Build time is the binding constraint on wide box specs (task1_3), not the
  100 face solves.

### Guardrail Metrics

| Metric | Threshold | Status |
|--------|-----------|--------|
| Unsound verified claims | 0 | Pass |
| Wrong-status solver answers trusted | 0 (retry guard) | Pass |
| Point audit infeasibilities | 0 | Pass |

### ReLU cost anchor (current corpus, par8_b100_h8)

The same pipeline and config run on the 12 ReLU specs. The budget and hull
coefficients do not apply to ReLU layers, so this measures the shared
machinery: exact MIP bounds, stable neuron elimination, and the face loop.

### Local scaled re-run: budgets x 0.8 for 8 of 10 cores

The deployment machine has 10 cores; this machine has 8. The whole
calibration was repeated locally with every time budget multiplied by 0.8
(per spec budget, face cap 10 to 8 s, bound cap 5 to 4 s), using the merged
production pipeline code. Harness flag: `--time-scale 0.8`.

| Experiment | Result | Total time (s) | Bound caps |
|------------|--------|---------------|------------|
| Final config par8_b75_h8, 21 specs | **21/21** | 57.0 | 0 |
| Sweep best par8_b75_h8, 9 GELU specs | 9/9 | 31.2 | 0 |
| Sweep runner-up par8_b100_h8 | 9/9 | 44.9 | 0 |
| Sweep: budgets 150 and above | 8/9 (task1_3) | 78-242 | 0 |
| Sweep: bucket allocation par8_h8 | 7/9 (task1_1) | 46.2 | 0 |
| ReLU anchor par8_b100_h8, 12 specs | 12/12 | 32.5 | 0 |
| Budget floor B=50 | 1/2 (task1_1 fails) | | 0 |
| Budget floor B=75 | 2/2 | | 0 |

**Interpretation:**

- The calibration is stable under a 20 percent budget cut. Every conclusion
  reproduces: B=75 wins, the floor is between 50 and 75, larger budgets
  lose task1_3, bucket allocation loses task1_1.
- The scaled totals match the original run almost exactly (57.0 s vs 57 s
  for the final config). The winning config's slowest spec uses 12.0 s of
  its 64 s scaled budget, so the 20 percent cut costs nothing.
- Raw data: results/local-final-b75-h8.jsonl, results/local-sweep.jsonl,
  results/local-relu-baseline.jsonl, results/local-budget-floor.jsonl.

The same pipeline and config run on the 12 ReLU specs. The budget and hull
coefficients do not apply to ReLU layers, so this measures the shared
machinery: exact MIP bounds, stable neuron elimination, and the face loop.

| Spec | Descriptor | Ref | Verdict | Margin | Time (s) |
|------|------------|-----|---------|--------|----------|
| task1_0 | relu_50 | true | verified | -9.3e-2 | 0.2 |
| task1_4 | relu_50 | true | verified | -1.6e-1 | 0.6 |
| task1_5 | relu_50_50 | true | verified | -3.0e-4 | 3.3 |
| task1_6 | relu_50_50 | true | verified | -1.2e-1 | 0.1 |
| task1_7 | relu_50_50 | false | witness +1.4e-1 | | 2.4 |
| task1_9 | relu_50 | true | verified | -1.1e-3 | 1.3 |
| task1_10 | relu_50 | false | witness +4.7e-2 | | 1.9 |
| task1_12 | relu_50 | true | verified | -2.8e-5 | 1.2 |
| task1_15 | relu_50 | false | witness +1.0e-1 | | 0.2 |
| task1_17 | relu_50_50 | true | verified | -2.2e-6 | 0.9 |
| task1_18 | relu_50_50 | true | verified | -2.5e-3 | 3.6 |
| task1_20 | relu_50_50 | false | witness +8.4e-3 | | 10.5 |

- 12/12 match. Worst verified margin -2.2e-6 (task1_17), still proven.
- Together with the GELU sweep: 21/21 reference matches on task1.

---

## Learnings

### What We Learned

1. **Hull cuts are the load bearing component.**
   Without them, task1_1 with 800 pieces still leaves a +0.0199 margin.
   With 8 cut slopes per neuron, the same model verifies.

2. **Piece budget saturates quickly.**
   Budget 100 per GELU layer verifies the hardest true spec; larger budgets
   add margin slack and time, not new verifications.

3. **Propagated bounds must come from ObjBound, never ObjVal.**
   ObjVal at optimality can sit outside the true range by the MIP gap. Using
   it as a propagated bound cuts real behaviours out of the encoding, which
   is unsound.

4. **Gurobi presolve can return wrong infeasible/unbounded answers on this
   model family.**
   With 16 or more hull cut slopes per neuron, presolve row combination over
   nearly parallel rows produced status 4/5 on a model the point audit proved
   feasible. Presolve=0, NumericFocus=2, and Aggregate=0 all give the correct
   answer. A retry guard now re-solves any infeasible/unbounded face with
   Presolve=0 before the answer is trusted.

### Surprising Findings

- 8 hull slopes helped more than 16: the 16 slope variant tripped the presolve
  artifact before the guard existed.
- The tanh GELU second derivative has two terms with a 0.5 factor each; the
  rebuilt self-test caught a missing factor that would have flipped curvature
  roles in some bands.

### What We Still Don't Know

- Whether the calibrated coefficients transfer to the deployment machine's
  core count and solver thread defaults.
- Behavior on batchnorm and residual GELU networks, which the current task1
  GELU corpus does not exercise.

---

## Recommendation

### Decision: Ship the calibrated coefficients

**Rationale:**

par8_b75_h8 matches all 9 GELU reference labels and all 12 ReLU reference
labels. It has 2x headroom on the tightest budget (task1_3: 7.6 s of 30 s)
and its thinnest verified margin is -3.5e-5 on the hardest true spec
(task1_1). B=50 fails task1_1, B=100 verifies with a thinner margin and
slower builds, and every budget above 100 loses task1_3. The coefficients
are:

| Coefficient | Value | Meaning |
|-------------|-------|---------|
| X1, X2 | +-1.418504008790828 | tanh GELU inflection points, segment split |
| rho_j | max abs g'' / 8 per segment | curvature scale, gap <= rho h^2 |
| segment allocation | (rho w^2)^(1/3) weights | curvature aware piece spread |
| B | 75 per GELU layer | total piece budget, L1 sensitivity weighted |
| k_min, k_cap | 1, 32 | per neuron piece floor and ceiling |
| H | 8 | hull cut slopes plus 1 secant per neuron (18 rows) |
| tangents | 1 per piece | interior tangent point at segment midpoint |
| LINE_EPS | 1e-9 | hull cut relaxation for float safety |
| bound engine | exact MIP min/max, ObjBound only | gap 1e-9, cap 5 s, 8 workers |
| face protocol | 2n faces, stops at face +- 1e-6, witness exit | plus presolve retry guard |
| tolerance | 1e-6 | verified iff every face margin <= 1e-6 |

### If Shipping

- [x] Calibrated coefficients documented
- [ ] Freeze them into the Stage 2 spec via /to-spec
- [ ] Implement encode_network + verify_box via /tdd in a new worktree
- [ ] Re-run this sweep on the deployment machine (10 cores)

---

## Next Steps

| Action | Owner | Due Date |
|--------|-------|----------|
| Freeze calibrated coefficients into the Stage 2 spec | team | 2026-11-29 |
| Implement encode_network + verify_box via TDD in a worktree | team | 2026-11-30 |
| Re-run this sweep on the deployment machine | team | before submission |

---

## Appendix

### Raw Data

- experiments/gelu_calibration/results/final-b75-h8.jsonl (final 21 spec run)
- experiments/gelu_calibration/results/b75-full.jsonl (GELU 9 spec run)
- experiments/gelu_calibration/results/20261128-174503.jsonl (10 config sweep)
- experiments/gelu_calibration/results/probe-budget.jsonl (B=50/75 probe)
- experiments/gelu_calibration/results/relu-baseline.jsonl (ReLU anchor)
- Harness: experiments/gelu_calibration/gelu_tune.py

### Statistical Methodology

- Not applicable: deterministic solver benchmark, no sampling distribution.
- Each record is one exact solve chain; margins are proven solver bounds.
- The budget floor probe brackets the cliff between 50 and 75; finer mapping
  was not needed because 75 clears both hard specs with margin.

### Known Issues

- M1 laptop cores are slower than the deployment target; time caps are set
  per spec from the official budgets.
- Gurobi 12.0.3 presolve can return wrong infeasible or unbounded answers on
  hull-cut-heavy models. The retry guard neutralizes this; it re-solves any
  such face with Presolve=0 before the answer is trusted.

---

*Results documented on 2026-11-28.*
