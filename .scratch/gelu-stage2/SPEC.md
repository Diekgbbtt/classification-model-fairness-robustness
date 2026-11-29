---
artifact: spec
feature: gelu-stage2
created: 2026-11-28
Labels:
  - ready-for-agent
---

# Spec: Stage 2 Network Layer Encoding (ReLU and GELU)

## Problem Statement

The MILP Engine can already turn a Similarity Region into Gurobi constraints.
It cannot yet represent the Encoder Network itself. Task 1 asks whether every
output of the Encoder Network over the Similarity Region stays inside the
Target Box.

Without a network encoding, `task1` cannot answer any specification.
The GELU activation is new to us. ReLU is understood.

A wrong "verified" verdict costs 2.5 points per spec. A wrong "not verified"
verdict costs 0. The engine must therefore never claim "verified" without a
proven bound, and must fail safe to "not verified" whenever anything is
uncertain.

## Solution

Add the network layer encoding to the MILP Engine. The engine walks the real
PyTorch Encoder Network module by module and encodes Linear, ReLU, GELU
(tanh form), BatchNorm, and Residual blocks into the same Gurobi model that
already holds the Similarity Region encoding.

Task 1 is then decided with the two-sided Box Face protocol. The engine
proves all 100 Box Faces with sound dual bounds, or it returns a Witness.
Every coefficient in the encoding was calibrated by experiment on the full
task1 corpus and is frozen by this spec.

Calibration result: one configuration matches all 21 reference labels.
The slowest spec finishes in 12.0 s against its 80 s budget. The thinnest
verified margin is -3.5e-5 on the hardest true spec.

## User Stories

1. As a certification engineer, I want the MILP Engine to encode the Encoder
   Network itself, so that verdicts describe the real network and not only
   the Similarity Region.
2. As a certification engineer, I want each GELU neuron encoded as a valid
   outer relaxation, so that a verified verdict is always sound.
3. As a certification engineer, I want propagated neuron bounds read from
   proven dual bounds only, so that no real behaviour is cut out of the
   encoding.
4. As a certification engineer, I want a bound solve that fails or times out
   to leave the neuron untightened, so that the encoding stays a
   superset of the true network.
5. As a certification engineer, I want the two-sided face stop protocol, so
   that a Box Face proof stops as soon as the dual bound crosses the wall.
6. As a certification engineer, I want an early exit on the first Face
   Violation, so that reference false specs return quickly.
7. As a certification engineer, I want a Witness confirmed on the real
   PyTorch network, so that a witness verdict is always correct.
8. As a certification engineer, I want a presolve retry guard, so that
   solver numerical artifacts on hull-cut-heavy models cannot flip a verdict.
9. As a certification engineer, I want any unexpected solver status to fail
   safe to "not verified", so that the grader never sees a crash.
10. As a certification engineer, I want stable neuron elimination for ReLU,
    so that saturated and dead neurons add no binaries.
11. As a certification engineer, I want GELU envelopes split at the true
    inflection points of the tanh form, so that chord and tangent roles are
    always correct.
12. As a certification engineer, I want chord on the safe side and tangents
    on the other side per piece, so that each row is a valid outer bound.
13. As a certification engineer, I want curvature aware piece allocation
    within a neuron, so that pieces concentrate where the function curves
    most.
14. As a certification engineer, I want a per layer piece budget weighted by
    output sensitivity, so that the hardest true spec verifies inside its
    official budget.
15. As a certification engineer, I want global hull cuts per GELU neuron, so
    that the relaxation stays tight even with few pieces.
16. As a certification engineer, I want hull cut intercepts computed by root
    finding and relaxed by a tiny epsilon, so that float rounding cannot
    make a cut invalid.
17. As a certification engineer, I want BatchNorm folded into an affine row,
    so that the descriptor grammar modifier `bn` works.
18. As a certification engineer, I want Residual blocks encoded as an extra
    equality per neuron, so that the modifiers `res` and `res<a>to<b>` work.
19. As a certification engineer, I want the full descriptor grammar
    supported, so that every current and future spec loads.
20. As a grader runner, I want `task1` to return exactly the verified
    boolean, so that the harness scores us without glue code.
21. As a certification engineer, I want each spec's official time budget
    respected, so that the grader's limits hold on every spec.
22. As a certification engineer, I want the verification margin reported
    with the verdict, so that margin thinness is visible for calibration.
23. As a certification engineer, I want the tolerance applied uniformly as
    "verified iff every face margin is at most the tolerance", so that the
    decision protocol has no special cases.
24. As a maintainer, I want the network walk to dispatch on module types,
    so that a new activation type is one new branch.
25. As a maintainer, I want the region encoding and the network encoding to
    compose in one Gurobi model, so that Stage 1 and Stage 2 share state
    without glue.
26. As a maintainer, I want no parallel intermediate representation of the
    network, so that there is one source of truth.
27. As a maintainer, I want the calibrated coefficients as named constants
    in one place, so that future recalibration is a one-file change.
28. As a maintainer, I want the calibration harness kept in the repo, so
    that coefficient changes are re-validated against the full corpus.
29. As a certification engineer, I want a bound cap per solve, so that one
    wide neuron cannot consume the whole spec budget.
30. As a certification engineer, I want the face loop to use the sound dual
    bound for proving and an incumbent only as a witness candidate, so that
    proofs and witnesses cannot be confused.
31. As a certification engineer, I want the encoder to raise a clear error
    on unsupported activations, so that a missing branch is loud, not silent.
32. As a certification engineer, I want the input variables of the network
    encoding to be the Stage 1 region variables, so that the region and the
    network are joined at the inputs by construction.

## Implementation Decisions

- Stage 2 adds two functions to the MILP Engine and changes nothing in
  Stage 1:
  - `encode_network(net, xp, model) -> NetworkEncoding(outputs)`, where `net`
    is the real Encoder Network, `xp` are the Stage 1 region input variables,
    and `outputs` are the 50 output variables.
  - `verify_box(model, outputs, lb, ub, time_limit, tol) -> Verdict`, where
    `Verdict` carries `verified`, `worst_margin`, `solves_run`, and `status`.
- The walk dispatches on the PyTorch module types: Linear, ReLU, GELU,
  BatchNorm1d, Sequential, ResidualBlock, Flatten. No intermediate
  representation is built.
- GELU is the tanh approximation, matching the deployed activation factory.
  Inflection points X1, X2 = +-1.418504008790828. Global minimum -0.17004
  at x = -0.7524614. These are module constants.
- Each GELU neuron: split its pre-activation interval at the clipped
  inflection points. Each segment gets pieces by curvature aware weights
  (rho times width squared, cube root), rho = max abs second derivative over
  the segment divided by 8.
- Piece budget B = 75 per GELU layer, distributed by L1 output sensitivity
  weighting with cube-root scaling. Per neuron floor 1, ceiling 32.
- Per piece: chord on the safe side for the curvature, tangents on the other
  side, one tangent point at the piece midpoint. Big-M terms come from the
  neuron's propagated bounds.
- Global hull cuts: 1 secant slope plus 8 evenly spaced slopes spanning the
  derivative range, 18 rows per neuron. Intercepts come from exact root
  finding of g minus m times x, relaxed by 1e-9.
- Propagated bounds: exact MIP min/max per pre-activation neuron on a copy
  of the model. Read the dual bound (ObjBound) only, never the incumbent.
  MIP gap 1e-9, per solve cap 5 s, 8 parallel workers. A failed or capped
  solve leaves that side untightened.
- ReLU: standard encoding with stable neuron elimination. Neurons with upper
  bound at most 0 become constants. Neurons with lower bound at least 0 pass
  through. Only unstable neurons get a binary.
- BatchNorm: fold weight, running variance, eps, running mean, and bias into
  one affine row per neuron.
- Residual: one equality per neuron joining the shortcut input and the path
  output.
- Face protocol: 2n solves, one maximize and one minimize per output
  coordinate. Two-sided stops at the Box Face plus the tolerance, with a
  small witness window. Any infeasible, unbounded, or infeasible-or-
  unbounded status is retried once with presolve off before the answer is
  trusted. The retry result is raised if still bad, which fails safe.
- Decision: verified iff all 100 face margins are at most 1e-6 and no time
  cap was hit. A margin above the tolerance with an incumbent becomes a
  Witness. Otherwise the verdict is timeout, which counts as not verified.
- The task1 time budget comes from the specification.
- The calibration harness is the prototype for this spec. Its exact
  arithmetic (curvature segments, tangent and chord construction, hull
  intercepts, bound extraction, face loop) is the reference for the
  production implementation.
- Calibrated constant set, from the experiment record:
  tolerance 1e-6, hull slopes 8, tangents 1, budget 75, k_min 1, k_cap 32,
  bound gap 1e-9, bound cap 5 s, workers 8, hull epsilon 1e-9.

## Testing Decisions

- Tests check external behaviour only: verdicts, margins, and soundness
  properties. No test pokes at internal variable names or row counts of the
  production encoder.
- Primary seam: the Task 1 entry point in main.py. Real specification in,
  verdict boolean out. Assert agreement with the corpus reference labels.
- One lower seam: `encode_network` plus `verify_box` on tiny hand-built
  networks, where the GELU envelope can be checked numerically against
  dense samples of the true function.
- Soundness property tests at the unit seam:
  - Point audit: fix all encoded variables to true network values on
    sampled inputs. Every sample must be feasible. An infeasible sample
    means the encoding is invalid.
  - Propagated bounds must contain the true neuron range on sampled inputs.
  - A verified verdict must come from proven dual bounds, never incumbents.
  - A witness must be a feasible point of the real network outside the
    Target Box.
  - The retry guard must re-solve, never trust, an infeasible or unbounded
    face answer.
- E2E prior art: the differential oracle in the existing e2e walkthrough
  tests. Unit prior art: the Stage 1 similarity region tests.
- The full corpus run stays in the calibration harness as a marked slow test,
  not in the unit suite. One fast real spec (single layer, 30 s budget)
  pins the E2E path inside the normal suite.

## Out of Scope

- The DeepPoly Engine. It is a later stage.
- Tasks 2, 3, and 4: Classifier Network encoding, composed model, training.
- Activations other than ReLU and GELU. The walk raises a clear error for
  SiLU, ReLU6, abs, and minmax.
- Recalibrating coefficients. The values above are frozen. Recalibration is
  a separate experiment with its own results record.
- Deployment machine tuning. The 10 core target gets the same worker count
  initially; a re-run of the sweep there is a follow-up task.

## Further Notes

- Implementation note: `verify_box` takes two additive optional keyword
  arguments beyond the agreed signature. `inputs` passes the region input
  variables so a witness candidate can be extracted as concrete input
  values. `confirm` is a callback that validates a candidate against the
  strict formula and the real network before it is reported as a Witness.
  A rejected candidate fails safe to timeout. The Verdict carries the
  witness inputs for the caller.
- Implementation note: the full corpus run is a pytest slow-marked E2E test.
  Run it with `-m slow`; the default suite stays fast.
- The test corpus was restored to the committed version on 28 Nov at 16:41.
  All calibration used the restored corpus. Earlier results that mention
  task1_5 or task1_9 as GELU specs are invalid.
- The corpus has 9 GELU specs and 12 ReLU specs in task1. Reference labels:
  13 true, 8 false. GELU reference false specs: task1_8, task1_11,
  task1_16, task1_19.
- The presolve artifact is a real Gurobi 12.0.3 behaviour on this model
  family: with 16 or more hull slopes per neuron, presolve returns wrong
  infeasible or unbounded answers on models the point audit proves feasible.
  The 8 slope choice avoids the trigger, and the retry guard neutralizes any
  residual case.
- Experiment record: docs/experiments/gelu-encoding-2026-11-28/EXPERIMENT-RESULTS.md.
  Raw data: experiments/gelu_calibration/results/.
- Implementation happens via TDD in a fresh git worktree, per repo workflow.
