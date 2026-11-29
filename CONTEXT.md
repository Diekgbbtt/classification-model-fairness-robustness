# RTAI Individual Fairness Verification

Exact and sound verification of neural network individual fairness properties over logical input similarity regions.

## Language

### Networks and Verification Engines

**Encoder Network**:
The first neural network `f` under verification, which maps an input individual `x'` to a 50-dimensional output vector `z'`.
_Avoid_: Encoder (alone, when confused with the MILP code), model

**Classifier Network**:
The second neural network `h` in Tasks 2 and 3, which maps a 50-dimensional vector `z'` to 2 class scores.
_Avoid_: Decoder, head

**MILP Engine**:
Our verification code that translates the formula, the network, and the target box into a Gurobi Mixed-Integer Linear Program.
_Avoid_: Encoder, solver (Gurobi is the solver; the MILP engine builds and runs the model)

**DeepPoly Engine**:
The fast approximation engine that pushes interval ranges and linear bounds layer by layer without 0/1 branching.
_Avoid_: Decoder, relaxation solver

### Input Similarity Region

**Reference Individual (`x_orig`)**:
The fixed starting input vector `x` from the specification around which similar inputs `x'` are defined.
_Avoid_: Clean sample, center point, base input

**Similarity Region**:
The set of all inputs `x'` that satisfy both clauses of the specification formula around `x_orig`.
_Avoid_: Perturbation box, epsilon ball, input space

**Guard**:
An integer ID and its 0/1 binary switch variable `y_g` in Gurobi that turns a disjunction (`Or`) branch on when `y_g = 1`.
_Avoid_: Tag, branch flag, selector

**Scope**:
One valid chain of guards from the top of an `Or` tree down to a branch, representing all constraints active together along that branch.
_Avoid_: Branch union, overlay dict

**Prefix Scope**:
The parent scope above a guarded constraint, whose bounds determine the smallest valid big-M number needed to turn that constraint off when its guard is `0`.
_Avoid_: Global scope (when nested `Or` branches exist)

### Output Property and Decision Protocol

**Target Box**:
The 50-dimensional box `[lb, ub]` in output space within which every output `z' = f(x')` must stay for Task 1 to be verified.
_Avoid_: Output region, latent bounds (which mean the propagated neuron ranges from Stage 3)

**Box Face**:
One of the 100 flat walls of the Target Box: either an upper wall `z_j = ub_j` or a lower wall `z_j = lb_j` for coordinate `j` in `0..49`.
_Avoid_: Output bound, side, constraint

**Face Violation**:
How far an output coordinate `z_j` pokes past a Box Face: `z_j - ub_j` for an upper wall, or `lb_j - z_j` for a lower wall.
_Avoid_: Loss, error, residual

**Dual Ceiling (`ObjBound`)**:
The solver's optimistic upper bound on the Face Violation from the LP relaxation, which no real 0/1 switch assignment can ever exceed.
_Avoid_: Best objective, primal value

**Incumbent (`ObjVal`)**:
The best real 0/1 switch assignment found so far by Gurobi during a solve, treated only as a candidate until checked on the real network.
_Avoid_: Dual bound, proof

**Witness**:
A concrete input `x*` confirmed by plugging it into the true formula and the real PyTorch network to land outside the Target Box.
_Avoid_: Incumbent (which is a Gurobi variable assignment before we check it on the real network), adversarial example

**Verdict**:
The structured outcome of `verify_box`, recording `verified` (`True` or `False`), `worst_margin`, `solves_run`, `status` (`"verified"`, `"witness"`, or `"timeout"`), and any confirmed `witness`.
_Avoid_: Raw boolean, solver status code

### Solver Behaviour

**Presolve Retry Guard**:
The rule that re-solves a Box Face with `Presolve = 0` when the first solve returns `INFEASIBLE`, `INF_OR_UNBD`, or `UNBOUNDED`.
The guard is sound because `x_orig` and its true network output stay feasible on every face, so a bad status is never a real proof.
_Avoid_: Fallback hack, retry loop

**Presolve False Alarm**:
A wrong `INFEASIBLE` or `INF_OR_UNBD` status from the Gurobi 12.0.3 Presolve `Aggregate` pass on narrow GELU rows.
The pass treats a `7.36e-8` parallel-cut sandwich as an equality, divides by a `3.53e-5` slope difference, and amplifies rounding error.
_Avoid_: Real infeasibility, solver crash

**Sticky Presolve Fallback**:
A measured but unbuilt speed option that keeps `Presolve = 0` for the rest of one `verify_box` call after the first successful retry, then restores it once.
It cuts the `task1_16` solve count from 164 to about 83 and changes no verdict.
_Avoid_: Presolve cache, permanent disable

**Verification Accuracy Trade-off**:
The rule that a change to the decision path must keep every verdict identical, and that speed work waits until the proof path is stable.
The sticky fallback is the current example: it is measured, documented, and deferred to a dedicated cycle.
_Avoid_: Performance tuning, optimisation pass
