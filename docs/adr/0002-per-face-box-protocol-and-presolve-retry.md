# Per-Face Box Verification Protocol and Presolve Retry Guard

Status: accepted

We verify the 50-dimensional Target Box by solving up to 100 plain linear objectives (`maximize z_j` against `ub_j` and `minimize z_j` against `lb_j`) on one shared Gurobi model instead of adding 100 face-binary switches (`wup_j, wdn_j`).
Any face solve returning `INFEASIBLE`, `INF_OR_UNBD`, or `UNBOUNDED` is retried once with `Presolve = 0`, and if still not resolved, fails safe to `Verdict(verified=False, status="timeout")`.

## Context and Trade-offs

1. **Why 100 linear face solves instead of 100 binary switches**:
   - The 100-switch big-M encoding (`V <= z_j - ub_j + M * (1 - wup_j)`) requires propagated output bounds `[z_lb, z_ub]` to compute valid big-M values and weakens the LP relaxation by allowing all 100 switches to sit at `0.01` simultaneously (`0.99 * M` slack on every wall).
   - Attacking one wall at a time needs zero new binary variables, zero big-M constants, stops each wall early via `BestBdStop = rhs +/- tol` and `BestObjStop = rhs +/- (tol + 1e-5)`, and exits the 100-wall loop immediately on the first uncertifiable wall or confirmed Witness.

2. **Why `INFEASIBLE` on a face solve is a Presolve bug, never a verified proof**:
   - `encode_region` verifies before solving that `x_orig` satisfies the input region, and maximizing or minimizing `z_j` adds zero constraints.
   - Therefore, `(x_orig, f(x_orig))` is always feasible on every face solve; the model is never genuinely infeasible or unbounded.
   - In Gurobi 12.0.3, narrow GELU neurons (such as `g185` on `task1_1.toml` with pre-activation width `0.000952`) produce parallel hull cuts separated by `7.36e-8` (`< FeasibilityTol = 1e-6`) and neighboring hull slopes differing by `3.53e-5`.
   - Gurobi's Presolve `Aggregate` pass treats the `7.36e-8` sandwich as an equality, substitutes `g185_z` into neighboring rows, and divides by the `3.53e-5` slope difference, amplifying rounding error by `28,355x` (`~0.0021 > 0.000952`) and falsely concluding `INFEASIBLE` (status 3) or `INF_OR_UNBD` (status 4).
   - Retrying with `Presolve = 0` disables algebraic variable aggregation and solves the original well-scaled rows directly.
   - If the retry still fails to produce a valid bound, `verify_box` returns `Verdict(verified=False, status="timeout")` so `task1()` never claims an unsound `verified` and never crashes the grader.
