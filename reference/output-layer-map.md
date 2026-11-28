# Output Encoding and Decision Protocol Dependency Map

This document maps the parts of the Task 1 output layer and decision rule.
Every part that needs the unbuilt network layer is marked **Blocked**.
Every part that relies on an unverified assumption about neuron bounds is also marked **Blocked**.
Only parts that can be built and tested right now with zero assumptions are marked **Free**.

---

## 1. Why the Earlier "Minimize Sum of Violations" Draft Was Wrong

In Task 1, the target is a 50-dimensional box with lower walls `lb_0 .. lb_49` and upper walls `ub_0 .. ub_49`.
The box has 100 flat walls (faces): 50 upper walls and 50 lower walls.
For every network output coordinate `z_j` (where `j` goes from 0 to 49):
- `z_j - ub_j` measures how far `z_j` escapes above upper wall `j`.
- `lb_j - z_j` measures how far `z_j` escapes below lower wall `j`.
- If both numbers are `<= 0` for all 50 coordinates, the output sits inside the target box.
- If any of the 100 numbers is `> 0`, the output has escaped the target box.

Task 1 asks: does **every** valid input `x'` stay inside the target box?
To test this with optimization, the solver must try to **push the output outside the box as far as possible**.
That means we must **maximize** the escape across all inputs `x'` in the region and across all 100 box walls.

An earlier chat draft proposed adding variables `v_j >= z_j - ub_j`, `v_j >= lb_j - z_j`, `v_j >= 0` and **minimizing** `v_0 + ... + v_49`.
That fails for two reasons:
1. If you **minimize** the escape over the input region, the solver simply picks `x' = x_orig`.
   At `x_orig`, the output is already inside the box, so the minimum escape is `0`.
   Minimizing checks if *at least one* input stays inside the box, not if *every* input stays inside the box.
2. If you try to **maximize** `v_j` when the only constraints are `v_j >= z_j - ub_j`, nothing caps `v_j` from above.
   The solver can set `v_j` to infinity without moving `z_j` at all.

There are only two valid ways to maximize the box escape using linear constraints:
1. **Way 1 - Check one wall at a time (up to 100 simple solves)**:
   For wall 1, ask Gurobi to maximize `z_0 - ub_0`.
   For wall 2, ask Gurobi to maximize `lb_0 - z_0`, and so on across the 100 walls.
   Each solve uses a plain linear objective with no extra binary switches and no big-M numbers.
2. **Way 2 - Combine all 100 walls into one solve using 100 binary switches (Lesson 1 style)**:
   Add one variable `V`, 100 binary switches `wup_j, wdn_j` that sum to 1, and 100 big-M rows:
   `V <= z_j - ub_j + M * (1 - wup_j)` and `V <= lb_j - z_j + M * (1 - wdn_j)`.
   When a switch is `0`, `M` must be large enough to turn that wall's row off.
   Knowing a safe, finite `M` requires knowing the minimum and maximum possible range of every output `z_j` from the network layer.

---

## 2. Software Seams

```
SimilarityRegion ──encode_region──▶ RegionEncoding(xp, guards, strict_rows)
                                           │
                                           ├──► [Network Layer (BLOCKED)] ──seam A──▶ zp: 50 Gurobi variables
                                           │
                                           ▼
                                    [Seam B: Output + Decision Protocol Layer] ◀──── TargetBox(lb, ub)
                                           │
                                           ▼
                                    [Seam C: task1(spec) -> True / False]
```

- **Seam A (Network Layer to Output Layer)**:
  Hands over `zp`, the tuple of 50 Gurobi variables representing the network outputs `z_0 .. z_49`.
- **Seam B (Output + Region to Decision Protocol)**:
  Combines the Gurobi solve result, `RegionEncoding.strict_rows` (for strict `<` or `>` boundary checks from Lesson 2), and a direct forward run of the actual PyTorch network.
- **Seam C (Decision Protocol to `task1`)**:
  Returns `True` ("verified") only when proven safe, and `False` ("not verified") otherwise.

---

## 3. Component Classification: Free vs Blocked

### Free Components (Can be built and tested right now with zero assumptions)

| ID | Component | What it takes in | Why it is Free |
|---|---|---|---|
| **F1** | **Target Box (`TargetBox`)** | `spec.input.target` (100 numbers: 50 `lb`, 50 `ub`) | Plain Python dataclass. Checks that all 100 numbers are finite and `lb_j <= ub_j` for each coordinate. |
| **F2** | **Solver Status & Verdict Rule (Findings R5, R6)** | Gurobi status code, best candidate value, optimistic ceiling, tolerance | Pure decision logic over numbers and status codes. Needs no network layer. |
| **F3** | **Real-Network Counterexample Checker** | Candidate input `x*`, actual PyTorch network, compiled region, `TargetBox` | Plugs `x*` into the region rules and runs the real network on `x*` to check if the output truly escapes the box. |
| **F4** | **Strict-Wall Margin Re-solve (Finding R7)** | Gurobi model, `RegionEncoding.strict_rows`, candidate `x*`, small step `tau` | Uses only `xp` and `strict_rows` from `encoder.py` (already built in Lesson 2). Pulls `x <= c` back to `x <= c - tau` when `x*` lands dead on `c`. |
| **F5** | **One-Wall-at-a-Time Objective Runner** | Gurobi model, 50 output variables `zp`, `TargetBox` | Sets the objective to maximize `z_j - ub_j` or `lb_j - z_j` directly. Needs no big-M constants and no neuron bounds. |

### Blocked Components (Wait on the network layer or neuron-bound assumptions)

| ID | Component | What it is waiting on | Why it is Blocked |
|---|---|---|---|
| **B1** | **100-Switch Single-Solve Encoding (`wup_j`, `wdn_j`)** | Output neuron ranges `[z_lb, z_ub]` from network bound propagation | The big-M rows `V <= z_j - ub_j + M * (1 - wup_j)` need a valid `M`. Guessing `M` without propagated neuron bounds is an unverified assumption. |
| **B2** | **Pre-Skipping Safe Box Walls** | Output neuron ranges `[z_lb, z_ub]` from network bound propagation | To skip a wall before calling Gurobi, Stage 3 bound propagation must first prove that `z_j` can never reach `ub_j` or `lb_j`. |
| **B3** | **Capping Auxiliary Escape Variables** | Output neuron ranges `[z_lb, z_ub]` from network bound propagation | Setting a finite `.ub` on any extra escape variable requires knowing how far `z_j` can possibly move. |
| **B4** | **Task 3 Classifier Output Layer** | Full MILP encoding of both encoder and classifier networks | Requires chaining the 50 encoder outputs into the classifier network. |
| **B5** | **Full `task1(spec)` Wiring** | Network encoding module (`encode_network`) | Connecting `xp` (inputs) to real `zp` (network outputs) inside Gurobi requires the affine, ReLU, and GELU layer builders. |
