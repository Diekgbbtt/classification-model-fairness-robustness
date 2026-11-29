# Assertions - work-item "Similarity Region Compiler and MILP Encoder (Phase 1-2)"

**Source:** `reference/region-design.html`, `samples/formula_specifications.md`
**Seams under assertion:**
- **Seam 1 (`region.py`)**: `SimilarityRegion`, `BoundClause`, `NormBudget`, `DisjunctionBranches` construction invariants and derived views (`global_bounds`, `scope_bounds`, `scope_budgets`, `path_to`, `free_categorical_blocks`).
- **Seam 2 (`compiler.py`)**: `compile_region(formula, x_orig, continuous_features, categorical_features) -> SimilarityRegion`.
- **Seam 3 (`encoder.py`)**: `encode_region(region, model) -> RegionEncoding(xp, guards, strict_rows)` and persisted `.lp` model artifact.

---

## Contract predicates (integration)

### C1
- **id**: `C1`
- **seam**: `compile_region` (`compiler.py`) -> `SimilarityRegion` (`region.py`)
- **delivery semantic**: `success`
- **input**: Formula `"(||x[0:2] - x_orig[0:2]||_inf <= 1.0 ∧ x[2:4] = x_orig[2:4]) ∧ (||x[0:1] - x_orig[0:1]||_inf <= 0.25)"`, `x_orig=(0.5, -0.5, 1.0, 0.0)`, `continuous_features=(0, 1)`, `categorical_features=((2, 3),)`.
- **observable**: Returns frozen `SimilarityRegion` with `n=4`, `len(bound_clauses)=4` (fusing the two non-strict bounds on index `0` into `BoundClause(0, 0.25, 0.75, ())`), `global_bounds() == ((0.25, 0.75), (-1.5, 0.5), (1.0, 1.0), (0.0, 0.0))`, and `free_categorical_blocks() == ()`.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c1_success_fuses_bounds_and_pins_equalities`

### C2
- **id**: `C2`
- **seam**: `compile_region` (`compiler.py`) -> `SimilarityRegion` (`region.py`) -> `encode_region` (`encoder.py`)
- **delivery semantic**: `empty-valid`
- **input**: AST `And(parse_formula("(||x[0:1] - x_orig[0:1]||_inf <= 1.0) ∧ ((x[0] >= 0.5 ∧ x[0] <= -0.5) ∨ (x[0] >= -0.2 ∧ x[0] <= 0.2))"), True_())`, `x_orig=(0.0,)`, `continuous_features=(0,)`, `categorical_features=()`.
- **observable**: Contradictory branch `1` splits into two one-sided `BoundClause`s `(lb=0.5, ub=None)` and `(lb=None, ub=-0.5)` so leaf `lb <= ub` holds while `scope_bounds((1,)) == ((0.5, -0.5),)` represents an empty scope (`lb > ub`). `encode_region` succeeds because `x_orig` satisfies branch `2`, and forcing `y_1 = 1` in Gurobi yields `GRB.INFEASIBLE` while forcing `y_2 = 1` yields `GRB.OPTIMAL` with `xp_0 in [-0.2, 0.2]`.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c2_empty_valid_contradictory_branch_and_true_literal`

### C3
- **id**: `C3`
- **seam**: `BoundClause`, `NormBudget`, `DisjunctionBranches`, `SimilarityRegion` (`region.py`)
- **delivery semantic**: `malformed`
- **input**: Construction calls with non-finite floats (`inf`, `nan`), `lb > ub` on a single clause, `bool` guard id (`True`), duplicate guard ids across groups (R2), dropped ancestor guard in `guards` tuple (R3), cyclic group parent chain, overlapping categorical blocks, and sibling scope query `scope_bounds((1, 2))` (R1).
- **observable**: Each malformed call raises `ValueError` or `TypeError` at construction or query time; zero invalid `SimilarityRegion` instances or cross-guard intersections can be produced.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c3_malformed_region_and_view_invariants`

### C4
- **id**: `C4`
- **seam**: `compile_region` (`compiler.py`)
- **delivery semantic**: `malformed`
- **input**: Formulas with (a) norm over categorical slice `||x[1:3] - x_orig[1:3]||_inf <= 0.5` where index `2` is categorical, (b) mismatched difference slice `||x[0:2] - x_orig[1:3]||_inf <= 0.5`, (c) `x[0] != 0.5`, and (d) `¬(x[0] <= 0.5)`.
- **observable**: Cases (a) and (b) raise `ValueError`; cases (c) and (d) raise `NotImplementedError`.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c4_malformed_formula_patterns_rejected`

### C5
- **id**: `C5`
- **seam**: `SimilarityRegion` (`region.py`) -> `encode_region` (`encoder.py`)
- **delivery semantic**: `malformed`
- **input**: Four invalid regions passed to `encode_region`: (a) `x_orig=(0.5, 0.5)` not one-hot on categorical block `(0, 1)`, (b) `x_orig=(0.0,)` outside global bound `[0.5, 1.0]`, (c) `x_orig=(0.0,)` sitting on strict boundary `x[0] < 0.0` (`closed_strict=True`), (d) `x_orig` violating all disjunction branches (R4), and (e) continuous feature `0` with `ub=None` in prefix scope (R8 infinite big-M).
- **observable**: Every call raises `ValueError` before `model.optimize()` is invoked.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c5_malformed_encode_region_preconditions_r4_r8`

### C6
- **id**: `C6`
- **seam**: `compile_region` (`compiler.py`) -> `encode_region` (`encoder.py`)
- **delivery semantic**: `duplicate-idempotent`
- **input**: Formula repeating identical non-strict bounds, identical strict bounds `x[0] < 0.3 ∧ x[0] < 0.3`, identical L1 budgets `||x[0:2] - x_orig[0:2]||_1 <= 0.4 ∧ ||x[0:2] - x_orig[0:2]||_1 <= 0.4`, and a guarded equality `x[0:1] = x_orig[0:1]` inside branch `1` (which emits both upper and lower pin rows sharing base name `pin_i0_eq_0_g1`).
- **observable**: Duplicate clauses and budgets collapse to `1` non-strict clause per index, `1` strict clause, and `1` `NormBudget`; the two guarded pin rows receive distinct names `pin_i0_eq_0_g1` and `pin_i0_eq_0_g1#2` (R12).
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c6_duplicate_idempotent_clauses_budgets_and_name_suffixes`

### C7
- **id**: `C7`
- **seam**: `compile_region` (`compiler.py`) -> `SimilarityRegion` (`region.py`)
- **delivery semantic**: `degradation`
- **input**: Formula with bare unparenthesized atom branches in a 4-way disjunction (`test_cases/task3/task3_7.toml`) and a single-branch `Or` node `Or(Cmp("<=", Var("x[0:1]"), Float(0.5)), True_())`.
- **observable**: `task3_7.toml` compiles into `1` `DisjunctionBranches(guards=(1, 2, 3, 4), parent=None)` without losing any bare-atom branch; a 1-element flattened `Or` degrades cleanly to the inner branch with `0` spurious `DisjunctionBranches`.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c7_degradation_bare_atom_branches_and_single_branch_or`

### C8
- **id**: `C8`
- **seam**: `compile_region` (`compiler.py`) -> `SimilarityRegion` (`region.py`)
- **delivery semantic**: `ordering`
- **input**: Pair of formulas with reversed comparison operands (`0.4 >= ||x[0:2] - x_orig[0:2]||_inf`, `0.2 > x[0]`, `x_orig[2:4] = x[2:4]`) versus canonical left-to-right operands, plus nested `Or` inside `Or`.
- **observable**: Both operand orderings yield identical `global_bounds()`, `scope_bounds((1,))`, and `strict_clauses`; nested guard tuples always appear in outermost-first root-to-node order `path_to(g)`.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c8_ordering_reversed_operands_and_guard_chain_order`

### C9
- **id**: `C9`
- **seam**: `SimilarityRegion.scope_bounds` (`region.py`) -> `encode_region` (`encoder.py`)
- **delivery semantic**: `success`
- **input**: Nested disjunction region with `n=1`, `x_orig=(0.5,)`, global `[0.0, 2.0]`, parent branch `1` tightening `x[0] <= 1.0`, child branch `(1, 3)` tightening `x[0] <= 0.6`, child branch `(1, 4)` tightening `x[0] >= 0.4`, and sibling parent branch `2` tightening `x[0] >= 0.5`; plus guarded L1 budget `epsilon=0.3` under branch `1` and guarded L2 budget `epsilon=0.4` under branch `2`.
- **observable**: For child clause `x[0] <= 0.6` at `guards=(1, 3)`, the big-M row in Gurobi is `xp_0 + 1.4 y_1 + 0.4 y_3 <= 2.4` (`M_1 = 2.0 - 0.6 = 1.4` from prefix `()`, `M_3 = 1.0 - 0.6 = 0.4` from prefix `(1,)`), proving R9 (prefix-scope M computation). Under `y_1 = 1` the L1 row caps the delta sum at `0.3`; under `y_2 = 1` the L1 row is vacuous and the L2 row caps the delta sum between `sqrt(2)*0.4` and `sqrt(2)*0.4*(1+1e-3)`. The model stays pure MILP: `NumQConstrs == 0` and `NumGenConstrs == 0`.
- **yields**: `tests/integration/test_similarity_region_contracts.py::test_c9_prefix_scope_big_m_on_nested_disjunction_and_guarded_budgets_r9`

---

## Walkthrough predicates (end-to-end)

### E1
- **id**: `E1`
- **grounds**: Level 1 & 2 flat continuous $L_\infty$ refinement and pinned categorical equalities (`samples/formula_specifications.md`, `test_cases/task1/task1_0.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_0.toml")` -> `compile_region` -> `encode_region`.
- **input**: `test_cases/task1/task1_0.toml` (`n=14`, `continuous_features=[0,1,2,3,4]`, `categorical_features=[[5,6],[7,8],[9,10],[11,12,13]]`, `formula="(||x[0:5] - x_orig[0:5]||_inf ≤ 1 ∧ x[5:7] = x_orig[5:7] ∧ x[7:9] = x_orig[7:9] ∧ x[9:11] = x_orig[9:11] ∧ x[11:14] = x_orig[11:14]) ∧ (||x[0:5] - x_orig[0:5]||_inf ≤ 0.4505)"`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and filesystem `.lp` persistence (`task1_0.lp`).
- **path**: `parse_testcase` loads TOML -> `compile_region` parses AST, fuses Clause 1 ($\pm 1.0$) and Clause 2 ($\pm 0.4505$) on indices `0..4`, pins indices `5..13` -> `SimilarityRegion.__post_init__` validates -> `encode_region` verifies `x_orig`, creates 14 continuous variables `xp_0..xp_13` with exact global bounds, writes `task1_0.lp`.
- **terminal**: `len(region.bound_clauses) == 14`, `region.norm_budgets == ()`, `region.branch_groups == ()`, `region.free_categorical_blocks() == ()`, `model.NumVars == 14`, `model.NumBinVars == 0`, `model.NumConstrs == 0`, `model.NumQConstrs == 0`.
- **observed**: Persisted `task1_0.lp` read back from disk contains `Bounds` section for `xp_0..xp_13`; Gurobi min/max solves on each `xp_i` return `x_orig[i] - 0.4505` and `x_orig[i] + 0.4505` for `i in 0..4` and `x_orig[i]` for `i in 5..13`.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e1_walkthrough_level1_task1_0`

### E2
- **id**: `E2`
- **grounds**: Level 3 free categorical blocks (`samples/formula_specifications.md`, `test_cases/task1/task1_14.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_14.toml")` -> `compile_region` -> `encode_region`.
- **input**: `test_cases/task1/task1_14.toml` (`n=14`, `categorical_features=[[5,6],[7,8],[9,10],[11,12,13]]`, blocks `[5,6]` and `[9,10]` omitted from equality clauses).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and filesystem `.lp` persistence (`task1_14.lp`).
- **path**: `parse_testcase` -> `compile_region` emits `10` fused `BoundClause`s (indices `0..4`, `7..8`, `11..13`), leaving `(5, 6)` and `(9, 10)` unpinned -> `region.free_categorical_blocks()` derives `((5, 6), (9, 10))` from `global_bounds()` `(0.0, 1.0)` -> `encode_region` creates `4` `GRB.BINARY` variables (`xp_5, xp_6, xp_9, xp_10`), `10` `GRB.CONTINUOUS` variables, and `2` one-hot sum rows (`grp_cat1_sum1`, `grp_cat2_sum1`).
- **terminal**: `len(region.bound_clauses) == 10`, `region.free_categorical_blocks() == ((5, 6), (9, 10))`, `model.NumVars == 14`, `model.NumBinVars == 4`, `model.NumConstrs == 2`, `model.NumQConstrs == 0`.
- **observed**: Persisted `task1_14.lp` contains `grp_cat1_sum1: xp_5 + xp_6 = 1` and `grp_cat2_sum1: xp_9 + xp_10 = 1` and `Binaries` section `xp_5 xp_6 xp_9 xp_10`; live Gurobi solves confirm `xp_5 + xp_6 == 1.0`, `max(xp_5 - xp_6) == 1.0`, `min(xp_5 - xp_6) == -1.0`, and `xp_7 == x_orig[7]`.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e2_walkthrough_level3_free_categoricals_task1_14`

### E3
- **id**: `E3`
- **grounds**: Level 5 feature-dependent threshold disjunction with strict inequality closure (`samples/formula_specifications.md`, `test_cases/task1/task1_4.toml`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_4.toml")` -> `compile_region` -> `encode_region`.
- **input**: `test_cases/task1/task1_4.toml` (`n=35`, `continuous_features=[0,1,2,34]`, threshold disjunction `x[0] < 1.0187` vs `x[0] >= 1.0187`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and filesystem `.lp` persistence (`task1_4.lp`).
- **path**: `parse_testcase` -> `compile_region` creates `35` global `BoundClause`s, `DisjunctionBranches(guards=(1, 2), parent=None)`, `5` guarded non-strict `BoundClause`s, and `1` guarded strict closure `BoundClause(0, None, 1.0187, (1,), True)` -> `encode_region` creates `35` `xp` vars, `2` guard binaries `y_1, y_2`, `1` `grp_1_sum1` row, `9` non-strict big-M rows, and `1` strict closure row `bnd_i0_le_1.0187_cl_g1`.
- **terminal**: `len(region.bound_clauses) == 41`, `region.branch_groups == (DisjunctionBranches(guards=(1, 2), parent=None),)`, `model.NumVars == 37`, `model.NumBinVars == 2`, `model.NumConstrs == 11`, `len(enc.strict_rows) == 1`.
- **observed**: Reading `model.getRow(enc.strict_rows[0][1])` and `RHS` from Gurobi yields `xp_0 + 1.0110178030014038 y_1 <= 2.0297178030014038`; live Gurobi solves under `y_1=1` and `y_2=1` confirm exact branch overlays `[0.8533178, 1.0187]` and `[1.0187, 2.0297178]` on `xp_0`.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e3_walkthrough_level5_threshold_disjunction_task1_4`

### E4
- **id**: `E4`
- **grounds**: Level 4 & 5 guarded categorical equality inside a disjunction branch (`test_cases/task1/task1_18.toml`, Finding R8 prevention via Q1 categorical domain `[0.0, 1.0]`).
- **entry seam**: `parse_testcase("test_cases/task1/task1_18.toml")` -> `compile_region` -> `encode_region`.
- **input**: `test_cases/task1/task1_18.toml` (`n=14`, block `[5, 6]` unpinned in Clause 1, pinned via `x[5:7] = x_orig[5:7]` with `x_orig[5:7] = [0.0, 1.0]` inside branch `1` only).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and filesystem `.lp` persistence (`task1_18.lp`).
- **path**: `parse_testcase` -> `compile_region` leaves `(5, 6)` unpinned globally and emits guarded pin clauses `BoundClause(5, 0.0, 0.0, (1,))` and `BoundClause(6, 1.0, 1.0, (1,))` -> `global_bounds()` gives `(0.0, 1.0)` on `5, 6` -> `encode_region` makes `xp_5, xp_6` binary with `grp_cat1_sum1` and emits finite big-M pin rows `pin_i5_eq_0_g1`, `pin_i5_eq_0_g1#2`, `pin_i6_eq_1_g1`, `pin_i6_eq_1_g1#2`.
- **terminal**: `len(region.bound_clauses) == 19`, `region.free_categorical_blocks() == ((5, 6),)`, `model.NumVars == 16`, `model.NumBinVars == 4`, `model.NumConstrs == 14`, `len(enc.strict_rows) == 1`.
- **observed**: Live Gurobi solve under `y_1=1` forces `(xp_5, xp_6) == (0.0, 1.0)`; under `y_2=1`, `(xp_5, xp_6)` reaches both `(1.0, 0.0)` and `(0.0, 1.0)`.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e4_walkthrough_guarded_categorical_pin_task1_18`

### E5
- **id**: `E5`
- **grounds**: Level 6 $L_1$ similarity norm budget and epigraph encoding (`samples/formula_specifications.md`, `test_cases/task1/task1_11.toml`, Finding R11).
- **entry seam**: `parse_testcase("test_cases/task1/task1_11.toml")` -> `compile_region` -> `encode_region`.
- **input**: `test_cases/task1/task1_11.toml` (`n=14`, `||x[1:3] - x_orig[1:3]||_1 <= 0.5342`, `x[0:1] = x_orig[0:1]`, `x[3:5] = x_orig[3:5]`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and filesystem `.lp` persistence (`task1_11.lp`).
- **path**: `parse_testcase` -> `compile_region` emits `NormBudget(indices=(1, 2), epsilon=0.5342, p=1.0, guards=())` and tightens `global_bounds()` on indices `1, 2` to `x_orig[i] +- 0.5342` -> `encode_region` creates epigraph auxiliaries `t_1_1, t_1_2` with `LB=0.0, UB=0.5342`, `4` epigraph rows, and `1` budget row `l1_k1_le_0.5342`.
- **terminal**: `len(region.bound_clauses) == 14`, `len(region.norm_budgets) == 1`, `model.NumVars == 16`, `model.NumBinVars == 0`, `model.NumConstrs == 5`, `model.NumQConstrs == 0`.
- **observed**: `m.getVarByName("t_1_1").UB == 0.5342` and `m.getVarByName("t_1_2").UB == 0.5342`; maximizing `(xp_1 - x_orig[1]) + (xp_2 - x_orig[2])` in Gurobi returns `0.5342`, and minimizing returns `-0.5342`.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e5_walkthrough_level6_l1_budget_task1_11`

### E6
- **id**: `E6`
- **grounds**: Level 6 $L_2$ Euclidean similarity norm budget with a strictly MILP outer approximation (`samples/formula_specifications.md`, `test_cases/task3/task3_5.toml`, Finding R14).
- **entry seam**: `parse_testcase("test_cases/task3/task3_5.toml")` -> `compile_region` -> `encode_region`.
- **input**: `test_cases/task3/task3_5.toml` (`n=104`, `||x[0:6] - x_orig[0:6]||_2 <= 2.79316` fused with `||x[0:6] - x_orig[0:6]||_inf <= 6.07737`, all 98 categorical features pinned by equality).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`) and filesystem `.lp` persistence (`task3_5.lp`).
- **path**: `parse_testcase` -> `compile_region` emits `NormBudget(indices=(0, 1, 2, 3, 4, 5), epsilon=2.79316, p=2.0, guards=())` and tightens `global_bounds()` on `0..5` to `x_orig[i] +- 2.79316` -> `encode_region` normalizes each delta to `u_i = (xp_i - x0_i)/epsilon`, adds epigraph variables `s_i` with tangent rows over the `_L2_SEGMENTS` grid of `[-1, 1]`, and closes with `l2_k1_le_2.79316: sum s_i <= 1`.
- **terminal**: `len(region.bound_clauses) == 104`, `len(region.norm_budgets) == 1`, `model.NumVars == 116` (`104` xp + `6` u + `6` s), `model.NumConstrs == 6*(1 + _L2_SEGMENTS + 1) + 1`, `model.NumQConstrs == 0`, `model.NumGenConstrs == 0`.
- **observed**: Persisted `task3_5.lp` contains `l2_k1_le_2.79316` and tangent rows such as `l2_k1_tan_i0_b0`; live Gurobi solves return exactly `+-epsilon = +-2.79316` on every axis direction, and between `sqrt(6)*2.79316` and `sqrt(6)*2.79316*(1+1e-3)` for the diagonal direction, confirming the outer approximation is a sound superset of the ball.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e6_walkthrough_level6_l2_budget_task3_5`

### E7
- **id**: `E7`
- **grounds**: Full-corpus 51-specification end-to-end compilation, encoding, persistence, construct invariants, and cross-construct relationship rules (`test_cases/task1/*.toml`, `test_cases/task3/*.toml`, `test_cases/task4/*.toml`).
- **entry seam**: `parse_testcase(path)` across all 51 TOML specifications -> `compile_region` -> `encode_region` -> in-memory registry and disk `.lp` persistence directory.
- **input**: All `21` specs in `test_cases/task1/`, all `20` specs in `test_cases/task3/`, and all `10` specs in `test_cases/task4/` (using sample `X[0]` from each spec's `dataset_path`).
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`), NumPy `.npz` dataset loader, and filesystem `.lp` persistence directory.
- **path**: Iterates over all 51 specs -> compiles each into `SimilarityRegion` -> encodes each into a `gp.Model` -> stores all 51 `(SimilarityRegion, RegionEncoding, gp.Model)` entries in the in-memory registry and writes 51 `.lp` files to disk -> verifies all relationship rules on every entry (scope containment R1, pin variable/row identity, free-vs-pinned categorical partition, prefix big-M equality R9, strict-row 1-to-1 handle mapping R7, $L_1$/$L_2$ variable and constraint structure R11/R14, the MILP-only structure check `NumQConstrs == 0` and `NumGenConstrs == 0`, and Gurobi feasibility when `xp` is pinned to `x_orig` R4).
- **terminal**: `len(registry) == 51` (`21` task1 + `20` task3 + `10` task4), `51` non-empty `.lp` files persisted on disk, `102` Gurobi solves (`51` pinned at `x_orig` + `51` unpinned regional optimizations) all returning `GRB.OPTIMAL`, `0` invariant or relationship violations.
- **observed**: Every persisted `.lp` file parses and contains matching variable and constraint counts; every relationship assertion passes across all 51 specs.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e7_full_corpus_51_specs_registry_persistence_and_relationship_rules`

### E8
- **id**: `E8`
- **grounds**: Differential oracle between the MILP region encoding and an independent DL2 resolver (`tests/e2e/formula_oracle.py`).
- **entry seam**: `parse_testcase(path)` -> `compile_region` -> `encode_region` -> point-by-point feasibility probe, all 51 specs.
- **input**: Per spec, `1 +` up to `2 * n_continuous` box-face points plus `100` deterministic random points (local perturbations near `x_orig`, uniform draws over the global box, re-randomised one-hot draws over every categorical block, including pinned blocks). Seed `20261128`, generator `random.Random`.
- **live edge**: Local Gurobi Optimizer (`gurobipy 12.0.3`); each probe fixes every `xp_i` to the sample and solves a feasibility problem.
- **path**: The resolver walks the raw AST without touching the compiler's region. Mode `strict` keeps open comparisons. Mode `relaxed` closes strict comparisons and replaces every L2 atom `||x[I] - x_orig[I]||_2 <= eps` by the same epigraph predicate the encoder builds, `sum_i p_i((x_i - x0_i)/eps) <= 1`, so it describes the encoded region exactly. Each sample is then pinned into the model and solved.
- **terminal**: Over 5000 samples across all 51 specs: every point accepted by the MILP is accepted by the relaxed resolver, and vice versa (`accepted == relaxed`); no strict-true point is outside the relaxed set. `0` under-approximations and `0` unexpected over-approximations.
- **observed**: The two documented over-approximation sources, strict closure and the L2 outer approximation, are the only gaps between the strict semantics and the encoded region.
- **yields**: `tests/e2e/test_similarity_region_walkthroughs.py::test_e8_differential_oracle_against_independent_formula_resolver`
