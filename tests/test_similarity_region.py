from project_code.encoder.similarity_region.region import (
    BoundClause,
    DisjunctionBranches,
    NormBudget,
    SimilarityRegion,
)
from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.encoder import RegionEncoding, encode_region
from project_code.utils.task_parsing import parse_testcase
import glob
import gurobipy as gp
from gurobipy import GRB
import math
import pytest
import re


def test_global_bounds_and_free_categorical_blocks():
    region = SimilarityRegion(
        n=6,
        x_orig=(0.5, 0.0, 1.0, 0.0, 0.0, 1.0),
        categorical_blocks=((2, 3), (4, 5)),
        bound_clauses=(
            BoundClause(index=0, lb=0.0, ub=1.0),
            BoundClause(index=1, lb=-0.5, ub=0.5),
            BoundClause(index=2, lb=1.0, ub=1.0),
            BoundClause(index=3, lb=0.0, ub=0.0),
        ),
        norm_budgets=(),
    )

    assert region.global_bounds() == (
        (0.0, 1.0),
        (-0.5, 0.5),
        (1.0, 1.0),
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, 1.0),
    )
    assert region.free_categorical_blocks() == ((4, 5),)


def test_scope_bounds_budgets_and_path_to_respect_scope_rule():
    b_global = NormBudget(indices=(0, 1), epsilon=1.5, p=1.0, guards=())
    b_g1 = NormBudget(indices=(0, 1), epsilon=0.5, p=1.0, guards=(1,))
    b_g13 = NormBudget(indices=(0, 1), epsilon=0.25, p=1.0, guards=(1, 3))
    b_g2 = NormBudget(indices=(0, 1), epsilon=0.4, p=2.0, guards=(2,))

    region = SimilarityRegion(
        n=2,
        x_orig=(1.0297, -0.9172),
        categorical_blocks=(),
        bound_clauses=(
            BoundClause(index=0, lb=0.0297, ub=2.0297, guards=()),
            BoundClause(index=1, lb=-1.9172, ub=0.0828, guards=()),
            BoundClause(index=0, lb=0.8533, ub=1.2061, guards=(1,)),
            BoundClause(index=0, lb=None, ub=1.0187, guards=(1,), closed_strict=True),
            BoundClause(index=0, lb=0.9000, ub=None, guards=(1, 3)),
            BoundClause(index=0, lb=None, ub=0.9000, guards=(1, 4)),
            BoundClause(index=0, lb=1.0187, ub=None, guards=(2,)),
        ),
        norm_budgets=(b_global, b_g1, b_g13, b_g2),
        branch_groups=(
            DisjunctionBranches(guards=(1, 2), parent=None),
            DisjunctionBranches(guards=(3, 4), parent=1),
        ),
    )

    assert region.path_to(1) == (1,)
    assert region.path_to(2) == (2,)
    assert region.path_to(3) == (1, 3)
    assert region.path_to(4) == (1, 4)

    assert region.global_bounds() == ((0.0297, 2.0297), (-1.9172, 0.0828))
    assert region.scope_bounds(()) == region.global_bounds()
    assert region.scope_bounds((1,)) == ((0.8533, 1.0187), (-1.9172, 0.0828))
    assert region.scope_bounds((1, 3)) == ((0.9000, 1.0187), (-1.9172, 0.0828))
    assert region.scope_bounds((1, 4)) == ((0.8533, 0.9000), (-1.9172, 0.0828))
    assert region.scope_bounds((2,)) == ((1.0187, 2.0297), (-1.9172, 0.0828))

    assert region.scope_budgets(()) == (b_global,)
    assert region.scope_budgets((1,)) == (b_global, b_g1)
    assert region.scope_budgets((1, 3)) == (b_global, b_g1, b_g13)
    assert region.scope_budgets((2,)) == (b_global, b_g2)


def test_region_and_leaf_invariants_reject_invalid_states():
    # Leaf: BoundClause
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=math.inf, ub=1.0)
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=0.0, ub=math.nan)
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=2.0, ub=1.0)
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=None, ub=None)
    with pytest.raises(TypeError):
        BoundClause(index=0, lb=0.0, ub=1.0, guards=[1])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BoundClause(index=0, lb=0.0, ub=1.0, guards=(True,))  # bool is not a GuardId

    # Leaf: NormBudget
    with pytest.raises(ValueError):
        NormBudget(indices=(), epsilon=0.5, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(0, 0), epsilon=0.5, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(0,), epsilon=-0.1, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(0,), epsilon=0.5, p=3.0)

    # Leaf: DisjunctionBranches
    with pytest.raises(ValueError):
        DisjunctionBranches(guards=())
    with pytest.raises(ValueError):
        DisjunctionBranches(guards=(1, 1))

    # Cross-object: x_orig length, index range, disjoint categoricals
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=2,
            x_orig=(0.0,),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(),
        )
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=2,
            x_orig=(0.0, 1.0),
            categorical_blocks=((0, 1), (1,)),
            bound_clauses=(),
            norm_budgets=(),
        )
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=2,
            x_orig=(0.0, 1.0),
            categorical_blocks=(),
            bound_clauses=(BoundClause(index=2, lb=0.0, ub=1.0),),
            norm_budgets=(),
        )

    # R2: duplicate guard id across groups
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=2,
            x_orig=(0.0, 1.0),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(),
            branch_groups=(
                DisjunctionBranches(guards=(1, 2)),
                DisjunctionBranches(guards=(2, 3)),
            ),
        )

    # R3: dropped ancestor guard (not a root-to-node chain) and cyclic parents
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=2,
            x_orig=(0.0, 1.0),
            categorical_blocks=(),
            bound_clauses=(BoundClause(index=0, lb=0.0, ub=0.5, guards=(3,)),),
            norm_budgets=(),
            branch_groups=(
                DisjunctionBranches(guards=(1, 2), parent=None),
                DisjunctionBranches(guards=(3, 4), parent=1),
            ),
        )
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=2,
            x_orig=(0.0, 1.0),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(),
            branch_groups=(
                DisjunctionBranches(guards=(1, 2), parent=3),
                DisjunctionBranches(guards=(3, 4), parent=1),
            ),
        )

    # R1: passing sibling guards to scope_bounds is rejected
    valid_region = SimilarityRegion(
        n=2,
        x_orig=(0.0, 1.0),
        categorical_blocks=(),
        bound_clauses=(),
        norm_budgets=(),
        branch_groups=(DisjunctionBranches(guards=(1, 2), parent=None),),
    )
    with pytest.raises(ValueError):
        valid_region.scope_bounds((1, 2))


def test_compile_region_flat_l_inf_and_free_categoricals():
    spec0 = parse_testcase("test_cases/task1/task1_0.toml")
    r0 = compile_region(
        spec0.general_info.formula,
        spec0.input.input,
        spec0.input.continuous_features,
        spec0.input.categorical_features,
    )

    assert r0.n == 14
    assert r0.branch_groups == ()
    assert r0.norm_budgets == ()
    assert r0.free_categorical_blocks() == ()
    # Non-strict bounds per (index, guards) are fused to 1 clause per index
    assert len(r0.bound_clauses) == 14
    g0 = r0.global_bounds()
    for i in range(5):
        assert g0[i] == pytest.approx(
            (spec0.input.input[i] - 0.4505, spec0.input.input[i] + 0.4505)
        )
    for i in range(5, 14):
        assert g0[i] == (spec0.input.input[i], spec0.input.input[i])

    spec14 = parse_testcase("test_cases/task1/task1_14.toml")
    r14 = compile_region(
        spec14.general_info.formula,
        spec14.input.input,
        spec14.input.continuous_features,
        spec14.input.categorical_features,
    )
    assert r14.free_categorical_blocks() == ((5, 6), (9, 10))
    g14 = r14.global_bounds()
    assert g14[5] == (0.0, 1.0)
    assert g14[6] == (0.0, 1.0)


def test_compile_region_disjunctions_strict_and_nested_or():
    # Worked example: task1_4
    spec4 = parse_testcase("test_cases/task1/task1_4.toml")
    r4 = compile_region(
        spec4.general_info.formula,
        spec4.input.input,
        spec4.input.continuous_features,
        spec4.input.categorical_features,
    )
    assert r4.branch_groups == (DisjunctionBranches(guards=(1, 2), parent=None),)
    x0 = spec4.input.input[0]
    x1 = spec4.input.input[1]
    assert r4.global_bounds()[0] == pytest.approx((x0 - 1.0, x0 + 1.0))
    assert r4.scope_bounds((1,))[0] == pytest.approx((x0 - 0.1764, 1.0187))
    assert r4.scope_bounds((1,))[1] == pytest.approx((x1 - 0.1764, x1 + 0.1764))
    assert r4.scope_bounds((2,))[0] == pytest.approx((1.0187, x0 + 1.0))
    strict_clauses = [c for c in r4.bound_clauses if c.closed_strict]
    assert strict_clauses == [
        BoundClause(index=0, lb=None, ub=1.0187, guards=(1,), closed_strict=True)
    ]

    # Guarded categorical equality in branch 1: task1_18
    spec18 = parse_testcase("test_cases/task1/task1_18.toml")
    r18 = compile_region(
        spec18.general_info.formula,
        spec18.input.input,
        spec18.input.continuous_features,
        spec18.input.categorical_features,
    )
    assert r18.free_categorical_blocks() == ((5, 6),)
    assert r18.global_bounds()[5] == (0.0, 1.0)
    assert r18.global_bounds()[6] == (0.0, 1.0)
    assert r18.scope_bounds((1,))[5] == (0.0, 0.0)
    assert r18.scope_bounds((1,))[6] == (1.0, 1.0)
    assert r18.scope_bounds((2,))[5] == (0.0, 1.0)
    assert r18.scope_bounds((2,))[6] == (0.0, 1.0)

    # 4-branch flat Or with bare-atom branches: task3_7
    spec3_7 = parse_testcase("test_cases/task3/task3_7.toml")
    r3_7 = compile_region(
        spec3_7.general_info.formula,
        spec3_7.input.input,
        spec3_7.input.continuous_features,
        spec3_7.input.categorical_features,
    )
    assert r3_7.branch_groups == (DisjunctionBranches(guards=(1, 2, 3, 4), parent=None),)

    # Nested Or inside a branch And
    nested_formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "((x[0] <= 0.0 ∧ (x[1] < -0.2 ∨ x[1] >= 0.2)) ∨ (x[0] > 0.0))"
    )
    rn = compile_region(nested_formula, (0.0, 0.0), (0, 1), ())
    assert rn.branch_groups == (
        DisjunctionBranches(guards=(1, 2), parent=None),
        DisjunctionBranches(guards=(3, 4), parent=1),
    )
    assert rn.scope_bounds((1, 3)) == ((-1.0, 0.0), (-1.0, -0.2))
    assert rn.scope_bounds((1, 4)) == ((-1.0, 0.0), (0.2, 1.0))
    assert rn.scope_bounds((2,)) == ((0.0, 1.0), (-1.0, 1.0))


def test_compile_region_l1_l2_norms_and_full_corpus():
    # L1 norm: task1_11
    spec11 = parse_testcase("test_cases/task1/task1_11.toml")
    r11 = compile_region(
        spec11.general_info.formula,
        spec11.input.input,
        spec11.input.continuous_features,
        spec11.input.categorical_features,
    )
    assert r11.norm_budgets == (
        NormBudget(indices=(1, 2), epsilon=0.5342, p=1.0, guards=()),
    )
    # Implied coordinate BoundClauses tighten global_bounds on indices 1 and 2 from +-1.0 to +-0.5342
    for i in (1, 2):
        assert r11.global_bounds()[i] == pytest.approx(
            (spec11.input.input[i] - 0.5342, spec11.input.input[i] + 0.5342)
        )

    # L2 norm: task3_5, fused with the wider L_inf clause on the same indices
    spec5 = parse_testcase("test_cases/task3/task3_5.toml")
    r5 = compile_region(
        spec5.general_info.formula,
        spec5.input.input,
        spec5.input.continuous_features,
        spec5.input.categorical_features,
    )
    assert r5.norm_budgets == (
        NormBudget(indices=(0, 1, 2, 3, 4, 5), epsilon=2.79316, p=2.0, guards=()),
    )
    for i in (0, 1, 2, 3, 4, 5):
        assert r5.global_bounds()[i] == pytest.approx(
            (spec5.input.input[i] - 2.79316, spec5.input.input[i] + 2.79316)
        )

    # L2 norm: task3_6, a tight ball on two indices with all other features pinned
    spec6 = parse_testcase("test_cases/task3/task3_6.toml")
    r6 = compile_region(
        spec6.general_info.formula,
        spec6.input.input,
        spec6.input.continuous_features,
        spec6.input.categorical_features,
    )
    assert r6.norm_budgets == (
        NormBudget(indices=(4, 5), epsilon=0.00362877, p=2.0, guards=()),
    )
    for i in (4, 5):
        assert r6.global_bounds()[i] == pytest.approx(
            (spec6.input.input[i] - 0.00362877, spec6.input.input[i] + 0.00362877)
        )

    # Invalid patterns are rejected
    with pytest.raises(ValueError):
        # Norm touching categorical feature index 2
        compile_region("||x[1:3] - x_orig[1:3]||_inf <= 0.5", (0.0, 0.0, 1.0), (0, 1), ((2,),))
    with pytest.raises(NotImplementedError):
        compile_region("x[0] != 0.5", (0.0, 0.0), (0, 1), ())

    # Every spec in task1 and task3 compiles into a valid SimilarityRegion
    for pattern in ("test_cases/task1/*.toml", "test_cases/task3/*.toml"):
        for path in sorted(glob.glob(pattern)):
            spec = parse_testcase(path)
            region = compile_region(
                spec.general_info.formula,
                spec.input.input,
                spec.input.continuous_features,
                spec.input.categorical_features,
            )
            assert region.n == spec.input.total_num_features


def _make_quiet_model() -> gp.Model:
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return gp.Model("test_region", env=env)


def test_encode_region_flat_bounds_free_categoricals_and_x_orig_check():
    spec0 = parse_testcase("test_cases/task1/task1_0.toml")
    r0 = compile_region(
        spec0.general_info.formula,
        spec0.input.input,
        spec0.input.continuous_features,
        spec0.input.categorical_features,
    )
    m0 = _make_quiet_model()
    enc0 = encode_region(r0, m0)
    assert isinstance(enc0, RegionEncoding)
    assert len(enc0.xp) == 14
    assert enc0.guards == {}
    assert enc0.strict_rows == ()

    m0.setObjective(enc0.xp[0], GRB.MAXIMIZE)
    m0.optimize()
    assert m0.Status == GRB.OPTIMAL
    assert m0.ObjVal == pytest.approx(spec0.input.input[0] + 0.4505)

    m0.setObjective(enc0.xp[0], GRB.MINIMIZE)
    m0.optimize()
    assert m0.ObjVal == pytest.approx(spec0.input.input[0] - 0.4505)

    m0.setObjective(enc0.xp[6], GRB.MINIMIZE)
    m0.optimize()
    assert m0.ObjVal == pytest.approx(spec0.input.input[6])

    # Free categorical block in task1_14: block (5, 6) must be binary one-hot
    spec14 = parse_testcase("test_cases/task1/task1_14.toml")
    r14 = compile_region(
        spec14.general_info.formula,
        spec14.input.input,
        spec14.input.continuous_features,
        spec14.input.categorical_features,
    )
    m14 = _make_quiet_model()
    enc14 = encode_region(r14, m14)
    m14.setObjective(enc14.xp[5] - enc14.xp[6], GRB.MAXIMIZE)
    m14.optimize()
    assert m14.ObjVal == pytest.approx(1.0)
    assert enc14.xp[5].X == pytest.approx(1.0)
    assert enc14.xp[6].X == pytest.approx(0.0)

    m14.setObjective(enc14.xp[5] - enc14.xp[6], GRB.MINIMIZE)
    m14.optimize()
    assert m14.ObjVal == pytest.approx(-1.0)

    # R4: x_orig self-check rejects a region that excludes x_orig
    bad_region = SimilarityRegion(
        n=1,
        x_orig=(0.0,),
        categorical_blocks=(),
        bound_clauses=(BoundClause(index=0, lb=0.5, ub=1.0),),
        norm_budgets=(),
    )
    with pytest.raises(ValueError):
        encode_region(bad_region, _make_quiet_model())

    bad_cat_region = SimilarityRegion(
        n=2,
        x_orig=(0.5, 0.5),
        categorical_blocks=((0, 1),),
        bound_clauses=(),
        norm_budgets=(),
    )
    with pytest.raises(ValueError):
        encode_region(bad_cat_region, _make_quiet_model())

    # R4: x_orig sitting on a strict boundary (x[0] < 0.0 at x_orig[0] = 0.0) violates the strict clause
    strict_boundary_region = SimilarityRegion(
        n=1,
        x_orig=(0.0,),
        categorical_blocks=(),
        bound_clauses=(
            BoundClause(index=0, lb=-1.0, ub=1.0),
            BoundClause(index=0, lb=None, ub=0.0, closed_strict=True),
        ),
        norm_budgets=(),
    )
    with pytest.raises(ValueError):
        encode_region(strict_boundary_region, _make_quiet_model())


def test_encode_region_disjunctions_strict_rows_nested_or_and_guarded_pins():
    # Worked example task1_4: threshold disjunction on x[0] at 1.0187
    spec4 = parse_testcase("test_cases/task1/task1_4.toml")
    r4 = compile_region(
        spec4.general_info.formula,
        spec4.input.input,
        spec4.input.continuous_features,
        spec4.input.categorical_features,
    )
    m4 = _make_quiet_model()
    enc4 = encode_region(r4, m4)
    assert set(enc4.guards.keys()) == {1, 2}
    assert len(enc4.strict_rows) == 1
    assert enc4.strict_rows[0][0] == BoundClause(
        index=0, lb=None, ub=1.0187, guards=(1,), closed_strict=True
    )

    x0, x1, x2 = spec4.input.input[0], spec4.input.input[1], spec4.input.input[2]
    # Force branch 1 (y_1 = 1) via objective penalty on y_2
    m4.setObjective(enc4.xp[0] - 100.0 * enc4.guards[2], GRB.MAXIMIZE)
    m4.optimize()
    assert enc4.guards[1].X == pytest.approx(1.0)
    assert enc4.xp[0].X == pytest.approx(1.0187)

    m4.setObjective(enc4.xp[1] - 100.0 * enc4.guards[2], GRB.MAXIMIZE)
    m4.optimize()
    assert enc4.xp[1].X == pytest.approx(x1 + 0.1764)

    # In branch 1, x[2] is not tightened by branch 2's overlay, so it reaches x2 + 1.0
    m4.setObjective(enc4.xp[2] - 100.0 * enc4.guards[2], GRB.MAXIMIZE)
    m4.optimize()
    assert enc4.xp[2].X == pytest.approx(x2 + 1.0)

    # Force branch 2 (y_2 = 1): x[0] >= 1.0187, x[2] <= x2 + 0.2, x[1] reaches x1 + 1.0
    m4.setObjective(enc4.xp[0] + 100.0 * enc4.guards[1], GRB.MINIMIZE)
    m4.optimize()
    assert enc4.guards[2].X == pytest.approx(1.0)
    assert enc4.xp[0].X == pytest.approx(1.0187)

    m4.setObjective(enc4.xp[2] - 100.0 * enc4.guards[1], GRB.MAXIMIZE)
    m4.optimize()
    assert enc4.xp[2].X == pytest.approx(x2 + 0.2)

    m4.setObjective(enc4.xp[1] - 100.0 * enc4.guards[1], GRB.MAXIMIZE)
    m4.optimize()
    assert enc4.xp[1].X == pytest.approx(x1 + 1.0)

    # Guarded categorical pin in task1_18: x[5:7] pinned to (0, 1) in branch 1, free in branch 2
    spec18 = parse_testcase("test_cases/task1/task1_18.toml")
    r18 = compile_region(
        spec18.general_info.formula,
        spec18.input.input,
        spec18.input.continuous_features,
        spec18.input.categorical_features,
    )
    m18 = _make_quiet_model()
    enc18 = encode_region(r18, m18)
    # In branch 1, xp[5] is pinned to 0.0
    m18.setObjective(enc18.xp[5] - 100.0 * enc18.guards[2], GRB.MAXIMIZE)
    m18.optimize()
    assert enc18.xp[5].X == pytest.approx(0.0)
    # In branch 2, xp[5] is free to be 1.0
    m18.setObjective(enc18.xp[5] - 100.0 * enc18.guards[1], GRB.MAXIMIZE)
    m18.optimize()
    assert enc18.xp[5].X == pytest.approx(1.0)

    # Nested Or: child guards 3 and 4 have parent=1 (sum == y_1)
    nested_formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "((x[0] <= 0.0 ∧ (x[1] < -0.2 ∨ x[1] >= 0.2)) ∨ (x[0] >= 0.0))"
    )
    rn = compile_region(nested_formula, (0.0, 0.25), (0, 1), ())
    mn = _make_quiet_model()
    encn = encode_region(rn, mn)
    # When y_2 = 1 (so y_1 = 0), y_3 + y_4 must equal 0
    mn.setObjective(encn.guards[3] + encn.guards[4] - 100.0 * encn.guards[1], GRB.MAXIMIZE)
    mn.optimize()
    assert encn.guards[3].X == pytest.approx(0.0)
    assert encn.guards[4].X == pytest.approx(0.0)
    # When y_1 = 1 and y_3 = 1, xp[1] <= -0.2
    mn.setObjective(encn.xp[1] - 100.0 * (1 - encn.guards[3]), GRB.MAXIMIZE)
    mn.optimize()
    assert encn.xp[1].X == pytest.approx(-0.2)

    # R4: x_orig violates all branches of a disjunction -> rejected before solve
    bad_or = compile_region(
        "(||x[0:1] - x_orig[0:1]||_inf <= 1.0) ∧ (x[0] <= -0.5 ∨ x[0] >= 0.5)",
        (0.0,),
        (0,),
        (),
    )
    with pytest.raises(ValueError):
        encode_region(bad_or, _make_quiet_model())


def test_encode_region_l1_and_l2_norm_budgets():
    # L1 norm budget: task1_11 has ||x[1:3] - x_orig[1:3]||_1 <= 0.5342
    spec11 = parse_testcase("test_cases/task1/task1_11.toml")
    r11 = compile_region(
        spec11.general_info.formula,
        spec11.input.input,
        spec11.input.continuous_features,
        spec11.input.categorical_features,
    )
    m11 = _make_quiet_model()
    enc11 = encode_region(r11, m11)
    x1, x2 = spec11.input.input[1], spec11.input.input[2]

    # Maximize (xp[1] - x1) + (xp[2] - x2): exact L1 diamond caps the sum at 0.5342 (box would give 1.0684)
    m11.setObjective((enc11.xp[1] - x1) + (enc11.xp[2] - x2), GRB.MAXIMIZE)
    m11.optimize()
    assert m11.Status == GRB.OPTIMAL
    assert m11.ObjVal == pytest.approx(0.5342, abs=1e-6)

    # R11: auxiliary epigraph variables t_1_1 and t_1_2 have tight upper bound 0.5342
    t_1_1 = m11.getVarByName("t_1_1")
    t_1_2 = m11.getVarByName("t_1_2")
    assert t_1_1 is not None and t_1_2 is not None
    assert t_1_1.UB == pytest.approx(0.5342)
    assert t_1_2.UB == pytest.approx(0.5342)

    # L2 norm budget: task3_5 has ||x[0:6] - x_orig[0:6]||_2 <= 2.79316 over 6 indices.
    # The encoding is a polyhedral outer approximation: it must contain the true
    # Cauchy-Schwarz maximum and must not inflate it by more than 0.1%.
    spec5 = parse_testcase("test_cases/task3/task3_5.toml")
    r5 = compile_region(
        spec5.general_info.formula,
        spec5.input.input,
        spec5.input.continuous_features,
        spec5.input.categorical_features,
    )
    m5 = _make_quiet_model()
    enc5 = encode_region(r5, m5)
    b5 = r5.norm_budgets[0]
    assert b5 == NormBudget(indices=(0, 1, 2, 3, 4, 5), epsilon=2.79316, p=2.0, guards=())
    assert m5.NumQConstrs == 0
    assert m5.NumGenConstrs == 0
    true_max = math.sqrt(6.0) * b5.epsilon
    m5.setObjective(
        gp.quicksum(enc5.xp[i] - r5.x_orig[i] for i in b5.indices),
        GRB.MAXIMIZE,
    )
    m5.optimize()
    assert m5.Status == GRB.OPTIMAL
    assert true_max - 1e-6 <= m5.ObjVal <= true_max * (1.0 + 1e-3)
    for i in b5.indices:
        m5.setObjective(enc5.xp[i] - r5.x_orig[i], GRB.MAXIMIZE)
        m5.optimize()
        assert m5.ObjVal == pytest.approx(b5.epsilon, abs=1e-6)

    # task3_6 stresses the same encoding at epsilon = 0.00362877 over 2 indices.
    spec6 = parse_testcase("test_cases/task3/task3_6.toml")
    r6 = compile_region(
        spec6.general_info.formula,
        spec6.input.input,
        spec6.input.continuous_features,
        spec6.input.categorical_features,
    )
    m6 = _make_quiet_model()
    enc6 = encode_region(r6, m6)
    b6 = r6.norm_budgets[0]
    assert b6 == NormBudget(indices=(4, 5), epsilon=0.00362877, p=2.0, guards=())
    assert m6.NumQConstrs == 0
    true_max6 = math.sqrt(2.0) * b6.epsilon
    m6.setObjective(
        gp.quicksum(enc6.xp[i] - r6.x_orig[i] for i in b6.indices),
        GRB.MAXIMIZE,
    )
    m6.optimize()
    assert m6.Status == GRB.OPTIMAL
    assert true_max6 - 1e-9 <= m6.ObjVal <= true_max6 * (1.0 + 1e-3)

    # Guarded L1 budget inside branch 1, wider L_inf in branch 2
    guarded_l1 = compile_region(
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ (||x[0:2] - x_orig[0:2]||_1 <= 0.4 ∨ ||x[0:2] - x_orig[0:2]||_inf <= 0.8)",
        (0.0, 0.0),
        (0, 1),
        (),
    )
    mg = _make_quiet_model()
    encg = encode_region(guarded_l1, mg)
    # In branch 1 (y_1 = 1), xp[0] + xp[1] <= 0.4
    mg.setObjective(encg.xp[0] + encg.xp[1] - 100.0 * encg.guards[2], GRB.MAXIMIZE)
    mg.optimize()
    assert mg.ObjVal == pytest.approx(0.4, abs=1e-6)
    # In branch 2 (y_2 = 1), xp[0] + xp[1] reaches 1.6
    mg.setObjective(encg.xp[0] + encg.xp[1] - 100.0 * encg.guards[1], GRB.MAXIMIZE)
    mg.optimize()
    assert mg.ObjVal == pytest.approx(1.6, abs=1e-6)

    # Guarded L2 budget: branch 1 has ||x[0:2]||_2 <= 1.0, branch 2 has ||x[0:2]||_inf <= 2.0.
    # The budget must be active under y_1 and vacuous under y_2.
    guarded_l2 = compile_region(
        "(||x[0:2] - x_orig[0:2]||_inf <= 2.0) ∧ "
        "(||x[0:2] - x_orig[0:2]||_2 <= 1.0 ∨ ||x[0:2] - x_orig[0:2]||_inf <= 2.0)",
        (0.0, 0.0),
        (0, 1),
        (),
    )
    assert guarded_l2.norm_budgets == (
        NormBudget(indices=(0, 1), epsilon=1.0, p=2.0, guards=(1,)),
    )
    mg2 = _make_quiet_model()
    encg2 = encode_region(guarded_l2, mg2)
    assert mg2.NumQConstrs == 0
    mg2.setObjective(encg2.xp[0] + encg2.xp[1] - 100.0 * encg2.guards[2], GRB.MAXIMIZE)
    mg2.optimize()
    assert math.sqrt(2.0) - 1e-6 <= mg2.ObjVal <= math.sqrt(2.0) * (1.0 + 1e-3)
    mg2.setObjective(encg2.xp[0] + encg2.xp[1] - 100.0 * encg2.guards[1], GRB.MAXIMIZE)
    mg2.optimize()
    assert mg2.ObjVal == pytest.approx(4.0, abs=1e-6)


def test_encode_region_l2_budget_zero_epsilon_emits_no_row():
    # Guarded L2 budget with epsilon = 0: the compiler's implied coordinate
    # clauses already pin every index, so the encoder must not emit u/s
    # variables or an L2 row (R14 degenerate case).
    region = compile_region(
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "(||x[0:2] - x_orig[0:2]||_2 <= 0.0 ∨ ||x[0:2] - x_orig[0:2]||_inf <= 0.5)",
        (0.5, -0.25),
        (0, 1),
        (),
    )
    assert region.norm_budgets == (
        NormBudget(indices=(0, 1), epsilon=0.0, p=2.0, guards=(1,)),
    )
    model = _make_quiet_model()
    enc = encode_region(region, model)
    assert model.NumQConstrs == 0
    assert model.NumGenConstrs == 0
    assert not [c for c in model.getConstrs() if c.ConstrName.startswith("l2_k1")]
    assert model.getVarByName("u_1_0") is None
    assert model.getVarByName("s_1_0") is None

    # Forcing branch 1 pins both coordinates to x_orig through the pin rows.
    enc.guards[1].LB = 1.0
    model.setObjective((enc.xp[0] - 0.5) + (enc.xp[1] + 0.25), GRB.MAXIMIZE)
    model.optimize()
    assert model.Status == GRB.OPTIMAL
    assert enc.xp[0].X == pytest.approx(0.5)
    assert enc.xp[1].X == pytest.approx(-0.25)


def test_encode_region_full_corpus_and_naming_grammar():
    name_re = re.compile(
        r"^(bnd|pin|epi|l1|l2|grp)_[a-z0-9.+-]+(_[a-z0-9.+-]+)*(_g\d+)*(#\d+)?$"
    )
    for pattern in ("test_cases/task1/*.toml", "test_cases/task3/*.toml"):
        for path in sorted(glob.glob(pattern)):
            spec = parse_testcase(path)
            region = compile_region(
                spec.general_info.formula,
                spec.input.input,
                spec.input.continuous_features,
                spec.input.categorical_features,
            )
            model = _make_quiet_model()
            enc = encode_region(region, model)
            for constr in model.getConstrs():
                assert name_re.match(constr.ConstrName), f"bad name {constr.ConstrName} in {path}"
            assert model.NumQConstrs == 0, f"quadratic row found in {path}"
            assert model.NumGenConstrs == 0, f"general constraint found in {path}"
            model.setObjective(enc.xp[0], GRB.MAXIMIZE)
            model.optimize()
            assert model.Status == GRB.OPTIMAL, f"infeasible region in {path}"









