"""Integration-tier contract tests mechanising C1..C9 from reference/region-assertions.md."""

import math
import gurobipy as gp
from gurobipy import GRB
import pytest

from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.encoder import _TOL, encode_region
from project_code.encoder.similarity_region.region import (
    BoundClause,
    DisjunctionBranches,
    NormBudget,
    SimilarityRegion,
)
from project_code.utils.formula_parsing import (
    And,
    Cmp,
    Float,
    Not,
    Or,
    True_,
    Var,
    parse as parse_formula,
)
from project_code.utils.task_parsing import parse_testcase


def _quiet_model(name: str = "contract") -> gp.Model:
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return gp.Model(name, env=env)


def test_c1_success_fuses_bounds_and_pins_equalities():
    """C1: compile_region -> SimilarityRegion (success, slice forms, scalar eq)."""
    formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0 ∧ x[2:4] = x_orig[2:4]) ∧ "
        "(||x[0:1] - x_orig[0:1]||_inf <= 0.25 ∧ x[-3:-2] = -0.5 ∧ x[-1] <= 0.0)"
    )
    region = compile_region(
        formula=formula,
        x_orig=(0.5, -0.5, 1.0, 0.0),
        continuous_features=(0, 1),
        categorical_features=((2, 3),),
    )

    assert region.n == 4
    assert len(region.bound_clauses) == 4
    assert BoundClause(index=0, lb=0.25, ub=0.75, guards=(), closed_strict=False) in region.bound_clauses
    assert region.global_bounds() == (
        (0.25, 0.75),
        (-0.5, -0.5),
        (1.0, 1.0),
        (0.0, 0.0),
    )
    assert region.free_categorical_blocks() == ()

    # Unsliced Var("x") = Var("x_orig") and direct single-index Var("x[0]"), Var("x[-1]")
    ast_direct = And(
        Cmp("=", Var("x"), Var("x_orig")),
        And(
            Cmp("<=", Var("x[0]"), Float(1.0)),
            Cmp(">=", Var("x[-1]"), Float(-1.0)),
        ),
    )
    r_direct = compile_region(ast_direct, (0.2, -0.2), (0, 1), ())
    assert r_direct.global_bounds() == ((0.2, 0.2), (-0.2, -0.2))


def test_c2_empty_valid_contradictory_branch_and_true_literal():
    """C2: compile_region -> SimilarityRegion -> encode_region (empty-valid)."""
    formula_str = (
        "(||x[0:1] - x_orig[0:1]||_inf <= 1.0) ∧ "
        "((x[0] >= 0.5 ∧ x[0] <= -0.5) ∨ (x[0] >= -0.2 ∧ x[0] <= 0.2))"
    )
    region = compile_region(And(parse_formula(formula_str), True_()), (0.0,), (0,), ())

    assert region.scope_bounds((1,)) == ((0.5, -0.5),)
    assert region.scope_bounds((2,)) == ((-0.2, 0.2),)

    model = _quiet_model("c2")
    enc = encode_region(region, model)

    # Forcing branch 2 (y_2 = 1) is feasible with xp_0 in [-0.2, 0.2]
    enc.guards[2].LB = 1.0
    model.setObjective(enc.xp[0], GRB.MAXIMIZE)
    model.optimize()
    assert model.Status == GRB.OPTIMAL
    assert enc.xp[0].X == pytest.approx(0.2)

    # Forcing contradictory branch 1 (y_1 = 1) makes the model infeasible
    enc.guards[2].LB = 0.0
    enc.guards[1].LB = 1.0
    model.optimize()
    assert model.Status == GRB.INFEASIBLE


def test_c3_malformed_region_and_view_invariants():
    """C3: Exhaustive boundary checks on BoundClause, NormBudget, DisjunctionBranches, SimilarityRegion."""
    # BoundClause boundaries
    with pytest.raises(TypeError):
        BoundClause(index=True, lb=0.0, ub=1.0)
    with pytest.raises(ValueError):
        BoundClause(index=-1, lb=0.0, ub=1.0)
    with pytest.raises(TypeError):
        BoundClause(index=0, lb=0.0, ub=1.0, closed_strict=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=None, ub=None)
    with pytest.raises(TypeError):
        BoundClause(index=0, lb=True, ub=1.0)
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=-math.inf, ub=1.0)
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=1.0, ub=0.0)
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=0.5, ub=0.5, closed_strict=True)
    with pytest.raises(TypeError):
        BoundClause(index=0, lb=0.0, ub=1.0, guards=(True,))
    with pytest.raises(ValueError):
        BoundClause(index=0, lb=0.0, ub=1.0, guards=(1, 1))

    # NormBudget boundaries (epsilon=0.0 is valid boundary; epsilon=-1e-12 is rejected)
    assert NormBudget(indices=(0,), epsilon=0.0, p=1.0).epsilon == 0.0
    with pytest.raises(TypeError):
        NormBudget(indices=[0], epsilon=0.5, p=1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NormBudget(indices=(True,), epsilon=0.5, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(), epsilon=0.5, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(0, 0), epsilon=0.5, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(-1,), epsilon=0.5, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(0,), epsilon=-1e-12, p=1.0)
    with pytest.raises(ValueError):
        NormBudget(indices=(0,), epsilon=0.5, p=1.5)

    # DisjunctionBranches boundaries
    with pytest.raises(ValueError):
        DisjunctionBranches(guards=())
    with pytest.raises(ValueError):
        DisjunctionBranches(guards=(1, 1))
    with pytest.raises(TypeError):
        DisjunctionBranches(guards=(1, 2), parent=True)
    with pytest.raises(ValueError):
        DisjunctionBranches(guards=(1, 2), parent=1)

    # SimilarityRegion structural & container boundaries
    with pytest.raises(ValueError):
        SimilarityRegion(0, (), (), (), ())
    with pytest.raises(ValueError):
        SimilarityRegion(1, (math.nan,), (), (), ())
    with pytest.raises(TypeError):
        SimilarityRegion(1, (0.0,), [], (), ())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SimilarityRegion(1, (0.0,), (), ("bad",), ())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SimilarityRegion(1, (0.0,), (), (), ("bad",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SimilarityRegion(1, (0.0,), (), (), (), ("bad",))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SimilarityRegion(1, (0.0,), ((),), (), ())
    with pytest.raises(ValueError):
        SimilarityRegion(1, (0.0,), ((1,),), (), ())
    with pytest.raises(ValueError):
        SimilarityRegion(2, (0.0, 1.0), ((0, 1), (1,)), (), ())

    # R2: duplicate guard id across groups, unknown parent, cyclic parents
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=1,
            x_orig=(0.0,),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(),
            branch_groups=(
                DisjunctionBranches(guards=(1, 2)),
                DisjunctionBranches(guards=(2, 3)),
            ),
        )
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=1,
            x_orig=(0.0,),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(),
            branch_groups=(DisjunctionBranches(guards=(1, 2), parent=99),),
        )
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=1,
            x_orig=(0.0,),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(),
            branch_groups=(
                DisjunctionBranches(guards=(1, 2), parent=3),
                DisjunctionBranches(guards=(3, 4), parent=1),
            ),
        )

    # R3: dropped ancestor guard on BoundClause and NormBudget, plus out-of-range index
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=1,
            x_orig=(0.0,),
            categorical_blocks=(),
            bound_clauses=(BoundClause(index=1, lb=0.0, ub=1.0),),
            norm_budgets=(),
        )
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=1,
            x_orig=(0.0,),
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
            n=1,
            x_orig=(0.0,),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(NormBudget(indices=(1,), epsilon=0.5, p=1.0),),
        )
    with pytest.raises(ValueError):
        SimilarityRegion(
            n=1,
            x_orig=(0.0,),
            categorical_blocks=(),
            bound_clauses=(),
            norm_budgets=(NormBudget(indices=(0,), epsilon=0.5, p=1.0, guards=(3,)),),
            branch_groups=(
                DisjunctionBranches(guards=(1, 2), parent=None),
                DisjunctionBranches(guards=(3, 4), parent=1),
            ),
        )

    # R1 & type safety on view queries (including bool rejection when guard 1 exists)
    region = SimilarityRegion(
        n=1,
        x_orig=(0.0,),
        categorical_blocks=(),
        bound_clauses=(BoundClause(index=0, lb=-1.0, ub=1.0),),
        norm_budgets=(),
        branch_groups=(DisjunctionBranches(guards=(1, 2)),),
    )
    with pytest.raises(ValueError):
        region.path_to(99)
    with pytest.raises(TypeError):
        region.path_to(True)
    with pytest.raises(TypeError):
        region.scope_bounds((True,))
    with pytest.raises(TypeError):
        region.scope_bounds([1])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        region.scope_bounds((1, 2))


def test_c4_malformed_formula_patterns_rejected():
    """C4: compile_region malformed inputs and unsupported operators."""
    # Invalid continuous_features or overlap with categorical_features
    with pytest.raises(ValueError):
        compile_region("x[0] <= 1.0", (0.0,), (True,), ())
    with pytest.raises(ValueError):
        compile_region("x[0] <= 1.0", (0.0,), (5,), ())
    with pytest.raises(ValueError):
        compile_region("x[0] <= 1.0", (1.0, 0.0), (0,), ((0, 1),))

    # Norms over categorical indices (L_inf and L_1) and negative norm epsilons
    with pytest.raises(ValueError):
        compile_region("||x[1:3] - x_orig[1:3]||_inf <= 0.5", (0.0, 0.0, 1.0), (0, 1), ((2,),))
    with pytest.raises(ValueError):
        compile_region("||x[1:3] - x_orig[1:3]||_1 <= 0.5", (0.0, 0.0, 1.0), (0, 1), ((2,),))
    with pytest.raises(ValueError):
        compile_region("||x[0:1] - x_orig[0:1]||_inf <= -0.1", (0.0,), (0,), ())

    # Malformed norm inner expression, mismatched slices, invalid slices, comparison on x_orig
    with pytest.raises(ValueError):
        compile_region("|x[0:1]| <= 0.5", (0.0,), (0,), ())
    with pytest.raises(ValueError):
        compile_region("||x[0:2] - x_orig[1:3]||_inf <= 0.5", (0.0, 0.0, 0.0), (0, 1, 2), ())
    with pytest.raises(ValueError):
        compile_region("x[0:2] = x_orig[1:3]", (0.0, 0.0, 0.0), (0, 1, 2), ())
    with pytest.raises(ValueError):
        compile_region("x[2:1] <= 0.5", (0.0, 0.0, 0.0), (0, 1, 2), ())
    with pytest.raises(ValueError):
        compile_region(Cmp("<=", Var("x[5]"), Float(0.5)), (0.0,), (0,), ())
    with pytest.raises(ValueError):
        compile_region("x_orig[0] <= 0.5", (0.0,), (0,), ())

    # Unsupported operators and AST nodes
    with pytest.raises(NotImplementedError):
        compile_region("x[0] != 0.5", (0.0,), (0,), ())
    with pytest.raises(NotImplementedError):
        compile_region("0.5 != x[0]", (0.0,), (0,), ())
    with pytest.raises(NotImplementedError):
        compile_region("¬(x[0] <= 0.5)", (0.0,), (0,), ())
    with pytest.raises(NotImplementedError):
        compile_region("||x[0:1] - x_orig[0:1]||_inf < 0.5", (0.0,), (0,), ())
    with pytest.raises(NotImplementedError):
        compile_region(Cmp("?", Var("x[0:1]"), Float(0.5)), (0.0,), (0,), ())
    with pytest.raises(NotImplementedError):
        compile_region(Not(True_()), (0.0,), (0,), ())


def test_c5_malformed_encode_region_preconditions_r4_r8():
    """C5: Exact conditional boundaries on _verify_x_orig (R4) and finite big-M (R8)."""
    # (a) non-one-hot categorical x_orig
    with pytest.raises(ValueError):
        encode_region(
            SimilarityRegion(2, (0.5, 0.5), ((0, 1),), (), ()),
            _quiet_model(),
        )

    # (b) Non-strict tolerance boundary: within _TOL passes, beyond _TOL fails
    encode_region(
        SimilarityRegion(
            n=1,
            x_orig=(0.5 - 0.5 * _TOL,),
            categorical_blocks=(),
            bound_clauses=(BoundClause(index=0, lb=0.5, ub=1.0),),
            norm_budgets=(),
        ),
        _quiet_model(),
    )
    with pytest.raises(ValueError):
        encode_region(
            SimilarityRegion(
                n=1,
                x_orig=(0.5 - 1.5 * _TOL,),
                categorical_blocks=(),
                bound_clauses=(BoundClause(index=0, lb=0.5, ub=1.0),),
                norm_budgets=(),
            ),
            _quiet_model(),
        )
    with pytest.raises(ValueError):
        encode_region(
            SimilarityRegion(
                n=1,
                x_orig=(1.0 + 1.5 * _TOL,),
                categorical_blocks=(),
                bound_clauses=(BoundClause(index=0, lb=0.5, ub=1.0),),
                norm_budgets=(),
            ),
            _quiet_model(),
        )

    # (c) Strict boundary (Finding 1): exact boundary fails (both ub and lb), 1e-8 inside passes
    for strict_clause in (
        BoundClause(index=0, lb=None, ub=0.0, closed_strict=True),
        BoundClause(index=0, lb=0.0, ub=None, closed_strict=True),
    ):
        with pytest.raises(ValueError):
            encode_region(
                SimilarityRegion(
                    n=1,
                    x_orig=(0.0,),
                    categorical_blocks=(),
                    bound_clauses=(BoundClause(index=0, lb=-1.0, ub=1.0), strict_clause),
                    norm_budgets=(),
                ),
                _quiet_model(),
            )

    encode_region(
        SimilarityRegion(
            n=1,
            x_orig=(-1e-8,),
            categorical_blocks=(),
            bound_clauses=(
                BoundClause(index=0, lb=-1.0, ub=1.0),
                BoundClause(index=0, lb=None, ub=0.0, closed_strict=True),
            ),
            norm_budgets=(),
        ),
        _quiet_model(),
    )

    # (d) Non-topological branch_groups order (Finding 2): child group listed before parent group
    non_topo_infeasible = SimilarityRegion(
        n=1,
        x_orig=(0.5,),
        categorical_blocks=(),
        bound_clauses=(
            BoundClause(index=0, lb=0.0, ub=1.0, guards=()),
            BoundClause(index=0, lb=0.0, ub=1.0, guards=(1,)),
            BoundClause(index=0, lb=0.8, ub=1.0, guards=(2,)),
            BoundClause(index=0, lb=0.0, ub=0.2, guards=(1, 3)),
            BoundClause(index=0, lb=0.8, ub=1.0, guards=(1, 4)),
        ),
        norm_budgets=(),
        branch_groups=(
            DisjunctionBranches(guards=(3, 4), parent=1),
            DisjunctionBranches(guards=(1, 2), parent=None),
        ),
    )
    with pytest.raises(ValueError):
        encode_region(non_topo_infeasible, _quiet_model())

    # And when x_orig satisfies sibling branch 2 (parent 1 inactive), _verify_x_orig succeeds
    non_topo_branch2_valid = SimilarityRegion(
        n=1,
        x_orig=(0.9,),
        categorical_blocks=(),
        bound_clauses=non_topo_infeasible.bound_clauses,
        norm_budgets=(),
        branch_groups=non_topo_infeasible.branch_groups,
    )
    encode_region(non_topo_branch2_valid, _quiet_model())

    # (e) R8: unbounded prefix scope (ub=None globally)
    with pytest.raises(ValueError):
        encode_region(
            SimilarityRegion(
                n=1,
                x_orig=(0.0,),
                categorical_blocks=(),
                bound_clauses=(BoundClause(index=0, lb=-1.0, ub=None),),
                norm_budgets=(),
            ),
            _quiet_model(),
        )


def test_c6_duplicate_idempotent_clauses_budgets_and_name_suffixes():
    """C6: compile_region -> encode_region (duplicate-idempotent, R12, R13)."""
    formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0 ∧ ||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "(x[0] < 0.3 ∧ x[0] < 0.3 ∧ "
        "||x[0:2] - x_orig[0:2]||_1 <= 0.4 ∧ ||x[0:2] - x_orig[0:2]||_1 <= 0.4 ∧ "
        "(x[0:1] = x_orig[0:1] ∨ x[1:2] = x_orig[1:2]))"
    )
    region = compile_region(formula, (0.0, 0.0), (0, 1), ())

    assert len([c for c in region.bound_clauses if not c.guards and not c.closed_strict]) == 2
    assert len([c for c in region.bound_clauses if c.closed_strict]) == 1
    assert len(region.norm_budgets) == 1

    model = _quiet_model("c6")
    encode_region(region, model)
    names = {c.ConstrName for c in model.getConstrs()}
    assert "pin_i0_eq_0_g1" in names
    assert "pin_i0_eq_0_g1#2" in names


def test_c7_degradation_bare_atom_branches_and_single_branch_or():
    """C7: compile_region (degradation of bare-atom 4-way Or and duplicate-branch 1-way Or, R13)."""
    spec = parse_testcase("test_cases/task3/task3_7.toml")
    r_bare = compile_region(
        spec.general_info.formula,
        spec.input.input,
        spec.input.continuous_features,
        spec.input.categorical_features,
    )
    assert r_bare.branch_groups == (DisjunctionBranches(guards=(1, 2, 3, 4), parent=None),)

    # Duplicate-branch Or(A, A) deduplicates to 1 branch and degrades to 0 branch groups
    r_collapsed = compile_region(
        "(||x[0:1] - x_orig[0:1]||_inf <= 1.0) ∧ (x[0] <= 0.5 ∨ x[0] <= 0.5)",
        (0.0,),
        (0,),
        (),
    )
    assert r_collapsed.branch_groups == ()
    assert r_collapsed.global_bounds() == ((-1.0, 0.5),)


def test_c8_ordering_reversed_operands_and_guard_chain_order():
    """C8: compile_region -> SimilarityRegion (ordering)."""
    f_canon = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 0.4 ∧ x[2:4] = x_orig[2:4]) ∧ "
        "((x[0] < 0.2 ∧ (x[1] <= -0.1 ∨ x[1] >= 0.1)) ∨ (x[0] >= 0.2))"
    )
    f_rev = (
        "(0.4 >= ||x[0:2] - x_orig[0:2]||_inf ∧ x_orig[2:4] = x[2:4]) ∧ "
        "((0.2 > x[0] ∧ (-0.1 >= x[1] ∨ 0.1 <= x[1])) ∨ (0.2 <= x[0]))"
    )
    r1 = compile_region(f_canon, (0.0, 0.2, 1.0, 0.0), (0, 1), ((2, 3),))
    r2 = compile_region(f_rev, (0.0, 0.2, 1.0, 0.0), (0, 1), ((2, 3),))

    assert r1.global_bounds() == r2.global_bounds()
    assert r1.scope_bounds((1,)) == r2.scope_bounds((1,))
    assert r1.scope_bounds((1, 3)) == r2.scope_bounds((1, 3))
    assert r1.scope_bounds((1, 4)) == r2.scope_bounds((1, 4))
    assert r1.path_to(3) == (1, 3)
    assert r1.path_to(4) == (1, 4)


def test_c9_prefix_scope_big_m_on_nested_disjunction_and_guarded_budgets_r9():
    """C9: Prefix-scope big-M rule (R9) on nested bounds, lower strict bounds, and guarded L1/L2 budgets."""
    region = SimilarityRegion(
        n=2,
        x_orig=(0.5, 0.0),
        categorical_blocks=(),
        bound_clauses=(
            BoundClause(index=0, lb=0.0, ub=2.0, guards=()),
            BoundClause(index=1, lb=-1.0, ub=1.0, guards=()),
            BoundClause(index=0, lb=None, ub=1.0, guards=(1,)),
            BoundClause(index=0, lb=None, ub=0.6, guards=(1, 3)),
            BoundClause(index=0, lb=0.4, ub=None, guards=(1, 4), closed_strict=True),
            BoundClause(index=0, lb=0.5, ub=None, guards=(2,)),
        ),
        norm_budgets=(
            NormBudget(indices=(0, 1), epsilon=0.3, p=1.0, guards=(1,)),
            NormBudget(indices=(0, 1), epsilon=0.4, p=2.0, guards=(2,)),
        ),
        branch_groups=(
            DisjunctionBranches(guards=(1, 2), parent=None),
            DisjunctionBranches(guards=(3, 4), parent=1),
        ),
    )
    assert len(region.scope_budgets((1,))) == 1
    assert len(region.scope_budgets((2,))) == 1

    model = _quiet_model("c9")
    enc = encode_region(region, model)
    assert model.NumQConstrs == 0
    assert model.NumGenConstrs == 0

    # Check nested upper bound row bnd_i0_le_0.6_g1_g3: M_1 = 2.0 - 0.6 = 1.4, M_3 = 1.0 - 0.6 = 0.4
    nested_constr = model.getConstrByName("bnd_i0_le_0.6_g1_g3")
    assert nested_constr is not None
    row = model.getRow(nested_constr)
    coeffs = {row.getVar(k).VarName: row.getCoeff(k) for k in range(row.size())}
    assert coeffs == {
        "xp_0": pytest.approx(1.0),
        "y_1": pytest.approx(1.4),
        "y_3": pytest.approx(0.4),
    }
    assert nested_constr.RHS == pytest.approx(2.4)

    # Check lower strict row bnd_i0_ge_0.4_cl_g1_g4 is tracked in enc.strict_rows
    assert len(enc.strict_rows) == 1
    assert enc.strict_rows[0][1].ConstrName == "bnd_i0_ge_0.4_cl_g1_g4"

    # Under y_1 = 1, guarded L1 budget caps |xp_0 - 0.5| + |xp_1 - 0.0| <= 0.3
    enc.guards[1].LB = 1.0
    model.setObjective((enc.xp[0] - 0.5) + enc.xp[1], GRB.MAXIMIZE)
    model.optimize()
    assert model.Status == GRB.OPTIMAL
    assert model.ObjVal == pytest.approx(0.3, abs=1e-6)

    # Under y_2 = 1 (y_1 = 0), guarded L1 budget relaxes and guarded L2 budget caps ||xp - x_orig||_2 <= 0.4
    enc.guards[1].LB = 0.0
    enc.guards[2].LB = 1.0
    model.optimize()
    assert model.Status == GRB.OPTIMAL
    true_max = math.sqrt(2.0) * 0.4
    assert true_max - 1e-6 <= model.ObjVal <= true_max * (1.0 + 1e-3)
