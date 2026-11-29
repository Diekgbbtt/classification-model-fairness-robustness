"""Integration-tier contract tests mechanising C1..C9 from reference/output-protocol-assertions.md."""

import math
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pytest

from project_code.encoder.output.protocol import (
    CandidateEvaluation,
    CandidateStatus,
    TargetBox,
    Verdict,
    evaluate_candidate,
    verify_box,
)
from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.encoder import encode_region
from project_code.encoder.similarity_region.region import (
    BoundClause,
    DisjunctionBranches,
    NormBudget,
    SimilarityRegion,
)
from project_code.utils.task_parsing import parse_testcase


def _quiet_model(name: str = "output_contract") -> gp.Model:
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return gp.Model(name, env=env)


def test_c1_target_box_success_flat_deserialization_and_degenerate_walls():
    """C1: parse_testcase -> TargetBox.from_flat / TargetBox (success, numpy arrays, degenerate walls)."""
    spec0 = parse_testcase("test_cases/task1/task1_0.toml")
    box = TargetBox.from_flat(spec0.input.target)

    assert len(box.lb) == 50
    assert len(box.ub) == 50
    assert box.lb == tuple(float(v) for v in spec0.input.target[:50])
    assert box.ub == tuple(float(v) for v in spec0.input.target[50:])
    assert all(isinstance(v, float) for v in box.lb + box.ub)
    assert all(l <= u for l, u in zip(box.lb, box.ub))

    # 1D NumPy float32 array and int bounds normalize cleanly to float tuples
    arr_box = TargetBox.from_flat(np.array([-1.5, -0.5, 1.5, 0.5], dtype=np.float32))
    assert arr_box.lb == (-1.5, -0.5)
    assert arr_box.ub == (1.5, 0.5)
    assert all(type(v) is float for v in arr_box.lb + arr_box.ub)

    # Degenerate zero-width interval (lb == ub) is valid
    deg_box = TargetBox(lb=(0.25, -1), ub=(0.25, -1))
    assert deg_box.lb == (0.25, -1.0)
    assert deg_box.ub == (0.25, -1.0)


def test_c2_malformed_target_box_candidate_and_verify_box_dimensions():
    """C2: TargetBox / evaluate_candidate / verify_box (malformed rejections)."""
    with pytest.raises(ValueError):
        TargetBox(lb=(), ub=())
    with pytest.raises(ValueError):
        TargetBox(lb=(0.0, 1.0), ub=(1.0,))
    with pytest.raises(ValueError):
        TargetBox.from_flat(())
    with pytest.raises(ValueError):
        TargetBox.from_flat((0.0, 1.0, 2.0))
    with pytest.raises(ValueError):
        TargetBox.from_flat("1234")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TargetBox.from_flat(1234)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TargetBox(lb=(0.0,), ub=(math.inf,))
    with pytest.raises(ValueError):
        TargetBox(lb=(-math.inf,), ub=(0.0,))
    with pytest.raises(ValueError):
        TargetBox(lb=(math.nan,), ub=(1.0,))
    with pytest.raises(ValueError):
        TargetBox(lb=(1.000001,), ub=(1.0,))
    with pytest.raises(TypeError):
        TargetBox(lb=(True,), ub=(1.0,))
    with pytest.raises(TypeError):
        TargetBox(lb=(np.bool_(False),), ub=(1.0,))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TargetBox(lb=[0.0], ub=(1.0,))  # type: ignore[arg-type]

    r1 = compile_region("||x[0:2] - x_orig[0:2]||_inf <= 0.5", (0.0, 0.0), (0, 1), ())
    box2 = TargetBox(lb=(-1.0, -1.0), ub=(1.0, 1.0))

    # Candidate length mismatch
    with pytest.raises(ValueError):
        evaluate_candidate((0.0,), r1, box2)

    # forward_fn output length mismatch
    with pytest.raises(ValueError):
        evaluate_candidate((0.0, 0.0), r1, box2, forward_fn=lambda _: (0.0,))

    # verify_box outputs length mismatch vs TargetBox
    m = _quiet_model("c2")
    enc = encode_region(r1, m)
    with pytest.raises(ValueError):
        verify_box(m, enc.xp, lb=(-1.0,), ub=(1.0,))


def test_c3_steps_1_and_2_reject_categorical_global_bound_l1_and_l2_polygon_corners():
    """C3: evaluate_candidate Steps 1 and 2 (OUTSIDE_REGION on categorical, global bound, L1, L2 corner)."""
    # (a) Step 1: categorical one-hot violation on task1_14 (fractional [0.5, 0.5] and zero sum [0.0, 0.0])
    spec14 = parse_testcase("test_cases/task1/task1_14.toml")
    r14 = compile_region(
        spec14.general_info.formula,
        spec14.input.input,
        spec14.input.continuous_features,
        spec14.input.categorical_features,
    )
    box14 = TargetBox.from_flat(spec14.input.target)
    called = False

    def _never_called(_):
        nonlocal called
        called = True
        return box14.lb

    x_frac = list(spec14.input.input)
    x_frac[5], x_frac[6] = 0.5, 0.5
    ev_frac = evaluate_candidate(x_frac, r14, box14, forward_fn=_never_called)
    assert ev_frac == CandidateEvaluation(
        status=CandidateStatus.OUTSIDE_REGION,
        x=tuple(float(v) for v in x_frac),
        true_margin=None,
        hit_strict_clauses=(),
    )

    x_zero_sum = list(spec14.input.input)
    x_zero_sum[5], x_zero_sum[6] = 0.0, 0.0
    ev_zero = evaluate_candidate(x_zero_sum, r14, box14, forward_fn=_never_called)
    assert ev_zero.status == CandidateStatus.OUTSIDE_REGION

    # (b) Step 2a: global non-strict BoundClause violation beyond tol on task1_0
    spec0 = parse_testcase("test_cases/task1/task1_0.toml")
    r0 = compile_region(
        spec0.general_info.formula,
        spec0.input.input,
        spec0.input.continuous_features,
        spec0.input.categorical_features,
    )
    box0 = TargetBox.from_flat(spec0.input.target)
    x_hi = list(spec0.input.input)
    x_hi[0] = spec0.input.input[0] + 0.4505 + 2e-6
    assert evaluate_candidate(x_hi, r0, box0, forward_fn=_never_called).status == CandidateStatus.OUTSIDE_REGION

    x_lo = list(spec0.input.input)
    x_lo[0] = spec0.input.input[0] - 0.4505 - 2e-6
    assert evaluate_candidate(x_lo, r0, box0, forward_fn=_never_called).status == CandidateStatus.OUTSIDE_REGION

    # (c) Step 2b: global L1 NormBudget violation beyond epsilon + tol on task1_11
    spec11 = parse_testcase("test_cases/task1/task1_11.toml")
    r11 = compile_region(
        spec11.general_info.formula,
        spec11.input.input,
        spec11.input.continuous_features,
        spec11.input.categorical_features,
    )
    box11 = TargetBox.from_flat(spec11.input.target)
    x_l1 = list(spec11.input.input)
    x_l1[1] = spec11.input.input[1] + 0.30
    x_l1[2] = spec11.input.input[2] + (0.2342 + 2e-6)
    assert evaluate_candidate(x_l1, r11, box11, forward_fn=_never_called).status == CandidateStatus.OUTSIDE_REGION

    # (d) Step 2c: global L2 NormBudget exact Euclidean check rejects outer tangent polygon corner
    r_l2 = compile_region("||x[0:2] - x_orig[0:2]||_2 <= 1.0", (0.0, 0.0), (0, 1), ())
    box2 = TargetBox(lb=(-1.0, -1.0), ub=(1.0, 1.0))
    ev_l2 = evaluate_candidate((0.7073, 0.7073), r_l2, box2, forward_fn=_never_called)
    assert ev_l2.status == CandidateStatus.OUTSIDE_REGION
    assert called is False


def test_c4_step_3_nested_disjunction_and_non_topological_branch_group_order():
    """C4: evaluate_candidate Step 3 (nested disjunctions with guarded L1/L2 budgets and non-topological group order)."""
    parent_grp = DisjunctionBranches(guards=(1, 2), parent=None)
    child_grp = DisjunctionBranches(guards=(3, 4), parent=1)
    clauses = (
        BoundClause(index=0, lb=0.0, ub=1.0, guards=()),
        BoundClause(index=1, lb=0.0, ub=1.0, guards=()),
        BoundClause(index=0, lb=0.0, ub=0.8, guards=(1,)),
        BoundClause(index=0, lb=0.85, ub=1.0, guards=(2,)),
        BoundClause(index=0, lb=0.0, ub=0.3, guards=(1, 3)),
        BoundClause(index=0, lb=0.6, ub=0.8, guards=(1, 4)),
    )
    budgets = (
        NormBudget(indices=(0, 1), epsilon=0.25, p=1.0, guards=(1, 3)),
        NormBudget(indices=(0, 1), epsilon=0.20, p=2.0, guards=(1, 4)),
    )
    r_topo = SimilarityRegion(
        n=2,
        x_orig=(0.1, 0.1),
        categorical_blocks=(),
        bound_clauses=clauses,
        norm_budgets=budgets,
        branch_groups=(parent_grp, child_grp),
    )
    r_non_topo = SimilarityRegion(
        n=2,
        x_orig=(0.1, 0.1),
        categorical_blocks=(),
        bound_clauses=clauses,
        norm_budgets=budgets,
        branch_groups=(child_grp, parent_grp),
    )
    box = TargetBox(lb=(-5.0, -5.0), ub=(0.0, 0.0))

    probes = [
        # Violates both child branches (1, 3) and (1, 4) and sibling parent (2,)
        ((0.45, 0.1), CandidateStatus.OUTSIDE_REGION),
        # Satisfies child branch (1, 3) bounds [0.0, 0.3], but violates guarded L1 budget (|0.3-0.1| + |0.3-0.1| = 0.4 > 0.25)
        ((0.3, 0.3), CandidateStatus.OUTSIDE_REGION),
        # Satisfies child branch (1, 3) bounds and guarded L1 budget (|0.2-0.1| + |0.2-0.1| = 0.2 <= 0.25)
        ((0.2, 0.2), CandidateStatus.CONFIRMED_WITNESS),
        # Satisfies sibling parent branch (2,) where neither child (1, 3) nor (1, 4) is active
        ((0.9, 0.9), CandidateStatus.CONFIRMED_WITNESS),
    ]
    for pt, expected in probes:
        assert evaluate_candidate(pt, r_topo, box).status == expected
        assert evaluate_candidate(pt, r_non_topo, box).status == expected


def test_c5_step_4_overlapping_non_strict_branch_and_multi_branch_strict_hit_union():
    """C5: evaluate_candidate Step 4 (empty-valid strict hit on overlapping branch vs multi-branch strict union)."""
    # (a) Overlapping non-strict Branch 2 on task1_4 at x[0] = 1.0187 yields VALID_INTERIOR (0 strict hits)
    spec4 = parse_testcase("test_cases/task1/task1_4.toml")
    r4 = compile_region(
        spec4.general_info.formula,
        spec4.input.input,
        spec4.input.continuous_features,
        spec4.input.categorical_features,
    )
    box4 = TargetBox.from_flat(spec4.input.target)
    x_on_b2 = list(spec4.input.input)
    x_on_b2[0] = 1.0187
    ev_b2 = evaluate_candidate(x_on_b2, r4, box4)
    assert ev_b2.status == CandidateStatus.CONFIRMED_WITNESS
    assert ev_b2.hit_strict_clauses == ()

    # (b) Multi-branch corner (0.5, 1.0) where Branch 1 hits x[0] < 0.5 and Branch 2 hits x[1] < 1.0
    r_corner = compile_region(
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "((x[0] < 0.5 ∧ x[1] <= 1.0) ∨ (x[0] <= 0.5 ∧ x[1] < 1.0))",
        (0.0, 0.0),
        (0, 1),
        (),
    )
    box2 = TargetBox(lb=(-1.0, -1.0), ub=(1.0, 1.0))
    ev_corner = evaluate_candidate((0.5, 1.0), r_corner, box2)
    assert ev_corner.status == CandidateStatus.ON_STRICT_BOUNDARY
    assert ev_corner.hit_strict_clauses == (
        BoundClause(index=0, lb=None, ub=0.5, guards=(1,), closed_strict=True),
        BoundClause(index=1, lb=None, ub=1.0, guards=(2,), closed_strict=True),
    )

    # Also check lower strict boundary hit (x[0] > -0.5)
    r_lo_strict = compile_region(
        "(||x[0:1] - x_orig[0:1]||_inf <= 1.0) ∧ (x[0] > -0.5)",
        (0.0,),
        (0,),
        (),
    )
    box1 = TargetBox(lb=(-1.0,), ub=(1.0,))
    ev_lo = evaluate_candidate((-0.5,), r_lo_strict, box1)
    assert ev_lo.status == CandidateStatus.ON_STRICT_BOUNDARY
    assert ev_lo.hit_strict_clauses == (
        BoundClause(index=0, lb=-0.5, ub=None, guards=(), closed_strict=True),
    )


def test_c6_step_5_relaxation_false_positive_degradation_vs_confirmed_witness():
    """C6: evaluate_candidate Step 5 -> verify_box (RELAXATION_FALSE_POSITIVE vs CONFIRMED_WITNESS)."""
    r = compile_region("||x[0:2] - x_orig[0:2]||_inf <= 0.5", (0.0, 0.0), (0, 1), ())
    box = TargetBox(lb=(-0.6, -0.6), ub=(0.6, 0.6))

    # (a) Strictly inside TargetBox -> true_margin = -0.1 <= 0.0 -> RELAXATION_FALSE_POSITIVE
    ev_inside = evaluate_candidate((0.5, 0.5), r, box, forward_fn=lambda x: x)
    assert ev_inside.status == CandidateStatus.RELAXATION_FALSE_POSITIVE
    assert ev_inside.true_margin == pytest.approx(-0.1)

    # (b) Exactly on TargetBox wall -> true_margin = 0.0 <= 0.0 -> RELAXATION_FALSE_POSITIVE
    ev_wall = evaluate_candidate((0.5, 0.5), r, box, forward_fn=lambda _: (0.6, 0.0))
    assert ev_wall.status == CandidateStatus.RELAXATION_FALSE_POSITIVE
    assert ev_wall.true_margin == pytest.approx(0.0)

    # (c) Escapes TargetBox -> true_margin = +0.125 > 0.0 -> CONFIRMED_WITNESS
    ev_escape = evaluate_candidate((0.5, 0.5), r, box, forward_fn=lambda _: (0.725, 0.0))
    assert ev_escape.status == CandidateStatus.CONFIRMED_WITNESS
    assert ev_escape.true_margin == pytest.approx(0.125)


def test_c7_duplicate_idempotent_verify_box_restores_gurobi_model_and_params():
    """C7: Duplicate/replayed verify_box calls with F4 tau re-solve leave Gurobi model and params unchanged."""
    formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "((x[0] > -0.5 ∧ x[0] < 0.5 ∧ ||x[1:2] - x_orig[1:2]||_inf <= 1.0) ∨ "
        "(x[0] >= 0.5 ∧ ||x[1:2] - x_orig[1:2]||_inf <= 0.0))"
    )
    region = compile_region(formula, (0.0, 0.0), (0, 1), ())
    model = _quiet_model("c7")
    enc = encode_region(region, model)
    z = model.addVar(lb=-5.0, ub=5.0, name="z")
    model.addLConstr(z == enc.xp[0] + enc.xp[1], name="eq_z")
    model.update()
    vars_before = model.NumVars
    constrs_before = model.NumConstrs
    feas_before = model.Params.FeasibilityTol
    int_before = model.Params.IntFeasTol
    opt_before = model.Params.OptimalityTol
    pre_before = model.Params.Presolve
    tl_before = model.Params.TimeLimit
    bd_before = model.Params.BestBdStop
    obj_before = model.Params.BestObjStop

    v1 = verify_box(
        model,
        (z,),
        lb=(-1.4,),
        ub=(1.4,),
        time_limit=10.0,
        region=region,
        region_encoding=enc,
        forward_fn=lambda x: (x[0] + x[1],),
    )
    assert (model.NumVars, model.NumConstrs) == (vars_before, constrs_before)
    assert model.Params.FeasibilityTol == feas_before
    assert model.Params.IntFeasTol == int_before
    assert model.Params.OptimalityTol == opt_before
    assert model.Params.Presolve == pre_before
    assert model.Params.TimeLimit == tl_before
    assert model.Params.BestBdStop == bd_before
    assert model.Params.BestObjStop == obj_before
    assert all("_tau" not in c.ConstrName for c in model.getConstrs())

    v2 = verify_box(
        model,
        (z,),
        lb=(-1.4,),
        ub=(1.4,),
        time_limit=10.0,
        region=region,
        region_encoding=enc,
        forward_fn=lambda x: (x[0] + x[1],),
    )
    assert v1 == v2
    assert v1.witness == v1.witness_inputs
    assert (model.NumVars, model.NumConstrs) == (vars_before, constrs_before)

    # A caller constraint added without an explicit update() must survive the
    # internal reset(). Otherwise verify_box would run on a larger model than
    # the caller built. Prove the row is live by maximizing the constrained
    # coordinate afterwards.
    pending = model.addLConstr(enc.xp[0] <= 0.25, name="pending_caller_row")
    verify_box(
        model,
        (z,),
        lb=(-1.4,),
        ub=(1.4,),
        time_limit=10.0,
        region=region,
        region_encoding=enc,
        forward_fn=lambda x: (x[0] + x[1],),
    )
    assert model.getConstrByName("pending_caller_row") is not None
    model.setObjective(enc.xp[0], GRB.MAXIMIZE)
    model.Params.BestBdStop = GRB.INFINITY
    model.Params.BestObjStop = -GRB.INFINITY
    model.Params.Presolve = -1
    model.optimize()
    assert model.Status == GRB.OPTIMAL
    assert enc.xp[0].X <= 0.25 + 1e-6
    model.remove(pending)
    model.update()


def test_c8_dual_ceiling_soundness_and_tau_resolve_non_escaping_incumbent_guard():
    """C8: verify_box never certifies from ObjVal when ObjBound > rhs + tol and guards tau re-solve incumbent."""
    # (a) Simulated solver gap: ObjVal is inside box (0.0 <= 0.5), but ObjBound is outside box (1.0 > 0.5)
    class _GapModel:
        def __init__(self, obj_val: float, obj_bound: float, sol_count: int = 1):
            self.ObjVal = obj_val
            self.ObjBound = obj_bound
            self.SolCount = sol_count
            self.Status = GRB.TIME_LIMIT

            class _Params:
                TimeLimit = GRB.INFINITY
                BestBdStop = GRB.INFINITY
                BestObjStop = -GRB.INFINITY
                Presolve = -1
                FeasibilityTol = 1e-6
                IntFeasTol = 1e-5
                OptimalityTol = 1e-6

            self.Params = _Params()

        def setObjective(self, _var, _sense):
            pass

        def optimize(self):
            pass

        def reset(self):
            pass

        def update(self):
            pass

    class _DummyVar:
        def __init__(self, x_val: float):
            self.X = x_val

    gap_m = _GapModel(obj_val=0.0, obj_bound=1.0, sol_count=1)
    v_gap = verify_box(
        gap_m,  # type: ignore[arg-type]
        (_DummyVar(0.0),),  # type: ignore[arg-type]
        lb=(-0.5,),
        ub=(0.5,),
        time_limit=10.0,
    )
    assert v_gap.verified is False
    assert v_gap.status == "timeout"
    assert v_gap.witness is None
    assert v_gap.worst_margin == pytest.approx(0.5)

    # (b) confirm callback rejecting candidate also degrades safely to timeout
    m_conf = _quiet_model("c8_confirm")
    x_conf = m_conf.addVar(lb=0.0, ub=1.0, name="x_conf")
    m_conf.update()
    v_conf = verify_box(
        m_conf,
        (x_conf,),
        lb=(-1.0,),
        ub=(0.5,),
        time_limit=10.0,
        inputs=(x_conf,),
        confirm=lambda _: False,
    )
    assert v_conf.verified is False
    assert v_conf.status == "timeout"
    assert v_conf.witness is None


def test_c9_presolve_retry_recovery_and_infeasible_unbounded_fail_safe():
    """C9: Gurobi 12.0.3 Presolve Aggregate bug recovery via Presolve=0 and crash-free fail-safe."""
    m = _quiet_model("c9_bug")
    a130 = m.addVar(lb=-1.220792164861615, ub=-1.1097328081743878, name="a130")
    a135 = m.addVar(lb=-0.5871933773139711, ub=-0.586240959194115, name="a135")
    g178_z = m.addVar(lb=-0.16535655667115454, ub=-0.1167395131416343, name="g178_z")
    g180_z = m.addVar(lb=-0.1484019771925602, ub=-0.13582659473954736, name="g180_z")
    g185_z = m.addVar(lb=-0.1635855854454613, ub=-0.16350765626788563, name="g185_z")
    g185_s0 = m.addVar(vtype=GRB.BINARY, name="g185_s0")

    m.addLConstr(0.11016694107336443 * a130 + g180_z >= -0.27073177512014507, name="g180_h11lo")
    m.addLConstr(0.10919538902548359 * a130 + g180_z >= -0.2696265900473796, name="g180_h12lo")
    m.addLConstr(0.10822383697760274 * a130 + g180_z >= -0.26852768418804335, name="g180_h13lo")
    m.addLConstr(g185_s0 == 1.0, name="g185_sum1")
    m.addLConstr(
        -0.08182244326415387 * a135 + g185_z + 7.792917757568074e-05 * g185_s0
        <= -0.11546205946752633,
        name="g185_z0hi0",
    )
    m.addLConstr(-0.08182244326415387 * a135 + g185_z >= -0.11554005262448329, name="g185_h0lo")
    m.addLConstr(-0.08180486420777253 * a135 + g185_z >= -0.11555036683598695, name="g185_h8lo")
    m.addLConstr(-0.08180486420777253 * a135 + g185_z <= -0.11555029320797675, name="g185_h8hi")
    m.addLConstr(-0.08184013128392201 * a135 + g185_z >= -0.11552967504211718, name="g185_h9lo")
    m.addLConstr(-0.08184013128392201 * a135 + g185_z <= -0.11552960135703635, name="g185_h9hi")
    m.addLConstr(
        0.10421505570411682 * g178_z
        - 0.08200658857822418 * g180_z
        + 0.030116522684693336 * g185_z
        == -0.008726485073566437,
        name="eq_a207",
    )
    m.update()

    verdict = verify_box(m, (g185_z,), lb=(-0.20,), ub=(-0.10,), time_limit=10.0)
    assert verdict.verified is True
    assert verdict.status == "verified"
    assert verdict.solves_run == 4
    assert m.Params.Presolve == -1


def test_c10_encode_region_rejects_a_region_that_excludes_x_orig():
    """C10: encode_region rejects any compiled region whose feasible set excludes x_orig.

    The Similarity Region is always a neighbourhood of the original input, so a
    region that excludes x_orig is malformed. Rejection happens before any
    solve, which keeps an empty region from ever reaching the verdict layer.
    """
    # Contradictory global bounds on one coordinate.
    empty = compile_region("(x[0] <= 0.0) ∧ (x[0] >= 1.0)", (0.5,), (0,), ())
    m1 = _quiet_model("c10_empty")
    with pytest.raises(ValueError, match="violates global bound clause"):
        encode_region(empty, m1)

    # x_orig outside a global L_inf box.
    outside = compile_region(
        "||x[0:2] - x_orig[0:2]||_inf <= 0.25", (0.0, 0.0), (0, 1), ()
    )
    m2 = _quiet_model("c10_outside")
    enc = encode_region(outside, m2)
    assert enc.xp[0].LB == pytest.approx(-0.25)
    assert enc.xp[0].UB == pytest.approx(0.25)

    # x_orig not one-hot on a categorical block.
    bad_cat = SimilarityRegion(
        n=2,
        x_orig=(0.0, 0.5),
        categorical_blocks=((0, 1),),
        bound_clauses=(
            BoundClause(index=0, lb=0.0, ub=1.0, guards=()),
            BoundClause(index=1, lb=0.0, ub=1.0, guards=()),
        ),
        norm_budgets=(),
        branch_groups=(),
    )
    m3 = _quiet_model("c10_cat")
    with pytest.raises(ValueError, match="not one-hot"):
        encode_region(bad_cat, m3)

    # x_orig violates every branch of a disjunction.
    branchy = SimilarityRegion(
        n=1,
        x_orig=(0.5,),
        categorical_blocks=(),
        bound_clauses=(
            BoundClause(index=0, lb=0.0, ub=1.0, guards=()),
            BoundClause(index=0, lb=0.0, ub=0.2, guards=(1,)),
            BoundClause(index=0, lb=0.8, ub=1.0, guards=(2,)),
        ),
        norm_budgets=(),
        branch_groups=(DisjunctionBranches(guards=(1, 2), parent=None),),
    )
    m4 = _quiet_model("c10_branch")
    with pytest.raises(ValueError, match="does not satisfy any branch"):
        encode_region(branchy, m4)


def test_c11_strict_boundary_without_region_encoding_degrades_to_timeout():
    """C11: Step 4 cannot nudge a strict wall without the region encoding.

    With ``region`` but no ``region_encoding`` the protocol has no guard
    switches and no input variables, so it must not certify and must not emit
    a witness. It degrades to timeout.
    """
    region = compile_region(
        "(||x[0:1] - x_orig[0:1]||_inf <= 1.0) ∧ (x[0] < 0.5)",
        (0.0,),
        (0,),
        (),
    )
    model = _quiet_model("c11")
    enc = encode_region(region, model)
    z = model.addVar(lb=-5.0, ub=5.0, name="z_strict")
    model.addLConstr(z == enc.xp[0], name="eq_z_strict")
    model.update()

    # The closed outer wrapper allows x[0] = 0.5, so z reaches 0.5 > 0.25.
    verdict = verify_box(
        model,
        (z,),
        lb=(-1.0,),
        ub=(0.25,),
        time_limit=10.0,
        region=region,
        region_encoding=None,
        forward_fn=lambda x: (x[0],),
    )
    assert verdict.verified is False
    assert verdict.status == "timeout"
    assert verdict.witness is None
    # Without inputs or a region encoding the candidate is the output vector,
    # so Step 4 cannot even see the strict clause. The wall stays uncertified.
    assert verdict.solves_run == 1


def test_c12_none_time_limit_leaves_solver_budget_untouched():
    """C12: time_limit=None does not modify model.Params.TimeLimit."""
    region = compile_region(
        "||x[0:1] - x_orig[0:1]||_inf <= 1.0", (0.0,), (0,), ()
    )
    model = _quiet_model("c12")
    enc = encode_region(region, model)
    z = model.addVar(lb=-5.0, ub=5.0, name="z_none")
    model.addLConstr(z == enc.xp[0], name="eq_z_none")
    model.update()
    model.Params.TimeLimit = 7.5

    verdict = verify_box(
        model,
        (z,),
        lb=(-2.0,),
        ub=(2.0,),
        time_limit=None,
        region=region,
        region_encoding=enc,
        forward_fn=lambda x: (x[0],),
    )
    assert verdict.verified is True
    assert verdict.status == "verified"
    assert verdict.solves_run == 2
    assert model.Params.TimeLimit == pytest.approx(7.5)
