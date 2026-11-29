import gurobipy as gp
from gurobipy import GRB
import math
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
    SimilarityRegion,
)
from project_code.utils.task_parsing import parse_testcase


def test_target_box_construction_from_flat_and_invariants():
    spec0 = parse_testcase("test_cases/task1/task1_0.toml")
    box = TargetBox.from_flat(spec0.input.target)

    assert len(box.lb) == 50
    assert len(box.ub) == 50
    assert box.lb == tuple(float(v) for v in spec0.input.target[:50])
    assert box.ub == tuple(float(v) for v in spec0.input.target[50:])
    assert all(l <= u for l, u in zip(box.lb, box.ub))

    # Reject empty, mismatched lengths, odd flat length, non-finite, bool, and lb > ub
    with pytest.raises(ValueError):
        TargetBox(lb=(), ub=())
    with pytest.raises(ValueError):
        TargetBox(lb=(0.0, 1.0), ub=(1.0,))
    with pytest.raises(ValueError):
        TargetBox.from_flat(())
    with pytest.raises(ValueError):
        TargetBox.from_flat((0.0, 1.0, 2.0))
    with pytest.raises(ValueError):
        TargetBox(lb=(0.0,), ub=(math.inf,))
    with pytest.raises(ValueError):
        TargetBox(lb=(math.nan,), ub=(1.0,))
    with pytest.raises(ValueError):
        TargetBox(lb=(2.0,), ub=(1.0,))
    with pytest.raises(TypeError):
        TargetBox(lb=(True,), ub=(1.0,))
    with pytest.raises(TypeError):
        TargetBox(lb=[0.0], ub=(1.0,))  # type: ignore[arg-type]


def test_evaluate_candidate_five_step_decision_tree():
    box2 = TargetBox(lb=(-1.0, -1.0), ub=(1.0, 1.0))

    # Step 1: Categorical one-hot check (task1_14 has free block (5, 6))
    spec14 = parse_testcase("test_cases/task1/task1_14.toml")
    r14 = compile_region(
        spec14.general_info.formula,
        spec14.input.input,
        spec14.input.continuous_features,
        spec14.input.categorical_features,
    )
    box50 = TargetBox.from_flat(spec14.input.target)
    bad_cat = list(spec14.input.input)
    bad_cat[5], bad_cat[6] = 0.5, 0.5
    ev_cat = evaluate_candidate(bad_cat, r14, box50)
    assert ev_cat.status == CandidateStatus.OUTSIDE_REGION

    # Step 2: Global L2 exact Euclidean check rejects outer-polygon corner
    r_l2 = compile_region(
        "||x[0:2] - x_orig[0:2]||_2 <= 1.0",
        (0.0, 0.0),
        (0, 1),
        (),
    )
    # (0.7073, 0.7073) has Euclidean norm ~ 1.00027 > 1.0 (sits in the outer tangent corner)
    ev_l2_corner = evaluate_candidate((0.7073, 0.7073), r_l2, box2)
    assert ev_l2_corner.status == CandidateStatus.OUTSIDE_REGION

    # Step 3 & Step 4: Disjunction branch search and strict boundary detection on task1_4
    spec4 = parse_testcase("test_cases/task1/task1_4.toml")
    r4 = compile_region(
        spec4.general_info.formula,
        spec4.input.input,
        spec4.input.continuous_features,
        spec4.input.categorical_features,
    )
    box4 = TargetBox.from_flat(spec4.input.target)

    # Point on x[0] = 1.0187 where branch 2 is violated (x[2] shifted by +0.5 > 0.2),
    # so only branch 1 is eligible and hits closed_strict x[0] < 1.0187
    x_hit_b1 = list(spec4.input.input)
    x_hit_b1[0] = 1.0187
    x_hit_b1[2] = spec4.input.input[2] + 0.5
    ev_strict = evaluate_candidate(x_hit_b1, r4, box4)
    assert ev_strict.status == CandidateStatus.ON_STRICT_BOUNDARY
    assert ev_strict.hit_strict_clauses == (
        BoundClause(index=0, lb=None, ub=1.0187, guards=(1,), closed_strict=True),
    )

    # Point on x[0] = 1.0187 where branch 2 (x[0] >= 1.0187, non-strict) IS satisfied:
    # Step 4 sees a valid branch without strict violation -> proceeds to Step 5
    x_valid_b2 = list(spec4.input.input)
    x_valid_b2[0] = 1.0187
    ev_b2_inside = evaluate_candidate(
        x_valid_b2,
        r4,
        box4,
        forward_fn=lambda _: tuple(0.5 * (l + u) for l, u in zip(box4.lb, box4.ub)),
    )
    assert ev_b2_inside.status == CandidateStatus.RELAXATION_FALSE_POSITIVE
    assert ev_b2_inside.true_margin is not None and ev_b2_inside.true_margin <= 0.0

    # Step 5: Valid interior point whose forward_fn escapes the target box -> CONFIRMED_WITNESS
    ev_witness = evaluate_candidate(
        x_valid_b2,
        r4,
        box4,
        forward_fn=lambda _: (box4.ub[0] + 0.125,) + tuple(
            0.5 * (l + u) for l, u in zip(box4.lb[1:], box4.ub[1:])
        ),
    )
    assert ev_witness.status == CandidateStatus.CONFIRMED_WITNESS
    assert ev_witness.true_margin == pytest.approx(0.125)


def _make_quiet_model() -> gp.Model:
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return gp.Model("test_output_protocol", env=env)


def test_verify_box_certified_witness_and_relaxation_false_positive():
    # 1. All faces certified -> verified=True, status="verified"
    r_box = compile_region(
        "||x[0:2] - x_orig[0:2]||_inf <= 0.5",
        (0.0, 0.0),
        (0, 1),
        (),
    )
    m1 = _make_quiet_model()
    enc1 = encode_region(r_box, m1)
    v1 = verify_box(
        m1,
        enc1.xp,
        lb=(-0.6, -0.6),
        ub=(0.6, 0.6),
        time_limit=10.0,
        region=r_box,
        region_encoding=enc1,
        forward_fn=lambda x: x,
    )
    assert isinstance(v1, Verdict)
    assert v1.verified is True
    assert v1.status == "verified"
    assert v1.solves_run == 4
    assert v1.worst_margin == pytest.approx(-0.1, abs=1e-5)
    assert v1.witness is None

    # 2. Genuine interior escape on coordinate 1 upper face -> early exit at solve 3 with witness
    m2 = _make_quiet_model()
    enc2 = encode_region(r_box, m2)
    v2 = verify_box(
        m2,
        enc2.xp,
        lb=(-0.6, -0.6),
        ub=(0.6, 0.25),
        time_limit=10.0,
        region=r_box,
        region_encoding=enc2,
        forward_fn=lambda x: x,
    )
    assert v2.verified is False
    assert v2.status == "witness"
    assert v2.solves_run == 3
    assert v2.witness is not None
    assert v2.witness[1] > 0.25

    # 3a. RELAXATION_FALSE_POSITIVE: MILP output has +0.2 outer-envelope slack, but forward_fn stays inside
    m3 = _make_quiet_model()
    enc3 = encode_region(r_box, m3)
    z0_relaxed = m3.addVar(lb=-2.0, ub=2.0, name="z0_relaxed")
    slack = m3.addVar(lb=0.0, ub=0.2, name="slack")
    m3.addLConstr(z0_relaxed == enc3.xp[0] + slack, name="eq_z0_relaxed")
    m3.update()
    v3 = verify_box(
        m3,
        (z0_relaxed, enc3.xp[1]),
        lb=(-0.6, -0.6),
        ub=(0.6, 0.6),
        time_limit=10.0,
        region=r_box,
        region_encoding=enc3,
        forward_fn=lambda x: x,
    )
    assert v3.verified is False
    assert v3.status == "timeout"
    assert v3.witness is None
    assert v3.solves_run == 1

    # 3b. OUTSIDE_REGION on L2 outer-polygon corner: MILP polygon corner pokes past sqrt(2),
    # exact L2 rejects the corner -> fails safe to status="timeout", witness=None
    r_l2 = compile_region(
        "||x[0:2] - x_orig[0:2]||_2 <= 1.0",
        (0.0, 0.0),
        (0, 1),
        (),
    )
    m4 = _make_quiet_model()
    enc4 = encode_region(r_l2, m4)
    z_diag = m4.addVar(lb=-3.0, ub=3.0, name="z_diag")
    m4.addLConstr(z_diag == enc4.xp[0] + enc4.xp[1], name="eq_z_diag")
    m4.update()
    v4 = verify_box(
        m4,
        (z_diag,),
        lb=(-math.sqrt(2.0),),
        ub=(math.sqrt(2.0),),
        time_limit=10.0,
        tol=1e-6,
        region=r_l2,
        region_encoding=enc4,
        forward_fn=lambda x: (x[0] + x[1],),
    )
    assert v4.verified is False
    assert v4.status == "timeout"
    assert v4.witness is None


def test_verify_box_strict_boundary_tau_resolve_and_sibling_invariance():
    formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "((x[0] < 0.5 ∧ ||x[1:2] - x_orig[1:2]||_inf <= 1.0) ∨ "
        "(x[0] >= 0.5 ∧ ||x[1:2] - x_orig[1:2]||_inf <= 0.0))"
    )
    region = compile_region(formula, (0.0, 0.0), (0, 1), ())

    # Scenario A: First solve hits closed strict boundary (0.5, 1.0); tau=1e-5 re-solve
    # finds interior witness (0.49999, 1.0) and leaves model constraint count unchanged.
    m_a = _make_quiet_model()
    enc_a = encode_region(region, m_a)
    z_a = m_a.addVar(lb=-5.0, ub=5.0, name="z_a")
    m_a.addLConstr(z_a == enc_a.xp[0] + enc_a.xp[1], name="eq_z_a")
    m_a.update()
    constrs_before = m_a.NumConstrs

    v_a = verify_box(
        m_a,
        (z_a,),
        lb=(-5.0,),
        ub=(1.4,),
        time_limit=10.0,
        region=region,
        region_encoding=enc_a,
        forward_fn=lambda x: (x[0] + x[1],),
    )
    assert v_a.verified is False
    assert v_a.status == "witness"
    assert v_a.solves_run == 2  # 1 initial solve + 1 tau re-solve on Face 0
    assert v_a.witness == pytest.approx((0.5 - 1e-5, 1.0), abs=1e-7)
    assert m_a.NumConstrs == constrs_before

    # Scenario B: Escape exists ONLY on the closed strict boundary line x[0] = 0.5 (z = 2*0.5 + 1.5*1 = 2.5);
    # after tau=1e-5 nudge, max is 2.49998 <= ub (2.499985), so the face certifies!
    m_b = _make_quiet_model()
    enc_b = encode_region(region, m_b)
    z_b = m_b.addVar(lb=-5.0, ub=5.0, name="z_b")
    m_b.addLConstr(z_b == 2.0 * enc_b.xp[0] + 1.5 * enc_b.xp[1], name="eq_z_b")
    m_b.update()

    v_b = verify_box(
        m_b,
        (z_b,),
        lb=(-5.0,),
        ub=(2.499985,),
        time_limit=10.0,
        tol=1e-6,
        region=region,
        region_encoding=enc_b,
        forward_fn=lambda x: (2.0 * x[0] + 1.5 * x[1],),
    )
    assert v_b.verified is True
    assert v_b.status == "verified"
    assert v_b.solves_run == 3  # Face 0 max (1 + 1 tau re-solve) + Face 0 min (1)
    assert v_b.witness is None

    # Scenario C: Sibling branch invariance under tau re-solve (M adjusted by +tau).
    # First solve picks Branch 1 at (0.5, 1.0) with z = 1.000005; tau re-solve nudges Branch 1
    # down to 0.999995 and hops to Branch 2's full un-shaved boundary (1.0, 0.0) with z = 1.0 > 0.999992.
    m_c = _make_quiet_model()
    enc_c = encode_region(region, m_c)
    z_c = m_c.addVar(lb=-5.0, ub=5.0, name="z_c")
    m_c.addLConstr(z_c == enc_c.xp[0] + 0.500005 * enc_c.xp[1], name="eq_z_c")
    m_c.update()

    v_c = verify_box(
        m_c,
        (z_c,),
        lb=(-5.0,),
        ub=(0.999992,),
        time_limit=10.0,
        tol=1e-6,
        region=region,
        region_encoding=enc_c,
        forward_fn=lambda x: (x[0] + 0.500005 * x[1],),
    )
    assert v_c.verified is False
    assert v_c.status == "witness"
    assert v_c.witness == pytest.approx((1.0, 0.0), abs=1e-7)


def _build_presolve_aggregate_bug_model() -> tuple[gp.Model, gp.Var]:
    """11-row minimal repro from task1_1 where Gurobi 12.0.3 default Presolve
    falsely returns INFEASIBLE(3) while Presolve=0 returns OPTIMAL(2)."""
    m = _make_quiet_model()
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
    return m, g185_z


def test_verify_box_presolve_retry_guard_and_crash_free_fail_safe():
    # 1. Live Gurobi 12.0.3 Presolve Aggregate bug recovery:
    # Default solve returns Status 3 (INFEASIBLE); Presolve=0 retry recovers OPTIMAL and certifies!
    m_bug, g185_z = _build_presolve_aggregate_bug_model()
    v_recovered = verify_box(
        m_bug,
        (g185_z,),
        lb=(-0.20,),
        ub=(-0.10,),
        time_limit=10.0,
    )
    assert v_recovered.verified is True
    assert v_recovered.status == "verified"
    # Each of the 2 faces triggers 1 failed default presolve + 1 successful Presolve=0 retry = 4 solves
    assert v_recovered.solves_run == 4
    assert m_bug.Params.Presolve == -1

    # 2. Genuinely infeasible model retries once with Presolve=0 and fails safe to timeout (never verified, never crashes)
    m_inf = _make_quiet_model()
    x_inf = m_inf.addVar(lb=0.0, ub=1.0, name="x_inf")
    m_inf.addLConstr(x_inf >= 0.8, name="c_ge")
    m_inf.addLConstr(x_inf <= 0.2, name="c_le")
    m_inf.update()
    v_inf = verify_box(m_inf, (x_inf,), lb=(-1.0,), ub=(2.0,), time_limit=10.0)
    assert v_inf.verified is False
    assert v_inf.status == "timeout"
    assert v_inf.solves_run == 2
    assert v_inf.witness is None
    assert m_inf.Params.Presolve == -1

    # 3. Genuinely unbounded model retries once with Presolve=0 and fails safe to timeout
    m_unbd = _make_quiet_model()
    x_unbd = m_unbd.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name="x_unbd")
    m_unbd.update()
    v_unbd = verify_box(m_unbd, (x_unbd,), lb=(-1.0,), ub=(1.0,), time_limit=10.0)
    assert v_unbd.verified is False
    assert v_unbd.status == "timeout"
    assert v_unbd.solves_run == 2
    assert v_unbd.witness is None
    assert m_unbd.Params.Presolve == -1


def test_qa_defects_non_topological_groups_multi_branch_strict_union_and_tau_incumbent_guard():
    box1 = TargetBox(lb=(-10.0,), ub=(0.0,))

    # Defect 1: Non-topological branch_groups (child group listed before parent group)
    non_topo = SimilarityRegion(
        n=1,
        x_orig=(0.9,),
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
    # x = (0.5,) satisfies parent guard 1, but violates BOTH child guards (1, 3) and (1, 4)
    # and violates sibling parent guard 2 -> must be OUTSIDE_REGION!
    ev_non_topo = evaluate_candidate((0.5,), non_topo, box1)
    assert ev_non_topo.status == CandidateStatus.OUTSIDE_REGION

    # Defect 2: Simultaneous multi-branch strict-boundary corner hit
    # Branch 1: x[0] < 0.5, x[1] <= 1.0; Branch 2: x[0] <= 0.5, x[1] < 1.0
    r_corner = compile_region(
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "((x[0] < 0.5 ∧ x[1] <= 1.0) ∨ (x[0] <= 0.5 ∧ x[1] < 1.0))",
        (0.0, 0.0),
        (0, 1),
        (),
    )
    ev_corner = evaluate_candidate((0.5, 1.0), r_corner, box1)
    assert ev_corner.status == CandidateStatus.ON_STRICT_BOUNDARY
    assert len(ev_corner.hit_strict_clauses) == 2

    m_corner = _make_quiet_model()
    enc_corner = encode_region(r_corner, m_corner)
    z_corner = m_corner.addVar(lb=-5.0, ub=5.0, name="z_corner")
    m_corner.addLConstr(z_corner == enc_corner.xp[0] + enc_corner.xp[1], name="eq_z_corner")
    m_corner.update()
    v_corner = verify_box(
        m_corner,
        (z_corner,),
        lb=(-5.0,),
        ub=(1.499995,),
        time_limit=10.0,
        tol=1e-6,
        region=r_corner,
        region_encoding=enc_corner,
        forward_fn=lambda x: (x[0] + x[1],),
    )
    assert v_corner.verified is True
    assert v_corner.status == "verified"
    assert v_corner.solves_run == 3





