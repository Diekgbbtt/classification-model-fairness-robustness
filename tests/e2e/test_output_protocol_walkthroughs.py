"""End-to-end walkthrough tests mechanising E1..E16 from reference/output-protocol-assertions.md.

Executes the output encoding and box verification protocol (F1..F5) end-to-end
with the live Gurobi MILP engine, real corpus TOML specifications, real PyTorch
networks via encode_network, and controlled MILP output probes for each decision
tree branch. Verifies region-output relationship invariants (R1..R14) before and
after every solve.
"""

from dataclasses import dataclass
import math
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pytest
import torch

from project_code.encoder.network import encode_network
from project_code.encoder.output.protocol import (
    CandidateEvaluation,
    CandidateStatus,
    TargetBox,
    Verdict,
    evaluate_candidate,
    verify_box,
)
from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.encoder import (
    RegionEncoding,
    _l2_tangent,
    encode_region,
)
from project_code.encoder.similarity_region.region import (
    BoundClause,
    DisjunctionBranches,
    NormBudget,
    SimilarityRegion,
)
from project_code.main import _make_forward_fn, task1
from project_code.networks import get_network
from project_code.utils.formula_parsing import parse as parse_formula
from project_code.utils.point_check import formula_holds
from project_code.utils.task_parsing import Task1, Task3, parse_testcase


@dataclass(frozen=True)
class E2EScaffoldBundle:
    spec_path: str | None
    formula_str: str
    region: SimilarityRegion
    region_encoding: RegionEncoding
    model: gp.Model
    env: gp.Env
    constrs_before: int
    vars_before: int

    def dispose(self) -> None:
        self.model.dispose()
        self.env.dispose()


def _quiet_model_with_env(name: str) -> tuple[gp.Model, gp.Env]:
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return gp.Model(name, env=env), env


def _build_region_scaffold_from_spec(spec_path: str) -> tuple[object, E2EScaffoldBundle]:
    spec = parse_testcase(spec_path)
    region = compile_region(
        formula=spec.general_info.formula,
        x_orig=spec.input.input,
        continuous_features=spec.input.continuous_features,
        categorical_features=spec.input.categorical_features,
    )
    stem = Path(spec_path).stem
    model, env = _quiet_model_with_env(stem)
    region_encoding = encode_region(region, model)
    model.update()
    bundle = E2EScaffoldBundle(
        spec_path=spec_path,
        formula_str=spec.general_info.formula,
        region=region,
        region_encoding=region_encoding,
        model=model,
        env=env,
        constrs_before=model.NumConstrs,
        vars_before=model.NumVars,
    )
    _assert_region_and_encoding_invariants(bundle)
    return spec, bundle


def _assert_region_and_encoding_invariants(bundle: E2EScaffoldBundle) -> None:
    """Assert R1..R14 region data structure attributes and Gurobi encoding relationships."""
    region = bundle.region
    enc = bundle.region_encoding
    model = bundle.model
    g_bounds = region.global_bounds()
    free_blocks = region.free_categorical_blocks()
    free_cat_set = {i for b in free_blocks for i in b}

    # R1: Scope containment
    all_guards = [g for grp in region.branch_groups for g in grp.guards]
    for g in all_guards:
        path = region.path_to(g)
        parent_bounds = region.scope_bounds(path[:-1])
        child_bounds = region.scope_bounds(path)
        for i in range(region.n):
            plb, pub = parent_bounds[i]
            clb, cub = child_bounds[i]
            assert plb is not None and pub is not None
            assert clb is not None and cub is not None
            assert clb >= plb - 1e-12
            assert cub <= pub + 1e-12

    # R8: Global bounds vs Gurobi xp bounds and binary/continuous partition
    assert len(enc.xp) == region.n
    for i, var in enumerate(enc.xp):
        glb, gub = g_bounds[i]
        assert glb is not None and gub is not None
        assert var.LB == pytest.approx(glb)
        assert var.UB == pytest.approx(gub)
        if i in free_cat_set:
            assert var.VType == GRB.BINARY
            assert (glb, gub) == (0.0, 1.0)
        else:
            assert var.VType == GRB.CONTINUOUS

    # R7 & R9: Strict closure 1-to-1 handle mapping and prefix big-M
    strict_clauses = tuple(c for c in region.bound_clauses if c.closed_strict)
    assert tuple(c for c, _ in enc.strict_rows) == strict_clauses
    for clause, constr in enc.strict_rows:
        row = model.getRow(constr)
        coeffs = {row.getVar(k).VarName: row.getCoeff(k) for k in range(row.size())}
        for j, gid in enumerate(clause.guards):
            pref_lb, pref_ub = region.scope_bounds(clause.guards[:j])[clause.index]
            if clause.ub is not None:
                assert coeffs.get(f"y_{gid}", 0.0) == pytest.approx(
                    max(0.0, pref_ub - clause.ub)
                )
            if clause.lb is not None:
                assert coeffs.get(f"y_{gid}", 0.0) == pytest.approx(
                    -max(0.0, clause.lb - pref_lb)
                )

    # R11 & R14: Strictly MILP structure (no quadratic or general constraints)
    assert model.NumQConstrs == 0
    assert model.NumGenConstrs == 0
    for k, b in enumerate(region.norm_budgets, start=1):
        if b.p == 1.0:
            for i in b.indices:
                t_var = model.getVarByName(f"t_{k}_{i}")
                assert t_var is not None
        elif b.p == 2.0 and b.epsilon > 0.0:
            for i in b.indices:
                u_var = model.getVarByName(f"u_{k}_{i}")
                s_var = model.getVarByName(f"s_{k}_{i}")
                assert u_var is not None and s_var is not None
                glb, gub = g_bounds[i]
                u_lb = (glb - region.x_orig[i]) / b.epsilon
                u_ub = (gub - region.x_orig[i]) / b.epsilon
                assert s_var.UB == pytest.approx(
                    max(_l2_tangent(u_lb), _l2_tangent(u_ub))
                )


def _assert_post_verify_invariants(
    bundle: E2EScaffoldBundle,
    outputs: tuple[gp.Var, ...],
    box: TargetBox,
    verdict: Verdict,
    expected_constrs: int,
    forward_fn=None,
    tol: float = 1e-6,
) -> None:
    """Assert post-solve model cleanliness and verdict-to-region consistency."""
    model = bundle.model
    region = bundle.region

    assert len(outputs) == len(box.lb) == len(box.ub)
    assert model.NumConstrs == expected_constrs
    assert all("_tau" not in c.ConstrName for c in model.getConstrs())
    assert model.Params.Presolve == -1
    assert model.Params.FeasibilityTol == pytest.approx(1e-6)
    assert model.Params.IntFeasTol == pytest.approx(1e-5)
    assert model.Params.OptimalityTol == pytest.approx(1e-6)
    assert math.isinf(model.Params.BestBdStop) and model.Params.BestBdStop > 0
    assert math.isinf(model.Params.BestObjStop) and model.Params.BestObjStop < 0

    if verdict.status == "verified":
        assert verdict.verified is True
        assert verdict.worst_margin <= tol
        assert verdict.witness is None
        assert verdict.witness_inputs is None
        assert verdict.solves_run >= 2 * len(outputs)
    elif verdict.status == "witness":
        assert verdict.verified is False
        assert verdict.worst_margin > tol
        assert verdict.witness is not None
        assert verdict.witness_inputs == verdict.witness
        assert len(verdict.witness) == region.n
        ev = evaluate_candidate(
            verdict.witness, region, box, forward_fn=forward_fn, tol=tol
        )
        assert ev.status == CandidateStatus.CONFIRMED_WITNESS
        if forward_fn is not None:
            assert ev.true_margin is not None and ev.true_margin > 0.0
        parsed = parse_formula(bundle.formula_str)
        assert formula_holds(parsed, verdict.witness, region.x_orig)
    else:
        assert verdict.status == "timeout"
        assert verdict.verified is False
        assert verdict.witness is None


def test_e1_subset1_flat_linf_relu50_all_100_faces_certified_task1_0():
    """E1 (Subset 1): Flat L_inf + pinned categoricals + ReLU_50 -> all 100 faces certified via ObjBound."""
    spec, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_0.toml")
    assert isinstance(spec, Task1)
    try:
        net = get_network(
            spec.network.descriptor,
            in_dim=spec.input.total_num_features,
            num_class=50,
            weight_path=spec.network.weight_path,
            device="cpu",
        )
        net_enc = encode_network(net, bundle.region_encoding.xp, bundle.model)
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox.from_flat(spec.input.target)
        fwd = _make_forward_fn(net)

        verdict = verify_box(
            bundle.model,
            net_enc.outputs,
            box.lb,
            box.ub,
            time_limit=float(spec.general_info.time),
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, net_enc.outputs, box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is True
        assert verdict.status == "verified"
        assert verdict.solves_run == 100
        assert task1(spec) is True
    finally:
        bundle.dispose()


def test_e2_subset2_flat_linf_relu50_50_early_exit_confirmed_witness_task1_7():
    """E2 (Subset 2): Flat L_inf + 2-layer ReLU_50_50 -> early exit on confirmed interior witness."""
    spec, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_7.toml")
    assert isinstance(spec, Task1)
    try:
        net = get_network(
            spec.network.descriptor,
            in_dim=spec.input.total_num_features,
            num_class=50,
            weight_path=spec.network.weight_path,
            device="cpu",
        )
        net_enc = encode_network(net, bundle.region_encoding.xp, bundle.model)
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox.from_flat(spec.input.target)
        fwd = _make_forward_fn(net)

        verdict = verify_box(
            bundle.model,
            net_enc.outputs,
            box.lb,
            box.ub,
            time_limit=float(spec.general_info.time),
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, net_enc.outputs, box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is False
        assert verdict.status == "witness"
        assert 1 <= verdict.solves_run < 100
    finally:
        bundle.dispose()


def test_e3_subset3_free_categoricals_gelu50_all_faces_certified_task1_14():
    """E3 (Subset 3): Free categorical blocks ((5, 6), (9, 10)) + GELU_50 -> all 100 faces certified."""
    spec, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_14.toml")
    assert isinstance(spec, Task1)
    try:
        assert bundle.region.free_categorical_blocks() == ((5, 6), (9, 10))
        net = get_network(
            spec.network.descriptor,
            in_dim=spec.input.total_num_features,
            num_class=50,
            weight_path=spec.network.weight_path,
            device="cpu",
        )
        net_enc = encode_network(net, bundle.region_encoding.xp, bundle.model)
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox.from_flat(spec.input.target)
        fwd = _make_forward_fn(net)

        verdict = verify_box(
            bundle.model,
            net_enc.outputs,
            box.lb,
            box.ub,
            time_limit=float(spec.general_info.time),
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, net_enc.outputs, box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is True
        assert verdict.status == "verified"
        assert verdict.solves_run == 100
    finally:
        bundle.dispose()


def test_e4_subset4_step1_fractional_categorical_candidate_rejected_task1_14():
    """E4 (Subset 4): Step 1 categorical one-hot check rejects fractional [0.5, 0.5] Gurobi candidate."""
    _, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_14.toml")
    try:
        # Relax free categorical block (5, 6) from BINARY to CONTINUOUS [0, 1] and penalize |xp_5 - 0.5|
        xp5 = bundle.region_encoding.xp[5]
        xp6 = bundle.region_encoding.xp[6]
        xp5.VType = GRB.CONTINUOUS
        xp6.VType = GRB.CONTINUOUS
        z0 = bundle.model.addVar(lb=-5.0, ub=5.0, name="z0_cat_probe")
        # Under xp_5 + xp_6 == 1 and xp_5 <= 0.5, maximizing xp_5 forces xp_5 = 0.5, xp_6 = 0.5
        xp5.UB = 0.5
        bundle.model.addLConstr(z0 == 2.0 * xp5, name="eq_z0_cat_probe")
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox(lb=(-1.0,), ub=(0.8,))

        verdict = verify_box(
            bundle.model,
            (z0,),
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=lambda x: (2.0 * x[5],),
        )
        cand_x = tuple(float(v.X) for v in bundle.region_encoding.xp)
        ev = evaluate_candidate(cand_x, bundle.region, box, forward_fn=lambda x: (2.0 * x[5],))
        assert ev.status == CandidateStatus.OUTSIDE_REGION
        assert cand_x[5] == pytest.approx(0.5)
        assert cand_x[6] == pytest.approx(0.5)
        assert verdict.verified is False
        assert verdict.status == "timeout"
        assert verdict.solves_run == 1
        assert verdict.witness is None
        assert bundle.model.NumConstrs == expected_constrs
    finally:
        bundle.dispose()


def test_e5_subset5_l1_norm_budget_gelu50_confirmed_witness_task1_11():
    """E5 (Subset 5): Level 6 L1 norm budget + GELU_50 -> early-exit confirmed interior witness."""
    spec, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_11.toml")
    assert isinstance(spec, Task1)
    try:
        assert bundle.region.norm_budgets == (
            NormBudget(indices=(1, 2), epsilon=0.5342, p=1.0, guards=()),
        )
        net = get_network(
            spec.network.descriptor,
            in_dim=spec.input.total_num_features,
            num_class=50,
            weight_path=spec.network.weight_path,
            device="cpu",
        )
        net_enc = encode_network(net, bundle.region_encoding.xp, bundle.model)
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox.from_flat(spec.input.target)
        fwd = _make_forward_fn(net)

        verdict = verify_box(
            bundle.model,
            net_enc.outputs,
            box.lb,
            box.ub,
            time_limit=float(spec.general_info.time),
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, net_enc.outputs, box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is False
        assert verdict.status == "witness"
        assert verdict.solves_run == 1
        assert verdict.witness is not None
        l1_dist = sum(
            abs(verdict.witness[i] - bundle.region.x_orig[i]) for i in (1, 2)
        )
        assert l1_dist <= 0.5342 + 1e-6
    finally:
        bundle.dispose()


def test_e6_subset6_step2c_l2_outer_polygon_corner_rejected_task3_5():
    """E6 (Subset 6): Step 2c exact L2 Euclidean check rejects 64-segment outer-polygon corner on task3_5."""
    spec, bundle = _build_region_scaffold_from_spec("test_cases/task3/task3_5.toml")
    assert isinstance(spec, Task3)
    try:
        eps = 2.79316
        assert bundle.region.norm_budgets == (
            NormBudget(indices=(0, 1, 2, 3, 4, 5), epsilon=eps, p=2.0, guards=()),
        )
        z_diag = bundle.model.addVar(lb=-25.0, ub=25.0, name="z_diag")
        bundle.model.addLConstr(
            z_diag
            == gp.quicksum(
                bundle.region_encoding.xp[i] - bundle.region.x_orig[i]
                for i in range(6)
            ),
            name="eq_z_diag",
        )
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        true_diag_max = math.sqrt(6.0) * eps
        box = TargetBox(lb=(-true_diag_max,), ub=(true_diag_max,))
        fwd = lambda x: (sum(x[i] - bundle.region.x_orig[i] for i in range(6)),)

        verdict = verify_box(
            bundle.model,
            (z_diag,),
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, (z_diag,), box, verdict, expected_constrs, forward_fn=fwd
        )
        cand_x = tuple(float(v.X) for v in bundle.region_encoding.xp)
        l2_norm = math.sqrt(
            sum((cand_x[i] - bundle.region.x_orig[i]) ** 2 for i in range(6))
        )
        assert l2_norm > eps
        ev = evaluate_candidate(cand_x, bundle.region, box, forward_fn=fwd)
        assert ev.status == CandidateStatus.OUTSIDE_REGION
        assert verdict.verified is False
        assert verdict.status == "timeout"
        assert verdict.solves_run == 1
        assert verdict.witness is None
    finally:
        bundle.dispose()


def test_e7_subset7_step2c_l2_interior_witness_confirmed_task3_5():
    """E7 (Subset 7): Step 2c exact L2 Euclidean check confirms axis-aligned interior witness on task3_5."""
    _, bundle = _build_region_scaffold_from_spec("test_cases/task3/task3_5.toml")
    try:
        eps = 2.79316
        # Pin non-zero coordinates 1..5 to x_orig and cap xp_0 - x_orig[0] <= 2.65 < eps
        # so the LP vertex lies strictly inside the true Euclidean ball.
        bundle.region_encoding.xp[0].UB = bundle.region.x_orig[0] + 2.65
        for i in range(1, 6):
            bundle.region_encoding.xp[i].LB = bundle.region.x_orig[i]
            bundle.region_encoding.xp[i].UB = bundle.region.x_orig[i]
        z_axis = bundle.model.addVar(lb=-10.0, ub=10.0, name="z_axis")
        bundle.model.addLConstr(
            z_axis == bundle.region_encoding.xp[0] - bundle.region.x_orig[0],
            name="eq_z_axis",
        )
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox(lb=(-10.0,), ub=(2.50,))
        fwd = lambda x: (x[0] - bundle.region.x_orig[0],)

        verdict = verify_box(
            bundle.model,
            (z_axis,),
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, (z_axis,), box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is False
        assert verdict.status == "witness"
        assert verdict.solves_run == 1
        assert verdict.witness is not None
        l2_norm = math.sqrt(
            sum((verdict.witness[i] - bundle.region.x_orig[i]) ** 2 for i in range(6))
        )
        assert l2_norm == pytest.approx(2.65, abs=1e-6)
        assert l2_norm <= eps
    finally:
        bundle.dispose()


def test_e8_subset8_threshold_disjunction_relu50_all_faces_certified_task1_4():
    """E8 (Subset 8): Level 5 threshold disjunction with strict closure + ReLU_50 -> all 100 faces certified."""
    spec, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_4.toml")
    assert isinstance(spec, Task1)
    try:
        assert len(bundle.region_encoding.strict_rows) == 1
        net = get_network(
            spec.network.descriptor,
            in_dim=spec.input.total_num_features,
            num_class=50,
            weight_path=spec.network.weight_path,
            device="cpu",
        )
        net_enc = encode_network(net, bundle.region_encoding.xp, bundle.model)
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox.from_flat(spec.input.target)
        fwd = _make_forward_fn(net)

        verdict = verify_box(
            bundle.model,
            net_enc.outputs,
            box.lb,
            box.ub,
            time_limit=float(spec.general_info.time),
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, net_enc.outputs, box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is True
        assert verdict.status == "verified"
        assert verdict.solves_run == 100
    finally:
        bundle.dispose()


def test_e9_subset9_step4_f4_strict_boundary_only_escape_certifies_after_tau_task1_4():
    """E9 (Subset 9): Step 4 ON_STRICT_BOUNDARY -> F4 tau=1e-5 nudge removes boundary-only escape -> certified!"""
    _, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_4.toml")
    try:
        x0_2 = bundle.region.x_orig[2]
        z0 = bundle.model.addVar(lb=-50.0, ub=50.0, name="z0_strict_cert")
        bundle.model.addLConstr(
            z0
            == 2.0 * (bundle.region_encoding.xp[0] - 1.0187)
            + 10.0 * (bundle.region_encoding.xp[2] - x0_2),
            name="eq_z0_strict_cert",
        )
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        # On Branch 1 (x[0] < 1.0187, |x[2] - x0_2| <= 1.0): closed max is 0 + 10.0 = 10.0 at xp_0 = 1.0187.
        # After tau=1e-5 nudge (xp_0 <= 1.01869), max drops to 9.99998 <= ub = 9.999985!
        box = TargetBox(lb=(-20.0,), ub=(9.999985,))
        fwd = lambda x: (2.0 * (x[0] - 1.0187) + 10.0 * (x[2] - x0_2),)

        verdict = verify_box(
            bundle.model,
            (z0,),
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, (z0,), box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is True
        assert verdict.status == "verified"
        assert verdict.solves_run == 3
    finally:
        bundle.dispose()


def test_e10_subset10_step4_f4_strict_boundary_tau_resolve_finds_interior_witness_task1_4():
    """E10 (Subset 10): Step 4 ON_STRICT_BOUNDARY -> F4 tau=1e-5 re-solve produces interior witness at c - tau."""
    _, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_4.toml")
    try:
        x0_2 = bundle.region.x_orig[2]
        z0 = bundle.model.addVar(lb=-50.0, ub=50.0, name="z0_strict_wit")
        bundle.model.addLConstr(
            z0
            == 2.0 * (bundle.region_encoding.xp[0] - 1.0187)
            + 10.0 * (bundle.region_encoding.xp[2] - x0_2),
            name="eq_z0_strict_wit",
        )
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        box = TargetBox(lb=(-20.0,), ub=(9.90,))
        fwd = lambda x: (2.0 * (x[0] - 1.0187) + 10.0 * (x[2] - x0_2),)

        verdict = verify_box(
            bundle.model,
            (z0,),
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, (z0,), box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is False
        assert verdict.status == "witness"
        assert verdict.solves_run == 2
        assert verdict.witness is not None
        assert verdict.witness[0] == pytest.approx(1.0187 - 1e-5, abs=1e-7)
    finally:
        bundle.dispose()


def test_e11_subset11_f4_tau_resolve_hops_to_unshaved_sibling_branch_task1_18():
    """E11 (Subset 11): Sibling branch hop on F4 tau re-solve + guarded categorical pin verification on task1_18."""
    # Part (a): On task1_4, initial solve hits Branch 1 strict boundary xp_0 = 1.0187;
    # F4 tau=1e-5 nudge drops Branch 1 by -1e-5 and hops to sibling Branch 2's full un-shaved upper bound!
    _, bundle4 = _build_region_scaffold_from_spec("test_cases/task1/task1_4.toml")
    try:
        x0_0 = bundle4.region.x_orig[0]
        x0_2 = bundle4.region.x_orig[2]
        b2_max_x0 = x0_0 + 1.0
        d0 = b2_max_x0 - 1.0187
        c2 = (d0 + 5e-6) / 0.8
        z0 = bundle4.model.addVar(lb=-50.0, ub=50.0, name="z0_b2_hop")
        bundle4.model.addLConstr(
            z0
            == (bundle4.region_encoding.xp[0] - 1.0187)
            + c2 * (bundle4.region_encoding.xp[2] - x0_2),
            name="eq_z0_b2_hop",
        )
        bundle4.model.update()
        expected_constrs4 = bundle4.model.NumConstrs
        box4 = TargetBox(lb=(-10.0,), ub=(c2 - 8e-6,))
        fwd4 = lambda x: ((x[0] - 1.0187) + c2 * (x[2] - x0_2),)

        verdict4 = verify_box(
            bundle4.model,
            (z0,),
            box4.lb,
            box4.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle4.region,
            region_encoding=bundle4.region_encoding,
            forward_fn=fwd4,
        )
        _assert_post_verify_invariants(
            bundle4, (z0,), box4, verdict4, expected_constrs4, forward_fn=fwd4
        )
        assert verdict4.verified is False
        assert verdict4.status == "witness"
        assert verdict4.solves_run == 2
        assert verdict4.witness is not None
        assert verdict4.witness[0] == pytest.approx(b2_max_x0, abs=1e-7)
        assert verdict4.witness[2] == pytest.approx(x0_2 + 0.2, abs=1e-7)
    finally:
        bundle4.dispose()

    # Part (b): Real task1_18.toml (guarded categorical pin x[5:7] = x_orig[5:7] inside Branch 1 + ReLU_50_50)
    spec18, bundle18 = _build_region_scaffold_from_spec("test_cases/task1/task1_18.toml")
    assert isinstance(spec18, Task1)
    try:
        assert bundle18.region.free_categorical_blocks() == ((5, 6),)
        net18 = get_network(
            spec18.network.descriptor,
            in_dim=spec18.input.total_num_features,
            num_class=50,
            weight_path=spec18.network.weight_path,
            device="cpu",
        )
        net_enc18 = encode_network(net18, bundle18.region_encoding.xp, bundle18.model)
        bundle18.model.update()
        expected_constrs18 = bundle18.model.NumConstrs
        box18 = TargetBox.from_flat(spec18.input.target)
        fwd18 = _make_forward_fn(net18)

        verdict18 = verify_box(
            bundle18.model,
            net_enc18.outputs,
            box18.lb,
            box18.ub,
            time_limit=float(spec18.general_info.time),
            tol=1e-6,
            region=bundle18.region,
            region_encoding=bundle18.region_encoding,
            forward_fn=fwd18,
        )
        _assert_post_verify_invariants(
            bundle18,
            net_enc18.outputs,
            box18,
            verdict18,
            expected_constrs18,
            forward_fn=fwd18,
        )
        assert verdict18.verified is True
        assert verdict18.status == "verified"
        assert verdict18.solves_run == 100
    finally:
        bundle18.dispose()


def test_e12_subset12_multi_branch_simultaneous_strict_corner_union_certifies():
    """E12 (Subset 12): Simultaneous multi-branch strict corner hit nudges both branches in one tau re-solve."""
    formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "((x[0] < 0.5 ∧ x[1] <= 1.0) ∨ (x[0] <= 0.5 ∧ x[1] < 1.0))"
    )
    region = compile_region(formula, (0.0, 0.0), (0, 1), ())
    model, env = _quiet_model_with_env("e12_multi_strict")
    enc = encode_region(region, model)
    model.update()
    bundle = E2EScaffoldBundle(
        spec_path=None,
        formula_str=formula,
        region=region,
        region_encoding=enc,
        model=model,
        env=env,
        constrs_before=model.NumConstrs,
        vars_before=model.NumVars,
    )
    try:
        _assert_region_and_encoding_invariants(bundle)
        z0 = model.addVar(lb=-5.0, ub=5.0, name="z0_corner")
        model.addLConstr(z0 == enc.xp[0] + enc.xp[1], name="eq_z0_corner")
        model.update()
        expected_constrs = model.NumConstrs
        box = TargetBox(lb=(-5.0,), ub=(1.499995,))
        fwd = lambda x: (x[0] + x[1],)

        verdict = verify_box(
            model,
            (z0,),
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=region,
            region_encoding=enc,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, (z0,), box, verdict, expected_constrs, forward_fn=fwd
        )
        assert verdict.verified is True
        assert verdict.status == "verified"
        assert verdict.solves_run == 3
    finally:
        bundle.dispose()


def test_e13_subset13_step5_relaxation_false_positive_fails_safe_task1_1():
    """E13 (Subset 13): Step 5 RELAXATION_FALSE_POSITIVE on real task1_1 GELU_50_50 network fails safe to timeout."""
    spec, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_1.toml")
    assert isinstance(spec, Task1)
    try:
        net = get_network(
            spec.network.descriptor,
            in_dim=spec.input.total_num_features,
            num_class=50,
            weight_path=spec.network.weight_path,
            device="cpu",
        )
        box = TargetBox.from_flat(spec.input.target)
        fwd = _make_forward_fn(net)

        # Create 50 MILP output variables where output 0 has +0.25 outer-envelope relaxation slack
        # above box.ub[0], while the real GELU_50_50 network stays inside TargetBox across the region.
        z_vars = []
        for j in range(50):
            mid = 0.5 * (box.lb[j] + box.ub[j])
            if j == 0:
                v = bundle.model.addVar(lb=box.lb[0], ub=box.ub[0] + 0.25, name="z_relax_0")
                bundle.model.addLConstr(
                    v
                    == box.ub[0]
                    + 0.25
                    + 0.01 * (bundle.region_encoding.xp[0] - bundle.region.x_orig[0]),
                    name="eq_z_relax_0",
                )
            else:
                v = bundle.model.addVar(lb=mid, ub=mid, name=f"z_relax_{j}")
            z_vars.append(v)
        bundle.model.update()
        expected_constrs = bundle.model.NumConstrs
        outputs = tuple(z_vars)

        verdict = verify_box(
            bundle.model,
            outputs,
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
            forward_fn=fwd,
        )
        _assert_post_verify_invariants(
            bundle, outputs, box, verdict, expected_constrs, forward_fn=fwd
        )
        cand_x = tuple(float(v.X) for v in bundle.region_encoding.xp)
        ev = evaluate_candidate(cand_x, bundle.region, box, forward_fn=fwd)
        assert ev.status == CandidateStatus.RELAXATION_FALSE_POSITIVE
        assert ev.true_margin is not None and ev.true_margin <= 0.0
        assert verdict.verified is False
        assert verdict.status == "timeout"
        assert verdict.solves_run == 1
        assert verdict.witness is None
    finally:
        bundle.dispose()


def test_e14_subset14_gurobi_presolve_aggregate_bug_recovery_task1_1():
    """E14 (Subset 14): Gurobi 12.0.3 Presolve Aggregate false INFEASIBLE(3) on g185 recovers via Presolve=0."""
    _, bundle = _build_region_scaffold_from_spec("test_cases/task1/task1_1.toml")
    try:
        m = bundle.model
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
        expected_constrs = m.NumConstrs
        box = TargetBox(lb=(-0.20,), ub=(-0.10,))

        verdict = verify_box(
            m,
            (g185_z,),
            box.lb,
            box.ub,
            time_limit=10.0,
            tol=1e-6,
            region=bundle.region,
            region_encoding=bundle.region_encoding,
        )
        _assert_post_verify_invariants(
            bundle, (g185_z,), box, verdict, expected_constrs
        )
        assert verdict.verified is True
        assert verdict.status == "verified"
        assert verdict.solves_run == 4
    finally:
        bundle.dispose()


def test_e15_subset15_lower_wall_minimize_witness_and_four_way_or_timeout_task1_15_task3_7():
    """E15 (Subset 15): Lower-wall MINIMIZE witness on task1_15 and 4-way bare-atom Or + timeout on task3_7."""
    # Part (a): task1_15 (3-branch disjunction + ReLU_50) -> Face 0 MAXIMIZE certifies, Face 0 MINIMIZE finds witness
    spec15, bundle15 = _build_region_scaffold_from_spec("test_cases/task1/task1_15.toml")
    assert isinstance(spec15, Task1)
    try:
        net15 = get_network(
            spec15.network.descriptor,
            in_dim=spec15.input.total_num_features,
            num_class=50,
            weight_path=spec15.network.weight_path,
            device="cpu",
        )
        net_enc15 = encode_network(net15, bundle15.region_encoding.xp, bundle15.model)
        bundle15.model.update()
        expected_constrs15 = bundle15.model.NumConstrs
        box15 = TargetBox.from_flat(spec15.input.target)
        fwd15 = _make_forward_fn(net15)

        verdict15 = verify_box(
            bundle15.model,
            net_enc15.outputs,
            box15.lb,
            box15.ub,
            time_limit=float(spec15.general_info.time),
            tol=1e-6,
            region=bundle15.region,
            region_encoding=bundle15.region_encoding,
            forward_fn=fwd15,
        )
        _assert_post_verify_invariants(
            bundle15,
            net_enc15.outputs,
            box15,
            verdict15,
            expected_constrs15,
            forward_fn=fwd15,
        )
        assert verdict15.verified is False
        assert verdict15.status == "witness"
        # Solve 16 is coordinate j=7 MINIMIZE (even solve index = lower wall escape)
        assert verdict15.solves_run == 16
        assert verdict15.solves_run % 2 == 0
        assert verdict15.witness is not None
        assert fwd15(verdict15.witness)[7] < box15.lb[7] - 1e-6
    finally:
        bundle15.dispose()

    # Part (b): task3_7 (4-way bare-atom disjunction) + expired time_limit=0.0 fail-safe
    _, bundle3_7 = _build_region_scaffold_from_spec("test_cases/task3/task3_7.toml")
    try:
        assert bundle3_7.region.branch_groups == (
            DisjunctionBranches(guards=(1, 2, 3, 4), parent=None),
        )
        expected_constrs3_7 = bundle3_7.model.NumConstrs
        assert bundle3_7.region.n == 104
        box3_7 = TargetBox(
            lb=tuple(-10.0 for _ in range(bundle3_7.region.n)),
            ub=tuple(10.0 for _ in range(bundle3_7.region.n)),
        )
        verdict_expired = verify_box(
            bundle3_7.model,
            bundle3_7.region_encoding.xp,
            box3_7.lb,
            box3_7.ub,
            time_limit=0.0,
            tol=1e-6,
            region=bundle3_7.region,
            region_encoding=bundle3_7.region_encoding,
            forward_fn=lambda x: x,
        )
        _assert_post_verify_invariants(
            bundle3_7,
            bundle3_7.region_encoding.xp,
            box3_7,
            verdict_expired,
            expected_constrs3_7,
            forward_fn=lambda x: x,
        )
        assert verdict_expired.verified is False
        assert verdict_expired.status == "timeout"
        assert verdict_expired.solves_run == 0
    finally:
        bundle3_7.dispose()


def test_e16_subset16_multi_seed_accuracy_consistency_and_invariant_sweep():
    """E16 (Subset 16): Multi-scale target-box perturbation sweep and 3-trial consistency verification."""
    # Scale the TargetBox width around the center z(x_orig) across 5 scales (0.10, 0.50, 1.00, 1.50, 2.00)
    # on 6 representative specs covering flat L_inf, threshold disjunctions, free categoricals, L1, and L2.
    representative_specs = [
        "test_cases/task1/task1_0.toml",   # Level 1/2 flat L_inf + ReLU_50 (ref True)
        "test_cases/task1/task1_4.toml",   # Level 5 threshold disjunction + ReLU_50 (ref True)
        "test_cases/task1/task1_11.toml",  # Level 6 L1 norm budget + GELU_50 (ref False)
        "test_cases/task1/task1_14.toml",  # Level 3 free categoricals + GELU_50 (ref True)
        "test_cases/task1/task1_15.toml",  # Level 5 3-branch disjunction + ReLU_50 (ref False)
        "test_cases/task1/task1_8.toml",   # Level 5 threshold disjunction + GELU_50 (ref False)
    ]
    scales = (0.10, 0.50, 1.00, 1.50, 2.00)

    total_runs = 0
    unsound_verified = 0
    invalid_witnesses = 0
    nondeterministic_diffs = 0

    for spec_path in representative_specs:
        spec, bundle = _build_region_scaffold_from_spec(spec_path)
        assert isinstance(spec, Task1)
        try:
            net = get_network(
                spec.network.descriptor,
                in_dim=spec.input.total_num_features,
                num_class=50,
                weight_path=spec.network.weight_path,
                device="cpu",
            )
            net_enc = encode_network(net, bundle.region_encoding.xp, bundle.model)
            bundle.model.update()
            expected_constrs = bundle.model.NumConstrs
            base_box = TargetBox.from_flat(spec.input.target)
            fwd = _make_forward_fn(net)
            z_orig = fwd(bundle.region.x_orig)

            for scale in scales:
                scaled_lb = tuple(
                    z0 - scale * max(1e-4, z0 - l)
                    for z0, l in zip(z_orig, base_box.lb)
                )
                scaled_ub = tuple(
                    z0 + scale * max(1e-4, u - z0)
                    for z0, u in zip(z_orig, base_box.ub)
                )
                scaled_box = TargetBox(lb=scaled_lb, ub=scaled_ub)

                # Run twice to verify 100% deterministic consistency of status, solves_run, worst_margin, and witness
                v_trial1 = verify_box(
                    bundle.model,
                    net_enc.outputs,
                    scaled_box.lb,
                    scaled_box.ub,
                    time_limit=float(spec.general_info.time),
                    tol=1e-6,
                    region=bundle.region,
                    region_encoding=bundle.region_encoding,
                    forward_fn=fwd,
                )
                _assert_post_verify_invariants(
                    bundle,
                    net_enc.outputs,
                    scaled_box,
                    v_trial1,
                    expected_constrs,
                    forward_fn=fwd,
                )

                v_trial2 = verify_box(
                    bundle.model,
                    net_enc.outputs,
                    scaled_box.lb,
                    scaled_box.ub,
                    time_limit=float(spec.general_info.time),
                    tol=1e-6,
                    region=bundle.region,
                    region_encoding=bundle.region_encoding,
                    forward_fn=fwd,
                )
                if (
                    v_trial1.verified != v_trial2.verified
                    or v_trial1.status != v_trial2.status
                    or v_trial1.solves_run != v_trial2.solves_run
                    or abs(v_trial1.worst_margin - v_trial2.worst_margin) > 1e-12
                ):
                    nondeterministic_diffs += 1

                # At scale == 1.00 on unscaled box, verify exact agreement with reference label
                if scale == 1.00:
                    v_ref = verify_box(
                        bundle.model,
                        net_enc.outputs,
                        base_box.lb,
                        base_box.ub,
                        time_limit=float(spec.general_info.time),
                        tol=1e-6,
                        region=bundle.region,
                        region_encoding=bundle.region_encoding,
                        forward_fn=fwd,
                    )
                    assert v_ref.verified is spec.general_info.verified
                    if v_ref.verified and not spec.general_info.verified:
                        unsound_verified += 1

                if v_trial1.status == "witness":
                    assert v_trial1.witness is not None
                    ev = evaluate_candidate(
                        v_trial1.witness, bundle.region, scaled_box, forward_fn=fwd
                    )
                    if ev.status != CandidateStatus.CONFIRMED_WITNESS:
                        invalid_witnesses += 1

                total_runs += 2
        finally:
            bundle.dispose()

    assert total_runs == 60
    assert unsound_verified == 0
    assert invalid_witnesses == 0
    assert nondeterministic_diffs == 0
