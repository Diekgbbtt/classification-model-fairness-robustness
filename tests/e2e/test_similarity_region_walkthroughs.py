"""End-to-end walkthrough tests mechanising E1..E7 from reference/region-assertions.md."""

from dataclasses import dataclass
import glob
import math
from pathlib import Path
import random
import re

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pytest

import formula_oracle

from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.encoder import (
    RegionEncoding,
    _L2_SEGMENTS,
    _clause_holds_at_x,
    _l2_tangent,
    encode_region,
)
from project_code.encoder.similarity_region.region import (
    BoundClause,
    DisjunctionBranches,
    NormBudget,
    SimilarityRegion,
)
from project_code.utils.formula_parsing import parse as parse_formula
from project_code.utils.task_parsing import Task4, parse_testcase

_NAME_GRAMMAR_RE = re.compile(
    r"^(bnd|pin|epi|l1|l2|grp)_[a-z0-9.+-]+(_[a-z0-9.+-]+)*(_g\d+)*(#\d+)?$"
)


@dataclass(frozen=True)
class PersistedRegionRecord:
    spec_path: str
    region: SimilarityRegion
    encoding: RegionEncoding
    model: gp.Model
    lp_path: Path


def _quiet_model(name: str) -> gp.Model:
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return gp.Model(name, env=env)


def _run_walkthrough_pipeline(spec_path: str, lp_dir: Path) -> PersistedRegionRecord:
    spec = parse_testcase(spec_path)
    if isinstance(spec, Task4):
        x_orig = np.load(spec.input.dataset_path)["X"][0].tolist()
    else:
        x_orig = spec.input.input

    region = compile_region(
        formula=spec.general_info.formula,
        x_orig=x_orig,
        continuous_features=spec.input.continuous_features,
        categorical_features=spec.input.categorical_features,
    )
    stem = Path(spec_path).stem
    model = _quiet_model(stem)
    encoding = encode_region(region, model)
    lp_path = lp_dir / f"{stem}.lp"
    model.write(str(lp_path))
    return PersistedRegionRecord(
        spec_path=spec_path,
        region=region,
        encoding=encoding,
        model=model,
        lp_path=lp_path,
    )


def _assert_construct_and_relationship_invariants(rec: PersistedRegionRecord) -> None:
    region = rec.region
    enc = rec.encoding
    model = rec.model
    g_bounds = region.global_bounds()
    free_blocks = region.free_categorical_blocks()
    free_cat_set = {i for b in free_blocks for i in b}

    # Relationship 1: Scope containment rule (R1) - child scope refines or equals prefix scope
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

    # Relationship 2 & 3: Global bounds vs Gurobi xp bounds and free vs pinned categorical partition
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

    for block in region.categorical_blocks:
        if block in free_blocks:
            assert any(g_bounds[i][0] < g_bounds[i][1] for i in block)
        else:
            for i in block:
                assert g_bounds[i] == (region.x_orig[i], region.x_orig[i])
                assert enc.xp[i].LB == pytest.approx(region.x_orig[i])
                assert enc.xp[i].UB == pytest.approx(region.x_orig[i])

    # Relationship 4: Prefix big-M and group sum rows in the live Gurobi model (R8, R9, R12)
    for constr in model.getConstrs():
        assert _NAME_GRAMMAR_RE.match(constr.ConstrName), constr.ConstrName
    for qconstr in model.getQConstrs():
        assert _NAME_GRAMMAR_RE.match(qconstr.QCName), qconstr.QCName

    # Relationship 5: Strict closure 1-to-1 handle mapping (R7)
    strict_clauses = tuple(c for c in region.bound_clauses if c.closed_strict)
    assert tuple(c for c, _ in enc.strict_rows) == strict_clauses
    for clause, constr in enc.strict_rows:
        assert "_cl" in constr.ConstrName
        row = model.getRow(constr)
        coeffs = {row.getVar(k).VarName: row.getCoeff(k) for k in range(row.size())}
        assert f"xp_{clause.index}" in coeffs
        for j, gid in enumerate(clause.guards):
            pref_lb, pref_ub = region.scope_bounds(clause.guards[:j])[clause.index]
            if clause.ub is not None:
                expected_m = max(0.0, pref_ub - clause.ub)
                assert coeffs.get(f"y_{gid}", 0.0) == pytest.approx(expected_m)
            if clause.lb is not None:
                expected_m = max(0.0, clause.lb - pref_lb)
                assert coeffs.get(f"y_{gid}", 0.0) == pytest.approx(-expected_m)

    # Relationship 6: L1 epigraph auxiliaries (R11) and L2 MILP outer
    # approximation (R14). Quadratic and general constraints are forbidden.
    l1_budgets = [b for b in region.norm_budgets if b.p == 1.0]
    l2_budgets = [b for b in region.norm_budgets if b.p == 2.0]
    assert model.NumQConstrs == 0
    assert model.NumGenConstrs == 0
    for k, b in enumerate(region.norm_budgets, start=1):
        if b.p == 1.0:
            for i in b.indices:
                t_var = model.getVarByName(f"t_{k}_{i}")
                assert t_var is not None
                glb, gub = g_bounds[i]
                expected_ub = max(abs(gub - region.x_orig[i]), abs(glb - region.x_orig[i]))
                assert t_var.LB == pytest.approx(0.0)
                assert t_var.UB == pytest.approx(expected_ub)
        elif b.p == 2.0 and b.epsilon > 0.0:
            for i in b.indices:
                u_var = model.getVarByName(f"u_{k}_{i}")
                s_var = model.getVarByName(f"s_{k}_{i}")
                assert u_var is not None and s_var is not None
                glb, gub = g_bounds[i]
                u_lb = (glb - region.x_orig[i]) / b.epsilon
                u_ub = (gub - region.x_orig[i]) / b.epsilon
                assert u_var.LB == pytest.approx(u_lb)
                assert u_var.UB == pytest.approx(u_ub)
                assert s_var.LB == pytest.approx(0.0)
                assert s_var.UB == pytest.approx(
                    max(_l2_tangent(u_lb), _l2_tangent(u_ub))
                )
    expected_num_vars = (
        region.n
        + len(all_guards)
        + sum(len(b.indices) for b in l1_budgets)
        + sum(2 * len(b.indices) for b in l2_budgets if b.epsilon > 0.0)
    )
    assert model.NumVars == expected_num_vars
    assert model.NumBinVars == len(free_cat_set) + len(all_guards)

    # Relationship 7: Persisted .lp file exists and live Gurobi model is feasible at x_orig (R4)
    assert rec.lp_path.is_file() and rec.lp_path.stat().st_size > 0
    lp_text = rec.lp_path.read_text(encoding="utf-8")
    assert "xp_0" in lp_text

    # Unpinned regional optimization succeeds
    model.setObjective(enc.xp[0], GRB.MAXIMIZE)
    model.optimize()
    assert model.Status == GRB.OPTIMAL

    # Pinning xp == x_orig is feasible in the live MILP/MIQCP model
    pin_constrs = [
        model.addLConstr(enc.xp[i] == region.x_orig[i], name=f"_check_xorig_{i}")
        for i in range(region.n)
    ]
    model.optimize()
    assert model.Status == GRB.OPTIMAL, f"x_orig infeasible in Gurobi for {rec.spec_path}"
    for pc in pin_constrs:
        model.remove(pc)
    model.update()


def test_e1_walkthrough_level1_task1_0(tmp_path: Path):
    """E1: Walkthrough of Level 1 flat equality and L_inf region (task1_0.toml)."""
    rec = _run_walkthrough_pipeline("test_cases/task1/task1_0.toml", tmp_path)
    r, enc, m = rec.region, rec.encoding, rec.model

    assert r.n == 14
    assert len(r.bound_clauses) == 14
    assert r.norm_budgets == ()
    assert r.branch_groups == ()
    assert r.free_categorical_blocks() == ()
    assert (m.NumVars, m.NumBinVars, m.NumConstrs, m.NumQConstrs) == (14, 0, 0, 0)

    _assert_construct_and_relationship_invariants(rec)

    for i in range(5):
        m.setObjective(enc.xp[i], GRB.MAXIMIZE)
        m.optimize()
        assert m.ObjVal == pytest.approx(r.x_orig[i] + 0.4505)
        m.setObjective(enc.xp[i], GRB.MINIMIZE)
        m.optimize()
        assert m.ObjVal == pytest.approx(r.x_orig[i] - 0.4505)
    for i in range(5, 14):
        m.setObjective(enc.xp[i], GRB.MAXIMIZE)
        m.optimize()
        assert m.ObjVal == pytest.approx(r.x_orig[i])


def test_e2_walkthrough_level3_free_categoricals_task1_14(tmp_path: Path):
    """E2: Walkthrough of Level 3 free categorical blocks (task1_14.toml)."""
    rec = _run_walkthrough_pipeline("test_cases/task1/task1_14.toml", tmp_path)
    r, enc, m = rec.region, rec.encoding, rec.model

    assert len(r.bound_clauses) == 10
    assert r.free_categorical_blocks() == ((5, 6), (9, 10))
    assert (m.NumVars, m.NumBinVars, m.NumConstrs, m.NumQConstrs) == (14, 4, 2, 0)

    lp_text = rec.lp_path.read_text(encoding="utf-8")
    assert "grp_cat1_sum1: xp_5 + xp_6 = 1" in lp_text
    assert "grp_cat2_sum1: xp_9 + xp_10 = 1" in lp_text

    _assert_construct_and_relationship_invariants(rec)

    m.setObjective(enc.xp[5] - enc.xp[6], GRB.MAXIMIZE)
    m.optimize()
    assert m.ObjVal == pytest.approx(1.0)
    m.setObjective(enc.xp[5] - enc.xp[6], GRB.MINIMIZE)
    m.optimize()
    assert m.ObjVal == pytest.approx(-1.0)


def test_e3_walkthrough_level5_threshold_disjunction_task1_4(tmp_path: Path):
    """E3: Walkthrough of Level 5 threshold disjunction with strict closure (task1_4.toml)."""
    rec = _run_walkthrough_pipeline("test_cases/task1/task1_4.toml", tmp_path)
    r, enc, m = rec.region, rec.encoding, rec.model

    assert r.n == 35
    assert len(r.bound_clauses) == 41
    assert r.branch_groups == (DisjunctionBranches(guards=(1, 2), parent=None),)
    assert (m.NumVars, m.NumBinVars, m.NumConstrs, m.NumQConstrs) == (37, 2, 11, 0)
    assert len(enc.strict_rows) == 1

    strict_clause, strict_constr = enc.strict_rows[0]
    assert strict_clause == BoundClause(index=0, lb=None, ub=1.0187, guards=(1,), closed_strict=True)
    assert strict_constr.ConstrName == "bnd_i0_le_1.0187_cl_g1"

    row = m.getRow(strict_constr)
    coeffs = {row.getVar(k).VarName: row.getCoeff(k) for k in range(row.size())}
    assert coeffs["xp_0"] == pytest.approx(1.0)
    assert coeffs["y_1"] == pytest.approx((r.x_orig[0] + 1.0) - 1.0187)
    assert strict_constr.RHS == pytest.approx(r.x_orig[0] + 1.0)

    _assert_construct_and_relationship_invariants(rec)


def test_e4_walkthrough_guarded_categorical_pin_task1_18(tmp_path: Path):
    """E4: Walkthrough of guarded categorical equality inside a branch (task1_18.toml)."""
    rec = _run_walkthrough_pipeline("test_cases/task1/task1_18.toml", tmp_path)
    r, enc, m = rec.region, rec.encoding, rec.model

    assert len(r.bound_clauses) == 19
    assert r.free_categorical_blocks() == ((5, 6),)
    assert (m.NumVars, m.NumBinVars, m.NumConstrs, m.NumQConstrs) == (16, 4, 14, 0)
    assert len(enc.strict_rows) == 1

    constr_names = {c.ConstrName for c in m.getConstrs()}
    assert {"pin_i5_eq_0_g1", "pin_i5_eq_0_g1#2", "pin_i6_eq_1_g1", "pin_i6_eq_1_g1#2"} <= constr_names

    _assert_construct_and_relationship_invariants(rec)

    # Branch 1 pins xp_5 == 0, xp_6 == 1
    m.setObjective(enc.xp[5] - 100.0 * enc.guards[2], GRB.MAXIMIZE)
    m.optimize()
    assert enc.xp[5].X == pytest.approx(0.0)
    assert enc.xp[6].X == pytest.approx(1.0)

    # Branch 2 allows xp_5 == 1, xp_6 == 0
    m.setObjective(enc.xp[5] - 100.0 * enc.guards[1], GRB.MAXIMIZE)
    m.optimize()
    assert enc.xp[5].X == pytest.approx(1.0)
    assert enc.xp[6].X == pytest.approx(0.0)


def test_e5_walkthrough_level6_l1_budget_task1_11(tmp_path: Path):
    """E5: Walkthrough of Level 6 L1 similarity norm budget (task1_11.toml)."""
    rec = _run_walkthrough_pipeline("test_cases/task1/task1_11.toml", tmp_path)
    r, enc, m = rec.region, rec.encoding, rec.model

    assert len(r.bound_clauses) == 14
    assert r.norm_budgets == (NormBudget(indices=(1, 2), epsilon=0.5342, p=1.0, guards=()),)
    assert (m.NumVars, m.NumBinVars, m.NumConstrs, m.NumQConstrs) == (16, 0, 5, 0)

    _assert_construct_and_relationship_invariants(rec)

    m.setObjective((enc.xp[1] - r.x_orig[1]) + (enc.xp[2] - r.x_orig[2]), GRB.MAXIMIZE)
    m.optimize()
    assert m.ObjVal == pytest.approx(0.5342, abs=1e-6)

    m.setObjective((enc.xp[1] - r.x_orig[1]) + (enc.xp[2] - r.x_orig[2]), GRB.MINIMIZE)
    m.optimize()
    assert m.ObjVal == pytest.approx(-0.5342, abs=1e-6)


def test_e6_walkthrough_level6_l2_budget_task3_5(tmp_path: Path):
    """E6: Walkthrough of Level 6 L2 Euclidean similarity norm budget (task3_5.toml)."""
    rec = _run_walkthrough_pipeline("test_cases/task3/task3_5.toml", tmp_path)
    r, enc, m = rec.region, rec.encoding, rec.model

    assert r.n == 104
    assert len(r.bound_clauses) == 104
    assert r.norm_budgets == (
        NormBudget(indices=(0, 1, 2, 3, 4, 5), epsilon=2.79316, p=2.0, guards=()),
    )
    assert (m.NumVars, m.NumBinVars, m.NumQConstrs, m.NumGenConstrs) == (116, 0, 0, 0)
    assert m.NumConstrs == 6 * (1 + _L2_SEGMENTS + 1) + 1

    lp_text = rec.lp_path.read_text(encoding="utf-8")
    assert "l2_k1_le_2.79316" in lp_text
    assert "l2_k1_tan_i0_b0" in lp_text

    _assert_construct_and_relationship_invariants(rec)

    # Axis directions are tight: each coordinate reaches exactly +-epsilon.
    for i in r.norm_budgets[0].indices:
        m.setObjective(enc.xp[i] - r.x_orig[i], GRB.MAXIMIZE)
        m.optimize()
        assert m.ObjVal == pytest.approx(2.79316, abs=1e-6)
        m.setObjective(enc.xp[i] - r.x_orig[i], GRB.MINIMIZE)
        m.optimize()
        assert m.ObjVal == pytest.approx(-2.79316, abs=1e-6)

    # The diagonal direction is an outer approximation of the Euclidean ball.
    true_max = math.sqrt(6.0) * 2.79316
    m.setObjective(
        gp.quicksum(enc.xp[i] - r.x_orig[i] for i in r.norm_budgets[0].indices),
        GRB.MAXIMIZE,
    )
    m.optimize()
    assert true_max - 1e-6 <= m.ObjVal <= true_max * (1.0 + 1e-3)


def test_e7_full_corpus_51_specs_registry_persistence_and_relationship_rules(tmp_path: Path):
    """E7: Full-corpus 51-spec compilation, encoding, persistence, and relationship verification."""
    spec_paths = sorted(
        glob.glob("test_cases/task1/*.toml")
        + glob.glob("test_cases/task3/*.toml")
        + glob.glob("test_cases/task4/*.toml")
    )
    assert len(spec_paths) == 51

    registry: dict[str, PersistedRegionRecord] = {}
    for path in spec_paths:
        rec = _run_walkthrough_pipeline(path, tmp_path)
        _assert_construct_and_relationship_invariants(rec)
        registry[path] = rec

    assert len(registry) == 51
    assert len(list(tmp_path.glob("*.lp"))) == 51

    # Verify near-threshold Task 4 dataset samples (|x_orig - strict_ub| < 5e-7) satisfy their true strict clauses
    spec_t4_6 = parse_testcase("test_cases/task4/task4_6.toml")
    assert isinstance(spec_t4_6, Task4)
    X_t4_6 = np.load(spec_t4_6.input.dataset_path)["X"]
    for sample_idx in (3, 14):
        r_sample = compile_region(
            formula=spec_t4_6.general_info.formula,
            x_orig=X_t4_6[sample_idx].tolist(),
            continuous_features=spec_t4_6.input.continuous_features,
            categorical_features=spec_t4_6.input.categorical_features,
        )
        for c in r_sample.bound_clauses:
            if c.closed_strict and c.ub is not None and r_sample.x_orig[c.index] < c.ub:
                assert _clause_holds_at_x(c, r_sample.x_orig)
        m_sample = _quiet_model(f"task4_6_s{sample_idx}")
        encode_region(r_sample, m_sample)


def test_e8_differential_oracle_against_independent_formula_resolver():
    """E8: The MILP accepts a sampled point iff the relaxed formula holds.

    The resolver in ``formula_oracle`` walks the AST directly, so it does not
    share the compiler's region construction. ``relaxed`` replaces strict
    comparisons by closed ones and L2 atoms by the encoder's polyhedral
    epigraph. The two-sided check catches both under-approximations and
    unexpected over-approximations.
    """
    spec_paths = sorted(
        glob.glob("test_cases/task1/*.toml")
        + glob.glob("test_cases/task3/*.toml")
        + glob.glob("test_cases/task4/*.toml")
    )
    assert len(spec_paths) == 51

    rng = random.Random(20261128)
    checked = 0
    for path in spec_paths:
        spec = parse_testcase(path)
        if isinstance(spec, Task4):
            x_orig = tuple(float(v) for v in np.load(spec.input.dataset_path)["X"][0])
        else:
            x_orig = tuple(float(v) for v in spec.input.input)

        region = compile_region(
            formula=spec.general_info.formula,
            x_orig=x_orig,
            continuous_features=spec.input.continuous_features,
            categorical_features=spec.input.categorical_features,
        )
        model = _quiet_model(Path(path).stem)
        encoding = encode_region(region, model)
        ast = parse_formula(spec.general_info.formula)

        for point in formula_oracle.sample_points(region, x_orig, rng, 100):
            strict = formula_oracle.evaluate(ast, point, x_orig, "strict")
            relaxed = formula_oracle.evaluate(ast, point, x_orig, "relaxed")
            assert not strict or relaxed, f"strict point escaped the relaxed set: {path} {point}"

            pins = [
                model.addLConstr(encoding.xp[i] == point[i])
                for i in range(region.n)
            ]
            model.setObjective(0.0)
            model.optimize()
            accepted = model.Status == GRB.OPTIMAL
            model.remove(pins)
            model.update()

            assert accepted == relaxed, (
                f"oracle mismatch for {path}: accepted={accepted} relaxed={relaxed}\n"
                f"point={point}"
            )
            checked += 1

    assert checked >= 5100
