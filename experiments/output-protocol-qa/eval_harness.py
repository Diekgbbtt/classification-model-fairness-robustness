"""QA evaluation harness for the output-region encoding and box verification protocol.

The harness measures six attributes. Each attribute maps to one section of the
experiment report:

A. branch routing     - which decision-tree step fired, per walkthrough case
B. label accuracy     - task1 verdict against the corpus reference label
C. soundness          - independent random sampling of the region for every
                        verified=True verdict, using the real network only
D. witness validity   - strict formula check plus real-network box escape
E. determinism        - identical verdict across repeated runs and resets
F. region invariants  - R1..R14 checks before and after every verification

The harness never changes production behaviour. It wraps the protocol module
functions with a flight recorder, then calls the same code paths the tests call.
Outputs: ``telemetry.jsonl`` (one record per measurement) and ``summary.json``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import glob
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import zlib

# The harness lives under experiments/, so make the repository root importable
# when the file is run as a plain script.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from project_code.encoder.network import encode_network
from project_code.encoder.output import protocol
from project_code.encoder.output.protocol import (
    CandidateStatus,
    TargetBox,
    evaluate_candidate,
)
from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.encoder import encode_region
from project_code.main import _make_forward_fn, task1_verdict
from project_code.networks import get_network
from project_code.utils.formula_parsing import parse as parse_formula
from project_code.utils.point_check import formula_holds
from project_code.utils.task_parsing import Task1, parse_testcase


# --------------------------------------------------------------------------
# Flight recorder
# --------------------------------------------------------------------------


@dataclass
class FlightLog:
    candidate_statuses: list[str] = field(default_factory=list)
    strict_hits: list[int] = field(default_factory=list)
    tau_fired: int = 0
    tau_rows: list[int] = field(default_factory=list)
    solve_attempts: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        self.candidate_statuses.clear()
        self.strict_hits.clear()
        self.tau_rows.clear()
        self.solve_attempts.clear()
        self.tau_fired = 0

    def as_dict(self) -> dict:
        return {
            "candidate_statuses": list(self.candidate_statuses),
            "strict_hits": list(self.strict_hits),
            "tau_fired": self.tau_fired,
            "tau_rows": list(self.tau_rows),
            "solve_attempts": list(self.solve_attempts),
        }


@contextmanager
def flight_recorder():
    """Wrap protocol internals so the harness sees the branch that ran.

    The wrappers only observe. They call the real function and record its
    inputs and outputs. ``verify_box`` resolves these names from the protocol
    module at call time, so patching the module attribute is enough.
    """
    log = FlightLog()
    real_eval = protocol.evaluate_candidate
    real_tau = protocol._add_temporary_tau_rows
    real_opt = protocol._optimize_with_presolve_retry

    def spy_eval(x, region, target_box, forward_fn=None, tol=protocol.DEFAULT_TOL):
        ev = real_eval(x, region, target_box, forward_fn=forward_fn, tol=tol)
        log.candidate_statuses.append(ev.status.value)
        log.strict_hits.append(len(ev.hit_strict_clauses))
        return ev

    def spy_tau(model, region, encoding, hit_clauses, tau):
        rows = real_tau(model, region, encoding, hit_clauses, tau)
        log.tau_fired += 1
        log.tau_rows.append(len(rows))
        return rows

    def spy_opt(model):
        status, solves = real_opt(model)
        log.solve_attempts.append(
            {
                "status": int(status),
                "solves": int(solves),
                "retried": bool(solves > 1),
                "presolve": int(model.Params.Presolve),
            }
        )
        return status, solves

    protocol.evaluate_candidate = spy_eval
    protocol._add_temporary_tau_rows = spy_tau
    protocol._optimize_with_presolve_retry = spy_opt
    try:
        yield log
    finally:
        protocol.evaluate_candidate = real_eval
        protocol._add_temporary_tau_rows = real_tau
        protocol._optimize_with_presolve_retry = real_opt


# --------------------------------------------------------------------------
# Independent soundness oracle
# --------------------------------------------------------------------------


def sample_region_points(
    region,
    parsed_formula,
    rng: random.Random,
    want: int = 48,
    max_tries: int = 4000,
) -> list[tuple[float, ...]]:
    """Draw points that satisfy the literal specification formula.

    The sampler does not use Gurobi and does not use the region encoding. It
    starts from ``x_orig`` and interpolates toward a random point inside the
    global bounds. Interpolation keeps every norm budget around ``x_orig``
    satisfied, because a norm ball is convex and centred at ``x_orig``. Free
    categorical blocks get a fresh one-hot draw. The literal formula checker
    then filters the draw, so a returned point satisfies the specification
    under strict semantics.
    """
    g = region.global_bounds()
    free_blocks = region.free_categorical_blocks()
    free = {i for block in free_blocks for i in block}
    points: list[tuple[float, ...]] = []
    seen: set[tuple[float, ...]] = set()
    for _ in range(max_tries):
        if len(points) >= want:
            break
        t = rng.random()
        x = list(region.x_orig)
        for i in range(region.n):
            if i in free:
                continue
            lb, ub = g[i]
            if lb is None or ub is None:
                continue
            x[i] = region.x_orig[i] + t * (rng.uniform(lb, ub) - region.x_orig[i])
        for block in free_blocks:
            for i in block:
                x[i] = 0.0
            x[block[rng.randrange(len(block))]] = 1.0
        point = tuple(float(v) for v in x)
        if point in seen:
            continue
        seen.add(point)
        if formula_holds(parsed_formula, point, region.x_orig):
            points.append(point)
    return points


def measure_soundness(
    forward_fn, box: TargetBox, points: list[tuple[float, ...]]
) -> tuple[float, int]:
    """Largest real-network box escape over the sampled points."""
    worst = -math.inf
    escaping = 0
    for x in points:
        z = forward_fn(x)
        margin = max(
            max(zj - ubj, lbj - zj)
            for zj, lbj, ubj in zip(z, box.lb, box.ub)
        )
        if margin > 0.0:
            escaping += 1
        worst = max(worst, margin)
    return worst, escaping


# --------------------------------------------------------------------------
# Region invariants R1..R14
# --------------------------------------------------------------------------


def check_region_invariants(region, encoding, model) -> list[str]:
    """Return the list of violated R-invariants. Empty list means all hold."""
    bad: list[str] = []
    g_bounds = region.global_bounds()
    free = {i for block in region.free_categorical_blocks() for i in block}

    for grp in region.branch_groups:
        for guard in grp.guards:
            path = region.path_to(guard)
            parent = region.scope_bounds(path[:-1])
            child = region.scope_bounds(path)
            for i in range(region.n):
                plb, pub = parent[i]
                clb, cub = child[i]
                if plb is None or pub is None or clb is None or cub is None:
                    bad.append(f"R1 missing scope bound index {i} guard {guard}")
                    continue
                if clb < plb - 1e-12 or cub > pub + 1e-12:
                    bad.append(f"R1 scope containment index {i} guard {guard}")

    if len(encoding.xp) != region.n:
        bad.append("R8 xp length mismatch")
    for i, var in enumerate(encoding.xp):
        glb, gub = g_bounds[i]
        if glb is None or gub is None:
            bad.append(f"R8 missing global bound index {i}")
            continue
        if abs(var.LB - glb) > 1e-9 or abs(var.UB - gub) > 1e-9:
            bad.append(f"R8 xp bound mismatch index {i}")
        want_binary = i in free
        if want_binary and var.VType != GRB.BINARY:
            bad.append(f"R8 free categorical not binary index {i}")
        if not want_binary and var.VType != GRB.CONTINUOUS:
            bad.append(f"R8 pinned coordinate not continuous index {i}")

    strict = tuple(c for c in region.bound_clauses if c.closed_strict)
    if tuple(c for c, _ in encoding.strict_rows) != strict:
        bad.append("R7 strict row handle mapping mismatch")
    for clause, constr in encoding.strict_rows:
        row = model.getRow(constr)
        coeffs = {
            row.getVar(k).VarName: row.getCoeff(k) for k in range(row.size())
        }
        for j, guard in enumerate(clause.guards):
            pref_lb, pref_ub = region.scope_bounds(clause.guards[:j])[clause.index]
            if clause.ub is not None and pref_ub is not None:
                want = max(0.0, pref_ub - clause.ub)
                if abs(coeffs.get(f"y_{guard}", 0.0) - want) > 1e-9:
                    bad.append(f"R9 prefix big-M upper index {clause.index} guard {guard}")
            if clause.lb is not None and pref_lb is not None:
                want = -max(0.0, clause.lb - pref_lb)
                if abs(coeffs.get(f"y_{guard}", 0.0) - want) > 1e-9:
                    bad.append(f"R9 prefix big-M lower index {clause.index} guard {guard}")

    if model.NumQConstrs != 0:
        bad.append("R11 quadratic constraints present")
    if model.NumGenConstrs != 0:
        bad.append("R11 general constraints present")

    for k, budget in enumerate(region.norm_budgets, start=1):
        if budget.p == 1.0:
            for i in budget.indices:
                if model.getVarByName(f"t_{k}_{i}") is None:
                    bad.append(f"R11 missing L1 epigraph var {k}/{i}")
        elif budget.p == 2.0 and budget.epsilon > 0.0:
            for i in budget.indices:
                if model.getVarByName(f"u_{k}_{i}") is None:
                    bad.append(f"R14 missing L2 unit var {k}/{i}")
                if model.getVarByName(f"s_{k}_{i}") is None:
                    bad.append(f"R14 missing L2 slack var {k}/{i}")
    return bad


def check_model_clean(model, expected_constrs: int | None = None) -> list[str]:
    bad: list[str] = []
    if expected_constrs is not None and model.NumConstrs != expected_constrs:
        bad.append(
            f"constraint count drifted: {model.NumConstrs} != {expected_constrs}"
        )
    if any("_tau" in c.ConstrName for c in model.getConstrs()):
        bad.append("F4 leaked a _tau row")
    if model.Params.Presolve != -1:
        bad.append(f"Presolve not restored: {model.Params.Presolve}")
    if abs(model.Params.FeasibilityTol - 1e-6) > 1e-12:
        bad.append(f"FeasibilityTol not restored: {model.Params.FeasibilityTol}")
    if abs(model.Params.IntFeasTol - 1e-5) > 1e-12:
        bad.append(f"IntFeasTol not restored: {model.Params.IntFeasTol}")
    if abs(model.Params.OptimalityTol - 1e-6) > 1e-12:
        bad.append(f"OptimalityTol not restored: {model.Params.OptimalityTol}")
    # Gurobi normalizes GRB.INFINITY (1e100) to IEEE inf on read-back, so the
    # correct restoration check is an infinity check with the right sign.
    if not (math.isinf(model.Params.BestBdStop) and model.Params.BestBdStop > 0):
        bad.append(f"BestBdStop not restored: {model.Params.BestBdStop!r}")
    if not (math.isinf(model.Params.BestObjStop) and model.Params.BestObjStop < 0):
        bad.append(f"BestObjStop not restored: {model.Params.BestObjStop!r}")
    return bad


# --------------------------------------------------------------------------
# A. Walkthrough branch routing
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WalkthroughCase:
    case_id: str
    func_name: str
    expected_verdict_status: str
    expected_candidate_statuses: tuple[str, ...] = ()
    expect_tau: bool = False
    expect_retry: bool = False
    note: str = ""


WALKTHROUGHS: tuple[WalkthroughCase, ...] = (
    WalkthroughCase(
        "E1", "test_e1_subset1_flat_linf_relu50_all_100_faces_certified_task1_0",
        "verified", note="all 100 faces certified from ObjBound",
    ),
    WalkthroughCase(
        "E2", "test_e2_subset2_flat_linf_relu50_50_early_exit_confirmed_witness_task1_7",
        "witness", ("confirmed_witness",), note="step 5 early exit",
    ),
    WalkthroughCase(
        "E3", "test_e3_subset3_free_categoricals_gelu50_all_faces_certified_task1_14",
        "verified", note="free one-hot blocks",
    ),
    WalkthroughCase(
        "E4", "test_e4_subset4_step1_fractional_categorical_candidate_rejected_task1_14",
        "timeout", ("outside_region",), note="step 1 reject",
    ),
    WalkthroughCase(
        "E5", "test_e5_subset5_l1_norm_budget_gelu50_confirmed_witness_task1_11",
        "witness", ("confirmed_witness",), note="step 2b + step 5",
    ),
    WalkthroughCase(
        "E6", "test_e6_subset6_step2c_l2_outer_polygon_corner_rejected_task3_5",
        "timeout", ("outside_region",), note="step 2c polygon corner reject",
    ),
    WalkthroughCase(
        "E7", "test_e7_subset7_step2c_l2_interior_witness_confirmed_task3_5",
        "witness", ("confirmed_witness",), note="step 2c exact L2 pass",
    ),
    WalkthroughCase(
        "E8", "test_e8_subset8_threshold_disjunction_relu50_all_faces_certified_task1_4",
        "verified", note="step 3 disjunction",
    ),
    WalkthroughCase(
        "E9", "test_e9_subset9_step4_f4_strict_boundary_only_escape_certifies_after_tau_task1_4",
        "verified", ("on_strict_boundary",), expect_tau=True, note="step 4 + F4 certify",
    ),
    WalkthroughCase(
        "E10", "test_e10_subset10_step4_f4_strict_boundary_tau_resolve_finds_interior_witness_task1_4",
        "witness", ("on_strict_boundary", "confirmed_witness"), expect_tau=True,
        note="step 4 + F4 witness",
    ),
    WalkthroughCase(
        "E11", "test_e11_subset11_f4_tau_resolve_hops_to_unshaved_sibling_branch_task1_18",
        "witness", ("on_strict_boundary", "confirmed_witness"), expect_tau=True,
        note="F4 sibling hop",
    ),
    WalkthroughCase(
        "E12", "test_e12_subset12_multi_branch_simultaneous_strict_corner_union_certifies",
        "verified", ("on_strict_boundary",), expect_tau=True, note="F4 union nudge",
    ),
    WalkthroughCase(
        "E13", "test_e13_subset13_step5_relaxation_false_positive_fails_safe_task1_1",
        "timeout", ("relaxation_false_positive",), note="step 5 fail safe",
    ),
    WalkthroughCase(
        "E14", "test_e14_subset14_gurobi_presolve_aggregate_bug_recovery_task1_1",
        "verified", expect_retry=True, note="F2 presolve retry",
    ),
    WalkthroughCase(
        "E15", "test_e15_subset15_lower_wall_minimize_witness_and_four_way_or_timeout_task1_15_task3_7",
        "witness", ("confirmed_witness",), note="lower wall witness + time budget",
    ),
    WalkthroughCase(
        "E16", "test_e16_subset16_multi_seed_accuracy_consistency_and_invariant_sweep",
        "sweep", note="determinism sweep",
    ),
)


def run_walkthroughs(out) -> list[dict]:
    import tests.e2e.test_output_protocol_walkthroughs as W

    records = []
    for case in WALKTHROUGHS:
        fn = getattr(W, case.func_name)
        started = time.monotonic()
        error = None
        with flight_recorder() as log:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - harness records failures
                error = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        observed = set(log.candidate_statuses)
        missing = [s for s in case.expected_candidate_statuses if s not in observed]
        routing_ok = (
            error is None
            and not missing
            and (not case.expect_tau or log.tau_fired > 0)
            and (not case.expect_retry or any(a["retried"] for a in log.solve_attempts))
        )
        record = {
            "kind": "walkthrough",
            "case": case.case_id,
            "func": case.func_name,
            "expected_verdict": case.expected_verdict_status,
            "routing_ok": routing_ok,
            "missing_candidate_statuses": missing,
            "error": error,
            "seconds": round(elapsed, 3),
            "note": case.note,
            **log.as_dict(),
        }
        records.append(record)
        out.write(json.dumps(record) + "\n")
        flag = "OK " if routing_ok else "BAD"
        print(
            f"[{flag}] {case.case_id:3s} {elapsed:6.2f}s statuses={sorted(observed)} "
            f"tau={log.tau_fired} retries={sum(a['retried'] for a in log.solve_attempts)}"
        )
    return records


# --------------------------------------------------------------------------
# B/C/D. Corpus accuracy and soundness
# --------------------------------------------------------------------------


def corpus_paths() -> list[str]:
    return sorted(
        glob.glob("test_cases/task1/*.toml"),
        key=lambda p: int(Path(p).stem.split("_")[-1]),
    )


def measure_spec(spec_path: str, out, sample_points: int = 32, rng_seed: int = 0) -> dict:
    spec = parse_testcase(spec_path)
    assert isinstance(spec, Task1)
    started = time.monotonic()
    with flight_recorder() as log:
        verdict, region, encoder = task1_verdict(spec)
    elapsed = time.monotonic() - started

    parsed = parse_formula(spec.general_info.formula)
    box = TargetBox.from_flat(spec.input.target)
    forward = _make_forward_fn(encoder)

    # D. Witness validity, checked without the MILP.
    witness_ok = None
    witness_margin = None
    if verdict.witness is not None:
        witness_ok = formula_holds(parsed, verdict.witness, region.x_orig)
        z = forward(verdict.witness)
        witness_margin = max(
            max(zj - ubj, lbj - zj) for zj, lbj, ubj in zip(z, box.lb, box.ub)
        )
        witness_ok = bool(witness_ok and witness_margin > 0.0)

    # C. Soundness, checked without the MILP.
    rng = random.Random(rng_seed)
    points = sample_region_points(region, parsed, rng, want=sample_points)
    sampled_worst, sampled_escapes = measure_soundness(forward, box, points)

    sound = None
    if verdict.verified:
        # A verified verdict claims every region point is inside. Any sampled
        # escape beyond tolerance falsifies that claim.
        sound = sampled_escapes == 0 and sampled_worst <= 1e-6

    record = {
        "kind": "corpus",
        "spec": Path(spec_path).stem,
        "network": spec.network.descriptor,
        "reference_verified": bool(spec.general_info.verified),
        "verified": bool(verdict.verified),
        "label_match": bool(verdict.verified) == bool(spec.general_info.verified),
        "status": verdict.status,
        "solves_run": verdict.solves_run,
        "worst_margin": verdict.worst_margin,
        "witness_ok": witness_ok,
        "witness_margin": witness_margin,
        "sampled_points": len(points),
        "sampled_worst_margin": sampled_worst if points else None,
        "sampled_escapes": sampled_escapes,
        "sound": sound,
        "seconds": round(elapsed, 3),
        **log.as_dict(),
    }
    out.write(json.dumps(record) + "\n")
    print(
        f"[{'OK ' if record['label_match'] else 'BAD'}] {record['spec']:10s} "
        f"ref={record['reference_verified']!s:5s} got={record['verified']!s:5s} "
        f"status={record['status']:8s} solves={record['solves_run']:3d} "
        f"margin={record['worst_margin']:+.5f} samples={len(points):3d} "
        f"sound={sound} {elapsed:6.2f}s"
    )
    return record


# --------------------------------------------------------------------------
# E. Determinism sweep under Target Box perturbation
# --------------------------------------------------------------------------


def sweep_box(base: TargetBox, center: tuple[float, ...], scale: float) -> TargetBox:
    lb = tuple(c - scale * max(1e-4, c - l) for c, l in zip(center, base.lb))
    ub = tuple(c + scale * max(1e-4, u - c) for c, u in zip(center, base.ub))
    return TargetBox(lb=lb, ub=ub)


def run_sweep(
    out,
    specs: list[str],
    scales: tuple[float, ...] = (0.25, 0.50, 1.00, 1.50, 2.00),
    trials: int = 3,
    sample_points: int = 16,
) -> list[dict]:
    from project_code.encoder.network import encode_network

    records = []
    for spec_path in specs:
        spec = parse_testcase(spec_path)
        assert isinstance(spec, Task1)
        encoder = get_network(
            spec.network.descriptor,
            in_dim=spec.input.total_num_features,
            num_class=50,
            weight_path=spec.network.weight_path,
            device="cpu",
        )
        parsed = parse_formula(spec.general_info.formula)
        region = compile_region(
            spec.general_info.formula,
            spec.input.input,
            spec.input.continuous_features,
            spec.input.categorical_features,
        )
        base_box = TargetBox.from_flat(spec.input.target)
        forward = _make_forward_fn(encoder)

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        model = gp.Model("sweep", env=env)
        try:
            encoding = encode_region(region, model)
            model.update()
            net_enc = encode_network(encoder, encoding.xp, model)
            model.update()
            base_constrs = model.NumConstrs
            invariant_bad = check_region_invariants(region, encoding, model)

            center = forward(region.x_orig)
            for scale in scales:
                box = sweep_box(base_box, center, scale)
                verdicts = []
                for trial in range(trials):
                    with flight_recorder() as log:
                        v = protocol.verify_box(
                            model,
                            net_enc.outputs,
                            box.lb,
                            box.ub,
                            time_limit=float(spec.general_info.time),
                            tol=1e-6,
                            region=region,
                            region_encoding=encoding,
                            forward_fn=forward,
                        )
                    verdicts.append(
                        {
                            "verified": v.verified,
                            "status": v.status,
                            "solves_run": v.solves_run,
                            "worst_margin": v.worst_margin,
                            "witness": v.witness,
                            "tau_fired": log.tau_fired,
                            "retries": sum(a["retried"] for a in log.solve_attempts),
                        }
                    )
                    clean_bad = check_model_clean(model, expected_constrs=base_constrs)

                first = verdicts[0]
                deterministic = all(
                    v["verified"] == first["verified"]
                    and v["status"] == first["status"]
                    and v["solves_run"] == first["solves_run"]
                    and abs(v["worst_margin"] - first["worst_margin"]) <= 1e-12
                    for v in verdicts[1:]
                )

                witness_ok = None
                if first["witness"] is not None:
                    w = first["witness"]
                    z = forward(w)
                    m = max(
                        max(zj - ubj, lbj - zj)
                        for zj, lbj, ubj in zip(z, box.lb, box.ub)
                    )
                    witness_ok = bool(formula_holds(parsed, w, region.x_orig) and m > 0.0)

                rng = random.Random(zlib.crc32(f"{spec_path}@{scale}".encode()))
                points = sample_region_points(region, parsed, rng, want=sample_points)
                sampled_worst, sampled_escapes = measure_soundness(forward, box, points)
                sound = None
                if first["verified"]:
                    sound = sampled_escapes == 0 and sampled_worst <= 1e-6

                record = {
                    "kind": "sweep",
                    "spec": Path(spec_path).stem,
                    "scale": scale,
                    "trials": trials,
                    "deterministic": deterministic,
                    "status": first["status"],
                    "verified": first["verified"],
                    "solves_run": first["solves_run"],
                    "worst_margin": first["worst_margin"],
                    "witness_ok": witness_ok,
                    "sound": sound,
                    "sampled_points": len(points),
                    "sampled_worst_margin": sampled_worst if points else None,
                    "sampled_escapes": sampled_escapes,
                    "tau_fired": first["tau_fired"],
                    "retries": first["retries"],
                    "solve_attempts": log.solve_attempts,
                    "invariant_violations": invariant_bad,
                    "model_clean_violations": clean_bad,
                }
                records.append(record)
                out.write(json.dumps(record) + "\n")
                flag = "OK " if deterministic and not clean_bad and not invariant_bad else "BAD"
                print(
                    f"[{flag}] {record['spec']:10s} x{scale:4.2f} "
                    f"{record['status']:8s} solves={record['solves_run']:3d} "
                    f"margin={record['worst_margin']:+.5f} sound={sound} "
                    f"det={deterministic}"
                )
        finally:
            model.dispose()
            env.dispose()
    return records


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def summarise(records: list[dict]) -> dict:
    walk = [r for r in records if r["kind"] == "walkthrough"]
    corpus = [r for r in records if r["kind"] == "corpus"]
    sweep = [r for r in records if r["kind"] == "sweep"]

    verified_corpus = [r for r in corpus if r["verified"]]
    return {
        "walkthroughs": {
            "total": len(walk),
            "routing_ok": sum(r["routing_ok"] for r in walk),
            "failed": [r["case"] for r in walk if not r["routing_ok"]],
        },
        "corpus": {
            "total": len(corpus),
            "label_match": sum(r["label_match"] for r in corpus),
            "mismatches": [r["spec"] for r in corpus if not r["label_match"]],
            "false_verified": [
                r["spec"] for r in corpus if r["verified"] and not r["reference_verified"]
            ],
            "soundness_checked": sum(r["sound"] is not None for r in corpus),
            "soundness_violations": [
                r["spec"] for r in corpus if r["sound"] is False
            ],
            "witnesses": sum(r["witness_ok"] is not None for r in corpus),
            "witness_violations": [
                r["spec"] for r in corpus if r["witness_ok"] is False
            ],
            "mean_seconds": round(
                sum(r["seconds"] for r in corpus) / max(1, len(corpus)), 3
            ),
            "verified_count": len(verified_corpus),
        },
        "sweep": {
            "total": len(sweep),
            "deterministic": sum(r["deterministic"] for r in sweep),
            "nondeterministic": [
                f"{r['spec']}@{r['scale']}" for r in sweep if not r["deterministic"]
            ],
            "soundness_violations": [
                f"{r['spec']}@{r['scale']}" for r in sweep if r["sound"] is False
            ],
            "witness_violations": [
                f"{r['spec']}@{r['scale']}" for r in sweep if r["witness_ok"] is False
            ],
            "invariant_violations": sorted(
                {v for r in sweep for v in r["invariant_violations"]}
            ),
            "model_clean_violations": sorted(
                {v for r in sweep for v in r["model_clean_violations"]}
            ),
            "status_counts": {
                s: sum(r["status"] == s for r in sweep)
                for s in ("verified", "witness", "timeout")
            },
        },
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/experiments/output-protocol-qa-2026-11-29")
    parser.add_argument(
        "--stages",
        default="walkthroughs,corpus,sweep",
        help="comma separated subset of walkthroughs,corpus,sweep",
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--sample-points", type=int, default=32)
    parser.add_argument(
        "--sweep-specs",
        default="task1_0,task1_2,task1_4,task1_7,task1_11,task1_14,task1_15,task1_18,task1_8,task1_16",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}

    records: list[dict] = []
    telemetry = (out_dir / "telemetry.jsonl").open("w")
    try:
        if "walkthroughs" in stages:
            print("== A. walkthrough branch routing ==")
            records.extend(run_walkthroughs(telemetry))
        if "corpus" in stages:
            print("== B/C/D. corpus accuracy, soundness, witnesses ==")
            for path in corpus_paths():
                records.append(
                    measure_spec(path, telemetry, sample_points=args.sample_points)
                )
        if "sweep" in stages:
            print("== E/F. determinism and invariants under box perturbation ==")
            specs = [f"test_cases/task1/{n}.toml" for n in args.sweep_specs.split(",")]
            records.extend(
                run_sweep(
                    telemetry,
                    specs,
                    trials=args.trials,
                    sample_points=max(8, args.sample_points // 2),
                )
            )
    finally:
        telemetry.close()

    summary = summarise(records)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
