from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import numbers
import time

import gurobipy as gp
from gurobipy import GRB

from project_code.encoder.similarity_region.encoder import RegionEncoding
from project_code.encoder.similarity_region.region import (
    BoundClause,
    GuardId,
    NormBudget,
    SimilarityRegion,
)

DEFAULT_TOL = 1e-6
WITNESS_STOP_WINDOW = 1e-5
STRICT_MARGIN_TAU = 1e-5
TIGHT_SOLVER_TOL = 1e-9
FACE_CAP_S = 10.0


def _is_real_number(v: object) -> bool:
    return (
        isinstance(v, (int, float, numbers.Real))
        and not isinstance(v, bool)
        and type(v).__name__ not in ("bool", "bool_")
    )


@dataclass(frozen=True)
class TargetBox:
    lb: tuple[float, ...]
    ub: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.lb, tuple) or not isinstance(self.ub, tuple):
            raise TypeError("TargetBox lb and ub must be tuples")
        if not self.lb or len(self.lb) != len(self.ub):
            raise ValueError("TargetBox lb and ub must be non-empty tuples of equal length")
        for side in (self.lb, self.ub):
            for v in side:
                if not _is_real_number(v):
                    raise TypeError("TargetBox bounds must be real numbers")
                if not math.isfinite(float(v)):
                    raise ValueError(f"TargetBox bound must be finite, got {v}")
        norm_lb = tuple(float(v) for v in self.lb)
        norm_ub = tuple(float(v) for v in self.ub)
        for j, (l, u) in enumerate(zip(norm_lb, norm_ub)):
            if l > u:
                raise ValueError(f"TargetBox empty interval at index {j}: {l} > {u}")
        object.__setattr__(self, "lb", norm_lb)
        object.__setattr__(self, "ub", norm_ub)

    @classmethod
    def from_flat(cls, target: Sequence[float]) -> "TargetBox":
        if isinstance(target, (str, bytes, bytearray, dict, set, frozenset)):
            raise ValueError("flat target must be a non-empty even-length sequence")
        try:
            total_len = len(target)
            items = list(target)
        except TypeError as exc:
            raise ValueError("flat target must be a non-empty even-length sequence") from exc
        if total_len == 0 or total_len % 2 != 0:
            raise ValueError("flat target must be a non-empty even-length sequence")
        m = total_len // 2
        lb = tuple(float(v) if _is_real_number(v) else v for v in items[:m])
        ub = tuple(float(v) if _is_real_number(v) else v for v in items[m:])
        return cls(lb=lb, ub=ub)


class CandidateStatus(Enum):
    OUTSIDE_REGION = "outside_region"
    ON_STRICT_BOUNDARY = "on_strict_boundary"
    RELAXATION_FALSE_POSITIVE = "relaxation_false_positive"
    CONFIRMED_WITNESS = "confirmed_witness"


@dataclass(frozen=True)
class CandidateEvaluation:
    status: CandidateStatus
    x: tuple[float, ...]
    true_margin: float | None = None
    hit_strict_clauses: tuple[BoundClause, ...] = ()


def _clause_holds_closed(c: BoundClause, x: tuple[float, ...], tol: float) -> bool:
    v = x[c.index]
    if c.lb is not None and v < c.lb - tol:
        return False
    if c.ub is not None and v > c.ub + tol:
        return False
    return True


def _clause_hits_strict_boundary(c: BoundClause, x: tuple[float, ...], tol: float) -> bool:
    v = x[c.index]
    if c.lb is not None and v <= c.lb + tol:
        return True
    if c.ub is not None and v >= c.ub - tol:
        return True
    return False


def _budget_holds(b: NormBudget, x: tuple[float, ...], x_orig: tuple[float, ...], tol: float) -> bool:
    if b.p == 1.0:
        l1 = sum(abs(x[i] - x_orig[i]) for i in b.indices)
        return l1 <= b.epsilon + tol
    l2 = math.sqrt(sum((x[i] - x_orig[i]) ** 2 for i in b.indices))
    return l2 <= b.epsilon


def _enumerate_guard_assignments(region: SimilarityRegion) -> list[frozenset[GuardId]]:
    groups = region.branch_groups
    if not groups:
        return [frozenset()]
    results: list[frozenset[GuardId]] = []

    def walk(expanded: frozenset[int], active: frozenset[GuardId]) -> None:
        for idx, grp in enumerate(groups):
            if idx not in expanded and (grp.parent is None or grp.parent in active):
                for g in grp.guards:
                    walk(expanded | {idx}, active | {g})
                return
        results.append(active)

    walk(frozenset(), frozenset())
    return results


def evaluate_candidate(
    x: Sequence[float],
    region: SimilarityRegion,
    target_box: TargetBox,
    forward_fn: Callable[[tuple[float, ...]], Sequence[float]] | None = None,
    tol: float = DEFAULT_TOL,
) -> CandidateEvaluation:
    x_tup = tuple(float(v) for v in x)
    if len(x_tup) != region.n:
        raise ValueError(f"candidate length {len(x_tup)} does not match region.n={region.n}")

    # Step 1: Categorical One-Hot Check
    for block in region.categorical_blocks:
        vals = [x_tup[i] for i in block]
        if any(min(abs(v), abs(v - 1.0)) > tol for v in vals) or abs(sum(vals) - 1.0) > tol:
            return CandidateEvaluation(status=CandidateStatus.OUTSIDE_REGION, x=x_tup)

    # Step 2: Global Input Rules Check
    for c in region.bound_clauses:
        if not c.guards and not _clause_holds_closed(c, x_tup, tol):
            return CandidateEvaluation(status=CandidateStatus.OUTSIDE_REGION, x=x_tup)
    for b in region.norm_budgets:
        if not b.guards and not _budget_holds(b, x_tup, region.x_orig, tol):
            return CandidateEvaluation(status=CandidateStatus.OUTSIDE_REGION, x=x_tup)

    # Step 3: Active Disjunction Branch Search
    valid_hits: list[tuple[BoundClause, ...]] = []
    has_interior_branch = False
    for active in _enumerate_guard_assignments(region):
        clauses_ok = all(
            _clause_holds_closed(c, x_tup, tol)
            for c in region.bound_clauses
            if c.guards and set(c.guards) <= active
        )
        if not clauses_ok:
            continue
        budgets_ok = all(
            _budget_holds(b, x_tup, region.x_orig, tol)
            for b in region.norm_budgets
            if b.guards and set(b.guards) <= active
        )
        if not budgets_ok:
            continue

        # Step 4: Collect hit strict boundaries for this valid branch assignment
        hits = tuple(
            c
            for c in region.bound_clauses
            if c.closed_strict
            and (not c.guards or set(c.guards) <= active)
            and _clause_hits_strict_boundary(c, x_tup, tol)
        )
        if not hits:
            has_interior_branch = True
            break
        valid_hits.append(hits)

    if not has_interior_branch and not valid_hits:
        return CandidateEvaluation(status=CandidateStatus.OUTSIDE_REGION, x=x_tup)

    if not has_interior_branch:
        hit_set = {c for hits in valid_hits for c in hits}
        all_hits = tuple(c for c in region.bound_clauses if c in hit_set)
        return CandidateEvaluation(
            status=CandidateStatus.ON_STRICT_BOUNDARY,
            x=x_tup,
            hit_strict_clauses=all_hits,
        )

    # Step 5: Real-Network Output Check
    if forward_fn is None:
        return CandidateEvaluation(status=CandidateStatus.CONFIRMED_WITNESS, x=x_tup)

    z = tuple(float(v) for v in forward_fn(x_tup))
    if len(z) != len(target_box.lb):
        raise ValueError(
            f"forward_fn output length {len(z)} does not match TargetBox dimension {len(target_box.lb)}"
        )
    true_margin = max(
        max(z_j - ub_j, lb_j - z_j)
        for z_j, lb_j, ub_j in zip(z, target_box.lb, target_box.ub)
    )
    if true_margin > 0.0:
        return CandidateEvaluation(
            status=CandidateStatus.CONFIRMED_WITNESS,
            x=x_tup,
            true_margin=true_margin,
        )
    return CandidateEvaluation(
        status=CandidateStatus.RELAXATION_FALSE_POSITIVE,
        x=x_tup,
        true_margin=true_margin,
    )


@dataclass(frozen=True)
class Verdict:
    """The outcome of the per-face Box protocol.

    ``worst_margin`` is measured against the violated wall and its meaning
    depends on ``status``:

    - ``"verified"``: the largest Dual Ceiling margin over all 2m walls. A
      value at or below the tolerance is the proof that no output escapes.
    - ``"witness"``: the real-network escape margin at ``witness``. It is
      strictly positive, so the Target Box is genuinely violated.
    - ``"timeout"``: the largest margin that could not be resolved. It may be
      positive, because the relaxation can be looser than the real network.

    ``witness`` is the input vector, not the output vector, and it is present
    only when ``status == "witness"``.
    """

    verified: bool
    worst_margin: float
    solves_run: int
    status: str
    witness: tuple[float, ...] | None = None

    @property
    def witness_inputs(self) -> tuple[float, ...] | None:
        return self.witness


def _add_temporary_tau_rows(
    model: gp.Model,
    region: SimilarityRegion,
    region_encoding: RegionEncoding,
    hit_clauses: tuple[BoundClause, ...],
    tau: float,
) -> list[gp.Constr]:
    temp_rows: list[gp.Constr] = []
    for idx, c in enumerate(hit_clauses, start=1):
        i = c.index
        if c.ub is not None:
            target_ub = c.ub - tau
            m_terms = []
            for j, gid in enumerate(c.guards):
                pref_ub = region.scope_bounds(c.guards[:j])[i][1]
                assert pref_ub is not None
                m_val = max(0.0, pref_ub - target_ub)
                m_terms.append(m_val * (1.0 - region_encoding.guards[gid]))
            row = model.addLConstr(
                region_encoding.xp[i] <= target_ub + gp.quicksum(m_terms),
                name=f"bnd_i{i}_le_{target_ub:.6g}_tau#{idx}",
            )
            temp_rows.append(row)
        if c.lb is not None:
            target_lb = c.lb + tau
            m_terms = []
            for j, gid in enumerate(c.guards):
                pref_lb = region.scope_bounds(c.guards[:j])[i][0]
                assert pref_lb is not None
                m_val = max(0.0, target_lb - pref_lb)
                m_terms.append(m_val * (1.0 - region_encoding.guards[gid]))
            row = model.addLConstr(
                region_encoding.xp[i] >= target_lb - gp.quicksum(m_terms),
                name=f"bnd_i{i}_ge_{target_lb:.6g}_tau#{idx}",
            )
            temp_rows.append(row)
    model.update()
    return temp_rows


def _optimize_with_presolve_retry(model: gp.Model) -> tuple[int, int]:
    """Solve once, then retry with ``Presolve = 0`` on a suspect status.

    Why a bad status is never a real proof
    --------------------------------------
    ``x_orig`` and its true network output are feasible on every Box Face.
    The region encoder checks ``x_orig`` before solving, and a face objective
    adds no constraint.
    So ``INFEASIBLE``, ``INF_OR_UNBD``, and ``UNBOUNDED`` cannot describe the
    real model.
    They are Gurobi 12.0.3 Presolve artifacts on narrow GELU rows.
    The ``Aggregate`` pass treats a ``7.36e-8`` parallel-cut sandwich as an
    equality, substitutes the neuron, and divides by a ``3.53e-5`` slope
    difference.
    That amplifies rounding error and produces a false status.
    ``Presolve = 0`` disables aggregation and solves the original rows.

    Measured cost on ``task1_16``
    -----------------------------
    The artifact fires on every face of this model, so the guard is the normal
    path, not a corner case.
    The corpus run records 82 face attempts and 82 retries, which is 164
    solves.
    The perturbation sweep records 446 ``task1_16`` attempts, and all 446
    retry.

    Sticky option (measured, not implemented)
    -----------------------------------------
    A sticky flag would keep ``Presolve = 0`` after the first successful retry
    and restore it once at the end of ``verify_box``.
    ``model.reset()`` preserves parameter changes, so the flag survives the
    internal resets.
    ``task1_16`` would then drop from 164 solves to about 83.
    This is a speed change only, and it cannot change a verdict.
    It stays unbuilt because the current code is already correct inside the
    time budget, and this helper is the highest-risk function after the recent
    state-leak and determinism fixes.
    A dedicated cycle must show identical verdicts and a restored parameter
    before the flag lands.
    See ADR 0002 and the output-protocol QA report.
    """
    model.optimize()
    solves = 1
    status = model.Status
    if status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
        orig_presolve = model.Params.Presolve
        try:
            model.reset()
            model.Params.Presolve = 0
            model.optimize()
            solves += 1
            status = model.Status
        finally:
            model.Params.Presolve = orig_presolve
    return status, solves


def verify_box(
    model: gp.Model,
    outputs: Sequence[gp.Var],
    lb: Sequence[float],
    ub: Sequence[float],
    time_limit: float | None = None,
    tol: float = DEFAULT_TOL,
    *,
    inputs: Sequence[gp.Var] | None = None,
    confirm: Callable[[tuple[float, ...]], bool] | None = None,
    region: SimilarityRegion | None = None,
    region_encoding: RegionEncoding | None = None,
    forward_fn: Callable[[tuple[float, ...]], Sequence[float]] | None = None,
) -> Verdict:
    """Prove that every output stays inside the Target Box, or find a Witness.

    The protocol attacks each of the 2m Box Faces as one linear objective:
    maximize ``outputs[j]`` against ``ub[j]``, then minimize it against
    ``lb[j]``. A face is certified only from the Dual Ceiling ``ObjBound``,
    never from the incumbent ``ObjVal``.

    On the first face whose incumbent escapes, the incumbent input is passed
    to ``evaluate_candidate``, which walks the five decision steps. A
    confirmed witness ends the loop at once. A candidate that the real network
    does not confirm means the relaxation is loose, so the protocol fails safe
    to ``timeout`` instead of certifying.

    ``region`` and ``region_encoding`` enable the strict-wall re-solve: when a
    candidate lands exactly on a strict boundary, temporary rows nudge that
    boundary by ``STRICT_MARGIN_TAU`` and the face is solved once more.

    The model is left as it was found: temporary rows removed, parameters
    restored, and no solution state carried into the next call.
    """
    box = TargetBox(
        lb=tuple(float(v) if _is_real_number(v) else v for v in lb),
        ub=tuple(float(v) if _is_real_number(v) else v for v in ub),
    )
    out_vars = tuple(outputs)
    if len(out_vars) != len(box.lb):
        raise ValueError(
            f"outputs length {len(out_vars)} does not match TargetBox dimension {len(box.lb)}"
        )
    xp_vars: tuple[gp.Var, ...] | None = None
    if region_encoding is not None:
        xp_vars = region_encoding.xp
    elif inputs is not None:
        xp_vars = tuple(inputs)

    t0 = time.monotonic()
    worst = -math.inf
    solved = 0
    orig_time_limit = model.Params.TimeLimit
    if hasattr(model, "reset"):
        # Start from a clean solver state so repeated calls are deterministic
        # instead of inheriting a previous solution and parameter set.
        # Commit pending model changes first: reset() reverts to the state at
        # the last update(), and dropping a caller's pending constraint would
        # verify a larger model than the caller built.
        model.update()
        model.reset()

    try:
        for j, out_var in enumerate(out_vars):
            for sense, rhs in ((GRB.MAXIMIZE, box.ub[j]), (GRB.MINIMIZE, box.lb[j])):
                if time_limit is not None:
                    rem = time_limit - (time.monotonic() - t0)
                    if rem <= 0.0:
                        return Verdict(
                            verified=False,
                            worst_margin=worst,
                            solves_run=solved,
                            status="timeout",
                            witness=None,
                        )
                    model.Params.TimeLimit = min(FACE_CAP_S, rem)

                model.setObjective(out_var, sense)
                if sense == GRB.MAXIMIZE:
                    model.Params.BestBdStop = rhs + tol
                    model.Params.BestObjStop = rhs + tol + WITNESS_STOP_WINDOW
                else:
                    model.Params.BestBdStop = rhs - tol
                    model.Params.BestObjStop = rhs - tol - WITNESS_STOP_WINDOW

                status, inc_solves = _optimize_with_presolve_retry(model)
                solved += inc_solves

                if status not in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT):
                    return Verdict(
                        verified=False,
                        worst_margin=worst,
                        solves_run=solved,
                        status="timeout",
                        witness=None,
                    )

                bound = float(model.ObjBound)
                if not math.isfinite(bound):
                    return Verdict(
                        verified=False,
                        worst_margin=worst,
                        solves_run=solved,
                        status="timeout",
                        witness=None,
                    )

                margin_bound = bound - rhs if sense == GRB.MAXIMIZE else rhs - bound
                if margin_bound <= tol:
                    worst = max(worst, margin_bound)
                    continue

                inc = float(model.ObjVal) if model.SolCount > 0 else None
                margin_inc = (
                    (inc - rhs if sense == GRB.MAXIMIZE else rhs - inc)
                    if inc is not None and math.isfinite(inc)
                    else None
                )

                if margin_inc is not None and margin_inc > tol:
                    cand_x = (
                        tuple(float(v.X) for v in xp_vars)
                        if xp_vars is not None
                        else tuple(float(v.X) for v in out_vars)
                    )
                    if region is not None:
                        ev = evaluate_candidate(
                            cand_x, region, box, forward_fn=forward_fn, tol=tol
                        )
                        if (
                            ev.status == CandidateStatus.ON_STRICT_BOUNDARY
                            and region_encoding is not None
                        ):
                            orig_feas = model.Params.FeasibilityTol
                            orig_int = model.Params.IntFeasTol
                            orig_opt = model.Params.OptimalityTol
                            temp_rows = _add_temporary_tau_rows(
                                model,
                                region,
                                region_encoding,
                                ev.hit_strict_clauses,
                                STRICT_MARGIN_TAU,
                            )
                            try:
                                model.Params.FeasibilityTol = TIGHT_SOLVER_TOL
                                model.Params.IntFeasTol = TIGHT_SOLVER_TOL
                                model.Params.OptimalityTol = TIGHT_SOLVER_TOL
                                if time_limit is not None:
                                    rem = time_limit - (time.monotonic() - t0)
                                    if rem <= 0.0:
                                        return Verdict(
                                            verified=False,
                                            worst_margin=max(worst, margin_bound),
                                            solves_run=solved,
                                            status="timeout",
                                            witness=None,
                                        )
                                    model.Params.TimeLimit = min(FACE_CAP_S, rem)
                                st_tau, tau_solves = _optimize_with_presolve_retry(model)
                                solved += tau_solves
                                if st_tau not in (
                                    GRB.OPTIMAL,
                                    GRB.USER_OBJ_LIMIT,
                                    GRB.TIME_LIMIT,
                                ):
                                    return Verdict(
                                        verified=False,
                                        worst_margin=max(worst, margin_bound),
                                        solves_run=solved,
                                        status="timeout",
                                        witness=None,
                                    )
                                bound_tau = float(model.ObjBound)
                                if not math.isfinite(bound_tau):
                                    return Verdict(
                                        verified=False,
                                        worst_margin=max(worst, margin_bound),
                                        solves_run=solved,
                                        status="timeout",
                                        witness=None,
                                    )
                                margin_bound_tau = (
                                    bound_tau - rhs
                                    if sense == GRB.MAXIMIZE
                                    else rhs - bound_tau
                                )
                                if margin_bound_tau <= tol:
                                    worst = max(worst, margin_bound_tau)
                                    continue
                                if model.SolCount <= 0:
                                    return Verdict(
                                        verified=False,
                                        worst_margin=max(worst, margin_bound_tau),
                                        solves_run=solved,
                                        status="timeout",
                                        witness=None,
                                    )
                                inc_tau = float(model.ObjVal)
                                if not math.isfinite(inc_tau):
                                    return Verdict(
                                        verified=False,
                                        worst_margin=max(worst, margin_bound_tau),
                                        solves_run=solved,
                                        status="timeout",
                                        witness=None,
                                    )
                                margin_inc = (
                                    inc_tau - rhs
                                    if sense == GRB.MAXIMIZE
                                    else rhs - inc_tau
                                )
                                margin_bound = margin_bound_tau
                                if margin_inc <= tol:
                                    return Verdict(
                                        verified=False,
                                        worst_margin=max(worst, margin_bound_tau),
                                        solves_run=solved,
                                        status="timeout",
                                        witness=None,
                                    )
                                cand_x = tuple(
                                    float(v.X) for v in region_encoding.xp
                                )
                                ev = evaluate_candidate(
                                    cand_x,
                                    region,
                                    box,
                                    forward_fn=forward_fn,
                                    tol=tol,
                                )
                            finally:
                                for row in temp_rows:
                                    model.remove(row)
                                model.Params.FeasibilityTol = orig_feas
                                model.Params.IntFeasTol = orig_int
                                model.Params.OptimalityTol = orig_opt
                                model.update()

                        if ev.status != CandidateStatus.CONFIRMED_WITNESS:
                            return Verdict(
                                verified=False,
                                worst_margin=max(worst, margin_bound),
                                solves_run=solved,
                                status="timeout",
                                witness=None,
                            )
                    if confirm is not None and not confirm(cand_x):
                        return Verdict(
                            verified=False,
                            worst_margin=max(worst, margin_bound),
                            solves_run=solved,
                            status="timeout",
                            witness=None,
                        )
                    return Verdict(
                        verified=False,
                        worst_margin=max(worst, margin_inc),
                        solves_run=solved,
                        status="witness",
                        witness=cand_x,
                    )

                return Verdict(
                    verified=False,
                    worst_margin=max(worst, margin_bound),
                    solves_run=solved,
                    status="timeout",
                    witness=None,
                )
    finally:
        model.Params.BestBdStop = GRB.INFINITY
        model.Params.BestObjStop = -GRB.INFINITY
        model.Params.TimeLimit = orig_time_limit

    return Verdict(
        verified=True,
        worst_margin=worst,
        solves_run=solved,
        status="verified",
        witness=None,
    )
