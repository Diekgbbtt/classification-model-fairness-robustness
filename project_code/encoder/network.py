"""Stage 2 network layer encoding for the MILP Engine.

Encodes the real Encoder Network module by module into the Gurobi model that
already holds the Similarity Region encoding. The network input variables are
the Stage 1 region variables, so region and network join at the inputs by
construction.

Soundness rules:
- Propagated neuron bounds come from proven dual bounds only. An incumbent
  value can sit outside the true range by the solver gap and would cut real
  behaviours out of the encoding.
- A bound solve that fails or times out leaves the neuron untightened.
- GELU hull cut intercepts are relaxed by a tiny epsilon so float rounding
  cannot make a cut invalid.

Any unexpected solver status fails safe: verification reports not verified
instead of claiming a proof.

All coefficients below were calibrated by experiment on the full task1
corpus. See docs/experiments/gelu-encoding-2026-11-28/EXPERIMENT-RESULTS.md.
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB
import torch
from torch import nn

# Calibrated constant set (experiment gelu-encoding-2026-11-28).
TOL = 1e-6
LINE_EPS = 1e-9
HULL_SLOPES = 8
TANGENT_POINTS = 1
PIECE_BUDGET = 75
K_MIN = 1
K_CAP = 32
BOUND_GAP = 1e-9
BOUND_CAP_S = 5.0
BOUND_WORKERS = 8

# GELU tanh approximation constants, matching nn.GELU(approximate="tanh").
_GELU_C1 = math.sqrt(2.0 / math.pi)
_GELU_C2 = 0.044715

# Calibrated tanh GELU facts: inflection points and global minimum.
GELU_X1 = -1.418504008790828
GELU_X2 = 1.418504008790828
GELU_MIN_X = -0.7524614220710162
GELU_MIN = -0.17004075057125406


@dataclass(frozen=True)
class NetworkEncoding:
    """The encoded network: one output variable per Encoder Network output."""

    outputs: tuple[gp.Var, ...]


@dataclass(frozen=True)
class Verdict:
    """The outcome of the Box Face protocol for one Target Box."""

    verified: bool
    worst_margin: float
    solves_run: int
    status: str
    witness_inputs: tuple[float, ...] | None = None


# Per face solver time cap. Keeps one hard face from consuming the budget.
FACE_CAP_S = 10.0
# Witness window: an incumbent this far past the Box Face proves violation.
WITNESS_WINDOW = 1e-5


def verify_box(
    model: gp.Model,
    outputs: tuple[gp.Var, ...],
    lb,
    ub,
    time_limit: float,
    tol: float,
    inputs: tuple[gp.Var, ...] | None = None,
    confirm=None,
) -> Verdict:
    """Prove every Box Face or return a Witness.

    Verified means every output coordinate stays inside the Target Box over
    the whole Similarity Region, proven with dual bounds only. An incumbent
    past a Box Face becomes a witness candidate. With a confirm callback, the
    candidate counts only if confirm accepts it; a rejected candidate means
    the relaxation is too loose to prove the face, which fails safe to
    timeout.
    """
    start = time.time()
    lb = [float(v) for v in lb]
    ub = [float(v) for v in ub]
    worst = -math.inf
    solves = 0
    stopped = 0
    capped = False
    witness_inputs = None

    for j in range(len(outputs)):
        for sense, rhs in ((GRB.MAXIMIZE, ub[j]), (GRB.MINIMIZE, lb[j])):
            remaining = time_limit - (time.time() - start)
            if remaining <= 0.0:
                capped = True
                break
            model.setObjective(outputs[j], sense)
            model.Params.TimeLimit = min(FACE_CAP_S, remaining)
            # Two-sided stops: prove the face as soon as the dual bound
            # crosses the wall; leave a small window for a real witness.
            if sense == GRB.MAXIMIZE:
                model.Params.BestBdStop = rhs + tol
                model.Params.BestObjStop = rhs + tol + WITNESS_WINDOW
            else:
                model.Params.BestBdStop = rhs - tol
                model.Params.BestObjStop = rhs - tol - WITNESS_WINDOW
            model.optimize()
            solves += 1
            status = model.Status
            if status in (GRB.INF_OR_UNBD, GRB.UNBOUNDED, GRB.INFEASIBLE):
                # Presolve numerics can fake these on valid models. The
                # encoding is a verified superset of the true network, so a
                # second opinion without presolve is required. Reset first:
                # re-optimizing on polluted solver state can itself return a
                # wrong answer.
                model.reset()
                model.Params.Presolve = 0
                model.optimize()
                model.Params.Presolve = -1
                status = model.Status
                if status in (GRB.INF_OR_UNBD, GRB.UNBOUNDED, GRB.INFEASIBLE):
                    # Genuine infeasibility: the encoding is broken or the
                    # region is empty. Fail safe to not verified.
                    return Verdict(
                        verified=False,
                        worst_margin=math.inf,
                        solves_run=solves,
                        status="error",
                    )
            if status not in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT):
                return Verdict(
                    verified=False,
                    worst_margin=math.inf,
                    solves_run=solves,
                    status="error",
                )

            bound = float(model.ObjBound)
            margin_bound = bound - rhs if sense == GRB.MAXIMIZE else rhs - bound
            has_incumbent = model.SolCount > 0
            margin_inc = None
            if has_incumbent:
                incumbent = float(model.ObjVal)
                margin_inc = incumbent - rhs if sense == GRB.MAXIMIZE else rhs - incumbent

            if margin_bound <= tol:
                stopped += 1
                worst = max(worst, margin_bound)
            elif margin_inc is not None and margin_inc > tol:
                # The relaxation itself pokes past the Box Face.
                worst = max(worst, margin_inc)
                if inputs is not None:
                    candidate = tuple(float(v.X) for v in inputs)
                    if confirm is None or confirm(candidate):
                        witness_inputs = candidate
                break
            else:
                worst = max(worst, margin_bound)
            if worst > tol:
                break
            if time.time() - start > time_limit:
                capped = True
                break
        if witness_inputs is not None or worst > tol or capped:
            break

    if witness_inputs is not None:
        return Verdict(
            verified=False,
            worst_margin=worst,
            solves_run=solves,
            status="witness",
            witness_inputs=witness_inputs,
        )
    if capped:
        return Verdict(
            verified=False,
            worst_margin=worst,
            solves_run=solves,
            status="timeout",
        )
    return Verdict(
        verified=worst <= tol,
        worst_margin=worst,
        solves_run=solves,
        status="verified" if worst <= tol else "timeout",
    )


def encode_network(
    net: nn.Sequential,
    xp: tuple[gp.Var, ...],
    model: gp.Model,
) -> NetworkEncoding:
    """Encode the Encoder Network over the region input variables."""
    model.Params.MIPGap = BOUND_GAP
    model.Params.MIPGapAbs = BOUND_GAP
    sensitivity = _output_sensitivity(net)
    cur = _encode_sequence(net, tuple(xp), model, sensitivity, counter=[0])
    return NetworkEncoding(outputs=tuple(cur))


# ---------------------------------------------------------------------------
# GELU math (tanh approximation)
# ---------------------------------------------------------------------------


def _gelu(x: float) -> float:
    t = _GELU_C1 * (x + _GELU_C2 * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(t))


def _gelu_d(x: float) -> float:
    t = _GELU_C1 * (x + _GELU_C2 * x * x * x)
    th = math.tanh(t)
    sech2 = 1.0 - th * th
    dt = _GELU_C1 * (1.0 + 3.0 * _GELU_C2 * x * x)
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * dt


def _gelu_d2(x: float) -> float:
    t = _GELU_C1 * (x + _GELU_C2 * x * x * x)
    th = math.tanh(t)
    sech2 = 1.0 - th * th
    dt = _GELU_C1 * (1.0 + 3.0 * _GELU_C2 * x * x)
    d2t = 6.0 * _GELU_C1 * _GELU_C2 * x
    return sech2 * dt + 0.5 * x * (sech2 * d2t - 2.0 * th * sech2 * dt * dt)


def _bisect(f, a: float, b: float, iters: int = 200) -> float:
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        raise ValueError("no sign change in bracket")
    for _ in range(iters):
        m = 0.5 * (a + b)
        fm = f(m)
        if fm == 0.0 or b - a < 1e-15:
            return m
        if fa * fm < 0.0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


def _gelu_image(l: float, u: float) -> tuple[float, float]:
    """Exact min and max of gelu over [l, u]."""
    cands = [_gelu(l), _gelu(u)]
    if l <= GELU_MIN_X <= u:
        cands.append(GELU_MIN)
    return min(cands), max(cands)


def _gelu_minus_mx_range(a: float, b: float, m: float, samples: int = 257):
    """Exact min and max of gelu(x) - m*x over [a, b]."""
    xs = np.linspace(a, b, samples)
    pts = [a, b]
    for i in range(len(xs) - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        d0, d1 = _gelu_d(x0) - m, _gelu_d(x1) - m
        if d0 == 0.0:
            pts.append(x0)
        elif d0 * d1 < 0.0:
            pts.append(_bisect(lambda t: _gelu_d(t) - m, x0, x1))
    vals = [_gelu(p) - m * p for p in pts]
    return min(vals), max(vals)


def _curvature_segments(l: float, u: float):
    """Split [l, u] at the inflection points, clipped inside.

    Returns (start, end, is_convex) triples covering [l, u].
    """
    cuts = [c for c in (GELU_X1, GELU_X2) if l + 1e-12 < c < u - 1e-12]
    pts = [l] + cuts + [u]
    segs = []
    for a, b in zip(pts, pts[1:]):
        if b - a < 1e-12:
            continue
        mid = 0.5 * (a + b)
        segs.append((a, b, _gelu_d2(mid) > 0.0))
    return segs


# ---------------------------------------------------------------------------
# Piece allocation
# ---------------------------------------------------------------------------


def _allocate_pieces(segs, k_total: int):
    """Spread k_total pieces over the curvature segments of one neuron."""
    n = len(segs)
    k_total = max(k_total, n)
    weights = []
    for a, b, _ in segs:
        rho = max(abs(_gelu_d2(x)) for x in np.linspace(a, b, 65)) / 8.0
        w = (max(rho, 1e-12) * (b - a) * (b - a)) ** (1.0 / 3.0)
        weights.append(max(w, 1e-12))
    total = sum(weights)
    raw = [k_total * w / total for w in weights]
    ks = [max(1, int(math.floor(r + 0.5))) for r in raw]
    while sum(ks) > k_total:
        idx = max(range(n), key=lambda i: ks[i] if ks[i] > 1 else -1)
        if ks[idx] <= 1:
            break
        ks[idx] -= 1
    while sum(ks) < k_total:
        idx = max(range(n), key=lambda i: raw[i] - ks[i])
        ks[idx] += 1
    return ks


def _piece_budget(bounds, senses) -> list[int]:
    """Pieces per neuron for one GELU layer.

    Budget B spread by cube-root sensitivity weights, then clamped.
    """
    weights = []
    for (l, u), s in zip(bounds, senses):
        rho = max(abs(_gelu_d2(l + (u - l) * i / 32.0)) for i in range(33)) / 8.0
        weights.append(
            (max(s, 1e-12) * max(rho, 1e-12) * max(u - l, 1e-12) ** 2)
            ** (1.0 / 3.0)
        )
    total = sum(weights)
    raw = [PIECE_BUDGET * w / total for w in weights]
    ks = [max(K_MIN, int(round(r))) for r in raw]
    while sum(ks) > PIECE_BUDGET:
        idx = max(range(len(ks)), key=lambda i: ks[i])
        if ks[idx] <= K_MIN:
            break
        ks[idx] -= 1
    while sum(ks) < PIECE_BUDGET:
        idx = max(range(len(ks)), key=lambda i: raw[i] - ks[i])
        ks[idx] += 1
    return [min(K_CAP, k) for k in ks]


def _output_sensitivity(net) -> dict[int, list[float]]:
    """Per neuron L1 sensitivity to the network outputs, keyed by module id."""
    found: dict[int, list[float]] = {}

    def walk(module, s_out):
        if isinstance(module, nn.Sequential):
            cur = s_out
            for sub in reversed(list(module)):
                cur = walk(sub, cur)
            return cur
        if isinstance(module, nn.Flatten):
            return list(s_out)
        if isinstance(module, nn.Linear):
            weight = module.weight.detach().numpy()
            return [
                float(np.sum(np.abs(weight[:, i]) * np.array(s_out)))
                for i in range(weight.shape[1])
            ]
        if isinstance(module, nn.GELU):
            found[id(module)] = list(s_out)
            return list(s_out)
        if isinstance(module, nn.ReLU):
            return list(s_out)
        if isinstance(module, nn.BatchNorm1d):
            scale = (
                module.weight / torch.sqrt(module.running_var + module.eps)
            ).detach().numpy()
            return [float(scale[i]) * s for i, s in enumerate(s_out)]
        if type(module).__name__ == "ResidualBlock":
            s_path = walk(module.path, s_out)
            return [a + b for a, b in zip(s_out, s_path)]
        raise NotImplementedError(type(module).__name__)

    linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
    n_out = linears[-1].out_features if linears else 1
    walk(net, [1.0] * n_out)
    return found


# ---------------------------------------------------------------------------
# Propagated bounds (sound: dual bounds only)
# ---------------------------------------------------------------------------


def _propagated_bounds(model, names):
    """Sound per neuron bounds via dual bounds. Always solves on copies."""
    workers = max(1, min(BOUND_WORKERS, len(names)))
    copies = [model.copy() for _ in range(workers)]
    chunks = [names[i::workers] for i in range(workers)]
    try:
        if workers == 1:
            out = _solve_bounds_on(copies[0], chunks[0])
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(_solve_bounds_on, copies[i], chunks[i])
                    for i in range(workers)
                ]
                out = {}
                for f in futs:
                    out.update(f.result())
    finally:
        for c in copies:
            c.dispose()
    return [out[n] for n in names]


def _solve_bounds_on(src, names):
    out = {}
    for name in names:
        v = src.getVarByName(name)
        res = []
        for sense in (GRB.MINIMIZE, GRB.MAXIMIZE):
            src.setObjective(v, sense)
            src.Params.TimeLimit = BOUND_CAP_S
            src.optimize()
            status = src.Status
            if status in (GRB.INF_OR_UNBD, GRB.UNBOUNDED, GRB.INFEASIBLE):
                src.reset()
                src.Params.Presolve = 0
                src.optimize()
                src.Params.Presolve = -1
                status = src.Status
            bound = float(src.ObjBound) if src.SolCount >= 0 else None
            ok = status in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.USER_OBJ_LIMIT)
            if not ok or bound is None or not math.isfinite(bound):
                bound = -GRB.INFINITY if sense == GRB.MINIMIZE else GRB.INFINITY
            res.append(bound)
        lo, hi = res
        if lo > hi:
            lo, hi = -GRB.INFINITY, GRB.INFINITY
        out[name] = (lo, hi)
    return out


# ---------------------------------------------------------------------------
# GELU encoding
# ---------------------------------------------------------------------------


def _tangent_points(p0: float, p1: float, n: int):
    if n <= 1:
        return [0.5 * (p0 + p1)]
    return [p0 + (p1 - p0) * (i + 1) / (n + 1) for i in range(n)]


def _encode_gelu(model, x, l, u, k_total, tag):
    if not (math.isfinite(l) and math.isfinite(u)):
        raise RuntimeError(f"{tag}: GELU neuron without tightened bounds")
    if u - l < 1e-12:
        g = _gelu(0.5 * (l + u))
        return model.addVar(lb=g, ub=g, name=f"{tag}_z")

    z_lo, z_hi = _gelu_image(l, u)
    z = model.addVar(lb=z_lo, ub=z_hi, name=f"{tag}_z")

    segs = _curvature_segments(l, u)
    ks = _allocate_pieces(segs, k_total)
    pieces = []
    for (a, b, convex), k in zip(segs, ks):
        pts = np.linspace(a, b, k + 1)
        for p0, p1 in zip(pts, pts[1:]):
            pieces.append((float(p0), float(p1), convex))

    s = [model.addVar(vtype=GRB.BINARY, name=f"{tag}_s{k}") for k in range(len(pieces))]
    model.addLConstr(gp.quicksum(s) == 1.0, name=f"{tag}_sum1")

    for k, (p0, p1, convex) in enumerate(pieces):
        chord_m = (_gelu(p1) - _gelu(p0)) / (p1 - p0)
        chord_c = _gelu(p0) - chord_m * p0
        model.addLConstr(x >= p0 - (p0 - l) * (1 - s[k]), name=f"{tag}_p{k}lo")
        model.addLConstr(x <= p1 + (u - p1) * (1 - s[k]), name=f"{tag}_p{k}hi")

        tangents = [
            (_gelu_d(t), _gelu(t) - _gelu_d(t) * t)
            for t in _tangent_points(p0, p1, TANGENT_POINTS)
        ]
        if convex:
            lower_lines = tangents
            upper_lines = [(chord_m, chord_c)]
        else:
            lower_lines = [(chord_m, chord_c)]
            upper_lines = tangents

        for j, (m, c) in enumerate(lower_lines):
            big = max(0.0, max(m * l + c, m * u + c) - z_lo)
            model.addLConstr(
                z >= m * x + c - big * (1 - s[k]), name=f"{tag}_z{k}lo{j}"
            )
        for j, (m, c) in enumerate(upper_lines):
            big = max(0.0, z_hi - min(m * l + c, m * u + c))
            model.addLConstr(
                z <= m * x + c + big * (1 - s[k]), name=f"{tag}_z{k}hi{j}"
            )

    if HULL_SLOPES > 0:
        sec = (_gelu(u) - _gelu(l)) / (u - l)
        grid = np.linspace(l, u, 129)
        d_lo = min(_gelu_d(x) for x in grid)
        d_hi = max(_gelu_d(x) for x in grid)
        slopes = [sec] + list(np.linspace(d_lo, d_hi, HULL_SLOPES))
        for j, m in enumerate(slopes):
            lo, hi = _gelu_minus_mx_range(l, u, m)
            model.addLConstr(z >= m * x + lo - LINE_EPS, name=f"{tag}_h{j}lo")
            model.addLConstr(z <= m * x + hi + LINE_EPS, name=f"{tag}_h{j}hi")

    return z


# ---------------------------------------------------------------------------
# Module dispatch
# ---------------------------------------------------------------------------


def _encode_module(module, inputs, model, sensitivity, counter):
    if isinstance(module, nn.Flatten):
        return list(inputs)
    if isinstance(module, nn.Linear):
        return _encode_linear(module, inputs, model, counter)
    if isinstance(module, nn.GELU):
        return _encode_gelu_module(module, inputs, model, sensitivity, counter)
    if isinstance(module, nn.ReLU):
        return _encode_relu_module(module, inputs, model, sensitivity, counter)
    if isinstance(module, nn.BatchNorm1d):
        return _encode_batchnorm(module, inputs, model, counter)
    if type(module).__name__ == "ResidualBlock":
        return _encode_residual(module, inputs, model, sensitivity, counter)
    raise NotImplementedError(
        f"network encoding for {type(module).__name__} is not implemented"
    )


def _encode_sequence(net, inputs, model, sensitivity, counter):
    cur = tuple(inputs)
    for module in net:
        cur = _encode_module(module, cur, model, sensitivity, counter)
    return cur


def _encode_relu_module(module, inputs, model, sensitivity):
    names = [v.VarName for v in inputs]
    bounds = _propagated_bounds(model, names)
    outs = []
    for v, (l, u) in zip(inputs, bounds):
        v.LB, v.UB = l, u
        if u <= 0.0:
            # Dead neuron: ReLU output is the constant 0.
            outs.append(model.addVar(lb=0.0, ub=0.0))
        elif l >= 0.0:
            # Always active: identity, no new variable needed.
            outs.append(v)
        else:
            y = model.addVar(vtype=GRB.BINARY)
            z = model.addVar(lb=0.0, ub=max(0.0, u))
            model.addLConstr(z >= v)
            model.addLConstr(z <= v - l * (1 - y))
            model.addLConstr(z <= u * y)
            outs.append(z)
    model.update()
    return outs


def _encode_linear(module: nn.Linear, inputs, model, counter):
    weight = module.weight.detach().numpy()
    bias = module.bias.detach().numpy()
    outs = []
    for i in range(weight.shape[0]):
        counter[0] += 1
        v = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"a{counter[0]}")
        model.addLConstr(
            v == gp.LinExpr(weight[i].tolist(), list(inputs)) + float(bias[i]),
            name=f"eq_a{counter[0]}",
        )
        outs.append(v)
    model.update()
    return outs


def _encode_gelu_module(module, inputs, model, sensitivity, counter):
    names = [v.VarName for v in inputs]
    bounds = _propagated_bounds(model, names)
    senses = sensitivity.get(id(module), [1.0] * len(inputs))
    ks = _piece_budget(bounds, senses)
    outs = []
    for v, (l, u), k in zip(inputs, bounds, ks):
        counter[0] += 1
        tag = f"g{counter[0]}"
        v.LB, v.UB = l, u
        outs.append(_encode_gelu(model, v, l, u, k, tag))
    model.update()
    return outs


def _encode_relu_module(module, inputs, model, sensitivity, counter):
    names = [v.VarName for v in inputs]
    bounds = _propagated_bounds(model, names)
    outs = []
    for v, (l, u) in zip(inputs, bounds):
        v.LB, v.UB = l, u
        counter[0] += 1
        if u <= 0.0:
            # Dead neuron: ReLU output is the constant 0.
            outs.append(model.addVar(lb=0.0, ub=0.0, name=f"z{counter[0]}"))
        elif l >= 0.0:
            # Always active: identity, no new variable needed.
            outs.append(v)
        else:
            y = model.addVar(vtype=GRB.BINARY, name=f"y{counter[0]}")
            z = model.addVar(lb=0.0, ub=max(0.0, u), name=f"z{counter[0]}")
            model.addLConstr(z >= v, name=f"r{counter[0]}a")
            model.addLConstr(z <= v - l * (1 - y), name=f"r{counter[0]}b")
            model.addLConstr(z <= u * y, name=f"r{counter[0]}c")
            outs.append(z)
    model.update()
    return outs


def _encode_batchnorm(module: nn.BatchNorm1d, inputs, model, counter):
    """Fold eval mode BatchNorm into one affine row per neuron."""
    scale = (
        module.weight / torch.sqrt(module.running_var + module.eps)
    ).detach().numpy()
    shift = (
        module.bias - module.running_mean * torch.tensor(scale)
    ).detach().numpy()
    outs = []
    for i, v in enumerate(inputs):
        counter[0] += 1
        y = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"bn{counter[0]}")
        model.addLConstr(
            y == float(scale[i]) * v + float(shift[i]),
            name=f"eq_bn{counter[0]}",
        )
        outs.append(y)
    model.update()
    return outs


def _encode_residual(module, inputs, model, sensitivity, counter):
    """Encode a residual block: output = shortcut input + path output."""
    path_out = _encode_sequence(module.path, inputs, model, sensitivity, counter)
    outs = []
    for a, b in zip(inputs, path_out):
        counter[0] += 1
        v = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"res{counter[0]}")
        model.addLConstr(v == a + b, name=f"eq_res{counter[0]}")
        outs.append(v)
    model.update()
    return outs
