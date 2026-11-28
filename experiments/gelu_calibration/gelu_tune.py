"""GELU encoding calibration harness.

Sweeps the coefficients of the curvature aware GELU relaxation and measures
verification margin, wall time, and model size per spec. Results are JSON
lines, one record per (spec, config) pair.

Soundness rules baked in:
- Propagated neuron bounds come from ObjBound only, never ObjVal. ObjVal can
  violate the true range by the MIP gap and would cut real behaviours out of
  the encoding.
- A bound solve that fails or finds no dual bound leaves the neuron untightened.
- Every hull cut is relaxed by LINE_EPS so float rounding cannot make a cut
  cut off a real point.

Usage:
  python gelu_tune.py --selftest
  python gelu_tune.py --configs par8_h16 --specs test_cases/task1/task1_14.toml --total-cap 30
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace, field

import gurobipy as gp
import numpy as np
import torch
from gurobipy import GRB
from torch import nn

from project_code.networks import get_network
from project_code.utils.task_parsing import parse_testcase
from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.encoder import encode_region

TOL = 1e-6
LINE_EPS = 1e-9
C1 = math.sqrt(2.0 / math.pi)
C2 = 0.044715


# ---------------------------------------------------------------------------
# GELU (tanh approximation, matching nn.GELU(approximate="tanh"))
# ---------------------------------------------------------------------------

def gelu(x):
    t = C1 * (x + C2 * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(t))


def gelu_d(x):
    t = C1 * (x + C2 * x * x * x)
    th = math.tanh(t)
    sech2 = 1.0 - th * th
    dt = C1 * (1.0 + 3.0 * C2 * x * x)
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * dt


def gelu_d2(x):
    t = C1 * (x + C2 * x * x * x)
    th = math.tanh(t)
    sech2 = 1.0 - th * th
    dt = C1 * (1.0 + 3.0 * C2 * x * x)
    d2t = 6.0 * C1 * C2 * x
    # g' = 0.5*(1+th) + 0.5*x*sech2*dt
    # g'' = sech2*dt + 0.5*x*(sech2*d2t - 2*th*sech2*dt^2)
    return sech2 * dt + 0.5 * x * (sech2 * d2t - 2.0 * th * sech2 * dt * dt)


def _bisect(f, a, b, iters=200):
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


def _root_gelu_d2(x0):
    # X1 near -1.42, X2 near +1.42; bracket away from 0.
    span = 0.5
    return _bisect(gelu_d2, x0 - span, x0 + span)


X1 = _root_gelu_d2(-1.4)
X2 = _root_gelu_d2(1.4)
GELU_MIN_X = _bisect(gelu_d, -1.0, -0.5)
GELU_MIN = gelu(GELU_MIN_X)


def image_bounds(l, u):
    """Exact min and max of gelu over [l, u]."""
    cands = [gelu(l), gelu(u)]
    if l <= GELU_MIN_X <= u:
        cands.append(GELU_MIN)
    return min(cands), max(cands)


def minmax_g_minus_mx(a, b, m, samples=257):
    """Exact min and max of gelu(x) - m*x over [a, b].

    Finds all roots of gelu_d(x) = m by grid sign changes plus bisection, then
    compares them with the endpoints.
    """
    def h(x):
        return gelu(x) - m * x

    xs = np.linspace(a, b, samples)
    pts = [a, b]
    for i in range(len(xs) - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        d0, d1 = gelu_d(x0) - m, gelu_d(x1) - m
        if d0 == 0.0:
            pts.append(x0)
        elif d0 * d1 < 0.0:
            pts.append(_bisect(lambda t: gelu_d(t) - m, x0, x1))
    vals = [h(p) for p in pts]
    return min(vals), max(vals)


def curvature_segments(l, u):
    """Split [l, u] at the inflection points, clipped inside."""
    cuts = [c for c in (X1, X2) if l + 1e-12 < c < u - 1e-12]
    pts = [l] + cuts + [u]
    segs = []
    for a, b in zip(pts, pts[1:]):
        if b - a < 1e-12:
            continue
        mid = 0.5 * (a + b)
        kind = "convex" if gelu_d2(mid) > 0.0 else "concave"
        segs.append((a, b, kind))
    return segs


# ---------------------------------------------------------------------------
# Piece allocation
# ---------------------------------------------------------------------------

@dataclass
class Cfg:
    name: str
    hull: int = 16
    tangents: int = 1
    bound: str = "mip"
    bound_cap: float = 5.0
    face_cap: float = 10.0
    alloc: str = "optimal"
    verify: str = "faces"
    alloc_neurons: str = "bucket"
    k_buckets: tuple = field(
        default=((0.5, 1), (1.5, 2), (3.0, 4), (1e9, 8))
    )
    k_min: int = 1
    k_cap: int = 8
    budget: int = 0
    workers: int = 1
    sens_mode: str = "l1"


def _cfg(name, **kw):
    return Cfg(name=name, **kw)


def choose_k(width, cfg):
    for threshold, k in cfg.k_buckets:
        if width < threshold:
            return min(k, cfg.k_cap)
    return cfg.k_cap


def allocate(segs, k_total, mode):
    """Spread k_total pieces over the curvature segments."""
    n = len(segs)
    k_total = max(k_total, n)
    weights = []
    for a, b, _ in segs:
        w = b - a
        if mode == "optimal":
            rho = max(abs(gelu_d2(x)) for x in np.linspace(a, b, 65)) / 8.0
            w = (max(rho, 1e-12) * w * w) ** (1.0 / 3.0)
        elif mode == "uniform":
            w = 1.0
        elif mode != "width":
            raise ValueError(mode)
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


def allocate_neurons(bounds, senses, cfg):
    """Pieces per neuron for one GELU layer."""
    if cfg.alloc_neurons == "budget" and cfg.budget > 0:
        weights = []
        for (l, u), s in zip(bounds, senses):
            rho = max(abs(gelu_d2(l + (u - l) * i / 32.0)) for i in range(33)) / 8.0
            weights.append(
                (max(s, 1e-12) * max(rho, 1e-12) * max(u - l, 1e-12) ** 2)
                ** (1.0 / 3.0)
            )
        total = sum(weights)
        raw = [cfg.budget * w / total for w in weights]
        ks = [max(cfg.k_min, int(round(r))) for r in raw]
        while sum(ks) > cfg.budget:
            idx = max(range(len(ks)), key=lambda i: ks[i])
            if ks[idx] <= cfg.k_min:
                break
            ks[idx] -= 1
        while sum(ks) < cfg.budget:
            idx = max(range(len(ks)), key=lambda i: raw[i] - ks[i])
            ks[idx] += 1
        return [min(cfg.k_cap, k) for k in ks]
    base = [choose_k(u - l, cfg) for l, u in bounds]
    if cfg.alloc_neurons == "bucket":
        ks = base
    elif cfg.alloc_neurons == "sens":
        mean = sum(senses) / max(len(senses), 1)
        ks = []
        for b, s in zip(base, senses):
            factor = (max(s, 1e-12) / max(mean, 1e-12)) ** (1.0 / 3.0)
            ks.append(int(round(b * factor)))
    else:
        raise ValueError(cfg.alloc_neurons)
    ks = [min(cfg.k_cap, max(cfg.k_min, k)) for k in ks]
    if cfg.budget > 0 and sum(ks) > cfg.budget:
        excess = sum(ks) - cfg.budget
        order = sorted(range(len(ks)), key=lambda i: -ks[i])
        while excess > 0:
            moved = False
            for i in order:
                if ks[i] > cfg.k_min and excess > 0:
                    ks[i] -= 1
                    excess -= 1
                    moved = True
            if not moved:
                break
    return ks


def build_pieces(segs, ks):
    pieces = []
    for (a, b, kind), k in zip(segs, ks):
        pts = np.linspace(a, b, k + 1)
        for p0, p1 in zip(pts, pts[1:]):
            pieces.append((float(p0), float(p1), kind))
    return pieces


def tangent_points(p0, p1, n):
    if n <= 1:
        return [0.5 * (p0 + p1)]
    return [p0 + (p1 - p0) * (i + 1) / (n + 1) for i in range(n)]


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_gelu(model, x, l, u, cfg, tag, stats, k_total=None):
    if not (math.isfinite(l) and math.isfinite(u)):
        raise RuntimeError(f"{tag}: untightened pre-activation bounds")
    if u - l < 1e-12:
        g = gelu(0.5 * (l + u))
        return model.addVar(lb=g, ub=g, name=f"{tag}_z")

    z_lo, z_hi = image_bounds(l, u)
    z = model.addVar(lb=z_lo, ub=z_hi, name=f"{tag}_z")

    segs = curvature_segments(l, u)
    k_total = choose_k(u - l, cfg) if k_total is None else k_total
    ks = allocate(segs, k_total, cfg.alloc)
    pieces = build_pieces(segs, ks)
    stats["pieces"] += len(pieces)
    stats["gelu_bins"] += len(pieces)

    s = [model.addVar(vtype=GRB.BINARY, name=f"{tag}_s{k}") for k in range(len(pieces))]
    model.addLConstr(gp.quicksum(s) == 1.0, name=f"{tag}_sum1")

    for k, (p0, p1, kind) in enumerate(pieces):
        chord_m = (gelu(p1) - gelu(p0)) / (p1 - p0)
        chord_c = gelu(p0) - chord_m * p0
        model.addLConstr(x >= p0 - (p0 - l) * (1 - s[k]), name=f"{tag}_p{k}lo")
        model.addLConstr(x <= p1 + (u - p1) * (1 - s[k]), name=f"{tag}_p{k}hi")

        if kind == "convex":
            lower_lines = [
                (gelu_d(t), gelu(t) - gelu_d(t) * t)
                for t in tangent_points(p0, p1, cfg.tangents)
            ]
            upper_lines = [(chord_m, chord_c)]
        else:
            lower_lines = [(chord_m, chord_c)]
            upper_lines = [
                (gelu_d(t), gelu(t) - gelu_d(t) * t)
                for t in tangent_points(p0, p1, cfg.tangents)
            ]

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

    if cfg.hull > 0:
        sec = (gelu(u) - gelu(l)) / (u - l)
        grid = np.linspace(l, u, 129)
        d_lo = min(gelu_d(x) for x in grid)
        d_hi = max(gelu_d(x) for x in grid)
        slopes = [sec] + list(np.linspace(d_lo, d_hi, cfg.hull))
        for j, m in enumerate(slopes):
            lo, hi = minmax_g_minus_mx(l, u, m)
            model.addLConstr(z >= m * x + lo - LINE_EPS, name=f"{tag}_h{j}lo")
            model.addLConstr(z <= m * x + hi + LINE_EPS, name=f"{tag}_h{j}hi")
        stats["hull_rows"] += 2 * len(slopes)

    return z


def get_bounds(model, names, cfg, stats=None):
    """Sound per neuron bounds via ObjBound only. Always solves on copies."""
    workers = max(1, min(cfg.workers, len(names)))
    copies = [model.copy() for _ in range(workers)]
    chunks = [names[i::workers] for i in range(workers)]
    try:
        if workers == 1:
            out, solves, caps = _solve_bounds_on(copies[0], chunks[0], cfg)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(_solve_bounds_on, copies[i], chunks[i], cfg)
                    for i in range(workers)
                ]
                out, solves, caps = {}, 0, 0
                for f in futs:
                    part, s, c = f.result()
                    out.update(part)
                    solves += s
                    caps += c
    finally:
        for c in copies:
            c.dispose()
    if stats is not None:
        stats["bound_solves"] += solves
        stats["bound_caps"] += caps
    return [out[n] for n in names]


def _solve_bounds_on(src, names, cfg):
    out = {}
    solves = 0
    caps = 0
    for name in names:
        v = src.getVarByName(name)
        res = []
        for sense in (GRB.MINIMIZE, GRB.MAXIMIZE):
            src.setObjective(v, sense)
            src.Params.TimeLimit = cfg.bound_cap
            src.optimize()
            solves += 1
            status = src.Status
            if status in (GRB.INF_OR_UNBD, GRB.UNBOUNDED, GRB.INFEASIBLE):
                src.Params.Presolve = 0
                src.optimize()
                src.Params.Presolve = -1
                status = src.Status
                solves += 1
            # ObjBound is the valid dual bound in the objective direction.
            # ObjVal may sit outside the true range by the gap, so never use it.
            bound = float(src.ObjBound) if src.SolCount >= 0 else None
            ok = status in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.USER_OBJ_LIMIT)
            if not ok or bound is None or not math.isfinite(bound):
                # No valid bound: leave that side untightened.
                bound = -GRB.INFINITY if sense == GRB.MINIMIZE else GRB.INFINITY
                caps += 1
            res.append(bound)
        lo, hi = res
        if lo > hi:
            # Degenerate dual bounds; do not tighten at all.
            lo, hi = -GRB.INFINITY, GRB.INFINITY
            caps += 1
        out[name] = (lo, hi)
    return out, solves, caps


def compute_sensitivity(net, n_out=50, mode="l1"):
    """Per neuron sensitivity to the network outputs, keyed by module id."""
    found = {}

    def walk(module, s_out):
        if isinstance(module, nn.Sequential):
            cur = s_out
            for sub in reversed(list(module)):
                cur = walk(sub, cur)
            return cur
        if isinstance(module, nn.Flatten):
            return list(s_out)
        if isinstance(module, nn.Linear):
            W = module.weight.detach().numpy()
            if mode == "max":
                return [
                    float(np.max(np.abs(W[:, i]) * np.array(s_out)))
                    for i in range(W.shape[1])
                ]
            return [
                float(np.sum(np.abs(W[:, i]) * np.array(s_out)))
                for i in range(W.shape[1])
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

    walk(net, [1.0] * n_out)
    return found


def encode_network(net, model, xp, cfg, stats, sens_map=None):
    counter = [0]
    sens_map = sens_map or {}

    def run(module, inputs):
        if isinstance(module, nn.Flatten):
            return list(inputs)
        if isinstance(module, nn.Linear):
            W = module.weight.detach().numpy()
            b = module.bias.detach().numpy()
            outs = []
            for i in range(W.shape[0]):
                counter[0] += 1
                name = f"a{counter[0]}"
                v = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=name)
                model.addLConstr(
                    v == gp.LinExpr(W[i].tolist(), inputs) + float(b[i]),
                    name=f"eq_{name}",
                )
                outs.append(v)
            model.update()
            return outs
        if isinstance(module, nn.ReLU):
            bounds = get_bounds(model, [v.VarName for v in inputs], cfg, stats)
            outs = []
            for v, (l, u) in zip(inputs, bounds):
                v.LB, v.UB = l, u
                counter[0] += 1
                if u <= 0.0:
                    outs.append(model.addVar(lb=0.0, ub=0.0, name=f"z{counter[0]}"))
                elif l >= 0.0:
                    outs.append(v)
                else:
                    stats["relu_bins"] += 1
                    y = model.addVar(vtype=GRB.BINARY, name=f"y{counter[0]}")
                    z = model.addVar(lb=0.0, ub=max(0.0, u), name=f"z{counter[0]}")
                    model.addLConstr(z >= v, name=f"r{counter[0]}a")
                    model.addLConstr(z <= v - l * (1 - y), name=f"r{counter[0]}b")
                    model.addLConstr(z <= u * y, name=f"r{counter[0]}c")
                    outs.append(z)
            model.update()
            return outs
        if isinstance(module, nn.GELU):
            bounds = get_bounds(model, [v.VarName for v in inputs], cfg, stats)
            senses = sens_map.get(id(module), [1.0] * len(inputs))
            ks = allocate_neurons(bounds, senses, cfg)
            outs = []
            for v, (l, u), k in zip(inputs, bounds, ks):
                v.LB, v.UB = l, u
                counter[0] += 1
                outs.append(
                    encode_gelu(model, v, l, u, cfg, f"g{counter[0]}", stats, k_total=k)
                )
            model.update()
            return outs
        if isinstance(module, nn.BatchNorm1d):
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
        if isinstance(module, nn.Sequential):
            xs = list(inputs)
            for sub in module:
                xs = run(sub, xs)
            return xs
        if type(module).__name__ == "ResidualBlock":
            path_out = run(module.path, inputs)
            outs = []
            for a, b in zip(inputs, path_out):
                counter[0] += 1
                v = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"res{counter[0]}")
                model.addLConstr(v == a + b, name=f"eq_res{counter[0]}")
                outs.append(v)
            model.update()
            return outs
        raise NotImplementedError(type(module).__name__)

    cur = list(xp)
    for module in net:
        cur = run(module, cur)
    return cur


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def build(spec, cfg):
    """Shared model build for the face loop and the point audit."""
    net = get_network(
        spec.network.descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,
        weight_path=spec.network.weight_path,
        device="cpu",
    )
    region = compile_region(
        spec.general_info.formula,
        spec.input.input,
        spec.input.continuous_features,
        spec.input.categorical_features,
    )
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model("tune", env=env)
    enc = encode_region(region, model)
    model.update()
    # Tight gaps for both the bound solves and the face solves.
    model.Params.MIPGap = 1e-9
    model.Params.MIPGapAbs = 1e-9
    stats = {
        "pieces": 0,
        "gelu_bins": 0,
        "hull_rows": 0,
        "relu_bins": 0,
        "bound_solves": 0,
        "bound_caps": 0,
    }
    sens_map = compute_sensitivity(net, n_out=50, mode=cfg.sens_mode)
    out = encode_network(net, model, enc.xp, cfg, stats, sens_map)
    return model, enc, out, net, stats, env


def forward_names(net, x):
    """True network values keyed by the encoder variable names."""
    values = {}
    counter = [0]

    def run(module, inputs):
        if isinstance(module, nn.Flatten):
            return list(inputs)
        if isinstance(module, nn.Linear):
            W = module.weight.detach().numpy()
            b = module.bias.detach().numpy()
            outs = []
            for i in range(W.shape[0]):
                counter[0] += 1
                v = float(np.dot(W[i], np.array(inputs)) + float(b[i]))
                values[f"a{counter[0]}"] = v
                outs.append(v)
            return outs
        if isinstance(module, nn.ReLU):
            outs = [max(0.0, v) for v in inputs]
            for i, o in enumerate(outs):
                counter[0] += 1
                if not (-1e9 < inputs[i] <= 0.0) and not inputs[i] >= 0.0:
                    pass
                values[f"z{counter[0]}"] = o
            # Only unstable neurons get a z var in the encoder; keep both.
            return outs
        if isinstance(module, nn.GELU):
            outs = [float(gelu(v)) for v in inputs]
            for i, o in enumerate(outs):
                counter[0] += 1
                values[f"g{counter[0]}_z"] = o
            return outs
        if isinstance(module, nn.BatchNorm1d):
            scale = (
                module.weight / torch.sqrt(module.running_var + module.eps)
            ).detach().numpy()
            shift = (
                module.bias - module.running_mean * torch.tensor(scale)
            ).detach().numpy()
            outs = []
            for i, v in enumerate(inputs):
                counter[0] += 1
                o = float(scale[i]) * v + float(shift[i])
                values[f"bn{counter[0]}"] = o
                outs.append(o)
            return outs
        if isinstance(module, nn.Sequential):
            xs = list(inputs)
            for sub in module:
                xs = run(sub, xs)
            return xs
        if type(module).__name__ == "ResidualBlock":
            path_out = run(module.path, inputs)
            outs = []
            for a, b in zip(inputs, path_out):
                counter[0] += 1
                o = a + b
                values[f"res{counter[0]}"] = o
                outs.append(o)
            return outs
        raise NotImplementedError(type(module).__name__)

    out = run(net, list(x))
    return values, out


def point_audit(spec, cfg, n_samples=20):
    """Fix model vars to true network values on sampled inputs.

    The encoding is a valid relaxation only if every true point is feasible.
    Reports the IIS of the first infeasible point.
    """
    model, enc, out, net, stats, env = build(spec, cfg)
    rng = np.random.default_rng(0)
    base = np.array(spec.input.input, dtype=float)
    x_lo = np.full(len(base), -np.inf)
    x_hi = np.full(len(base), np.inf)
    for cl in region_clauses(spec):
        x_lo[cl.index] = cl.lb
        x_hi[cl.index] = cl.ub
    for i in range(len(base)):
        if not math.isfinite(x_lo[i]):
            x_lo[i], x_hi[i] = base[i], base[i]

    fixed = []
    for t in range(n_samples):
        x = base.copy()
        for i in range(len(base)):
            if x_hi[i] > x_lo[i]:
                x[i] = rng.uniform(x_lo[i], x_hi[i])
        vals, out_true = forward_names(net, x)
        # Fix every model variable that forward_names named.
        bad = []
        for name, val in vals.items():
            v = model.getVarByName(name)
            if v is None:
                continue
            v.LB = val
            v.UB = val
        # Fix the region input vars too.
        for v, xi in zip(enc.xp, x):
            v.LB = float(xi)
            v.UB = float(xi)
        model.update()
        model.setObjective(0.0, GRB.MINIMIZE)
        model.Params.TimeLimit = 30.0
        model.optimize()
        if model.Status == GRB.INFEASIBLE:
            model.computeIIS()
            rows = [
                (c.ConstrName, c.Sense, float(c.RHS))
                for c in model.getConstrs()
                if c.IISConstr
            ]
            vs = [
                (v.VarName, float(v.LB), float(v.UB))
                for v in model.getVars()
                if v.IISLB or v.IISUB
            ]
            print(json.dumps({
                "audit": "infeasible", "sample": t,
                "iis_rows": rows, "iis_vars": vs,
            }), flush=True)
            env.dispose()
            return False
        fixed.append(t)
        # Unfix for the next sample.
        for name, val in vals.items():
            v = model.getVarByName(name)
            if v is not None:
                v.LB = -GRB.INFINITY
                v.UB = GRB.INFINITY
        for v in enc.xp:
            v.LB = -GRB.INFINITY
            v.UB = GRB.INFINITY
        model.update()
    print(json.dumps({"audit": "all_feasible", "samples": len(fixed)}), flush=True)
    env.dispose()
    return True


def region_clauses(spec):
    return compile_region(
        spec.general_info.formula,
        spec.input.input,
        spec.input.continuous_features,
        spec.input.categorical_features,
    ).bound_clauses


def evaluate(path, cfg, args):
    t0 = time.time()
    spec = parse_testcase(path)
    model, enc, out, net, stats, env = build(spec, cfg)
    t_build = time.time() - t0

    tgt = spec.input.target
    lb, ub = tgt[:50], tgt[50:]
    total_cap = args.total_cap if args.total_cap is not None else float(spec.general_info.time)
    total_cap *= args.time_scale
    worst = -float("inf")
    solved = 0
    capped = False
    stopped = 0
    first_witness = None
    for j in range(50):
        for sense, rhs in ((GRB.MAXIMIZE, float(ub[j])), (GRB.MINIMIZE, float(lb[j]))):
            model.setObjective(out[j], sense)
            model.Params.TimeLimit = cfg.face_cap
            if cfg.verify == "stops":
                if sense == GRB.MAXIMIZE:
                    model.Params.BestBdStop = rhs + TOL
                    model.Params.BestObjStop = rhs + TOL + 1e-5
                else:
                    model.Params.BestBdStop = rhs - TOL
                    model.Params.BestObjStop = rhs - TOL - 1e-5
            else:
                model.Params.BestBdStop = GRB.INFINITY
                model.Params.BestObjStop = -GRB.INFINITY
            model.optimize()
            solved += 1
            status = model.Status
            if status in (GRB.INF_OR_UNBD, GRB.UNBOUNDED, GRB.INFEASIBLE):
                # Presolve numerics can fake these on valid models. The point
                # audit proves the relaxation holds true network points, so a
                # second opinion without presolve is required before trusting
                # the answer.
                model.Params.Presolve = 0
                model.optimize()
                model.Params.Presolve = -1
                status = model.Status
                if status in (GRB.INF_OR_UNBD, GRB.UNBOUNDED, GRB.INFEASIBLE):
                    raise RuntimeError(f"status {status} after presolve retry")
            if status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT):
                bound = float(model.ObjBound)
                inc = float(model.ObjVal) if model.SolCount > 0 else None
            else:
                if args.debug:
                    debug_failure(model, out[j], cfg, j, rhs, stats)
                raise RuntimeError(f"status {status}")
            margin_bound = bound - rhs if sense == GRB.MAXIMIZE else rhs - bound
            margin_inc = None
            if inc is not None:
                margin_inc = inc - rhs if sense == GRB.MAXIMIZE else rhs - inc
            if margin_bound <= TOL:
                stopped += 1
                worst = max(worst, margin_bound)
            elif margin_inc is not None and margin_inc > TOL:
                worst = max(worst, margin_inc)
                if first_witness is None:
                    first_witness = [
                        j,
                        "max" if sense == GRB.MAXIMIZE else "min",
                        margin_inc,
                    ]
            else:
                worst = max(worst, margin_bound)
            if worst > TOL:
                break
            if time.time() - t0 > total_cap:
                capped = True
                break
        if worst > TOL or capped:
            break
    verified = worst <= TOL and not capped
    if verified:
        verdict = "verified"
    elif first_witness is not None:
        verdict = "witness"
    else:
        verdict = "timeout"
    ref = spec.general_info.verified
    rec = {
        "spec": path.split("/")[-1],
        "desc": spec.network.descriptor,
        "config": cfg.name,
        "ref": ref,
        "verified": verified,
        "verdict": verdict,
        "match": (verified == ref) if ref is not None else None,
        "worst": worst,
        "witness": first_witness,
        "solves": solved,
        "stopped": stopped,
        "capped": capped,
        "time": time.time() - t0,
        "build": t_build,
        "bins": model.NumBinVars,
        "vars": model.NumVars,
        "rows": model.NumConstrs,
        "pieces": stats["pieces"],
        "gelu_bins": stats["gelu_bins"],
        "hull_rows": stats["hull_rows"],
        "relu_bins": stats["relu_bins"],
        "bound_solves": stats["bound_solves"],
        "bound_caps": stats["bound_caps"],
    }
    env.dispose()
    return rec


def debug_failure(model, obj, cfg, j, rhs, stats):
    """Diagnostics for an unexpected solver status. Kept for calibration."""
    dump = f"/private/var/folders/gs/p9fl4f1s1yqfl8801x50nhjc0000gn/T/opencode/bad_{cfg.name}_{j}.lp"
    print(json.dumps({
        "bad_face": j, "obj_var": obj.VarName, "rhs": rhs,
        "bins": model.NumBinVars, "pieces": stats["pieces"],
    }), flush=True)
    model.write(dump)
    cp = model.copy()
    cp.Params.OutputFlag = 0
    cp.Params.DualReductions = 0
    cp.optimize()
    print(json.dumps({
        "copy_status": int(cp.Status),
        "copy_obj": float(cp.ObjVal) if cp.SolCount > 0 else None,
    }), flush=True)
    if cp.Status == GRB.INFEASIBLE:
        cp.computeIIS()
        cp.write(f"/private/var/folders/gs/p9fl4f1s1yqfl8801x50nhjc0000gn/T/opencode/bad_{cfg.name}_{j}.ilp")
        iis_rows = [
            (c.ConstrName, c.Sense, float(c.RHS))
            for c in cp.getConstrs()
            if c.IISConstr
        ]
        iis_vars = [
            (v.VarName, float(v.LB), float(v.UB))
            for v in cp.getVars()
            if v.IISLB or v.IISUB
        ]
        print(json.dumps({"iis_rows": iis_rows, "iis_vars": iis_vars}), flush=True)
        audit_iis_rows(cp, iis_rows)
    cp.dispose()


# ---------------------------------------------------------------------------
# Configs and CLI
# ---------------------------------------------------------------------------

CONFIGS = {
    "h16": _cfg("h16"),
    "par8_h16": _cfg("par8_h16", hull=16, verify="stops", workers=8),
    "par8_h32": _cfg("par8_h32", hull=32, verify="stops", workers=8),
    "par8_h16_lp": _cfg("par8_h16_lp", hull=16, verify="stops", workers=8, bound="lp"),
    "par8_h16_small": _cfg(
        "par8_h16_small", hull=16, verify="stops", workers=8,
        k_buckets=((0.5, 1), (1.5, 2), (3.0, 4), (1e9, 6)), k_cap=6,
    ),
    "par8_h16_sens": _cfg(
        "par8_h16_sens", hull=16, verify="stops", workers=8, alloc_neurons="sens"
    ),
    "par8_b100_h16": _cfg(
        "par8_b100_h16", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=100, k_cap=32,
    ),
    "par8_b150_h16": _cfg(
        "par8_b150_h16", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=150, k_cap=32,
    ),
    "par8_b250_h16": _cfg(
        "par8_b250_h16", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=250, k_cap=32,
    ),
    "par8_b400_h16": _cfg(
        "par8_b400_h16", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32,
    ),
    "par8_h8": _cfg("par8_h8", hull=8, verify="stops", workers=8),
    "par8_b100_h8": _cfg(
        "par8_b100_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=100, k_cap=32,
    ),
    "par8_b50_h8": _cfg(
        "par8_b50_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=50, k_cap=32,
    ),
    "par8_b75_h8": _cfg(
        "par8_b75_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=75, k_cap=32,
    ),    "par8_b150_h8": _cfg(
        "par8_b150_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=150, k_cap=32,
    ),
    "par8_b250_h8": _cfg(
        "par8_b250_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=250, k_cap=32,
    ),
    "par8_b400_h8": _cfg(
        "par8_b400_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32,
    ),
    "par8_b400_h0": _cfg(
        "par8_b400_h0", hull=0, verify="stops", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32,
    ),
    "par8_b150_h8_lp": _cfg(
        "par8_b150_h8_lp", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=150, k_cap=32, bound="lp",
    ),
    "par8_b400_h8_lp": _cfg(
        "par8_b400_h8_lp", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32, bound="lp",
    ),
    "par8_b150_max_h8": _cfg(
        "par8_b150_max_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=150, k_cap=32, sens_mode="max",
    ),
    "par8_b400_max_h8": _cfg(
        "par8_b400_max_h8", hull=8, verify="stops", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32, sens_mode="max",
    ),
    "par8_b400_faces": _cfg(
        "par8_b400_faces", hull=16, verify="faces", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32,
    ),
    "par8_b150_max_h16": _cfg(
        "par8_b150_max_h16", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=150, k_cap=32, sens_mode="max",
    ),
    "par8_b250_max_h16": _cfg(
        "par8_b250_max_h16", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=250, k_cap=32, sens_mode="max",
    ),
    "par8_b400_max_h16": _cfg(
        "par8_b400_max_h16", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32, sens_mode="max",
    ),
    "par8_b400_h16_lp": _cfg(
        "par8_b400_h16_lp", hull=16, verify="stops", workers=8,
        alloc_neurons="budget", budget=400, k_cap=32, bound="lp",
    ),
}


def selftest():
    """Math checks. Fails loudly on any violation."""
    # Inflection points: g'' changes sign there.
    assert gelu_d2(X1 - 1e-6) < 0.0 < gelu_d2(X1 + 1e-6)
    assert gelu_d2(X2 - 1e-6) > 0.0 > gelu_d2(X2 + 1e-6)
    print(f"X1={X1!r} X2={X2!r} min_x={GELU_MIN_X!r} min={GELU_MIN!r}")

    # Derivatives against central finite differences.
    for x in np.linspace(-3, 3, 61):
        h = 1e-6
        fd1 = (gelu(x + h) - gelu(x - h)) / (2 * h)
        h2 = 1e-5
        fd2 = (gelu_d(x + h2) - gelu_d(x - h2)) / (2 * h2)
        assert abs(fd1 - gelu_d(x)) < 1e-6, (x, fd1, gelu_d(x))
        assert abs(fd2 - gelu_d2(x)) < 1e-8, (x, fd2, gelu_d2(x))

    # Tangent validity: g(x) >= tangent(x) everywhere, per curvature.
    for l, u in [(-2.0, -0.5), (-0.5, 0.5), (0.5, 2.0), (-0.9, 0.9)]:
        for p0, p1, kind in curvature_segments(l, u):
            for k in range(1, 9):
                for a, b, _ in build_pieces([(p0, p1, kind)], [k]):
                    pass
                pts = np.linspace(p0, p1, k + 1)
                for q0, q1 in zip(pts, pts[1:]):
                    chord_m = (gelu(q1) - gelu(q0)) / (q1 - q0)
                    chord_c = gelu(q0) - chord_m * q0
                    for t in tangent_points(q0, q1, 2):
                        m, c = gelu_d(t), gelu(t) - gelu_d(t) * t
                        for x in np.linspace(q0, q1, 201):
                            gx = gelu(x)
                            if kind == "convex":
                                assert m * x + c <= gx + 1e-12, (kind, q0, q1, t, x)
                                assert chord_m * x + chord_c >= gx - 1e-12, (kind, x)
                            else:
                                assert m * x + c >= gx - 1e-12, (kind, q0, q1, t, x)
                                assert chord_m * x + chord_c <= gx + 1e-12, (kind, x)

    # Hull cut intercepts vs dense sampling.
    for l, u in [(-2.0, 2.0), (-0.7, -0.4), (0.1, 3.0)]:
        sec = (gelu(u) - gelu(l)) / (u - l)
        grid = np.linspace(l, u, 129)
        slopes = [sec] + list(np.linspace(min(gelu_d(x) for x in grid),
                                          max(gelu_d(x) for x in grid), 16))
        for m in slopes:
            lo, hi = minmax_g_minus_mx(l, u, m)
            dense = np.linspace(l, u, 20001)
            vals = np.array([gelu(x) - m * x for x in dense])
            assert lo <= vals.min() + 1e-9, (l, u, m, lo, vals.min())
            assert hi >= vals.max() - 1e-9, (l, u, m, hi, vals.max())
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--configs", nargs="+", default=[])
    ap.add_argument("--specs", nargs="+", default=[])
    ap.add_argument("--total-cap", type=float, default=None)
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="scale all time budgets, e.g. 0.8 for 8 of 10 cores")
    ap.add_argument("--face-cap", type=float, default=None)
    ap.add_argument("--bound-cap", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--audit", type=int, default=0, help="point audit sample count")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if args.audit:
        for spec_path in args.specs:
            spec = parse_testcase(spec_path)
            for cname in args.configs:
                ok = point_audit(spec, CONFIGS[cname], args.audit)
                print(json.dumps({
                    "spec": spec_path, "config": cname,
                    "audit_ok": bool(ok),
                }), flush=True)
        return

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = args.out or f"experiments/gelu_calibration/results/{stamp}.jsonl"
    lines = 0
    for spec_path in args.specs:
        for cname in args.configs:
            cfg = CONFIGS[cname]
            if args.face_cap is not None:
                cfg = replace(cfg, face_cap=args.face_cap)
            if args.bound_cap is not None:
                cfg = replace(cfg, bound_cap=args.bound_cap)
            if args.workers is not None:
                cfg = replace(cfg, workers=args.workers)
            cfg = replace(
                cfg,
                face_cap=cfg.face_cap * args.time_scale,
                bound_cap=cfg.bound_cap * args.time_scale,
            )
            try:
                rec = evaluate(spec_path, cfg, args)
            except Exception as exc:
                rec = {
                    "spec": spec_path,
                    "config": cname,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            print(json.dumps(rec), flush=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            lines += 1
    print(f"# {lines} records -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
