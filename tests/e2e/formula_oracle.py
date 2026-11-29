"""Independent formula resolver and deterministic sampler for the E8 oracle.

The resolver walks the parsed formula AST directly. It never consults the
compiled region or the Gurobi model. Three evaluation modes exist:

- ``strict``: the literal specification semantics (``<`` and ``>`` are open).
- ``closed``: strict comparisons are closed, matching the region's sound
  superset for ``verified``.
- ``relaxed``: like ``closed``, but every L2 atom is replaced by the same
  polyhedral epigraph that the MILP encoder builds.

The encoded region should accept exactly the ``relaxed`` points. The
``strict`` points are a subset of the ``relaxed`` points, which is the
soundness direction of the region.
"""

from __future__ import annotations

import math
import random

from project_code.encoder.similarity_region.encoder import _l2_tangent
from project_code.encoder.similarity_region.region import SimilarityRegion
from project_code.utils.formula_parsing import (
    Abs,
    Add,
    And,
    Cmp,
    Div,
    False_,
    Float,
    Iff,
    Impl,
    Mul,
    Neg,
    NormP,
    Not,
    Or,
    Pos,
    Sub,
    True_,
    Var,
)

_TOL = 1e-6
Mode = str


def resolve_slice(name: str, n: int) -> tuple[str, tuple[int, ...]]:
    """Resolve ``x[1:3]`` style names without reusing compiler code."""
    if "[" not in name or not name.endswith("]"):
        return name, tuple(range(n))
    base, rest = name.split("[", 1)
    inner = rest[:-1]
    if ":" not in inner:
        index = int(inner)
        if index < 0:
            index += n
        return base, (index,)
    start_s, end_s = inner.split(":", 1)
    start = 0 if start_s == "" else int(start_s)
    if start_s == "-1" and end_s == "0":
        end = n
    else:
        end = n if end_s == "" else int(end_s)
    if start < 0:
        start += n
    if end < 0:
        end += n
    return base, tuple(range(start, end))


def _compare_scalar(op: str, left: float, right: float) -> bool:
    if op == "<=":
        return left <= right + _TOL
    if op == ">=":
        return left >= right - _TOL
    if op == "<":
        return left < right - _TOL
    if op == ">":
        return left > right + _TOL
    if op == "=":
        return abs(left - right) <= _TOL
    raise ValueError(f"unsupported comparison operator: {op}")


def _evaluate_expr(node: object, x: tuple[float, ...], x_orig: tuple[float, ...], mode: Mode):
    n = len(x)
    if isinstance(node, Float):
        return node.value
    if isinstance(node, Var):
        base, indices = resolve_slice(node.name, n)
        source = x if base == "x" else x_orig
        return tuple(source[i] for i in indices)
    if isinstance(node, Abs):
        value = _evaluate_expr(node.inner, x, x_orig, mode)
        if isinstance(value, tuple):
            return max(abs(v) for v in value)
        return abs(value)
    if isinstance(node, NormP):
        value = _evaluate_expr(node.inner, x, x_orig, mode)
        if not isinstance(value, tuple):
            value = (value,)
        p = float(node.p)
        return sum(abs(v) ** p for v in value) ** (1.0 / p)
    if isinstance(node, Sub):
        left = _evaluate_expr(node.left, x, x_orig, mode)
        right = _evaluate_expr(node.right, x, x_orig, mode)
        if isinstance(left, tuple) and isinstance(right, tuple):
            return tuple(a - b for a, b in zip(left, right))
        if isinstance(left, tuple):
            return tuple(a - right for a in left)
        if isinstance(right, tuple):
            return tuple(left - b for b in right)
        return left - right
    if isinstance(node, Add):
        left = _evaluate_expr(node.left, x, x_orig, mode)
        right = _evaluate_expr(node.right, x, x_orig, mode)
        if isinstance(left, tuple) and isinstance(right, tuple):
            return tuple(a + b for a, b in zip(left, right))
        if isinstance(left, tuple):
            return tuple(a + right for a in left)
        if isinstance(right, tuple):
            return tuple(left + b for b in right)
        return left + right
    if isinstance(node, Mul):
        left = _evaluate_expr(node.left, x, x_orig, mode)
        right = _evaluate_expr(node.right, x, x_orig, mode)
        if isinstance(left, tuple) and isinstance(right, tuple):
            return tuple(a * b for a, b in zip(left, right))
        if isinstance(left, tuple):
            return tuple(a * right for a in left)
        if isinstance(right, tuple):
            return tuple(left * b for b in right)
        return left * right
    if isinstance(node, Div):
        left = _evaluate_expr(node.left, x, x_orig, mode)
        right = _evaluate_expr(node.right, x, x_orig, mode)
        if isinstance(left, tuple):
            return tuple(a / right for a in left)
        return left / right
    if isinstance(node, Neg):
        value = _evaluate_expr(node.inner, x, x_orig, mode)
        if isinstance(value, tuple):
            return tuple(-v for v in value)
        return -value
    if isinstance(node, Pos):
        return _evaluate_expr(node.inner, x, x_orig, mode)
    raise TypeError(f"unsupported expression node: {type(node)}")


def _evaluate_cmp(node: Cmp, x: tuple[float, ...], x_orig: tuple[float, ...], mode: Mode) -> bool:
    op = node.op
    if mode != "strict":
        if op == "<":
            op = "<="
        elif op == ">":
            op = ">="

    if (
        mode == "relaxed"
        and op == "<="
        and isinstance(node.left, NormP)
        and float(node.left.p) == 2.0
        and isinstance(node.right, Float)
    ):
        deltas = _evaluate_expr(node.left.inner, x, x_orig, mode)
        if isinstance(deltas, tuple):
            epsilon = float(node.right.value)
            if epsilon == 0.0:
                return all(abs(d) <= _TOL for d in deltas)
            return sum(_l2_tangent(d / epsilon) for d in deltas) <= 1.0 + _TOL

    left = _evaluate_expr(node.left, x, x_orig, mode)
    right = _evaluate_expr(node.right, x, x_orig, mode)
    if isinstance(left, tuple) and isinstance(right, tuple):
        if op != "=":
            raise ValueError(f"unsupported tuple comparison: {op}")
        return all(_compare_scalar("=", a, b) for a, b in zip(left, right))
    if isinstance(left, tuple):
        return all(_compare_scalar(op, a, right) for a in left)
    if isinstance(right, tuple):
        return all(_compare_scalar(op, left, b) for b in right)
    return _compare_scalar(op, left, right)


def evaluate(node: object, x: tuple[float, ...], x_orig: tuple[float, ...], mode: Mode) -> bool:
    """Evaluate a parsed DL2 formula at a concrete input point."""
    if isinstance(node, True_):
        return True
    if isinstance(node, False_):
        return False
    if isinstance(node, Cmp):
        return _evaluate_cmp(node, x, x_orig, mode)
    if isinstance(node, And):
        return evaluate(node.left, x, x_orig, mode) and evaluate(node.right, x, x_orig, mode)
    if isinstance(node, Or):
        return evaluate(node.left, x, x_orig, mode) or evaluate(node.right, x, x_orig, mode)
    if isinstance(node, Not):
        return not evaluate(node.phi, x, x_orig, mode)
    if isinstance(node, Impl):
        return (not evaluate(node.left, x, x_orig, mode)) or evaluate(node.right, x, x_orig, mode)
    if isinstance(node, Iff):
        return evaluate(node.left, x, x_orig, mode) == evaluate(node.right, x, x_orig, mode)
    raise TypeError(f"unsupported formula node: {type(node)}")


def sample_points(
    region: SimilarityRegion,
    x_orig: tuple[float, ...],
    rng: random.Random,
    count: int,
) -> list[tuple[float, ...]]:
    """Deterministic mix of x_orig, box faces, local perturbations, and one-hot draws."""
    g_bounds = region.global_bounds()
    categorical = {i for block in region.categorical_blocks for i in block}
    points: list[tuple[float, ...]] = [tuple(x_orig)]

    for i in range(region.n):
        if i in categorical:
            continue
        for bound in g_bounds[i]:
            if bound is None:
                continue
            point = list(x_orig)
            point[i] = bound
            points.append(tuple(point))

    for _ in range(count):
        point = list(x_orig)
        for i in range(region.n):
            if i in categorical:
                continue
            lb, ub = g_bounds[i]
            if lb is None or ub is None:
                continue
            if lb == ub:
                point[i] = lb
            elif rng.random() < 0.5:
                radius = (ub - lb) * 0.1
                point[i] = min(ub, max(lb, x_orig[i] + rng.uniform(-radius, radius)))
            else:
                point[i] = rng.uniform(lb, ub)
        for block in region.categorical_blocks:
            choice = rng.randrange(len(block))
            for j, i in enumerate(block):
                point[i] = 1.0 if j == choice else 0.0
        points.append(tuple(point))

    return points
