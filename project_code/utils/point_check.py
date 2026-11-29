"""Strict evaluation of a parsed DL2 formula at a concrete input point.

Used to confirm witness candidates on the real specification semantics: a
witness must genuinely satisfy the Similarity Region formula before the
pipeline reports it. Strict means open comparisons: ``x < 1`` excludes 1.

This module is deliberately separate from the similarity region compiler.
The compiler builds a polyhedral superset for the MILP Engine; this checker
evaluates the literal formula. The E2E oracle keeps its own independent
walker to test the compiler against.
"""

import math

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


def _resolve_slice(name: str, n: int) -> tuple[str, tuple[int, ...]]:
    """Resolve ``x[1:3]`` style variable names into a base and index tuple."""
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


def _compare(op: str, left: float, right: float) -> bool:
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


def _eval_expr(node, x: tuple[float, ...], x_orig: tuple[float, ...]):
    n = len(x)
    if isinstance(node, Float):
        return node.value
    if isinstance(node, Var):
        base, indices = _resolve_slice(node.name, n)
        source = x if base == "x" else x_orig
        return tuple(source[i] for i in indices)
    if isinstance(node, Abs):
        value = _eval_expr(node.inner, x, x_orig)
        if isinstance(value, tuple):
            return max(abs(v) for v in value)
        return abs(value)
    if isinstance(node, NormP):
        value = _eval_expr(node.inner, x, x_orig)
        if not isinstance(value, tuple):
            value = (value,)
        p = float(node.p)
        return sum(abs(v) ** p for v in value) ** (1.0 / p)
    if isinstance(node, Sub):
        left = _eval_expr(node.left, x, x_orig)
        right = _eval_expr(node.right, x, x_orig)
        return _broadcast(left, right, lambda a, b: a - b)
    if isinstance(node, Add):
        left = _eval_expr(node.left, x, x_orig)
        right = _eval_expr(node.right, x, x_orig)
        return _broadcast(left, right, lambda a, b: a + b)
    if isinstance(node, Mul):
        left = _eval_expr(node.left, x, x_orig)
        right = _eval_expr(node.right, x, x_orig)
        return _broadcast(left, right, lambda a, b: a * b)
    if isinstance(node, Div):
        left = _eval_expr(node.left, x, x_orig)
        right = _eval_expr(node.right, x, x_orig)
        if isinstance(left, tuple):
            return tuple(a / right for a in left)
        return left / right
    if isinstance(node, Neg):
        value = _eval_expr(node.inner, x, x_orig)
        if isinstance(value, tuple):
            return tuple(-v for v in value)
        return -value
    if isinstance(node, Pos):
        return _eval_expr(node.inner, x, x_orig)
    raise TypeError(f"unsupported expression node: {type(node)}")


def _broadcast(left, right, op):
    if isinstance(left, tuple) and isinstance(right, tuple):
        return tuple(op(a, b) for a, b in zip(left, right))
    if isinstance(left, tuple):
        return tuple(op(a, right) for a in left)
    if isinstance(right, tuple):
        return tuple(op(left, b) for b in right)
    return op(left, right)


def _eval_cmp(node: Cmp, x: tuple[float, ...], x_orig: tuple[float, ...]) -> bool:
    left = _eval_expr(node.left, x, x_orig)
    right = _eval_expr(node.right, x, x_orig)
    op = node.op
    if isinstance(left, tuple) and isinstance(right, tuple):
        if op != "=":
            raise ValueError(f"unsupported tuple comparison: {op}")
        return all(_compare("=", a, b) for a, b in zip(left, right))
    if isinstance(left, tuple):
        return all(_compare(op, a, right) for a in left)
    if isinstance(right, tuple):
        return all(_compare(op, left, b) for b in right)
    return _compare(op, left, right)


def formula_holds(formula, x: tuple[float, ...], x_orig: tuple[float, ...]) -> bool:
    """Evaluate the parsed formula at x with strict comparison semantics."""
    if isinstance(formula, True_):
        return True
    if isinstance(formula, False_):
        return False
    if isinstance(formula, Cmp):
        return _eval_cmp(formula, x, x_orig)
    if isinstance(formula, And):
        return formula_holds(formula.left, x, x_orig) and formula_holds(
            formula.right, x, x_orig
        )
    if isinstance(formula, Or):
        return formula_holds(formula.left, x, x_orig) or formula_holds(
            formula.right, x, x_orig
        )
    if isinstance(formula, Not):
        return not formula_holds(formula.phi, x, x_orig)
    if isinstance(formula, Impl):
        return (not formula_holds(formula.left, x, x_orig)) or formula_holds(
            formula.right, x, x_orig
        )
    if isinstance(formula, Iff):
        return formula_holds(formula.left, x, x_orig) == formula_holds(
            formula.right, x, x_orig
        )
    raise TypeError(f"unsupported formula node: {type(formula)}")
