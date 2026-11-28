from collections.abc import Sequence
import math

from project_code.encoder.similarity_region.region import (
    BoundClause,
    DisjunctionBranches,
    GuardId,
    NormBudget,
    SimilarityRegion,
)
from project_code.utils.formula_parsing import (
    Abs,
    And,
    Cmp,
    Float,
    Formula,
    NormP,
    Or,
    Sub,
    True_,
    Var,
    parse as parse_formula,
)

_FLIP_OP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}


def _parse_var_slice(var: Var, n: int) -> tuple[str, tuple[int, ...]]:
    if "[" not in var.name or not var.name.endswith("]"):
        return var.name, tuple(range(n))
    base, rest = var.name.split("[", 1)
    inner = rest[:-1]
    if ":" not in inner:
        idx = int(inner)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise ValueError(f"invalid index in {var.name} for n={n}")
        return base, (idx,)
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
    indices = tuple(range(start, end))
    if not indices or any(not 0 <= i < n for i in indices):
        raise ValueError(f"invalid slice in {var.name} for n={n}")
    return base, indices


def _extract_delta_indices(expr: object, n: int) -> tuple[int, ...]:
    if not isinstance(expr, Sub) or not isinstance(expr.left, Var) or not isinstance(expr.right, Var):
        raise ValueError(f"expected x - x_orig inside norm, got {expr}")
    b1, idx1 = _parse_var_slice(expr.left, n)
    b2, idx2 = _parse_var_slice(expr.right, n)
    if {b1, b2} != {"x", "x_orig"} or idx1 != idx2:
        raise ValueError(f"mismatched norm difference variables: {expr.left.name}, {expr.right.name}")
    return idx1


def _flatten_or(node: Formula) -> list[Formula]:
    if isinstance(node, Or):
        return _flatten_or(node.left) + _flatten_or(node.right)
    return [node]


def compile_region(
    formula: Formula | str,
    x_orig: Sequence[float],
    continuous_features: Sequence[int],
    categorical_features: Sequence[Sequence[int]],
) -> SimilarityRegion:
    ast = parse_formula(formula) if isinstance(formula, str) else formula
    x_tuple = tuple(float(v) for v in x_orig)
    n = len(x_tuple)
    cont_tuple = tuple(continuous_features)
    if not all(type(i) is int and 0 <= i < n for i in cont_tuple):
        raise ValueError("continuous_features must contain valid int indices in 0..n-1")
    cont_set = set(cont_tuple)
    cat_blocks = tuple(tuple(int(i) for i in block) for block in categorical_features)
    cat_set = {i for block in cat_blocks for i in block}
    if cont_set & cat_set:
        raise ValueError(f"overlapping continuous and categorical features: {cont_set & cat_set}")

    non_strict_bounds: dict[tuple[int, tuple[GuardId, ...]], tuple[float | None, float | None]] = {}
    strict_clauses: list[BoundClause] = []
    norm_budgets: list[NormBudget] = []
    branch_groups: list[DisjunctionBranches] = []
    next_gid = 1

    def add_non_strict(index: int, lb: float | None, ub: float | None, guards: tuple[GuardId, ...]) -> None:
        key = (index, guards)
        if key not in non_strict_bounds:
            non_strict_bounds[key] = (lb, ub)
            return
        cur_lb, cur_ub = non_strict_bounds[key]
        new_lb = lb if cur_lb is None else (cur_lb if lb is None else max(cur_lb, lb))
        new_ub = ub if cur_ub is None else (cur_ub if ub is None else min(cur_ub, ub))
        non_strict_bounds[key] = (new_lb, new_ub)

    def add_strict(clause: BoundClause) -> None:
        if clause not in strict_clauses:
            strict_clauses.append(clause)

    def emit_cmp(node: Cmp, guards: tuple[GuardId, ...]) -> None:
        if node.op == "=" and isinstance(node.left, Var) and isinstance(node.right, Var):
            b1, idx1 = _parse_var_slice(node.left, n)
            b2, idx2 = _parse_var_slice(node.right, n)
            if {b1, b2} != {"x", "x_orig"} or idx1 != idx2:
                raise ValueError(f"unsupported equality: {node}")
            for i in idx1:
                add_non_strict(i, x_tuple[i], x_tuple[i], guards)
            return

        op, left, right = node.op, node.left, node.right
        if isinstance(left, Float) and not isinstance(right, Float):
            if op not in _FLIP_OP:
                raise NotImplementedError(f"unsupported operator: {op}")
            op, left, right = _FLIP_OP[op], right, left

        if op == "<=" and isinstance(left, Abs) and isinstance(right, Float):
            indices = _extract_delta_indices(left.inner, n)
            if not set(indices) <= cont_set:
                raise ValueError(f"norm touches non-continuous indices: {indices}")
            eps = float(right.value)
            if not math.isfinite(eps) or eps < 0.0:
                raise ValueError(f"epsilon must be a finite non-negative number, got {eps}")
            for i in indices:
                add_non_strict(i, x_tuple[i] - eps, x_tuple[i] + eps, guards)
            return

        if op == "<=" and isinstance(left, NormP) and isinstance(right, Float):
            indices = _extract_delta_indices(left.inner, n)
            if not set(indices) <= cont_set:
                raise ValueError(f"norm touches non-continuous indices: {indices}")
            eps = float(right.value)
            budget = NormBudget(indices=indices, epsilon=eps, p=float(left.p), guards=guards)
            if budget not in norm_budgets:
                norm_budgets.append(budget)
            for i in indices:
                add_non_strict(i, x_tuple[i] - eps, x_tuple[i] + eps, guards)
            return

        if isinstance(left, Var) and isinstance(right, Float):
            base, indices = _parse_var_slice(left, n)
            if base != "x":
                raise ValueError(f"expected variable x in comparison, got {left.name}")
            val = float(right.value)
            for i in indices:
                if op == "=":
                    add_non_strict(i, val, val, guards)
                elif op == "<=":
                    add_non_strict(i, None, val, guards)
                elif op == ">=":
                    add_non_strict(i, val, None, guards)
                elif op == "<":
                    add_strict(BoundClause(index=i, lb=None, ub=val, guards=guards, closed_strict=True))
                elif op == ">":
                    add_strict(BoundClause(index=i, lb=val, ub=None, guards=guards, closed_strict=True))
                else:
                    raise NotImplementedError(f"unsupported scalar comparison: {node}")
            return

        raise NotImplementedError(f"unsupported comparison: {node}")

    def walk(node: Formula, guards: tuple[GuardId, ...]) -> None:
        nonlocal next_gid
        if isinstance(node, And):
            walk(node.left, guards)
            walk(node.right, guards)
        elif isinstance(node, Or):
            branches: list[Formula] = []
            for b in _flatten_or(node):
                if b not in branches:
                    branches.append(b)
            if len(branches) == 1:
                walk(branches[0], guards)
                return
            gids = tuple(range(next_gid, next_gid + len(branches)))
            next_gid += len(branches)
            parent = guards[-1] if guards else None
            branch_groups.append(DisjunctionBranches(guards=gids, parent=parent))
            for branch, gid in zip(branches, gids):
                walk(branch, guards + (gid,))
        elif isinstance(node, Cmp):
            emit_cmp(node, guards)
        elif isinstance(node, True_):
            return
        else:
            raise NotImplementedError(f"unsupported formula node: {node}")

    walk(ast, ())

    fused_clauses: list[BoundClause] = []
    for (idx, guards), (lb, ub) in non_strict_bounds.items():
        if lb is not None and ub is not None and lb > ub:
            fused_clauses.append(BoundClause(index=idx, lb=lb, ub=None, guards=guards, closed_strict=False))
            fused_clauses.append(BoundClause(index=idx, lb=None, ub=ub, guards=guards, closed_strict=False))
        else:
            fused_clauses.append(BoundClause(index=idx, lb=lb, ub=ub, guards=guards, closed_strict=False))

    return SimilarityRegion(
        n=n,
        x_orig=x_tuple,
        categorical_blocks=cat_blocks,
        bound_clauses=tuple(fused_clauses + strict_clauses),
        norm_budgets=tuple(norm_budgets),
        branch_groups=tuple(branch_groups),
    )
