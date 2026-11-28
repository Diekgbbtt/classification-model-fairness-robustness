from dataclasses import dataclass
import gurobipy as gp
from gurobipy import GRB

from project_code.encoder.similarity_region.region import (
    BoundClause,
    GuardId,
    SimilarityRegion,
)

_TOL = 1e-6

# Polyhedral outer approximation of the unit Euclidean ball in normalized
# coordinates. Each segment contributes one tangent halfspace per coordinate.
# The approximation gap is at most n / (2 * _L2_SEGMENTS**2) in radial terms,
# so 64 segments keep the gap below 0.1% for the corpus dimensions.
_L2_SEGMENTS = 64
_L2_GRID = tuple(
    -1.0 + 2.0 * k / _L2_SEGMENTS for k in range(_L2_SEGMENTS + 1)
)


def _l2_tangent(u: float) -> float:
    """Largest tangent value at normalized delta u (exact over the grid)."""
    return max(2.0 * b * u - b * b for b in _L2_GRID)


@dataclass(frozen=True)
class RegionEncoding:
    xp: tuple[gp.Var, ...]
    guards: dict[GuardId, gp.Var]
    strict_rows: tuple[tuple[BoundClause, gp.Constr], ...]


def _clause_holds_at_x(c: BoundClause, x_orig: tuple[float, ...]) -> bool:
    v = x_orig[c.index]
    if c.closed_strict:
        if c.lb is not None and v <= c.lb:
            return False
        if c.ub is not None and v >= c.ub:
            return False
        return True
    if c.lb is not None and v < c.lb - _TOL:
        return False
    if c.ub is not None and v > c.ub + _TOL:
        return False
    return True


def _verify_x_orig(region: SimilarityRegion) -> None:
    for block in region.categorical_blocks:
        vals = [region.x_orig[i] for i in block]
        if any(min(abs(v), abs(v - 1.0)) > _TOL for v in vals) or abs(sum(vals) - 1.0) > _TOL:
            raise ValueError(f"x_orig is not one-hot on categorical block {block}")

    for c in region.bound_clauses:
        if not c.guards and not _clause_holds_at_x(c, region.x_orig):
            raise ValueError(f"x_orig violates global bound clause {c}")

    groups = region.branch_groups
    if not groups:
        return

    def search(expanded: frozenset[int], active: frozenset[GuardId]) -> bool:
        for idx, grp in enumerate(groups):
            if idx not in expanded and (grp.parent is None or grp.parent in active):
                return any(
                    search(expanded | {idx}, active | {g}) for g in grp.guards
                )
        return all(
            _clause_holds_at_x(c, region.x_orig)
            for c in region.bound_clauses
            if c.guards and set(c.guards) <= active
        )

    if not search(frozenset(), frozenset()):
        raise ValueError("x_orig does not satisfy any branch of the compiled region")


def _guard_suffix(guards: tuple[GuardId, ...]) -> str:
    return "".join(f"_g{g}" for g in guards)


def encode_region(region: SimilarityRegion, model: gp.Model) -> RegionEncoding:
    _verify_x_orig(region)
    g_bounds = region.global_bounds()
    free_blocks = region.free_categorical_blocks()
    free_cat_indices = {i for block in free_blocks for i in block}

    used_names: dict[str, int] = {}

    def unique_name(base: str) -> str:
        count = used_names.get(base, 0) + 1
        used_names[base] = count
        return base if count == 1 else f"{base}#{count}"

    xp_list: list[gp.Var] = []
    for i, (lb, ub) in enumerate(g_bounds):
        if lb is None or ub is None:
            raise ValueError(f"feature {i} has unbounded global range: {(lb, ub)}")
        vtype = GRB.BINARY if i in free_cat_indices else GRB.CONTINUOUS
        xp_list.append(model.addVar(lb=lb, ub=ub, vtype=vtype, name=f"xp_{i}"))

    for b_idx, block in enumerate(free_blocks, start=1):
        model.addLConstr(
            gp.quicksum(xp_list[i] for i in block) == 1.0,
            name=unique_name(f"grp_cat{b_idx}_sum1"),
        )

    guards_map: dict[GuardId, gp.Var] = {}
    for grp in region.branch_groups:
        for g in grp.guards:
            guards_map[g] = model.addVar(vtype=GRB.BINARY, name=f"y_{g}")

    for k, grp in enumerate(region.branch_groups, start=1):
        lhs = gp.quicksum(guards_map[g] for g in grp.guards)
        if grp.parent is None:
            model.addLConstr(lhs == 1.0, name=unique_name(f"grp_{k}_sum1"))
        else:
            model.addLConstr(
                lhs == guards_map[grp.parent],
                name=unique_name(f"grp_{k}_sum1_g{grp.parent}"),
            )

    strict_rows: list[tuple[BoundClause, gp.Constr]] = []

    for c in region.bound_clauses:
        if not c.guards and not c.closed_strict:
            continue
        i = c.index
        g_suf = _guard_suffix(c.guards)
        cl_tag = "_cl" if c.closed_strict else ""
        is_pin = c.lb is not None and c.ub is not None and c.lb == c.ub and not c.closed_strict

        if c.ub is not None:
            m_terms = []
            for j, gid in enumerate(c.guards):
                pref_ub = region.scope_bounds(c.guards[:j])[i][1]
                assert pref_ub is not None
                m_val = max(0.0, pref_ub - c.ub)
                m_terms.append(m_val * (1.0 - guards_map[gid]))
            base = (
                f"pin_i{i}_eq_{c.ub:.6g}{g_suf}"
                if is_pin
                else f"bnd_i{i}_le_{c.ub:.6g}{cl_tag}{g_suf}"
            )
            row = model.addLConstr(
                xp_list[i] <= c.ub + gp.quicksum(m_terms),
                name=unique_name(base),
            )
            if c.closed_strict:
                strict_rows.append((c, row))

        if c.lb is not None:
            m_terms = []
            for j, gid in enumerate(c.guards):
                pref_lb = region.scope_bounds(c.guards[:j])[i][0]
                assert pref_lb is not None
                m_val = max(0.0, c.lb - pref_lb)
                m_terms.append(m_val * (1.0 - guards_map[gid]))
            base = (
                f"pin_i{i}_eq_{c.lb:.6g}{g_suf}"
                if is_pin
                else f"bnd_i{i}_ge_{c.lb:.6g}{cl_tag}{g_suf}"
            )
            row = model.addLConstr(
                xp_list[i] >= c.lb - gp.quicksum(m_terms),
                name=unique_name(base),
            )
            if c.closed_strict:
                strict_rows.append((c, row))

    x_orig = region.x_orig
    for k, b in enumerate(region.norm_budgets, start=1):
        g_suf = _guard_suffix(b.guards)
        if b.p == 1.0:
            t_vars: list[gp.Var] = []
            for i in b.indices:
                glb, gub = g_bounds[i]
                assert glb is not None and gub is not None
                t_ub = max(abs(gub - x_orig[i]), abs(glb - x_orig[i]))
                t_var = model.addVar(
                    lb=0.0,
                    ub=t_ub,
                    vtype=GRB.CONTINUOUS,
                    name=unique_name(f"t_{k}_{i}"),
                )
                t_vars.append(t_var)
                model.addLConstr(
                    t_var >= xp_list[i] - x_orig[i],
                    name=unique_name(f"epi_k{k}_i{i}_pos{g_suf}"),
                )
                model.addLConstr(
                    t_var >= -(xp_list[i] - x_orig[i]),
                    name=unique_name(f"epi_k{k}_i{i}_neg{g_suf}"),
                )
            m_terms = []
            for j, gid in enumerate(b.guards):
                pref_b = region.scope_bounds(b.guards[:j])
                pref_l1 = 0.0
                for i in b.indices:
                    plb, pub = pref_b[i]
                    assert plb is not None and pub is not None
                    pref_l1 += max(abs(pub - x_orig[i]), abs(plb - x_orig[i]))
                m_val = max(0.0, pref_l1 - b.epsilon)
                m_terms.append(m_val * (1.0 - guards_map[gid]))
            model.addLConstr(
                gp.quicksum(t_vars) <= b.epsilon + gp.quicksum(m_terms),
                name=unique_name(f"l1_k{k}_le_{b.epsilon:.6g}{g_suf}"),
            )
        elif b.p == 2.0:  # pragma: no branch - NormBudget rejects any other p
            if b.epsilon == 0.0:
                # The compiler's implied coordinate clauses already pin every
                # index to x_orig, so a separate norm row would add nothing.
                continue
            eps = b.epsilon
            u_vars: list[gp.Var] = []
            s_vars: list[gp.Var] = []
            for i in b.indices:
                glb, gub = g_bounds[i]
                assert glb is not None and gub is not None
                u_lb = (glb - x_orig[i]) / eps
                u_ub = (gub - x_orig[i]) / eps
                u_var = model.addVar(
                    lb=u_lb,
                    ub=u_ub,
                    vtype=GRB.CONTINUOUS,
                    name=unique_name(f"u_{k}_{i}"),
                )
                model.addLConstr(
                    u_var == (xp_list[i] - x_orig[i]) / eps,
                    name=unique_name(f"l2_k{k}_eq_i{i}{g_suf}"),
                )
                s_ub = max(_l2_tangent(u_lb), _l2_tangent(u_ub))
                s_var = model.addVar(
                    lb=0.0,
                    ub=s_ub,
                    vtype=GRB.CONTINUOUS,
                    name=unique_name(f"s_{k}_{i}"),
                )
                for bidx, beta in enumerate(_L2_GRID):
                    model.addLConstr(
                        s_var >= 2.0 * beta * u_var - beta * beta,
                        name=unique_name(f"l2_k{k}_tan_i{i}_b{bidx}{g_suf}"),
                    )
                u_vars.append(u_var)
                s_vars.append(s_var)

            m_terms = []
            for j, gid in enumerate(b.guards):
                pref_b = region.scope_bounds(b.guards[:j])
                pref_max = 0.0
                for i in b.indices:
                    plb, pub = pref_b[i]
                    assert plb is not None and pub is not None
                    pref_max += max(
                        _l2_tangent((plb - x_orig[i]) / eps),
                        _l2_tangent((pub - x_orig[i]) / eps),
                    )
                m_val = max(0.0, pref_max - 1.0)
                m_terms.append(m_val * (1.0 - guards_map[gid]))
            model.addLConstr(
                gp.quicksum(s_vars) <= 1.0 + gp.quicksum(m_terms),
                name=unique_name(f"l2_k{k}_le_{b.epsilon:.6g}{g_suf}"),
            )

    model.update()
    return RegionEncoding(
        xp=tuple(xp_list),
        guards=guards_map,
        strict_rows=tuple(strict_rows),
    )
