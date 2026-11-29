from dataclasses import dataclass
import math

GuardId = int
Bounds = tuple[float | None, float | None]


def _is_real_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_guard_tuple(guards: object) -> None:
    if not isinstance(guards, tuple) or not all(type(g) is int for g in guards):
        raise TypeError("guards must be a tuple of int")
    if len(set(guards)) != len(guards):
        raise ValueError("guards must be unique")


@dataclass(frozen=True)
class BoundClause:
    index: int
    lb: float | None
    ub: float | None
    guards: tuple[GuardId, ...] = ()
    closed_strict: bool = False

    def __post_init__(self) -> None:
        if type(self.index) is not int:
            raise TypeError("index must be an int")
        if self.index < 0:
            raise ValueError("index must be non-negative")
        if type(self.closed_strict) is not bool:
            raise TypeError("closed_strict must be a bool")
        _check_guard_tuple(self.guards)
        if self.lb is None and self.ub is None:
            raise ValueError("bound clause requires at least one bound")
        for v in (self.lb, self.ub):
            if v is not None:
                if not _is_real_number(v):
                    raise TypeError("bound must be a finite number")
                if not math.isfinite(v):
                    raise ValueError(f"bound must be finite, got {v}")
        if self.lb is not None and self.ub is not None:
            if self.lb > self.ub or (self.closed_strict and self.lb == self.ub):
                raise ValueError(f"empty clause at index {self.index}: ({self.lb}, {self.ub})")


@dataclass(frozen=True)
class NormBudget:
    indices: tuple[int, ...]
    epsilon: float
    p: float
    guards: tuple[GuardId, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.indices, tuple) or not all(type(i) is int for i in self.indices):
            raise TypeError("indices must be a tuple of int")
        if not self.indices or len(set(self.indices)) != len(self.indices) or any(i < 0 for i in self.indices):
            raise ValueError("indices must be nonempty, unique, and non-negative")
        _check_guard_tuple(self.guards)
        if not _is_real_number(self.epsilon) or not math.isfinite(self.epsilon) or self.epsilon < 0.0:
            raise ValueError(f"epsilon must be a finite non-negative number, got {self.epsilon}")
        if not _is_real_number(self.p) or self.p not in (1.0, 2.0):
            raise ValueError(f"p must be 1.0 or 2.0, got {self.p}")


@dataclass(frozen=True)
class DisjunctionBranches:
    guards: tuple[GuardId, ...]
    parent: GuardId | None = None

    def __post_init__(self) -> None:
        _check_guard_tuple(self.guards)
        if not self.guards or len(set(self.guards)) != len(self.guards):
            raise ValueError("branch group guards must be nonempty and unique")
        if self.parent is not None and type(self.parent) is not int:
            raise TypeError("parent must be an int or None")
        if self.parent in self.guards:
            raise ValueError("parent cannot belong to its own group")


@dataclass(frozen=True)
class SimilarityRegion:
    n: int
    x_orig: tuple[float, ...]
    categorical_blocks: tuple[tuple[int, ...], ...]
    bound_clauses: tuple[BoundClause, ...]
    norm_budgets: tuple[NormBudget, ...]
    branch_groups: tuple[DisjunctionBranches, ...] = ()

    def __post_init__(self) -> None:
        if type(self.n) is not int or self.n <= 0:
            raise ValueError("n must be a positive int")
        if not isinstance(self.x_orig, tuple) or len(self.x_orig) != self.n:
            raise ValueError("x_orig must be a tuple of length n")
        if not all(_is_real_number(v) and math.isfinite(v) for v in self.x_orig):
            raise ValueError("x_orig entries must be finite numbers")
        if not isinstance(self.categorical_blocks, tuple):
            raise TypeError("categorical_blocks must be a tuple")
        if not isinstance(self.bound_clauses, tuple) or not all(
            isinstance(c, BoundClause) for c in self.bound_clauses
        ):
            raise TypeError("bound_clauses must be a tuple of BoundClause")
        if not isinstance(self.norm_budgets, tuple) or not all(
            isinstance(b, NormBudget) for b in self.norm_budgets
        ):
            raise TypeError("norm_budgets must be a tuple of NormBudget")
        if not isinstance(self.branch_groups, tuple) or not all(
            isinstance(g, DisjunctionBranches) for g in self.branch_groups
        ):
            raise TypeError("branch_groups must be a tuple of DisjunctionBranches")

        seen_cat: set[int] = set()
        for block in self.categorical_blocks:
            if not isinstance(block, tuple) or not block or not all(type(i) is int for i in block):
                raise ValueError("each categorical block must be a nonempty tuple of int")
            for i in block:
                if not 0 <= i < self.n:
                    raise ValueError(f"categorical index {i} out of range")
                if i in seen_cat:
                    raise ValueError(f"overlapping categorical index {i}")
                seen_cat.add(i)

        all_guards = [g for grp in self.branch_groups for g in grp.guards]
        if len(set(all_guards)) != len(all_guards):
            raise ValueError("guard ids must be unique across all branch groups")
        known_guards = set(all_guards)

        for grp in self.branch_groups:
            if grp.parent is not None and grp.parent not in known_guards:
                raise ValueError(f"unknown parent guard {grp.parent}")

        for g in known_guards:
            self.path_to(g)

        for c in self.bound_clauses:
            if not 0 <= c.index < self.n:
                raise ValueError(f"clause index {c.index} out of range")
            if c.guards and (c.guards[-1] not in known_guards or c.guards != self.path_to(c.guards[-1])):
                raise ValueError(f"clause guards {c.guards} do not form a root-to-node chain")

        for b in self.norm_budgets:
            if any(not 0 <= i < self.n for i in b.indices):
                raise ValueError("budget index out of range")
            if b.guards and (b.guards[-1] not in known_guards or b.guards != self.path_to(b.guards[-1])):
                raise ValueError(f"budget guards {b.guards} do not form a root-to-node chain")

    def path_to(self, guard: GuardId) -> tuple[GuardId, ...]:
        if type(guard) is not int:
            raise TypeError("guard must be an int")
        parent_of: dict[GuardId, GuardId | None] = {}
        for grp in self.branch_groups:
            for g in grp.guards:
                parent_of[g] = grp.parent
        if guard not in parent_of:
            raise ValueError(f"unknown guard id: {guard}")
        chain: list[GuardId] = []
        seen: set[GuardId] = set()
        curr: GuardId | None = guard
        while curr is not None:
            if curr in seen:
                raise ValueError("cycle detected in branch group parents")
            seen.add(curr)
            chain.append(curr)
            curr = parent_of[curr]
        chain.reverse()
        return tuple(chain)

    def _validate_scope_path(self, path: tuple[GuardId, ...]) -> None:
        _check_guard_tuple(path)
        if path and path != self.path_to(path[-1]):
            raise ValueError(f"invalid or non-chain scope path: {path}")

    def scope_bounds(self, path: tuple[GuardId, ...]) -> tuple[Bounds, ...]:
        self._validate_scope_path(path)
        cat_indices = {i for block in self.categorical_blocks for i in block}
        lbs: list[float | None] = [0.0 if i in cat_indices else None for i in range(self.n)]
        ubs: list[float | None] = [1.0 if i in cat_indices else None for i in range(self.n)]
        for c in self.bound_clauses:
            if path[: len(c.guards)] == c.guards:
                if c.lb is not None:
                    lbs[c.index] = c.lb if lbs[c.index] is None else max(lbs[c.index], c.lb)
                if c.ub is not None:
                    ubs[c.index] = c.ub if ubs[c.index] is None else min(ubs[c.index], c.ub)
        return tuple(zip(lbs, ubs))

    def global_bounds(self) -> tuple[Bounds, ...]:
        return self.scope_bounds(())

    def scope_budgets(self, path: tuple[GuardId, ...]) -> tuple[NormBudget, ...]:
        self._validate_scope_path(path)
        return tuple(
            b for b in self.norm_budgets if path[: len(b.guards)] == b.guards
        )

    def free_categorical_blocks(self) -> tuple[tuple[int, ...], ...]:
        g_bounds = self.global_bounds()
        return tuple(
            block
            for block in self.categorical_blocks
            if any(g_bounds[i][0] != g_bounds[i][1] for i in block)
        )
