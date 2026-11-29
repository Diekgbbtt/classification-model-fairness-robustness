# Region type design: from flat tuples to guarded clauses

The user tried to compress the Region into one (lb, ub) tuple per feature,
deriving pinned values and free categoricals structurally. The compression
collapsed on disjunctions: one tuple cannot hold a global bound and a
branch-scoped bound at once, and merging them over-approximates every Or
silently. The fix keeps the minimal shape but stores atoms: BoundClause with
an optional guards field, and all global and branch views become derivations.

## Decisions the user made
- Guard replaces tag, everywhere. Guard ids stay int; names are for debugging.
- Gurobi names must convey the in/equality shape: comparison and threshold.
- Region must not store continuous-feature knowledge.
- Invariants are type-level primitives (pydantic), no separate validator.
- Nested Or must be representable now, not deferred.
- L-infinity boxes go directly into bound clauses, no auxiliary. User's regime
  analysis was correct, and can be simplified further to plain bounds.

## Misconceptions corrected
- The user believed a further validator was redundant because Gurobi enforces
  validity. Clarified: pydantic invariants catch invalid regions at
  construction; solver duties (finite M, status protocol) stay with the builder.
- The user asked whether overlapping branches (several true at once) are a
  feasible MILP execution mode. Answer: yes, it is the normal case; the union
  survives exactly through the exactly-one switch. The real risk is a view
  that intersects clauses across sibling guards.

## Adversarial review outcome
Fourteen findings, scored by likelihood and severity. Top risks: cross-guard
intersection in a derived view (R1, critical), verified claimed inside the
tolerance window or after a time limit (R5, R6, high), and the live L2 spec
task1_9 whose budget must not be dropped (R14, critical). Full table in
reference/region-design.html.

## Implications
- Lesson 0003 (model builder) consumes Region views only, never raw clauses.
- The L2 treatment decision is required before any task1_9 run.
- The status protocol from the design doc is the scoring-rule defence.
- Next step on user confirmation: model the creation contracts (compiler walk
  signature, validator invariants), then wire lesson 0003.
