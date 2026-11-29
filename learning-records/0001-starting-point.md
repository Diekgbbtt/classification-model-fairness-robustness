# Starting point: no MILP background, sound high-level pipeline model

The user stated they have no MILP knowledge and asked for a primitive treatment.
They read `samples/fairness_introduction.md` and `samples/formula_specifications.md`.
Their pipeline model has four stages: formula deserialization, variable and constraint mapping, bound constraints, objective.
Two corrections were needed.
First, both formula clauses constrain the input vector, and the output property comes from the task.
Second, DeepPoly cannot identify adversarial samples; it can only certify or be inconclusive.

## Implications
- Start every lesson with LP and MILP basics before any encoding detail.
- Check that the sound versus complete distinction sticks before teaching Task 3 decomposition.
- The four-stage mental model is a good scaffold; use it as the shared map for future lessons.
