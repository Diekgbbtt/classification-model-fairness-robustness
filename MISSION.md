# Mission: Exact verification of individual fairness (RTAI 2026 project)

## Why
The user implements the RTAI 2026 course project in this repository.
The current goal is Task 1: prove with a MILP that the encoder network maps every input satisfying the fairness formula into the given target box.
A primitive understanding of MILP is the prerequisite, because the user has no solver background yet.

## Success looks like
- The user can look at any formula level 1 to 6 and name the MILP variables and constraints each atom produces.
- The user can implement `task1()` in `project_code/main.py` as a sound and exact decision procedure.
- The user can explain what the MILP engine can conclude and what DeepPoly can conclude, and why they differ.
- The reference verdict matches on all 21 provided task1 specs.

## Constraints
- Zero assumed MILP knowledge. Define every solver term at primitive level before use.
- Gurobi with an academic license, Python 3.10, CPU only, 10 cores, per-spec time limits (task1_0: 30 s).
- Teaching happens inside this repository. Lessons live in `lessons/`, references in `reference/`.

## Out of scope
- Task 4 training, until Tasks 1 to 3 are solid.
- Deep solver parameter tuning.
- Exact L2 ball encodings inside MILP (flagged in lesson 0001, deferred to a later lesson).
- GELU piecewise-linear wrappers (flagged, later lesson).
