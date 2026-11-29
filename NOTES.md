# Teaching Notes

Working notes about the user and how to teach this topic.

- The user asked for MILP explanations with zero assumed background.
  Always define a solver term at primitive level before using it.
- Keep sentences short and active. No em dashes anywhere.
- Terminology decision (2026-11-11): "encoder network f" is the neural network under verification.
  "Encoding layer" is the user's name for the MILP builder pipeline; prefer "encoding layer" or "MILP engine".
  "Decoder" is the user's name for the DeepPoly engine; prefer "DeepPoly engine".
  The project README calls the two networks encoder and classifier. Keep that meaning for the networks only.
- Misconception corrected in lesson 0001: DeepPoly does not identify adversarial samples.
  It over-approximates. It can certify or be inconclusive. Only exact search finds counterexamples.
- Misconception corrected in lesson 0001: both formula clauses constrain the input.
  The output property (target box, label constancy) comes from the task, not from the formula.
- The user reasons geometrically: regions, boxes, cells, partitions.
  Prefer geometric framings when explaining solver behavior.
- Geometric picture of branch and bound established 2026-11-11: the tree tightens bounds and
  partitions the fixed region into cells, one LP per cell is exact, and no sampling happens anywhere.
- The teaching workspace lives inside the git repository.
  A `.gitignore` block keeps MISSION.md, lessons, references, assets, and learning records out of git status.
- Terminology decision (2026-11-12): the word "tag" is replaced by "guard".
  A guard is the branch binary that a constraint is conditioned on.
  Guarded constraints activate only when their guard is 1. Unguarded constraints hold always.
- Region design decision (2026-11-12): Region stores atomic bound clauses, each with an optional guard field.
  Global bounds, branch overlays, pinned indices, and free categoricals are derived views over clauses.
  Rationale: one flat (lb, ub) tuple per feature cannot represent branch-scoped bounds without
  silently over-approximating the disjunction.
- Region v2 finalization (2026-11-12): guards are integer ids, unique across the whole Region.
  Each clause carries a guards tuple (conjunction, empty = global). Branch groups carry one guard
  per branch plus a parent guard, so nested Or is representable from day one. NormBudget carries p
  (1.0 exact epigraph; 2.0 = L2, builder decision needed).
- Validator decision (2026-11-12, mechanism changed 2026-11-17): invariants are type-level
  primitives, enforced at construction. Originally planned as pydantic model_validator; the repo
  constraint is stdlib only, so the mechanism is frozen dataclass __post_init__. No separate
  validator module. Duties a type cannot carry stay in the builder: finite-M assertion, x_orig
  self-check, status protocol.
- Project constraint (2026-11-17): the encoder runs on the Python standard library only.
  No third-party runtime dependencies for the region layer.
- Code names (2026-11-17): the user's skeleton in project_code/encoder/similarity_region/region.py
  names the types SimilarityRegion, DisjunctionBranches, NormBudget. The design docs adopted these
  names; the bound clause type (BoundClause) is still to add in code.
- Phase 1-2 Grilling Decisions (2026-11-27):
  1. Categorical domain bounds: scope_bounds initializes categorical indices to (0.0, 1.0) and
     continuous indices to (None, None). Free categorical blocks are those with lb < ub in
     global_bounds. This prevents R8 infinite big-M on guarded categorical pins (task1_7, task1_18).
  2. Self-contained x_orig and implied norm boxes: SimilarityRegion stores x_orig: tuple[float, ...].
     The compiler also emits the implied coordinate BoundClause(i, x_orig[i]-eps, x_orig[i]+eps, guards)
     for every NormBudget (p >= 1).
  3. Views live as methods on SimilarityRegion in region.py, returning plain (lb, ub) tuples.
  4. Compiler signature: compile_region(formula, x_orig, continuous_features, categorical_features)
     fuses non-strict BoundClauses per (index, guards) and keeps closed_strict=True clauses distinct.
  5. L2 norm encoding (R14): revised 2026-11-28 to a strictly MILP tangent outer approximation.
     The earlier "exact convex quadratic constraint" idea is dropped. MIQCP and addQConstr are
     forbidden by project constraint.
  6. Stage 2 encoder contract: encode_region(region, model) -> RegionEncoding(xp, guards, strict_rows).
- Naming decision (2026-11-12): guard ids stay ints. Gurobi names are a systematic, regex-parseable
  debug surface: kind, subject, comparison, threshold, guard path. Example: bnd_i0_le_1.0187_g1.
  Names are for debugging and logging only, never identity.
- View scope rule (2026-11-12): views intersect clauses only within one scope: unguarded clauses
  plus at most one root-to-node guard path. Never intersect clauses from sibling scopes. The view
  module exposes only these functions, so the wrong move is unexpressible.
- M rule (2026-11-12): a guarded clause's big-M is computed against the prefix scope (all guards
  but the last), not against global bounds. Top-level clauses use the global view as their prefix.
- Group activation decision (2026-11-12): Sigma = 1 over Sigma >= 1. Both are exact for the union;
  Sigma = 1 caps the fractional sum and tightens the LP relaxation. Earlier claim that Sigma >= 1
  was unsound is corrected: it is sound, just weaker.
- Corpus facts (verified 2026-11-12): task1 has 8 of 21 specs with disjunctions, all flat, 2 to 3
  branches; 3 specs with strict atoms; 2 with L1; task1_9 carries a live L2 atom (||x[1:4]||_2 <=
  0.4241). task3 has flat Or groups up to 4 branches, with bare-atom branches (task3_7, task3_20).
  No nesting anywhere. No != anywhere. L2 support is therefore on the critical path.
- Corpus update (2026-11-28, commit 2941943 "Initial test cases update"): the corpus was refreshed.
  task1_9 no longer carries an L2 atom. The L2 atoms now live in task3_5 (indices 0..5, epsilon
  2.79316) and task3_6 (indices 4..5, epsilon 0.00362877). Tests that hardcoded task1_9 as the L2
  spec were updated to the new specs.
- L2 MILP decision (2026-11-28): the L2 ball is encoded as a tangent-plane outer approximation in
  normalized coordinates u_i = (xp_i - x0_i)/epsilon. Per coordinate, s_i >= 2*b*u_i - b^2 for a
  65-point grid over [-1, 1] (module constant _L2_SEGMENTS = 64). The budget row is sum s_i <= 1
  with the usual prefix-scope big-M guard terms. No quadratic or general constraints anywhere.
  Axis directions are exact; the radial inflation stays below n/(2*K^2), under 0.1% for the corpus.
  epsilon = 0 emits no row because the compiler's implied coordinate clauses already pin x.
- E8 differential oracle (2026-11-28): mechanised in tests/e2e/formula_oracle.py with an
  independent slice resolver that walks the raw AST. Mode relaxed closes strict comparisons and
  replaces L2 atoms with the same epigraph predicate the encoder builds. The e2e test pins each
  of ~5600 sampled points into all 51 models and asserts accepted == relaxed. Zero mismatches.

## Stage 2 GELU calibration session (2026-11-28 afternoon)

- Harness rebuilt at experiments/gelu_calibration/gelu_tune.py after the temp
  directory was wiped mid-session. Experiment code now lives in the repo.
- Self-test caught a real math bug during the rebuild: gelu_d2 was missing one
  of two 0.5*sech2*dt terms. The wrong curvature segments would have flipped
  chord and tangent roles in some bands. Finite difference checks now pin both
  derivatives, and the inflection points reproduce X1, X2 = +-1.418504008790828.
- networks.py uses nn.GELU(approximate="tanh"), so the tanh form is the right
  target. Confirmed against the factory before rebuilding.
- Soundness fix in get_bounds: propagated neuron bounds now come from ObjBound
  only. The old code read ObjVal at optimality, which can violate the true
  range by the MIP gap. A too tight propagated bound cuts real behaviours out
  of the encoding, which is unsound. Failing or capped bound solves now leave
  the neuron untightened instead.
- MIPGap 1e-9 / MIPGapAbs 1e-9 are now set before the build so the bound
  solves inherit them.
- Solver artifact found and characterized: with hull cuts >= 16 per neuron,
  Gurobi 12.0.3 presolve returns WRONG status 4/5 on task1_1 b400. The model
  is valid: a new point audit fixes all encoded variables to true network
  values on sampled inputs and every sample is feasible. LP roundtrip also
  solves fine. Presolve=0, NumericFocus=2, and Aggregate=0 all give the
  correct optimum, so the trigger is presolve row combination over the 17
  nearly parallel hull rows. Hull 2, 4, 8 are safe; 16 and 32 trip it.
- Guard added: any face or bound solve returning INF_OR_UNBD, UNBOUNDED, or
  INFEASIBLE is retried once with Presolve=0 before the answer is trusted.
  A genuine infeasible still raises, which fails safe to unverified.
- Point audit added to the harness (--audit N): fixes encoded vars to true
  forward values on samples from the region box. Runs before the face loop.
  12/12 samples feasible on task1_1 b400 with the rebuilt math.
- Regression with sound bounds on the current corpus: task1_14 verifies
  (par8_h16, 2.3 s), task1_3 verifies (MIP bounds now finish, worst -0.78,
  46 s build). The task1_3 MIP-bound bottleneck from batch 2 is gone now that
  gaps are tight from the start.

- Full sweep (2026-11-28 evening, 10 configs x 9 GELU specs, official time
  budgets): par8_b100_h8 is the only 9/9 config. Budgets 150+ overrun the
  task1_3 30 s budget during the exact bound build. LP relaxation bounds are
  no faster than exact MIP bounds here. Max-norm sensitivity weighting is
  worse than L1 on task1_1.
- Budget floor: B=50 fails task1_1 at +1.6e-4. B=75 verifies it with margin
  -3.5e-5 and clears task1_3 in 7.6 s. B=100 also 9/9 but slower with a
  thinner task1_1 margin (-5.1e-6).
- ReLU baseline on the current corpus (par8_b100_h8, identical machinery for
  ReLU): 12/12 reference matches, worst case 10.5 s (task1_20 witness).
- Final calibrated config: par8_b75_h8. Hull 8 slopes plus 1 secant per
  neuron, piece budget B=75 per GELU layer with L1 sensitivity weighting,
  curvature aware segment allocation, exact MIP bounds from ObjBound only
  (gap 1e-9, cap 5 s, 8 workers), 2n face solves with two sided stops,
  presolve retry guard, TOL 1e-6.
- Full corpus result: 21/21 reference matches on task1 with par8_b75_h8.
- Results document: docs/experiments/gelu-encoding-2026-11-28/EXPERIMENT-RESULTS.md.
