# Individual Fairness Verification Resources

Curated sources for the RTAI robustness certification project teaching workspace.
Knowledge for lessons comes from this list, not from memory.

## Knowledge

- [Paper: Evaluating Robustness of Neural Networks with Mixed Integer Programming - Tjeng, Xiao, Tedrake (ICLR 2019)](https://arxiv.org/abs/1711.07356)
  The canonical reference for exact MILP encodings of ReLU networks.
  Tight big-M formulations, stability preprocessing, strict inequality handling.
  Use for: every encoding-layer design decision.
- [Paper: An Abstract Domain for Certifying Neural Networks - Singh, Gehr, Püschel, Vechev (POPL 2019)](https://ggndpsngh.github.io/files/DeepPoly.pdf)
  Defines DeepPoly: interval bounds plus linear relaxations, propagated layer by layer.
  Use for: the relaxation engine in Tasks 2 and 3.
- [Paper: DL2: Training and Querying Neural Networks with Logic - Fischer, Balunović, Drachsler-Cohen, Gehr, Zhang, Vechev (ICML 2019)](https://files.sri.inf.ethz.ch/website/papers/icml19-dl2.pdf)
  The logic family the project formulas come from.
  Translation rules from logical constraints into convex constraints over variables.
  Use for: norm and boolean atom semantics in the region compiler.
- [Paper: Fairness Through Awareness - Dwork, Hardt, Pitassi, Reingold, Zemel (ITCS 2012)](https://arxiv.org/abs/1104.3913)
  Origin of individual fairness and the similarity metric.
  Use for: why the similarity relation φ exists and how it is chosen.
- [Slides: RTAI 2026 Project Introduction](https://files.sri.inf.ethz.ch/website/teaching/reliableai2026/materials/slides/ProjectIntroduction.pdf)
  Course framing of the four tasks and the scoring.
  Use for: task semantics and grading details.
- [Docs: Gurobi Python API reference](https://docs.gurobi.com/projects/optimizer/en/current/reference/pythonapi.html)
  `addVar`, `addLConstr`, `addGenConstrIndicator`, PWL function constraints, parameters.
  Use for: the concrete API calls in the encoding layer.
- Local: `samples/milp_sample.py` and `project_code/utils/formula_parsing.py`
  The guided Gurobi walkthrough and the formula grammar the encoding layer consumes.

## Wisdom (Communities)

- [Course forum (Moodle)](https://moodle-app2.let.ethz.ch/mod/moodleoverflow/view.php?id=1439305)
  General project questions.
  Specific implementation questions go by email to robin.staab@inf.ethz.ch.

## Gaps

- No verified open resource yet for exact L1 and L2 norm reformulations in verification contexts. Add one when found.
- GELU tanh-approximation handling in MILP needs a dedicated source before the GELU lesson.
