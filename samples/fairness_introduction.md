# Fairness: Background and Setup

This note gives the background for the project: which notion of fairness we use, how it turns into a
verification problem, and how the tasks fit together.

## Why fairness?

Machine learning models increasingly make or support decisions that affect people's lives: whether
a person gets a loan, is hired, or is considered likely to re-offend. Regulation such as the EU AI
Act asks that such systems do not create or reproduce bias.

A naive fix does not work. *Fairness through unawareness*, i.e., simply not giving the model the
protected attribute (e.g., gender or race), fails because other features act as proxies: race, for
instance, can often be predicted from a ZIP code alone.

## What does it mean to be fair?

There are three common families of definitions:

| Notion | Idea | Kind of specification |
|---|---|---|
| Group fairness | On average, different groups are treated similarly, e.g., *demographic parity* `P(M(x) = 1 \| a = 0) = P(M(x) = 1 \| a = 1)` for a protected attribute `a` | probabilistic |
| Counterfactual fairness | Protected characteristics should not causally affect the decision | causal |
| **Individual fairness** | **Similar individuals should be treated similarly** | deterministic |

Group fairness alone can be unsatisfying for an individual. Consider a loan model `M` with a
protected attribute `a` and an income feature `x`:

| ID | `a` | `x` | `M(x, a)` |
|---|---|---|---|
| 0 | 0 | 0 | 1 |
| 1 | 0 | 1 | 0 |
| 2 | 1 | 0 | 0 |
| 3 | 1 | 1 | 1 |

`M` satisfies demographic parity (each group receives a loan with probability 1/2), yet individuals
0 and 2, who differ only in the protected attribute, receive different decisions.

In this project we therefore work with **individual fairness**.

## Individual fairness

Individual fairness (Dwork et al., 2012) requires a model `M` to produce similar outputs for similar
inputs. We use the binary form of this definition: a **similarity relation** `φ(x, x')` states when
two individuals are similar, and the model is fair for an individual `x` if

```
∀ x' :  φ(x, x')  ⇒  M(x') = M(x).
```

The relation `φ` is domain specific and chosen by a *data regulator*. Typical choices:

- **categorical features** must be equal, except for protected ones (which may change freely),
- **continuous features** may differ by a small amount, measured by a norm such as `L∞`, `L1` or `L2`.

We write `φ` as a logical formula over the features of `x` and of the reference individual
`x_orig`; see [`formula_specifications.md`](formula_specifications.md) for the syntax and the
different levels.

### Fairness as a verification problem

Fix an individual `x`. The set of individuals similar to it,

```
S_φ(x) = { x' : φ(x, x') },
```

is a region of the input space. Individual fairness at `x` then says that `M` assigns the same label
to every point of `S_φ(x)`. This is exactly a local robustness property, only with a region shaped by
`φ` instead of a simple ball around `x`. All the certification tools from the lecture (Box, DeepPoly,
MILP, ...) therefore apply, as long as we can handle the shape of `S_φ(x)`.

## Setup in this project

**Data.** We use tabular datasets (e.g., Adult, COMPAS, Law School). Each input `x ∈ R^n` consists of
normalized continuous features and one-hot encoded categorical features.

**Model.** The model is split into two parts, `M = h ∘ f`:

- an **encoder** `f : R^n → R^k` that maps individuals to a latent representation, produced by a
  *data producer* who is responsible for fairness, and
- a **classifier** `h : R^k → {0, 1}` trained on the representation by a *data consumer* who can
  focus on accuracy alone.

This split lets the fairness proof be split as well. For an individual `x` with label `y = M(x)`,
suppose a latent box `B` satisfies

1. `f(x') ∈ B` for every `x' ∈ S_φ(x)` (the encoder maps all similar individuals into `B`), and
2. `h(z) = y` for every `z ∈ B` (the classifier is robust on `B`).

Then `M(x') = y` for every similar individual `x'`, i.e., `M` is individually fair at `x`.

**Tasks.** The tasks follow this structure:

| Task | Question |
|---|---|
| 1 | Does the encoder map every input satisfying `φ` into the given target box? (condition 1) |
| 2 | Does the classifier keep its label on the given latent box? (condition 2) |
| 3 | Is the composed model `h ∘ f` fair on `S_φ(x)`, i.e., does it keep its label for all similar individuals? |
| 4 | Train an encoder for a given classifier such that the composed model is accurate and keeps its label under the allowed perturbations. |

The precise input and output formats of each task are described in the [README](../README.md).
