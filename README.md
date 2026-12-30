# An explicit gap theorem for Einstein 4-manifolds

[![Lean](https://github.com/shaolunzheng/einstein-s4/actions/workflows/lean.yml/badge.svg)](https://github.com/shaolunzheng/einstein-s4/actions/workflows/lean.yml)

**Shaolun Zheng** · results found by Claude (Anthropic)

How close can an Einstein metric on a 4-manifold come to the equality case of Gursky's inequality without being Kähler–Einstein? This repository proves an explicit gap that is the same for all closed 4-manifolds. It gives volume bounds for the Einstein metrics on S⁴, CP² and S² × S² other than the standard ones.

**[Read the paper (PDF)](paper/einstein-s4.pdf)**

> **Status: not peer reviewed.** The results were found by Claude (Claude Opus 5.6), an AI model made by Anthropic, in a conversation with Shaolun Zheng, who set the task. Claude also wrote the text and the code. No expert has checked the paper yet. Corrections are welcome as [issues](https://github.com/shaolunzheng/einstein-s4/issues).

## Results

Let g be an Einstein metric with positive scalar curvature s on a closed oriented 4-manifold, and let W⁺ be its self-dual Weyl curvature. Gursky and LeBrun proved that W⁺ = 0 or ∫|W⁺|² ≥ ∫s²/24, with equality only for Kähler–Einstein metrics, at worst on a double cover.

- **Theorem 1 (proved here).** In all other cases ∫|W⁺|² > (1 + 4·10⁻⁷) ∫s²/24. The constant does not depend on the manifold. Such gaps were known from compactness arguments, which give no value ([Akutagawa, Endo and Seshadri](https://arxiv.org/abs/1801.10305) for S⁴, [Lai](https://arxiv.org/abs/2611.30761), [Nifa](https://zenodo.org/records/22851382)). We know of no earlier explicit constant.
- **Corollary 2 (proved here).** Let Ric = 3g, and let V₀ = 8π²/3 be the volume of the round sphere.
  - On S⁴, or any smooth homology 4-sphere: a non-round metric has volume less than (1/3 − 4·10⁻⁷) V₀.
  - On CP²: a metric other than the Fubini–Study metric has less than 1/3 − 3·10⁻⁷ of its volume.
  - On S² × S²: a metric other than the product metric has less than 1 − 3·10⁻⁶ of its volume.
- **Theorem 3 (already known).** If there is a non-round metric on a homology 4-sphere, then the largest volume is attained. The paper includes a short proof.
- **Conjecture 4 (not proved).** On S⁴ the largest volume is about V₀/6. A heuristic formula and numerical solutions for the family of examples found by [Liu, Tan, Yan and Zhang](https://arxiv.org/abs/2612.45148) and by [Li and Sun](https://arxiv.org/abs/2612.45232) suggest this. The evidence is limited: the metric in question is not proved to exist, and other metrics were not examined.

The proof uses LeBrun's [classification](https://arxiv.org/abs/1010.0238) of Hermitian Einstein metrics. The case where the largest eigenvalue of W⁺ is simple everywhere is a theorem of [Catino and Dameno](https://arxiv.org/abs/2607.21538), for which the paper includes a short proof.

## Contents

| Path | What it is |
|---|---|
| [`paper/`](paper) | The paper: LaTeX source and PDF |
| [`lean/`](lean) | Lean 4 proof of the algebra and of the numerical part of Theorem 1 |
| [`checks/`](checks) | Python tests of the formulas and constants in the proof |
| [`numerics/`](numerics) | Volume formula and numerical solutions behind Conjecture 4 |

## What was checked

| Part of the paper | Check |
|---|---|
| Theorem 1, from the list of inequalities to the constant | Formal proof in Lean |
| Theorem 1, derivation of these inequalities (Sections 2 and 3) | By hand, with numerical tests of the formulas. The algebra is also proved in Lean |
| Theorem 1, simple largest eigenvalue (Section 4) | By hand, citing published theorems. The identity was tested on explicit Einstein metrics, and its algebra is proved in Lean |
| Corollary 2 | By hand, citing published theorems. The arithmetic is also proved in Lean |
| Theorem 3 | By hand, citing published theorems. The arithmetic is also proved in Lean |
| Conjecture 4, volume formula | Heuristic, not proved |
| Conjecture 4, numerical solutions | Tested on two cases with known volume. The iteration does not converge fully |

A separate instance of Claude, which had not seen the work, also re-derived Sections 2 to 5 of the paper and found no error. This is no substitute for a review by an expert.

## The Lean proof

The main statement is `gursky_gap` in [`lean/EinsteinS4/Gap.lean`](lean/EinsteinS4/Gap.lean). The structure `Estimates η ν` in the same file lists the inequalities that the paper derives by analysis on the manifold, with their equation numbers. They hold if the largest eigenvalue of W⁺ is not simple at some point. The theorem says that they imply the gap, for every value 1, …, 12 of 2χ + 3τ.

**Lean does not check the inequalities themselves.** They rest on Riemannian geometry that is not available in Mathlib. So the Lean proof rules out mistakes in the constants and in the final chain of estimates, but not in the geometry.

[`SimpleEigenvalue.lean`](lean/EinsteinS4/SimpleEigenvalue.lean) contains the completion of the square behind the integral identity in Section 4, and the inequalities that exclude the Page metric and the Chen–LeBrun–Weber metric. [`Algebra.lean`](lean/EinsteinS4/Algebra.lean) contains the facts about matrices and spherical caps that the paper uses. [`Bubbles.lean`](lean/EinsteinS4/Bubbles.lean) contains the arithmetic in the proof of Theorem 3.

To check it yourself, [install Lean](https://lean-lang.org/install/) and run:

```sh
cd lean
lake exe cache get         # downloads the compiled Mathlib, several GB
lake build
lake env lean Check.lean   # shows the statements and the axioms used
```

The proof uses only Lean's three standard axioms.

## Other checks

```sh
pip install numpy sympy scipy jax pypardiso
python3 checks/constants.py                    # Table 1, with exact fractions
python3 checks/lemma_checks.py                 # formulas in Sections 2 and 3
python3 checks/bochner_checks.py               # identities on explicit Einstein metrics, about 2 minutes
python3 checks/simple_eigenvalue_checks.py     # the integral identity in Section 4
python3 checks/extremal_checks.py              # the two exceptional metrics
python3 numerics/volume_formula.py             # the volume formula
python3 numerics/run.py 60 3,1,24,8,2          # one row of Table 2, about 1 minute
cd paper && latexmk -pdf einstein-s4.tex       # rebuilds the PDF
```

The logs of all runs in Table 2 are in [`numerics/results/`](numerics/results).

## Versions

- **0.2.0** (30 December 2026): the general gap theorem.
- **0.1.0** (29 December 2026): only the bound for homology 4-spheres, under the title "An explicit volume gap for Einstein metrics on the 4-sphere".
