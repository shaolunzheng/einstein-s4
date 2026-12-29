# An explicit volume gap for Einstein metrics on the 4-sphere

[![Lean](https://github.com/shaolunzheng/einstein-s4/actions/workflows/lean.yml/badge.svg)](https://github.com/shaolunzheng/einstein-s4/actions/workflows/lean.yml)

**Shaolun Zheng** · results found by Claude (Anthropic)

How large can the volume of a non-round Einstein metric on the 4-sphere be? This repository proves an explicit upper bound for metrics with Ric = 3g and collects evidence for the exact answer, which is still unknown.

**[Read the paper (PDF)](paper/einstein-s4.pdf)**

> **Status: not peer reviewed.** The results were found by Claude (Claude Opus 5.6), an AI model made by Anthropic, in a conversation with Shaolun Zheng, who set the task and asked for the largest volume. Claude also wrote the text and the code. No expert has checked the paper yet. Corrections are welcome as [issues](https://github.com/shaolunzheng/einstein-s4/issues).

## Results

V₀ = 8π²/3 is the volume of the round sphere.

- **Theorem 1 (proved here).** Every non-round metric with Ric = 3g on S⁴, or on any smooth homology 4-sphere, has volume less than (1/3 − 4·10⁻⁷)V₀. Gursky proved the bound V₀/3. [Akutagawa, Endo and Seshadri](https://arxiv.org/abs/1801.10305) improved it by an amount that is not explicit. We know of no earlier explicit constant.
- **Theorem 2 (already known).** If there is a non-round metric, then the largest volume is attained. The paper includes a short proof.
- **Conjecture 3 (not proved).** On S⁴ the largest volume is about V₀/6. A heuristic formula and numerical solutions for the family of examples found by [Liu, Tan, Yan and Zhang](https://arxiv.org/abs/2612.45148) and by [Li and Sun](https://arxiv.org/abs/2612.45232) suggest this. The evidence is limited: the metric in question is not proved to exist, and other metrics were not examined.

## Contents

| Path | What it is |
|---|---|
| [`paper/`](paper) | The paper: LaTeX source and PDF |
| [`lean/`](lean) | Lean 4 proof of the algebra and of the numerical part of Theorem 1 |
| [`checks/`](checks) | Python tests of the formulas in the proof |
| [`numerics/`](numerics) | Volume formula and numerical solutions behind Conjecture 3 |

## What was checked

| Part of the paper | Check |
|---|---|
| Theorem 1, from the list of inequalities to the bound | Formal proof in Lean |
| Theorem 1, derivation of these inequalities | By hand, with numerical tests of the formulas. The algebra is also proved in Lean |
| Theorem 2 | By hand, citing published theorems. The arithmetic is also proved in Lean |
| Conjecture 3, volume formula | Heuristic, not proved |
| Conjecture 3, numerical solutions | Tested on two cases with known volume. The iteration does not converge fully |

## The Lean proof

The main statement is `volume_gap` in [`lean/EinsteinS4/VolumeGap.lean`](lean/EinsteinS4/VolumeGap.lean). The structure `Estimates η` in the same file lists the inequalities that the paper derives by analysis on the manifold, with their equation numbers. The theorem says that they imply Vol(g) < (1/3 − 4·10⁻⁷)V₀.

**Lean does not check the inequalities themselves.** They rest on Riemannian geometry that is not available in Mathlib. So the Lean proof rules out mistakes in the constants and in the final chain of estimates, but not in the geometry.

[`Algebra.lean`](lean/EinsteinS4/Algebra.lean) contains the facts about matrices and spherical caps that the paper uses. [`Bubbles.lean`](lean/EinsteinS4/Bubbles.lean) contains the arithmetic in the proof of Theorem 2.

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
python3 checks/lemma_checks.py                 # constants and formulas of the proof
python3 checks/bochner_checks.py               # identities on explicit Einstein metrics, about 2 minutes
python3 numerics/volume_formula.py             # the volume formula
python3 numerics/run.py 60 3,1,24,8,2          # one row of Table 1, about 1 minute
cd paper && latexmk -pdf einstein-s4.tex       # rebuilds the PDF
```

The logs of all runs in Table 1 are in [`numerics/results/`](numerics/results).
