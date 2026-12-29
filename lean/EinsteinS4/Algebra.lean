module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp

/-!
# Pointwise algebra

The self-dual Weyl curvature of an oriented Einstein 4-manifold is, at each point, a trace-free
symmetric 3 × 3 matrix. The lemmas below are the facts about its eigenvalues `a`, `b`, `c` and
about balls in the round 4-sphere that the paper uses. References are to the paper.
-/

@[expose] public section

namespace EinsteinS4

/-- Lemma 2.1 (a): `det W ≤ |W|³ / (3√6)`, squared. -/
theorem tracefree_det_sq {a b c : ℝ} (h : a + b + c = 0) :
    54 * (a * b * c) ^ 2 ≤ (a ^ 2 + b ^ 2 + c ^ 2) ^ 3 := by
  obtain rfl : c = -a - b := by linarith
  have key : (a ^ 2 + b ^ 2 + (-a - b) ^ 2) ^ 3 - 54 * (a * b * (-a - b)) ^ 2
      = 2 * ((a - b) * (2 * a + b) * (a + 2 * b)) ^ 2 := by ring
  nlinarith [sq_nonneg ((a - b) * (2 * a + b) * (a + 2 * b))]

/-- Lemma 2.1 (b): `tr W⁴ = |W|⁴ / 2`. It gives `|tr (W X²)| ≤ |W| |X|² / √6` for trace-free `W`, `X`. -/
theorem tracefree_quartic {a b c : ℝ} (h : a + b + c = 0) :
    a ^ 4 + b ^ 4 + c ^ 4 = (a ^ 2 + b ^ 2 + c ^ 2) ^ 2 / 2 := by
  obtain rfl : c = -a - b := by linarith
  ring

/-- Lemma 2.3: the products of two eigenvalues have square sum `|W|⁴ / 4`. -/
theorem tracefree_pairs {a b c : ℝ} (h : a + b + c = 0) :
    (b * c) ^ 2 + (c * a) ^ 2 + (a * b) ^ 2 = (a ^ 2 + b ^ 2 + c ^ 2) ^ 2 / 4 := by
  obtain rfl : c = -a - b := by linarith
  ring

/-- Lemma 2.3: no eigenvalue carries more than two thirds of `|W|²`. -/
theorem tracefree_max {a b c : ℝ} (h : a + b + c = 0) :
    3 * a ^ 2 ≤ 2 * (a ^ 2 + b ^ 2 + c ^ 2) := by
  obtain rfl : c = -a - b := by linarith
  nlinarith [sq_nonneg (a + 2 * b)]

/-- Lemma 2.1 (c): with `c = cos θ ∈ [1/2, 1]` this reads `1 - cos θ ≤ (1 - cos 3θ) / 4`. -/
theorem one_sub_cos_le {c : ℝ} (h1 : 1 / 2 ≤ c) (h2 : c ≤ 1) :
    1 - c ≤ (1 - (4 * c ^ 3 - 3 * c)) / 4 := by
  have : (1 - (4 * c ^ 3 - 3 * c)) / 4 - (1 - c) = (1 - c) * ((1 + 2 * c) ^ 2 - 4) / 4 := by ring
  have h3 : 0 ≤ (1 + 2 * c) ^ 2 - 4 := by nlinarith
  have h4 : 0 ≤ (1 - c) * ((1 + 2 * c) ^ 2 - 4) := mul_nonneg (by linarith) h3
  linarith

/-- Lemma 2.1 (d): a matrix with eigenvalues `-2t, t, t` has squared distance at least `9/2` from the orbit of
`diag (-1, -1, 2)`. The squared distance is `|W|² + 6 - 6 λ` with `λ` the top eigenvalue. -/
theorem dist_double (t : ℝ) : 9 / 2 ≤ ((-2 * t) ^ 2 + t ^ 2 + t ^ 2) + 6 - 6 * t := by
  nlinarith [sq_nonneg (2 * t - 1)]

/-- Lemma 2.3: the constant in the bound of the curvature term. If `O² = Q/4 - O'/2`
with `|Q| ≤ 10/3` and `|O'| ≤ √3/2`, then `4 |O| ≤ 4.51`. -/
theorem bochner_constant {o r : ℝ} (h0 : 0 ≤ r) (hr : r ^ 2 = 3)
    (h : o ^ 2 ≤ 10 / 3 / 4 + r / 2 / 2) : 4 * o ≤ 451 / 100 := by
  have h1 : r ≤ 1733 / 1000 := by nlinarith
  nlinarith

/-- (2.7): isoperimetric profile of the round 4-sphere. A cap with cosine of its radius equal to `x ≥ 0`
has normalised volume `(1-x)²(2+x)/4` and normalised boundary `(3/4)(1-x²)^(3/2)`. -/
theorem profile {x : ℝ} (h0 : 0 ≤ x) :
    81 / 32 * ((1 - x) ^ 2 * (2 + x) / 4) ^ 3 ≤ ((3 / 4) ^ 2 * (1 - x ^ 2) ^ 3) ^ 2 := by
  have h2 : 2 + x ≤ 2 * (1 + x) ^ 2 := by nlinarith
  have h3 : (2 + x) ^ 3 ≤ (2 * (1 + x) ^ 2) ^ 3 := pow_le_pow_left₀ (by linarith) h2 3
  have key : ((3 / 4) ^ 2 * (1 - x ^ 2) ^ 3) ^ 2 - 81 / 32 * ((1 - x) ^ 2 * (2 + x) / 4) ^ 3
      = 81 / 2048 * (1 - x) ^ 6 * ((2 * (1 + x) ^ 2) ^ 3 - (2 + x) ^ 3) := by ring
  have h4 : 0 ≤ 81 / 2048 * (1 - x) ^ 6 * ((2 * (1 + x) ^ 2) ^ 3 - (2 + x) ^ 3) :=
    mul_nonneg (by positivity) (by linarith)
  linarith

/-- (2.5): volume of a cap of radius `r` in terms of `L = -log (cos r)`; here `y = exp (-L) = cos r`. -/
theorem cap_volume {L y : ℝ} (h0 : 0 ≤ L) (h1 : L ≤ 1 / 2) (hy : 1 - L ≤ y)
    (hy' : y ≤ 1 - L + L ^ 2 / 2) :
    3 / 4 * L ^ 2 * (1 - 4 * L / 3) ≤ (1 - y) ^ 2 * (2 + y) / 4 := by
  have h2 : 0 ≤ L * (1 - L / 2) := mul_nonneg h0 (by linarith)
  have h3 : (L * (1 - L / 2)) ^ 2 ≤ (1 - y) ^ 2 := pow_le_pow_left₀ h2 (by nlinarith) 2
  have h4 : (L * (1 - L / 2)) ^ 2 * (3 - L) ≤ (1 - y) ^ 2 * (2 + y) :=
    mul_le_mul h3 (by linarith) (by linarith) (by positivity)
  have h5 : 3 * L ^ 2 * (1 - 4 * L / 3) ≤ (L * (1 - L / 2)) ^ 2 * (3 - L) := by
    have : (L * (1 - L / 2)) ^ 2 * (3 - L) - 3 * L ^ 2 * (1 - 4 * L / 3)
        = L ^ 4 * (7 / 4 - L / 4) := by ring
    have : 0 ≤ L ^ 4 * (7 / 4 - L / 4) := mul_nonneg (by positivity) (by linarith)
    linarith
  linarith

end EinsteinS4
