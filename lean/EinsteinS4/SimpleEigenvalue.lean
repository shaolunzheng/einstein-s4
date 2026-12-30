module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp

/-!
# The case of a simple largest eigenvalue

Section 4 of the paper shows: if the largest eigenvalue `α` of `W⁺` is simple everywhere, then a
certain divergence is a sum of two squares. So both squares vanish on a closed manifold, and the
metric is conformally Kähler, at worst on a double cover. This file contains the algebra behind that
identity, and the inequalities that exclude the Page metric and the Chen-LeBrun-Weber metric.

Here `α > β ≥ γ` are the eigenvalues of `W⁺`, `p = α - β`, `q = α - γ`, and `a`, `c` are tangent
vectors that encode the derivative of the eigenvector for `α`.
-/

@[expose] public section

namespace EinsteinS4

/-- The zeroth-order terms in (4.2): `6α - 6α² + 2|W⁺|² = 6α - 3α² + (β - γ)²`. -/
theorem reaction_term {α β γ : ℝ} (h : α + β + γ = 0) :
    6 * α - 6 * α ^ 2 + 2 * (α ^ 2 + β ^ 2 + γ ^ 2) = 6 * α - 3 * α ^ 2 + (β - γ) ^ 2 := by
  obtain rfl : α = -β - γ := by linarith
  ring

/-- The completed square in the proof of Lemma 4.1, with `p + q = 3α`. -/
theorem complete_square {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {α p q : ℝ}
    (hα : 0 < α) (h : p + q = 3 * α) (a c : E) :
    2 * p * ‖a‖ ^ 2 + 2 * q * ‖c‖ ^ 2
      - 3 / 2 * α * (‖a‖ ^ 2 + ‖c‖ ^ 2 - ‖a + c‖ ^ 2)
      - inner ℝ (p • a + q • c) (a + c) - 1 / (3 * α) * ‖p • a + q • c‖ ^ 2
      = p * q / (3 * α) * ‖a - c‖ ^ 2 := by
  have h1 : ‖a + c‖ ^ 2 = ‖a‖ ^ 2 + 2 * inner ℝ a c + ‖c‖ ^ 2 := norm_add_sq_real a c
  have h2 : ‖a - c‖ ^ 2 = ‖a‖ ^ 2 - 2 * inner ℝ a c + ‖c‖ ^ 2 := norm_sub_sq_real a c
  have h3 : ‖p • a + q • c‖ ^ 2 = p ^ 2 * ‖a‖ ^ 2 + 2 * (p * q * inner ℝ a c) + q ^ 2 * ‖c‖ ^ 2 := by
    rw [norm_add_sq_real, norm_smul, norm_smul, mul_pow, mul_pow, Real.norm_eq_abs, Real.norm_eq_abs,
      sq_abs, sq_abs, inner_smul_left, inner_smul_right]
    simp only [conj_trivial]
    ring
  have h4 : inner ℝ (p • a + q • c) (a + c)
      = p * ‖a‖ ^ 2 + (p + q) * inner ℝ a c + q * ‖c‖ ^ 2 := by
    rw [inner_add_left, inner_add_right, inner_add_right, inner_smul_left, inner_smul_left,
      inner_smul_left, inner_smul_left, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq,
      real_inner_comm a c]
    simp only [conj_trivial]
    ring
  rw [h1, h2, h3, h4]
  obtain rfl : q = 3 * α - p := by linarith
  field_simp
  ring

/-- If both squares vanish, then `β = γ = -α/2` and `a = c`. -/
theorem squares_vanish {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {α β γ s t : ℝ}
    (h0 : α + β + γ = 0) (h1 : β < α) (h2 : γ < α) (hs : 0 < s) (ht : 0 < t) (a c : E)
    (h : s * ((α - β) * (α - γ) * ‖a - c‖ ^ 2) + t * (β - γ) ^ 2 = 0) :
    β = -α / 2 ∧ γ = -α / 2 ∧ a = c := by
  have p1 : 0 < (α - β) * (α - γ) := mul_pos (by linarith) (by linarith)
  have n1 : 0 ≤ s * ((α - β) * (α - γ) * ‖a - c‖ ^ 2) := by positivity
  have n2 : 0 ≤ t * (β - γ) ^ 2 := by positivity
  have z1 : s * ((α - β) * (α - γ) * ‖a - c‖ ^ 2) = 0 := by linarith
  have z2 : t * (β - γ) ^ 2 = 0 := by linarith
  have e2 : β - γ = 0 := by
    rcases mul_eq_zero.1 z2 with h' | h'
    · exact absurd h' ht.ne'
    · exact pow_eq_zero_iff (two_ne_zero) |>.1 h'
  have e1 : ‖a - c‖ = 0 := by
    rcases mul_eq_zero.1 z1 with h' | h'
    · exact absurd h' hs.ne'
    · rcases mul_eq_zero.1 h' with h'' | h''
      · exact absurd h'' p1.ne'
      · exact pow_eq_zero_iff (two_ne_zero) |>.1 h''
  exact ⟨by linarith, by linarith, sub_eq_zero.1 (norm_eq_zero.1 e1)⟩

/-- (4.6): the normalised Calabi energy of the Kähler class `H - t E` on `CP² # -CP²`. -/
theorem calabi_one_point {t : ℝ} (h0 : 0 < t) (h1 : t < 1) :
    81 / 10 < 3 * (3 + 7 * t - 9 * t ^ 2 + 3 * t ^ 3) / ((1 - t) * (1 + 4 * t + t ^ 2)) := by
  rw [lt_div_iff₀ (mul_pos (by linarith) (by positivity))]
  nlinarith [mul_nonneg h0.le (sq_nonneg (t - 311 / 1000)), sq_nonneg (t - 311 / 1000)]

/-- The denominator in (4.7) is positive. -/
theorem calabi_denominator {t : ℝ} (h0 : 0 < t) (h1 : t < 1 / 2) :
    0 < 1 - 6 * t ^ 2 + 8 * t ^ 3 - 6 * t ^ 4 + 4 * t ^ 6 := by
  have h2 : 0 < 1 - 2 * t := by linarith
  have e : 1 - 6 * t ^ 2 + 8 * t ^ 3 - 6 * t ^ 4 + 4 * t ^ 6
      = (1 - 2 * t) ^ 6 + 12 * t * (1 - 2 * t) ^ 5 + 54 * t ^ 2 * (1 - 2 * t) ^ 4
        + 120 * t ^ 3 * (1 - 2 * t) ^ 3 + 138 * t ^ 4 * (1 - 2 * t) ^ 2
        + 72 * t ^ 5 * (1 - 2 * t) + 12 * t ^ 6 := by ring
  rw [e]
  positivity

/-- (4.7): the normalised Calabi energy of the Kähler class `H - t (E₁ + E₂)` on `CP² # -2 CP²`. -/
theorem calabi_two_points {t : ℝ} (h0 : 0 < t) (h1 : t < 1 / 2) :
    141 / 20 < 3 * (3 - 4 * t - 8 * t ^ 2 + 24 * t ^ 3 - 34 * t ^ 4 + 24 * t ^ 5 - 8 * t ^ 6)
      / (1 - 6 * t ^ 2 + 8 * t ^ 3 - 6 * t ^ 4 + 4 * t ^ 6) := by
  rw [lt_div_iff₀ (calabi_denominator h0 h1)]
  suffices h : 0 < 39 - 240 * t + 366 * t ^ 2 + 312 * t ^ 3 - 1194 * t ^ 4 + 1440 * t ^ 5
      - 1044 * t ^ 6 by linarith
  rcases le_total t (1 / 4) with h2 | h2
  · have hu : 0 ≤ 1 / 4 - t := by linarith
    have e : 39 - 240 * t + 366 * t ^ 2 + 312 * t ^ 3 - 1194 * t ^ 4 + 1440 * t ^ 5 - 1044 * t ^ 6
        = 159744 * (1 / 4 - t) ^ 6 * (t) ^ 0 + 712704 * (1 / 4 - t) ^ 5 * (t) ^ 1
        + 1261056 * (1 / 4 - t) ^ 4 * (t) ^ 2 + 1132032 * (1 / 4 - t) ^ 3 * (t) ^ 3
        + 541536 * (1 / 4 - t) ^ 2 * (t) ^ 4 + 131904 * (1 / 4 - t) ^ 1 * (t) ^ 5
        + 13260 * (1 / 4 - t) ^ 0 * (t) ^ 6 := by ring
    rw [e]
    positivity
  · have hu : 0 < 1 / 2 - t := by linarith
    have hv : 0 ≤ t - 1 / 4 := by linarith
    have e : 39 - 240 * t + 366 * t ^ 2 + 312 * t ^ 3 - 1194 * t ^ 4 + 1440 * t ^ 5 - 1044 * t ^ 6
        = 13260 * (1 / 2 - t) ^ 6 * (t - 1 / 4) ^ 0 + 27216 * (1 / 2 - t) ^ 5 * (t - 1 / 4) ^ 1
        + 18096 * (1 / 2 - t) ^ 4 * (t - 1 / 4) ^ 2 + 45696 * (1 / 2 - t) ^ 3 * (t - 1 / 4) ^ 3
        + 95808 * (1 / 2 - t) ^ 2 * (t - 1 / 4) ^ 4 + 69888 * (1 / 2 - t) ^ 1 * (t - 1 / 4) ^ 5
        + 14592 * (1 / 2 - t) ^ 0 * (t - 1 / 4) ^ 6 := by ring
    rw [e]
    positivity

/-- (4.5): from the Calabi energy to the ratio in Gursky's inequality. Here `r = ∫ |W⁺|² / ∫ s²/24`, `V` is
the volume, `c = c₁²`, and `A` is the normalised Calabi energy of the conformal Kähler metric. -/
theorem ratio_of_calabi {V r c A : ℝ} (h1 : 9 / 2 * V * r = A) (h2 : 3 / 2 * V * (2 * r + 1) = c) :
    r * (3 * c - 2 * A) = A := by
  subst h1 h2
  ring

/-- The Page metric: `c₁² = 8` and `A > 8.1`. -/
theorem page_excluded {r A : ℝ} (h0 : 0 < r) (hA : 81 / 10 < A) (h : r * (3 * 8 - 2 * A) = A) :
    103 / 100 < r := by
  nlinarith

/-- The Chen-LeBrun-Weber metric: `c₁² = 7` and `A > 7.05`. -/
theorem clw_excluded {r A : ℝ} (h0 : 0 < r) (hA : 141 / 20 < A) (h : r * (3 * 7 - 2 * A) = A) :
    102 / 100 < r := by
  nlinarith

end EinsteinS4
