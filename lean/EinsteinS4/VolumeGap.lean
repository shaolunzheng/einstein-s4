module

public import EinsteinS4.Algebra
public import Mathlib.Analysis.Real.Sqrt

/-!
# The numerical part of the volume bound

Let `g` be a non-round Einstein metric with `Ric g = 3 g` on a homology 4-sphere `M`. The paper
derives a list of inequalities by analysis on `M`. The structure `Estimates η` below is this list.
The main theorem of this file says that the inequalities contradict each other if `η ≤ 10⁻⁶`,
and this gives `Vol g < (1/3 - 4 · 10⁻⁷) Vol S⁴`.

Lean checks the step from the inequalities to the bound. It does **not** check the inequalities
themselves: they rest on Riemannian geometry that is not available in Mathlib.

Notation, as in the paper: integrals over `M` are averages, `u = |W⁺|` is the norm of the self-dual
Weyl curvature, `Vol S⁴ / Vol g = 1 + 2 (1 + η)²`, `ψ = u^(1/3) / c` with a constant `c`, and `O` is
the set of trace-free symmetric matrices with eigenvalues `-1, -1, 2`.
-/

@[expose] public section

namespace EinsteinS4

/-- The analytic input. The numbers in brackets are the equation numbers of the paper. -/
structure Estimates (η : ℝ) where
  /-- Gursky's inequality, see (3.1) -/
  eta_nonneg : 0 ≤ η
  /-- `s = √6` -/
  s : ℝ
  s_pos : 0 < s
  s_sq : s ^ 2 = 6
  /-- `Q² = ∫ ψ⁴` -/
  Q : ℝ
  Q_pos : 0 < Q
  /-- `H = ∫ ψ²` -/
  H : ℝ
  H_nonneg : 0 ≤ H
  /-- `J = ∫ |∇ψ|²` -/
  J : ℝ
  J_nonneg : 0 ≤ J
  /-- `m` is the measure of `{ψ > 9/10}` -/
  m : ℝ
  m_le_one : m ≤ 1
  /-- `x` is the measure of `{ψ ≤ 3/5}` -/
  x : ℝ
  x_nonneg : 0 ≤ x
  /-- (3.4): splitting `∫ ψ⁴` at the levels `3/5`, `9/10`, `11/10` -/
  split : Q ^ 2 ≤ (11 / 10) ^ 4 * (m + 2 * η * Q ^ 2 / (6561 / 1000000))
    + 2 * η * Q ^ 2 / (1 - 3 / 5) ^ 2 + 2 * η * Q ^ 2 / (1 / 10) ^ 2
  /-- (3.3): the gradient bound -/
  gradient : J ≤ 2 * (1 + η) * Q - 2 * H
  /-- (3.8): the bound for `∫ (ψ² - 1)²` -/
  square_dev : Q ^ 2 - 2 * H + 1 ≤ 3200 / 81 * η * Q ^ 2 + x
  /-- (3.6): isoperimetric inequality if `{ψ > 9/10}` is small -/
  iso_small : m < 1 / 2 → 81 / 32 * (3 / 10) ^ 4 * (m - 2 * η * Q ^ 2 / (6561 / 1000000)) ^ 3
    ≤ (2 * η * Q ^ 2 * J / (6561 / 1000000)) ^ 2
  /-- (3.7): isoperimetric inequality if `{ψ > 9/10}` is large -/
  iso_large : 1 / 2 ≤ m → 81 / 32 * (3 / 10) ^ 4 * x ^ 3
    ≤ (2 * η * Q ^ 2 * J / (6561 / 1000000)) ^ 2
  /-- `S = ∫ (u - √6)²` -/
  S : ℝ
  /-- (3.11), first inequality -/
  S_le : S ≤ 6 * η ^ 2 + 6 * (1 + η) * (4802 / 81 * η * Q ^ 2 + x) / Q
  /-- `U = max u` -/
  U : ℝ
  s_le_U : s ≤ U
  /-- (3.12): mean value inequality for `U - u` -/
  mean_U : ∀ L : ℝ, 0 < L → L ≤ 1 / 2 → (1 + 2 * (1 + η) ^ 2) * U * L ≤ s →
    3 / 4 * L ^ 2 * (1 - 4 * L / 3) * (U - s) ^ 2 * (1 - (1 + 2 * (1 + η) ^ 2) * U * L / s) ^ 2 ≤ S
  /-- `Z = max |∇W⁺|²` -/
  Z : ℝ
  Z_nonneg : 0 ≤ Z
  /-- `I = ∫ |∇W⁺|²` -/
  I : ℝ
  /-- (3.13), without the last inequality -/
  I_le : I ≤ s * U * S + 3 * S + 36 * η + 18 * η ^ 2
  /-- (3.14): mean value inequality for `Z - |∇W⁺|²` -/
  mean_Z : ∀ k L : ℝ, 0 ≤ k → 2 * ((2 * s + 451 / 100) * U - 3) ≤ k → 0 < L → L ≤ 1 / 2 →
    3 / 4 * L ^ 2 * (1 - 4 * L / 3) * Z * (1 - (1 + 2 * (1 + η) ^ 2) * k * L / 6) ≤ I
  /-- `D = ∫ dist(W⁺, O)²` -/
  D : ℝ
  /-- (3.15): the lower bound that comes from topology -/
  D_ge : ∀ N : ℝ, 1 ≤ N → Z ≤ N → 729 / (640 * N ^ 2) * (1 - 45 / (56 * N)) ≤ D
  /-- (3.16), first inequality -/
  D_le : D ≤ S + 3 * η * Q * (25 / 9) + 6 * (1 + η) * (27 / 125) * x / Q

/-- If `x³ ≤ K (y + x)²` and `K (y + X)² ≤ X³`, then `x ≤ X`. -/
theorem cubic_bound {x y K X : ℝ} (hX : 0 < X) (hy : 0 ≤ y) (hK : 0 ≤ K)
    (h : x ^ 3 ≤ K * (y + x) ^ 2) (hXK : K * (y + X) ^ 2 ≤ X ^ 3) : x ≤ X := by
  by_contra hx
  push Not at hx
  have hx0 : 0 < x := hX.trans hx
  have h1 : X * (y + x) ≤ (y + X) * x := by nlinarith [mul_nonneg hy (sub_nonneg.2 hx.le)]
  have h2 : (X * (y + x)) ^ 2 ≤ ((y + X) * x) ^ 2 := pow_le_pow_left₀ (by positivity) h1 2
  have h3 : X ^ 2 * x ^ 3 ≤ X ^ 3 * x ^ 2 := by
    calc X ^ 2 * x ^ 3 ≤ X ^ 2 * (K * (y + x) ^ 2) := mul_le_mul_of_nonneg_left h (by positivity)
      _ = K * (X * (y + x)) ^ 2 := by ring
      _ ≤ K * ((y + X) * x) ^ 2 := mul_le_mul_of_nonneg_left h2 hK
      _ = K * (y + X) ^ 2 * x ^ 2 := by ring
      _ ≤ X ^ 3 * x ^ 2 := mul_le_mul_of_nonneg_right hXK (by positivity)
  have h4 : X ^ 2 * x ^ 2 * x ≤ X ^ 2 * x ^ 2 * X := by linarith
  exact absurd (le_of_mul_le_mul_left h4 (by positivity)) (not_le.2 hx)

namespace Estimates

variable {η : ℝ} (E : Estimates η)

include E

theorem q_pos : 0 < E.Q ^ 2 := pow_pos E.Q_pos 2

theorem eta_q (h : η ≤ 1 / 10 ^ 6) : η * E.Q ^ 2 ≤ 1 / 10 ^ 6 * E.Q ^ 2 :=
  mul_le_mul_of_nonneg_right h E.q_pos.le

theorem q_le_m (h : η ≤ 1 / 10 ^ 6) : E.Q ^ 2 ≤ 147 / 100 * E.m := by
  have h1 := E.eta_q h
  have hq := E.q_pos
  have := E.split
  have e : (11 / 10 : ℝ) ^ 4 * (E.m + 2 * η * E.Q ^ 2 / (6561 / 1000000))
      + 2 * η * E.Q ^ 2 / (1 - 3 / 5) ^ 2 + 2 * η * E.Q ^ 2 / (1 / 10) ^ 2
      = 14641 / 10000 * E.m + (14641 / 10000 * 2 * (1000000 / 6561) + 25 / 2 + 200)
        * (η * E.Q ^ 2) := by ring
  rw [e] at this
  linarith

/-- The right side of both isoperimetric inequalities, for a bound `P` of `Q² J`. -/
theorem iso_rhs (h : η ≤ 1 / 10 ^ 6) {P : ℝ} (hP : E.Q ^ 2 * E.J ≤ P) :
    (2 * η * E.Q ^ 2 * E.J / (6561 / 1000000)) ^ 2 ≤ (2 / 6561 * P) ^ 2 := by
  have h0 := E.eta_nonneg
  have hq := E.q_pos
  have hJ := E.J_nonneg
  have h1 : 0 ≤ E.Q ^ 2 * E.J := by positivity
  have h2 : η * (E.Q ^ 2 * E.J) ≤ 1 / 10 ^ 6 * P := mul_le_mul h hP h1 (by norm_num)
  have h3 : 0 ≤ η * (E.Q ^ 2 * E.J) := mul_nonneg h0 h1
  refine pow_le_pow_left₀ (by positivity) ?_ 2
  have : 2 * η * E.Q ^ 2 * E.J / (6561 / 1000000)
      = 2000000 / 6561 * (η * (E.Q ^ 2 * E.J)) := by ring
  rw [this]; linarith

/-- The function `ψ` exceeds `9/10` on at least half of the manifold. -/
theorem half_le_m (h : η ≤ 1 / 10 ^ 6) : 1 / 2 ≤ E.m := by
  by_contra hm
  push Not at hm
  have hQ := E.Q_pos
  have hq := E.q_pos
  have h1 := E.eta_q h
  have h2 := E.q_le_m h
  have mp : 0 < E.m := by linarith
  have hJ : E.J ≤ 21 / 10 * E.Q := by
    have a1 := E.gradient
    have a2 := E.H_nonneg
    have a3 : η * E.Q ≤ 1 / 10 ^ 6 * E.Q := mul_le_mul_of_nonneg_right h hQ.le
    linarith
  have hP : E.Q ^ 2 * E.J ≤ E.Q ^ 2 * (21 / 10 * E.Q) := mul_le_mul_of_nonneg_left hJ hq.le
  have h3 := (E.iso_small hm).trans (E.iso_rhs h hP)
  have e1 : (2 / 6561 * (E.Q ^ 2 * (21 / 10 * E.Q))) ^ 2 = (42 / 65610) ^ 2 * (E.Q ^ 2) ^ 3 := by
    ring
  have h4 : (E.Q ^ 2) ^ 3 ≤ (147 / 100 * E.m) ^ 3 := pow_le_pow_left₀ hq.le h2 3
  have h5 : 999 / 1000 * E.m ≤ E.m - 2 * η * E.Q ^ 2 / (6561 / 1000000) := by
    have : 2 * η * E.Q ^ 2 / (6561 / 1000000) = 2000000 / 6561 * (η * E.Q ^ 2) := by ring
    rw [this]; linarith
  have h6 : (999 / 1000 * E.m) ^ 3 ≤ (E.m - 2 * η * E.Q ^ 2 / (6561 / 1000000)) ^ 3 :=
    pow_le_pow_left₀ (by positivity) h5 3
  have m3 : 0 < E.m ^ 3 := pow_pos mp 3
  rw [e1] at h3
  have e2 : (999 / 1000 * E.m) ^ 3 = (999 / 1000) ^ 3 * E.m ^ 3 := by ring
  have e3 : (147 / 100 * E.m) ^ 3 = (147 / 100) ^ 3 * E.m ^ 3 := by ring
  rw [e2] at h6
  rw [e3] at h4
  linarith

/-- `(Q - 1)² + J` is small if `x` is. -/
theorem gradient' : (E.Q - 1) ^ 2 + E.J ≤ 2 * (η * E.Q) + 3200 / 81 * (η * E.Q ^ 2) + E.x := by
  have a1 := E.gradient
  have a2 := E.square_dev
  have e : (E.Q - 1) ^ 2 = E.Q ^ 2 - 2 * E.Q + 1 := by ring
  linarith

/-- One round of the bootstrap for `x`. -/
theorem x_round (h : η ≤ 1 / 10 ^ 6) {Q₀ y X : ℝ} (hQ₀ : E.Q ≤ Q₀) (hX : 0 < X)
    (hy : 1 / 10 ^ 6 * (2 * Q₀ + 3200 / 81 * Q₀ ^ 2) ≤ y)
    (hXK : 320000 / 6561 * (2 / 6561 * Q₀ ^ 2) ^ 2 * (y + X) ^ 2 ≤ X ^ 3) :
    E.x ≤ X ∧ (E.Q - 1) ^ 2 ≤ y + X := by
  have hQ := E.Q_pos
  have hq := E.q_pos
  have h0 := E.eta_nonneg
  have hx := E.x_nonneg
  have hQ2 : E.Q ^ 2 ≤ Q₀ ^ 2 := pow_le_pow_left₀ hQ.le hQ₀ 2
  have b1 : η * E.Q ≤ 1 / 10 ^ 6 * Q₀ := mul_le_mul h hQ₀ hQ.le (by norm_num)
  have b2 : η * E.Q ^ 2 ≤ 1 / 10 ^ 6 * Q₀ ^ 2 := mul_le_mul h hQ2 hq.le (by norm_num)
  have g := E.gradient'
  have hy0 : 0 ≤ y := le_trans (by have := hQ.trans_le hQ₀; positivity) hy
  have hJ : E.J ≤ y + E.x := by nlinarith [sq_nonneg (E.Q - 1)]
  have hP : E.Q ^ 2 * E.J ≤ Q₀ ^ 2 * (y + E.x) :=
    mul_le_mul hQ2 hJ E.J_nonneg (by positivity)
  have i := (E.iso_large (E.half_le_m h)).trans (E.iso_rhs h hP)
  have hxX : E.x ≤ X := by
    refine cubic_bound (K := 320000 / 6561 * (2 / 6561 * Q₀ ^ 2) ^ 2) hX hy0 (by positivity) ?_ hXK
    have e : 320000 / 6561 * (2 / 6561 * Q₀ ^ 2) ^ 2 * (y + E.x) ^ 2
        = 320000 / 6561 * (2 / 6561 * (Q₀ ^ 2 * (y + E.x))) ^ 2 := by ring
    rw [e]
    linarith
  refine ⟨hxX, ?_⟩
  have := E.J_nonneg
  linarith

/-- (3.10) -/
theorem x_le_and_Q (h : η ≤ 1 / 10 ^ 6) :
    E.x ≤ 3 / 10 ^ 5 ∧ 9914 / 10000 ≤ E.Q ∧ E.Q ≤ 10086 / 10000 := by
  have hQ := E.Q_pos
  have r0 : E.Q ≤ 12125 / 10000 := by
    have := E.q_le_m h
    have := E.m_le_one
    nlinarith
  have r1 := (E.x_round h (y := 606 / 10 ^ 7) (X := 5 / 10 ^ 5) r0
    (by norm_num) (by norm_num) (by norm_num)).2
  have r2 : E.Q ≤ 10106 / 10000 := by nlinarith
  obtain ⟨r3, r4⟩ := E.x_round h (y := 424 / 10 ^ 7) (X := 3 / 10 ^ 5) r2
    (by norm_num) (by norm_num) (by norm_num)
  exact ⟨r3, by nlinarith, by nlinarith⟩

/-- (3.11): `∫ (u - √6)² ≤ 5.5 · 10⁻⁴`. -/
theorem S_small (h : η ≤ 1 / 10 ^ 6) : E.S ≤ 55 / 10 ^ 5 := by
  obtain ⟨hx, hQ1, hQ2⟩ := E.x_le_and_Q h
  have h0 := E.eta_nonneg
  have hx0 := E.x_nonneg
  have hQ := E.Q_pos
  have e : 6 * η ^ 2 + 6 * (1 + η) * (4802 / 81 * η * E.Q ^ 2 + E.x) / E.Q
      = 6 * η ^ 2 + 6 * (1 + η) * (4802 / 81 * (η * E.Q) + E.x / E.Q) := by
    field_simp
  have b1 : η * E.Q ≤ 1 / 10 ^ 6 * (10086 / 10000) := mul_le_mul h hQ2 hQ.le (by norm_num)
  have b2 : E.x / E.Q ≤ 3 / 10 ^ 5 / (9914 / 10000) := div_le_div₀ (by norm_num) hx (by norm_num) hQ1
  have b3 : 0 ≤ E.x / E.Q := by positivity
  have b4 : 0 ≤ η * E.Q := by positivity
  have b5 : (1 + η) * (4802 / 81 * (η * E.Q) + E.x / E.Q)
      ≤ (1 + 1 / 10 ^ 6) * (4802 / 81 * (1 / 10 ^ 6 * (10086 / 10000)) + 3 / 10 ^ 5 / (9914 / 10000)) :=
    mul_le_mul (by linarith) (by linarith) (by positivity) (by norm_num)
  have b6 : η ^ 2 ≤ (1 / 10 ^ 6) ^ 2 := pow_le_pow_left₀ h0 h 2
  have := E.S_le
  rw [e] at this
  norm_num at b5 b6 ⊢
  linarith

theorem s_le : E.s ≤ 24495 / 10000 := by
  have := E.s_sq
  have := E.s_pos
  nlinarith

/-- Bounds for `Vol S⁴ / Vol g`. -/
theorem ratio_bounds (h : η ≤ 1 / 10 ^ 6) :
    3 ≤ 1 + 2 * (1 + η) ^ 2 ∧ 1 + 2 * (1 + η) ^ 2 ≤ 300001 / 100000 := by
  have h0 := E.eta_nonneg
  constructor <;> nlinarith

/-- `max |W⁺| ≤ 2.9`. -/
theorem U_le (h : η ≤ 1 / 10 ^ 6) : E.U ≤ 29 / 10 := by
  obtain ⟨l1, l2⟩ := E.ratio_bounds h
  have hs := E.s_pos
  have hU : 0 < E.U := hs.trans_le E.s_le_U
  have hS := E.S_small h
  set Λ := 1 + 2 * (1 + η) ^ 2 with hΛ
  have hΛ0 : 0 < Λ := by linarith
  have hL : 0 < E.s / (2 * Λ * E.U) := by positivity
  have hL6 : E.s / (2 * Λ * E.U) ≤ 1 / 6 := by
    rw [div_le_iff₀ (by positivity)]
    have : 3 * E.U ≤ Λ * E.U := mul_le_mul_of_nonneg_right l1 hU.le
    linarith [E.s_le_U]
  have e1 : Λ * E.U * (E.s / (2 * Λ * E.U)) = E.s / 2 := by field_simp
  have key := E.mean_U _ hL (by linarith) (by rw [e1]; linarith)
  rw [e1] at key
  have e2 : (1 - E.s / 2 / E.s) ^ 2 = 1 / 4 := by field_simp; norm_num
  rw [e2] at key
  have e3 : (E.s / (2 * Λ * E.U)) ^ 2 = 3 / 2 / (Λ * E.U) ^ 2 := by
    rw [div_pow, E.s_sq]; field_simp; norm_num
  set L := E.s / (2 * Λ * E.U)
  have k1 : 3 / 4 * L ^ 2 * (7 / 9) * (E.U - E.s) ^ 2 * (1 / 4) ≤ E.S := by
    refine le_trans ?_ key
    have : (7 / 9 : ℝ) ≤ 1 - 4 * L / 3 := by linarith
    gcongr
  rw [e3] at k1
  have k2 : 7 / 32 * (E.U - E.s) ^ 2 ≤ E.S * (Λ * E.U) ^ 2 := by
    have p : 0 < (Λ * E.U) ^ 2 := by positivity
    have : 3 / 4 * (3 / 2 / (Λ * E.U) ^ 2) * (7 / 9) * (E.U - E.s) ^ 2 * (1 / 4)
        = 7 / 32 * (E.U - E.s) ^ 2 / (Λ * E.U) ^ 2 := by ring
    rw [this, div_le_iff₀ p] at k1
    exact k1
  have k3 : E.S * (Λ * E.U) ^ 2 ≤ 55 / 10 ^ 5 * (300001 / 100000 * E.U) ^ 2 := by
    have : (Λ * E.U) ^ 2 ≤ (300001 / 100000 * E.U) ^ 2 :=
      pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_right l2 hU.le) 2
    exact mul_le_mul hS this (by positivity) (by norm_num)
  have k4 : (E.U - E.s) ^ 2 ≤ (1505 / 10000 * E.U) ^ 2 := by nlinarith [sq_nonneg E.U]
  have k5 : E.U - E.s ≤ 1505 / 10000 * E.U := le_of_sq_le_sq k4 (by positivity)
  linarith [E.s_le]

/-- (3.13): `∫ |∇W⁺|² ≤ 5.6 · 10⁻³`. -/
theorem I_small (h : η ≤ 1 / 10 ^ 6) : E.I ≤ 56 / 10 ^ 4 := by
  have h0 := E.eta_nonneg
  have hS := E.S_small h
  have hU := E.U_le h
  have hs := E.s_pos
  have hs' := E.s_le
  have hU0 : 0 < E.U := hs.trans_le E.s_le_U
  have a1 : E.s * E.U ≤ 24495 / 10000 * (29 / 10) := mul_le_mul hs' hU hU0.le (by norm_num)
  have a2 : E.s * E.U * E.S ≤ 24495 / 10000 * (29 / 10) * (55 / 10 ^ 5) :=
    (mul_le_mul_of_nonneg_left hS (by positivity)).trans
      (mul_le_mul_of_nonneg_right a1 (by norm_num))
  have a3 : η ^ 2 ≤ (1 / 10 ^ 6) ^ 2 := pow_le_pow_left₀ h0 h 2
  have := E.I_le
  norm_num at a2 a3 ⊢
  linarith

/-- `max |∇W⁺|² ≤ 31`. -/
theorem Z_le (h : η ≤ 1 / 10 ^ 6) : E.Z ≤ 31 := by
  obtain ⟨l1, l2⟩ := E.ratio_bounds h
  have hI := E.I_small h
  have hs := E.s_pos
  have hs' := E.s_le
  have hU := E.U_le h
  have hU0 : 0 < E.U := hs.trans_le E.s_le_U
  have hZ := E.Z_nonneg
  have k1 : (2 * E.s + 451 / 100) * E.U ≤ (2 * (24495 / 10000) + 451 / 100) * (29 / 10) :=
    mul_le_mul (by linarith) hU hU0.le (by norm_num)
  have key := E.mean_Z (243 / 5) (137 / 5000) (by norm_num) (by linarith) (by norm_num) (by norm_num)
  have k2 : (3341 / 10000 : ℝ) ≤ 1 - (1 + 2 * (1 + η) ^ 2) * (243 / 5) * (137 / 5000) / 6 := by
    linarith
  have k3 : 3 / 4 * (137 / 5000 : ℝ) ^ 2 * (1 - 4 * (137 / 5000) / 3) * E.Z * (3341 / 10000)
      ≤ E.I := by
    refine le_trans ?_ key
    have : (0 : ℝ) ≤ 3 / 4 * (137 / 5000 : ℝ) ^ 2 * (1 - 4 * (137 / 5000) / 3) * E.Z := by
      have : (0 : ℝ) ≤ 3 / 4 * (137 / 5000 : ℝ) ^ 2 * (1 - 4 * (137 / 5000) / 3) := by norm_num
      exact mul_nonneg this hZ
    exact mul_le_mul_of_nonneg_left k2 this
  norm_num at k3 hI
  linarith

/-- The inequalities contradict each other if `η ≤ 10⁻⁶`. -/
theorem false_of_eta_le (h : η ≤ 1 / 10 ^ 6) : False := by
  obtain ⟨hx, hQ1, hQ2⟩ := E.x_le_and_Q h
  have h0 := E.eta_nonneg
  have hx0 := E.x_nonneg
  have hQ := E.Q_pos
  have hS := E.S_small h
  have lo := E.D_ge 31 (by norm_num) (E.Z_le h)
  have b1 : η * E.Q ≤ 1 / 10 ^ 6 * (10086 / 10000) := mul_le_mul h hQ2 hQ.le (by norm_num)
  have b2 : E.x / E.Q ≤ 3 / 10 ^ 5 / (9914 / 10000) := div_le_div₀ (by norm_num) hx (by norm_num) hQ1
  have b3 : (1 + η) * (E.x / E.Q) ≤ (1 + 1 / 10 ^ 6) * (3 / 10 ^ 5 / (9914 / 10000)) :=
    mul_le_mul (by linarith) b2 (by positivity) (by norm_num)
  have up := E.D_le
  have e : 3 * η * E.Q * (25 / 9) + 6 * (1 + η) * (27 / 125) * E.x / E.Q
      = 25 / 3 * (η * E.Q) + 162 / 125 * ((1 + η) * (E.x / E.Q)) := by ring
  norm_num at lo b1 b3
  linarith

end Estimates

/-- If the estimates hold, then `η > 10⁻⁶`. -/
theorem eta_gt {η : ℝ} (E : Estimates η) : 1 / 10 ^ 6 < η :=
  not_le.1 E.false_of_eta_le

/-- **Theorem 1, numerical part.** Here `V` is the volume of `g` and `V₀` is the volume of the round
sphere, so `hη` is equation (2.2). If the estimates hold, then `V < (1/3 - 4 · 10⁻⁷) V₀`. -/
theorem volume_gap {η V V₀ : ℝ} (E : Estimates η) (hV : 0 < V)
    (hη : V₀ = (1 + 2 * (1 + η) ^ 2) * V) : V < (1 / 3 - 4 / 10 ^ 7) * V₀ := by
  have h := eta_gt E
  have h1 : 3 + 4 / 10 ^ 6 < 1 + 2 * (1 + η) ^ 2 := by nlinarith
  have h2 : (3 + 4 / 10 ^ 6) * V < V₀ := by rw [hη]; exact mul_lt_mul_of_pos_right h1 hV
  norm_num at h2 ⊢
  linarith

/-- A sanity check: the list of estimates is not contradictory in itself. It can be satisfied by some
numbers for `η = 1`. -/
theorem estimates_one : Nonempty (Estimates 1) :=
  ⟨{ eta_nonneg := by norm_num
     s := √6
     s_pos := by positivity
     s_sq := Real.sq_sqrt (by norm_num)
     Q := 1
     Q_pos := one_pos
     H := 1
     H_nonneg := zero_le_one
     J := 0
     J_nonneg := le_rfl
     m := 1
     m_le_one := le_rfl
     x := 0
     x_nonneg := le_rfl
     split := by norm_num
     gradient := by norm_num
     square_dev := by norm_num
     iso_small := by norm_num
     iso_large := by norm_num
     S := 6
     S_le := by norm_num
     U := √6
     s_le_U := le_rfl
     mean_U := by intro L _ _ _; simp
     Z := 0
     Z_nonneg := le_rfl
     I := 0
     I_le := by positivity
     mean_Z := by intro k L _ _ _ _; simp
     D := 2
     D_ge := by
       intro N hN _
       have h1 : 729 / (640 * N ^ 2) ≤ 2 := by
         rw [div_le_iff₀ (by positivity)]; nlinarith
       have h2 : 1 - 45 / (56 * N) ≤ 1 := by
         have : 0 ≤ 45 / (56 * N) := by positivity
         linarith
       calc 729 / (640 * N ^ 2) * (1 - 45 / (56 * N)) ≤ 729 / (640 * N ^ 2) * 1 :=
             mul_le_mul_of_nonneg_left h2 (by positivity)
         _ ≤ 2 := by linarith
     D_le := by norm_num }⟩

end EinsteinS4
