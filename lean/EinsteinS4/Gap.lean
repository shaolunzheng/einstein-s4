module

public import EinsteinS4.Algebra
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Tactic.IntervalCases

/-!
# The numerical part of the gap theorem

Let `g` be an Einstein metric with `Ric g = 3 g` on a closed oriented 4-manifold `M`, and suppose
that `W⁺` is not identically zero and that its largest eigenvalue is not simple at some point. The
paper derives a list of inequalities by analysis on `M`. The structure `Estimates η ν` below is this
list. The main theorem of this file says that the inequalities contradict each other if
`η ≤ (3 d - 1) · 10⁻⁷`, where `d = 2 χ(M) + 3 τ(M)` is between `1` and `12`.

Lean checks the step from the inequalities to the bound. It does **not** check the inequalities
themselves: they rest on Riemannian geometry that is not available in Mathlib.

Notation, as in the paper: integrals over `M` are averages, `u = |W⁺|` is the norm of the self-dual
Weyl curvature, `∫ u² = 6 (1 + η)²`, `ν = Vol S⁴ / Vol g`, `ψ = u^(1/3) / c` with a constant `c`, and
`O` is the set of trace-free symmetric matrices with eigenvalues `-1, -1, 2`.
-/

@[expose] public section

namespace EinsteinS4

/-- The analytic input. The numbers in brackets are the equation numbers of the paper. -/
structure Estimates (η ν : ℝ) where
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
  mean_U : ∀ L : ℝ, 0 < L → L ≤ 1 / 2 → ν * U * L ≤ s →
    3 / 4 * L ^ 2 * (1 - 4 * L / 3) * (U - s) ^ 2 * (1 - ν * U * L / s) ^ 2 ≤ S
  /-- `Z = max |∇W⁺|²` -/
  Z : ℝ
  Z_nonneg : 0 ≤ Z
  /-- `I = ∫ |∇W⁺|²` -/
  I : ℝ
  /-- (3.13), without the last inequality -/
  I_le : I ≤ s * U * S + 3 * S + 36 * η + 18 * η ^ 2
  /-- (3.14): mean value inequality for `Z - |∇W⁺|²` -/
  mean_Z : ∀ k L : ℝ, 0 ≤ k → 2 * ((2 * s + 451 / 100) * U - 3) ≤ k → 0 < L → L ≤ 1 / 2 →
    3 / 4 * L ^ 2 * (1 - 4 * L / 3) * Z * (1 - ν * k * L / 6) ≤ I
  /-- `D = ∫ dist(W⁺, O)²` -/
  D : ℝ
  /-- (3.15): the lower bound that comes from a point with a multiple largest eigenvalue -/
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

variable {η ν : ℝ} (E : Estimates η ν)

include E

theorem q_pos : 0 < E.Q ^ 2 := pow_pos E.Q_pos 2

theorem q_le_m (h : η ≤ 4 / 10 ^ 6) : E.Q ^ 2 ≤ 147 / 100 * E.m := by
  have hq := E.q_pos
  have h1 : η * E.Q ^ 2 ≤ 4 / 10 ^ 6 * E.Q ^ 2 := mul_le_mul_of_nonneg_right h hq.le
  have := E.split
  have e : (11 / 10 : ℝ) ^ 4 * (E.m + 2 * η * E.Q ^ 2 / (6561 / 1000000))
      + 2 * η * E.Q ^ 2 / (1 - 3 / 5) ^ 2 + 2 * η * E.Q ^ 2 / (1 / 10) ^ 2
      = 14641 / 10000 * E.m + (14641 / 10000 * 2 * (1000000 / 6561) + 25 / 2 + 200)
        * (η * E.Q ^ 2) := by ring
  rw [e] at this
  linarith

/-- The right side of both isoperimetric inequalities, for a bound `P` of `Q² J`. -/
theorem iso_rhs {e : ℝ} (h : η ≤ e) {P : ℝ} (hP : E.Q ^ 2 * E.J ≤ P) :
    (2 * η * E.Q ^ 2 * E.J / (6561 / 1000000)) ^ 2 ≤ (2000000 / 6561 * e * P) ^ 2 := by
  have h0 := E.eta_nonneg
  have hq := E.q_pos
  have hJ := E.J_nonneg
  have h1 : 0 ≤ E.Q ^ 2 * E.J := by positivity
  have h2 : η * (E.Q ^ 2 * E.J) ≤ e * P := mul_le_mul h hP h1 (h0.trans h)
  refine pow_le_pow_left₀ (by positivity) ?_ 2
  have : 2 * η * E.Q ^ 2 * E.J / (6561 / 1000000)
      = 2000000 / 6561 * (η * (E.Q ^ 2 * E.J)) := by ring
  rw [this]; linarith

/-- The function `ψ` exceeds `9/10` on at least half of the manifold. -/
theorem half_le_m (h : η ≤ 4 / 10 ^ 6) : 1 / 2 ≤ E.m := by
  by_contra hm
  push Not at hm
  have hQ := E.Q_pos
  have hq := E.q_pos
  have h1 : η * E.Q ^ 2 ≤ 4 / 10 ^ 6 * E.Q ^ 2 := mul_le_mul_of_nonneg_right h hq.le
  have h2 := E.q_le_m h
  have mp : 0 < E.m := by linarith
  have hJ : E.J ≤ 21 / 10 * E.Q := by
    have a1 := E.gradient
    have a2 := E.H_nonneg
    have a3 : η * E.Q ≤ 4 / 10 ^ 6 * E.Q := mul_le_mul_of_nonneg_right h hQ.le
    linarith
  have hP : E.Q ^ 2 * E.J ≤ E.Q ^ 2 * (21 / 10 * E.Q) := mul_le_mul_of_nonneg_left hJ hq.le
  have h3 := (E.iso_small hm).trans (E.iso_rhs h hP)
  have e1 : (2000000 / 6561 * (4 / 10 ^ 6) * (E.Q ^ 2 * (21 / 10 * E.Q))) ^ 2
      = (168 / 65610) ^ 2 * (E.Q ^ 2) ^ 3 := by ring
  have h4 : (E.Q ^ 2) ^ 3 ≤ (147 / 100 * E.m) ^ 3 := pow_le_pow_left₀ hq.le h2 3
  have h5 : 998 / 1000 * E.m ≤ E.m - 2 * η * E.Q ^ 2 / (6561 / 1000000) := by
    have : 2 * η * E.Q ^ 2 / (6561 / 1000000) = 2000000 / 6561 * (η * E.Q ^ 2) := by ring
    rw [this]; linarith
  have h6 : (998 / 1000 * E.m) ^ 3 ≤ (E.m - 2 * η * E.Q ^ 2 / (6561 / 1000000)) ^ 3 :=
    pow_le_pow_left₀ (by positivity) h5 3
  have m3 : 0 < E.m ^ 3 := pow_pos mp 3
  rw [e1] at h3
  have e2 : (998 / 1000 * E.m) ^ 3 = (998 / 1000) ^ 3 * E.m ^ 3 := by ring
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
theorem x_round {e : ℝ} (h : η ≤ e) (he : e ≤ 4 / 10 ^ 6) {Q₀ y X : ℝ} (hQ₀ : E.Q ≤ Q₀)
    (hX : 0 < X) (hy : e * (2 * Q₀ + 3200 / 81 * Q₀ ^ 2) ≤ y)
    (hXK : 320000 / 6561 * (2000000 / 6561 * e * Q₀ ^ 2) ^ 2 * (y + X) ^ 2 ≤ X ^ 3) :
    E.x ≤ X ∧ (E.Q - 1) ^ 2 ≤ y + X := by
  have hQ := E.Q_pos
  have hq := E.q_pos
  have h0 := E.eta_nonneg
  have he0 : 0 ≤ e := h0.trans h
  have hx := E.x_nonneg
  have hQ2 : E.Q ^ 2 ≤ Q₀ ^ 2 := pow_le_pow_left₀ hQ.le hQ₀ 2
  have b1 : η * E.Q ≤ e * Q₀ := mul_le_mul h hQ₀ hQ.le he0
  have b2 : η * E.Q ^ 2 ≤ e * Q₀ ^ 2 := mul_le_mul h hQ2 hq.le he0
  have g := E.gradient'
  have hy0 : 0 ≤ y := le_trans (by have := hQ.trans_le hQ₀; positivity) hy
  have hJ : E.J ≤ y + E.x := by nlinarith [sq_nonneg (E.Q - 1)]
  have hP : E.Q ^ 2 * E.J ≤ Q₀ ^ 2 * (y + E.x) :=
    mul_le_mul hQ2 hJ E.J_nonneg (by positivity)
  have i := (E.iso_large (E.half_le_m (h.trans he))).trans (E.iso_rhs h hP)
  have hxX : E.x ≤ X := by
    refine cubic_bound (K := 320000 / 6561 * (2000000 / 6561 * e * Q₀ ^ 2) ^ 2) hX hy0
      (by positivity) ?_ hXK
    have e1 : 320000 / 6561 * (2000000 / 6561 * e * Q₀ ^ 2) ^ 2 * (y + E.x) ^ 2
        = 320000 / 6561 * (2000000 / 6561 * e * (Q₀ ^ 2 * (y + E.x))) ^ 2 := by ring
    rw [e1]
    linarith
  refine ⟨hxX, ?_⟩
  have := E.J_nonneg
  linarith

/-- The first round of the bootstrap, the same for all `d`. -/
theorem Q_le (h : η ≤ 4 / 10 ^ 6) : E.Q ≤ 10255 / 10000 := by
  have hQ := E.Q_pos
  have r0 : E.Q ≤ 12125 / 10000 := by
    have := E.q_le_m h
    have := E.m_le_one
    nlinarith
  have r1 := (E.x_round h le_rfl (y := 243 / 10 ^ 6) (X := 403 / 10 ^ 6) r0
    (by norm_num) (by norm_num) (by norm_num)).2
  nlinarith

theorem s_le : E.s ≤ 24495 / 10000 := by
  have := E.s_sq
  have := E.s_pos
  nlinarith

/-- The chain of estimates in Section 3, with the constants as parameters. In the application,
`e` is the bound for `η`, `n` for `ν`, `X` for `x`, `q` for `|Q - 1|`, `S₀` for `∫ (u - √6)²`,
`U₀` for `max u`, `I₀` for `∫ |∇W⁺|²`, and `N` for `max |∇W⁺|²`. -/
theorem false_of_constants {d e n y X q S₀ ρ U₀ I₀ k L N : ℝ}
    (hη : η ≤ e) (hν1 : 12 ≤ ν * d) (hν2 : ν ≤ n)
    (he : e ≤ 4 / 10 ^ 6) (hd0 : 0 < d) (hd : d ≤ 12)
    (hX : 0 < X) (hy : e * (2 * (10255 / 10000) + 3200 / 81 * (10255 / 10000) ^ 2) ≤ y)
    (hXK : 320000 / 6561 * (2000000 / 6561 * e * (10255 / 10000) ^ 2) ^ 2 * (y + X) ^ 2 ≤ X ^ 3)
    (hq0 : 0 ≤ q) (hq1 : q < 1) (hq : y + X ≤ q ^ 2)
    (hS₀ : 6 * e ^ 2 + 6 * ((1 + e) * (4802 / 81 * (e * (1 + q)) + X / (1 - q))) ≤ S₀)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hρ : 32 / 9 * S₀ * n ^ 2 ≤ ρ ^ 2 * (1 - d / 18))
    (hU₀ : 24495 / 10000 ≤ (1 - ρ) * U₀)
    (hI₀ : 24495 / 10000 * U₀ * S₀ + 3 * S₀ + 36 * e + 18 * e ^ 2 ≤ I₀)
    (hk : 2 * ((2 * (24495 / 10000) + 451 / 100) * U₀ - 3) ≤ k) (hk0 : 0 ≤ k)
    (hL0 : 0 < L) (hL : L ≤ 1 / 2)
    (hN1 : 1 ≤ N) (hN0 : 0 < 3 / 4 * L ^ 2 * (1 - 4 * L / 3) * (1 - n * k * L / 6))
    (hN : I₀ ≤ 3 / 4 * L ^ 2 * (1 - 4 * L / 3) * (1 - n * k * L / 6) * N)
    (hfin : S₀ + 25 / 3 * (e * (1 + q)) + 162 / 125 * ((1 + e) * (X / (1 - q)))
      < 729 / (640 * N ^ 2) * (1 - 45 / (56 * N))) : False := by
  have h0 := E.eta_nonneg
  have he0 : 0 ≤ e := h0.trans hη
  have hx0 := E.x_nonneg
  have hQ := E.Q_pos
  have hs := E.s_pos
  have hs' := E.s_le
  have hU : 0 < E.U := hs.trans_le E.s_le_U
  have hν0 : 0 < ν := by
    by_contra hneg
    push Not at hneg
    nlinarith [mul_nonneg (neg_nonneg.2 hneg) hd0.le]
  have hn0 : 0 < n := hν0.trans_le hν2
  -- `x` and `Q`
  obtain ⟨hx, hQq⟩ := E.x_round hη he (E.Q_le (hη.trans he)) hX hy hXK
  have hQabs : |E.Q - 1| ≤ q := abs_le_of_sq_le_sq (hQq.trans hq) hq0
  obtain ⟨hQ1, hQ2⟩ := abs_le.1 hQabs
  have b1 : η * E.Q ≤ e * (1 + q) := mul_le_mul hη (by linarith) hQ.le he0
  have b2 : E.x / E.Q ≤ X / (1 - q) := div_le_div₀ hX.le hx (by linarith) (by linarith)
  have b3 : 0 ≤ E.x / E.Q := by positivity
  have b4 : 0 ≤ η * E.Q := by positivity
  -- `S`
  have hS : E.S ≤ S₀ := by
    have e1 : 6 * η ^ 2 + 6 * (1 + η) * (4802 / 81 * η * E.Q ^ 2 + E.x) / E.Q
        = 6 * η ^ 2 + 6 * ((1 + η) * (4802 / 81 * (η * E.Q) + E.x / E.Q)) := by
      field_simp
    have b5 : (1 + η) * (4802 / 81 * (η * E.Q) + E.x / E.Q)
        ≤ (1 + e) * (4802 / 81 * (e * (1 + q)) + X / (1 - q)) :=
      mul_le_mul (by linarith) (by linarith) (by positivity) (by linarith)
    have b6 : η ^ 2 ≤ e ^ 2 := pow_le_pow_left₀ h0 hη 2
    have := E.S_le
    rw [e1] at this
    linarith
  have hS₀0 : 0 ≤ S₀ := by
    have : 0 ≤ X / (1 - q) := div_nonneg hX.le (by linarith)
    refine le_trans ?_ hS₀
    positivity
  -- `U`
  have hUU : E.U ≤ U₀ := by
    have hLp : 0 < E.s / (2 * ν * E.U) := by positivity
    have hLd : E.s / (2 * ν * E.U) ≤ d / 24 := by
      rw [div_le_iff₀ (by positivity)]
      have : 12 * E.U ≤ ν * d * E.U := mul_le_mul_of_nonneg_right hν1 hU.le
      have e1 : d / 24 * (2 * ν * E.U) = ν * d * E.U / 12 := by ring
      rw [e1]
      linarith [E.s_le_U]
    have e1 : ν * E.U * (E.s / (2 * ν * E.U)) = E.s / 2 := by field_simp
    have key := E.mean_U _ hLp (by linarith) (by rw [e1]; linarith)
    rw [e1] at key
    have e2 : (1 - E.s / 2 / E.s) ^ 2 = 1 / 4 := by field_simp; norm_num
    rw [e2] at key
    have e3 : (E.s / (2 * ν * E.U)) ^ 2 = 3 / 2 / (ν * E.U) ^ 2 := by
      rw [div_pow, E.s_sq]; field_simp; norm_num
    set L' := E.s / (2 * ν * E.U)
    have hd18 : 0 < 1 - d / 18 := by linarith
    have k1 : 3 / 4 * L' ^ 2 * (1 - d / 18) * (E.U - E.s) ^ 2 * (1 / 4) ≤ E.S := by
      refine le_trans ?_ key
      have : 1 - d / 18 ≤ 1 - 4 * L' / 3 := by linarith
      gcongr
    rw [e3] at k1
    have p : 0 < (ν * E.U) ^ 2 := by positivity
    have k2 : 9 / 32 * (1 - d / 18) * (E.U - E.s) ^ 2 ≤ E.S * (ν * E.U) ^ 2 := by
      have : 3 / 4 * (3 / 2 / (ν * E.U) ^ 2) * (1 - d / 18) * (E.U - E.s) ^ 2 * (1 / 4)
          = 9 / 32 * (1 - d / 18) * (E.U - E.s) ^ 2 / (ν * E.U) ^ 2 := by ring
      rw [this, div_le_iff₀ p] at k1
      exact k1
    have k3 : E.S * (ν * E.U) ^ 2 ≤ S₀ * (n * E.U) ^ 2 :=
      mul_le_mul hS (pow_le_pow_left₀ (by positivity)
        (mul_le_mul_of_nonneg_right hν2 hU.le) 2) p.le hS₀0
    have k4 : (1 - d / 18) * (E.U - E.s) ^ 2 ≤ (1 - d / 18) * (ρ * E.U) ^ 2 := by
      have : 32 / 9 * S₀ * n ^ 2 * E.U ^ 2 ≤ ρ ^ 2 * (1 - d / 18) * E.U ^ 2 :=
        mul_le_mul_of_nonneg_right hρ (by positivity)
      have e4 : S₀ * (n * E.U) ^ 2 = 9 / 32 * (32 / 9 * S₀ * n ^ 2 * E.U ^ 2) := by ring
      have e5 : (1 - d / 18) * (ρ * E.U) ^ 2 = ρ ^ 2 * (1 - d / 18) * E.U ^ 2 := by ring
      rw [e4] at k3
      rw [e5]
      linarith
    have k5 : (E.U - E.s) ^ 2 ≤ (ρ * E.U) ^ 2 := le_of_mul_le_mul_left k4 hd18
    have k6 : E.U - E.s ≤ ρ * E.U := le_of_sq_le_sq k5 (by positivity)
    have k7 : (1 - ρ) * E.U ≤ (1 - ρ) * U₀ := by linarith
    exact le_of_mul_le_mul_left k7 (by linarith)
  have hU₀0 : 0 < U₀ := hU.trans_le hUU
  -- `I`
  have hI : E.I ≤ I₀ := by
    have a1 : E.s * E.U ≤ 24495 / 10000 * U₀ := mul_le_mul hs' hUU hU.le (by norm_num)
    have a2 : E.s * E.U * E.S ≤ 24495 / 10000 * U₀ * S₀ :=
      (mul_le_mul_of_nonneg_left hS (by positivity)).trans (mul_le_mul_of_nonneg_right a1 hS₀0)
    have a3 : η ^ 2 ≤ e ^ 2 := pow_le_pow_left₀ h0 hη 2
    have := E.I_le
    linarith
  -- `Z`
  have hZ : E.Z ≤ N := by
    have k1 : (2 * E.s + 451 / 100) * E.U ≤ (2 * (24495 / 10000) + 451 / 100) * U₀ :=
      mul_le_mul (by linarith) hUU hU.le (by norm_num)
    have key := E.mean_Z k L hk0 (by linarith) hL0 hL
    have k2 : 1 - n * k * L / 6 ≤ 1 - ν * k * L / 6 := by
      have : ν * (k * L) ≤ n * (k * L) := mul_le_mul_of_nonneg_right hν2 (by positivity)
      linarith
    have c0 : 0 ≤ 3 / 4 * L ^ 2 * (1 - 4 * L / 3) := mul_nonneg (by positivity) (by linarith)
    have k3 : 3 / 4 * L ^ 2 * (1 - 4 * L / 3) * E.Z * (1 - n * k * L / 6) ≤ E.I :=
      (mul_le_mul_of_nonneg_left k2 (mul_nonneg c0 E.Z_nonneg)).trans key
    have k4 : 3 / 4 * L ^ 2 * (1 - 4 * L / 3) * (1 - n * k * L / 6) * E.Z
        ≤ 3 / 4 * L ^ 2 * (1 - 4 * L / 3) * (1 - n * k * L / 6) * N := by linarith
    exact le_of_mul_le_mul_left k4 hN0
  -- conclusion
  have lo := E.D_ge N hN1 hZ
  have up := E.D_le
  have b7 : (1 + η) * (E.x / E.Q) ≤ (1 + e) * (X / (1 - q)) :=
    mul_le_mul (by linarith) b2 b3 (by linarith)
  have e1 : 3 * η * E.Q * (25 / 9) + 6 * (1 + η) * (27 / 125) * E.x / E.Q
      = 25 / 3 * (η * E.Q) + 162 / 125 * ((1 + η) * (E.x / E.Q)) := by ring
  linarith

end Estimates

/-- **Proposition 3.1, numerical part.** Let `d = 2 χ(M) + 3 τ(M)`, so that `ν d = 4 + 8 (1 + η)²` by
equation (2.2). If the estimates hold and `1 ≤ d ≤ 12`, then `η > (3 d - 1) · 10⁻⁷`. The constants
in the twelve cases are the rows of Table 1 of the paper. -/
theorem eta_gt {η ν : ℝ} (E : Estimates η ν) {d : ℕ} (hd1 : 1 ≤ d) (hd2 : d ≤ 12)
    (hν : ν * d = 4 + 8 * (1 + η) ^ 2) : (3 * d - 1 : ℝ) / 10 ^ 7 < η := by
  by_contra h
  push Not at h
  have h0 := E.eta_nonneg
  have hη : η ≤ 4 / 10 ^ 6 := by
    have : (d : ℝ) ≤ 12 := by exact_mod_cast hd2
    refine h.trans ?_
    rw [div_le_div_iff₀ (by norm_num) (by norm_num)]
    norm_num
    linarith
  have h1 : 12 ≤ ν * d := by rw [hν]; nlinarith
  have h2 : ν * d ≤ 12 + 17 * η := by rw [hν]; nlinarith
  clear hν
  interval_cases d
  · exact E.false_of_constants (d := 1) (e := 1 / 5000000) (n := 60000017 / 5000000) (y := 109 / 12500000)
      (X := 303 / 100000000) (q := 7 / 2000) (S₀ := 897 / 10000000) (ρ := 5513 / 25000)
      (U₀ := 3143 / 1000) (I₀ := 967 / 1000000) (k := 1063 / 20) (L := 63 / 10000) (N := 496 / 5)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 2) (e := 1 / 2000000) (n := 24000017 / 4000000) (y := 109 / 5000000)
      (X := 111 / 10000000) (q := 29 / 5000) (S₀ := 123 / 500000) (ρ := 9411 / 50000)
      (U₀ := 1509 / 500) (I₀ := 129 / 50000) (k := 254 / 5) (L := 131 / 10000) (N := 61)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 3) (e := 1 / 1250000) (n := 15000017 / 3750000) (y := 349 / 10000000)
      (X := 109 / 5000000) (q := 19 / 2500) (S₀ := 419 / 1000000) (ρ := 16913 / 100000)
      (U₀ := 2949 / 1000) (I₀ := 27 / 6250) (k := 99 / 2) (L := 201 / 10000) (N := 218 / 5)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 4) (e := 11 / 10000000) (n := 120000187 / 40000000) (y := 3 / 62500)
      (X := 173 / 5000000) (q := 91 / 10000) (S₀ := 121 / 200000) (ρ := 7889 / 50000)
      (U₀ := 2909 / 1000) (I₀ := 617 / 100000) (k := 195 / 4) (L := 17 / 625) (N := 343 / 10)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 5) (e := 7 / 5000000) (n := 60000119 / 25000000) (y := 611 / 10000000)
      (X := 493 / 10000000) (q := 11 / 1000) (S₀ := 803 / 1000000) (ρ := 1509 / 10000)
      (U₀ := 577 / 200) (I₀ := 407 / 50000) (k := 4829 / 100) (L := 171 / 5000) (N := 287 / 10)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 6) (e := 17 / 10000000) (n := 120000289 / 60000000) (y := 371 / 5000000)
      (X := 657 / 10000000) (q := 3 / 250) (S₀ := 51 / 50000) (ρ := 461 / 3125)
      (U₀ := 1437 / 500) (I₀ := 13 / 1250) (k := 4809 / 100) (L := 103 / 2500) (N := 51 / 2)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 7) (e := 1 / 500000) (n := 6000017 / 3500000) (y := 109 / 1250000)
      (X := 837 / 10000000) (q := 7 / 500) (S₀ := 31 / 25000) (ρ := 14561 / 100000)
      (U₀ := 2867 / 1000) (I₀ := 63 / 5000) (k := 1199 / 25) (L := 481 / 10000) (N := 114 / 5)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 8) (e := 23 / 10000000) (n := 120000391 / 80000000) (y := 101 / 1000000)
      (X := 13 / 125000) (q := 3 / 200) (S₀ := 147 / 100000) (ρ := 291 / 2000)
      (U₀ := 2867 / 1000) (I₀ := 149 / 10000) (k := 1199 / 25) (L := 549 / 10000) (N := 209 / 10)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 9) (e := 13 / 5000000) (n := 60000221 / 45000000) (y := 57 / 500000)
      (X := 1 / 8000) (q := 2 / 125) (S₀ := 171 / 100000) (ρ := 919 / 6250)
      (U₀ := 359 / 125) (I₀ := 173 / 10000) (k := 961 / 20) (L := 123 / 2000) (N := 97 / 5)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 10) (e := 29 / 10000000) (n := 120000493 / 100000000) (y := 127 / 1000000)
      (X := 147 / 1000000) (q := 17 / 1000) (S₀ := 39 / 20000) (ρ := 14989 / 100000)
      (U₀ := 1441 / 500) (I₀ := 99 / 5000) (k := 1206 / 25) (L := 679 / 10000) (N := 183 / 10)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 11) (e := 1 / 312500) (n := 3750017 / 3437500) (y := 7 / 50000)
      (X := 171 / 1000000) (q := 9 / 500) (S₀ := 221 / 100000) (ρ := 15507 / 100000)
      (U₀ := 29 / 10) (I₀ := 9 / 400) (k := 2429 / 50) (L := 37 / 500) (N := 88 / 5)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)
  · exact E.false_of_constants (d := 12) (e := 7 / 2000000) (n := 24000119 / 24000000) (y := 153 / 1000000)
      (X := 49 / 250000) (q := 19 / 1000) (S₀ := 247 / 100000) (ρ := 2029 / 12500)
      (U₀ := 117 / 40) (I₀ := 253 / 10000) (k := 981 / 20) (L := 799 / 10000) (N := 171 / 10)
      (by norm_num at h ⊢; linarith) (by norm_num at h1 ⊢; linarith)
      (by norm_num at h h2 ⊢; linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num)

/-- The gap in Gursky's inequality: `∫ |W⁺|² / 6 = (1 + η)²` exceeds `1 + (6 d - 2) · 10⁻⁷`. -/
theorem gursky_gap {η ν : ℝ} (E : Estimates η ν) {d : ℕ} (hd1 : 1 ≤ d) (hd2 : d ≤ 12)
    (hν : ν * d = 4 + 8 * (1 + η) ^ 2) : 1 + (6 * d - 2 : ℝ) / 10 ^ 7 < (1 + η) ^ 2 := by
  have h := eta_gt E hd1 hd2 hν
  have : (6 * d - 2 : ℝ) / 10 ^ 7 = 2 * ((3 * d - 1 : ℝ) / 10 ^ 7) := by ring
  rw [this]
  nlinarith [sq_nonneg η]

/-- For `d ≥ 13` Bishop's inequality `ν ≥ 1` alone gives a much larger gap. -/
theorem gap_of_large_d {η ν d : ℝ} (hd : 13 ≤ d) (hν1 : 1 ≤ ν)
    (hν : ν * d = 4 + 8 * (1 + η) ^ 2) : 9 / 8 ≤ (1 + η) ^ 2 := by
  nlinarith [mul_le_mul_of_nonneg_right hν1 (show (0 : ℝ) ≤ d by linarith)]

/-- Corollary 2 (a), numerical part: homology 4-spheres, `d = 4`. Here `V` is the volume of `g` and
`V₀` is the volume of the round sphere. -/
theorem volume_sphere {η V V₀ : ℝ} (hV : 0 < V) (hη : 11 / 10 ^ 7 < η)
    (h : V₀ * 4 = (4 + 8 * (1 + η) ^ 2) * V) : V < (1 / 3 - 4 / 10 ^ 7) * V₀ := by
  have h1 : 12 + 176 / 10 ^ 7 < 4 + 8 * (1 + η) ^ 2 := by nlinarith
  have h2 : (12 + 176 / 10 ^ 7) * V < V₀ * 4 := by rw [h]; exact mul_lt_mul_of_pos_right h1 hV
  norm_num at h2 ⊢
  linarith

/-- Corollary 2 (b), numerical part: `CP²` with the reversed orientation, `d = 3`. The Fubini-Study
metric with `Ric = 3 g` has the volume `F = 3/4 V₀`. -/
theorem volume_projective_plane {η V V₀ F : ℝ} (hV : 0 < V) (hη : 8 / 10 ^ 7 < η)
    (hF : F = 3 / 4 * V₀) (h : V₀ * 3 = (4 + 8 * (1 + η) ^ 2) * V) :
    V < (1 / 3 - 3 / 10 ^ 7) * F := by
  have h1 : 12 + 128 / 10 ^ 7 < 4 + 8 * (1 + η) ^ 2 := by nlinarith
  have h2 : (12 + 128 / 10 ^ 7) * V < V₀ * 3 := by rw [h]; exact mul_lt_mul_of_pos_right h1 hV
  rw [hF]
  norm_num at h2 ⊢
  linarith

/-- Corollary 2 (c), numerical part: `S² × S²`, `d = 8`. The product metric with `Ric = 3 g` has the
volume `P = 2/3 V₀`. -/
theorem volume_product {η V V₀ P : ℝ} (hV : 0 < V) (hη : 23 / 10 ^ 7 < η)
    (hP : P = 2 / 3 * V₀) (h : V₀ * 8 = (4 + 8 * (1 + η) ^ 2) * V) :
    V < (1 - 3 / 10 ^ 6) * P := by
  have h1 : 12 + 368 / 10 ^ 7 < 4 + 8 * (1 + η) ^ 2 := by nlinarith
  have h2 : (12 + 368 / 10 ^ 7) * V < V₀ * 8 := by rw [h]; exact mul_lt_mul_of_pos_right h1 hV
  rw [hP]
  norm_num at h2 ⊢
  linarith

/-- A sanity check: the list of estimates is not contradictory in itself. For `η = 1`
and every `ν` it can be satisfied by some numbers. -/
theorem estimates_one (ν : ℝ) : Nonempty (Estimates 1 ν) :=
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
