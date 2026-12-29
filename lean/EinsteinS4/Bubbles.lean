module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp

/-!
# Arithmetic of the bubble exclusion

A Ricci-flat ALE bubble inside a homology 4-sphere would be a rational homology ball with
boundary `S³/Γ`, where `Γ` is a finite subgroup of `SU(2)` of order `N` and Dynkin rank `r`.
Nakajima's inequality for `χ = 1` and `τ = 0` reads `2 (1 - 1/N) ≥ 3 |η|`, and
`3 |η| = r - 2 + 2/N`. This is impossible for `r ≥ 4`.
-/

@[expose] public section

namespace EinsteinS4

/-- `3 |η(S³/Γ)|` for `Γ ⊂ SU(2)` of order `N` and Dynkin rank `r`. -/
noncomputable def threeEta (r N : ℝ) : ℝ := r - 2 + 2 / N

/-- Hyperkähler ALE spaces (`χ = r + 1`, `|τ| = r`) attain equality. This calibrates `threeEta`. -/
theorem threeEta_calibration (r N : ℝ) :
    3 * r - threeEta r N = 2 * ((r + 1) - 1 / N) := by
  unfold threeEta; ring

/-- The Nakajima inequality fails for every group of rank at least 4. -/
theorem no_bubble {r N : ℝ} (hr : 4 ≤ r) (hN : 0 < N) :
    2 * (1 - 1 / N) < threeEta r N := by
  have h : 0 < 1 / N := by positivity
  have h' : 2 / N = 2 * (1 / N) := by ring
  unfold threeEta; rw [h']; linarith

/-- Binary dihedral groups of order `8j`: Dynkin type `D` of rank `2j + 2`. -/
theorem no_bubble_dihedral (j : ℕ) (hj : 1 ≤ j) :
    2 * (1 - 1 / (8 * j : ℝ)) < threeEta (2 * j + 2) (8 * j) := by
  have : (1 : ℝ) ≤ j := by exact_mod_cast hj
  exact no_bubble (by linarith) (by linarith)

/-- The binary icosahedral group: order 120, Dynkin type `E₈`. -/
theorem no_bubble_icosahedral : 2 * (1 - 1 / (120 : ℝ)) < threeEta 8 120 :=
  no_bubble (by norm_num) (by norm_num)

end EinsteinS4
