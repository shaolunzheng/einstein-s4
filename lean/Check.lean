import EinsteinS4

/-! Run `lake env lean Check.lean` to see the main statements and the axioms they use. -/

open EinsteinS4

#check @Estimates
#check @eta_gt
#check @gursky_gap
#check @gap_of_large_d
#check @volume_sphere
#check @volume_projective_plane
#check @volume_product
#check @estimates_one
#check @complete_square
#check @squares_vanish
#check @calabi_one_point
#check @calabi_two_points
#check @no_bubble_dihedral
#check @no_bubble_icosahedral

#print axioms eta_gt
#print axioms gursky_gap
#print axioms gap_of_large_d
#print axioms volume_sphere
#print axioms volume_projective_plane
#print axioms volume_product
#print axioms estimates_one
#print axioms reaction_term
#print axioms complete_square
#print axioms squares_vanish
#print axioms calabi_one_point
#print axioms calabi_two_points
#print axioms ratio_of_calabi
#print axioms page_excluded
#print axioms clw_excluded
#print axioms no_bubble_dihedral
#print axioms no_bubble_icosahedral
#print axioms tracefree_det_sq
#print axioms tracefree_quartic
#print axioms tracefree_pairs
#print axioms tracefree_max
#print axioms one_sub_cos_le
#print axioms dist_double
#print axioms bochner_constant
#print axioms profile
#print axioms cap_volume
