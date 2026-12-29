import EinsteinS4

/-! Run `lake env lean Check.lean` to see the main statements and the axioms they use. -/

open EinsteinS4

#check @Estimates
#check @eta_gt
#check @volume_gap
#check @estimates_one
#check @no_bubble_dihedral
#check @no_bubble_icosahedral

#print axioms volume_gap
#print axioms estimates_one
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
