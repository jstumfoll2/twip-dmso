/-
Lists the axioms each main theorem depends on. A proof with a skipped step
(`sorry`) would show `sorryAx` here. Run with `lake env lean CheckAxioms.lean`.
Expected for every theorem: `[propext, Classical.choice, Quot.sound]`, Lean's
standard axioms.
-/
import TwipDmso

open TwipDmso

-- Chapter 3
#print axioms Observer.System.err
#print axioms Observer.System.werr
#print axioms Observer.System.exact_difference
#print axioms Observer.System.master
#print axioms Observer.System.decrease_of_e_large
#print axioms Observer.System.decrease_of_psi_large
#print axioms Observer.System.time_average
#print axioms Observer.System.time_average_limsup
#print axioms Observer.System.uub_lyapunov
#print axioms Observer.System.uub_lyapunov_eventually
#print axioms Observer.System.uub_direct
#print axioms Observer.System.deadbeat
#print axioms Observer.simple_conditions
#print axioms Observer.simple_conditions_converse
#print axioms Observer.limit_be
#print axioms Observer.limit_bpsi

-- Chapter 6
#print axioms Controller.flat_coefficients
#print axioms Controller.Loop.z1_deriv
#print axioms Controller.Loop.z2_deriv
#print axioms Controller.Loop.z3_deriv
#print axioms Controller.Loop.z4_deriv
#print axioms Controller.Net.hasDerivAt_L
#print axioms Controller.Loop.Vdot_exact
#print axioms Controller.Loop.Vdot_le
#print axioms Controller.Loop.closed_loop_bound
#print axioms Controller.Loop.uub_z
#print axioms Controller.Loop.uub_weights

-- The hypotheses can all hold at once
#print axioms Consistency.obsExample_equations
#print axioms Consistency.obsExample_bounds
#print axioms Consistency.obsExample_conditions
#print axioms Consistency.loopExample_equations
#print axioms Consistency.loopExample_bounds_gains
