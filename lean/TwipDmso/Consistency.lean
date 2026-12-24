/-
# The hypotheses are not contradictory

A theorem whose hypotheses can never hold together proves nothing. This file exhibits,
for each of the two main theorems, a system that satisfies every hypothesis at once,
so neither theorem is vacuous. The examples are deliberately simple (the trajectory at
rest), since the point is only that the assumptions are mutually consistent.
-/
import TwipDmso.Observer
import TwipDmso.Controller

open Matrix

namespace TwipDmso.Consistency

/-! ## Chapter 3 -/

/-- A one-state observer at rest: `F = K = 0`, `B = 1`, `Γ = 1/4`, `φ ≡ 1`, `f ≡ 0`. -/
noncomputable def obsExample : Observer.System 1 1 1 1 where
  F := 0
  G := 0
  B := 1
  K := 0
  Γ := 1 / 4
  f := fun _ => 0
  φ := fun _ => fun _ => 1
  W := 0
  x := fun _ => 0
  u := fun _ => 0
  xhat := fun _ => 0
  What := fun _ => 0

theorem obsExample_equations : Observer.Equations obsExample where
  selection := by simp [obsExample]
  plant := by intro k; simp [obsExample]
  observer := by intro k; simp [obsExample]
  update := by intro k; simp [obsExample, Observer.System.e]

theorem obsExample_bounds : Observer.Bounds obsExample 0 0 1 where
  Γ_pos := by norm_num [obsExample]
  σ_nonneg := le_rfl
  gain := by intro v; simp [obsExample, Observer.System.A]
  eps := by intro k; simp [obsExample, Observer.System.ε]
  phi := by
    intro k
    rw [nrm_le_iff zero_le_one]
    simp [obsExample, Observer.System.φk, nsq, dotProduct]

/-- All hypotheses of Theorem 3.8 (with `ν = 1`) hold for `obsExample`, including
(C1) and (C2). -/
theorem obsExample_conditions :
    0 < Observer.c₂ obsExample.Γ 1 1 ∧ Observer.μ 0 obsExample.Γ 1 1 < 1 := by
  refine ⟨?_, ?_⟩
  · simp [Observer.c₂, obsExample]; norm_num
  · simp [Observer.μ]

/-! ## Chapter 6 -/

/-- A network with one neuron in each layer and all signals zero. -/
def netExample : Controller.Net 1 1 1 where
  W1 := 0
  w2 := 0
  What1 := fun _ => 0
  what2 := fun _ => 0
  s1 := fun _ => 0
  s2 := fun _ => 0
  J := fun _ => 0
  out := fun _ => 0
  γ1 := 1
  γ2 := 1
  κ1 := 1
  κ2 := 1

/-- A closed loop at rest, with `A₂ = B₁ = B₂ = 1` and the other plant coefficients zero
(so `b = 1`, `a₂ = 1`), gains `c₁ = c₃ = c₄ = 1`, `c₂ = 2`, `w = 1`. -/
noncomputable def loopExample : Controller.Loop 1 1 1 1 1 1 where
  A1 := 0
  A2 := 1
  A3 := 0
  A4 := 0
  A5 := 0
  A6 := 0
  B1 := 1
  B2 := 1
  k1 := 1
  k2 := 2
  k3 := 1
  k4 := 1
  w := 1
  ς := fun _ => 1
  ϖ := fun _ => 1
  x1 := fun _ => 0
  x2 := fun _ => 0
  x3 := fun _ => 0
  x4 := fun _ => 0
  u := fun _ => 0
  unom := fun _ => 0
  d1 := fun _ => 0
  d2 := fun _ => 0
  yd := fun _ => 0
  yd' := fun _ => 0
  q11 := fun _ => 0
  q12 := fun _ => 0
  q21 := fun _ => 0
  q22 := fun _ => 0
  q31 := fun _ => 0
  q32 := fun _ => 0
  net1 := netExample
  net2 := netExample

open Controller.Loop in
theorem loopExample_equations : loopExample.Equations := by
  have hb : loopExample.b = 1 := by simp [b, loopExample]
  have ha : loopExample.a2 = 1 := by simp only [a2, hb]; simp [loopExample]
  have hz1 : ∀ t, loopExample.z1 t = 0 := by intro t; simp [z1, y, loopExample]
  have hz2 : ∀ t, loopExample.z2 t = 0 := by intro t; simp [z2, η, loopExample]
  have hz3 : ∀ t, loopExample.z3 t = 0 := by intro t; simp [z3, loopExample]
  have hz4 : ∀ t, loopExample.z4 t = 0 := by intro t; simp [z4, loopExample]
  have hc : ∀ {v : ℝ} (t : ℝ), HasDerivAt (fun _ : ℝ => (0 : ℝ)) v t ↔ v = 0 := by
    intro v t
    constructor
    · intro h; exact (h.unique (hasDerivAt_const t (0 : ℝ))).trans rfl
    · rintro rfl; exact hasDerivAt_const t 0
  refine
    { B2_ne := by simp [loopExample]
      a2_ne := by rw [ha]; norm_num
      w_pos := by simp [loopExample]
      flat1 := by simp [loopExample]
      flat5 := by simp [loopExample]
      dx1 := fun t _ => by simp only [loopExample]; exact (hc t).2 rfl
      dx2 := fun t _ => by simp only [loopExample]; exact (hc t).2 (by ring)
      dx3 := fun t _ => by simp only [loopExample]; exact (hc t).2 rfl
      dx4 := fun t _ => by simp only [loopExample]; exact (hc t).2 (by ring)
      dyd := fun t _ => by simp only [loopExample]; exact (hc t).2 rfl
      dq11 := fun t _ => by simp only [loopExample]; exact (hc t).2 rfl
      dq12 := fun t _ => by
        refine (hc t).2 ?_
        simp only [α1, hz1]; simp [loopExample]
      dq21 := fun t _ => by simp only [loopExample]; exact (hc t).2 rfl
      dq22 := fun t _ => by
        refine (hc t).2 ?_
        simp only [α2, F1hat, hz1, hz2, ha]; simp [loopExample, netExample]
      dq31 := fun t _ => by simp only [loopExample]; exact (hc t).2 rfl
      dq32 := fun t _ => by
        refine (hc t).2 ?_
        simp only [α3, hz2, hz3]; simp [loopExample]
      control := fun t => by
        simp only [ue, F2hat, hz3, hz4]; simp [loopExample, netExample]
      upd1 := ⟨fun t _ i j => (hc t).2 (by simp only [ρ1, hz2]; simp [netExample, loopExample]),
        fun t _ i => (hc t).2 (by simp only [ρ1, hz2]; simp [netExample, loopExample])⟩
      upd2 := ⟨fun t _ i j => (hc t).2 (by simp only [ρ2, hz4]; simp [netExample, loopExample]),
        fun t _ i => (hc t).2 (by simp only [ρ2, hz4]; simp [netExample, loopExample])⟩ }

open Controller.Loop in
/-- All hypotheses of Theorem 6.4 hold for `loopExample`, with every bound zero. -/
theorem loopExample_bounds_gains :
    loopExample.Bounds 0 0 0 0 0 0 0 0 0 0 0 ∧ loopExample.Gains 0 0 := by
  have hb : loopExample.b = 1 := by simp [b, loopExample]
  have ha : loopExample.a2 = 1 := by simp only [a2, hb]; simp [loopExample]
  have hz1 : ∀ t, loopExample.z1 t = 0 := by intro t; simp [z1, y, loopExample]
  have hz2 : ∀ t, loopExample.z2 t = 0 := by intro t; simp [z2, η, loopExample]
  have hz3 : ∀ t, loopExample.z3 t = 0 := by intro t; simp [z3, loopExample]
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩,
    ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
  all_goals first
    | (intro t _; simp only [χ1, α1, χ2, α2, F1hat, χ3, α3, hz1, hz2, hz3, ha, δ1, δ2,
        Controller.Net.δ, Controller.Net.lin, Controller.Net.wt2, Controller.Net.Wt1,
        Controller.Net.v, D1]; simp [loopExample, netExample])
    | (simp [frobSq_eq_sum, nsq_eq_sum, loopExample, netExample]; done)
    | (norm_num [loopExample, netExample])

end TwipDmso.Consistency
