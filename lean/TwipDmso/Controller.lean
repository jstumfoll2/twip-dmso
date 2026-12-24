/-
# Chapter 6: command-filtered neural backstepping on the flat output

This file states the closed loop of Chapter 6 (plant (5.44), command filters
(6.4), virtual controls (6.10)–(6.16), control (6.19), the two networks
with update laws (6.26)–(6.27)) and proves Theorem 6.4:

* `Loop.z1_deriv` … `Loop.z4_deriv`: the error dynamics (6.11), (6.15), (6.17),
  (6.20), derived from the plant and the control law;
* `Net.hasDerivAt_L`: the weight-error part of `dV/dt`, (6.31)–(6.34);
* `Loop.Vdot_exact`: the exact derivative, in which the skew terms and the
  weight/state cross terms cancel identically;
* `Loop.Vdot_le`: inequality (6.35) in the form `dV/dt ≤ -α V + 𝒞`;
* `Loop.closed_loop_bound` (**Theorem 6.4**):
  `V(t) ≤ e^{-αt} V(0) + (𝒞/α)(1 - e^{-αt})` for all `t ≥ 0`, hence every error
  coordinate and every weight error is uniformly ultimately bounded
  (`Loop.uub_z`, `Loop.uub_weights`).

The theorem is conditional, as the thesis states (Section 6.8): the
filter-error bound (Assumption 6.1), the residual bound (6.25) and the
ideal-weight bounds are hypotheses on the trajectory (`Loop.Bounds`). The analysis is in
continuous time. It proves nothing about existence of solutions: it says that every
solution satisfying the hypotheses obeys the bound.

The structural property `A₁ = b A₃`, `A₅ = b A₆` that removes `x₂` and `x₄` from `η̇`
((6.8)) is proved from the entries of (5.40) in `flat_coefficients`.
-/
import TwipDmso.Basic

open Matrix Finset Filter Topology Set

namespace TwipDmso.Controller

/-! ## The plant model: flat-output coefficients (Chapter 5, (5.40); Chapter 6, (6.9)) -/

/-- **Equations (6.8) and (6.9).** With the entries of (5.40)
(and `β`, `α` from (5.41), (5.42)), `b := B₁/B₂ = (I_p + M_p l² + M_p l r)/(rβ + M_p l)`,
the coefficients of `x₂` and `x₄` in `η̇ = ẋ₂ - b ẋ₄` vanish (`A₁ = b A₃`, `A₅ = b A₆`), and
`a₂ := A₂ - b A₄ = -M_p g l/(rβ + M_p l)`. The motor constants cancel from `b` and `a₂`. -/
theorem flat_coefficients {km ke R r Ip Mp l g Mw Iw β α A1 A2 A3 A4 A5 A6 B1 B2 : ℝ}
    (hR : R ≠ 0) (hr : r ≠ 0) (hkm : km ≠ 0) (hα0 : α ≠ 0) (hden : r * β + Mp * l ≠ 0)
    (hβ : β = 2 * Mw + 2 * Iw / r ^ 2 + Mp)
    (hα : α = Ip * β + 2 * Mp * l ^ 2 * (Mw + Iw / r ^ 2))
    (hA1 : A1 = -(2 * km * ke * (Ip + Mp * l ^ 2 + Mp * l * r)) / (R * r ^ 2 * α))
    (hA2 : A2 = Mp ^ 2 * g * l ^ 2 / α)
    (hA5 : A5 = -(2 * km * ke * (Ip + Mp * l ^ 2 + Mp * l * r)) / (R * r * α))
    (hA3 : A3 = -(2 * km * ke * (r * β + Mp * l)) / (R * r ^ 2 * α))
    (hA4 : A4 = Mp * g * l * β / α)
    (hA6 : A6 = -(2 * km * ke * (r * β + Mp * l)) / (R * r * α))
    (hB1 : B1 = 2 * km * (Ip + Mp * l ^ 2 + Mp * l * r) / (R * r * α))
    (hB2 : B2 = 2 * km * (r * β + Mp * l) / (R * r * α)) :
    B1 / B2 = (Ip + Mp * l ^ 2 + Mp * l * r) / (r * β + Mp * l) ∧
    A1 = B1 / B2 * A3 ∧ A5 = B1 / B2 * A6 ∧
    A2 - B1 / B2 * A4 = -(Mp * g * l) / (r * β + Mp * l) := by
  have hb : B1 / B2 = (Ip + Mp * l ^ 2 + Mp * l * r) / (r * β + Mp * l) := by
    rw [hB1, hB2]; field_simp
  refine ⟨hb, ?_, ?_, ?_⟩
  · rw [hb, hA1, hA3]; field_simp
  · rw [hb, hA5, hA6]; field_simp
  · have hαβ : α = Ip * β + Mp * l ^ 2 * β - Mp ^ 2 * l ^ 2 := by
      rw [hα, hβ]; field_simp; ring
    have key : Mp ^ 2 * g * l ^ 2 * (r * β + Mp * l) - (Ip + Mp * l ^ 2 + Mp * l * r)
        * (Mp * g * l * β) = -(Mp * g * l) * α := by rw [hαβ]; ring
    rw [hb, hA2, hA4, div_mul_div_comm, div_sub_div _ _ hα0 (mul_ne_zero hden hα0),
      div_eq_div_iff (mul_ne_zero hα0 (mul_ne_zero hden hα0)) hden]
    linear_combination (α * (r * β + Mp * l)) * key

/-! ## Calculus helpers -/

section Calculus

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Derivative of `‖W - M(t)‖_F²` along a matrix-valued signal. -/
lemma hasDerivAt_frobSq_sub (W : Matrix ι κ ℝ) {M : ℝ → Matrix ι κ ℝ} {M' : Matrix ι κ ℝ}
    {t : ℝ} (h : ∀ i j, HasDerivAt (fun s => M s i j) (M' i j) t) :
    HasDerivAt (fun s => frobSq (W - M s)) (-2 * frobInner (W - M t) M') t := by
  have hfun : (fun s => frobSq (W - M s)) = fun s => ∑ i, ∑ j, (W i j - M s i j) ^ 2 := by
    funext s; rw [frobSq_eq_sum]; rfl
  rw [hfun, frobInner_eq_sum, Finset.mul_sum]
  apply HasDerivAt.fun_sum; intro i _
  rw [Finset.mul_sum]
  apply HasDerivAt.fun_sum; intro j _
  have := ((hasDerivAt_const t (W i j)).sub (h i j)).fun_pow 2
  convert this using 1
  simp only [Matrix.sub_apply, Pi.sub_apply]; push_cast; ring

/-- Derivative of `‖w - v(t)‖²` along a vector-valued signal. -/
lemma hasDerivAt_nsq_sub (w : ι → ℝ) {v : ℝ → ι → ℝ} {v' : ι → ℝ} {t : ℝ}
    (h : ∀ i, HasDerivAt (fun s => v s i) (v' i) t) :
    HasDerivAt (fun s => nsq (w - v s)) (-2 * ((w - v t) ⬝ᵥ v')) t := by
  have hfun : (fun s => nsq (w - v s)) = fun s => ∑ i, (w i - v s i) ^ 2 := by
    funext s; rw [nsq_eq_sum]; rfl
  rw [hfun]
  simp only [dotProduct, Finset.mul_sum]
  apply HasDerivAt.fun_sum; intro i _
  have := ((hasDerivAt_const t (w i)).sub (h i)).fun_pow 2
  convert this using 1
  simp only [Pi.sub_apply]; push_cast; ring

/-- Comparison lemma: if `V̇ ≤ -αV + C` on `[0, ∞)` with `α > 0`, then
`V(t) ≤ e^{-αt} V(0) + (C/α)(1 - e^{-αt})`. -/
lemma comparison {V V' : ℝ → ℝ} {α C : ℝ} (hα : 0 < α)
    (hd : ∀ t ≥ 0, HasDerivAt V (V' t) t) (hle : ∀ t ≥ 0, V' t ≤ -α * V t + C) :
    ∀ t ≥ 0, V t ≤ Real.exp (-α * t) * V 0 + C / α * (1 - Real.exp (-α * t)) := by
  set g : ℝ → ℝ := fun t => Real.exp (α * t) * (V t - C / α) with hg
  have hgd : ∀ t ≥ 0, HasDerivAt g (Real.exp (α * t) * (α * (V t - C / α) + V' t)) t := by
    intro t ht
    have h1 : HasDerivAt (fun s => Real.exp (α * s)) (Real.exp (α * t) * α) t := by
      simpa using ((hasDerivAt_id t).const_mul α).exp
    have h2 : HasDerivAt (fun s => V s - C / α) (V' t) t := (hd t ht).sub_const _
    convert h1.mul h2 using 1; ring
  have hanti : AntitoneOn g (Ici 0) := by
    apply antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
    · intro t ht; exact (hgd t ht).continuousAt.continuousWithinAt
    · intro t ht
      rw [interior_Ici] at ht
      exact (hgd t (le_of_lt ht)).hasDerivWithinAt
    · intro t ht
      rw [interior_Ici] at ht
      have := hle t (le_of_lt ht)
      have hpos := Real.exp_pos (α * t)
      have : α * (V t - C / α) + V' t ≤ 0 := by
        rw [mul_sub, mul_div_cancel₀ _ hα.ne']; linarith
      exact mul_nonpos_of_nonneg_of_nonpos hpos.le this
  intro t ht
  have h := hanti Set.self_mem_Ici ht ht
  simp only [hg, mul_zero, Real.exp_zero, one_mul] at h
  have hE : Real.exp (-α * t) * Real.exp (α * t) = 1 := by
    rw [← Real.exp_add]; simp
  have hEpos := Real.exp_pos (-α * t)
  have := mul_le_mul_of_nonneg_left h hEpos.le
  rw [← mul_assoc, hE, one_mul] at this
  linarith

end Calculus

/-! ## One two-layer network (Section 6.6) -/

/-- One network of (6.22) along the trajectory, with a scalar output. `a` is the
length of the first activation vector `σ̂_{i1}(V_iᵀP_i)`, `b` the number of first-layer
outputs, `c` the length of the second activation vector `σ̂_{i2}`. -/
structure Net (a b c : ℕ) where
  /-- ideal first-layer weights `W_{i1}` -/
  W1 : Matrix (Fin a) (Fin b) ℝ
  /-- ideal second-layer weights `W_{i2}` (one output, so a vector) -/
  w2 : Fin c → ℝ
  /-- estimate `Ŵ_{i1}(t)` -/
  What1 : ℝ → Matrix (Fin a) (Fin b) ℝ
  /-- estimate `Ŵ_{i2}(t)` -/
  what2 : ℝ → Fin c → ℝ
  /-- `σ̂_{i1}(t)`, the first activation evaluated along the trajectory -/
  s1 : ℝ → Fin a → ℝ
  /-- `σ̂_{i2}(t)`, the second activation evaluated at the estimate -/
  s2 : ℝ → Fin c → ℝ
  /-- `σ̂'_{i2}(t)`, its Jacobian -/
  J : ℝ → Matrix (Fin c) (Fin b) ℝ
  /-- the network's estimate of the uncertainty (`D̂₁` or `d̂₂`) -/
  out : ℝ → ℝ
  /-- learning rates `γ_{i1}`, `γ_{i2}` -/
  γ1 : ℝ
  γ2 : ℝ
  /-- leakage gains `κ_{i1}`, `κ_{i2}` -/
  κ1 : ℝ
  κ2 : ℝ

namespace Net

variable {a b c : ℕ} (N : Net a b c)

/-- `W̃_{i1} := W_{i1} - Ŵ_{i1}`. -/
def Wt1 (t : ℝ) : Matrix (Fin a) (Fin b) ℝ := N.W1 - N.What1 t
/-- `W̃_{i2} := W_{i2} - Ŵ_{i2}`. -/
def wt2 (t : ℝ) : Fin c → ℝ := N.w2 - N.what2 t
/-- Effective second-layer regressor `Λ_i := σ̂_{i2} - σ̂'_{i2} Ŵ_{i1}ᵀ σ̂_{i1}`. -/
def Λ (t : ℝ) : Fin c → ℝ := N.s2 t - N.J t *ᵥ ((N.What1 t)ᵀ *ᵥ N.s1 t)
/-- `v := (Ŵ_{i2}ᵀ σ̂'_{i2})ᵀ`. -/
def v (t : ℝ) : Fin b → ℝ := (N.J t)ᵀ *ᵥ N.what2 t
/-- First-layer regressor `σ̂_{i1} (Ŵ_{i2}ᵀ σ̂'_{i2})`, as an outer product. -/
def R1 (t : ℝ) : Matrix (Fin a) (Fin b) ℝ := vecMulVec (N.s1 t) (N.v t)
/-- The two explicit terms of (6.24):
`W̃_{i2}ᵀ Λ_i + Ŵ_{i2}ᵀ σ̂'_{i2} W̃_{i1}ᵀ σ̂_{i1}`. -/
def lin (t : ℝ) : ℝ := N.wt2 t ⬝ᵥ N.Λ t + N.v t ⬝ᵥ ((N.Wt1 t)ᵀ *ᵥ N.s1 t)
/-- The residual `δ_i`, *defined* by (6.24): target minus estimate minus the two
explicit terms. -/
def δ (target : ℝ → ℝ) (t : ℝ) : ℝ := target t - N.out t - N.lin t
/-- `‖W̃_i‖_F² := ‖W̃_{i1}‖_F² + ‖W̃_{i2}‖_F²` ((6.25)). -/
def normSq (t : ℝ) : ℝ := frobSq (N.Wt1 t) + nsq (N.wt2 t)
/-- This network's part of the Lyapunov function (6.29):
`(1/2γ_{i1}) ‖W̃_{i1}‖_F² + (1/2γ_{i2}) ‖W̃_{i2}‖_F²`. -/
noncomputable def L (t : ℝ) : ℝ :=
  1 / (2 * N.γ1) * frobSq (N.Wt1 t) + 1 / (2 * N.γ2) * nsq (N.wt2 t)

/-- The update laws (6.26) and (6.27), driven by the error signal `ρ`:
`d/dt Ŵ_{i2} = γ_{i2} (Λ_i ρ - κ_{i2} Ŵ_{i2})`,
`d/dt Ŵ_{i1} = γ_{i1} (σ̂_{i1} ρ Ŵ_{i2}ᵀ σ̂'_{i2} - κ_{i1} Ŵ_{i1})`. -/
structure Updates (ρ : ℝ → ℝ) : Prop where
  upd1 : ∀ t ≥ 0, ∀ i j, HasDerivAt (fun s => N.What1 s i j)
    (N.γ1 * (ρ t * N.R1 t i j - N.κ1 * N.What1 t i j)) t
  upd2 : ∀ t ≥ 0, ∀ i, HasDerivAt (fun s => N.what2 s i)
    (N.γ2 * (N.Λ t i * ρ t - N.κ2 * N.what2 t i)) t

/-- **Equations (6.31)–(6.34).** Along the update laws, the network's part of `dV/dt`
is `-ρ · (W̃_{i2}ᵀΛ_i + Ŵ_{i2}ᵀσ̂' W̃_{i1}ᵀσ̂_{i1}) + κ_{i1}⟨W̃_{i1}, Ŵ_{i1}⟩ + κ_{i2}⟨W̃_{i2}, Ŵ_{i2}⟩`.
The first term is exactly minus the explicit part of `ρ (F_i - F̂_i)`, which is what makes
the cross terms cancel in `Loop.Vdot_exact`. -/
theorem hasDerivAt_L {ρ : ℝ → ℝ} (hu : N.Updates ρ) (hγ1 : N.γ1 ≠ 0) (hγ2 : N.γ2 ≠ 0)
    {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt N.L (-(ρ t * N.lin t) + N.κ1 * frobInner (N.Wt1 t) (N.What1 t)
      + N.κ2 * (N.wt2 t ⬝ᵥ N.what2 t)) t := by
  have h1 := (hasDerivAt_frobSq_sub N.W1 (hu.upd1 t ht)).const_mul (1 / (2 * N.γ1))
  have h2 := (hasDerivAt_nsq_sub N.w2 (hu.upd2 t ht)).const_mul (1 / (2 * N.γ2))
  -- (6.tr1), (6.tr2)
  have e1 : frobInner (N.W1 - N.What1 t)
      (fun i j => N.γ1 * (ρ t * N.R1 t i j - N.κ1 * N.What1 t i j))
      = N.γ1 * (ρ t * (N.v t ⬝ᵥ ((N.Wt1 t)ᵀ *ᵥ N.s1 t))
        - N.κ1 * frobInner (N.Wt1 t) (N.What1 t)) := by
    have : (fun i j => N.γ1 * (ρ t * N.R1 t i j - N.κ1 * N.What1 t i j) : Matrix _ _ ℝ)
        = N.γ1 • ((ρ t) • N.R1 t - N.κ1 • N.What1 t) := by
      ext i j; simp only [Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul]
    rw [this, frobInner_smul_right, frobInner_sub_right, frobInner_smul_right,
      frobInner_smul_right, R1, frobInner_vecMulVec]
    rfl
  have e2 : (N.w2 - N.what2 t) ⬝ᵥ (fun i => N.γ2 * (N.Λ t i * ρ t - N.κ2 * N.what2 t i))
      = N.γ2 * (ρ t * (N.wt2 t ⬝ᵥ N.Λ t) - N.κ2 * (N.wt2 t ⬝ᵥ N.what2 t)) := by
    have : (fun i => N.γ2 * (N.Λ t i * ρ t - N.κ2 * N.what2 t i) : Fin c → ℝ)
        = N.γ2 • ((ρ t) • N.Λ t - N.κ2 • N.what2 t) := by
      ext i; simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul]; ring
    rw [this, dotProduct_smul, dotProduct_sub, dotProduct_smul, dotProduct_smul]
    simp only [smul_eq_mul]; rfl
  have := h1.add h2
  rw [e1, e2] at this
  convert this using 1
  · funext s; simp only [L, Wt1, wt2, Pi.add_apply]
  · rw [lin]; field_simp; ring

/-- Leakage bound: `κ_{i1}⟨W̃_{i1}, Ŵ_{i1}⟩ + κ_{i2}⟨W̃_{i2}, Ŵ_{i2}⟩ ≤
-(κ_{i1}/2)‖W̃_{i1}‖_F² - (κ_{i2}/2)‖W̃_{i2}‖² + (κ_{i1}/2) W_{i1m}² + (κ_{i2}/2) W_{i2m}²`. -/
theorem leakage_le {W1m W2m : ℝ} (hκ1 : 0 ≤ N.κ1) (hκ2 : 0 ≤ N.κ2)
    (hW1 : frobSq N.W1 ≤ W1m ^ 2) (hW2 : nsq N.w2 ≤ W2m ^ 2) (t : ℝ) :
    N.κ1 * frobInner (N.Wt1 t) (N.What1 t) + N.κ2 * (N.wt2 t ⬝ᵥ N.what2 t)
      ≤ -(N.κ1 / 2) * frobSq (N.Wt1 t) - N.κ2 / 2 * nsq (N.wt2 t)
        + N.κ1 / 2 * W1m ^ 2 + N.κ2 / 2 * W2m ^ 2 := by
  have e1 : N.What1 t = N.W1 - N.Wt1 t := by simp [Wt1]
  have e2 : N.what2 t = N.w2 - N.wt2 t := by simp [wt2]
  have i1 : frobInner (N.Wt1 t) (N.What1 t) ≤ -(frobSq (N.Wt1 t)) / 2 + frobSq N.W1 / 2 := by
    rw [e1, frobInner_sub_right, frobInner_self]
    have := two_frobInner_le (N.Wt1 t) N.W1; linarith
  have i2 : N.wt2 t ⬝ᵥ N.what2 t ≤ -(nsq (N.wt2 t)) / 2 + nsq N.w2 / 2 := by
    rw [e2, dotProduct_sub]
    have := two_dot_le (N.wt2 t) N.w2
    simp only [nsq] at this ⊢; linarith
  have := mul_le_mul_of_nonneg_left i1 hκ1
  have := mul_le_mul_of_nonneg_left i2 hκ2
  have := mul_le_mul_of_nonneg_left hW1 hκ1
  have := mul_le_mul_of_nonneg_left hW2 hκ2
  nlinarith

end Net

/-! ## The closed loop -/

/-- The data of Chapter 6: plant coefficients ((5.44)), design gains, command-filter
parameters, and the signals of the closed loop. `unom` is the nominal (LQR) control of
(6.3); nothing is assumed about it, because it cancels. -/
structure Loop (a₁ b₁ c₁ a₂ b₂ c₂ : ℕ) where
  A1 : ℝ
  A2 : ℝ
  A3 : ℝ
  A4 : ℝ
  A5 : ℝ
  A6 : ℝ
  B1 : ℝ
  B2 : ℝ
  /-- damping gains `c₁, …, c₄` -/
  k1 : ℝ
  k2 : ℝ
  k3 : ℝ
  k4 : ℝ
  /-- attitude weight `w` -/
  w : ℝ
  /-- command-filter damping `ς_i` and bandwidth `ϖ_i`, `i = 1, 2, 3` -/
  ς : Fin 3 → ℝ
  ϖ : Fin 3 → ℝ
  /-- plant state: position, velocity, tilt, tilt rate -/
  x1 : ℝ → ℝ
  x2 : ℝ → ℝ
  x3 : ℝ → ℝ
  x4 : ℝ → ℝ
  /-- applied voltage `u` and nominal control `u_nom` -/
  u : ℝ → ℝ
  unom : ℝ → ℝ
  /-- uncertainties `d₁(x(t))`, `d₂(x(t))` along the trajectory -/
  d1 : ℝ → ℝ
  d2 : ℝ → ℝ
  /-- flat-output reference `y_d` and its derivative -/
  yd : ℝ → ℝ
  yd' : ℝ → ℝ
  /-- command-filter states `q_{i,1}`, `q_{i,2}`, `i = 1, 2, 3` -/
  q11 : ℝ → ℝ
  q12 : ℝ → ℝ
  q21 : ℝ → ℝ
  q22 : ℝ → ℝ
  q31 : ℝ → ℝ
  q32 : ℝ → ℝ
  /-- network one (estimates `D₁`) and network two (estimates `d₂`) -/
  net1 : Net a₁ b₁ c₁
  net2 : Net a₂ b₂ c₂

namespace Loop

variable {a₁ b₁ c₁ a₂ b₂ c₂ : ℕ} (P : Loop a₁ b₁ c₁ a₂ b₂ c₂)

/-- `b := B₁/B₂` ((6.6)). -/
noncomputable def b : ℝ := P.B1 / P.B2
/-- `a₂ := A₂ - b A₄` ((6.8)). -/
noncomputable def a2 : ℝ := P.A2 - P.b * P.A4
/-- Flat output `y := x₁ - b x₃`. -/
noncomputable def y (t : ℝ) : ℝ := P.x1 t - P.b * P.x3 t
/-- `η := ẏ = x₂ - b x₄`. -/
noncomputable def η (t : ℝ) : ℝ := P.x2 t - P.b * P.x4 t
/-- `D₁ := d₁ - b d₂` ((6.7)). -/
noncomputable def D1 (t : ℝ) : ℝ := P.d1 t - P.b * P.d2 t

/-- Step 1: `z₁ := y - y_d`. -/
noncomputable def z1 (t : ℝ) : ℝ := P.y t - P.yd t
/-- `α₁ := ẏ_d - c₁ z₁` ((6.10)), filtered to `η^c = q_{1,1}`. -/
noncomputable def α1 (t : ℝ) : ℝ := P.yd' t - P.k1 * P.z1 t
/-- `z₂ := η - η^c`. -/
noncomputable def z2 (t : ℝ) : ℝ := P.η t - P.q11 t
/-- `F̂₁ := -η̇^c + D̂₁` ((6.21)), with `η̇^c = q_{1,2}`. -/
noncomputable def F1hat (t : ℝ) : ℝ := -P.q12 t + P.net1.out t
/-- Step 2: `α₂ := a₂⁻¹ (-F̂₁ - c₂ z₂ - z₁)` ((6.14)), filtered to `x₃^c = q_{2,1}`. -/
noncomputable def α2 (t : ℝ) : ℝ := (-P.F1hat t - P.k2 * P.z2 t - P.z1 t) / P.a2
/-- `z₃ := x₃ - x₃^c`. -/
noncomputable def z3 (t : ℝ) : ℝ := P.x3 t - P.q21 t
/-- Step 3: `α₃ := ẋ₃^c - c₃ z₃ - (a₂/w) z₂` ((6.16)), filtered to `x₄^c = q_{3,1}`. -/
noncomputable def α3 (t : ℝ) : ℝ := P.q22 t - P.k3 * P.z3 t - P.a2 / P.w * P.z2 t
/-- `z₄ := x₄ - x₄^c`. -/
noncomputable def z4 (t : ℝ) : ℝ := P.x4 t - P.q31 t
/-- `F̂₂ := A₃x₂ + A₄x₃ + A₆x₄ - ẋ₄^c + d̂₂` ((6.21)), with `ẋ₄^c = q_{3,2}`. -/
noncomputable def F2hat (t : ℝ) : ℝ :=
  P.A3 * P.x2 t + P.A4 * P.x3 t + P.A6 * P.x4 t - P.q32 t + P.net2.out t
/-- Step 4: `u_e := B₂⁻¹ (-F̂₂ - B₂ u_nom - c₄ z₄ - z₃)` ((6.19)). -/
noncomputable def ue (t : ℝ) : ℝ := (-P.F2hat t - P.B2 * P.unom t - P.k4 * P.z4 t - P.z3 t) / P.B2

/-- Filter errors `χ_i := x_{i+1}^c - α_i` ((6.5)). -/
noncomputable def χ1 (t : ℝ) : ℝ := P.q11 t - P.α1 t
noncomputable def χ2 (t : ℝ) : ℝ := P.q21 t - P.α2 t
noncomputable def χ3 (t : ℝ) : ℝ := P.q31 t - P.α3 t

/-- Error signals driving the networks: `ϱ₁ := z₂`, `ϱ₂ := w z₄`. -/
noncomputable def ρ1 (t : ℝ) : ℝ := P.z2 t
noncomputable def ρ2 (t : ℝ) : ℝ := P.w * P.z4 t
/-- Network residuals `δ₁`, `δ₂`, defined by (6.24) with targets `D₁` and `d₂`. -/
noncomputable def δ1 (t : ℝ) : ℝ := P.net1.δ P.D1 t
noncomputable def δ2 (t : ℝ) : ℝ := P.net2.δ P.d2 t

/-- **Lyapunov function (6.29).** The weight on each network term is the reciprocal of
the learning rate applied to it, so for network two `1/γ_{2j} = w/γ̄_{2j}`. -/
noncomputable def V (t : ℝ) : ℝ :=
  (P.z1 t ^ 2 + P.z2 t ^ 2) / 2 + P.w / 2 * (P.z3 t ^ 2 + P.z4 t ^ 2) + P.net1.L t + P.net2.L t

/-- The equations of the closed loop. -/
structure Equations : Prop where
  /-- `B₂ ≠ 0`, so `b` and `u_e` are defined. -/
  B2_ne : P.B2 ≠ 0
  /-- `a₂ ≠ 0` (holds for any `l > 0`, (6.9)). -/
  a2_ne : P.a2 ≠ 0
  /-- the attitude weight is positive -/
  w_pos : 0 < P.w
  /-- Structure of the TWIP ((6.8), proved from (5.40) in
  `flat_coefficients`): the coefficients of `x₂` and `x₄` in `η̇` vanish. -/
  flat1 : P.A1 = P.b * P.A3
  flat5 : P.A5 = P.b * P.A6
  /-- Plant (5.44). -/
  dx1 : ∀ t ≥ 0, HasDerivAt P.x1 (P.x2 t) t
  dx2 : ∀ t ≥ 0, HasDerivAt P.x2
    (P.A1 * P.x2 t + P.A2 * P.x3 t + P.A5 * P.x4 t + P.B1 * P.u t + P.d1 t) t
  dx3 : ∀ t ≥ 0, HasDerivAt P.x3 (P.x4 t) t
  dx4 : ∀ t ≥ 0, HasDerivAt P.x4
    (P.A3 * P.x2 t + P.A4 * P.x3 t + P.A6 * P.x4 t + P.B2 * P.u t + P.d2 t) t
  /-- The reference is differentiable. -/
  dyd : ∀ t ≥ 0, HasDerivAt P.yd (P.yd' t) t
  /-- Command filters (6.4). Only the first equation of each filter,
  `q̇_{i,1} = q_{i,2}`, enters the proof; the second shapes `χ_i`, which is bounded by
  hypothesis (Assumption 6.1). -/
  dq11 : ∀ t ≥ 0, HasDerivAt P.q11 (P.q12 t) t
  dq12 : ∀ t ≥ 0, HasDerivAt P.q12
    (-2 * P.ς 0 * P.ϖ 0 * P.q12 t - P.ϖ 0 ^ 2 * (P.q11 t - P.α1 t)) t
  dq21 : ∀ t ≥ 0, HasDerivAt P.q21 (P.q22 t) t
  dq22 : ∀ t ≥ 0, HasDerivAt P.q22
    (-2 * P.ς 1 * P.ϖ 1 * P.q22 t - P.ϖ 1 ^ 2 * (P.q21 t - P.α2 t)) t
  dq31 : ∀ t ≥ 0, HasDerivAt P.q31 (P.q32 t) t
  dq32 : ∀ t ≥ 0, HasDerivAt P.q32
    (-2 * P.ς 2 * P.ϖ 2 * P.q32 t - P.ϖ 2 ^ 2 * (P.q31 t - P.α3 t)) t
  /-- The applied control is `u = u_nom + u_e` (Section 6.5). -/
  control : ∀ t, P.u t = P.unom t + P.ue t
  /-- Update laws (6.26)–(6.27), network one driven by `ϱ₁ = z₂`, network two by
  `ϱ₂ = w z₄` (its rates are `γ_{2j} = γ̄_{2j}/w`). -/
  upd1 : P.net1.Updates P.ρ1
  upd2 : P.net2.Updates P.ρ2

variable {P}

/-! ### Error dynamics -/

/-- **Equation (6.11).** `ż₁ = z₂ + χ₁ - c₁ z₁`. -/
theorem z1_deriv (h : P.Equations) {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt P.z1 (P.z2 t + P.χ1 t - P.k1 * P.z1 t) t := by
  have := ((h.dx1 t ht).sub ((h.dx3 t ht).const_mul P.b)).sub (h.dyd t ht)
  convert this using 1
  · funext s; rfl
  · simp only [z2, χ1, α1, η]; ring

/-- `η̇ = a₂ x₃ + D₁` ((6.8)): the control and the back-EMF cancel. -/
theorem η_deriv (h : P.Equations) {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt P.η (P.a2 * P.x3 t + P.D1 t) t := by
  have := (h.dx2 t ht).sub ((h.dx4 t ht).const_mul P.b)
  convert this using 1
  · funext s; rfl
  have hB1 : P.B1 = P.b * P.B2 := by rw [b, div_mul_cancel₀ _ h.B2_ne]
  rw [a2, D1, h.flat1, h.flat5, hB1]; ring

/-- **Equation (6.15).** `ż₂ = (F₁ - F̂₁) + a₂ z₃ + a₂ χ₂ - c₂ z₂ - z₁`, where
`F₁ - F̂₁ = D₁ - D̂₁`. The coupling term `a₂ z₃` is retained. -/
theorem z2_deriv (h : P.Equations) {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt P.z2 ((P.D1 t - P.net1.out t) + P.a2 * P.z3 t + P.a2 * P.χ2 t
      - P.k2 * P.z2 t - P.z1 t) t := by
  have := (η_deriv h ht).sub (h.dq11 t ht)
  convert this using 1
  · funext s; rfl
  have e : P.a2 * P.α2 t = -P.F1hat t - P.k2 * P.z2 t - P.z1 t := by
    rw [α2, mul_div_cancel₀ _ h.a2_ne]
  have : P.a2 * P.z3 t + P.a2 * P.χ2 t = P.a2 * P.x3 t - P.a2 * P.α2 t := by
    simp only [z3, χ2]; ring
  rw [show (P.D1 t - P.net1.out t) + P.a2 * P.z3 t + P.a2 * P.χ2 t - P.k2 * P.z2 t - P.z1 t
      = (P.D1 t - P.net1.out t) + (P.a2 * P.z3 t + P.a2 * P.χ2 t) - P.k2 * P.z2 t - P.z1 t
      by ring, this, e, F1hat]
  ring

/-- **Equation (6.17).** `ż₃ = z₄ + χ₃ - c₃ z₃ - (a₂/w) z₂`. -/
theorem z3_deriv (h : P.Equations) {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt P.z3 (P.z4 t + P.χ3 t - P.k3 * P.z3 t - P.a2 / P.w * P.z2 t) t := by
  have := (h.dx3 t ht).sub (h.dq21 t ht)
  convert this using 1
  · funext s; rfl
  · simp only [z4, χ3, α3]; ring

/-- **Equation (6.20).** `ż₄ = (F₂ - F̂₂) - c₄ z₄ - z₃`, where `F₂ - F̂₂ = d₂ - d̂₂`.
The nominal control `u_nom` cancels: it does not appear. -/
theorem z4_deriv (h : P.Equations) {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt P.z4 ((P.d2 t - P.net2.out t) - P.k4 * P.z4 t - P.z3 t) t := by
  have := (h.dx4 t ht).sub (h.dq31 t ht)
  convert this using 1
  · funext s; rfl
  have e : P.B2 * P.u t = -P.F2hat t - P.k4 * P.z4 t - P.z3 t := by
    rw [h.control t, mul_add, ue, mul_div_cancel₀ _ h.B2_ne]; ring
  rw [show P.A3 * P.x2 t + P.A4 * P.x3 t + P.A6 * P.x4 t + P.B2 * P.u t + P.d2 t - P.q32 t
      = P.A3 * P.x2 t + P.A4 * P.x3 t + P.A6 * P.x4 t + (P.B2 * P.u t) + P.d2 t - P.q32 t
      by ring, e, F2hat]
  ring

/-! ### The Lyapunov derivative -/

/-- The derivative of `V` along the closed loop, before any substitution. -/
noncomputable def Vdot (P : Loop a₁ b₁ c₁ a₂ b₂ c₂) (t : ℝ) : ℝ :=
  P.z1 t * (P.z2 t + P.χ1 t - P.k1 * P.z1 t)
  + P.z2 t * ((P.D1 t - P.net1.out t) + P.a2 * P.z3 t + P.a2 * P.χ2 t - P.k2 * P.z2 t - P.z1 t)
  + P.w * (P.z3 t * (P.z4 t + P.χ3 t - P.k3 * P.z3 t - P.a2 / P.w * P.z2 t))
  + P.w * (P.z4 t * ((P.d2 t - P.net2.out t) - P.k4 * P.z4 t - P.z3 t))
  + (-(P.ρ1 t * P.net1.lin t) + P.net1.κ1 * frobInner (P.net1.Wt1 t) (P.net1.What1 t)
      + P.net1.κ2 * (P.net1.wt2 t ⬝ᵥ P.net1.what2 t))
  + (-(P.ρ2 t * P.net2.lin t) + P.net2.κ1 * frobInner (P.net2.Wt1 t) (P.net2.What1 t)
      + P.net2.κ2 * (P.net2.wt2 t ⬝ᵥ P.net2.what2 t))

/-- `V` is differentiable along the closed loop with derivative `Vdot`. -/
theorem hasDerivAt_V (h : P.Equations) (hγ : P.net1.γ1 ≠ 0 ∧ P.net1.γ2 ≠ 0 ∧
    P.net2.γ1 ≠ 0 ∧ P.net2.γ2 ≠ 0) {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt P.V (P.Vdot t) t := by
  obtain ⟨g1, g2, g3, g4⟩ := hγ
  have h1 := (z1_deriv h ht).fun_pow 2
  have h2 := (z2_deriv h ht).fun_pow 2
  have h3 := (z3_deriv h ht).fun_pow 2
  have h4 := (z4_deriv h ht).fun_pow 2
  have hn1 := P.net1.hasDerivAt_L h.upd1 g1 g2 ht
  have hn2 := P.net2.hasDerivAt_L h.upd2 g3 g4 ht
  have := ((((h1.add h2).div_const 2).add (((h3.add h4).const_mul (P.w / 2)))).add hn1).add hn2
  convert this using 1
  · funext s; simp only [V, Pi.add_apply]
  · simp only [Vdot]; push_cast; ring

/-- **The exact derivative.** All three skew pairs (`z₁z₂`, `a₂ z₂z₃`, `w z₃z₄`) and every
term containing both a weight error and an error coordinate cancel identically:
`dV/dt = -c₁z₁² - c₂z₂² - wc₃z₃² - wc₄z₄² + z₁χ₁ + a₂z₂χ₂ + wz₃χ₃ + ϱ₁δ₁ + ϱ₂δ₂
         + Σ κ_{ij} ⟨W̃_{ij}, Ŵ_{ij}⟩`. -/
theorem Vdot_exact (h : P.Equations) (t : ℝ) :
    P.Vdot t = -P.k1 * P.z1 t ^ 2 - P.k2 * P.z2 t ^ 2 - P.w * P.k3 * P.z3 t ^ 2
      - P.w * P.k4 * P.z4 t ^ 2
      + P.z1 t * P.χ1 t + P.a2 * P.z2 t * P.χ2 t + P.w * P.z3 t * P.χ3 t
      + P.ρ1 t * P.δ1 t + P.ρ2 t * P.δ2 t
      + (P.net1.κ1 * frobInner (P.net1.Wt1 t) (P.net1.What1 t)
        + P.net1.κ2 * (P.net1.wt2 t ⬝ᵥ P.net1.what2 t))
      + (P.net2.κ1 * frobInner (P.net2.Wt1 t) (P.net2.What1 t)
        + P.net2.κ2 * (P.net2.wt2 t ⬝ᵥ P.net2.what2 t)) := by
  have hw := h.w_pos.ne'
  simp only [Vdot, ρ1, ρ2, δ1, δ2, Net.δ]
  field_simp
  ring

/-! ### Bounds and the main theorem -/

/-- Hypotheses of Theorem 6.4 on the trajectory, for `t ≥ 0`:
Assumption 6.1 (`|χ_i| ≤ χ̄_i`), the residual bound (6.25), and the ideal-weight
bounds `‖W_{ij}‖_F ≤ W_{ijm}`. -/
structure Bounds (P : Loop a₁ b₁ c₁ a₂ b₂ c₂)
    (χb1 χb2 χb3 δ10 δ11 δ20 δ21 W11m W12m W21m W22m : ℝ) : Prop where
  χ1 : ∀ t ≥ 0, |P.χ1 t| ≤ χb1
  χ2 : ∀ t ≥ 0, |P.χ2 t| ≤ χb2
  χ3 : ∀ t ≥ 0, |P.χ3 t| ≤ χb3
  δ1 : ∀ t ≥ 0, |P.δ1 t| ≤ δ10 + δ11 * Real.sqrt (P.net1.normSq t)
  δ2 : ∀ t ≥ 0, |P.δ2 t| ≤ δ20 + δ21 * Real.sqrt (P.net2.normSq t)
  W11 : frobSq P.net1.W1 ≤ W11m ^ 2
  W12 : nsq P.net1.w2 ≤ W12m ^ 2
  W21 : frobSq P.net2.W1 ≤ W21m ^ 2
  W22 : nsq P.net2.w2 ≤ W22m ^ 2

/-- The gain conditions (6.28), with positive learning rates. -/
structure Gains (P : Loop a₁ b₁ c₁ a₂ b₂ c₂) (δ11 δ21 : ℝ) : Prop where
  k1 : 1 / 2 < P.k1
  k2 : 1 < P.k2
  k3 : 1 / 2 < P.k3
  k4 : 1 / 2 < P.k4
  κ11 : 2 * δ11 ^ 2 < P.net1.κ1
  κ12 : 2 * δ11 ^ 2 < P.net1.κ2
  κ21 : 2 * P.w * δ21 ^ 2 < P.net2.κ1
  κ22 : 2 * P.w * δ21 ^ 2 < P.net2.κ2
  γ11 : 0 < P.net1.γ1
  γ12 : 0 < P.net1.γ2
  γ21 : 0 < P.net2.γ1
  γ22 : 0 < P.net2.γ2

/-- The decay rate: the smallest ratio between a coefficient of (6.35) and the
matching coefficient of `V`. -/
noncomputable def rate (P : Loop a₁ b₁ c₁ a₂ b₂ c₂) (δ11 δ21 : ℝ) : ℝ :=
  min (min (min (2 * (P.k1 - 1 / 2)) (2 * (P.k2 - 1)))
           (min (2 * (P.k3 - 1 / 2)) (2 * (P.k4 - 1 / 2))))
      (min (min (2 * P.net1.γ1 * (P.net1.κ1 / 2 - δ11 ^ 2))
                (2 * P.net1.γ2 * (P.net1.κ2 / 2 - δ11 ^ 2)))
           (min (2 * P.net2.γ1 * (P.net2.κ1 / 2 - P.w * δ21 ^ 2))
                (2 * P.net2.γ2 * (P.net2.κ2 / 2 - P.w * δ21 ^ 2))))

/-- The constant `𝒞` of (6.35). -/
noncomputable def bias (P : Loop a₁ b₁ c₁ a₂ b₂ c₂)
    (χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m : ℝ) : ℝ :=
  χb1 ^ 2 / 2 + P.a2 ^ 2 * χb2 ^ 2 / 2 + P.w / 2 * χb3 ^ 2 + δ10 ^ 2 + P.w * δ20 ^ 2
    + (P.net1.κ1 / 2 * W11m ^ 2 + P.net1.κ2 / 2 * W12m ^ 2
      + P.net2.κ1 / 2 * W21m ^ 2 + P.net2.κ2 / 2 * W22m ^ 2)

theorem rate_pos (hg : P.Gains δ11 δ21) : 0 < P.rate δ11 δ21 := by
  have := hg.k1; have := hg.k2; have := hg.k3; have := hg.k4
  have := hg.κ11; have := hg.κ12; have := hg.κ21; have := hg.κ22
  have := hg.γ11; have := hg.γ12; have := hg.γ21; have := hg.γ22
  simp only [rate, lt_min_iff]
  refine ⟨⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩,
    ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩⟩ <;> apply mul_pos <;> (try positivity) <;> linarith

/-- Residual cross term: `ϱ δ ≤ ϱ²/2 + δ₀² + δ₁² ‖W̃‖_F²` when `|δ| ≤ δ₀ + δ₁ ‖W̃‖_F`. -/
lemma residual_le {ρ δ δ0 δ1 N : ℝ} (hN : 0 ≤ N) (hδ : |δ| ≤ δ0 + δ1 * Real.sqrt N) :
    ρ * δ ≤ ρ ^ 2 / 2 + δ0 ^ 2 + δ1 ^ 2 * N := by
  set s := Real.sqrt N
  have hs : s ^ 2 = N := Real.sq_sqrt hN
  have h1 : δ ^ 2 ≤ (δ0 + δ1 * s) ^ 2 := by
    rw [← sq_abs δ]; exact pow_le_pow_left₀ (abs_nonneg _) hδ 2
  have h2 : (δ0 + δ1 * s) ^ 2 ≤ 2 * δ0 ^ 2 + 2 * δ1 ^ 2 * N := by
    rw [← hs]; linear_combination sq_nonneg (δ0 - δ1 * s)
  linear_combination (1 / 2 : ℝ) * h1 + (1 / 2 : ℝ) * h2 + (1 / 2 : ℝ) * sq_nonneg (ρ - δ)

/-- Filter cross term: `z χ ≤ z²/2 + χ̄²/2` when `|χ| ≤ χ̄`. -/
lemma filter_le {z χ χb : ℝ} (hχ : |χ| ≤ χb) : z * χ ≤ z ^ 2 / 2 + χb ^ 2 / 2 := by
  have : χ ^ 2 ≤ χb ^ 2 := by
    rw [← sq_abs χ]; exact pow_le_pow_left₀ (abs_nonneg _) hχ 2
  nlinarith [sq_nonneg (z - χ)]

/-- **Inequality (6.35), as `dV/dt ≤ -αV + 𝒞`.** -/
theorem Vdot_le (h : P.Equations) (hb : P.Bounds χb1 χb2 χb3 δ10 δ11 δ20 δ21 W11m W12m W21m W22m)
    (hg : P.Gains δ11 δ21) {t : ℝ} (ht : 0 ≤ t) :
    P.Vdot t ≤ -P.rate δ11 δ21 * P.V t
      + P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m := by
  rw [Vdot_exact h t]
  have hw := h.w_pos
  set α := P.rate δ11 δ21
  -- filter terms
  have f1 := filter_le (z := P.z1 t) (hb.χ1 t ht)
  have f2 := filter_le (z := P.z2 t) (hb.χ2 t ht)
  have f2' : P.a2 * P.z2 t * P.χ2 t ≤ P.z2 t ^ 2 / 2 + P.a2 ^ 2 * χb2 ^ 2 / 2 := by
    have := filter_le (z := P.z2 t) (χ := P.a2 * P.χ2 t) (χb := |P.a2| * χb2)
      (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hb.χ2 t ht) (abs_nonneg _))
    rw [mul_pow, sq_abs] at this; linarith
  have f3 := filter_le (z := P.z3 t) (hb.χ3 t ht)
  have f3' : P.w * P.z3 t * P.χ3 t ≤ P.w * (P.z3 t ^ 2 / 2 + χb3 ^ 2 / 2) := by
    rw [mul_assoc]; exact mul_le_mul_of_nonneg_left f3 hw.le
  -- residual terms
  have N1 : 0 ≤ P.net1.normSq t := add_nonneg (frobSq_nonneg _) (nsq_nonneg _)
  have N2 : 0 ≤ P.net2.normSq t := add_nonneg (frobSq_nonneg _) (nsq_nonneg _)
  have r1 := residual_le (ρ := P.ρ1 t) N1 (hb.δ1 t ht)
  have r2 : P.ρ2 t * P.δ2 t ≤ P.w * (P.z4 t ^ 2 / 2 + δ20 ^ 2 + δ21 ^ 2 * P.net2.normSq t) := by
    have := residual_le (ρ := P.z4 t) N2 (hb.δ2 t ht)
    rw [ρ2, mul_assoc]; exact mul_le_mul_of_nonneg_left this hw.le
  -- leakage
  have l1 := P.net1.leakage_le (by linarith [hg.κ11, sq_nonneg δ11])
    (by linarith [hg.κ12, sq_nonneg δ11]) hb.W11 hb.W12 t
  have l2 := P.net2.leakage_le (by nlinarith [hg.κ21, sq_nonneg δ21])
    (by nlinarith [hg.κ22, sq_nonneg δ21]) hb.W21 hb.W22 t
  -- the coefficients dominate α times the terms of V
  have hα1 : α ≤ 2 * (P.k1 - 1 / 2) := by
    simp only [α, rate]; exact (min_le_left _ _).trans ((min_le_left _ _).trans (min_le_left _ _))
  have hα2 : α ≤ 2 * (P.k2 - 1) := by
    simp only [α, rate]; exact (min_le_left _ _).trans ((min_le_left _ _).trans (min_le_right _ _))
  have hα3 : α ≤ 2 * (P.k3 - 1 / 2) := by
    simp only [α, rate]; exact (min_le_left _ _).trans ((min_le_right _ _).trans (min_le_left _ _))
  have hα4 : α ≤ 2 * (P.k4 - 1 / 2) := by
    simp only [α, rate]; exact (min_le_left _ _).trans ((min_le_right _ _).trans (min_le_right _ _))
  have hα5 : α ≤ 2 * P.net1.γ1 * (P.net1.κ1 / 2 - δ11 ^ 2) := by
    simp only [α, rate]; exact (min_le_right _ _).trans ((min_le_left _ _).trans (min_le_left _ _))
  have hα6 : α ≤ 2 * P.net1.γ2 * (P.net1.κ2 / 2 - δ11 ^ 2) := by
    simp only [α, rate]; exact (min_le_right _ _).trans ((min_le_left _ _).trans (min_le_right _ _))
  have hα7 : α ≤ 2 * P.net2.γ1 * (P.net2.κ1 / 2 - P.w * δ21 ^ 2) := by
    simp only [α, rate]; exact (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_left _ _))
  have hα8 : α ≤ 2 * P.net2.γ2 * (P.net2.κ2 / 2 - P.w * δ21 ^ 2) := by
    simp only [α, rate]; exact (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_right _ _))
  have g1 := hg.γ11; have g2 := hg.γ12; have g3 := hg.γ21; have g4 := hg.γ22
  have e1 : α * (1 / (2 * P.net1.γ1) * frobSq (P.net1.Wt1 t))
      ≤ (P.net1.κ1 / 2 - δ11 ^ 2) * frobSq (P.net1.Wt1 t) := by
    have := frobSq_nonneg (P.net1.Wt1 t)
    rw [← mul_assoc]; apply mul_le_mul_of_nonneg_right _ this
    rw [mul_one_div, div_le_iff₀ (by positivity)]; linarith
  have e2 : α * (1 / (2 * P.net1.γ2) * nsq (P.net1.wt2 t))
      ≤ (P.net1.κ2 / 2 - δ11 ^ 2) * nsq (P.net1.wt2 t) := by
    have := nsq_nonneg (P.net1.wt2 t)
    rw [← mul_assoc]; apply mul_le_mul_of_nonneg_right _ this
    rw [mul_one_div, div_le_iff₀ (by positivity)]; linarith
  have e3 : α * (1 / (2 * P.net2.γ1) * frobSq (P.net2.Wt1 t))
      ≤ (P.net2.κ1 / 2 - P.w * δ21 ^ 2) * frobSq (P.net2.Wt1 t) := by
    have := frobSq_nonneg (P.net2.Wt1 t)
    rw [← mul_assoc]; apply mul_le_mul_of_nonneg_right _ this
    rw [mul_one_div, div_le_iff₀ (by positivity)]; linarith
  have e4 : α * (1 / (2 * P.net2.γ2) * nsq (P.net2.wt2 t))
      ≤ (P.net2.κ2 / 2 - P.w * δ21 ^ 2) * nsq (P.net2.wt2 t) := by
    have := nsq_nonneg (P.net2.wt2 t)
    rw [← mul_assoc]; apply mul_le_mul_of_nonneg_right _ this
    rw [mul_one_div, div_le_iff₀ (by positivity)]; linarith
  have z1e : α * (P.z1 t ^ 2 / 2) ≤ (P.k1 - 1 / 2) * P.z1 t ^ 2 := by
    calc α * (P.z1 t ^ 2 / 2) = α / 2 * P.z1 t ^ 2 := by ring
      _ ≤ (P.k1 - 1 / 2) * P.z1 t ^ 2 :=
        mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
  have z2e : α * (P.z2 t ^ 2 / 2) ≤ (P.k2 - 1) * P.z2 t ^ 2 := by
    calc α * (P.z2 t ^ 2 / 2) = α / 2 * P.z2 t ^ 2 := by ring
      _ ≤ (P.k2 - 1) * P.z2 t ^ 2 :=
        mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
  have z3e : α * (P.w / 2 * P.z3 t ^ 2) ≤ P.w * (P.k3 - 1 / 2) * P.z3 t ^ 2 := by
    calc α * (P.w / 2 * P.z3 t ^ 2) = α / 2 * (P.w * P.z3 t ^ 2) := by ring
      _ ≤ (P.k3 - 1 / 2) * (P.w * P.z3 t ^ 2) :=
        mul_le_mul_of_nonneg_right (by linarith) (mul_nonneg hw.le (sq_nonneg _))
      _ = P.w * (P.k3 - 1 / 2) * P.z3 t ^ 2 := by ring
  have z4e : α * (P.w / 2 * P.z4 t ^ 2) ≤ P.w * (P.k4 - 1 / 2) * P.z4 t ^ 2 := by
    calc α * (P.w / 2 * P.z4 t ^ 2) = α / 2 * (P.w * P.z4 t ^ 2) := by ring
      _ ≤ (P.k4 - 1 / 2) * (P.w * P.z4 t ^ 2) :=
        mul_le_mul_of_nonneg_right (by linarith) (mul_nonneg hw.le (sq_nonneg _))
      _ = P.w * (P.k4 - 1 / 2) * P.z4 t ^ 2 := by ring
  have hV : α * P.V t = α * (P.z1 t ^ 2 / 2) + α * (P.z2 t ^ 2 / 2)
      + α * (P.w / 2 * P.z3 t ^ 2) + α * (P.w / 2 * P.z4 t ^ 2)
      + α * (1 / (2 * P.net1.γ1) * frobSq (P.net1.Wt1 t))
      + α * (1 / (2 * P.net1.γ2) * nsq (P.net1.wt2 t))
      + α * (1 / (2 * P.net2.γ1) * frobSq (P.net2.Wt1 t))
      + α * (1 / (2 * P.net2.γ2) * nsq (P.net2.wt2 t)) := by
    simp only [V, Net.L]; ring
  have hN1 : P.net1.normSq t = frobSq (P.net1.Wt1 t) + nsq (P.net1.wt2 t) := rfl
  have hN2 : P.net2.normSq t = frobSq (P.net2.Wt1 t) + nsq (P.net2.wt2 t) := rfl
  rw [hN1] at r1; rw [hN2] at r2
  simp only [ρ1] at r1 ⊢
  unfold bias
  linear_combination f1 + f2' + f3' + r1 + r2 + l1 + l2 + e1 + e2 + e3 + e4
    + z1e + z2e + z3e + z4e + hV

/-- **Theorem 6.4 (closed-loop boundedness).** Under the closed-loop equations,
the trajectory bounds and the gain conditions, for every `t ≥ 0`
`V(t) ≤ e^{-αt} V(0) + (𝒞/α)(1 - e^{-αt})`, with `α = rate > 0` and `𝒞 = bias`. -/
theorem closed_loop_bound (h : P.Equations)
    (hb : P.Bounds χb1 χb2 χb3 δ10 δ11 δ20 δ21 W11m W12m W21m W22m)
    (hg : P.Gains δ11 δ21) :
    ∀ t ≥ 0, P.V t ≤ Real.exp (-P.rate δ11 δ21 * t) * P.V 0
      + P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21
        * (1 - Real.exp (-P.rate δ11 δ21 * t)) := by
  have hγ : P.net1.γ1 ≠ 0 ∧ P.net1.γ2 ≠ 0 ∧ P.net2.γ1 ≠ 0 ∧ P.net2.γ2 ≠ 0 :=
    ⟨hg.γ11.ne', hg.γ12.ne', hg.γ21.ne', hg.γ22.ne'⟩
  exact comparison (rate_pos hg) (fun t ht => hasDerivAt_V h hγ ht)
    (fun t ht => Vdot_le h hb hg ht)

/-- Each error coordinate obeys `z_i(t)² ≤ 2(e^{-αt}V(0) + 𝒞/α)` (with an extra factor
`1/w` for `z₃`, `z₄`), so it is bounded and ultimately within `√(2𝒞/α)` of zero
(`√(2𝒞/(wα))` for `z₃`, `z₄`), at a rate independent of the initial time. -/
theorem uub_z (h : P.Equations)
    (hb : P.Bounds χb1 χb2 χb3 δ10 δ11 δ20 δ21 W11m W12m W21m W22m)
    (hg : P.Gains δ11 δ21) {t : ℝ} (ht : 0 ≤ t) :
    let B := Real.exp (-P.rate δ11 δ21 * t) * P.V 0
      + P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21
    P.z1 t ^ 2 ≤ 2 * B ∧ P.z2 t ^ 2 ≤ 2 * B ∧ P.w * P.z3 t ^ 2 ≤ 2 * B ∧
      P.w * P.z4 t ^ 2 ≤ 2 * B := by
  intro B
  have hV := closed_loop_bound h hb hg t ht
  have hα := rate_pos hg
  have hC : 0 ≤ P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21 := by
    apply div_nonneg _ hα.le
    have := h.w_pos
    have k11 : 0 ≤ P.net1.κ1 := by linarith [hg.κ11, sq_nonneg δ11]
    have k12 : 0 ≤ P.net1.κ2 := by linarith [hg.κ12, sq_nonneg δ11]
    have k21 : 0 ≤ P.net2.κ1 := by nlinarith [hg.κ21, sq_nonneg δ21]
    have k22 : 0 ≤ P.net2.κ2 := by nlinarith [hg.κ22, sq_nonneg δ21]
    unfold bias; positivity
  have hE : 0 ≤ Real.exp (-P.rate δ11 δ21 * t) := (Real.exp_pos _).le
  have hVB : P.V t ≤ B := by
    simp only [B]
    have : P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21
        * (1 - Real.exp (-P.rate δ11 δ21 * t))
        ≤ P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21 := by
      apply mul_le_of_le_one_right hC; linarith
    linarith
  have hL1 : 0 ≤ P.net1.L t := by
    have := frobSq_nonneg (P.net1.Wt1 t); have := nsq_nonneg (P.net1.wt2 t)
    have := hg.γ11; have := hg.γ12; unfold Net.L; positivity
  have hL2 : 0 ≤ P.net2.L t := by
    have := frobSq_nonneg (P.net2.Wt1 t); have := nsq_nonneg (P.net2.wt2 t)
    have := hg.γ21; have := hg.γ22; unfold Net.L; positivity
  have hw := h.w_pos
  have := sq_nonneg (P.z1 t); have := sq_nonneg (P.z2 t)
  have := mul_nonneg hw.le (sq_nonneg (P.z3 t)); have := mul_nonneg hw.le (sq_nonneg (P.z4 t))
  simp only [V] at hVB
  refine ⟨by nlinarith, by nlinarith, by nlinarith, by nlinarith⟩

/-- Each weight error obeys `‖W̃_{ij}(t)‖² ≤ 2γ_{ij}(e^{-αt}V(0) + 𝒞/α)`: bounded, and
ultimately within `√(2γ_{ij}𝒞/α)`. -/
theorem uub_weights (h : P.Equations)
    (hb : P.Bounds χb1 χb2 χb3 δ10 δ11 δ20 δ21 W11m W12m W21m W22m)
    (hg : P.Gains δ11 δ21) {t : ℝ} (ht : 0 ≤ t) :
    let B := Real.exp (-P.rate δ11 δ21 * t) * P.V 0
      + P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21
    frobSq (P.net1.Wt1 t) ≤ 2 * P.net1.γ1 * B ∧ nsq (P.net1.wt2 t) ≤ 2 * P.net1.γ2 * B ∧
      frobSq (P.net2.Wt1 t) ≤ 2 * P.net2.γ1 * B ∧ nsq (P.net2.wt2 t) ≤ 2 * P.net2.γ2 * B := by
  intro B
  have hV := closed_loop_bound h hb hg t ht
  have hα := rate_pos hg
  have hC : 0 ≤ P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21 := by
    apply div_nonneg _ hα.le
    have := h.w_pos
    have k11 : 0 ≤ P.net1.κ1 := by linarith [hg.κ11, sq_nonneg δ11]
    have k12 : 0 ≤ P.net1.κ2 := by linarith [hg.κ12, sq_nonneg δ11]
    have k21 : 0 ≤ P.net2.κ1 := by nlinarith [hg.κ21, sq_nonneg δ21]
    have k22 : 0 ≤ P.net2.κ2 := by nlinarith [hg.κ22, sq_nonneg δ21]
    unfold bias; positivity
  have hVB : P.V t ≤ B := by
    simp only [B]
    have : P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21
        * (1 - Real.exp (-P.rate δ11 δ21 * t))
        ≤ P.bias χb1 χb2 χb3 δ10 δ20 W11m W12m W21m W22m / P.rate δ11 δ21 := by
      apply mul_le_of_le_one_right hC; have := Real.exp_pos (-P.rate δ11 δ21 * t); linarith
    linarith
  have hw := h.w_pos
  have a1 := frobSq_nonneg (P.net1.Wt1 t); have a2 := nsq_nonneg (P.net1.wt2 t)
  have a3 := frobSq_nonneg (P.net2.Wt1 t); have a4 := nsq_nonneg (P.net2.wt2 t)
  have g1 := hg.γ11; have g2 := hg.γ12; have g3 := hg.γ21; have g4 := hg.γ22
  have hz : 0 ≤ (P.z1 t ^ 2 + P.z2 t ^ 2) / 2 + P.w / 2 * (P.z3 t ^ 2 + P.z4 t ^ 2) := by
    positivity
  have t1 : 0 ≤ 1 / (2 * P.net1.γ1) * frobSq (P.net1.Wt1 t) := by positivity
  have t2 : 0 ≤ 1 / (2 * P.net1.γ2) * nsq (P.net1.wt2 t) := by positivity
  have t3 : 0 ≤ 1 / (2 * P.net2.γ1) * frobSq (P.net2.Wt1 t) := by positivity
  have t4 : 0 ≤ 1 / (2 * P.net2.γ2) * nsq (P.net2.wt2 t) := by positivity
  simp only [V, Net.L] at hVB
  have key : ∀ {γ X : ℝ}, 0 < γ → 1 / (2 * γ) * X ≤ B → X ≤ 2 * γ * B := by
    intro γ X hγ hX
    rw [one_div_mul_eq_div, div_le_iff₀ (by positivity)] at hX; linarith
  refine ⟨key g1 (by linarith), key g2 (by linarith), key g3 (by linarith), key g4 (by linarith)⟩

end Loop

end TwipDmso.Controller
