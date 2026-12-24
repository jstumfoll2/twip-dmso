/-
# Chapter 3: the discrete-time modified state observer (DMSO)

This file states the plant, observer and adaptation law of Chapter 3 and proves,
from those equations and the thesis's assumptions alone:

* Lemma 3.5  (`System.err`): the state-error recursion (3.8), `e_{k+1} = A e_k + B ζ_k`;
* Lemma 3.6  (`System.werr`): the weight-error recursion (3.9);
* Proposition 3.7 (`System.exact_difference`): the exact Lyapunov first difference (3.11),
  in which every cross term between the weight error and the state error cancels;
* Theorem 3.8: the bound (3.17) on `ΔV_k` (`System.master`); the thresholds `b_e`, `b_ψ`
  of (3.18) (`System.decrease_of_e_large`, `System.decrease_of_psi_large`); part (a), the
  time-average bound (3.19) (`System.time_average`, `System.time_average_limsup`); part (b),
  boundedness when the weight error is bounded (`System.uub_lyapunov`,
  `System.uub_lyapunov_eventually`, `System.uub_direct`);
* Corollary 3.9 (`simple_conditions`, `simple_conditions_converse`, `limit_be`, `limit_bpsi`);
* Corollary 3.10 (`System.deadbeat`).

Numbers refer to the thesis as built from `docs/thesis` on `main` (`docs/twip_thesis.pdf`).

Conventions. Vectors are functions `Fin n → ℝ`, matrices are `Matrix`, `M *ᵥ v` is the
matrix–vector product, `u ⬝ᵥ v` is `uᵀv`, `Mᵀ` is the transpose, `vecMulVec φ ξ` is the
outer product `φ ξᵀ`. `nrm v` is the Euclidean norm `‖v‖`, `nsq v = ‖v‖²` and
`frobSq M = ‖M‖_F² = Tr(MᵀM)` (see `TwipDmso/Basic.lean`).
-/
import TwipDmso.Basic

open Matrix Finset Filter Topology

namespace TwipDmso.Observer

/-- The data of Chapter 3: plant and observer matrices, the adaptation gain, the unknown
uncertainty `f`, the basis `φ`, the ideal weights `W`, and the signals. `n` states, `m`
inputs, `p` uncertain channels, `l` basis functions. -/
structure System (n m p l : ℕ) where
  /-- discretized system matrix -/
  F : Matrix (Fin n) (Fin n) ℝ
  /-- discretized input matrix -/
  G : Matrix (Fin n) (Fin m) ℝ
  /-- selection matrix (Assumption 3.2) -/
  B : Matrix (Fin n) (Fin p) ℝ
  /-- observer gain -/
  K : Matrix (Fin n) (Fin n) ℝ
  /-- adaptation gain -/
  Γ : ℝ
  /-- the unknown uncertainty (Assumption 3.1) -/
  f : (Fin n → ℝ) → (Fin p → ℝ)
  /-- the basis (Assumption 3.3) -/
  φ : (Fin n → ℝ) → (Fin l → ℝ)
  /-- the ideal weights (Assumption 3.3) -/
  W : Matrix (Fin l) (Fin p) ℝ
  /-- plant state `x_k` (measured: `y_k = x_k`) -/
  x : ℕ → Fin n → ℝ
  /-- control `u_k` -/
  u : ℕ → Fin m → ℝ
  /-- observer state `x̂_k` -/
  xhat : ℕ → Fin n → ℝ
  /-- weight estimate `Ŵ_k` -/
  What : ℕ → Matrix (Fin l) (Fin p) ℝ

variable {n m p l : ℕ}

namespace System

variable (S : System n m p l)

/-- Error-injection matrix `A := F - K` ((3.5)). -/
def A : Matrix (Fin n) (Fin n) ℝ := S.F - S.K
/-- State estimation error `e_k := x_k - x̂_k`. -/
def e (k : ℕ) : Fin n → ℝ := S.x k - S.xhat k
/-- Weight error `W̃_k := W - Ŵ_k`. -/
def Wt (k : ℕ) : Matrix (Fin l) (Fin p) ℝ := S.W - S.What k
/-- `φ_k := φ(x_k)`. -/
def φk (k : ℕ) : Fin l → ℝ := S.φ (S.x k)
/-- Network reconstruction error, defined by `f(x_k) = Wᵀφ_k + ε_k` ((3.3)). -/
def ε (k : ℕ) : Fin p → ℝ := S.f (S.x k) - S.Wᵀ *ᵥ S.φk k
/-- Functional approximation error `ψ_k := W̃_kᵀ φ_k` ((3.7)). -/
def ψ (k : ℕ) : Fin p → ℝ := (S.Wt k)ᵀ *ᵥ S.φk k
/-- Total reconstruction error `ζ_k := ψ_k + ε_k`. -/
def ζ (k : ℕ) : Fin p → ℝ := S.ψ k + S.ε k
/-- `a_k := Bᵀ A e_k`. -/
def a (k : ℕ) : Fin p → ℝ := S.Bᵀ *ᵥ (S.A *ᵥ S.e k)
/-- `ξ_k := a_k + ζ_k` (Lemma 3.6). -/
def ξ (k : ℕ) : Fin p → ℝ := S.a k + S.ζ k
/-- `γ_k := Γ ‖φ_k‖²` (Proposition 3.7). -/
def γ (k : ℕ) : ℝ := S.Γ * nsq (S.φk k)
/-- Lyapunov candidate `V_k = ‖e_k‖² + Γ⁻¹ ‖W̃_k‖_F²` ((3.10)). -/
noncomputable def V (k : ℕ) : ℝ := nsq (S.e k) + (1 / S.Γ) * frobSq (S.Wt k)

end System

/-- The equations of Chapter 3. Only `BᵀB = I` is assumed of the selection matrix; the
thesis notes that this is the only property of `B` its proof uses. -/
structure Equations (S : System n m p l) : Prop where
  /-- Assumption 3.2, equation (3.2): `BᵀB = I`. -/
  selection : S.Bᵀ * S.B = 1
  /-- Plant (3.1): `x_{k+1} = F x_k + G u_k + B f(x_k)`. -/
  plant : ∀ k, S.x (k + 1) = S.F *ᵥ S.x k + S.G *ᵥ S.u k + S.B *ᵥ S.f (S.x k)
  /-- Observer (3.4) with `y_k = x_k`:
  `x̂_{k+1} = F x̂_k + G u_k + B Ŵ_kᵀ φ(x_k) + K (x_k - x̂_k)`. -/
  observer : ∀ k, S.xhat (k + 1) = S.F *ᵥ S.xhat k + S.G *ᵥ S.u k
      + S.B *ᵥ ((S.What k)ᵀ *ᵥ S.φ (S.x k)) + S.K *ᵥ (S.x k - S.xhat k)
  /-- Adaptation law (3.6): `Ŵ_{k+1} = Ŵ_k + Γ φ_k e_{k+1}ᵀ B`. -/
  update : ∀ k, S.What (k + 1) = S.What k + S.Γ • (vecMulVec (S.φ (S.x k)) (S.e (k + 1)) * S.B)

/-- The constant `c₁ := 1 + γ̄ (1 + 1/ν)` of (3.14), with `γ̄ = Γ φ_max²`. -/
noncomputable def c₁ (Γ φmax ν : ℝ) : ℝ := 1 + Γ * φmax ^ 2 * (1 + 1 / ν)
/-- The constant `c₂ := 1 - γ̄ (1 + ν)` of (3.14). -/
noncomputable def c₂ (Γ φmax ν : ℝ) : ℝ := 1 - Γ * φmax ^ 2 * (1 + ν)
/-- The contraction factor `μ := σ̄ √c₁` of (3.14). -/
noncomputable def μ (σ Γ φmax ν : ℝ) : ℝ := σ * Real.sqrt (c₁ Γ φmax ν)
/-- Ultimate bound `b_e := √c₁ ε_N / (1 - μ)` ((3.18)). -/
noncomputable def b_e (σ Γ φmax ν εN : ℝ) : ℝ :=
  Real.sqrt (c₁ Γ φmax ν) * εN / (1 - μ σ Γ φmax ν)
/-- Ultimate bound `b_ψ := ε_N √(c₁ / (c₂ (1 - μ²)))` ((3.18)). -/
noncomputable def b_ψ (σ Γ φmax ν εN : ℝ) : ℝ :=
  εN * Real.sqrt (c₁ Γ φmax ν / (c₂ Γ φmax ν * (1 - μ σ Γ φmax ν ^ 2)))
/-- Right-hand side of the time-average bound (3.19): `c₁ ε_N² (1 + μ²)/(1 - μ²)`. -/
noncomputable def Cavg (σ Γ φmax ν εN : ℝ) : ℝ :=
  c₁ Γ φmax ν * εN ^ 2 * (1 + μ σ Γ φmax ν ^ 2) / (1 - μ σ Γ φmax ν ^ 2)

lemma one_le_c₁ {Γ φmax ν : ℝ} (hΓ : 0 ≤ Γ) (hν : 0 < ν) : 1 ≤ c₁ Γ φmax ν := by
  unfold c₁; have : 0 ≤ Γ * φmax ^ 2 * (1 + 1 / ν) := by positivity
  linarith

lemma μ_sq {σ Γ φmax ν : ℝ} (hΓ : 0 ≤ Γ) (hν : 0 < ν) :
    μ σ Γ φmax ν ^ 2 = σ ^ 2 * c₁ Γ φmax ν := by
  rw [μ, mul_pow, Real.sq_sqrt (by linarith [one_le_c₁ (φmax := φmax) hΓ hν])]

lemma μ_nonneg {σ Γ φmax ν : ℝ} (hσ : 0 ≤ σ) : 0 ≤ μ σ Γ φmax ν :=
  mul_nonneg hσ (Real.sqrt_nonneg _)

/-- (C2) forces `σ̄ < 1`, because `c₁ ≥ 1`. -/
lemma sigma_lt_one {σ Γ φmax ν : ℝ} (hΓ : 0 ≤ Γ) (hν : 0 < ν) (hσ : 0 ≤ σ)
    (hC2 : μ σ Γ φmax ν < 1) : σ < 1 := by
  have h1 : 1 ≤ Real.sqrt (c₁ Γ φmax ν) := by
    rw [Real.le_sqrt zero_le_one (by linarith [one_le_c₁ (φmax := φmax) hΓ hν])]
    simpa using one_le_c₁ (φmax := φmax) hΓ hν
  have : σ ≤ μ σ Γ φmax ν := by unfold μ; nlinarith
  linarith

/-- The hypotheses of Theorem 3.8 other than the equations: a positive adaptation
gain; `σ` bounds the gain of `A` (`‖Av‖ ≤ σ‖v‖` for all `v`; the least such `σ` is
`σ_max(A)`, so the theorem holds in particular with `σ = σ_max(A)`); and the bounds of
Assumption 3.3 along the trajectory. -/
structure Bounds (S : System n m p l) (σ εN φmax : ℝ) : Prop where
  Γ_pos : 0 < S.Γ
  σ_nonneg : 0 ≤ σ
  gain : ∀ v, nrm (S.A *ᵥ v) ≤ σ * nrm v
  eps : ∀ k, nrm (S.ε k) ≤ εN
  phi : ∀ k, nrm (S.φk k) ≤ φmax

namespace System

variable {S : System n m p l}

/-! ## Error dynamics (Lemmas 3.5 and 3.6) -/

/-- **Lemma 3.5.** `e_{k+1} = A e_k + B ζ_k`. -/
theorem err (h : Equations S) (k : ℕ) : S.e (k + 1) = S.A *ᵥ S.e k + S.B *ᵥ S.ζ k := by
  have hf : S.f (S.x k) = S.Wᵀ *ᵥ S.φk k + S.ε k := by rw [ε]; abel
  simp only [e, h.plant k, h.observer k, A, ζ, ψ, Wt, hf, φk, sub_mulVec, mulVec_sub,
    mulVec_add, transpose_sub]
  abel

/-- `Bᵀ e_{k+1} = ξ_k`, using `BᵀB = I`. -/
theorem transpose_mulVec_err (h : Equations S) (k : ℕ) : S.Bᵀ *ᵥ S.e (k + 1) = S.ξ k := by
  rw [err h k, mulVec_add, mulVec_mulVec (S.ζ k) S.Bᵀ S.B, h.selection, one_mulVec]; rfl

/-- **Lemma 3.6.** `W̃_{k+1} = W̃_k - Γ φ_k ξ_kᵀ`. -/
theorem werr (h : Equations S) (k : ℕ) :
    S.Wt (k + 1) = S.Wt k - S.Γ • vecMulVec (S.φk k) (S.ξ k) := by
  have hu : vecMulVec (S.φ (S.x k)) (S.e (k + 1)) * S.B = vecMulVec (S.φk k) (S.ξ k) := by
    rw [vecMulVec_mul, ← mulVec_transpose, transpose_mulVec_err h k]; rfl
  simp only [Wt, h.update k, hu]
  abel

/-! ## The exact first difference (Proposition 3.7) -/

/-- Weight term (3.12) (times `Γ`):
`‖W̃_{k+1}‖_F² = ‖W̃_k‖_F² - 2Γ ξ_kᵀψ_k + Γ² ‖φ_k‖² ‖ξ_k‖²`. -/
theorem weight_term (h : Equations S) (k : ℕ) :
    frobSq (S.Wt (k + 1)) = frobSq (S.Wt k) - 2 * S.Γ * (S.ξ k ⬝ᵥ S.ψ k)
      + S.Γ ^ 2 * (nsq (S.φk k) * nsq (S.ξ k)) := by
  rw [werr h k, frobSq_sub_smul_vecMulVec]; rfl

/-- State term (3.13): `‖e_{k+1}‖² = ‖Ae_k‖² + 2 a_kᵀζ_k + ‖ζ_k‖²`. -/
theorem state_term (h : Equations S) (k : ℕ) :
    nsq (S.e (k + 1)) = nsq (S.A *ᵥ S.e k) + 2 * (S.a k ⬝ᵥ S.ζ k) + nsq (S.ζ k) := by
  rw [err h k, nsq_add, nsq_mulVec_of_orthonormal h.selection, dotProduct_comm, mulVec_dot,
    dotProduct_comm]
  rfl

/-- **Proposition 3.7 (exact difference), equation (3.11).**
`ΔV_k = -‖e_k‖² + ‖Ae_k‖² + 2a_kᵀε_k + ‖ε_k‖² - ‖ψ_k‖² + γ_k ‖a_k + ζ_k‖²`.
No inequality is used: the cross terms `a_kᵀψ_k` and `ψ_kᵀε_k` cancel identically. -/
theorem exact_difference (h : Equations S) (hΓ : S.Γ ≠ 0) (k : ℕ) :
    S.V (k + 1) - S.V k = -nsq (S.e k) + nsq (S.A *ᵥ S.e k) + 2 * (S.a k ⬝ᵥ S.ε k)
      + nsq (S.ε k) - nsq (S.ψ k) + S.γ k * nsq (S.a k + S.ζ k) := by
  have h1 : S.a k ⬝ᵥ S.ζ k = S.a k ⬝ᵥ S.ψ k + S.a k ⬝ᵥ S.ε k := dotProduct_add _ _ _
  have h2 : nsq (S.ζ k) = nsq (S.ψ k) + 2 * (S.ψ k ⬝ᵥ S.ε k) + nsq (S.ε k) := nsq_add _ _
  have h3 : S.ξ k ⬝ᵥ S.ψ k = S.a k ⬝ᵥ S.ψ k + nsq (S.ψ k) + S.ψ k ⬝ᵥ S.ε k := by
    simp only [ξ, ζ, add_dotProduct, nsq, dotProduct_comm (S.ε k)]; ring
  have hξ : S.ξ k = S.a k + S.ζ k := rfl
  rw [V, V, weight_term h k, state_term h k, h1, h2, h3, γ, ← hξ]
  field_simp
  ring

/-! ## Theorem 3.8 -/

variable {σ εN φmax : ℝ}

lemma V_nonneg (hb : Bounds S σ εN φmax) (k : ℕ) : 0 ≤ S.V k := by
  have := hb.Γ_pos
  have := nsq_nonneg (S.e k)
  have := frobSq_nonneg (S.Wt k)
  unfold V; positivity

lemma εN_nonneg (hb : Bounds S σ εN φmax) : 0 ≤ εN := (nrm_nonneg _).trans (hb.eps 0)

lemma φmax_nonneg (hb : Bounds S σ εN φmax) : 0 ≤ φmax := (nrm_nonneg _).trans (hb.phi 0)

/-- **Inequality (3.17).** Under the bounds, for any `ν > 0`,
`ΔV_k ≤ -‖e_k‖² + c₁ (σ̄‖e_k‖ + ε_N)² - c₂ ‖ψ_k‖²`.
Neither (C1) nor (C2) is needed for this step. -/
theorem master (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ} (hν : 0 < ν) (k : ℕ) :
    S.V (k + 1) - S.V k ≤ -nrm (S.e k) ^ 2 + c₁ S.Γ φmax ν * (σ * nrm (S.e k) + εN) ^ 2
      - c₂ S.Γ φmax ν * nrm (S.ψ k) ^ 2 := by
  have hεN := εN_nonneg hb
  have hΓ := hb.Γ_pos
  set Ae := nrm (S.A *ᵥ S.e k) with hAe
  set w := nrm (S.ψ k) with hw
  set s := Ae + εN with hs
  set γb := S.Γ * φmax ^ 2 with hγb
  have hAe0 : 0 ≤ Ae := nrm_nonneg _
  have hw0 : 0 ≤ w := nrm_nonneg _
  have hs0 : 0 ≤ s := by positivity
  have hγb0 : 0 ≤ γb := by positivity
  -- Step 1: ‖Ae‖² + 2aᵀε + ‖ε‖² ≤ (‖Ae‖ + ε_N)², using ‖a‖ ≤ ‖Ae‖ (since BᵀB = I).
  have h1 : nsq (S.A *ᵥ S.e k) + 2 * (S.a k ⬝ᵥ S.ε k) + nsq (S.ε k) ≤ s ^ 2 := by
    have ha : nrm (S.a k) ≤ Ae := nrm_transpose_mulVec_le h.selection _
    have hd := dot_le (S.a k) (S.ε k)
    have hm : nrm (S.a k) * nrm (S.ε k) ≤ Ae * εN :=
      mul_le_mul ha (hb.eps k) (nrm_nonneg _) hAe0
    have hsq := nsq_le_of_nrm_le (hb.eps k)
    have hA2 : nsq (S.A *ᵥ S.e k) = Ae ^ 2 := (nrm_sq _).symm
    rw [hA2, hs]; nlinarith
  -- Step 2: ‖a + ζ‖ ≤ s + w.
  have h2 : nsq (S.a k + S.ζ k) ≤ (s + w) ^ 2 := by
    apply nsq_le_of_nrm_le
    have t1 := nrm_add_le (S.a k) (S.ζ k)
    have t2 := nrm_add_le (S.ψ k) (S.ε k)
    have ha : nrm (S.a k) ≤ Ae := nrm_transpose_mulVec_le h.selection _
    have := hb.eps k
    simp only [ζ] at t1 ⊢
    linarith
  -- Step 3: γ_k ≤ γ̄.
  have h3 : S.γ k ≤ γb := mul_le_mul_of_nonneg_left (nsq_le_of_nrm_le (hb.phi k)) hΓ.le
  have h3' : 0 ≤ S.γ k := mul_nonneg hΓ.le (nsq_nonneg _)
  have h4 : S.γ k * nsq (S.a k + S.ζ k) ≤ γb * (s + w) ^ 2 :=
    mul_le_mul h3 h2 (nsq_nonneg _) hγb0
  -- Step 4: Young's inequality, once.
  have h5 : γb * (s + w) ^ 2 ≤ γb * ((1 + 1 / ν) * s ^ 2 + (1 + ν) * w ^ 2) :=
    mul_le_mul_of_nonneg_left (young_sq s w hν) hγb0
  -- Step 5: ‖Ae‖ ≤ σ̄ ‖e‖.
  have h6 : c₁ S.Γ φmax ν * s ^ 2 ≤ c₁ S.Γ φmax ν * (σ * nrm (S.e k) + εN) ^ 2 := by
    apply mul_le_mul_of_nonneg_left _ (by linarith [one_le_c₁ (φmax := φmax) hΓ.le hν])
    exact pow_le_pow_left₀ hs0 (by linarith [hb.gain (S.e k)]) 2
  have hc : c₁ S.Γ φmax ν * s ^ 2 - c₂ S.Γ φmax ν * w ^ 2
      = s ^ 2 - w ^ 2 + γb * ((1 + 1 / ν) * s ^ 2 + (1 + ν) * w ^ 2) := by
    unfold c₁ c₂; rw [hγb]; ring
  rw [exact_difference h hΓ.ne' k, ← nrm_sq (S.e k), ← nrm_sq (S.ψ k), ← hw]
  linarith

/-- First branch of (3.18): under (C1) and (C2), `ΔV_k < 0` whenever `‖e_k‖ > b_e`. -/
theorem decrease_of_e_large (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ} (hν : 0 < ν)
    (hC1 : 0 < c₂ S.Γ φmax ν) (hC2 : μ σ S.Γ φmax ν < 1) (k : ℕ)
    (he : b_e σ S.Γ φmax ν εN < nrm (S.e k)) : S.V (k + 1) - S.V k < 0 := by
  have hΓ := hb.Γ_pos
  have hεN := εN_nonneg hb
  set t := nrm (S.e k)
  set r := Real.sqrt (c₁ S.Γ φmax ν)
  have hr0 : 0 ≤ r := Real.sqrt_nonneg _
  have hr2 : r ^ 2 = c₁ S.Γ φmax ν := Real.sq_sqrt (by linarith [one_le_c₁ (φmax := φmax) hΓ.le hν])
  have hμ : μ σ S.Γ φmax ν = σ * r := rfl
  have h1 : r * εN < t * (1 - σ * r) := by
    rw [b_e, hμ, div_lt_iff₀ (by rw [← hμ]; linarith)] at he; exact he
  have hlt : r * (σ * t + εN) < t := by nlinarith
  have hpos : 0 ≤ r * (σ * t + εN) := by
    have := hb.σ_nonneg; have := nrm_nonneg (S.e k); positivity
  have hsq : c₁ S.Γ φmax ν * (σ * t + εN) ^ 2 < t ^ 2 := by
    rw [← hr2]; nlinarith
  have := master h hb hν k
  have : 0 ≤ c₂ S.Γ φmax ν * nrm (S.ψ k) ^ 2 := by positivity
  linarith

/-- The concave quadratic `g(t) = c₁(σ̄t + ε_N)² - t²` is at most `c₁ε_N²/(1 - μ²)`. -/
lemma g_le {σ εN c μ' : ℝ} (hμ2 : μ' ^ 2 = σ ^ 2 * c) (hC2 : μ' ^ 2 < 1) (t : ℝ) :
    c * (σ * t + εN) ^ 2 - t ^ 2 ≤ c * εN ^ 2 / (1 - μ' ^ 2) := by
  rw [le_div_iff₀ (by linarith)]
  have key : (c * (σ * t + εN) ^ 2 - t ^ 2) * (1 - μ' ^ 2)
      = c * εN ^ 2 - ((1 - μ' ^ 2) * t - c * σ * εN) ^ 2 := by
    rw [hμ2]; ring
  rw [key]; nlinarith [sq_nonneg ((1 - μ' ^ 2) * t - c * σ * εN)]

/-- Second branch of (3.18): under (C1) and (C2), `ΔV_k < 0` whenever `‖ψ_k‖ > b_ψ`. -/
theorem decrease_of_psi_large (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ} (hν : 0 < ν)
    (hC1 : 0 < c₂ S.Γ φmax ν) (hC2 : μ σ S.Γ φmax ν < 1) (k : ℕ)
    (hψ : b_ψ σ S.Γ φmax ν εN < nrm (S.ψ k)) : S.V (k + 1) - S.V k < 0 := by
  have hΓ := hb.Γ_pos
  have hεN := εN_nonneg hb
  set c1 := c₁ S.Γ φmax ν
  set c2 := c₂ S.Γ φmax ν
  set μ' := μ σ S.Γ φmax ν
  have hμ0 : 0 ≤ μ' := μ_nonneg hb.σ_nonneg
  have hμ2 : μ' ^ 2 = σ ^ 2 * c1 := μ_sq hΓ.le hν
  have hμ1 : μ' ^ 2 < 1 := by nlinarith
  have hc1 : 0 < c1 := by linarith [one_le_c₁ (φmax := φmax) hΓ.le hν]
  have harg : 0 ≤ c1 / (c2 * (1 - μ' ^ 2)) := by
    apply div_nonneg hc1.le; apply mul_nonneg hC1.le; linarith
  have hb0 : 0 ≤ b_ψ σ S.Γ φmax ν εN := mul_nonneg hεN (Real.sqrt_nonneg _)
  have hbsq : b_ψ σ S.Γ φmax ν εN ^ 2 = εN ^ 2 * (c1 / (c2 * (1 - μ' ^ 2))) := by
    rw [b_ψ, mul_pow, Real.sq_sqrt harg]
  have hw2 : b_ψ σ S.Γ φmax ν εN ^ 2 < nrm (S.ψ k) ^ 2 := by
    exact pow_lt_pow_left₀ hψ hb0 two_ne_zero
  have hcw : c1 * εN ^ 2 / (1 - μ' ^ 2) < c2 * nrm (S.ψ k) ^ 2 := by
    have : c2 * b_ψ σ S.Γ φmax ν εN ^ 2 = c1 * εN ^ 2 / (1 - μ' ^ 2) := by
      rw [hbsq]; field_simp
    rw [← this]; exact mul_lt_mul_of_pos_left hw2 hC1
  have hg := g_le hμ2 hμ1 (nrm (S.e k)) (εN := εN)
  have := master h hb hν k
  linarith

/-- The one-step inequality behind part (a): Young's inequality with weight
`(1 - μ²)/(2μ²)` gives `ΔV_k ≤ -(1-μ²)/2 ‖e_k‖² - c₂‖ψ_k‖² + c₁ε_N²(1+μ²)/(1-μ²)`. -/
theorem step_bound (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ} (hν : 0 < ν)
    (hC2 : μ σ S.Γ φmax ν < 1) (k : ℕ) :
    S.V (k + 1) - S.V k ≤ -((1 - μ σ S.Γ φmax ν ^ 2) / 2 * nrm (S.e k) ^ 2
      + c₂ S.Γ φmax ν * nrm (S.ψ k) ^ 2) + Cavg σ S.Γ φmax ν εN := by
  have hΓ := hb.Γ_pos
  set c1 := c₁ S.Γ φmax ν
  set μ' := μ σ S.Γ φmax ν
  have hμ0 : 0 ≤ μ' := μ_nonneg hb.σ_nonneg
  have hμ2 : μ' ^ 2 = σ ^ 2 * c1 := μ_sq hΓ.le hν
  have hμ1 : 0 < 1 - μ' ^ 2 := by nlinarith
  set t := nrm (S.e k)
  -- c₁(σ̄t + ε_N)² ≤ (1+μ²)/2 t² + c₁ε_N²(1+μ²)/(1-μ²)
  have hsplit : c1 * (σ * t + εN) ^ 2 ≤ (1 + μ' ^ 2) / 2 * t ^ 2
      + c1 * εN ^ 2 * (1 + μ' ^ 2) / (1 - μ' ^ 2) := by
    have key : ((1 + μ' ^ 2) / 2 * t ^ 2 + c1 * εN ^ 2 * (1 + μ' ^ 2) / (1 - μ' ^ 2)
        - c1 * (σ * t + εN) ^ 2) * (1 - μ' ^ 2)
        = ((1 - μ' ^ 2) * t - 2 * c1 * σ * εN) ^ 2 / 2 := by
      field_simp; rw [hμ2]; ring
    have : 0 ≤ ((1 + μ' ^ 2) / 2 * t ^ 2 + c1 * εN ^ 2 * (1 + μ' ^ 2) / (1 - μ' ^ 2)
        - c1 * (σ * t + εN) ^ 2) := by
      by_contra hneg
      push Not at hneg
      have : ((1 + μ' ^ 2) / 2 * t ^ 2 + c1 * εN ^ 2 * (1 + μ' ^ 2) / (1 - μ' ^ 2)
        - c1 * (σ * t + εN) ^ 2) * (1 - μ' ^ 2) < 0 := mul_neg_of_neg_of_pos hneg hμ1
      rw [key] at this
      have := sq_nonneg ((1 - μ' ^ 2) * t - 2 * c1 * σ * εN)
      linarith
    linarith
  have := master h hb hν k
  unfold Cavg
  linarith

end System

/-! ## Telescoping and time averages -/

/-- If `V ≥ 0` and `V_{k+1} - V_k ≤ -q_k + C` for every `k`, then
`∑_{k<N} q_k ≤ V_0 + N C`. -/
lemma sum_le_of_step {V q : ℕ → ℝ} {C : ℝ} (hV : ∀ k, 0 ≤ V k)
    (hstep : ∀ k, V (k + 1) - V k ≤ -q k + C) (N : ℕ) :
    ∑ k ∈ range N, q k ≤ V 0 + N * C := by
  have : ∀ N, ∑ k ∈ range N, q k ≤ V 0 - V N + N * C := by
    intro N
    induction N with
    | zero => simp
    | succ N ih =>
      rw [Finset.sum_range_succ]; push_cast
      have := hstep N; linarith
  linarith [this N, hV N]

/-- Finite-horizon form of the average bound: `(1/N) ∑_{k<N} q_k ≤ C + V_0/N`. -/
lemma average_le_of_step {V q : ℕ → ℝ} {C : ℝ} (hV : ∀ k, 0 ≤ V k)
    (hstep : ∀ k, V (k + 1) - V k ≤ -q k + C) {N : ℕ} (hN : 0 < N) :
    (1 / (N : ℝ)) * ∑ k ∈ range N, q k ≤ C + V 0 / N := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have := sum_le_of_step hV hstep N
  rw [div_mul_eq_mul_div, one_mul, div_le_iff₀ hN']
  rw [add_mul, div_mul_cancel₀ _ hN'.ne']
  linarith

/-- `limsup_{N→∞} (1/N) ∑_{k<N} q_k ≤ C` when `q ≥ 0`. -/
lemma limsup_average_le_of_step {V q : ℕ → ℝ} {C : ℝ} (hV : ∀ k, 0 ≤ V k)
    (hq : ∀ k, 0 ≤ q k) (hstep : ∀ k, V (k + 1) - V k ≤ -q k + C) :
    limsup (fun N : ℕ => (1 / (N : ℝ)) * ∑ k ∈ range N, q k) atTop ≤ C := by
  have hcob : IsCoboundedUnder (· ≤ ·) atTop
      (fun N : ℕ => (1 / (N : ℝ)) * ∑ k ∈ range N, q k) := by
    apply isCoboundedUnder_le_of_le atTop (x := 0)
    intro N; apply mul_nonneg (by positivity) (Finset.sum_nonneg fun k _ => hq k)
  apply le_of_forall_pos_le_add
  intro δ hδ
  apply limsup_le_of_le hcob
  rw [eventually_atTop]
  refine ⟨Nat.ceil (V 0 / δ) + 1, fun N hN => ?_⟩
  have hN0 : 0 < N := by omega
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN0
  have h1 := average_le_of_step hV hstep hN0
  have h2 : V 0 / N ≤ δ := by
    rw [div_le_iff₀ hN']
    have : V 0 / δ ≤ N := by
      have := Nat.le_ceil (V 0 / δ)
      have : (Nat.ceil (V 0 / δ) : ℝ) + 1 ≤ N := by exact_mod_cast hN
      linarith
    rw [div_le_iff₀ hδ] at this; linarith
  linarith

namespace System

variable {S : System n m p l} {σ εN φmax : ℝ}

/-- **Theorem 3.8 (a), finite-horizon form.** For every `N ≥ 1`,
`(1/N) ∑_{k<N} [(1-μ²)/2 ‖e_k‖² + c₂‖ψ_k‖²] ≤ c₁ε_N²(1+μ²)/(1-μ²) + V_0/N`. -/
theorem time_average (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ} (hν : 0 < ν)
    (hC2 : μ σ S.Γ φmax ν < 1) {N : ℕ} (hN : 0 < N) :
    (1 / (N : ℝ)) * ∑ k ∈ range N, ((1 - μ σ S.Γ φmax ν ^ 2) / 2 * nrm (S.e k) ^ 2
      + c₂ S.Γ φmax ν * nrm (S.ψ k) ^ 2) ≤ Cavg σ S.Γ φmax ν εN + S.V 0 / N :=
  average_le_of_step (V_nonneg hb) (step_bound h hb hν hC2) hN

/-- **Theorem 3.8 (a), equation (3.19).** Under (C1) and (C2),
`limsup_{N→∞} (1/N) ∑_{k<N} [(1-μ²)/2 ‖e_k‖² + c₂‖ψ_k‖²] ≤ c₁ ε_N² (1+μ²)/(1-μ²)`,
with no assumption on the weight error. -/
theorem time_average_limsup (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ} (hν : 0 < ν)
    (hC1 : 0 < c₂ S.Γ φmax ν) (hC2 : μ σ S.Γ φmax ν < 1) :
    limsup (fun N : ℕ => (1 / (N : ℝ)) * ∑ k ∈ range N,
      ((1 - μ σ S.Γ φmax ν ^ 2) / 2 * nrm (S.e k) ^ 2 + c₂ S.Γ φmax ν * nrm (S.ψ k) ^ 2))
      atTop ≤ Cavg σ S.Γ φmax ν εN := by
  have hμ0 : 0 ≤ μ σ S.Γ φmax ν := μ_nonneg hb.σ_nonneg
  have hμ1 : 0 ≤ 1 - μ σ S.Γ φmax ν ^ 2 := by nlinarith
  apply limsup_average_le_of_step (V_nonneg hb) _ (step_bound h hb hν hC2)
  intro k; positivity

/-! ## Part (b): bounded weight error -/

/-- `‖ψ_k‖ ≤ W̄ φ_max` when `‖W̃_k‖_F ≤ W̄`. -/
theorem psi_bound (hb : Bounds S σ εN φmax) {Wbar : ℝ} (hW0 : 0 ≤ Wbar)
    (hW : frobSq (S.Wt k) ≤ Wbar ^ 2) : nrm (S.ψ k) ≤ Wbar * φmax := by
  rw [nrm_le_iff (mul_nonneg hW0 (φmax_nonneg hb))]
  calc nsq (S.ψ k) ≤ frobSq (S.Wt k) * nsq (S.φk k) := nsq_transpose_mulVec_le_frobSq _ _
    _ ≤ Wbar ^ 2 * φmax ^ 2 :=
        mul_le_mul hW (nsq_le_of_nrm_le (hb.phi k)) (nsq_nonneg _) (sq_nonneg _)
    _ = (Wbar * φmax) ^ 2 := by ring

/-- **Theorem 3.8 (b), Lyapunov form.** If `‖W̃_k‖_F ≤ W̄` for all `k`, then with
`ρ := (1+μ²)/2 < 1` and `V_∞ := W̄²/Γ + 2 c₁ε_N²(1+μ²)/(1-μ²)²`,
`V_k ≤ ρᵏ V_0 + (1 - ρᵏ) V_∞`, so `‖e_k‖² ≤ ρᵏ V_0 + V_∞`: the error converges
exponentially into a ball, at a rate that does not depend on the initial time.
This replaces the appeal to the Lyapunov extension theorem by an explicit estimate. -/
theorem uub_lyapunov (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ} (hν : 0 < ν)
    (hC1 : 0 < c₂ S.Γ φmax ν) (hC2 : μ σ S.Γ φmax ν < 1) {Wbar : ℝ}
    (hW : ∀ k, frobSq (S.Wt k) ≤ Wbar ^ 2) (k : ℕ) :
    S.V k ≤ ((1 + μ σ S.Γ φmax ν ^ 2) / 2) ^ k * S.V 0
      + (1 - ((1 + μ σ S.Γ φmax ν ^ 2) / 2) ^ k)
        * (Wbar ^ 2 / S.Γ + 2 * Cavg σ S.Γ φmax ν εN / (1 - μ σ S.Γ φmax ν ^ 2)) := by
  have hΓ := hb.Γ_pos
  set μ' := μ σ S.Γ φmax ν with hμ'
  have hμ0 : 0 ≤ μ' := μ_nonneg hb.σ_nonneg
  have hμ1 : 0 < 1 - μ' ^ 2 := by nlinarith
  set ρ := (1 + μ' ^ 2) / 2 with hρ
  set Vinf := Wbar ^ 2 / S.Γ + 2 * Cavg σ S.Γ φmax ν εN / (1 - μ' ^ 2)
  have hρ0 : 0 ≤ ρ := by positivity
  -- one step: V_{k+1} ≤ ρ V_k + (1 - ρ) V_∞
  have hstep : ∀ j, S.V (j + 1) ≤ ρ * S.V j + (1 - ρ) * Vinf := by
    intro j
    have hs := step_bound h hb hν hC2 j
    rw [← hμ'] at hs
    have hψ : 0 ≤ c₂ S.Γ φmax ν * nrm (S.ψ j) ^ 2 := by positivity
    have he : S.V j - Wbar ^ 2 / S.Γ ≤ nrm (S.e j) ^ 2 := by
      rw [nrm_sq, V]
      have : 1 / S.Γ * frobSq (S.Wt j) ≤ Wbar ^ 2 / S.Γ := by
        rw [one_div_mul_eq_div]; exact div_le_div_of_nonneg_right (hW j) hΓ.le
      linarith
    have : (1 - ρ) * Vinf = (1 - μ' ^ 2) / 2 * (Wbar ^ 2 / S.Γ) + Cavg σ S.Γ φmax ν εN := by
      simp only [ρ, Vinf]; field_simp; ring
    rw [this]
    have hm : (1 - μ' ^ 2) / 2 * (S.V j - Wbar ^ 2 / S.Γ) ≤ (1 - μ' ^ 2) / 2 * nrm (S.e j) ^ 2 :=
      mul_le_mul_of_nonneg_left he (by linarith)
    have hρV : ρ * S.V j = S.V j - (1 - μ' ^ 2) / 2 * S.V j := by rw [hρ]; ring
    rw [hρV]
    linarith
  induction k with
  | zero => simp
  | succ j ih =>
    have := hstep j
    calc S.V (j + 1) ≤ ρ * S.V j + (1 - ρ) * Vinf := this
      _ ≤ ρ * (ρ ^ j * S.V 0 + (1 - ρ ^ j) * Vinf) + (1 - ρ) * Vinf := by
          gcongr
      _ = ρ ^ (j + 1) * S.V 0 + (1 - ρ ^ (j + 1)) * Vinf := by ring

/-- Consequence of `uub_lyapunov` in the form of the definition of uniform ultimate
boundedness: for every margin `δ > 0` there is a time `K` after which
`‖e_k‖² ≤ V_∞ + δ`. `K` is any time with `ρᴷ V̄₀ < δ`, where `V̄₀` bounds `V_0`, so it
depends on the initial condition only through `V̄₀` (uniformity). -/
theorem uub_lyapunov_eventually (h : Equations S) (hb : Bounds S σ εN φmax) {ν : ℝ}
    (hν : 0 < ν) (hC1 : 0 < c₂ S.Γ φmax ν) (hC2 : μ σ S.Γ φmax ν < 1) {Wbar : ℝ}
    (hW : ∀ k, frobSq (S.Wt k) ≤ Wbar ^ 2) {V0bar : ℝ} (hV0 : S.V 0 ≤ V0bar) {δ : ℝ}
    (hδ : 0 < δ) :
    ∃ K : ℕ, ((1 + μ σ S.Γ φmax ν ^ 2) / 2) ^ K * V0bar < δ ∧ ∀ k ≥ K,
      nrm (S.e k) ^ 2 ≤ Wbar ^ 2 / S.Γ + 2 * Cavg σ S.Γ φmax ν εN / (1 - μ σ S.Γ φmax ν ^ 2)
        + δ := by
  have hΓ := hb.Γ_pos
  set μ' := μ σ S.Γ φmax ν
  have hμ0 : 0 ≤ μ' := μ_nonneg hb.σ_nonneg
  have hμ1 : 0 < 1 - μ' ^ 2 := by nlinarith
  set ρ := (1 + μ' ^ 2) / 2
  have hρ0 : 0 ≤ ρ := by positivity
  have hρ1 : ρ < 1 := by simp only [ρ]; linarith
  set Vinf := Wbar ^ 2 / S.Γ + 2 * Cavg σ S.Γ φmax ν εN / (1 - μ' ^ 2)
  have hVinf : 0 ≤ Vinf := by
    have : 0 ≤ Cavg σ S.Γ φmax ν εN := by
      unfold Cavg
      have := one_le_c₁ (φmax := φmax) hΓ.le hν
      apply div_nonneg _ hμ1.le; positivity
    positivity
  have hV00 : 0 ≤ V0bar := (V_nonneg hb 0).trans hV0
  -- ρ^k V̄₀ → 0
  have ht : Tendsto (fun k : ℕ => ρ ^ k * V0bar) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hρ0 hρ1).mul_const V0bar
  obtain ⟨K, hK⟩ := (ht.eventually (gt_mem_nhds hδ)).exists_forall_of_atTop
  refine ⟨K, hK K le_rfl, fun k hk => ?_⟩
  have h1 := uub_lyapunov h hb hν hC1 hC2 hW k
  have h2 : nrm (S.e k) ^ 2 ≤ S.V k := by
    rw [nrm_sq, V]
    have := frobSq_nonneg (S.Wt k)
    have : 0 ≤ 1 / S.Γ * frobSq (S.Wt k) := by positivity
    linarith
  have h3 : ρ ^ k * S.V 0 ≤ ρ ^ k * V0bar := mul_le_mul_of_nonneg_left hV0 (by positivity)
  have h4 : (1 - ρ ^ k) * Vinf ≤ Vinf := by
    have : 0 ≤ ρ ^ k := by positivity
    nlinarith
  have := hK k hk
  linarith

/-- **Theorem 3.8 (b), direct form.** If `‖W̃_k‖_F ≤ W̄` for all `k` and `σ̄ < 1`
(which (C2) implies), the error recursion alone gives
`‖e_k‖ ≤ σ̄ᵏ ‖e_0‖ + (W̄ φ_max + ε_N)/(1 - σ̄)`. No Lyapunov function is needed, and the
bound does not grow as `Γ → 0`, unlike the Lyapunov bound `V_∞`, which contains `W̄²/Γ`. -/
theorem uub_direct (h : Equations S) (hb : Bounds S σ εN φmax) (hσ1 : σ < 1) {Wbar : ℝ}
    (hW0 : 0 ≤ Wbar) (hW : ∀ k, frobSq (S.Wt k) ≤ Wbar ^ 2) (k : ℕ) :
    nrm (S.e k) ≤ σ ^ k * nrm (S.e 0) + (Wbar * φmax + εN) / (1 - σ) := by
  have hσ0 := hb.σ_nonneg
  have hεN := εN_nonneg hb
  have hφ := φmax_nonneg hb
  set β := Wbar * φmax + εN
  have hβ : 0 ≤ β := by positivity
  set R := β / (1 - σ)
  have hR : 0 ≤ R := div_nonneg hβ (by linarith)
  have hRβ : σ * R + β = R := by simp only [R]; field_simp; ring
  have hstep : ∀ j, nrm (S.e (j + 1)) ≤ σ * nrm (S.e j) + β := by
    intro j
    rw [err h j]
    have t1 := nrm_add_le (S.A *ᵥ S.e j) (S.B *ᵥ S.ζ j)
    have t2 := hb.gain (S.e j)
    have t3 := nrm_add_le (S.ψ j) (S.ε j)
    have t4 := psi_bound hb hW0 (hW j)
    have t5 := hb.eps j
    rw [nrm_mulVec_of_orthonormal h.selection] at t1
    simp only [ζ] at t1 ⊢
    linarith
  have key : ∀ j, nrm (S.e j) - R ≤ σ ^ j * (nrm (S.e 0) - R) := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
      have := hstep j
      calc nrm (S.e (j + 1)) - R ≤ σ * nrm (S.e j) + β - R := by linarith
        _ = σ * (nrm (S.e j) - R) := by linarith [hRβ]
        _ ≤ σ * (σ ^ j * (nrm (S.e 0) - R)) := mul_le_mul_of_nonneg_left ih hσ0
        _ = σ ^ (j + 1) * (nrm (S.e 0) - R) := by ring
  have := key k
  have : 0 ≤ σ ^ k * R := by positivity
  nlinarith

/-! ## Corollary 3.10 -/

/-- **Corollary 3.10.** With `K = F` (so `A = 0`) and `γ̄ = Γφ_max² < 1`,
`ΔV_k ≤ -‖e_k‖² + ε_N²/(1 - γ̄)`, with no condition on `A`. -/
theorem deadbeat (h : Equations S) (hb : Bounds S σ εN φmax) (hK : S.K = S.F)
    (hγ1 : S.Γ * φmax ^ 2 < 1) (k : ℕ) :
    S.V (k + 1) - S.V k ≤ -nrm (S.e k) ^ 2 + εN ^ 2 / (1 - S.Γ * φmax ^ 2) := by
  have hΓ := hb.Γ_pos
  have hA : S.A = 0 := by simp [A, hK]
  have ha : S.a k = 0 := by simp [a, hA]
  have hd := exact_difference h hΓ.ne' k
  simp only [ha, hA, zero_mulVec, nsq_zero, zero_dotProduct, zero_add, mul_zero,
    add_zero] at hd
  set γk := S.γ k
  have hγ : γk ≤ S.Γ * φmax ^ 2 := mul_le_mul_of_nonneg_left (nsq_le_of_nrm_le (hb.phi k)) hΓ.le
  have hγ0 : 0 ≤ γk := mul_nonneg hΓ.le (nsq_nonneg _)
  have hγ1' : 0 < 1 - γk := by linarith
  set P := nsq (S.ψ k)
  set D := S.ψ k ⬝ᵥ S.ε k
  set E := nsq (S.ε k)
  have hζ : nsq (S.ζ k) = P + 2 * D + E := nsq_add _ _
  -- completing the square: ‖(1-γ)ψ - γε‖² ≥ 0
  have hsq : 0 ≤ (1 - γk) ^ 2 * P - 2 * γk * (1 - γk) * D + γk ^ 2 * E := by
    have := nsq_nonneg ((1 - γk) • S.ψ k - γk • S.ε k)
    rw [nsq_sub, nsq_smul, nsq_smul, smul_dotProduct, dotProduct_smul] at this
    simp only [smul_eq_mul] at this
    nlinarith
  have hE : E ≤ εN ^ 2 := nsq_le_of_nrm_le (hb.eps k)
  have h1 : E - P + γk * (P + 2 * D + E) ≤ E / (1 - γk) := by
    rw [le_div_iff₀ hγ1']; nlinarith
  have h2 : E / (1 - γk) ≤ εN ^ 2 / (1 - S.Γ * φmax ^ 2) := by
    apply div_le_div₀ (sq_nonneg _) hE (by linarith) (by linarith)
  rw [hd, hζ, ← nrm_sq (S.e k)]
  linarith

end System

/-! ## Corollary 3.9 (simple sufficient conditions, `ν = 1`) -/

/-- **Corollary 3.9.** With `ν = 1`, the conditions (C1) and (C2) hold when
`σ̄ < 1`, `Γφ_max² < 1/2` and `2σ̄² Γφ_max² < 1 - σ̄²`. The last is the thesis's
`Γφ_max² < (1 - σ̄²)/(2σ̄²)` multiplied out, which also covers `σ̄ = 0`. -/
theorem simple_conditions {σ Γ φmax : ℝ} (hσ0 : 0 ≤ σ) (hΓ : 0 ≤ Γ)
    (h1 : Γ * φmax ^ 2 < 1 / 2) (h2 : 2 * σ ^ 2 * (Γ * φmax ^ 2) < 1 - σ ^ 2) :
    0 < c₂ Γ φmax 1 ∧ μ σ Γ φmax 1 < 1 := by
  constructor
  · unfold c₂; linarith
  · have hμ2 := μ_sq (σ := σ) (φmax := φmax) hΓ one_pos
    have hc : c₁ Γ φmax 1 = 1 + 2 * (Γ * φmax ^ 2) := by unfold c₁; ring
    have hμ0 : 0 ≤ μ σ Γ φmax 1 := μ_nonneg hσ0
    have : μ σ Γ φmax 1 ^ 2 < 1 := by rw [hμ2, hc]; nlinarith
    nlinarith

/-- Conversely, with `ν = 1`, (C2) can hold for some `Γ ≥ 0` only if `σ̄ < 1`. -/
theorem simple_conditions_converse {σ Γ φmax : ℝ} (hσ0 : 0 ≤ σ) (hΓ : 0 ≤ Γ)
    (hC2 : μ σ Γ φmax 1 < 1) : σ < 1 :=
  sigma_lt_one hΓ one_pos hσ0 hC2

/-- `√c₁ → 1` as `Γ → 0`. -/
lemma tendsto_sqrt_c₁ (φmax : ℝ) :
    Tendsto (fun Γ => Real.sqrt (c₁ Γ φmax 1)) (𝓝 0) (𝓝 1) := by
  have hc : ∀ Γ, c₁ Γ φmax 1 = 1 + Γ * φmax ^ 2 * 2 := fun Γ => by unfold c₁; norm_num
  have : Continuous (fun Γ : ℝ => Real.sqrt (1 + Γ * φmax ^ 2 * 2)) := by fun_prop
  simpa [hc] using this.tendsto 0

/-- Limit of `b_e` as `Γ → 0` ((3.21), `ν = 1`): `b_e → ε_N/(1 - σ̄)`. -/
theorem limit_be {σ φmax εN : ℝ} (hσ : σ < 1) :
    Tendsto (fun Γ => b_e σ Γ φmax 1 εN) (𝓝 0) (𝓝 (εN / (1 - σ))) := by
  have h1 := tendsto_sqrt_c₁ φmax
  have h2 : Tendsto (fun Γ => 1 - μ σ Γ φmax 1) (𝓝 0) (𝓝 (1 - σ * 1)) :=
    tendsto_const_nhds.sub (h1.const_mul σ)
  have := (h1.mul_const εN).div h2 (by linarith : (1 : ℝ) - σ * 1 ≠ 0)
  rw [one_mul, mul_one] at this
  exact this

/-- Limit of `b_ψ` as `Γ → 0` ((3.21), `ν = 1`): `b_ψ → ε_N/√(1 - σ̄²)`. -/
theorem limit_bpsi {σ φmax εN : ℝ} (hσ0 : 0 ≤ σ) (hσ : σ < 1) :
    Tendsto (fun Γ => b_ψ σ Γ φmax 1 εN) (𝓝 0) (𝓝 (εN / Real.sqrt (1 - σ ^ 2))) := by
  have hc1 : Tendsto (fun Γ => c₁ Γ φmax 1) (𝓝 0) (𝓝 1) := by
    have hc : ∀ Γ, c₁ Γ φmax 1 = 1 + Γ * φmax ^ 2 * 2 := fun Γ => by unfold c₁; norm_num
    have : Continuous (fun Γ : ℝ => 1 + Γ * φmax ^ 2 * 2) := by fun_prop
    simpa [hc] using this.tendsto 0
  have hc2 : Tendsto (fun Γ => c₂ Γ φmax 1) (𝓝 0) (𝓝 1) := by
    have hc : ∀ Γ, c₂ Γ φmax 1 = 1 - Γ * φmax ^ 2 * 2 := fun Γ => by unfold c₂; norm_num
    have : Continuous (fun Γ : ℝ => 1 - Γ * φmax ^ 2 * 2) := by fun_prop
    simpa [hc] using this.tendsto 0
  have hμ : Tendsto (fun Γ => μ σ Γ φmax 1) (𝓝 0) (𝓝 (σ * 1)) :=
    (tendsto_sqrt_c₁ φmax).const_mul σ
  have hden : Tendsto (fun Γ => c₂ Γ φmax 1 * (1 - μ σ Γ φmax 1 ^ 2)) (𝓝 0)
      (𝓝 (1 * (1 - (σ * 1) ^ 2))) := hc2.mul (tendsto_const_nhds.sub (hμ.pow 2))
  have hne : (1 : ℝ) * (1 - (σ * 1) ^ 2) ≠ 0 := by nlinarith
  have := ((hc1.div hden hne).sqrt).const_mul εN
  have hv : εN * Real.sqrt (1 / (1 * (1 - (σ * 1) ^ 2))) = εN / Real.sqrt (1 - σ ^ 2) := by
    simp [Real.sqrt_inv, div_eq_mul_inv]
  rw [hv] at this
  simpa [b_ψ] using this

end TwipDmso.Observer
