/-
Copyright (c) 2026. Released under the same terms as the twip-dmso repository.

# Euclidean and Frobenius norms on plain vectors and matrices

The thesis works with column vectors in `ℝⁿ` and real matrices, with `‖v‖` the
Euclidean norm and `‖M‖_F² = Tr(MᵀM)` the Frobenius norm (Chapter 3, Notation).

Vectors here are plain functions `Fin n → ℝ` and matrices are Mathlib's `Matrix`.
Mathlib's default norm on `Fin n → ℝ` is the *maximum* norm, not the Euclidean one,
so this file defines the Euclidean norm explicitly as `√(vᵀv)` and proves the few
facts about it that the proofs use: Cauchy–Schwarz, the triangle inequality, and
that a matrix with orthonormal columns (`BᵀB = I`) preserves lengths and its
transpose does not increase them.
-/
import Mathlib

open Matrix Finset

namespace TwipDmso

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-! ## Squared Euclidean norm and Euclidean norm -/

/-- Squared Euclidean norm, `‖v‖² = vᵀv`. -/
def nsq (v : ι → ℝ) : ℝ := v ⬝ᵥ v

/-- Euclidean norm, `‖v‖ = √(vᵀv)`. -/
noncomputable def nrm (v : ι → ℝ) : ℝ := Real.sqrt (nsq v)

lemma nsq_nonneg (v : ι → ℝ) : 0 ≤ nsq v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

lemma nrm_nonneg (v : ι → ℝ) : 0 ≤ nrm v := Real.sqrt_nonneg _

@[simp] lemma nrm_sq (v : ι → ℝ) : nrm v ^ 2 = nsq v := Real.sq_sqrt (nsq_nonneg v)

lemma nsq_eq_sum (v : ι → ℝ) : nsq v = ∑ i, v i ^ 2 := by
  simp [nsq, dotProduct, sq]

lemma nsq_add (u v : ι → ℝ) : nsq (u + v) = nsq u + 2 * (u ⬝ᵥ v) + nsq v := by
  simp only [nsq, add_dotProduct, dotProduct_add, dotProduct_comm v u]; ring

lemma nsq_sub (u v : ι → ℝ) : nsq (u - v) = nsq u - 2 * (u ⬝ᵥ v) + nsq v := by
  simp only [nsq, sub_dotProduct, dotProduct_sub, dotProduct_comm v u]; ring

lemma nsq_smul (c : ℝ) (v : ι → ℝ) : nsq (c • v) = c ^ 2 * nsq v := by
  simp only [nsq, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring

@[simp] lemma nsq_zero : nsq (0 : ι → ℝ) = 0 := by simp [nsq]

@[simp] lemma nrm_zero : nrm (0 : ι → ℝ) = 0 := by simp [nrm]

/-- Cauchy–Schwarz for the dot product, squared form. -/
lemma dot_sq_le (u v : ι → ℝ) : (u ⬝ᵥ v) ^ 2 ≤ nsq u * nsq v := by
  simpa [dotProduct, nsq_eq_sum] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v

/-- Cauchy–Schwarz: `|uᵀv| ≤ ‖u‖ ‖v‖`. -/
lemma abs_dot_le (u v : ι → ℝ) : |u ⬝ᵥ v| ≤ nrm u * nrm v := by
  rw [nrm, nrm, ← Real.sqrt_mul (nsq_nonneg u)]
  exact Real.abs_le_sqrt (dot_sq_le u v)

lemma dot_le (u v : ι → ℝ) : u ⬝ᵥ v ≤ nrm u * nrm v :=
  le_trans (le_abs_self _) (abs_dot_le u v)

/-- `‖v‖ ≤ c` as a statement about squares, for `c ≥ 0`. -/
lemma nrm_le_iff {v : ι → ℝ} {c : ℝ} (hc : 0 ≤ c) : nrm v ≤ c ↔ nsq v ≤ c ^ 2 := by
  rw [nrm, Real.sqrt_le_iff]; simp [hc]

lemma nsq_le_of_nrm_le {v : ι → ℝ} {c : ℝ} (h : nrm v ≤ c) : nsq v ≤ c ^ 2 :=
  (nrm_le_iff ((nrm_nonneg v).trans h)).1 h

/-- Triangle inequality for the Euclidean norm. -/
lemma nrm_add_le (u v : ι → ℝ) : nrm (u + v) ≤ nrm u + nrm v := by
  rw [nrm_le_iff (add_nonneg (nrm_nonneg u) (nrm_nonneg v)), nsq_add]
  have h := dot_le u v
  have hu := nrm_sq u
  have hv := nrm_sq v
  nlinarith

lemma nrm_sub_le (u v : ι → ℝ) : nrm (u - v) ≤ nrm u + nrm v := by
  have h := nrm_add_le u (-v)
  have : nrm (-v) = nrm v := by simp [nrm, nsq]
  rw [sub_eq_add_neg]; linarith

lemma nrm_smul (c : ℝ) (v : ι → ℝ) : nrm (c • v) = |c| * nrm v := by
  rw [nrm, nsq_smul, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs, nrm]

/-! ## Matrices with orthonormal columns (Assumption 3.2) -/

/-- Moving a matrix across the dot product: `(Bw)ᵀu = wᵀ(Bᵀu)`. -/
lemma mulVec_dot (B : Matrix ι κ ℝ) (w : κ → ℝ) (u : ι → ℝ) :
    (B *ᵥ w) ⬝ᵥ u = w ⬝ᵥ (Bᵀ *ᵥ u) := by
  rw [dotProduct_comm, dotProduct_mulVec, mulVec_transpose, dotProduct_comm]

section Selection

variable [DecidableEq κ] {B : Matrix ι κ ℝ}

/-- If `BᵀB = I` then `B` preserves lengths: `‖Bw‖² = ‖w‖²`. -/
lemma nsq_mulVec_of_orthonormal (hB : Bᵀ * B = 1) (w : κ → ℝ) :
    nsq (B *ᵥ w) = nsq w := by
  rw [nsq, mulVec_dot, mulVec_mulVec, hB, one_mulVec, nsq]

lemma nrm_mulVec_of_orthonormal (hB : Bᵀ * B = 1) (w : κ → ℝ) :
    nrm (B *ᵥ w) = nrm w := by
  rw [nrm, nsq_mulVec_of_orthonormal hB, nrm]

/-- If `BᵀB = I` then `Bᵀ` does not increase lengths: `‖Bᵀv‖ ≤ ‖v‖`.
This is the step "since ‖B‖ = 1, ‖a_k‖ ≤ ‖Ae_k‖" of the thesis. The proof is
`‖v‖² - ‖Bᵀv‖² = ‖v - BBᵀv‖² ≥ 0`. -/
lemma nsq_transpose_mulVec_le (hB : Bᵀ * B = 1) (v : ι → ℝ) :
    nsq (Bᵀ *ᵥ v) ≤ nsq v := by
  have key : nsq (v - B *ᵥ (Bᵀ *ᵥ v)) = nsq v - nsq (Bᵀ *ᵥ v) := by
    rw [nsq_sub, nsq_mulVec_of_orthonormal hB, dotProduct_comm, mulVec_dot]
    simp only [nsq]; ring
  have := nsq_nonneg (v - B *ᵥ (Bᵀ *ᵥ v))
  linarith

lemma nrm_transpose_mulVec_le (hB : Bᵀ * B = 1) (v : ι → ℝ) :
    nrm (Bᵀ *ᵥ v) ≤ nrm v :=
  Real.sqrt_le_sqrt (nsq_transpose_mulVec_le hB v)

end Selection

/-! ## Frobenius norm -/

section Frobenius

/-- Squared Frobenius norm, `‖M‖_F² = Tr(MᵀM)`. -/
def frobSq (M : Matrix ι κ ℝ) : ℝ := trace (Mᵀ * M)

lemma frobSq_eq_sum (M : Matrix ι κ ℝ) : frobSq M = ∑ i, ∑ j, M i j ^ 2 := by
  simp only [frobSq, trace, Matrix.diag, sq]
  exact Finset.sum_comm

lemma frobSq_nonneg (M : Matrix ι κ ℝ) : 0 ≤ frobSq M := by
  rw [frobSq_eq_sum]; positivity

/-- Frobenius inner product, `⟨M, N⟩_F = Tr(MᵀN)`. -/
def frobInner (M N : Matrix ι κ ℝ) : ℝ := trace (Mᵀ * N)

lemma frobInner_eq_sum (M N : Matrix ι κ ℝ) : frobInner M N = ∑ i, ∑ j, M i j * N i j := by
  simp only [frobInner, trace, Matrix.diag]
  exact Finset.sum_comm

lemma frobInner_self (M : Matrix ι κ ℝ) : frobInner M M = frobSq M := rfl

/-- Expansion of the squared Frobenius norm of a rank-one update. This is the
"weight term" computation in the proof of Proposition 3.6:
`‖M - c φ ξᵀ‖_F² = ‖M‖_F² - 2c ξᵀ(Mᵀφ) + c² ‖φ‖² ‖ξ‖²`. -/
lemma frobSq_sub_smul_vecMulVec (M : Matrix ι κ ℝ) (c : ℝ) (φ : ι → ℝ) (ξ : κ → ℝ) :
    frobSq (M - c • vecMulVec φ ξ) =
      frobSq M - 2 * c * (ξ ⬝ᵥ (Mᵀ *ᵥ φ)) + c ^ 2 * (nsq φ * nsq ξ) := by
  have h1 : ∀ i j, (M - c • vecMulVec φ ξ) i j ^ 2
      = M i j ^ 2 - 2 * c * (ξ j * (M i j * φ i)) + c ^ 2 * (φ i ^ 2 * ξ j ^ 2) := by
    intro i j; simp [vecMulVec_apply]; ring
  have h2 : ξ ⬝ᵥ (Mᵀ *ᵥ φ) = ∑ i, ∑ j, ξ j * (M i j * φ i) := by
    simp only [dotProduct, mulVec, transpose_apply, Finset.mul_sum]
    exact Finset.sum_comm
  have h3 : nsq φ * nsq ξ = ∑ i, ∑ j, φ i ^ 2 * ξ j ^ 2 := by
    rw [nsq_eq_sum, nsq_eq_sum, Finset.sum_mul_sum]
  rw [frobSq_eq_sum, frobSq_eq_sum, h2, h3]
  simp only [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

/-- Cauchy–Schwarz for a matrix acting on a vector: `‖Mᵀφ‖² ≤ ‖M‖_F² ‖φ‖²`. -/
lemma nsq_transpose_mulVec_le_frobSq (M : Matrix ι κ ℝ) (φ : ι → ℝ) :
    nsq (Mᵀ *ᵥ φ) ≤ frobSq M * nsq φ := by
  have hj : ∀ j, (Mᵀ *ᵥ φ) j ^ 2 ≤ (∑ i, M i j ^ 2) * nsq φ := by
    intro j
    have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => M i j) φ
    simpa [mulVec, dotProduct, transpose_apply, nsq_eq_sum] using this
  rw [nsq_eq_sum, frobSq_eq_sum, Finset.sum_comm, Finset.sum_mul]
  exact Finset.sum_le_sum fun j _ => hj j

/-- `2 uᵀv ≤ ‖u‖² + ‖v‖²`. -/
lemma two_dot_le (u v : ι → ℝ) : 2 * (u ⬝ᵥ v) ≤ nsq u + nsq v := by
  have := nsq_nonneg (u - v); rw [nsq_sub] at this; linarith

/-- `2 ⟨M, N⟩_F ≤ ‖M‖_F² + ‖N‖_F²`. -/
lemma two_frobInner_le (M N : Matrix ι κ ℝ) : 2 * frobInner M N ≤ frobSq M + frobSq N := by
  rw [frobInner_eq_sum, frobSq_eq_sum, frobSq_eq_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun j _ => by nlinarith [sq_nonneg (M i j - N i j)]

/-- `⟨M, N⟩_F = Tr(M (vecMulVec s v))`-type identity used in (6.tr2):
`⟨M, s vᵀ⟩_F = vᵀ (Mᵀ s)`. -/
lemma frobInner_vecMulVec (M : Matrix ι κ ℝ) (s : ι → ℝ) (v : κ → ℝ) :
    frobInner M (vecMulVec s v) = v ⬝ᵥ (Mᵀ *ᵥ s) := by
  rw [frobInner_eq_sum]
  simp only [vecMulVec_apply, dotProduct, mulVec, transpose_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring

lemma frobInner_smul_right (M N : Matrix ι κ ℝ) (c : ℝ) :
    frobInner M (c • N) = c * frobInner M N := by
  simp only [frobInner_eq_sum, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
    rw [Matrix.smul_apply, smul_eq_mul]; ring

lemma frobInner_sub_right (M N P : Matrix ι κ ℝ) :
    frobInner M (N - P) = frobInner M N - frobInner M P := by
  simp only [frobInner_eq_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
    rw [Matrix.sub_apply]; ring

end Frobenius

/-! ## Two scalar inequalities used repeatedly -/

/-- Young's inequality in the form used in the proof of Theorem 3.8:
`(s + w)² ≤ (1 + 1/ν) s² + (1 + ν) w²` for `ν > 0`. -/
lemma young_sq (s w : ℝ) {ν : ℝ} (hν : 0 < ν) :
    (s + w) ^ 2 ≤ (1 + 1 / ν) * s ^ 2 + (1 + ν) * w ^ 2 := by
  have h : 0 ≤ (s - ν * w) ^ 2 / ν := div_nonneg (sq_nonneg _) hν.le
  have e : (1 + 1 / ν) * s ^ 2 + (1 + ν) * w ^ 2 - (s + w) ^ 2 = (s - ν * w) ^ 2 / ν := by
    field_simp; ring
  linarith

/-- `2ab ≤ a² + b²`. -/
lemma two_mul_le_sq_add_sq' (a b : ℝ) : 2 * (a * b) ≤ a ^ 2 + b ^ 2 := by
  nlinarith [sq_nonneg (a - b)]

end TwipDmso
