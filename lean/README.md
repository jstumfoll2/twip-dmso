# Machine-checked proofs for Chapters 3 and 6

This folder is a [Lean 4](https://lean-lang.org) project, built on the
[Mathlib](https://github.com/leanprover-community/mathlib4) library, that restates
the two stability proofs of the thesis and has Lean check every step:

- **Chapter 3**, the discrete-time modified state observer (DMSO) and its weight
  update law: Lemmas 3.5 and 3.6, Proposition 3.7, Theorem 3.8 (a) and (b), and
  Corollaries 3.9 and 3.10.
- **Chapter 6**, the command-filtered neural backstepping controller: the plant
  coefficients behind the flat output, the error dynamics, the exact Lyapunov
  derivative and Theorem 6.4, including the final step from "the derivative is
  negative outside a ball" to an explicit bound on the trajectory.

"Lean accepts it" means each conclusion follows from the stated hypotheses by
steps that Lean's kernel has checked. Nothing is skipped: the main theorems
depend only on Lean's three standard logical axioms, and `CheckAxioms.lean`
prints that list so anyone can confirm there is no `sorry` (Lean's placeholder
for an unproved step).

Numbers such as (3.11) or Theorem 6.4 refer to the thesis as built from
`docs/thesis` on `main` (`docs/twip_thesis.pdf`).

## Checking it yourself

```sh
# once: install the Lean version manager
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh

cd lean
lake exe cache get   # downloads Mathlib's prebuilt files (a few minutes)
lake build           # checks every proof in this folder (about a minute)
lake env lean CheckAxioms.lean   # lists the axioms the main theorems use
```

The toolchain is pinned in `lean-toolchain` (Lean 4.37.1) and Mathlib in
`lakefile.toml` (release v4.37.1). The GitHub workflow
`.github/workflows/lean.yml` runs the same build, and the axiom check, on every
push that touches this folder.

## What is proved, and where

### Chapter 3 (`TwipDmso/Observer.lean`)

| Thesis | Lean | Statement |
|---|---|---|
| Lemma 3.5, (3.8) | `System.err` | `e_{k+1} = A e_k + B ζ_k` |
| Lemma 3.6, (3.9) | `System.werr` | `W̃_{k+1} = W̃_k − Γ φ_k ξ_kᵀ` |
| (3.12), (3.13) | `System.weight_term`, `System.state_term` | the two halves of `ΔV_k` |
| Proposition 3.7, (3.11) | `System.exact_difference` | the exact first difference, with no inequality used |
| Theorem 3.8, (3.17) | `System.master` | `ΔV_k ≤ −‖e_k‖² + c₁(σ̄‖e_k‖ + ε_N)² − c₂‖ψ_k‖²` |
| Theorem 3.8, (3.18) | `System.decrease_of_e_large`, `System.decrease_of_psi_large` | `ΔV_k < 0` when `‖e_k‖ > b_e` or `‖ψ_k‖ > b_ψ` |
| Theorem 3.8 (a), (3.19) | `System.time_average`, `System.time_average_limsup` | the time-average bound, for every finite `N` and in the limit |
| Theorem 3.8 (b) | `System.uub_lyapunov`, `System.uub_lyapunov_eventually`, `System.uub_direct` | boundedness of `e_k` when `W̃_k` is bounded, with explicit bounds |
| Corollary 3.9, (3.20), (3.21) | `simple_conditions`, `simple_conditions_converse`, `limit_be`, `limit_bpsi` | the `ν = 1` conditions and the `Γ → 0` limits of `b_e`, `b_ψ` |
| Corollary 3.10 | `System.deadbeat` | `ΔV_k ≤ −‖e_k‖² + ε_N²/(1 − γ̄)` when `K = F` |

### Chapter 6 (`TwipDmso/Controller.lean`)

| Thesis | Lean | Statement |
|---|---|---|
| (5.40), (6.8), (6.9) | `flat_coefficients` | from the entries of the linear model: `b = B₁/B₂`, `A₁ = bA₃`, `A₅ = bA₆`, `a₂ = −M_p g l/(rβ + M_p l)` |
| (6.8) | `Loop.η_deriv` | `η̇ = a₂x₃ + D₁`: the voltage and the back-EMF cancel |
| (6.11), (6.15), (6.17), (6.20) | `Loop.z1_deriv` … `Loop.z4_deriv` | the error dynamics, derived from the plant and the control law |
| (6.31)–(6.34) | `Net.hasDerivAt_L` | the network terms of `dV/dt` along the update laws |
| `dV/dt` before (6.35) | `Loop.Vdot_exact` | the exact derivative: every skew term and every weight/state cross term cancels |
| (6.35) | `Loop.Vdot_le` | `dV/dt ≤ −αV + 𝒞` |
| Theorem 6.4 | `Loop.closed_loop_bound` | `V(t) ≤ e^{−αt}V(0) + (𝒞/α)(1 − e^{−αt})` for all `t ≥ 0` |
| Theorem 6.4 | `Loop.uub_z`, `Loop.uub_weights` | each `z_i` and each `W̃_ij` is bounded and ultimately small |

`TwipDmso/Consistency.lean` gives, for each chapter, a system that satisfies
every hypothesis at once. A theorem whose hypotheses can never hold together
would prove nothing; these examples rule that out.

`TwipDmso/Basic.lean` defines the Euclidean norm `‖v‖ = √(vᵀv)` and the Frobenius
norm `‖M‖_F² = Tr(MᵀM)` and proves the facts the proofs use (Cauchy–Schwarz, the
triangle inequality, `‖Bᵀv‖ ≤ ‖v‖` when `BᵀB = I`).

## What Lean assumes

The hypotheses are the thesis's equations and assumptions, written out.

**Chapter 3.** `Observer.Equations` holds the plant (3.1), the observer (3.4)
with `y_k = x_k`, the update law (3.6) and `BᵀB = I`, the only property of the
selection matrix the proof uses. `Observer.Bounds` holds `Γ > 0`, a number `σ̄`
with `‖Av‖ ≤ σ̄‖v‖` for every `v` (the smallest such number is `σ_max(A)`), and
the bounds of Assumption 3.3 along the trajectory: `‖ε_k‖ ≤ ε_N` and
`‖φ_k‖ ≤ φ_max` for every `k`. Conditions (C1) and (C2) appear as hypotheses
where the thesis uses them.

**Chapter 6.** `Loop.Equations` holds the plant (5.44), the command filters
(6.4), the control `u = u_nom + u_e` with (6.10), (6.14), (6.16), (6.19), the
update laws (6.26)–(6.27), `B₂ ≠ 0`, `a₂ ≠ 0`, `w > 0`, and `A₁ = bA₃`,
`A₅ = bA₆` (which `flat_coefficients` proves from (5.40)). `Loop.Bounds` holds,
for every `t ≥ 0`, Assumption 6.1 (`|χ_i(t)| ≤ χ̄_i`), the residual bound (6.25)
and the ideal-weight bounds. `Loop.Gains` holds the gain conditions (6.28) and
positive learning rates. The network residual `δ_i` is *defined* by (6.24), as
the thesis does; the Taylor-expansion argument that bounds it (Lewis et al.)
is taken as the hypothesis (6.25), as the thesis takes it by citation.

## What the formalization found

Nothing in either chapter is wrong. The checking did turn up the following.

**Chapter 3**

1. **Part (b) can be made explicit, and the Lyapunov bound is the weaker one.**
   The thesis gets (b) from the Lyapunov extension theorem without a bound.
   `uub_lyapunov` gives one: with `ρ = (1 + μ²)/2`,
   `‖e_k‖² ≤ ρᵏ V_0 + W̄²/Γ + 2c₁ε_N²(1 + μ²)/(1 − μ²)²`. The term `W̄²/Γ`
   grows without limit as `Γ → 0`. `uub_direct` uses the error recursion alone:
   `‖e_k‖ ≤ σ̄ᵏ‖e_0‖ + (W̄φ_max + ε_N)/(1 − σ̄)`, which needs only `σ̄ < 1` and
   stays finite as `Γ → 0`.
2. **`b_e` is where `V` falls, not where `‖e_k‖` falls.** Lean proves `ΔV_k < 0`
   when `‖e_k‖ > b_e`. That does not make `‖e_{k+1}‖ < ‖e_k‖`, because `V` mixes
   the state error with the weight error. The last sentence of Theorem 3.8 ("`b_e`
   is the level beyond which the error is always driven down") would be exact
   with "the Lyapunov function" in place of "the error".
3. **The time-average bound holds at every finite horizon:** for every `N ≥ 1`,
   the average over the first `N` steps is at most
   `c₁ε_N²(1 + μ²)/(1 − μ²) + V_0/N` (`time_average`). Condition (C1) is needed
   only for the limit superior to be finite; the one-step inequality behind it
   does not use (C1).
4. **Corollary 3.9 divides by `σ̄²`.** The bound `(1 − σ̄²)/(2σ̄²)` is undefined
   at `σ̄ = 0`. The Lean statement uses the multiplied-out form
   `2σ̄²Γφ_max² < 1 − σ̄²`, which covers that case.

**Chapter 6**

1. **Theorem 6.4 holds as stated, with explicit constants.** The decay rate is
   `α = min{2(c₁ − ½), 2(c₂ − 1), 2(c₃ − ½), 2(c₄ − ½), 2γ_{1j}(κ_{1j}/2 − δ₁₁²), 2γ_{2j}(κ_{2j}/2 − wδ₂₁²)}`
   and the bias is the thesis's `𝒞`. Ultimately `z₁², z₂² ≤ 2𝒞/α`,
   `z₃², z₄² ≤ 2𝒞/(wα)` and `‖W̃_ij‖² ≤ 2γ_ij𝒞/α`.
2. **The nominal control drops out.** The theorem holds for any signal `u_nom`;
   Lean never needed a property of the LQR gain. This is the known result that
   the LQR term cancels from the applied voltage.
3. **Only the first filter equation is used.** The proof uses `q̇_{i,1} = q_{i,2}`
   and the assumed bound on `χ_i`; the filter's second-order dynamics enter only
   through that assumption.
4. **The theorem stays conditional**, as Section 6.8 says. The bounds on `χ_i`
   and `δ_i` are assumed along the trajectory, which presumes the trajectory
   stays in the operating set. The result is in continuous time; it does not
   cover the 10 ms sampled loop, and it does not prove that solutions exist,
   only what every solution satisfying the hypotheses does.

## What it does not tell you

Lean checks that the conclusions follow from the assumptions. It does not check
that the assumptions fit the robot. The values of `ε_N`, `χ̄_i`, `δ_{i0}` and
`δ_{i1}`, the motor sign and constants, sensor noise, and how well the networks
fit all still rest on the measured data and the simulations.

Not formalized: Section 3.6 (the persistency-of-excitation lemma is cited from
Sadegh, and the σ-modification argument is a sketch with "sufficiently small"
gains), Remark 3.12 on non-normal `A`, and the extension to `y_k = Cx_k`.

## Reading the Lean files

| Lean | Meaning |
|---|---|
| `Fin n → ℝ` | a vector in `ℝⁿ` |
| `Matrix (Fin n) (Fin m) ℝ` | an `n × m` real matrix |
| `M *ᵥ v` | `Mv` |
| `u ⬝ᵥ v` | `uᵀv` |
| `Mᵀ` | transpose |
| `vecMulVec φ ξ` | the outer product `φξᵀ` |
| `nrm v`, `nsq v` | `‖v‖`, `‖v‖²` |
| `frobSq M`, `frobInner M N` | `‖M‖_F²`, `Tr(MᵀN)` |
| `HasDerivAt f f' t` | `f` is differentiable at `t` with derivative `f'` |
| `∀ t ≥ 0, …` | for every time `t ≥ 0` |

For example, Proposition 3.7 reads

```lean
theorem exact_difference (h : Equations S) (hΓ : S.Γ ≠ 0) (k : ℕ) :
    S.V (k + 1) - S.V k = -nsq (S.e k) + nsq (S.A *ᵥ S.e k) + 2 * (S.a k ⬝ᵥ S.ε k)
      + nsq (S.ε k) - nsq (S.ψ k) + S.γ k * nsq (S.a k + S.ζ k)
```

which is (3.11):
`ΔV_k = −‖e_k‖² + ‖Ae_k‖² + 2a_kᵀε_k + ‖ε_k‖² − ‖ψ_k‖² + γ_k‖a_k + ζ_k‖²`.
