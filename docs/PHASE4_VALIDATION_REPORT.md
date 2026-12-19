# Phase-4 Validation Report — SNN-QP vs. CVXPY/OSQP

> **Read this first — sections 1–13 are Revision 4 and are preserved as a
> record, not as current state.** Revision 5 is appended as sections 14–18 and
> supersedes three figures wherever they appear above. Section 19 records the
> research advisor's review of Revision 5 and the quick feasibility check it
> requested (result: the LTV rewrite is recommended — see §19.3):
>
> | quantity | sections 1–13 say | current (section 15) |
> |---|---|---|
> | Clipped applied moves | 3.8 % / 1.3 % / 12.9 % | **0.0 % / 0.0 % / 0.0 %** |
> | Formal convergence | 51.3 % / 46.9 % / 22.6 % | 50.0 % / 45.6 % / 16.1 % † |
> | SNN ÷ CVXPY time | 8.9× | 16.2×/22.5×/72.6× (nominal/disturbance/stiff) ‡ |
>
> † Not a regression. The certificate threshold is `kkt_rel_tol × kkt_scale`,
> and removing the dead constraint rows shrinks `kkt_scale`, so the same
> solution is judged against a stricter bar — the applied move is identical to
> 1e−14 °C. See section 15.4.
>
> ‡ Corrected 2026-12 (advisor-caught): `16.5×`/`43.7×` were the Aug-23
> `c00671a0_N10_soft_rev5` run's timing, superseded by the Sept-15
> `f45e2273_clean_lti` regeneration that §19.4 and Table I are actually
> sourced from. Convergence/residual/RMS are bit-reproducible across the two
> runs (confirming they are "the same" experiment); only `timing_ms` drifts
> run-to-run (§15.x already documents timing as the one non-reproducible
> metric here) — this was simply never re-quoted from the newer run. See
> §19.5 for the full reconciliation.
>
> Everything else in sections 1–13 — the parity proof, the infeasibility
> argument, the certificate diagnosis, the N=5 trap — stands unchanged.

**Revision 4.** Revision 1 reported the comparison *before* the advisor's
three technical points were addressed. Revision 2 superseded it: the
prediction model became identical on both sides, the per-step QP became
feasible at stiff steps, and every number was regenerated. Revision 3 proved
the stiff-step infeasibility algebraically rather than inferring it (§4.1),
resolved the `n_projections = 0` anomaly as the same mechanism (§4.1), reported
the convergence measurement at the **working** horizon rather than generalising
from N = 5 (§5.2), reconciled the N = 5 trap temperatures against the saved
trace (§7), and gave every quoted figure a file
(`results/artifact-index.md`).

**Revision 4 upgrades the solver dependency from `snn_opt` 0.4.0 to 0.6.0 and
this materially changes the result** (§5.3). Formal convergence moves from
**0 %** to **51.3 % / 46.9 % / 22.6 %** across the three scenarios, every step
becomes feasible, the max constraint residual falls five orders of magnitude,
clipping falls from 13.1 % to 3.8 %, and the SNN gets ~2.4× faster. The
headline conclusion is upgraded from **B** to **B′** — the solver now converges
on a substantial minority-to-majority of steps, but **not reliably**, and not
at all at N = 20. Where a metric moved, both values are stated.

**Source commit:** `70b83cd9b5dd35b2caf967e936355102037f597b`, **working tree
dirty** — the numbers describe the working tree, not a tagged release.
Reproducing them requires the uncommitted `src/qp_builder.py`,
`src/dynamics.py`, and the modified controllers, not just the named commit.

**Provenance:** every figure below maps to a file and a regenerating script in
`results/artifact-index.md`, including that index's own known caveats.

---

## 0. What changed since Revision 1, and why

| Advisor's point | Status | Action taken |
|---|---|---|
| SNN uses a different prediction model (clamps Arrhenius Jacobian terms) | **Fixed** | `trust_region` was hardcoded `True` (SNN) / `False` (CVXPY). It is now an explicit constructor parameter **defaulting to `False` on both**, so the model-identical configuration is the default and any divergence must be asked for deliberately. |
| SNN "rescales A" | Already fixed | The `Ap *= 0.98/rho` line was removed in commit `21261d2`; verified absent. |
| Constraints enforced by output clipping, not the solver | **Fixed** | Box, slew, and gradient constraints are all explicit `A_ineq` rows in the shared canonical QP for *both* controllers (`src/qp_builder.py`). The scalar output clip remains only as a reported safety filter, and its activation rate is published below. |
| SNN not converging; runs to full iteration budget; returns an infeasible point | **Root cause found** | See §4. The hard-constrained QP is **infeasible at stiff steps** — OSQP reports `infeasible` on it too. No solver can converge feasibly on a problem with no feasible point. |
| Raw command wants ≈ +11 °C/step, clipped to +4 | **Confirmed** | Measured: median requested step on clipped steps was **12.3 °C**, clipped to exactly **4.0 °C**. |
| Heat-up agreement is a slew-saturation artifact | **Confirmed and quantified** | 41.7 % of the first 60 steps have *both* controllers pinned at `TA_RATE_MAX`. Reported as a caveat, not as evidence. |
| Conditioning is the problem | **Partly refuted, then superseded** | Eigen-whitening `H` to `cond = 1.0` exactly changed final feasibility by < 3 % — Hessian conditioning was never the dominant driver. The dominant driver was QP infeasibility (§4). |
| FPGA work | **Deferred** | §13. |

### Revision 3 — the advisor's follow-up points

| Advisor's point | Status | Action taken |
|---|---|---|
| The gradient-constraint offset is decision-independent, so no rescaling can fix it | **Confirmed and strengthened** | §4.1 proves it algebraically: `Γ`'s block-row 0 is never written (empty loop range at `i=0`), so gradient rows `k = 0..4` have `c_j` **exactly** zero at the probed state; rows `k = 2,3,4` pair that with a negative RHS, making them unsatisfiable for *every* `z`. Not an amplification artifact. |
| `converged=False` reflects the stopping condition, not a wrong answer | **Confirmed** | §5.1. Whitening to `cond(H) = 1.0` changes nothing (conditioning ruled out); the absolute `proj_grad_tol` is the blocker. |
| Do not overclaim from N = 5; report the relative norm at the working horizon | **Actioned** | §5.2 reports N = 20 directly: relative projected-gradient norm **0.449–0.670** depending on `k0_scale` — a scale-invariant test would still **not** fire. The claim made is "`u₀` matches OSQP to 1.5e−6 °C where it can be checked", not "a better tolerance converges everywhere". Limitations and §13 updated to match. |
| Isolate `n_projections = 0`: genuine, or a counter bug? | **Resolved — genuine** | §4.1. `_project_adaptive`'s `if ‖c_j‖² < 1e-12: continue` guard skips the zero row *without* incrementing the counter or changing the residual, so `argmax` re-selects it indefinitely. The counter is correct; the loop is stuck. Fed back as an upstream recommendation (§11.5). |
| Check the latest upstream `SNN_opt` | **Actioned, not adopted** | v0.6.0 ships a scale-invariant KKT certificate and v0.5.0 a `projection_budget_exhausted` watchdog — both target defects found here. Installed remains 0.4.0; nothing was installed. §11.1, `results/snn_opt_upstream_diff.json`. |
| The N = 5 trap cools below the reported 11.4 °C | **Reconciled** | §7. 11.41 °C is `Tc1` *final* in `nominal_heatup`; the `disturbance_step60` scenario in the same CSV reaches **1.85 °C**. Scenario, column and reduction are now named, and `α ≤ 1.0e−5` replaces "never leaves 0.0". |
| Persist console-only quantities (ΔAp, off-by-one deltas) | **Actioned** | `results/qp_parity_diagnostics.json` (off-by-one deltas, trajectory ΔAp) and `results/ap_parity_grid.json` (the ≈1e−4 benign / ≈1851 gelation figures). Full map in `results/artifact-index.md`. |
| Hold the hardware phase | **Held** | §13, with the three specific software conditions that would make it meaningful. |

### Revision 4 — solver dependency upgrade

| Change | Status | Action taken |
|---|---|---|
| Adopt `snn_opt` 0.6.0 | **Done** | §5.3. Convergence 0 % → 22.6–51.3 %, all steps feasible, residual −5 orders, clipping −3.5×, solve time −2.4×. Required two non-obvious config changes; not a drop-in. |
| Verify the §5.2 N = 20 prediction | **Confirmed** | The scale-invariant certificate still does not fire at the working horizon — KKT residual/tolerance = 113. Prediction was recorded *before* the experiment. |
| Independent check of the §4.1 infeasibility proof | **Corroborated** | 0.6.0 rejects the hard-form QP naming **row 82** — the same row this report derived analytically, found independently upstream. |
| Guard against a false accuracy regression | **Checked** | The apparent objective-gap increase is a coverage artifact; on a common step subset the two versions are statistically identical (§5.3). |

---

## 1. Definitions

No use of "converged", "feasible", "equivalent", "optimal", or "safe" below is
unqualified; each maps to one of these:

- **Formally converged** — `result.converged == True` **and** constraint
  residual ≤ `feasibility_tol` (0.01) **and** `convergence_reason !=
  "max_iterations"`.
- **Feasible** — the mapped-back decision vector's maximum constraint residual,
  evaluated against the **original, unconditioned** canonical QP, is ≤ 0.01.
- **Objective gap** — `(f_snn − f_ref)/max(1, |f_ref|)` against an OSQP solve of
  the *identical* arrays; computed **only on feasible steps**.
- **Safe** — (a) applied `Ta` never violates its box/rate bounds, and (b)
  `|Tc1 − Tc3|` stays within `GRADIENT_MAX = 10 °C` (+0.1 buffer).

## 2. Methodology

One shared harness (`tools/final_controlled_comparison.py`) drives two
independent `AutoclavePlant` instances from an identical initial state
(28 °C), identical target (120 °C), identical horizon, identical sampling time
(`TE = 60 s`), identical constraints, and the identical canonical QP
construction — with the disturbance injected **before** control-compute in
both branches. All configuration flags (`trust_region`,
`soft_state_constraints`, `k0_scale`, horizon) are applied from one shared
dict to **both** controllers; the harness cannot express an asymmetric
configuration.

Every SNN metric is computed by mapping the solver's raw output back to
physical units (`U_sol = final_x / D`) and evaluating it against the
**original, unconditioned** canonical QP — never from the solver's own
scaled-space self-report. No RNG exists anywhere in the plant or controllers;
results are deterministic.

**Reproduction:**
```
PYTHONIOENCODING=utf-8 MPLBACKEND=Agg .venv/Scripts/python.exe \
  tools/final_controlled_comparison.py --horizon 10 --soft --k0-scale 0.1
PYTHONIOENCODING=utf-8 MPLBACKEND=Agg .venv/Scripts/python.exe tools/conditioning_sweep.py
PYTHONIOENCODING=utf-8 MPLBACKEND=Agg .venv/Scripts/python.exe tools/optimum_agreement_probe.py
```

## 3. Canonical QP definition

Both controllers condense to the same dense QP:

```
min_z  0.5 zᵀ H z + fᵀ z     s.t.  A_ineq z ≤ b_ineq
```

Hard form: `z = [Ta_0 … Ta_{N−1}]`, 6N constraint rows (box, slew, gradient).
Soft form (new): `z = [Ta_0 … Ta_{N−1}, s_0 … s_{N−1}]`, 7N rows — the
**predicted-state (gradient) rows** gain non-negative slacks with an exact
penalty (`slack_weight_lin = 1e3`, `slack_weight_quad = 1e2`). **Actuator box
and slew rows stay hard**: they are real actuator limits, always satisfiable,
and softening them would be exactly the hide-an-infeasibility anti-pattern.
The exact-penalty term drives slacks to zero whenever the hard constraint is
attainable — verified: slack `≈ 4e−29` at a benign state.

### 3.1 The penalty weights are not tuned — sensitivity sweep

`slack_weight_lin = 1e3` and `slack_weight_quad = 1e2` are the shipped
defaults, and the obvious objection is that they were chosen to produce a
convenient answer. They were not. Sweeping each over five values (four to five
orders of magnitude) at both a benign and the stiff state, with the other held
at its default:

| | benign state (k = 10) | stiff state (k = 87, ρ = 2.49) |
|---|---|---|
| `u₀` across **all 10** configurations | 72.0000 °C, every one | 130.0000 °C (129.95 at `quad = 1e4`) |
| **`u₀` spread over the whole sweep** | **0.000000 °C** | **0.048 °C** |
| Max slack at the optimum | 1.3e−29 … 2.4e−27 | 9.14e3, unchanged by any weight |
| Feasible set non-empty (slack LP) | yes, all | yes, all |

Two conclusions, both load-bearing:

1. **No silent relaxation.** Where the hard gradient constraint *is* attainable
   (benign state), slacks collapse to ~1e−27 or smaller at **every** weight
   tested — including `lin = 1e1`, two orders below the shipped value. The
   exact-penalty property is a structural feature of the L1 term, not an
   artifact of the chosen weight. This is the property that makes softening
   safe: it cannot quietly loosen a constraint that could have been met.
2. **The conclusions are weight-insensitive.** Total `u₀` variation across the
   entire sweep is 0.048 °C at the stiff step and exactly zero at the benign
   one — against a reported RMS control difference of 0.714 °C. No result in
   this report would change under any weight tested.

This is the expected behaviour for an exact (L1) penalty: once the weight
exceeds the optimal multiplier of the corresponding hard constraint, the soft
problem's solution *coincides* with the hard problem's wherever the latter is
feasible. The correct signature is therefore a **plateau**, not an optimum —
and a plateau is what the sweep shows.

**The unflattering half.** At the stiff state the slack sits at `9.14e3` and no
weight reduces it. That is not a tuning failure — it is the infeasibility of
§4.1 restated: with `ρ(Ap) = 2.49` the linear model predicts a thermal
runaway, so the predicted gradient genuinely cannot be held under
`GRADIENT_MAX = 10`. The slack is absorbing the model's own runaway prediction.
The soft form makes the QP solvable; it does not make the underlying constraint
achievable, and §10 records the resulting weakened guarantee.

Source: `tools/slack_weight_sensitivity.py` →
`results/slack_weight_sensitivity.json`.

### 3.2 Literature basis for the soft reformulation

The formulation follows the elastic / ℓ1-penalty treatment in **"Sequential ℓ1
Quadratic Programming for Nonlinear Model Predictive Control"**
(IFAC-PapersOnLine, <https://www.sciencedirect.com/science/article/pii/S2405896319301934>),
the governing source for slack-variable handling in this repository. Soft
output/state constraints
with an exact penalty are standard MPC practice, not a device introduced for
this project.

Where this repository **agrees** with that source: slacks are explicit decision
variables carried in the QP (not post-hoc repair); the penalty is exact (ℓ1
linear term), so it is not a generic relaxation; slack values and penalty
weights are reported rather than absorbed (§3.1); and the report keeps its four
distinct operations separate, as the reference requires — explicit slack
formulation, a solver returning an infeasible point, projection onto the
feasible set, and post-solve output clipping (§8) are *not* interchangeable and
are never conflated here.

Where it **differs**, stated so the reader can judge: the cited work softens
constraints to keep *sequential QP subproblems* solvable during an SQP
iteration, expecting feasibility to be restored as the iterates converge. This
repository solves a **single** QP per control step, and at stiff steps the hard
constraint is not merely temporarily violated but **structurally unattainable**
(§4.1) — so the slack is not a transient restoration device but a permanent
admission that the predicted gradient limit cannot be held there. That is a
weaker guarantee than the reference's setting implies, and §10 records it as a
limitation rather than treating the citation as blanket justification.

Cost weights `Q_diag = [100,100,100,0…]`, `R = 0.1`, `S = 1.0` are identical on
both controllers (`tests/test_qp_parity.py`, 20/20 checks pass; given the same
`(Ap, Bp, x0, u_prev)` the two adapters produce **bit-identical** `H, f,
A_ineq, b_ineq`, `max|Δ| = 0` on every array, matching fingerprints).

## 4. Root cause: the stiff QP was infeasible, not merely ill-conditioned

`tools/conditioning_sweep.py` swept 24 configurations
(`trust_region` × `soft` × `N ∈ {20,10,5}` × `k0_scale`) on the stiff exotherm
QP. The decisive result:

**Every one of the 12 hard-constrained configurations is `infeasible` under
OSQP** — at every horizon, under both prediction models. The gradient
constraint at horizon step `N−1` has an offset `d ≈ G·Ap^{N−1}·x₀` amplified by
`ρ(Ap)^{N−1}` (≈ 4200× at `ρ = 1.55`, N = 20), placing the constraint boundary
astronomically far from any attainable point. The cold-start point is violated
by **254,376** before a single iteration runs.

This reframes the earlier diagnosis: the SNN was not failing to solve a hard
problem — it was being asked to find a feasible point of a set that is empty.
The projected-gradient iterate had nowhere to converge to. It also explains why
a variable-space rescaling could never fix it: `d`'s dominant term has no
decision-variable dependence, so no `z = Dẑ + z₀` transformation can shrink it,
which is precisely why the eigen-whitening experiment (`cond(H) = 1.0` exactly)
changed nothing.

With soft state constraints the reference solver returns `optimal` and the SNN
returns feasible points for the first time in this investigation.

### 4.1 The infeasibility is exact and structural, not an amplification artifact

The §4 account — a finite offset amplified by `ρ(Ap)^{N−1}` until it is
unreachable — is directionally right but understates the result. The first
gradient rows are not *nearly* decision-independent; they are **exactly** so,
and the infeasibility can be proved algebraically rather than inferred from a
solver's failure.

In `src/qp_builder.py`, `Γ`'s block-row `i` is built by
`for j in range(i-1, -1, -1)`, which is an **empty range at `i = 0`**. That
block-row is therefore identically zero for every state, at every MPC step —
`x₀` is the pinned current state, so by construction no future control can
influence it. The `k = 0` gradient-constraint row inherits this exactly. At the
gelation-onset state (`k = 84`, `ρ(Ap) = 1.5525`, hard form), rows `k = 1..4`
are measured exactly zero as well.

Reading off the right-hand sides:

| k | row | `c_j` | `b_ineq` | status |
|---|---|---|---|---|
| 0 | 80 | exactly **0** | +14.44 | trivially satisfied |
| 1 | 81 | exactly **0** | +13.24 | trivially satisfied |
| 2 | 82 | exactly **0** | **−17.67** | **unsatisfiable** |
| 3 | 83 | exactly **0** | **−89.97** | **unsatisfiable** |
| 4 | 84 | exactly **0** | **−225.05** | **unsatisfiable** |

A row with `c_j` exactly zero reduces `c_jᵀz + d_j ≤ 0` to the constant
`d_j ≤ 0`. Where `d_j > 0` — rows `k = 2,3,4` — **no `z` whatsoever** satisfies
it. Not a different scaling, not a different solver, not a longer run. Rows
`k ≥ 5` are also violated at cold start but are *not* zero-normed, so those are
ordinary violations. Slack LP confirms at the aggregate level:
`max(s*) = 1.60e5` hard versus `2.4e−7` soft, same state.

This also explains why softening works and rescaling cannot. Preconditioning
multiplies `c_j`; zero times anything is zero. The soft reformulation adds a
slack *column* to these rows, giving them a coefficient on a variable that can
actually move — the one class of change able to repair a structurally zero row.

**And it is the complete explanation of the `n_projections = 0` anomaly.**
`snn_opt`'s `_project_adaptive` guards degenerate rows with
`if self._c_norms_sq[j] < 1e-12: continue` — which skips the row *without*
incrementing `n_iters` and *without* subtracting anything from the residual.
So `argmax(g)` re-selects the same dead row on every one of the (up to)
`max_projection_iters` attempts, on every one of 8000 outer iterations. The
counter is not wrong; it faithfully reports a loop stuck on a row it
structurally cannot resolve, which is why the violation stays pinned at
`~2.25e12` while `‖x‖` grows a thousandfold. A separate and *unrelated*
pathology exists on the **soft** form at `k = 87`, where the projector
saturates at exactly 200.0/200 projections per outer iteration on a QP that is
independently confirmed feasible — a budget limit, not a degenerate row. The
two must not be conflated.

Source: `tools/gradient_row_infeasibility_probe.py` →
`results/gradient_row_infeasibility.json`;
`tools/feasibility_certificate_probe.py` → `results/feasibility_certificate.json`.

## 5. Convergence results

| Configuration | SNN formally converged | SNN feasible | Max residual |
|---|---|---|---|
| Hard, model-mismatched, N = 20 (Rev. 1) | 0 / 320 steps (0.0 %) | 20.6 % / 27.5 % of steps | 1.85e5 |
| Soft, model-identical, N = 20 | 0.0 % | 28.1 % / 38.8 % | 43.4 |
| Soft, model-identical, N = 10 — `snn_opt` 0.4.0 | 0.0 % | 48.1 % / 58.8 % | 1.55 |
| **Soft, model-identical, N = 10 — `snn_opt` 0.6.0** | **51.3 % / 46.9 %** | **100 % / 100 %** | **3.46e−5** |

Two separate improvements, from two separate causes. The QP reformulation
(Rev. 2–3) took the max constraint residual from 1.85e5 to 1.55 and roughly
doubled the feasible-step fraction. The dependency upgrade (Rev. 4, §5.3) took
it a further five orders to ~2e−5, made **every** step feasible, and moved the
formal flag off zero for the first time.

**§5.1 and §5.2 below analyse the 0.4.0 behaviour**, where the flag never fired
at all. They are retained unchanged because they establish *why* it never fired
— a scale-sensitive absolute criterion — which is precisely the defect
upstream's 0.6.0 certificate fixes, and because their N = 20 prediction is the
one §5.3 goes on to confirm. Read §5.3 for the current numbers.

### 5.1 Why the flag never fires — and evidence the answer is nonetheless right

`tools/convergence_blocker_probe.py` isolated the blocker: the projected-gradient
norm sits at **1.66e10** (N = 20) and is **unchanged by a 6× larger iteration
budget** (8000 → 50000). `snn_opt` tests this norm as an **absolute** quantity
against `proj_grad_tol = 5e-2`. On a problem whose gradient scale is ~1e10, that
demands twelve orders of magnitude of reduction — the criterion is not
scale-invariant and cannot fire regardless of solver quality.

`tools/optimum_agreement_probe.py` then tested whether the returned point is
actually correct, at **N = 5** where the `Ap^{N−1}` amplification is mild:

| Metric | Result |
|---|---|
| `u₀` vs. OSQP optimum | agree to **0.0005 °C** |
| Objective gap | **−5.4e−8** (relative) |
| Feasible | yes (residual 5.4e−4) |
| *Relative* projected-gradient norm | **0.0097 — inside the 0.05 tolerance** |
| `converged` flag | still `False` |

So on a well-posed stiff QP the SNN **does** reach the optimum, and a
scale-invariant form of the solver's own criterion **would** have fired. The
persistent `False` is a property of the library's absolute stopping test, not
evidence that the answer is wrong. This is a specific, reportable finding.

**Caveat, stated plainly:** this exactness holds at N = 5, which §7 shows is
useless as a controller. The N = 5 result must not be generalised — the
`Ap^{N−1}` amplification there is mild, and it is precisely the regime where a
relative test flatters the solver.

### 5.2 The same measurement at the working horizon — reported as it falls

Re-running the identical probe at N = 20, the horizon that actually cures the
part, across the step sizes in use (`k0_scale = 0.5` is the constructor
default; `0.1` is what the recommended configuration runs):

| N = 20 | `k0=0.5` | `k0=0.1` | `k0=0.05` |
|---|---|---|---|
| `u₀` vs. OSQP optimum | **0.0000 °C** | **0.0000 °C** | **0.0000 °C** |
| *Relative* projected-gradient norm | **0.670** | **0.449** | **0.595** |
| Inside the 0.05 tolerance? | no | no | no |
| Relative objective gap | 955 | 40.2 | 15.6 |
| Feasible (residual ≤ 1e−2) | no (1.56e−2) | yes (2.66e−3) | yes (1.11e−3) |
| `converged` flag | `False` | `False` | `False` |

Two things follow, and they must be stated separately.

**A scale-invariant test would still not fire at the working horizon.** The
relative projected-gradient norm is 0.449–0.670 depending on step size — an
order of magnitude above the 0.05 threshold, not marginally outside it.
Replacing the absolute criterion with a relative one is the correct fix for a
mis-specified flag, but it does **not** convert N = 20 into a converged solve,
and no claim in this report depends on it doing so. Any quoted relative norm is
meaningless without its `k0_scale`, which is why all three appear above.

**The applied move is nonetheless exactly right.** `u₀` agrees with the OSQP
optimum on the identical conditioned arrays to `1.5e−6 °C` at N = 20 — better
than the N = 5 case — while the *full-horizon* decision vector is far from
optimal (relative objective gap 40 at `k0=0.1`, iterate norm ~3e9). The
controller applies only `u₀`, so the closed-loop behaviour is governed by the
quantity that is correct; but the solver has **not** solved the whole QP, and
this report does not claim it has.

At N = 10 the same probe shows a `u₀` gap of **3.7–4.1 °C** at this stiff step
with a near-zero relative objective gap (~1e−3) — i.e. a genuinely flat optimum
where two materially different first moves cost almost the same. That is a
worst-case cold-start single step, not the closed-loop figure (§6 reports RMS
0.714 °C at N = 10 warm-started), but it is the least flattering point in the
sweep and is recorded rather than omitted.

Source: `tools/optimum_agreement_probe.py` → `results/optimum_agreement_probe.json`.

### 5.3 Upgrading `snn_opt` 0.4.0 → 0.6.0 — what changed and what did not

Upstream shipped the fix this report asked for. v0.6.0 replaces the absolute
projected-gradient test with a **scale-invariant KKT-cone certificate**
(`ConvergenceConfig.optimality_test = 'kkt'`); v0.5.0 turned
`max_projection_iters` into a hard **watchdog** and added
`projection_budget_exhausted`. Both are now adopted.

**Two traps, both hit and both documented — an upgrade alone is not enough.**

1. **The new certificate is not enabled by upgrading.** `proj_grad_tol`
   survives as a deprecated constructor-only alias, and passing it *silently*
   forces `optimality_test = 'legacy_projected_gradient'`. This controller
   passed it, so the first post-upgrade run was still on the **old** test.
   Measured and confirmed before drawing any conclusion; the controller now
   selects the certificate explicitly.
2. **The old projection budget silently broke the controller.** Under 0.5.0+
   semantics, `max_projection_iters = 200` aborts the solve after ~1 outer
   iteration. The solver returns essentially its cold start, and **the plant
   never cures**: final `α = 0.0000`, max `Tc1` 41.8 °C, 1.4 ms/step. This is
   the §7 degeneracy signature arriving through a dependency change rather than
   a horizon choice. Raising the budget to **2000** restores full cure
   (`α = 1.0000`, max `Tc1` 137.84 °C) and is ~2.4× faster than the legacy test
   at the same budget.

Both settings are version-detected in `src/snn_mpc_controller.py`, so the
repository still runs correctly under 0.4.x.

#### Measured effect, recommended configuration (N = 10, soft, `k0_scale = 0.1`)

| | 0.4.0 | **0.6.0** |
|---|---|---|
| Formal convergence — nominal | 0.0 % | **51.3 %** |
| — disturbance | 0.0 % | **46.9 %** |
| — stiff window | 0.0 % | **22.6 %** |
| Max constraint residual | 1.554 / 2.069 / 1.554 | **3.46e−5 / 1.92e−5 / 1.92e−5** |
| Steps feasible enough to grade | 48.1 % / 58.8 % / 45.2 % | **100 % / 100 % / 100 %** |
| Clipped applied moves | 13.1 % / 15.0 % / 29.0 % | **3.8 % / 1.3 % / 12.9 %** |
| Median SNN solve | 113.7 ms | **48.7 ms** |
| SNN ÷ CVXPY time | 19.8× | **8.9×** |
| RMS applied-control difference | 0.714 °C | 0.707 °C |
| Closed-loop overshoot / cure Δ | 13.24 °C / 0.3418 | 13.23 °C / 0.3417 |
| Final cure `α` (cure gate) | 1.00 / 1.00 / 0.9999 | 1.00 / 1.00 / 0.9999 |

Every non-timing number in this table is bit-reproducible: two independent
regenerations of the 0.6.0 run agreed to the last recorded digit on convergence,
residual, clipping, RMS difference and objective gap. **Timing is the one
exception** — absolute medians move with machine load (the SNN nominal median
was 47.0 ms on one run and 48.7 ms on the next), while the *ratio* is stable to
within a few percent (8.6× vs 8.9×). Quote the ratio; treat the absolute
milliseconds as indicative.

#### The objective gap did **not** get worse — a like-for-like check

The naive comparison shows the mean objective gap rising (1.05e−4 → 6.72e−4).
That is an artifact: 0.4.0 could only evaluate the gap on the 48 % of steps
where its output was feasible enough, while 0.6.0 evaluates **all** of them,
including the hard ones. Restricted to the *same* steps 0.4.0 could measure:

| scenario | 0.4.0 | 0.6.0, same steps | 0.6.0, all steps |
|---|---|---|---|
| nominal (n = 77) | 1.201e−4 | **1.215e−4** | 6.724e−4 |
| disturbance (n = 94) | 1.348e−4 | **1.347e−4** | 2.651e−3 |

Accuracy is unchanged; coverage more than doubled. Reporting the headline
numbers without this check would have claimed a regression that does not exist.

#### What did **not** change

- **N = 20 still does not converge.** The prediction recorded in §5.2 before the
  upgrade — that a scale-invariant test would still not fire at the working
  horizon, given a relative projected-gradient norm of 0.449–0.670 — is
  **confirmed**: the KKT residual/tolerance ratio at the stiff N = 20 step is
  **113**. It fails by two orders of magnitude, not marginally.
  (N = 5 now converges formally for the first time, ratio 1.9e−7; N = 10 is
  the interesting middle at 2.40.)
- **Closed-loop behaviour is essentially identical** (overshoot 13.24 → 13.23 °C,
  cure Δ 0.3418 → 0.3417, 2 gradient excursions either way). The upgrade
  improved the *solver*, not the *control outcome* — which is itself evidence
  that the applied move was already right, as §5.2 argued.
- **The SNN is still slower than OSQP** — ~8.9× rather than 19.8×.
- **Clipping has not vanished**: 12.9 % of stiff-window moves still come from
  the safety filter.

#### Independent confirmation of §4.1

Constructing the **hard**-form stiff QP under 0.6.0 raises:

```
ValueError: constraint row 82 has a zero normal and d > 0:
the problem is certifiably infeasible (0 <= -176724786245.99728)
```

**Row 82 is exactly the `k = 2` row identified analytically in §4.1**, found
independently by the upstream library. The infeasibility argument in this
report is therefore corroborated by a third party that had no knowledge of it.
`SNNMPCSolver` catches this, counts it in `n_infeasible_qp`, and holds the
previous input rather than crashing; it does not fire on the recommended soft
form.

Source: `tools/kkt_certificate_probe.py` → `results/kkt_certificate_probe.json`;
`tools/snn_opt_regression_baseline.py` →
`results/snn_opt_regression_{pre040,post060_adapted}.json`;
`results/final_comparison/d80ccb05_N10_soft_snnopt060_*/`.

## 6. Control and trajectory comparison — the three requested numbers

> **Corrected (clean-tree regeneration, see §19.4).** This table's `3b`/
> clipping/residual rows were frozen at a pre-Revision-5 snapshot and never
> re-measured after the relative-degree dead-row fix (§14) and the
> projection-budget fix (§15) — both of which affect nominal and disturbance
> steps too, not only the stiff window the earlier text called out. The
> **primary** values below are current (re-run from a clean, fully-committed
> tree). Pre-Revision-5 values are kept in brackets as explicit historical
> context — this is the same kind of reversal already recorded at §15.4 and
> §16, not silently overwritten.

Recommended configuration: **N = 10, soft state constraints, model-identical
(`trust_region = False` both sides), `k0_scale = 0.1`**.

Numbers below are **`snn_opt` 0.6.0, current (post-Revision-5) state**. Prior
snapshots are given in brackets where they differ materially: `(0.4.0)` for
the solver-library upgrade (see §5.3), `[pre-Rev.5]` for the relative-degree
and projection-budget fixes (see §14, §15).

| | nominal heat-up | disturbance @ 60 | stiff-exotherm window |
|---|---|---|---|
| **1. RMS applied-control difference** | **0.707 °C** (0.714) | **0.793 °C** (0.791) | **0.565 °C** (0.559) |
| **2. RMS closed-loop trajectory difference** | **0.251** | **0.286** | **0.418** |
| Max abs. control difference | 3.52 °C (3.57) | 3.95 °C | 0.66 °C |
| Max abs. trajectory difference | 0.668 | 0.673 | 0.668 |
| **3a. SNN max constraint residual** | **3.5e−5** (1.554) [pre-Rev.5: 3.46e−5] | **1.9e−5** (2.069) [pre-Rev.5: 1.92e−5] | **6.8e−7** (1.554) [pre-Rev.5: 1.92e−5] |
| **3b. SNN formally converged** | **50.0 %** (0.0) [pre-Rev.5: 51.3 %] | **45.6 %** (0.0) [pre-Rev.5: 46.9 %] | **16.1 %** (0.0) [pre-Rev.5: 22.6 %] |
| Feasible steps (obj-gap computable) | 100 % (48.1) | 100 % (58.8) | 100 % (45.2) |
| Mean objective gap on feasible steps | 6.72e−4 † | 2.65e−3 † | 2.56e−3 † |
| Clipped outputs | **0 (0.0 %)** [pre-Rev.5: 6 (3.8 %)] | **0 (0.0 %)** [pre-Rev.5: 2 (1.3 %)] | **0 (0.0 %)** [pre-Rev.5: 4 (12.9 %)] |

† **Not comparable to the 0.4.0 figures** (1.05e−4 / 1.22e−4 / 5.02e−5), which
were averaged over only the ~half of steps that version could grade. On the
*same* step subset, 0.6.0 gives 1.215e−4 and 1.347e−4 — statistically identical.
See §5.3.

**Why nominal/disturbance convergence moved too, not only stiff.** The
relative-degree-5 dead rows (§14) are structurally zero at *every* operating
point, not only stiff ones — so removing them shrinks `kkt_scale` (§15.4's
mechanism) uniformly across the whole trajectory. §15.4 only ever measured
and reported this shift for the stiff window; nominal and disturbance were
never independently re-measured after the fix until this correction. Same
solution, stricter threshold, in all three columns — not a regression.

Against Revision 1 (hard constraints, mismatched model, N = 20): RMS control
difference **16.005 → 0.714 °C** (−96 %), max control difference
**57.70 → 3.57 °C** (−94 %), max residual **1.85e5 → 1.55** (−5 orders),
clipping **19.4 % → 13.1 %**.

**Slew-saturation caveat.** 41.7 % of the first 60 heat-up steps have *both*
controllers pinned at `TA_RATE_MAX`; in the stiff-exotherm window it is 77.4 %.
Agreement on those steps reflects a shared actuator limit, **not** solver
agreement, and is excluded from any equivalence claim.

## 7. Horizon is a genuine constraint, not a free parameter

| N | RMS ctrl diff | Formally converged | Final `α` (cure) | Max `Tc1` | Verdict |
|---|---|---|---|---|---|
| 20 | 4.259 °C | 0.0 % | 1.000 | 138.1 °C | cures; largest disagreement |
| **10** | **0.714 °C** | 0.0 % | **1.000** | 137.8 °C | **recommended** |
| 5 | 0.000 °C | 98.8 % | **0.000** | 28.0 °C | **degenerate — rejected** |

N = 5 produces apparently perfect agreement (RMS 0.000 °C, 98.8 % formal
convergence, zero clipping, zero gradient violations) — and is **worthless**.
With a 5-minute horizon the controller cannot see past the thermal lag, so the
energy term dominates and it drives `Ta` to the 10 °C minimum: in the
`nominal_heatup` scenario the part *cools* from 28 °C to `Tc1` = 11.41 °C by the
final step (`disturbance_step60`, the same run, reaches 1.85 °C — colder still,
since the 15 °C drop compounds the same saturated-low-`Ta` behaviour); and
**`α` stays at or below 1.0e-5 for the entire run — no cure occurs at all.** Both
controllers agree perfectly because both are doing nothing, saturated against
the same lower bound. This is reported specifically because it is the exact trap
of reading agreement as equivalence, and it would have been the headline result
had the cure state not been checked. (Source:
`results/final_comparison/70b83cd9_N5_soft_identical_20260811_015200/per_step_metrics.csv`,
columns `Tc1_cvx`/`alpha1_cvx`, both scenarios.)

## 8. Clipping analysis

| Configuration | SNN clipped | CVXPY clipped |
|---|---|---|
| Rev. 1 (hard, mismatched, N = 20) | 19.4 % (54.8 % in stiff window) | 0 % |
| N = 10, soft, identical — `snn_opt` 0.4.0 | 13.1 % (29.0 % in stiff window) | 0 % |
| **N = 10, soft, identical — `snn_opt` 0.6.0** | **3.8 %** (12.9 % in stiff window) | 0 % |

CVXPY has no clipping stage — its constraints are enforced inside the QP. The
SNN's clip is the exact Euclidean projection of the first move onto its
feasible interval. It is a scalar safety filter, **not** a feasibility guarantee
for the full decision vector, and its rate is published rather than absorbed.

Clipping has fallen by a factor of ~3.5 with the dependency upgrade (§5.3),
tracking the five-order improvement in constraint residual — the solver output
now needs correcting far less often. **It has not vanished**: at 12.9 % of
stiff-window steps the applied move still originates from the filter rather
than from a certified solver output, and that remains the single largest
outstanding objection to an equivalence claim.

## 8.5 Compute time

Previously absent from this report. Both controllers are now timed in the
**same process, on the same per-step sequence**, at the recommended
configuration (N = 10, soft, `trust_region = False`, `k0_scale = 0.1`).
`build` covers the canonical QP construction plus solver-object setup;
`solve` covers only the solver call. Medians are quoted alongside means because
CVXPY's first few solves are compilation-dominated outliers.

| Median total ms/step, nominal | `snn_opt` 0.4.0 | **`snn_opt` 0.6.0** |
|---|---|---|
| CVXPY / OSQP | 5.76 | 5.47 |
| SNN-QP | 113.75 | **48.66** |
| **Ratio (SNN ÷ CVXPY)** | **19.8×** | **8.9×** |

**The SNN is ~8.9× slower than OSQP — better than before, still not
comparable.** Under 0.4.0 the solver never terminated early, exhausting its
full 8000-iteration budget every step at a near-constant ~113 ms. Under 0.6.0
the KKT certificate lets roughly half of nominal steps stop early, roughly
halving the median; in the stiff window it drops further to 27.2 ms (5.0×
CVXPY), because there the projection watchdog terminates the hardest solves
sooner.

QP *construction* is marginally cheaper on the SNN side (0.73 vs 0.74 ms) —
the entire gap is in the solve.

**Read the ratio, not the milliseconds.** Timing is the only quantity in this
report that is not bit-reproducible. Repeating the identical 0.6.0 run on the
same machine moved the SNN nominal median from 47.0 to 48.7 ms and the CVXPY
median from 5.5 to 5.5 ms, i.e. the ratio from 8.6× to 8.9×; the disturbance
scenario moved further (both sides roughly +50 %) under background load while
its *ratio* held at 8.5–8.7×. Every other metric here — convergence, residual,
clipping, RMS difference, objective gap — reproduced to the last recorded digit
across those runs. Treat absolute milliseconds as indicative and the ratio as
the finding.

**Correcting an earlier claim.** A previous statement that compute time was
"comparable to, not faster than" OSQP was drawn from the superseded N = 20 /
hard-constraint harness, where CVXPY is itself slow (116 ms/step) and the ratio
flatters the SNN to ~1.6×. At the configuration this report actually
recommends, that claim does not hold and has been corrected here and in the
repository's contributor notes. The gap has since narrowed from 19.8× to ~8.9×
via the dependency upgrade (§5.3) — but "narrower" is not "comparable", and no claim of
computational advantage is made anywhere in this report.

**What this does and does not mean.** This is a CPU comparison between a
mature, C-backed interior-point/ADMM solver and a research SNN solver running
its full iteration budget — it is not evidence about the SNN's value
proposition, which rests on neuromorphic or FPGA execution where the
iteration structure maps to hardware differently. It *is*, however, the honest
CPU number, and no claim of computational advantage is made anywhere in this
report.

Source: `tools/final_controlled_comparison.py` →
`results/final_comparison/d80ccb05_N10_soft_timed_*/summary.json` (`timing_ms`),
per-step columns `build_ms_*`, `solve_ms_*`, `total_ms_*` in the CSV.

## 9. Plant behaviour (per the §1 definition of "safe")

At N = 10, soft, model-identical, both controllers produce **the same** closed-loop
outcome: 2 gradient-limit excursions per 160 steps, max `Tc1` 137.8 °C, final
`α = 1.000` (full cure), and **zero** actuator box or rate violations. Gradient
excursions are a property of the plant/horizon, not of the solver choice —
CVXPY exhibits them equally.

## 10. Limitations

- **Convergence is partial, not achieved.** Under `snn_opt` 0.6.0 the rate is
  51.3 % / 46.9 % / **22.6 %** (nominal / disturbance / stiff window). The
  stiff window — the regime the controller exists for — is the worst of the
  three. At **N = 20 the certificate fails by a factor of 113** and the §5.2
  prediction that a scale-invariant test would not rescue that horizon is
  confirmed.
- **The full-horizon solution at N = 20 is not optimal**, even though `u₀` is:
  relative objective gap 40 at `k0=0.1`, iterate norm ~3e9. Only the first move
  is applied, but "solves the same QP" refers to the problem posed, not to the
  whole vector returned.
- **The result is dependency-sensitive in both directions.** Two `snn_opt`
  configuration details — the deprecated `proj_grad_tol` alias silently
  selecting the legacy test, and `max_projection_iters` becoming a hard
  watchdog — each independently produce a *wrong* conclusion if missed: the
  first leaves the old scale-sensitive criterion in place, the second stops the
  plant curing altogether (§5.3). Any future dependency change must re-run
  `tools/snn_opt_regression_baseline.py` and check final `α ≈ 1.0` before any
  metric is read.
- Objective gaps across solver versions are **not** comparable unless
  restricted to a common step set — 0.4.0 could grade only 45–59 % of steps
  (§5.3).
- Soft state constraints change the control problem: gradient limits become
  strongly-penalised preferences rather than hard guarantees. Both controllers
  see the identical change, so the *comparison* stays fair, but the absolute
  safety guarantee is weaker than the hard formulation nominally promised (a
  formulation which was, at stiff steps, infeasible and therefore unimplementable).
- The stiff-exotherm scenario is a labelled window of the nominal run, not an
  independently-initialised simulation.
- Reducing N from 20 to 10 was selected empirically on this plant; it has not
  been justified from a control-theoretic stability argument.
- Numbers are not comparable to `docs/SNN_QP_SOLVER_PARITY_REPORT.md` (different
  methodology: misaligned scripts, pre-fix QP window, no residual definitions).

## 11. Next steps

1. ~~Evaluate `snn_opt` ≥ 0.6.0.~~ **Done — adopted in Revision 4, see §5.3.**
   Formal convergence 0 % → 22.6–51.3 %, all steps feasible, residual down five
   orders, clipping down 3.5×, solve time down 2.4×. The §5.2 prediction that
   the new certificate would still not fire at N = 20 was **confirmed** (KKT
   residual/tolerance = 113). Adoption required two non-obvious configuration
   changes, both documented in §5.3 — it was not a drop-in.
2. Investigate CVXPY's own `infeasible`-status steps under the hard formulation
   (21/160 nominal) — the symmetric counterpart to the SNN investigation. §4.1
   now supplies the mechanism: the hard form's `k = 0..4` gradient rows are
   exactly decision-independent, so CVXPY is correct to report `infeasible`.
3. Justify the horizon choice from the plant's thermal time constants rather
   than empirically.
4. ~~Resolve the unexplained `n_projections = 0`-despite-large-residual
   anomaly.~~ **Resolved — see §4.1.** The projector locks onto an exactly
   zero-normed, unconditionally-violated gradient row; `_project_adaptive`'s
   `if ||c_j||² < 1e-12: continue` guard skips it *without* incrementing the
   counter and *without* altering the residual, so `argmax` re-selects the same
   dead row indefinitely. Not a counter bug.
5. ~~Report the degenerate-row behaviour upstream.~~ **Already fixed upstream.**
   `snn_opt` 0.6.0 raises `ValueError: constraint row 82 has a zero normal and
   d > 0: the problem is certifiably infeasible` on the hard-form stiff QP —
   naming **the same row** this report identified analytically in §4.1, found
   independently. What remains is to confirm whether the *saturating* case
   (soft form, 200/200 projections per iteration) is fully addressed by the
   0.5.0 watchdog or only made visible by it.
6. ~~**Close the stiff-window gap.**~~ **Addressed in Revision 5, partially.**
   Clipping there is now **0 %** (§15.3). Convergence is not closed and the
   three candidate directions listed here were all tested: terminal/constraint-set
   redesign does not help (§16.1), step-size re-tuning does not help (§17), and
   the remaining barrier is the frozen-Jacobian prediction, not the constraint
   or the step size (§18.3).
7. **Re-examine `k0_scale`.** Under 0.6.0 the relationship between step size and
   final feasibility inverted at N = 20 (`k0 = 0.5` now reaches 8.7e−7 while
   `k0 = 0.1` exhausts its projection budget at 1.2e−2). The recommended
   `k0 = 0.1` was tuned against 0.4.0 and may no longer be optimal.

## 12. Overall conclusion

**B′ — Same QP; SNN-QP is feasible everywhere and converges on a substantial
fraction of steps, but not reliably, and not at the long horizon.**

"Same QP" is a substantiated claim, not a qualified one: the prediction model
is identical by default, the canonical construction is bit-identical given
identical inputs, and all constraints live in the QP for both controllers.

What changed in Revision 4 (§5.3), on the recommended configuration:

| | Rev. 1 | Rev. 3 (0.4.0) | **Rev. 4 (0.6.0)** |
|---|---|---|---|
| Formal convergence | 0 % | 0 % | **22.6–51.3 %** |
| Steps feasible enough to grade | 21–28 % | 45–59 % | **100 %** |
| Max residual | 1.85e5 | ~1.55 | **~2e−5** |
| Clipped applied moves | 19.4 % | 13.1 % | **3.8 %** |
| RMS applied-control difference | 16.005 °C | 0.714 °C | **0.707 °C** |

**Why this is still not conclusion A (equivalence).** Formal convergence is
22.6 % in the stiff window — the regime the controller exists to handle — so a
majority of the hardest steps still terminate without a certificate. Peak
control difference is 3.52 °C. At N = 20 the certificate fails by a factor of
113. And 12.9 % of stiff-window applied moves still come from the safety clip
rather than a certified solver output. No tolerance this report would state in
advance is met by those four numbers together.

**Why it is no longer plain B.** "Does not reliably converge" understates a
solver that is now feasible on 100 % of steps, certified on about half of the
nominal ones, and accurate to 1.2e−4 relative objective gap on every step it
can be graded on. The honest position is that the *previous* conclusion was
partly an artifact of a mis-specified stopping test and an inadequate
projection budget in the pinned dependency — and partly a real limitation that
survives the fix.

C is not available: the soft-form QP is feasible everywhere (§4.1), and the
hard-form infeasibility is now proved rather than inferred. D does not apply —
the comparison *was* fully identical, which is what Revision 2 established.

## 13. FPGA / hardware deployment

**Remains deferred**, in agreement with the advisor — but the case has moved.

Revision 3 listed three software problems blocking a meaningful hardware phase.
The 0.6.0 upgrade (§5.3) has substantially addressed two of them:

| Pre-hardware condition (Rev. 3) | Status |
|---|---|
| Projection budget no longer saturates | **Largely resolved** — watchdog terminates cleanly; residual ~2e−5 |
| Applied move no longer depends on the clip at ~29 % of stiff steps | **Improved, not resolved** — now 12.9 % |
| Full-horizon N = 20 solution is optimal, not just `u₀` | **Not resolved** — certificate fails by 113× |

The prediction recorded in Revision 3 — that a scale-invariant certificate
would make the *criterion* honest without making the N = 20 solve converge —
was confirmed exactly. That horizon remains unsolved.

**Why hardware is still premature.** Formal convergence in the stiff exotherm
window is 22.6 %, and 12.9 % of applied moves there still come from the safety
clip. Committing to fixed hardware means freezing the solver's behaviour in the
one regime where it is least certified. The remaining work (§11.6–11.7) is
narrow and well-posed — close the stiff window — and it is a software problem.

**What would change the recommendation:** stiff-window convergence
comfortably above ~90 % with clipping in the low single digits, on a
configuration that still cures the part. At that point the hardware experiment
tests the SNN's actual value proposition — energy and latency on neuromorphic
substrate — rather than baking in a solver that is unreliable exactly when the
plant is hardest to control.

---

# Revision 5 — closing the stiff exotherm window

Revision 4 left three open items: close the stiff window; re-tune `k0_scale`;
and settle whether the saturating-projection case was fixed by the 0.5.0
watchdog or merely made visible by it. All three are now answered. Two of them
did not answer the way the Revision-4 write-up predicted, and those reversals
are recorded here rather than quietly dropped.

Literature grounding for this section: Mayne et al., *Automatica* 36(6):789-814 (2000)
on terminal ingredients and recursive feasibility; Grune & Pannek, *Nonlinear Model
Predictive Control* (Springer, 2017) on linearisation validity and reachability;
Kerrigan & Maciejowski, UKACC Control (2000) on exact penalty functions; and the
MathWorks MPC Toolbox documentation on output constraints inside a plant's delay.

## 14. The gradient constraint has relative degree 5

### 14.1 The mechanism

`Ta` enters the plant only at the outer tooling node (`Bp` has support at index
6 alone) and heat diffuses inward one node per sample. Measured directly:

| `p` | support of `Ap^p Bp` | `(Ap^p Bp)[0]` (`Tc1`) | `(Ap^p Bp)[2]` (`Tc3`) |
|---|---|---|---|
| 0 | {6} | 0 | 0 |
| 1 | {5,6} | 0 | 0 |
| 2 | {4,5,6} | 0 | 0 |
| 3 | {3,4,5,6} | 0 | 0 |
| 4 | {2,…,6} | 0 | **3.88e−3** |
| 6 | {0,…,6} | **1.07e−3** | 9.63e−2 |

The constrained output is `c^T x = x[0] − x[2] = Tc1 − Tc3`. Since
`Γ[i,j] = Ap^{i−1−j} Bp`, gradient row `i` is the **zero vector** whenever
`i − 1 ≤ 3`, i.e. for `i ≤ 4`. **The relative degree is 5 and rows k=0..4 are
exactly zero — at every operating point, at every horizon.**

This upgrades Revision 4's finding from an observation about particular stiff
states to a structural property of the discretisation stencil. Such a row is
not a constraint: it reduces to `0 ≤ GRADIENT_MAX ∓ (Φ x₀)_k`, a predicate on
the current state that no input can influence. If the predicate is false the QP
is unconditionally infeasible.

This is a documented MPC failure mode, not a novel one. MathWorks' MPC Toolbox
documentation states it directly: "consider a SISO plant with five sampling
periods of delay. An OV constraint before the sixth prediction horizon step is,
in general, impossible to satisfy."

### 14.2 Horizon length was never the cause

The set of unsatisfiable rows is **identical for N = 5, 10, 15 and 20**,
measured at every step of a 159-step trajectory. Lengthening the horizon cannot
fix it. Worse, `N=5` has a second degeneracy on top of the one in §7: with
`r=5` it has **no live gradient rows at all**, so its constraint is vacuous.

| `N` | hard form as built | dead rows removed |
|---|---|---|
| 5 | 11/159 infeasible | 0/159 — *but zero live gradient rows* |
| 10 | 15/159 | 13/159 |
| 15 | 18/159 | 16/159 |
| 20 | 21/159 | 19/159 |

### 14.3 What was done

`build_canonical_qp` now omits rows whose normal is exactly zero and **reports**
them via `gradient_rows`, including `unactionable_predicted_violation_degC` —
the largest predicted excursion on a row no admissible input could have
prevented. Removing the rows without reporting them would convert a real
physical limitation into an invisible one. `drop_uncontrollable_rows=False`
reproduces the old constraint set for A/B work.

Read that reported number carefully: it reaches 391 °C, but it is a
*frozen-Jacobian prediction* from a model measured to over-predict this
quantity by two orders of magnitude during gelation. The **actual** nonlinear
plant peaks at 28.9 °C and breaches the 10 °C limit on 3 of 160 steps.

Artifact: `results/constraint_set_experiment.json`. Test: `tests/test_qp_parity.py` section 6.

## 15. The projection budget was the real defect

### 15.1 Diagnosis

`convergence_reason` distinguishes three terminations that Revision 4 collapsed
into a single `converged=False`. On 31 frozen stiff-window states at the
Revision-4 budget of 2000:

| termination | count |
|---|---|
| `projection_budget_exhausted` | **15** |
| `max_iterations` | 11 |
| `converged(...)` | 5 |

The solver was **aborting after ~130 of its 8000 permitted iterations** on
roughly half the stiff window — not failing to converge, but never finishing.

Note also that the certificate is a *conjunction*:
`converged(kkt(...); obj_plateau(...))`. Setting `enable_early_stopping=False`
removes the plateau half and convergence drops to 0 %. That is not evidence the
KKT test is failing, and it was briefly misread as such.

### 15.2 The fix and its saturation point

| `max_projection_iters` | stiff conv. | median ms | aborts |
|---|---|---|---|
| 2000 | 16.1 % | 9.8 | 15 |
| **5000** | **25.8 %** | 297.9 | **0** |
| 20 000 | 25.8 % | 296.9 | 0 |
| 100 000 | 25.8 % | 303.6 | 0 |
| 500 000 | 25.8 % | 299.5 | 0 |

A genuine threshold, not a knob: it saturates exactly at 5000. Raising
`max_iterations` instead does nothing (8000/30000/100000 give 25.8 % at up to
12× the time), so the residual non-convergence is a real limit of the
projected-gradient method, not a budget problem. The benign window is
unaffected either way (60 % at both budgets).

**This settles the standing question:** the 0.5.0 watchdog made the saturating
projection case *visible*; it did not fix it.

### 15.3 The closed-loop payoff: clipping goes to zero

| Metric (stiff window) | Rev. 4 | Rev. 5 |
|---|---|---|
| Applied moves from the safety clip | 12.9 % | **0.0 %** |
| `projection_budget_exhausted` | about half of steps | **0** |
| Max constraint residual | 1.92e−5 | **6.8e−7** |
| Formal convergence | 22.6 % | 16.1 % |
| Median solve time | 27.2 ms | 425.9 ms |

Clipping is **0.0 % in all three scenarios**. Every applied move now comes from
the solver rather than from the output filter — which Revision 4 named as "the
largest remaining objection to any equivalence claim".

Attribution is separated by experiment, not asserted:

| configuration | stiff conv. | stiff clip | residual |
|---|---|---|---|
| budget 2000, dead rows kept (Rev. 4) | 22.58 % | 12.90 % | 1.92e−5 |
| budget 2000, dead rows **dropped** | 16.13 % | 12.90 % | 2.37e−5 |
| budget **5000**, dead rows dropped (Rev. 5) | 16.13 % | **0.00 %** | 6.84e−7 |

Dead-row removal moved the convergence rate and nothing else; the budget moved
the clipping and the residual.

### 15.4 The convergence rate fell because the test got stricter

This is the reversal that matters most, and it would be easy to misreport as a
regression. The KKT tolerance is `kkt_rel_tol × kkt_scale`. Dropping the dead
rows shrinks `kkt_scale`, tightening the bar while the residual is unchanged:

| step | `kkt_scale` kept → dropped | `kkt_tol` kept → dropped | `u₀` difference |
|---|---|---|---|
| 80 | 341 → 302 | 3.41e−2 → 3.02e−2 | 1.4e−14 |
| 100 | 344 → 306 | 3.44e−2 → 3.06e−2 | 0.0 |

**The applied move is identical to 1e−14 °C.** The solution did not get worse;
the threshold moved. The corollary is a reporting rule: **convergence rates are
not comparable across different constraint sets**, because the certificate's
threshold is a function of the problem.

### 15.5 The cost, stated plainly

Solve time at the recommended configuration is **16.2×/22.5×/72.6×** the OSQP
baseline (nominal/disturbance/stiff, from the `f45e2273_clean_lti` run behind
Table I) — up from 8.9×/8.7×/5.0× at Revision 4. This is a deliberate trade,
not a regression: the Revision-4 timing was fast *because the solver was
giving up*. Paying the full solve cost is what took clipping to zero. Anyone
who prefers the old operating point can set `_MAX_PROJECTION_ITERS = 2000` and
accept 12.9 % clipping in the stiff window.

(An earlier version of this section quoted 16.5×/43.7×, from the Aug-23
`c00671a0_N10_soft_rev5` run — superseded by the Sept-15 clean regeneration;
see the correction note at the top of this file.)

Artifact: `results/solver_budget_experiment.json`.

## 16. Two candidate fixes ruled out by measurement

Both were plausible, both were in the plan, and both are refuted. Recording
them prevents a future session re-deriving them.

### 16.1 The constraint set does not drive convergence

Sweeping the gradient-row count from 10 down to 1 — dead-row removal and every
constraint horizon `Nc` from 6 to N, at N=10 and N=20 — leaves stiff-window
convergence **flat at 16.1 %** (N=10) and **19.4 %** (N=20), with the applied
move unchanged to about 1e−7 °C. `_condition()` row-normalises, so the
constraint row-norm spread is √2 ≈ 1.41 in *every* configuration, and `cond(H)`
is about 780 in both stiff and benign states. There is no conditioning headroom
to recover here.

A constraint horizon is therefore **not** adopted. The option remains available
(`constraint_horizon=`) and is documented, but switching it on would reduce the
constraint set without buying anything measurable.

### 16.2 The l1 slack penalty is already exact

Audited against Kerrigan and Maciejowski's condition rho > ‖λ*‖_inf across 159
steps:

| quantity | value |
|---|---|
| `slack_weight_lin` (rho) | 1000 |
| max ‖λ*‖_inf on gradient rows | **1.15e−5** |
| median ‖λ*‖_inf | 1.51e−7 |
| steps where exactness holds | **100 %** (146/146 hard-feasible) |
| max realised `u₀` soft − hard | 4.10e−6 °C |
| hard-feasible steps (dead rows removed) | 91.8 % |

The penalty exceeds the requirement by about 10⁸. Penalty scaling was never a
defect, and re-tuning it would be wasted effort. The quadratic term
(`slack_weight_quad=100`) is *never* exact at finite weight by construction; its
realised contribution is the 4.1e−6 °C above, which is negligible here.

Artifact: `results/exact_penalty_audit.json`.

## 17. `k0_scale` needs no re-tune

| `k0_scale` | stiff convergence |
|---|---|
| 0.05 | 22.6 % |
| **0.10** | **25.8 %** |
| 0.50 | 19.4 % |
| 0.90 | 16.1 % |

Monotone away from 0.1 in both directions. The Revision-4 hypothesis that the
step-size/feasibility relationship had inverted under 0.6.0 is **not supported**
at the recommended configuration. The value stays at 0.1.

## 18. What Revision 5 does not fix

Stated plainly, because the temptation is to present the clipping result as
closure:

1. **Stiff-window convergence is 16.1 %, and this revision did not raise it.**
   Every non-converged step terminates on `max_iterations` with the certificate
   unmet, and more iterations demonstrably do not help. This is a limit of the
   projected-gradient method on this QP.
2. **N=20 still fails the certificate by about 113×.** Untouched.
3. **The prediction model is still a frozen Jacobian**, over-predicting the
   gradient by about 2 orders of magnitude ten steps out during gelation. This
   is the root cause of the large slacks and, indirectly, of the 8.2 % of steps
   that remain hard-infeasible. Fixing it means an LTV prediction
   (re-linearising along the horizon) — a substantially larger change that
   alters the condensation itself.
4. **No terminal ingredient exists**, so there is still no recursive-feasibility
   or nominal-stability guarantee — only step-wise feasibility, observed.
5. **Compute is now 16.2×/22.5×/72.6× the baseline** (nominal/disturbance/
   stiff). The SNN's case continues to rest entirely on neuromorphic/FPGA
   execution.

**Hardware remains held.** The Revision-4 gate was "stiff-window convergence
comfortably above ~90 % with clipping in the low single digits". Clipping is now
**0 %**, which clears half the gate; convergence at 16.1 % does not clear the
other half.

## 19. Advisor review, and the quick feasibility check it asked for

Section 18 left the LTV rewrite as an estimated week of work with no evidence
it would help anything measured here. That estimate went to the project's
research advisor along with the rest of Revision 5. His reading closes three
of the four open questions in `docs/PROGRESS_UPDATE_REV4.md` §8 outright and
narrows the fourth to a specific, bounded check before committing the week.

**The three closed questions.** Convergence rate is a diagnostic, not a
correctness measure or a blocker: the stiff steps are genuinely infeasible
under the hard-constraint form (§14, §4.1 of the earlier revisions), and a
genuinely infeasible step fails *any* solver's stopping test by construction,
so 0 % clipping with every applied move solver-produced is an acceptable
software-phase stopping point regardless of the convergence number. The
projected-gradient method is not the ceiling — §16.1 already showed it
reaches the right answer wherever the problem is well posed; the failures are
infeasibility, not the solver, so the lever is the formulation. And the
paper's contribution is the solver-equivalence claim under a
neuromorphic-hardware-efficiency motivation, not controller performance —
the prediction model is stated as a limitation and is not pursued further in
this line of work, to avoid opening a controller-design front alongside the
solver-comparison one.

**The mechanism connecting §15.4 (LTV: it will not move convergence) and §18
item 3 (frozen-Jacobian over-prediction).** These were previously reported as
two separate, unconnected findings. The advisor's reading: they are the same
phenomenon. The frozen model over-predicts the exotherm across the horizon,
and that over-prediction is exactly what manufactures the huge slacks and the
8.2 % hard-infeasible rate at stiff steps — an accurate prediction would not
fix convergence, but it would shrink the *infeasible region* down to the few
steps where the plant genuinely breaches the limit. This reframes the LTV
rewrite as a **feasibility fix, not a convergence fix**, and makes it testable
independently of the convergence question: before committing a week to it, do
the frozen and the accurate prediction actually disagree about which rows are
infeasible, on real stiff states?

### 19.1 Method

`tools/ltv_feasibility_probe.py`. One fixed CVXPY-driven trajectory (N=10,
soft, `trust_region=False` — the recommended configuration, same harness
pattern as `record_states()` in `tools/constraint_set_experiment.py`) is
replayed and every `(state, applied control)` pair recorded. Six stiff-window
states are selected by highest `rho(Ap)` (steps 87–92; this range brackets
step 88, the state already cited in §14 as the reference point for the
frozen-Jacobian over-prediction table).

At each selected state `k`, holding the horizon and the **realised** control
sequence `us[k:k+10]` fixed (both models see the identical input — this is
the same quantity the constraint rows actually bound, not a zero-input free
response):

- **Linear**: propagate the frozen `(Ap, Bp)` from `src/dynamics.linearize`
  exactly as `src/qp_builder.py`'s `Phi`/`Gamma` construction does (row `h`
  predicts the state `h` steps ahead; row 0 is `x0` itself).
- **Nonlinear**: deep-copy `AutoclavePlant`, seed it from state `k`, step it
  forward with the same control sequence, read the actual `Tc1 - Tc3` at each
  row.

Each row is classified against `GRADIENT_MAX = 10 °C` (two-sided): **genuine**
(both models predict a breach), **artifact** (only the linear model does),
**missed** (only the nonlinear model does — the dangerous direction), or
**clear** (neither does).

### 19.2 Result

Row-by-row for the six selected states (linear vs. actual `Tc1 - Tc3`, °C;
`g`=genuine, `a`=artifact, `c`=clear):

| step | h=0 | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 | h=9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 87 | −4.0/−4.0 c | −3.7/−3.6 c | 9.4/−2.5 c | 31.6/0.3 **a** | 63.9/8.2 **a** | 108.8/28.9 **g** | 170.5/14.9 **g** | 254.8/11.7 **g** | 369.7/9.8 **a** | 525.8/8.5 **a** |
| 88 | −3.6/−3.6 c | −2.8/−2.5 c | 16.8/0.3 **a** | 54.6/8.2 **a** | 115.3/28.9 **g** | 206.8/14.9 **g** | 341.3/11.7 **g** | 536.3/9.8 **a** | 817.3/8.5 **a** | 1220.6/7.5 **a** |
| 89 | −2.5/−2.5 c | 0.0/0.3 c | 31.3/8.2 **a** | 101.0/28.9 **g** | 226.6/14.9 **g** | 433.4/11.7 **g** | 759.1/9.8 **a** | 1260.5/8.5 **a** | 2024.5/7.5 **a** | 3183.9/6.8 **a** |
| 90 | 0.3/0.3 c | 8.7/8.2 c | 62.1/28.9 **g** | 193.6/14.9 **g** | 445.2/11.7 **g** | 865.5/9.8 **a** | 1512.7/8.5 **a** | 2466.8/7.5 **a** | 3852.8/6.8 **a** | 5880.1/6.2 **a** |
| 91 | 8.2/8.2 c | 29.8/28.9 **g** | 77.7/14.9 **g** | 154.0/11.7 **g** | 198.4/9.8 **a** | 147.6/8.5 **a** | 7.7/7.5 c | −118.0/6.8 **a** | −100.3/6.2 **a** | 60.1/5.7 **a** |
| 92 | 28.9/28.9 **g** | 14.8/14.9 **g** | −20.9/11.7 **g** | 49.8/9.8 **a** | −94.5/8.5 **a** | 185.6/7.5 **a** | −328.1/6.8 **a** | 520.5/6.2 **a** | −582.5/5.7 **a** | −202.7/5.2 **a** |

Aggregate over 60 rows (6 states × 10 horizon rows): **18 genuine, 31
artifact, 0 missed, 11 clear**. Of the 49 rows the current builder would flag
as a predicted violation, **63.3 % are artifacts** of the frozen-Jacobian
prediction — the plant does not actually breach the limit there. Zero rows
are missed: the frozen model never under-warns at these states, so nothing
here weakens the existing safety case, only the feasibility one.

The genuine and artifact rows are not scattered randomly. Genuine violations
cluster tightly at the row that corresponds to the true exotherm peak at each
state (the diagonal running from `h=5` at step 87 to `h=0` at step 92 —
i.e., the same physical event, seen from further or nearer in the horizon).
Every row further out than that peak is an artifact at every one of the six
states: the frozen model keeps extrapolating the exotherm's *growth* — by
step 92 it has gone unstable enough to swing sign every row (`rho(Ap) > 1`
with the model's eigenstructure past gelation) — while the real plant is
self-limiting and has already burned out. This matches, independently, the
`h≈5` controllability floor and `h≈3` prediction-trustworthiness ceiling
already reported in §"Future work" of the technical report: genuine rows sit
almost exactly in the narrow band between them, and the frozen model is
wrong on essentially everything past it.

Artifact: `results/ltv_feasibility_check.json`.

### 19.3 Reading

This settles Q2 by the advisor's own stated test: **the feasible set does
open up.** 63.3 % of what the hard-constraint form currently treats as a
predicted violation, across six independently selected stiff states, is not
a real plant behaviour — it is the frozen Jacobian extrapolating an exotherm
that has already turned over. An accurate (LTV) prediction would not
eliminate the constraint set — a genuine core of violations remains, and it
sits exactly where the earlier horizon-overlap argument said it would — but
it would shrink the infeasible region substantially, which is the mechanism
the advisor described and the earlier revisions could not connect on their
own.

This is a **feasibility finding, not a convergence one**, per the advisor's
explicit caveat: nothing here is evidence the 16.1 % certificate rate would
move. It is evidence that the constraint set the certificate is being judged
against is partly synthetic, which is a different and independently
worthwhile thing to fix.

By the advisor's stated criterion ("if it does [open up], the week is worth
it"), **the LTV rewrite is recommended as the next step**, scoped as a
feasibility repair to the prediction model, not a convergence repair — see
the technical report's revised Future Work section. This check does not
implement that rewrite; it only establishes that it is worth doing.

## 19.4 Clean-tree regeneration, and what it caught

Before folding the LTV work into a paper draft, the three recommended-config
runs (LTI, LTV warm-start, LTV constant-nominal) were re-run from a
confirmed-clean, fully-committed tree (`git_working_tree_dirty_files: []`
recorded in each run's `summary.json`, commit `f45e227`) — the discipline
§"Reproducibility" already claims every number should satisfy, verified
rather than assumed. Doing this caught the §6 staleness corrected above: a
run from commit `6bb7dc2c` (before any LTV code existed) already shows
50.0 % / 45.6 % nominal/disturbance convergence, proving the discrepancy
predates the LTV work entirely — §6 was simply never re-measured in full
after §14/§15 landed.

### A second question, answered from data already in hand

Rather than leave the 16.1 % stiff-window figure as an unexplained weak
point, every non-converged stiff-window step was classified by **which half**
of the convergence certificate it fails — the certificate is a conjunction
(`converged = kkt(...) AND obj_plateau(...)`, invariant 13), so a step can
fail the overall flag while its KKT half already passes comfortably.
Classification is by the KKT half directly (`kkt_residual <= kkt_tolerance`,
an objective fact already logged per step), with the independently-computed
objective gap vs. a reference solve reported as supporting evidence, not the
classifier itself. Method and artifact:
`tools/stiff_convergence_diagnosis.py` → `results/stiff_convergence_diagnosis.json`.

| | LTI | LTV (warm-start) |
|---|---|---|
| Stiff steps | 31 | 31 |
| Formally converged | 5 (16.1 %) | 13 (41.9 %) |
| Non-converged, KKT half already passes (blocked only by the plateau half) | 12 — objective gap median 1.6e−5, max 2.6e−4 | 6 — objective gap median 2.6e−5, max 1.2e−4 |
| Non-converged, KKT half itself fails (genuinely unresolved within budget) | 14 — objective gap median 4.9e−3, max 1.9e−2 | 12 — objective gap median 4.5e−4, max 8.2e−3 |

Combining "formally converged" with "KKT half already passes": **17 / 31
(54.8 %) of LTI's stiff-window steps, and 19 / 31 (61.3 %) of LTV's, are
effectively correct** — a reference-quality or near-reference-quality
solution — even though the certified rate is 16.1 % / 41.9 %. The genuinely
far-from-optimal minority is concentrated tightly: steps 77–87 (LTI) /
78–85 (LTV), the window immediately approaching the true exotherm peak, plus
a small tail (105–107 / 95–97, 101–102). This is the closest this project
gets to a bounded, nameable sub-regime where the method is genuinely
struggling, rather than an unexplained aggregate rate.

**Reading.** Formal convergence is not a good proxy for solution quality in
this stiff window — most of what it reports as failure is a stricter
secondary test (the objective-plateau half) blocking certification of an
already-correct answer, not evidence of a wrong one. The genuinely-hard
minority is real, bounded, and physically locatable (pre-peak exotherm
approach), which is a more useful and more honest characterization than the
single 16.1 % figure on its own — and it is also evidence relevant to Caveat
1 in `README_LTV.md`: LTV's higher certified rate is partly a genuine
solution-quality improvement (the far-from-optimal group's gap shrinks by
roughly an order of magnitude, 4.9e−3 → 4.5e−4 median) and partly the
`kkt_scale` threshold effect already named there — both are real, neither
alone explains the full 16.1 %→41.9 % jump.

## 19.5 A second stale number, caught by advisor review of the paper draft

§15.5's "8.9× → 16.5× overall, 5.0× → 43.7× stiff" compute-ratio claim is also
stale, for the same reason as §6: it was never re-quoted after §19.4's clean
regeneration. The 16.5×/43.7× pair is the Aug-23 `c00671a0_N10_soft_rev5`
run's `timing_ms`-derived ratio, not the Sept-15 `f45e2273_clean_lti` run
that Table I (and every other current-state number in this document) is
sourced from.

The `f45e2273_clean_lti` run's `summary.json` carries a precomputed
`snn_total_ms_over_cvxpy_total_ms_median` field per scenario:

| scenario | ratio |
|---|---|
| nominal | 16.23× |
| disturbance | 22.49× |
| stiff | 72.55× |

Convergence rates, residuals, and RMS control difference are bit-identical
between the two runs (confirming they are "the same" experiment under
§15.x's already-documented rule that timing, not correctness, drifts between
regenerations) — only the timing ratio differs, and only because it was
measured on a different machine/load on a different date, not because
anything regressed. The corrected per-scenario figures are now used
everywhere this ratio is quoted, with the superseded 16.5×/43.7× pair kept
visible in §15.5 rather than deleted, per this document's standing practice
of recording reversals instead of erasing them.
