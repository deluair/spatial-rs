# PhD Econometrics & Spatial Finance Guide — `spatial-rs`

A rigorous, replication-oriented guide to spatial autocorrelation diagnostics, concentrated maximum likelihood estimation (SAR, SEM, SDM), Lee (2004) QMLE inference, and LeSage–Pace (2009) spillover decomposition in pure base Rust (`spatial-core` / `spatial-cli`).

All formulas match the exact implementation in [docs/MATH_SPEC.md](MATH_SPEC.md) and `crates/spatial-core/src/`. Every numerical result in Section 4 comes verbatim from running `cargo run --release --example phd_replication` on this workspace. Every parity and benchmark figure in Section 5 comes verbatim from `benchmarks/results.json` and [docs/AUDIT_REPORT.md](AUDIT_REPORT.md).

---

## 1. Choosing the Right Spatial Model (Research Design Decision Matrix)

Spatial dependence enters cross-sectional regressions through three distinct channels: **endogenous interaction** ($Wy$, peers' outcomes affect $y_i$), **exogenous/contextual interaction** ($WX\theta$, peers' characteristics affect $y_i$), and **correlated unobserved shocks** ($Wu$, omitted spatial factors). Picking the wrong specification causes either omitted-variable bias (if $Wy$ or $WX$ is dropped), inconsistent spillovers (if SAR is imposed over SDM), or invalid standard errors (if $Wu$ is ignored).

| Goal / Estimator | Structural Equation | When to Use | Direct Effect | Indirect (Spillover) | `spatial-core` Entry Point |
|---|---|---|---|---|---|
| **ESDA** (Moran's $I$, Geary's $C$, LISA, $G_i^*$) | Non-parametric spatial association on $y$ | Pre-estimation clustering, hotspot/outlier mapping, residual diagnostics | — | — | `moran_i`, `geary_c`, `local_moran`, `getis_ord_g` |
| **OLS** (Classical & HC1) | $y = X\beta + \varepsilon$ | Baseline benchmark; check `moran_i_ols_residuals` & Anselin LM before stopping here | $\beta_r$ | $0$ | `fit_ols`, `anselin_lm_diagnostics` |
| **SLX** (Spatial Lag of $X$) | $y = X\beta + WX^*\theta + \varepsilon$ | Local exogenous spillovers only, zero endogenous feedback ($\rho = 0$); estimated via `fit_ols` on $[X, WX^*]$ | $\beta_r$ | $\theta_r$ | `fit_ols` + `w.lag_matrix` |
| **SEM** (Spatial Error) | $y = X\beta + u,\; u = \lambda Wu + \varepsilon$ | Spatial correlation confined to unobservables; **common factor** restriction $\theta = -\lambda\beta^*$ holds | $\beta_r$ | $0$ | `fit_sem_mle` |
| **SAR** (Spatial Lag) | $y = \rho Wy + X\beta + \varepsilon$ | Global endogenous outcome contagion; imposes constant spillover-to-direct ratio across all covariates | $\frac{1}{n}\operatorname{tr}(A^{-1})\beta_r$ | $\text{Total} - \text{Direct}$ | `fit_sar_mle` + `compute_impacts` |
| **SDM** (Spatial Durbin) | $y = \rho Wy + X\beta + WX^*\theta + \varepsilon$ | **Preferred general-to-specific starting point:** nests SAR ($\theta = 0$), SEM ($\theta + \rho\beta^* = 0$), and SLX ($\rho = 0$); allows heterogeneous spillover ratios | $\frac{1}{n}\operatorname{tr}(A^{-1}(\beta_r I + \theta_r W))$ | $\text{Total} - \text{Direct}$ | `fit_sdm_mle` + `compute_impacts` |

### Two Standard Model-Selection Workflows

1. **Bottom-Up (Anselin 1988; Anselin et al. 1996):** Fit OLS, run `anselin_lm_diagnostics`.
   - If neither $LM_{\text{lag}}$ nor $LM_{\text{err}}$ rejects, stay with OLS.
   - If only one rejects, estimate that model.
   - If **both** reject (typical in empirical work — see Part II below), compare the locally robust statistics: pick SAR if $RLM_{\text{lag}}$ dominates $RLM_{\text{err}}$, SEM if $RLM_{\text{err}}$ dominates $RLM_{\text{lag}}$, or escalate to SDM when both remain large.
2. **Top-Down / SDM-First (LeSage & Pace 2009; Elhorst 2010):** Because SDM remains **unbiased even when the true DGP is SEM** (omitted $Wu$ induces a valid common-factor SDM representation) and strictly nests both SAR and SEM, estimate SDM first, then test downward:
   - **Test 1 — `sdm_vs_sar_lr_test` / `wald_durbin_test`:** $H_0: \theta = 0$ ($\chi^2_{k^*}$). Fail to reject $\Rightarrow$ simplify to SAR.
   - **Test 2 — `common_factor_lr_test`:** $H_0: \theta + \rho\beta^* = 0$ ($\chi^2_{k^*}$). Fail to reject $\Rightarrow$ simplify to SEM.
   - **Test 3 — $\hat{\rho} = 0$ Wald/LR in SDM:** Fail to reject $\Rightarrow$ simplify to local SLX.
   - **Reject both (1) and (2):** Retain SDM and report LeSage–Pace (2009) Direct, Indirect, and Total impacts.

---

## 2. Exact Equations, Identification Assumptions & Asymptotic Theory

### 2.1 Spatial Weights Matrix $W$, Invariants, and Admissible Domain

$W \in \mathbb{R}^{n \times n}$ is stored in Compressed Sparse Row (CSR) format with strictly ascending column indices per row, zero diagonal ($w_{ii} = 0$), and finite nonzero weights.

**Cliff–Ord (1981) global invariants** (computed with Neumaier compensation in `weights.rs`):

$$S_0 = \sum_{i=1}^n \sum_{j=1}^n w_{ij}, \qquad S_1 = \frac{1}{2}\sum_{i=1}^n \sum_{j=1}^n (w_{ij} + w_{ji})^2 = \operatorname{tr}(W^\top W + W^2), \qquad S_2 = \sum_{i=1}^n (w_{i\cdot} + w_{\cdot i})^2.$$

**Standardization schemes (`WeightStyle`):**
- `Row` (`W`): $w_{ij} \leftarrow w_{ij} / \sum_m w_{im}$ (so $S_0 = n - n_{\text{islands}}$; rows sum to 1, giving $Wy$ the interpretation of a neighborhood average).
- `Binary` (`B`): all nonzero entries set to $1.0$.
- `GlobalSum` (`C`): scaled so $S_0 = n$, preserving relative centrality across sparse vs. dense regions.
- `VarianceStabilizing` (`S`, Tiefelsdorf, Griffith & Boots 1999): scales each row by $1 / \|w_i\|_2$ then rescales globally so $S_0 = n$, reducing heteroskedasticity between low-degree boundary units and high-degree interior units.
- `DoublyStochastic` (`DS`): Sinkhorn–Knopp iterative scaling so both row and column sums converge to $1$.

**Nonsingularity domain:** Let $\omega_{\min} < 0 < \omega_{\max}$ be the extreme real eigenvalues of $W$. Because complex conjugate eigenvalues $\alpha \pm i\beta$ yield strictly positive factors $(1 - \rho\alpha)^2 + (\rho\beta)^2 > 0$, the matrix $A(\rho) = I_n - \rho W$ is invertible over the real interval

$$\rho \in \bigl(\omega_{\min}^{-1},\; \omega_{\max}^{-1}\bigr).$$

For row-standardized island-free $W$, $\omega_{\max} = 1$ so the upper bound is always $1$, while $\omega_{\min}$ is generally strictly greater than $-1$ (e.g., $\omega_{\min} = -0.4473 \Rightarrow \rho_{\min} = -2.2354$ for the $n=400, k=6$ Haversine matrix in Section 4.3).

**Strict exogeneity of $W$:** Asymptotic consistency of Gaussian MLE requires $W$ to be predetermined (non-stochastic or exogenous to $\varepsilon$). Geographic contiguity, great-circle distance, and historical borders satisfy this more credibly than contemporaneous trade, migration, or financial-flow matrices.

### 2.2 Global and Local Spatial Autocorrelation (ESDA)

Let $z_i = y_i - \bar{y}$, $m_2 = \frac{1}{n}\sum_i z_i^2$, $m_4 = \frac{1}{n}\sum_i z_i^4$, and population kurtosis $b_2 = m_4 / m_2^2$.

**Global Moran's $I$ and Geary's $C$:**

$$I = \frac{n}{S_0}\frac{z^\top W z}{z^\top z}, \qquad \mathbb{E}[I] = -\frac{1}{n-1},$$

$$C = \frac{n-1}{2S_0}\frac{\sum_{i,j} w_{ij}(z_i - z_j)^2}{z^\top z}, \qquad \mathbb{E}[C] = 1.$$

Both analytical normality and randomization variances (Cliff & Ord 1981, $n \ge 4$) are computed exactly. Under parallel permutation inference ($M$ random draws via `std::thread::scope` and `derive_task_rng`), pseudo-$p$-values use the exact Phipson & Smyth (2010) formula so $p$-values are never zero:

$$p_{\text{one-sided}} = \frac{\min(c_{\ge}, c_{\le}) + 1}{M + 1}, \qquad p_{\text{two-sided}} = \min\!\bigl(1,\; 2\,p_{\text{one-sided}}\bigr).$$

**Local Moran's $I_i$ (LISA, Anselin 1995):**

$$I_i = \frac{z_i}{m_2^{(\kappa)}} \sum_{j=1}^n w_{ij} z_j, \qquad m_2^{(\kappa)} = \begin{cases} \frac{1}{n}\sum z_k^2 & (\text{`PopulationN'},\;\text{exact }\frac{1}{S_0}\sum_i I_i = I) \\ \frac{1}{n-1}\sum z_k^2 & (\text{`SampleNMinus1'},\;\text{PySAL convention}). \end{cases}$$

Conditional randomization (`LocalMoranVarianceMode::Conditional`, Sokal, Oden & Thomson 1998) holds $z_i$ fixed and permutes $z_{-i}$ across the $k_i$ neighbors. Significant units are classified into Moran scatterplot quadrants (`HighHigh`, `LowHigh`, `LowLow`, `HighLow`, `NotSignificant`) after multiplicity adjustment (`None`, `Bonferroni`, `BenjaminiHochberg` FDR, or `AnselinLocal`).

**Getis–Ord $G_i$ and $G_i^*$ (Ord & Getis 1995):** Standardized shift-invariant hotspot/coldspot $z$-statistics supporting self-inclusive $G_i^*$ (`BinarySelfInclude`, `PreserveNeighborWeights`, `RowNormalizedWithSelf`) and self-exclusive $G_i$ ($w_{ii} = 0$), with scale-invariant degeneracy guards for regular complete graphs.

**Exact Cliff–Ord (1981) OLS Residual Moran's $I$:** Applying naive Moran's $I$ to OLS residuals $e = My$ ($M = I_n - X(X^\top X)^{-1}X^\top$) ignores projection-induced correlation. `moran_i_ols_residuals` computes the exact finite-sample Gaussian moments using $Q_1$ from Householder QR of $X$ and symmetrized $V = \frac{1}{2}(W + W^\top)$:

$$\mathbb{E}[I_{\text{res}}] = \frac{n}{S_0(n-k)}\operatorname{tr}(MW), \qquad \tau_1 = -\operatorname{tr}(Q_1^\top V Q_1), \qquad \tau_2 = \tfrac{1}{2}S_1 - 2\|VQ_1\|_F^2 + \|Q_1^\top V Q_1\|_F^2.$$

### 2.3 Concentrated Gaussian MLE (SAR, SEM, SDM)

Let $A(\rho) = I_n - \rho W$ and $B(\lambda) = I_n - \lambda W$. All linear regressions avoid forming normal equations $(X^\top X)$ by using Householder QR (`QrDecomposition`).

- **SAR:** $y = \rho Wy + X\beta + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$. Let $e_0 = My$ and $e_L = MWy$ be the residuals of regressing $y$ and $Wy$ on $X$. Concentrating out $\beta$ and $\sigma^2$ reduces optimization to a 1D bounded Brent search over $\rho \in (\omega_{\min}^{-1}, \omega_{\max}^{-1})$:
  $$\ell_c(\rho) = -\frac{n}{2}\bigl(\ln(2\pi) + 1\bigr) - \frac{n}{2}\ln\!\left(\frac{(e_0 - \rho e_L)^\top (e_0 - \rho e_L)}{n}\right) + \ln\det(I_n - \rho W).$$
- **SDM:** $y = \rho Wy + X\beta + WX^*\theta + \varepsilon$. Identical concentrated likelihood with augmented design $Z = [X, WX^*]$, where `DurbinSpec::AllNonConstant` automatically excludes constant intercept columns from $X^*$ because $W\mathbf{1}_n = \mathbf{1}_n$ would create exact collinearity.
- **SEM:** $y = X\beta + u,\; u = \lambda Wu + \varepsilon$, equivalently $B(\lambda)y = B(\lambda)X\beta + \varepsilon$. Profile likelihood evaluates the filtered QR residual sum of squares $\mathrm{SSE}(\lambda) = \|M(\lambda) B(\lambda) y\|_2^2$ plus $\ln\det(I_n - \lambda W)$.

**Log-determinant backends (`LogDetMethod`):**
1. `SparseLu`: Exact Gilbert–Peierls (1988) left-looking Sparse LU with partial pivoting, fill-reducing ordering (`ReverseCuthillMckee` / `MinimumDegree`), sign-verified determinant, and Kahan summation of $\sum \ln|u_{jj}|$. Valid for any sparse graph, including asymmetric $k$-NN.
2. `PaceBarryGrid` (default): Parallel Chebyshev–Lobatto/uniform knot evaluation (41 knots) + boundary-pole-subtracted natural cubic spline, polished to exact Sparse LU Brent optimality ($\tau_{\text{abs}} = \tau_{\text{rel}} = 10^{-11}$) plus analytical score polish.
3. `ExactEigen`: Ord (1975) exact eigenvalues via Householder tridiagonalization + implicit symmetric QR — strictly exact and fastest for similarity-symmetric contiguity graphs ($W = D^{-1}A$, $A = A^\top$).
4. `MonteCarloTrace`: Barry & Pace (1999) Rademacher Hutchinson trace series for ultra-large sparse graphs.

**Identification (Manski 1993; Lee 2004, 2007; Bramoullé, Djebbari & Fortin 2009):**
- In a pure group-average matrix with identical peer groups (complete graph $K_n$), $y$, $Wy$, $X$, and $WX$ cannot be separately identified (Manski's reflection problem).
- For **SAR**, identification requires linear independence of $X$ and $W\mathbb{E}[y]$ (i.e., $I, W, W^2$ linearly independent when non-trivial covariates exist, so $W^2 X$ serves as an implicit instrument).
- For **SDM**, identification additionally requires $[X, WX^*, W^2 X^*]$ to have full column rank (i.e., $I, W, W^2$ linearly independent on $X^*$, satisfied by Queen/Rook contiguity and $k$-NN graphs because neighbors-of-neighbors include non-adjacent units and varying weights).
- Under Lee (2004), Gaussian QMLE remains $\sqrt{n}$-consistent and asymptotically normal even when $\varepsilon_i$ are non-Gaussian i.i.d. with zero mean, finite variance $\sigma^2$, and finite fourth moment — **provided** covariance uses the QMLE sandwich estimator rather than naive Expected Fisher Information.

### 2.4 Covariance Estimation: Expected Fisher vs. Lee (2004) QMLE vs. `ObservedFdHess`

Define $G = W A(\hat{\rho})^{-1}$ (or $W B(\hat{\lambda})^{-1}$ for SEM) and $\mu_L = G Z\hat{\gamma}$.
- **`ExpectedFisherExact`:** Exact analytical information matrix using parallel 8-wide batched sparse triangular solves for $\operatorname{tr}(G)$, $\operatorname{tr}(G^2)$, and $\operatorname{tr}(G^\top G)$. Note that SEM is block-orthogonal between $\beta$ and $(\lambda, \sigma^2)$.
- **`ExpectedFisherHutchinson`:** Replaces exact traces of $G$ with parallel Rademacher probes for very large $n$.
- **`QmleSandwich` (Lee 2004, *Econometrica*):** Adjusts the score outer product $J = \mathcal{I} + \Omega$ using sample third central moment $\hat{\mu}_3 = \frac{1}{n}\sum e_i^3$ and excess kurtosis $\hat{\gamma}_2 = \frac{1}{n}\sum e_i^4 / \hat{\sigma}^4 - 3$:
  $$\widehat{\Sigma}_{\text{QMLE}} = \mathcal{I}^{-1}(\mathcal{I} + \Omega)\mathcal{I}^{-1}.$$
  As shown in Table 1 Panel D (Section 4.1), when disturbances follow centered $\chi^2_3$ ($\gamma_2 = 4.0$), Expected Fisher coverage of $\hat{\sigma}^2_{\text{ML}}$ collapses to **69.5%** at $n=400$, whereas Lee (2004) QMLE lifts coverage to **90.0%**.
- **`ObservedFdHess`:** Numerical observed Hessian inverted at the MLE with symmetric diagonal equilibration and positive-definiteness check.

### 2.5 LeSage & Pace (2009) Impact Decomposition

In SAR and SDM, the reduced-form expectation is $\mathbb{E}[y \mid X] = A(\rho)^{-1}(X\beta + WX^*\theta)$. Therefore $\partial y_i / \partial x_{jr} \neq \beta_r \mathbf{1}[i=j]$. For each non-intercept covariate $r$, define the $n \times n$ partial-derivative matrix ($\theta_r = 0$ for SAR):

$$S_r(W) = (I_n - \rho W)^{-1}(\beta_r I_n + \theta_r W).$$

LeSage & Pace (2009, Ch. 2) summarize $S_r(W)$ into three scalar multipliers:

$$\bar{M}_{\text{direct}}(r) = \frac{1}{n}\operatorname{tr}\bigl(S_r(W)\bigr), \qquad \bar{M}_{\text{total}}(r) = \frac{1}{n}\mathbf{1}_n^\top S_r(W)\mathbf{1}_n, \qquad \bar{M}_{\text{indirect}}(r) = \bar{M}_{\text{total}}(r) - \bar{M}_{\text{direct}}(r).$$

- **Feedback effect:** $\bar{M}_{\text{direct}}(r) - \beta_r$ captures shocks that leave unit $i$, hit neighbors, and bounce back to unit $i$ through $(I_n - \rho W)^{-1} = I_n + \rho W + \rho^2 W^2 + \cdots$.
- **Exact closed form for row-standardized island-free $W$:** $\bar{M}_{\text{total}}(r) = (\beta_r + \theta_r) / (1 - \rho)$. When islands exist or $W$ is not row-standardized, `spatial-core` computes the general two-solve form $\frac{1}{n}\mathbf{1}^\top A^{-1}\mathbf{1}$ and $\frac{1}{n}\mathbf{1}^\top A^{-1}W\mathbf{1}$.
- **SAR common-ratio restriction:** For SAR ($\theta_r = 0$), the ratio $\bar{M}_{\text{indirect}}(r) / \bar{M}_{\text{direct}}(r)$ is forced to be **identical** for every covariate $r$. SDM breaks this restriction: in Section 4.3, `no_broadband_pct` has a **61.0%** spillover share while `housing_burden_pct` has only **11.7%**.
- **Inference:** `compute_impacts` draws $B$ parameter vectors from $\mathcal{N}(\hat{\psi}, \hat{\Sigma}_\psi)$ via Cholesky factorization with stationary-domain rejection sampling ($\rho \in (\omega_{\min}^{-1}, \omega_{\max}^{-1})$), returning percentile CIs, empirical two-sided $p$-values, and normal $z$-statistics. Power-series trace evaluation automatically falls back to exact Sparse LU when $|\rho|\rho_{\text{spec}}(W) \ge 0.92$.

---

## 3. Ten Common Empirical Pitfalls (Referee 2 Checklist)

| # | Pitfall | Symptom / Consequence | How `spatial-rs` Prevents or Diagnoses It |
|---|---|---|---|
| **1** | **Interpreting raw $\hat{\beta}_r$ as marginal effects in SAR/SDM** | Ignores both feedback ($\bar{M}_{\text{direct}} - \beta_r$) and neighbor spillovers ($\bar{M}_{\text{indirect}}$); understates total policy impact by 40–65% when $\rho \approx 0.4$–$0.5$. | Always run `compute_impacts(&fit, &w, &imp_cfg)` and report Direct, Feedback, Indirect, and Total multipliers with 95% CIs. |
| **2** | **Imposing SAR when the true DGP is SDM** | Omitted $WX^*\theta$ loads into $\hat{\rho}$: in Table 1 Panel B ($n=400$), misspecified SAR $\hat{\rho}$ bias is **+0.1926** with **0.0%** CI coverage! Forces identical spillover shares across all covariates. | Estimate SDM first and check `sdm_vs_sar_lr_test` and `wald_durbin_test` before simplifying to SAR. |
| **3** | **Lagging the intercept column in SDM** | Since $W\mathbf{1}_n = \mathbf{1}_n$ on row-standardized island-free graphs, including $W\mathbf{1}_n$ in $WX^*$ causes exact multicollinearity and singular Fisher Information. | `DurbinSpec::AllNonConstant` auto-detects and excludes constant columns from $WX^*$. |
| **4** | **Running global Moran's $I$ directly on OLS residuals** | Projection $e = My$ shrinks variance and shifts $\mathbb{E}[I]$ away from $-1/(n-1)$, distorting $z$-scores in small samples or with many regressors. | Use `moran_i_ols_residuals(&y, &x, &w)`, which computes exact Cliff–Ord (1981) projection traces $\tau_1, \tau_2$. |
| **5** | **Choosing SAR vs. SEM from raw $LM_{\text{lag}}$ / $LM_{\text{err}}$ alone** | Raw LM tests lack local robustness: in Table 2 ($n=400$), under pure SAR(0.25), raw $LM_{\text{err}}$ rejects **94.5%** of the time! | Inspect `rlm_lag` and `rlm_error` (Anselin et al. 1996); under SAR(0.25), `RLM_err` drops false rejections to **11.5%**. |
| **6** | **Trusting Gaussian Fisher SEs under skewed/heavy-tailed errors** | For $\chi^2_3$ disturbances (Table 1 Panel D, $n=400$), Expected Fisher covers $\hat{\sigma}^2_{\text{ML}}$ only **69.5%** of the time. | Pass `CovarianceMethod::QmleSandwich` (Lee 2004) in `SpatialMleConfig` whenever residual kurtosis/skewness is non-trivial. |
| **7** | **Using symmetric eigenvalue formulas on asymmetric $k$-NN weights** | $k$-NN matrices are almost never symmetric ($W \neq W^\top$); symmetric eigensolvers produce wrong poles and invalid $\ln\det(I - \rho W)$. | `LogDetMethod::SparseLu` and `PaceBarryGrid` (default) compute exact Gilbert–Peierls Sparse LU for arbitrary asymmetric graphs; `ExactEigen` auto-verifies symmetry. |
| **8** | **Reporting unadjusted LISA / $G_i^*$ cluster maps** | Testing $n = 400$–$3{,}108$ local statistics at unadjusted $\alpha = 0.05$ creates 20–155 false hotspots under a pure spatial null. | Set `MultiplicityAdjustment::BenjaminiHochberg` (FDR) or `Bonferroni` in `LisaConfig` and `GetisOrdConfig`. |
| **9** | **Silent islands and single-$W$ specification fragility** | Disconnected units yield zero rows that break row-standardized total-impact closed forms and change spectral bounds; conclusions may depend on an arbitrary $k$. | `IslandPolicy::Reject` catches accidental islands; when using `ZeroRow`, `compute_impacts` switches automatically to general two-solve totals. Always run a $W$-sensitivity table (Step 6 of Section 4.3). |
| **10** | **Treating geographic boundaries / endogenous $W$ as causal** | MAUP (Modifiable Areal Unit Problem) and endogenous peer-link formation (e.g., trade/migration driven by $y$) bias $\hat{\rho}$ upward even when diagnostics look clean. | Anchor $W$ on predetermined geography (contiguity, Haversine distance, lagged baselines), test alternative cutoffs/aggregation levels, and state causal caveats explicitly. |

---

## 4. Worked Walkthrough & Verified Results (`examples/phd_replication.rs`)

Reproduce every table below bit-for-bit in ~1.4 seconds from the repository root:

```bash
cargo run --release --example phd_replication
```

The example runs with zero external files or crates (`std` + `spatial-core` only), parallelizes $R = 200$ replications per cell via `std::thread::scope` with `threads: Some(1)` inside workers (no nested $T^2$ oversubscription), and emits four `booktabs` + `threeparttable` LaTeX tables. Measured runtime on this host (16 worker threads): **Part I = 0.41s, Part II = 0.63s, Part III = 0.31s, Total = 1.35s**.

### 4.1 Part I — Monte Carlo Finite-Sample Estimation Accuracy & 95% CI Coverage ($R = 200$)

Queen contiguity row-standardized lattices ($n \in \{64, 196, 400\}$) with spatially correlated $x_1 = (I - 0.6W)^{-1}u_1$ (standardized) and i.i.d. $x_2 \sim \mathcal{N}(0, 1)$.

#### Panel A — SAR DGP ($\rho_0 = 0.50, \beta = [1.0, 2.0, -1.5], \sigma = 1.0$)

| $n$ | Estimator / Parameter | Bias | RMSE | Emp. SD | Mean SE | Cov. 95% |
|---:|---|---:|---:|---:|---:|---:|
| 64 | OLS $\hat{\beta}_1$ | +0.4491 | 0.5106 | 0.2435 | 0.1691 | 32.5% |
| 64 | SAR $\hat{\rho}$ | -0.0213 | 0.0920 | 0.0898 | 0.0707 | 88.0% |
| 64 | SAR $\hat{\beta}_1$ | +0.0037 | 0.1385 | 0.1388 | 0.1382 | 95.0% |
| 64 | SAR $\hat{\beta}_2$ | +0.0015 | 0.1303 | 0.1306 | 0.1257 | 94.0% |
| 64 | SAR $\hat{\sigma}^2_{\text{ML}}$ | -0.0564 | 0.1717 | 0.1625 | 0.1674 | 90.0% |
| 64 | SAR Direct($x_1$) | -0.0009 | 0.1292 | 0.1295 | 0.1346 | 96.5% |
| 64 | SAR Total($x_1$) | -0.0633 | 0.6085 | 0.6067 | 0.4956 | 87.0% |
| 196 | OLS $\hat{\beta}_1$ | +0.4932 | 0.5158 | 0.1511 | 0.0980 | 1.0% |
| 196 | SAR $\hat{\rho}$ | -0.0056 | 0.0436 | 0.0434 | 0.0393 | 91.0% |
| 196 | SAR $\hat{\beta}_1$ | -0.0031 | 0.0834 | 0.0836 | 0.0811 | 95.5% |
| 196 | SAR $\hat{\beta}_2$ | +0.0025 | 0.0677 | 0.0679 | 0.0722 | 95.5% |
| 196 | SAR $\hat{\sigma}^2_{\text{ML}}$ | -0.0111 | 0.0941 | 0.0936 | 0.1002 | 96.0% |
| 196 | SAR Direct($x_1$) | -0.0047 | 0.0785 | 0.0785 | 0.0781 | 94.0% |
| 196 | SAR Total($x_1$) | -0.0291 | 0.2906 | 0.2898 | 0.2741 | 91.0% |
| 400 | OLS $\hat{\beta}_1$ | +0.4986 | 0.5118 | 0.1159 | 0.0684 | 0.0% |
| 400 | SAR $\hat{\rho}$ | -0.0034 | 0.0273 | 0.0272 | 0.0274 | 95.5% |
| 400 | SAR $\hat{\beta}_1$ | +0.0022 | 0.0532 | 0.0533 | 0.0569 | 97.0% |
| 400 | SAR $\hat{\beta}_2$ | +0.0043 | 0.0434 | 0.0433 | 0.0500 | 99.0% |
| 400 | SAR $\hat{\sigma}^2_{\text{ML}}$ | -0.0049 | 0.0670 | 0.0670 | 0.0705 | 96.5% |
| 400 | SAR Direct($x_1$) | +0.0012 | 0.0515 | 0.0516 | 0.0547 | 97.0% |
| 400 | SAR Total($x_1$) | -0.0135 | 0.1926 | 0.1926 | 0.1916 | 94.0% |

#### Panel B — SDM DGP ($\rho_0 = 0.45, \beta = [1.0, 1.5, -1.0], \theta = [0.75, -0.50]$) vs. Misspecified SAR

| $n$ | Estimator / Parameter | Bias | RMSE | Emp. SD | Mean SE | Cov. 95% |
|---:|---|---:|---:|---:|---:|---:|
| 64 | SDM $\hat{\rho}$ | -0.1227 | 0.2136 | 0.1753 | 0.1532 | 86.5% |
| 64 | SDM $\hat{\beta}_1$ | +0.0368 | 0.1431 | 0.1386 | 0.1430 | 95.0% |
| 64 | SDM $\hat{\theta}_1$ | +0.3049 | 0.6523 | 0.5781 | 0.4959 | 87.5% |
| 64 | SAR* $\hat{\rho}$ (misspec.) | +0.1734 | 0.1834 | 0.0597 | 0.0722 | 28.5% |
| 64 | SAR* $\hat{\beta}_1$ (misspec.) | +0.0129 | 0.1343 | 0.1340 | 0.1373 | 95.5% |
| 196 | SDM $\hat{\rho}$ | -0.0396 | 0.0956 | 0.0873 | 0.0865 | 94.0% |
| 196 | SDM $\hat{\beta}_1$ | +0.0158 | 0.0791 | 0.0777 | 0.0840 | 97.0% |
| 196 | SDM $\hat{\theta}_1$ | +0.0979 | 0.3149 | 0.3001 | 0.2948 | 93.5% |
| 196 | SAR* $\hat{\rho}$ (misspec.) | +0.1841 | 0.1877 | 0.0370 | 0.0403 | 1.0% |
| 196 | SAR* $\hat{\beta}_1$ (misspec.) | +0.0136 | 0.0772 | 0.0762 | 0.0805 | 96.0% |
| 400 | SDM $\hat{\rho}$ | -0.0204 | 0.0668 | 0.0637 | 0.0607 | 94.0% |
| 400 | SDM $\hat{\beta}_1$ | +0.0039 | 0.0599 | 0.0600 | 0.0591 | 94.5% |
| 400 | SDM $\hat{\theta}_1$ | +0.0700 | 0.2317 | 0.2214 | 0.2089 | 93.5% |
| 400 | SAR* $\hat{\rho}$ (misspec.) | +0.1926 | 0.1942 | 0.0246 | 0.0281 | 0.0% |
| 400 | SAR* $\hat{\beta}_1$ (misspec.) | +0.0040 | 0.0576 | 0.0576 | 0.0566 | 96.0% |

#### Panel C — SEM DGP ($\lambda_0 = 0.50, \beta = [1.0, 2.0, -1.5], \sigma = 1.0$)

| $n$ | Estimator / Parameter | Bias | RMSE | Emp. SD | Mean SE | Cov. 95% |
|---:|---|---:|---:|---:|---:|---:|
| 64 | SEM $\hat{\lambda}$ | -0.0998 | 0.2145 | 0.1904 | 0.1665 | 90.0% |
| 64 | SEM $\hat{\beta}_1$ | +0.0014 | 0.1434 | 0.1437 | 0.1320 | 93.5% |
| 64 | OLS $\hat{\beta}_1$ | -0.0158 | 0.1657 | 0.1654 | 0.1337 | 90.0% |
| 196 | SEM $\hat{\lambda}$ | -0.0280 | 0.1034 | 0.0998 | 0.0956 | 93.5% |
| 196 | SEM $\hat{\beta}_1$ | +0.0020 | 0.0817 | 0.0818 | 0.0786 | 92.0% |
| 196 | OLS $\hat{\beta}_1$ | +0.0072 | 0.0929 | 0.0929 | 0.0769 | 90.5% |
| 400 | SEM $\hat{\lambda}$ | -0.0114 | 0.0714 | 0.0707 | 0.0677 | 91.0% |
| 400 | SEM $\hat{\beta}_1$ | -0.0076 | 0.0561 | 0.0557 | 0.0556 | 94.5% |
| 400 | OLS $\hat{\beta}_1$ | -0.0072 | 0.0654 | 0.0651 | 0.0541 | 87.0% |

#### Panel D — Non-Gaussian $\chi^2_3$ SAR DGP ($\rho_0 = 0.50$, skewness $\sqrt{8/3} \approx 1.63$, excess kurtosis $4.0$)

| $n$ | Parameter (SE Mode) | Bias | RMSE | Emp. SD | Mean SE | Cov. 95% |
|---:|---|---:|---:|---:|---:|---:|
| 196 | $\hat{\rho}$ (Fisher) | -0.0048 | 0.0388 | 0.0386 | 0.0394 | 96.0% |
| 196 | $\hat{\rho}$ (QMLE) | -0.0048 | 0.0388 | 0.0386 | 0.0394 | 95.5% |
| 196 | $\hat{\beta}_1$ (Fisher) | +0.0104 | 0.0778 | 0.0773 | 0.0805 | 95.0% |
| 196 | $\hat{\beta}_1$ (QMLE) | +0.0104 | 0.0778 | 0.0773 | 0.0805 | 95.0% |
| 196 | $\hat{\sigma}^2_{\text{ML}}$ (Fisher) | -0.0159 | 0.1824 | 0.1822 | 0.0997 | 71.0% |
| 196 | $\hat{\sigma}^2_{\text{ML}}$ (QMLE) | -0.0159 | 0.1824 | 0.1822 | 0.1596 | **84.0%** |
| 400 | $\hat{\rho}$ (Fisher) | -0.0004 | 0.0274 | 0.0275 | 0.0273 | 95.5% |
| 400 | $\hat{\rho}$ (QMLE) | -0.0004 | 0.0274 | 0.0275 | 0.0273 | 95.5% |
| 400 | $\hat{\beta}_1$ (Fisher) | -0.0016 | 0.0578 | 0.0579 | 0.0563 | 93.5% |
| 400 | $\hat{\beta}_1$ (QMLE) | -0.0016 | 0.0578 | 0.0579 | 0.0563 | 93.5% |
| 400 | $\hat{\sigma}^2_{\text{ML}}$ (Fisher) | -0.0206 | 0.1250 | 0.1236 | 0.0694 | 69.5% |
| 400 | $\hat{\sigma}^2_{\text{ML}}$ (QMLE) | -0.0206 | 0.1250 | 0.1236 | 0.1141 | **90.0%** |

### 4.2 Part II — Monte Carlo Finite-Sample Size & Power ($\alpha = 0.05, R = 200$)

| DGP | $n$ | $I_{\text{res}}$ | $\text{LM}_\rho$ | $\text{RLM}_\rho$ | $\text{LM}_\lambda$ | $\text{RLM}_\lambda$ | SARMA | $\text{LR}_{\text{SAR}}$ | $\text{LR}_{\text{SEM}}$ | $\text{LR}_{\text{Dur}}$ | $\text{LR}_{\text{CF}}$ | $W_\theta$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Null | 64 | 3.0% | 2.5% | 5.5% | 2.5% | 3.5% | 2.5% | 3.5% | 5.0% | 9.5% | 9.0% | 11.0% |
| Null | 196 | 6.0% | 3.5% | 3.5% | 6.5% | 5.0% | 3.5% | 3.5% | 6.5% | 6.0% | 4.5% | 6.5% |
| Null | 400 | 6.5% | 3.5% | 3.5% | 6.0% | 5.5% | 4.0% | 4.0% | 6.0% | 8.0% | 5.0% | 8.0% |
| SAR(0.25) | 64 | 27.5% | 49.0% | 43.0% | 18.0% | 4.0% | 44.0% | 48.5% | 19.0% | 8.5% | 36.0% | 11.0% |
| SAR(0.25) | 196 | 76.5% | 96.0% | 85.0% | 69.0% | 7.0% | 94.5% | 95.5% | 70.0% | 5.5% | 74.5% | 5.0% |
| SAR(0.25) | 400 | 95.5% | 100.0% | 98.5% | 94.5% | 11.5% | 100.0% | 100.0% | 95.0% | 5.5% | 94.5% | 5.0% |
| SEM(0.25) | 64 | 25.0% | 8.0% | 6.5% | 15.5% | 14.5% | 16.0% | 8.5% | 16.5% | 12.5% | 5.0% | 15.0% |
| SEM(0.25) | 196 | 62.0% | 22.5% | 6.0% | 56.5% | 43.0% | 45.0% | 21.0% | 54.0% | 29.5% | 5.5% | 34.0% |
| SEM(0.25) | 400 | 81.5% | 33.0% | 8.0% | 77.0% | 63.0% | 67.5% | 30.5% | 76.0% | 49.0% | 4.0% | 49.5% |
| SDM | 64 | 44.5% | 90.0% | 90.5% | 33.0% | 5.0% | 88.5% | 89.0% | 40.5% | 17.5% | 81.0% | 19.5% |
| SDM | 196 | 90.5% | 100.0% | 100.0% | 86.5% | 7.0% | 100.0% | 100.0% | 91.5% | 31.5% | 100.0% | 30.5% |
| SDM | 400 | 99.5% | 100.0% | 100.0% | 98.5% | 8.5% | 100.0% | 100.0% | 99.5% | 44.0% | 100.0% | 43.5% |

**Key diagnostic takeaways:**
- Under **Null**, asymptotic sizes match 5.0% closely at $n=196$–$400$ (`3.5%–6.5%` for Moran, LM, RLM, SARMA, `LR_sar`, `LR_sem`, and `LR_cf`).
- Under **SAR(0.25)**, raw `LM_err` false-rejects **94.5%** of samples at $n=400$, whereas locally robust `RLM_err` suppresses that to **11.5%** while `RLM_lag` maintains **98.5%** power.
- Under **SEM(0.25)**, raw `LM_lag` false-rejects **33.0%** at $n=400$ vs. `RLM_lag` at **8.0%**; meanwhile `LR_common_factor` holds exact size (**5.0% / 5.5% / 4.0%**).
- Under **SDM**, `LR_sdm_vs_sar` and `Wald_theta` grow monotonically (`17.5% → 31.5% → 44.0%` and `19.5% → 30.5% → 43.5%`), while `LR_common_factor` reaches **100.0%** power by $n = 196$.

### 4.3 Part III — Worked Synthetic County Policy Study (`n = 400`, $k = 6$ Haversine k-NN)

> **Data note:** Synthetic benchmark calibrated to contiguous U.S. county geometry ($\text{lat} \in [29^\circ, 47^\circ]$, $\text{lon} \in [-122^\circ, -71^\circ]$) and CDC PLACES + ACS 5-Year variable scales (not real Census microdata). True SDM DGP: $\rho_0 = 0.42$, $\beta = [6.0, 0.65, 0.35, 0.48, -0.80]$, $\theta = [0.22, -0.10, 0.30, 0.15]$, $\sigma = 2.0$.

1. **CSR Weights (`SpatialWeights::knn`):** $n = 400$, $\mathrm{nnz} = 2{,}400$, $S_0 = 400.00$, $S_1 = 118.6667$, $S_2 = 1{,}646.2222$, `symmetric = false`. Real eigenvalues $[\omega_{\min}, \omega_{\max}] = [-0.4473, 1.0000] \implies$ valid domain $(-2.2354, 1.0000)$.
2. **Global & Local ESDA ($M = 9{,}999$ permutations):**
   - Moran's $I = 0.6202$ ($z_{\text{rand}} = 23.07$, $p_{\text{perm}} = 0.0002$); Geary's $C = 0.3839$ ($z_{\text{rand}} = -21.00$, $p_{\text{perm}} = 0.0002$).
   - LISA (`PopulationN`, `Conditional`, BH-FDR $\alpha = 0.05$): `HH = 38, LH = 0, LL = 31, HL = 1, NS = 330`; exact identity $|\frac{1}{S_0}\sum I_i - I| = 2.22 \times 10^{-16}$.
   - Getis–Ord $G_i^*$ (`BinarySelfInclude`, `ConditionalFixSelf`, BH-FDR $\alpha = 0.05$): `hotspots = 38, coldspots = 32`.
3. **OLS Diagnostics:** Cliff–Ord residual Moran's $I = 0.4314$ ($z = 16.29$, $p = 1.164 \times 10^{-59}$).
   - $LM_{\text{err}} = 250.880$ ($p = 1.669 \times 10^{-56}$), $RLM_{\text{err}} = 35.655$ ($p = 2.356 \times 10^{-9}$).
   - $LM_{\text{lag}} = 481.743$ ($p = 8.922 \times 10^{-107}$), $RLM_{\text{lag}} = 266.518$ ($p = 6.515 \times 10^{-60}$).
   - $LM_{\text{sarma}} = 517.398$ ($p = 4.451 \times 10^{-113}$); algebraic identity error `0.00e0`.
4. **Model Selection & Residual Check:** SDM recovers $\hat{\rho} = 0.4251$ ($\text{SE} = 0.0480$), $\hat{\sigma}^2_{\text{ML}} = 3.9941$, $\ell = -850.29$ (`AIC = 1722.57`, `BIC = 1766.48`), decisively rejecting SAR ($\text{LR} = 44.359, \text{df}=4, p = 5.405 \times 10^{-9}$; $\text{Wald} = 44.006, p = 6.397 \times 10^{-9}$) and SEM ($\text{LR}_{\text{CF}} = 209.900, \text{df}=4, p = 2.792 \times 10^{-44}$). Residual Moran's $I$ drops from `0.4314` (OLS) to `-0.0482` ($p = 0.0901$, SAR), `0.0072` ($p = 0.7192$, SEM), and `-0.0090` ($p = 0.8103$, SDM).
5. **LeSage–Pace (2009) Impacts ($B = 2{,}000$ exact draws, max $|D + I - T| = 0.00\text{e}0$):**

| Covariate (SDM) | OLS $\hat{\beta}$ | SDM $\hat{\beta}$ | Direct | Feedback | Indirect | Total | Spill. % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_hs_diploma_pct` | 0.7493 | 0.6053 | 0.6385 | +0.0332 | 0.7213 | 1.3597 | 53.0% |
| `housing_burden_pct` | 0.3959 | 0.3518 | 0.3539 | +0.0022 | 0.0469 | 0.4008 | 11.7% |
| `no_broadband_pct` | 0.7263 | 0.4997 | 0.5384 | +0.0387 | 0.8411 | 1.3795 | 61.0% |
| `log_pop` | -1.0197 | -0.6201 | -0.6379 | -0.0178 | -0.3873 | -1.0253 | 37.8% |

*(Baseline SAR for `no_broadband_pct`: Direct `0.5557`, Indirect `0.6848`, Total `1.2405`, Spillover `55.2%`.)*

6. **Spatial Weights Sensitivity (`no_broadband_pct`, SDM):**

| Weight Matrix | `nnz` | Avg. Deg. | Islands | $\hat{\rho}$ | SE | Log-Lik | Direct | Indirect | Total | Spill. % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $k$-NN ($k = 6$, baseline) | 2,400 | 6.00 | 0 | 0.4251 | 0.0480 | -850.29 | 0.5384 | 0.8411 | 1.3795 | 61.0% |
| $k$-NN ($k = 10$, Haversine) | 4,000 | 10.00 | 0 | 0.4410 | 0.0633 | -925.77 | 0.5524 | 0.9888 | 1.5412 | 64.2% |
| IDW $d^{-2}$ (450 km cap) | 14,700 | 36.75 | 0 | 0.6420 | 0.0391 | -943.54 | 0.6113 | 0.8735 | 1.4848 | 58.8% |

### 4.4 Diagnostic Struct & Field Reference

| Struct | Key Fields | Interpretation |
|---|---|---|
| `MoranResult` | `statistic`, `expected`, `z_normality`, `z_randomization`, `p_randomization`, `kurtosis_b2`, `permutation` | Global clustering (`> expected` positive); prefer `p_permutation` / `z_randomization` when non-normal. |
| `OlsResidualMoranResult` | `statistic`, `expected`, `variance`, `z_score`, `p_value` | Exact Cliff–Ord (1981) test on OLS residuals $e = My$. |
| `LocalMoranResult` | `local_i`, `spatial_lag`, `z_score`, `p_adjusted`, `quadrants`, `global_i_check` | Per-unit cluster/outlier map; under `PopulationN`, `global_i_check` equals Global Moran's $I$. |
| `GetisOrdResult` | `star`, `statistics`, `p_analytical`, `p_permutation_two_sided`, `p_adjusted`, `is_significant` | Positive significant `statistics[i]` = hotspot; negative = coldspot. |
| `AnselinLmDiagnostics` | `lm_error`, `lm_lag`, `rlm_error`, `rlm_lag`, `lm_sarma` | Exact identity: `lm_error + rlm_lag == lm_lag + rlm_error == lm_sarma`. |
| `SpatialMleResult` | `spatial_param`, `spatial_param_se`, `betas`, `thetas`, `sigma2_ml`, `log_lik`, `aic`, `bic`, `lr_vs_ols`, `wald_spatial`, `covariance`, `residuals`, `fitted` | Covariance ordered as `[beta..., (theta...), spatial_param, sigma2]`. |
| `ImpactsResult` | `draws_accepted`, `draws_rejected`, `conf_level`, `variables` (`direct`, `indirect`, `total`) | Each component carries `point`, `mc_mean`, `mc_std_error`, `z_stat`, `p_value_normal`, `p_value_empirical`, `ci_lower`, `ci_upper`. |

---

## 5. Migrating Existing Stata, R, and Python Code to `spatial-rs`

Build the single zero-dependency CLI binary once:

```bash
cargo build --release   # outputs target/release/spatial
```

All three language wrappers marshal CSV/JSON automatically and require **zero external package installs** (no CRAN `spdep`/`spatialreg`, no SSC packages, no PySAL/SciPy).

### 5.1 Stata (`spmatrix` / `spregress, ml` / `estat impact` $\to$ `wrappers/stata/spatial.ado`)

**Before (native StataNow `spregress`):**
```stata
spmatrix create idistance W if !missing(lat, lon), norm(row)
regress y x1 x2 x3
estat moran, errorlag(W)
spregress y x1 x2 x3, ml dvarlag(W) ivarlag(W: x1 x2 x3)
estat impact
```

**After (`spatial-rs` via `wrappers/stata/spatial.ado`):**
```stata
adopath + "/path/to/spatial-rs/wrappers/stata"
spatial y x1 x2 x3, model(sdm) coords(lat lon) k(6) metric(haversine) ///
    style(row) cov(fisher) permutations(9999) impactsdraws(1000) seed(42)

* Posted e() matrices & scalars match standard Stata post-estimation idioms:
display "rho = " e(rho) " (SE = " e(rho_se) "), LL = " e(ll)
display "Moran I = " e(moran_i) " (p_perm = " e(moran_p_perm) ")"
display "LM_err = " e(lm_error) " (p = " e(lm_error_p) ")"
matrix list e(table)
matrix list e(impacts)
matrix list e(lm)
```

Options: `model(sar|sem|sdm|all|autocorr)`, `weights(path)`, `grid(RxC)`, `contiguity(queen|rook)`, `logdet(auto|pace-barry|sparse-lu|eigen|mc)`, `cov(fisher|hutchinson|fdhess|qmle)`, `threads(#)`.

### 5.2 R (`spdep` / `spatialreg` $\to$ `wrappers/r/spatial.R`)

**Before (`spdep` + `spatialreg`):**
```r
library(spdep); library(spatialreg)
nb <- knn2nb(knearneigh(as.matrix(df[, c("lon", "lat")]), k = 6, longlat = TRUE))
lw <- nb2listw(nb, style = "W")
lm.morantest(lm(y ~ x1 + x2 + x3, data = df), lw)
lm.LMtests(lm(y ~ x1 + x2 + x3, data = df), lw, test = "all")
fit <- lagsarlm(y ~ x1 + x2 + x3, data = df, listw = lw, Durbin = TRUE)
imp <- impacts(fit, listw = lw, R = 1000)
```

**After (`spatial-rs` via `wrappers/r/spatial.R`):**
```r
source("wrappers/r/spatial.R")
fit <- spatial_estimate(
  df, y ~ x1 + x2 + x3,
  coords = c("lat", "lon"), k = 6L, metric = "haversine",
  style = "row", model = "all", cov = "fisher",
  permutations = 9999L, impacts_draws = 1000L, seed = 42L
)
print(fit)
fit$coefficients
fit$impacts
# Targeted wrappers: spatial_sar(...), spatial_sem(...), spatial_sdm(...),
#                    spatial_autocorr(...), spatial_impacts(...)
```

*(Note coordinate order: `spatial-rs` Haversine expects `c("lat", "lon")`, whereas `spdep::knearneigh(..., longlat = TRUE)` expects `(lon, lat)`.)*

### 5.3 Python (`libpysal` / `esda` / `spreg` $\to$ `wrappers/python/spatial_py.py`)

**Before (PySAL):**
```python
from libpysal.weights import KNN
from esda.moran import Moran
from spreg import ML_Lag, ML_Error

w = KNN.from_dataframe(gdf, k=6)
w.transform = "r"
mi = Moran(y, w, permutations=9999)
fit = ML_Lag(y[:, None], X, w=w)
```

**After (`spatial-rs` via `wrappers/python/spatial_py.py`):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import spatial_py

res = spatial_py.estimate(
    y, X,
    coords=coords,  # (lat, lon) for metric="haversine"
    x_names=["no_hs", "housing_burden", "no_broadband", "log_pop"],
    k=6, metric="haversine", style="row", model="sdm",
    cov="fisher", permutations=9999, impacts_draws=1000, seed=42,
)
print(res.sdm.spatial_param, res.sdm.spatial_param_se, res.sdm.log_lik)
print(res.impacts_sdm.direct, res.impacts_sdm.indirect, res.impacts_sdm.total)
# Targeted helpers: spatial_py.fit_sar, fit_sem, fit_sdm, autocorr, weights, impacts
```

### 5.4 Direct CLI & Native Rust Library Equivalents

```bash
# Full pipeline on CSV (weights, ESDA, OLS+LM, SAR/SEM/SDM MLE, LeSage-Pace impacts)
./target/release/spatial estimate \
  --input data.csv --output results.json \
  --y pov150 --x no_hs,housing_burden,no_broadband,log_pop \
  --coords lat,lon --k 6 --metric haversine --model all \
  --cov fisher --permutations 9999 --impacts-draws 1000

# Self-contained synthetic 20x20 Queen demo
./target/release/spatial demo
```

```rust
use spatial_core::{
    compute_impacts, fit_sdm_mle, CovarianceMethod, DistanceMetric,
    ImpactTraceMethod, ImpactsConfig, SpatialMleConfig, SpatialWeights, WeightStyle,
};

let w = SpatialWeights::knn(&coords, 6, DistanceMetric::HaversineKm, WeightStyle::Row)?;
let mle_cfg = SpatialMleConfig {
    covariance: CovarianceMethod::QmleSandwich, // or ExpectedFisherExact
    ..SpatialMleConfig::default()
};
let sdm = fit_sdm_mle(&y, &x, &w, Some(&x_names), &mle_cfg)?;
let imp = compute_impacts(&sdm, &w, &ImpactsConfig {
    draws: 2_000,
    trace_method: ImpactTraceMethod::Exact,
    ..ImpactsConfig::default()
})?;
```

### 5.5 Verified Parity & Speedup Summary

Measured on `benchmarks/data/scale.csv` ($n = 3{,}108$ U.S.-county scale, $k = 6$ Haversine k-NN, $\mathrm{nnz} = 18{,}648$, $M = 9{,}999$ permutations, SAR/SEM/SDM MLE, $B = 1{,}000$ SDM impact draws; `benchmarks/results.json`, `2026-12-29T10:48:45Z`) and cross-engine parity (`docs/AUDIT_REPORT.md`):

- **Same-host end-to-end speedups (`scale.csv`, median of 3 warm runs):**
  - `ms5` (Apple M5 Max, 18 threads): Rust `1,602.14 ms` vs. Python/SciPy `4,459.57 ms` (**2.78× faster**; standalone `compare_parity.py` peak RSS `85.30 MiB` vs. `411.92 MiB`, **4.83× lower memory**).
  - `m5` (Apple M5, 10 threads): Rust `2,106.20 ms` vs. R `4.6.2` `8,204.00 ms` (**3.90× faster**).
  - `mm4` (Apple M4 Mac Mini, 10 threads): Rust `2,960.36 ms` vs. StataNow `19.5 SE` Mata `42,272.00 ms` (capped 1 of 3, **14.28× faster**).
- **Cross-engine numerical parity (`benchmarks/compare_parity.py`):**
  - Autocorrelation (tol `1e-10`): worst diff `1.82e-12` (empirical CDC PLACES `real_cdc_places.csv`), `2.27e-13` (`parity.csv` $k=6$ Haversine), `1.42e-14` (`parity.csv` Queen), `2.22e-16` (`scale.csv`).
  - Spatial MLE (tol `1e-7`): worst diff `5.90e-08` vs. Python/SciPy (`real_cdc_places.csv`), `9.57e-09` vs. StataNow Mata (`scale.csv`), `5.01e-08` vs. Stata built-in `regress` / `spregress, ml` / `estat impact` (`parity.csv`).

---

## 6. Academic References

- **Anselin, L. (1988).** *Spatial Econometrics: Methods and Models*. Kluwer Academic Publishers.
- **Anselin, L. (1995).** Local Indicators of Spatial Association—LISA. *Geographical Analysis*, 27(2), 93–115.
- **Anselin, L., Bera, A. K., Florax, R., & Yoon, M. J. (1996).** Simple diagnostic tests for spatial dependence. *Regional Science and Urban Economics*, 26(1), 77–104.
- **Barry, R. P., & Pace, R. K. (1999).** Monte Carlo estimates of the log determinant of large sparse matrices. *Linear Algebra and its Applications*, 289(1–3), 41–54.
- **Benjamini, Y., & Hochberg, Y. (1995).** Controlling the false discovery rate. *JRSS: Series B*, 57(1), 289–300.
- **Bramoullé, Y., Djebbari, H., & Fortin, B. (2009).** Identification of peer effects through social networks. *Journal of Econometrics*, 150(1), 41–55.
- **Cliff, A. D., & Ord, J. K. (1981).** *Spatial Processes: Models & Applications*. Pion.
- **Elhorst, J. P. (2010).** Applied spatial econometrics: Raising the bar. *Spatial Economic Analysis*, 5(1), 9–28.
- **Geary, R. C. (1954).** The contiguity ratio and statistical mapping. *The Incorporated Statistician*, 5(3), 115–146.
- **Getis, A., & Ord, J. K. (1992).** The analysis of spatial association by use of distance statistics. *Geographical Analysis*, 24(3), 189–206.
- **Gilbert, J. R., & Peierls, T. (1988).** Sparse partial pivoting in time proportional to arithmetic operations. *SIAM J. Sci. Stat. Comput.*, 9(5), 862–874.
- **Lee, L.-F. (2004).** Asymptotic distributions of quasi-maximum likelihood estimators for spatial autoregressive models. *Econometrica*, 72(6), 1899–1925.
- **Lee, L.-F. (2007).** Identification and estimation of econometric models with group interactions, contextual factors and fixed effects. *Journal of Econometrics*, 140(2), 333–374.
- **LeSage, J., & Pace, R. K. (2009).** *Introduction to Spatial Econometrics*. CRC Press / Chapman & Hall.
- **Manski, C. F. (1993).** Identification of endogenous social effects: The reflection problem. *Review of Economic Studies*, 60(3), 531–542.
- **Ord, J. K. (1975).** Estimation methods for models of spatial interaction. *JASA*, 70(349), 120–126.
- **Ord, J. K., & Getis, A. (1995).** Local spatial autocorrelation statistics. *Geographical Analysis*, 27(4), 286–306.
- **Pace, R. K., & Barry, R. (1997).** Quick computation of spatial autoregressive estimators. *Geographical Analysis*, 29(3), 232–247.
- **Phipson, B., & Smyth, G. K. (2010).** Permutation P-values should never be zero. *Stat. Appl. Genet. Mol. Biol.*, 9(1), Article 39.
- **Sokal, R. R., Oden, N. L., & Thomson, B. A. (1998).** Local spatial autocorrelation in a biological model. *Geographical Analysis*, 30(4), 331–354.
- **Tiefelsdorf, M., Griffith, D. A., & Boots, B. (1999).** A variance-stabilizing coding scheme for spatial link matrices. *Environment and Planning A*, 31(1), 165–180.
