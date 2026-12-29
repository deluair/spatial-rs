# Adversarial Numerical, Econometric & Fairness Audit Report — `spatial-rs`

**Audit Stage:** Stage 7 (Adversarial PhD Reviewer 2 Audit)  
**Date:** 2026-12-29  
**Scope:** Full line-by-line inspection of `docs/MATH_SPEC.md`, `crates/spatial-core/src/*.rs`, `crates/spatial-cli/src/main.rs`, `crates/spatial-core/tests/*.rs`, `crates/spatial-cli/tests/*.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, `benchmarks/compare_parity.py`, `benchmarks/generate_data.py`, and `scripts/verify.sh`.

---

## 1. Executive Summary

All four audit pillars (**Mathematical & Statistical Rigor**, **Numerical Stability**, **Zero-Dependency & Safety**, and **Benchmark Fairness**) pass after resolving **1 build-blocking test suite failure**, **1 unit test floating-point assumption bug**, and **6 numerical/concurrency edge-case defects** in `spatial-core`.

- **Local Verification (`bash scripts/verify.sh`)**: **PASS** (`0` `.github/workflows` files, `cargo fmt --check` clean, `cargo clippy --workspace --all-targets -- -D warnings` clean, **66 / 66** release tests passing across `spatial-core` and `spatial-cli`).
- **Cross-Engine Numerical Parity (`benchmarks/compare_parity.py`)**: **PASS** across every dataset and oracle (Python/SciPy, StataNow 19.5 SE Mata, and Stata built-in `regress` / `spregress, ml` / `estat impact`):
  - Autocorrelation parity target ($\le 10^{-10}$): worst observed error $1.82 \times 10^{-12}$ (empirical CDC PLACES), $2.27 \times 10^{-13}$ (`parity.csv` $k=6$ Haversine), $1.42 \times 10^{-14}$ (`parity.csv` $20 \times 20$ Queen), $2.22 \times 10^{-16}$ (`scale.csv` $n=3{,}108$).
  - Spatial MLE parity target ($\le 10^{-7}$): worst observed error $5.61 \times 10^{-8}$ vs. Python/SciPy, $9.57 \times 10^{-9}$ vs. StataNow Mata, and $5.01 \times 10^{-8}$ vs. Stata built-in `spregress, ml` + `estat impact`.

---

## 2. Mathematical & Statistical Rigor Audit

Every equation, sign, transpose, degrees-of-freedom divisor, log-likelihood constant, and covariance block was independently re-derived and verified against primary references (Anselin 1988; Cliff & Ord 1981; Ord & Getis 1995; Anselin 1995; Sokal, Oden & Thomson 1998; Pace & Barry 1997; Lee 2004; LeSage & Pace 2009):

| Component | Verified Contract | Status |
|---|---|---|
| **Cliff-Ord Invariants (`weights.rs`)** | $S_0 = \sum w_{ij}$, $S_1 = \frac{1}{2}\sum (w_{ij} + w_{ji})^2 = \operatorname{tr}(W^\top W + W^2)$, $S_2 = \sum_i (w_{i\cdot} + w_{\cdot i})^2$ with Neumaier compensation. | PASS |
| **Global Moran's $I$ & Geary's $C$ (`autocorr.rs`)** | Exact centered quadratic forms; exact Cliff-Ord normality & randomization variances ($n \ge 4$, population kurtosis $b_2 = m_4 / m_2^2$); Phipson-Smyth (2010) $(c+1)/(M+1)$ pseudo-$p$-values. | PASS |
| **LISA (`autocorr.rs`)** | Population ($m_2 = \sum z^2 / n$, exact proportionality $\sum I_i / S_0 = I$) and Sample ($s^2 = \sum z^2 / (n-1)$) scalings; Sokal et al. (1998) conditional moments and Anselin (1995, eqs. 14–15) unconditional moments verified by exhaustive permutation enumeration. | PASS (after Fix #2) |
| **Getis-Ord $G_i$ / $G_i^*$ (`autocorr.rs`)** | Ord & Getis (1995, eqs. 2 & 6) centered shift-invariant and row-scale-invariant numerators; conditional fix-self and unconditional permutation modes. | PASS (after Fix #2) |
| **OLS & Residual Moran's $I$ (`models.rs`, `autocorr.rs`)** | Householder QR without normal equations; $\hat{\sigma}^2_{\text{ML}} = \mathrm{SSE}/n$, $\tilde{\sigma}^2 = \mathrm{SSE}/(n-k)$, White HC1 scaling $n/(n-k)$; exact Cliff-Ord (1981) projection traces $\tau_1 = -\operatorname{tr}(Q_1^\top V Q_1)$ and $\tau_2 = \frac{1}{2}S_1 - 2\|VQ_1\|_F^2 + \|Q_1^\top V Q_1\|_F^2$ with $V = \frac{1}{2}(W+W^\top)$. | PASS |
| **Anselin LM Diagnostics (`models.rs`)** | All 5 statistics ($LM_{\text{err}}, LM_{\text{lag}}, RLM_{\text{err}}, RLM_{\text{lag}}, LM_{\text{sarma}}$) using MLE $\hat{\sigma}^2 = \mathrm{SSE}/n$ and $T = S_1$; exact SARMA algebraic identity $LM_{\text{err}} + RLM_{\text{lag}} = LM_{\text{lag}} + RLM_{\text{err}}$ verified to $10^{-12}$. | PASS |
| **SAR, SEM, SDM MLE (`models.rs`, `logdet.rs`)** | Full Gaussian log-likelihood constant $-\frac{n}{2}(\ln(2\pi) + 1)$; concentrated profile objectives centered at $\psi=0$ for mantissa preservation; exact Gilbert-Peierls Sparse LU with sign-verified determinant; boundary-pole-subtracted Pace-Barry cubic spline + exact LU Brent polish ($\tau_{\text{abs}}=\tau_{\text{rel}}=10^{-11}$) + safeguarded analytical Newton/Envelope-Theorem score polish; AIC/BIC $p_{\text{eff}} = p_{\text{reg}} + 2$; SDM excludes constant columns under `AllNonConstant` to avoid $W\mathbf{1}=\mathbf{1}$ rank deficiency. | PASS |
| **Asymptotic Covariances (`models.rs`)** | Exact Expected Fisher Information $\mathcal{I}_{\text{SAR/SDM}}$ and block-orthogonal $\mathcal{I}_{\text{SEM}}$ using exact $\operatorname{tr}(G), \operatorname{tr}(G^2), \operatorname{tr}(G^\top G)$ via $G = W A^{-1}$ column solves and $A^{-\top} W^\top e_j$ row solves; Lee (2004, *Econometrica*) QMLE sandwich $\mathcal{I}^{-1}(\mathcal{I} + \Omega)\mathcal{I}^{-1}$ re-derived term-by-term for skewness $\mu_3$ and excess kurtosis $\gamma_2$; observed `fdHess` cross-checked against finite differences. | PASS (after Fix #5) |
| **LeSage-Pace Impacts (`impacts.rs`)** | Exact $(1/n)\operatorname{tr}(A^{-1})$ and $(1/n)\operatorname{tr}(A^{-1}W)$ for direct impacts, closed-form $(\beta_r+\theta_r)/(1-\rho)$ for row-standardized island-free $W$ and general two-solve $(1/n)\mathbf{1}^\top A^{-1}\mathbf{1}$, $(1/n)\mathbf{1}^\top A^{-1}W\mathbf{1}$ otherwise; power-series fallback to exact Sparse LU near $|\rho|\rho_{\text{spec}}(W) \ge 0.92$; Cholesky stationary rejection sampling. | PASS (after Fix #6) |

---

## 3. Defects Found and Fixed Directly in Code

### Fix 1 (Critical — Build/Verification Failure): Broken Stage-6 Audit Tests in `crates/spatial-core/tests/integration_tests.rs`
- **Finding:** `cargo check --workspace --all-targets` failed with 9 compile errors in `integration_tests.rs`:
  1. `test_e10_audit_lanczos_invariant_subspace_breakdown_disconnected_large_n` declared an untyped `let rho = -0.75;` and called `.ln()`, causing `E0689`.
  2. `test_e14_audit_impacts_custom_small_boundary_margin` referenced non-existent fields `sar.spectral_bounds` and `sar.cov_matrix` instead of `w.spectral_bounds()` and `sar.covariance` (`E0609`).
  3. `test_e11_audit_knn_euclidean_subnormal_squared_distance_underflow` asserted `w.row(3) == &[2]` for `coords = [[0,0], [1e-200,0], [2e-200,0], [1.0,0]]`, overlooking that `1.0 - 2e-200 == 1.0` bit-for-bit in IEEE-754 `f64` (so deterministic `(dist, idx)` tie-breaking rightly selects index `0`).
- **Fix:** Typed `rho = -0.75_f64`, corrected `test_e14` to use `w.spectral_bounds()` and `sar.covariance`, and updated `test_e11` to verify both mixed-scale underflow tie-breaking (`row(3) == &[0]`) and pure subnormal-scale `ExactFallback` (`coords_tiny` with `[4e-200, 0.0]`, verifying `row(3) == &[2]`).

### Fix 2 (Numerical Stability): 1-ULP Degeneracy Trap in `local_moran` and `getis_ord_g` (`crates/spatial-core/src/autocorr.rs`)
- **Finding:** On a complete equal-weight graph with non-dyadic binary fractions (e.g., $K_7$ with weights $1/6$ for $G_i$ / LISA or $1/7$ for `RowNormalizedWithSelf` $G_i^*$), the denominator expression $(n-1) S_{1i} - W_{i\cdot}^2$ (or $n S_{1i}^* - (W_{i\cdot}^*)^2$) is algebraically zero, yet IEEE-754 rounding yields $+1.11 \times 10^{-16} > 0$. Dividing $\sim 10^{-16}$ numerator rounding noise by $\sqrt{10^{-16}} \sim 10^{-8}$ produced spurious non-zero $G_i / G_i^*$ and analytical LISA $z$-scores and false permutation rejections.
- **Fix:** Added scale-invariant degeneracy thresholds `1e-13 * max(|(n-1) S1_i|, W_i^2, 1e-30)` (and `n * S1_i^*` for $G_i^*$) in both `local_moran` (analytical + permutation paths) and `getis_ord_g` (`star = true` and `star = false`). Added regression test `test_e15_audit_complete_graph_k7_getis_ord_and_lisa_1ulp_degeneracy`.

### Fix 3 (Numerical Stability): Elimination of Subnormal Division Overflow in Francis QR (`crates/spatial-core/src/linalg.rs`)
- **Finding:** In `general_eigenvalues` (`hqr`), the bulge-start calculation computed `p = (r * s - w) / h[(m + 1) * n + m] + h[m * n + (m + 1)]`. A tiny subnormal subdiagonal entry `h[m+1, m]` could overflow `p` to `Inf`, producing `p / scale = NaN`.
- **Fix:** Multiplied `(p, q, r)` through by `h[(m + 1) * n + m]`, which is algebraically invariant for both the Householder reflector and the scale-invariant deflation test while eliminating the division entirely.

### Fix 4 (Numerical Stability): Extreme-Tail Bracket & Boundary Guards in Inverse CDFs (`crates/spatial-core/src/linalg.rs`)
- **Finding:** `chi2_inv_cdf` and `student_t_inv_cdf` expanded `hi *= 2.0` in unbounded `while` loops (risking overflow to `Inf` when `p` is within machine epsilon of `1.0`), and `f_inv_cdf` divided by `1.0 - u` without checking `1.0 - u > 0.0`.
- **Fix:** Added explicit finite/iteration guards (`hi < 1e150`, max 100 doublings) and boundary saturation checks returning clean `SpatialError::ConvergenceFailed` rather than `Inf`/`NaN`.

### Fix 5 (Numerical Stability): Overflow-Safe `VarianceStabilizing` Norm & `ObservedFdHess` Margin Guard (`crates/spatial-core/src/weights.rs`, `crates/spatial-core/src/models.rs`)
- **Finding:**
  1. `SpatialWeights::standardize(WeightStyle::VarianceStabilizing)` computed `kahan_dot(row, row).sqrt()` without `max_abs` scaling, overflowing to `Inf` on weights $> 10^{154}$.
  2. `models.rs` `ObservedFdHess` clamped `lam_margin` / `rho_margin` with `.max(1e-12)`, which could step outside `(rho_min, rho_max)` if an estimate were closer than `1e-12` to an eigenvalue pole; `eval_eigen_logdet_traces` also used an unscaled `1e-10` imaginary-part tolerance.
- **Fix:** Added overflow/underflow-safe `max_abs` scaling in `VarianceStabilizing`, removed the `.max(1e-12)` floor in `ObservedFdHess` (returning `NonInvertibleSpatialMatrix` if non-positive), and scaled the complex-eigenvalue real tolerance by `1e-10 * (1.0 + a.abs())`. Added regression test `test_e16_audit_numerical_stability_varstab_general_eig_and_tail_quantiles`.

### Fix 6 (Concurrency): Prevent Nested $T^2$ Thread Oversubscription in `impacts.rs`
- **Finding:** When `ImpactTraceEvaluator::PowerSeries` fell back to `eval_exact_sparse_lu` for a high-$|\rho|$ draw inside the outer parallel `std::thread::scope` Monte Carlo loop, it spawned another full thread pool per worker thread.
- **Fix:** Passed `inner_threads` explicitly to `eval_scalars`, using `config.threads` for the single MLE point evaluation and `Some(1)` inside parallel draw workers.

### Fix 7 (Code Hygiene): Ruff Lint Cleanup in `benchmarks/generate_data.py`
- Removed two redundant `int(len(...))` casts flagged by `ruff` (`RUF046`).

---

## 4. Zero-Dependency & Safety Audit

| Check | Result |
|---|---|
| `crates/spatial-core/Cargo.toml` `[dependencies]` | **Empty (0 external crates)** |
| `crates/spatial-cli/Cargo.toml` `[dependencies]` | **Only `spatial-core = { path = "../spatial-core" }`** |
| `#![forbid(unsafe_code)]` in `spatial-core` & `spatial-cli` | **Verified active in both crates** |
| `unwrap()` / `expect()` / `panic!()` / `todo!()` / `unimplemented!()` / `unreachable!()` in `crates/spatial-core/src/` | **0 occurrences** |
| `unwrap()` / `expect()` / `panic!()` / `todo!()` / `unimplemented!()` / `unreachable!()` in `crates/spatial-cli/src/` | **0 occurrences** |
| `.github/workflows/` files | **0 files** (100% local CI via `scripts/verify.sh`) |

---

## 5. Benchmark Fairness Audit

Verified across `crates/spatial-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, and `benchmarks/bench_stata.do`:

1. **Identical Datasets & Weights:** All engines read the exact same `benchmarks/data/parity.csv` ($n=400$, $p=6$, $k=6$ tie-free Haversine k-NN + $20 \times 20$ Queen), `benchmarks/data/scale.csv` ($n=3{,}108$, $p=6$, $k=6$ tie-free Haversine k-NN), and `benchmarks/data/real_cdc_places.csv` ($n=2{,}149$ complete U.S. Census tracts from CDC PLACES + ACS 5-Year 2017–2021).
2. **Identical Mathematical Workload on `scale.csv`:** Every engine executes all 11 stages: CSR $k=6$ Haversine weights + Cliff-Ord invariants, Global Moran's $I$ ($9{,}999$ permutations), Global Geary's $C$ ($9{,}999$ permutations), LISA ($9{,}999$ conditional permutations), Getis-Ord $G_i^*$ ($9{,}999$ conditional permutations), OLS + Cliff-Ord residual Moran's $I$ + 5 Anselin LM tests, SAR MLE + exact Expected Fisher Information, SEM MLE + exact Expected Fisher Information, SDM MLE + exact Expected Fisher Information, 3 nested LR/Wald tests, and SDM LeSage-Pace impacts ($B=1{,}000$ draws, $Q=100$, $P=200$ Hutchinson probes).
3. **No Unfair Shortcuts Favoring Rust:**
   - **Optimization tolerance:** All four engines minimize the exact same concentrated profile negative log-likelihood with Brent tolerance `1e-11` (`boundary_margin = 1e-5`). Note that SciPy's `minimize_scalar(method="bounded")` enforces an internal $\sqrt{\epsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$ relative floor, explaining why Rust agrees with StataNow Mata's exact Brent (`zeps = 1e-16`) to $3.37 \times 10^{-9}$ while differing from SciPy by up to $5.61 \times 10^{-8}$ (still well under $10^{-7}$).
   - **Sparse LU work on `scale.csv`:** Rust evaluates 41 Pace-Barry grid knots + exact LU polish (~51 Sparse LU factorizations per model, ~153 total) without sharing the spline across models, whereas Python evaluates ~37 SuperLU factorizations per model (~111 total) and Stata shares one 31-knot spline across all three models.
   - **Local permutations:** Rust draws independent per-unit neighbor subsets ($n \times M$ draws), whereas Python/R/Stata reuse shared permutation batches across units (PySAL coupling trick), making Rust's observed speedups conservative.
   - **Availability note:** `Rscript` and `stata-se` are not installed on this macOS host (`benchmarks/bench_r.R` was audited statically and verified identical in formulation; `benchmarks/stata_results.json` from the Stage 5b StataNow 19.5 SE run was cross-checked live by `compare_parity.py`).

---

## 6. Post-Fix Verification Results

### 6.1 Parity Summary (`benchmarks/compare_parity.py`)

| Benchmark Suite | Oracle | Autocorr Max Abs Diff (Tol $10^{-10}$) | MLE Max Abs Diff (Tol $10^{-7}$) | Status |
|---|---|---:|---:|---|
| `parity.csv` ($n=400$, $k=6$ Haversine) | Python/SciPy | `2.27e-13` (30 checks) | `5.61e-08` (224 checks) | **PASS** |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | Python/SciPy | `1.42e-14` (30 checks) | `7.15e-09` (224 checks) | **PASS** |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | Python/SciPy | `2.22e-16` (2 checks) | `1.82e-08` (10 checks) | **PASS** |
| `real_cdc_places.csv` ($n=2{,}149$ tracts) | Python/SciPy | `1.82e-12` (30 checks) | `5.90e-08` (188 checks) | **PASS** |
| `parity.csv` ($n=400$, $k=6$ Haversine) | StataNow 19.5 SE Mata | `2.27e-13` (30 checks) | `3.37e-09` (224 checks) | **PASS** |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | StataNow 19.5 SE Mata | `3.55e-15` (30 checks) | `7.91e-09` (224 checks) | **PASS** |
| `parity.csv` ($n=400$, built-in `regress`/`spregress, ml`/`estat impact`) | StataNow 19.5 SE Built-in | — | `5.01e-08` (14 checks) | **PASS** |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | StataNow 19.5 SE Mata | `1.11e-16` (2 checks) | `9.57e-09` (10 checks) | **PASS** |

### 6.2 Scale Benchmark Performance (`scale.csv`, $n=3{,}108, k=6, p=6, 9{,}999$ permutations, median of 3 warm runs)

| Engine | Median End-to-End (ms) | Speedup vs. Engine | Peak RSS (MiB) |
|---|---:|---:|---:|
| **`spatial-rs` (pure base Rust, `--release`)** | **1,538.8** (cold: 1,397.7) | **1.00x** | **93.8** |
| Python / NumPy / SciPy (`SuperLU`) | 4,383.9 | **2.85x faster** | 405.4 |
| StataNow 19.5 SE (Mata, capped 1 pass) | 43,172.0 | **28.06x faster** | — |

Per-stage speedups vs. Python/SciPy on `scale.csv`: Moran's $I$ **16.2x**, Geary's $C$ **16.3x**, Getis-Ord $G_i^*$ **9.4x**, LISA **7.4x**, LeSage-Pace Impacts **3.3x**, SAR MLE **2.3x**, SEM MLE **2.1x**, SDM MLE **1.6x**, Weights **1.5x**, Anselin LM **0.92x** (1.20 ms vs. 1.10 ms).
