# spatial-rs

**Spatial Econometrics (SAR, SEM, SDM, Moran's *I*, Geary's *C*, LISA, Getis-Ord *G<sub>i</sub>\**) in Pure Base Rust.**

`spatial-rs` is a zero-dependency Rust library (`spatial-core`) and command-line binary (`spatial-cli`) for spatial autocorrelation testing, exact sparse-LU maximum likelihood estimation, and LeSage–Pace (2009) impact decomposition. It targets U.S. county- and Census-tract cross-sections without dense $O(n^3)$ inversions, external BLAS/LAPACK bindings, or runtime dependencies.

## Why Pure Base Rust Matters

Empirical spatial econometrics faces two recurring computational bottlenecks in scripted research pipelines:

1. **Exact Jacobian evaluation on asymmetric spatial graphs.** Evaluating $\ln\det(I_n - \rho W)$ on $k$-nearest-neighbor weights cannot rely on Ord's (1975) symmetric eigenvalue identity because $k$-NN matrices are asymmetric ($W \neq W^\top$). `spatial-core` implements Gilbert–Peierls (1988) left-looking Sparse LU with partial pivoting and fill-reducing ordering (RCM / Minimum Degree), coupled with Pace & Barry (1997) parallel cubic-spline interpolation with boundary-pole subtraction, exact-LU Brent polishing ($\tau_{\text{abs}} = \tau_{\text{rel}} = 10^{-11}$), and analytical score polish.
2. **Permutation & Monte Carlo throughput with deterministic replication.** Running $9{,}999$ global and local permutations (Moran's *I*, Geary's *C*, LISA, Getis-Ord $G_i^*$) and $1{,}000$ LeSage–Pace (2009) Monte Carlo impact draws is dominated by sparse inner loops and random sampling. Using `std::thread::scope` and per-item deterministic PRNG seeding (`SplitMix64` + `Xoshiro256PlusPlus`), `spatial-core` achieves bit-for-bit identical output across CPU architectures and thread counts (`0.000e+00` max diff across `ms5`, `m5`, `mm4`, and `m4`).

Zero-dependency guarantees:

- `crates/spatial-core/Cargo.toml` has an **empty `[dependencies]` table** (`std` only).
- `crates/spatial-cli/Cargo.toml` depends solely on `spatial-core` (no `clap`, `serde`, or `rand` crates).
- `#![forbid(unsafe_code)]` is enforced in both crates, with **zero `unwrap()`, `expect()`, or `panic!()`** calls in library or CLI code (`Result<T, SpatialError>` throughout).
- Zero BLAS, LAPACK, SuperLU, PySAL, or R ABI drift across replication archives.

---

## Live Measured Benchmarks

All figures in Tables 1, 2, 3, 4, and the `results.json` rows of Table 5 are populated **exclusively** from [`benchmarks/results.json`](benchmarks/results.json), measured at **`2026-12-29T17:20:32Z`**.

**Workload (`benchmarks/data/scale.csv`):** $n = 3{,}108$ spatial units (matching the 3,108 contiguous U.S. counties), $k = 6$ tie-free Haversine nearest neighbors ($\mathrm{nnz} = 18{,}648$, row-standardized), $p = 6$ covariates plus intercept ($k_X = 7$), $M = 9{,}999$ permutations for Moran's *I*, Geary's *C*, LISA, and Getis-Ord $G_i^*$, OLS + Cliff–Ord residual Moran's *I* + 5 Anselin LM tests, SAR/SEM/SDM MLE + exact Expected Fisher Information, 3 nested LR/Wald tests, and $B = 1{,}000$ SDM LeSage–Pace Monte Carlo impact draws ($Q = 100$, $P = 200$ Hutchinson probes). Warm timings report the median of 3 runs unless noted.

### Table 1 — End-to-End Fleet Benchmark (`benchmarks/results.json`, `scale.csv`)

| Entry | Host | Engine / Version | Threads | Median (ms) | Min – Max (ms) | Cold Compute / E2E (ms) | CSV Load (ms) | 1T → NT Scaling | Same-Host Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rust_ms5` | `ms5` (Apple M5 Max, 36 GiB) | Rust `--release` `0.1.0` | 18 | **303.36** | 300.21 – 392.59 | 279.23 / 282.53 | 3.30 | 1,926.27 → 303.36 (**6.35×**) | **1.00×** |
| `python_ms5` | `ms5` (Apple M5 Max, 36 GiB) | Python `3.12.14` / SciPy `SuperLU` | — | 4,165.06 | 4,161.24 – 4,292.32 | — | 1.11 | — | **13.73× slower** |
| `rust_m5` | `m5` | Rust `--release` `0.1.0` | 10 | **459.30** | 453.86 – 460.53 | 450.58 / 455.56 | 4.97 | 1,918.03 → 459.30 (**4.18×**) | **1.00×** |
| `r_m5` | `m5` | R `4.6.2` (`2026-10-29`) | — | 7,377.00 | 7,250.00 – 7,812.00 | — | — | — | **16.06× slower** |
| `rust_mm4` | `mm4` | Rust `--release` `0.1.0` | 10 | **696.56** | 648.33 – 711.09 | 665.57 / 670.31 | 4.74 | 2,336.87 → 696.56 (**3.35×**) | **1.00×** |
| `stata_mm4` | `mm4` | StataNow `19.5 SE` (Mata) | — | 41,491.00† | 41,491.00 (1 of 3) | 41,491.00 / 41,522.00 | 31.00 | — | **59.57× slower** |
| `rust_m4` | `m4` | Rust `--release` `0.1.0` | 10 | **661.88** | 661.42 – 666.68 | 650.76 / 654.86 | 4.10 | 2,380.59 → 661.88 (**3.60×**) | **1.00×** |
| `python_m4` | `m4` | Python `3.12.13` / SciPy `SuperLU` | — | 4,930.52 | 4,922.91 – 5,248.15 | — | 1.46 | — | **7.45× slower** |
| `rust_b1` | `b1` | — | — | *`null` (not populated)* | — | — | — | — | — |

Notes from `benchmarks/results.json`:
- **Memory (`peak_rss_mb`):** `python_ms5` records `393.56 MiB` (`scale.peak_rss_mb`) and `408.09 MiB` process peak RSS; `python_m4` records `373.02 MiB` (`scale.peak_rss_mb`) and `387.27 MiB` process peak RSS. `benchmarks/results.json` does not store `peak_rss_mb` for Rust entries; in a standalone `python3 benchmarks/compare_parity.py` run on `ms5`, Rust `--release` peaked at **59.34 MiB** RSS on `scale.csv` versus **408.59 MiB** Python RSS (**6.89×** lower memory footprint).
- †**StataNow cap:** `stata_mm4` was capped to 1 of 3 iterations on `scale.csv` because a single pass exceeded 22 s (keeping total Stata runtime under 60 s). Same-host speedup on `mm4` is **59.57×** (`41,491.00 / 696.56`); cross-host speedup vs. `rust_ms5` (`303.36 ms`) is **136.77×** (and `r_m5` vs. `rust_ms5` is **24.32×**).
- **$n = 400$ `parity.csv` timings in `results.json`:** `rust_parity` `111.81 ms`; `python_ms5.parity` `177.94 ms` (`parity_queen` `119.78 ms`); `r_m5.parity_ms` `448.00 ms`; `stata_mm4.parity_ms` `1,287.00 ms` (`1,099.00 ms` compute, `228.00 ms` Queen).
- **Missing host entry:** `engines.rust_b1` is `null` in `benchmarks/results.json` (even though `diagnostics.b1_rc = 0`).

### Table 2 — Per-Stage Median Breakdown (`benchmarks/results.json`, `scale.csv`)

| Stage | `ms5` Rust (ms) | `ms5` Python (ms) | `ms5` Speedup | `m4` Rust (ms) | `m4` Python (ms) | `m4` Speedup | `mm4` Rust (ms) | `mm4` Stata (ms) | `mm4` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Weights (`knn`, $k=6$ Haversine) | 1.87 | 2.79 | **1.49×** | 4.77 | 3.36 | 0.70× | 6.30 | 5,886.00 | **934.76×** |
| Global Moran's *I* (9,999 perms) | 12.07 | 187.93 | **15.57×** | 34.21 | 220.93 | **6.46×** | 34.55 | 3,696.00 | **106.97×** |
| Global Geary's *C* (9,999 perms) | 12.51 | 192.96 | **15.43×** | 35.20 | 228.07 | **6.48×** | 36.15 | 4,297.00 | **118.87×** |
| Local Moran LISA (9,999 cond. perms) | 62.40 | 562.88 | **9.02×** | 162.00 | 676.22 | **4.17×** | 156.95 | 1,403.00 | **8.94×** |
| Getis-Ord $G_i^*$ (9,999 cond. perms) | 50.82 | 557.98 | **10.98×** | 138.53 | 674.74 | **4.87×** | 138.16 | 1,354.00 | **9.80×** |
| Anselin LM Diagnostics (5 tests) | 1.18 | 0.95 | 0.81× | 1.52 | 0.90 | 0.59× | 1.30 | 909.00 | **698.87×** |
| SAR MLE + Fisher Info | 51.43 | 825.82 | **16.06×** | 92.84 | 975.69 | **10.51×** | 94.40 | 8,391.00 | **88.88×** |
| SEM MLE + Fisher Info | 54.02 | 838.27 | **15.52×** | 89.23 | 989.81 | **11.09×** | 96.47 | 8,696.00 | **90.14×** |
| SDM MLE + Fisher Info | 44.75 | 883.60 | **19.75×** | 82.65 | 1,048.90 | **12.69×** | 90.30 | 6,376.00 | **70.61×** |
| LeSage–Pace Impacts (1,000 MC draws) | 8.45 | 105.01 | **12.43×** | 20.35 | 122.75 | **6.03×** | 24.70 | 477.00 | **19.32×** |

*Note on `m5`:* `rust_m5` per-stage medians (ms) in `benchmarks/results.json` are `weights 2.89`, `moran 20.70`, `geary 21.21`, `lisa 104.79`, `getis_ord 95.94`, `anselin_lm 1.29`, `sar_mle 67.59`, `sem_mle 67.90`, `sdm_mle 59.97`, `impacts 16.04`. `r_m5` records only aggregate `scale_ms_median` (`7,377.00 ms`), `scale_runs_ms` (`7,812.00 / 7,377.00 / 7,250.00 ms`), and `parity_ms` (`448.00 ms`).

### Table 3 — Real Empirical Validation (`CDC PLACES + ACS 5-Year 2017–2021`)

Validated on `benchmarks/data/real_cdc_places.csv` ($n = 2{,}149$ complete U.S. Census tracts extracted from `$REAL_DATA_DIR/cdc_places_acs_real.csv`, dependent variable `POV150`, $k_X = 7$, $k = 6$ Euclidean nearest neighbors; see [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) and the full two-study replication including NCHS USALEEP tract life expectancy in [docs/EMPIRICAL_RESULTS.md](docs/EMPIRICAL_RESULTS.md)). Estimates in the middle column come from `benchmarks/results.json` (`python_ms5.real_cdc_places`, Python total `660.13 ms`, `408.09 MiB` RSS); Rust timing and parity checks in the right column come from running `python3 benchmarks/compare_parity.py` on `ms5`:

| Metric | Estimate (`benchmarks/results.json`) | Live Rust vs. Python Check (`compare_parity.py`) |
|---|---:|---|
| Global Moran's *I* | `0.403367` ($p_{\text{rand}} = 9.03 \times 10^{-257}$) | Autocorr `max_abs_diff = 1.819e-12` (30 checks, tol `1e-10`) |
| Global Geary's *C* | `0.598897` ($p_{\text{rand}} = 9.78 \times 10^{-199}$) | PASS |
| SAR MLE ($\hat{\rho}$, $\text{SE}$, $\ell$) | $\hat{\rho} = 0.238774$ ($\text{SE} = 0.018617$), $\ell = -7631.2580$ ($\hat{\sigma}^2_{\text{ML}} = 70.5038$) | MLE `max_rel_diff = 6.448e-08` (188 checks, tol `1e-07` rel) |
| SEM MLE ($\hat{\lambda}$, $\text{SE}$, $\ell$) | $\hat{\lambda} = 0.452489$ ($\text{SE} = 0.025316$), $\ell = -7607.7528$ ($\hat{\sigma}^2_{\text{ML}} = 67.1317$) | PASS |
| SDM MLE ($\hat{\rho}$, $\text{SE}$, $\ell$) | $\hat{\rho} = 0.366012$ ($\text{SE} = 0.028186$), $\ell = -7554.3937$ ($\hat{\sigma}^2_{\text{ML}} = 64.7676$) | PASS |
| Runtime (`ms5`) | Python `647.61 ms` (`compare_parity.py`) | Rust **`45.51 ms`** (`20.86 MiB` RSS) — **14.23×** faster |

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, degrees-of-freedom rules, and edge-case contracts live in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

### 1. CSR Spatial Weights Matrix $W$

$W \in \mathbb{R}^{n \times n}$ is stored in Compressed Sparse Row (CSR) format with strictly ascending column indices per row and zero diagonal ($w_{ii} = 0$). Supported constructors include $k$-NN (Euclidean and WGS-84 Haversine with deterministic `(distance, index)` tie-breaking), Queen/Rook lattice and general polygon contiguity, distance bands, and inverse-distance decay ($d^{-\alpha}$), with `Row` (`W`), `Binary` (`B`), `GlobalSum` (`C`), `VarianceStabilizing` (`S`, Tiefelsdorf et al. 1999), and Sinkhorn–Knopp `DoublyStochastic` (`DS`) standardization. Cliff & Ord (1981) invariants:

$$S_0 = \sum_{i,j} w_{ij}, \qquad S_1 = \frac{1}{2}\sum_{i,j}(w_{ij}+w_{ji})^2 = \operatorname{tr}(W^\top W + W^2), \qquad S_2 = \sum_{i=1}^n (w_{i\cdot} + w_{\cdot i})^2.$$

For $A(\rho) = I_n - \rho W$ to stay nonsingular and connected to $I_n$, $\rho \in (\omega_{\min}^{-1}, \omega_{\max}^{-1})$ where $\omega_{\min} < 0 < \omega_{\max}$ are the extreme **real** eigenvalues of $W$ (complex conjugate pairs contribute strictly positive factors $(1-\rho a)^2 + (\rho b)^2 > 0$).

### 2. Global & Local Spatial Autocorrelation

With centered values $z_i = y_i - \bar{y}$ and population kurtosis $b_2 = m_4 / m_2^2$:

$$I = \frac{n}{S_0}\frac{z^\top W z}{z^\top z}, \qquad C = \frac{n-1}{2S_0}\frac{\sum_{i,j} w_{ij}(z_i - z_j)^2}{z^\top z}.$$

- Exact analytical Cliff & Ord (1981) normality and randomization variances ($n \ge 4$).
- Parallel $9{,}999$-permutation inference reporting Phipson & Smyth (2010) pseudo-$p$-values $(c + 1) / (M + 1)$.
- **Local Moran's $I_i$ (LISA, Anselin 1995):** supports population ($m_2 = \sum z^2/n$, satisfying $\sum I_i / S_0 = I$) and sample ($s^2 = \sum z^2/(n-1)$) scaling, Sokal, Oden & Thomson (1998) conditional moments, HH/LL/HL/LH/NS quadrants, and Bonferroni / Benjamini–Hochberg (1995) FDR / Anselin local multiplicity adjustments.
- **Getis–Ord $G_i$ and $G_i^*$ (Getis & Ord 1992; Ord & Getis 1995):** centered shift-invariant and row-scale-invariant numerators with conditional (fix-self) and unconditional permutation inference.

### 3. Sparse Log-Determinant Engine: $\ln\det(I_n - \rho W)$

Four backends share the `LogDetEngine` interface:
1. **`SparseLu`:** Gilbert–Peierls (1988) left-looking Sparse LU with partial pivoting, RCM or Minimum-Degree fill-reducing ordering, determinant sign verification, and Kahan summation of $\sum \ln|u_{jj}|$.
2. **`PaceBarryGrid`:** Parallel evaluation of Pace & Barry (1997) cubic-spline interpolation with boundary-pole subtraction over Chebyshev/uniform knots, followed by bounded Brent (1973) polishing with exact Sparse LU ($\tau_{\text{abs}} = \tau_{\text{rel}} = 10^{-11}$) and analytical score polish.
3. **`ExactEigen`:** Ord (1975) exact eigenvalues via Householder tridiagonalization + implicit symmetric QR for similarity-symmetric contiguity graphs.
4. **`MonteCarloTrace`:** Barry & Pace (1999) Rademacher Hutchinson trace expansion for ultra-large sparse graphs.

### 4. Spatial MLE Models (SAR, SEM, SDM) & Diagnostics

- **SAR (Spatial Lag, Anselin 1988):** $y = \rho W y + X\beta + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$, concentrated via a single Householder QR of $X$:
  $$\ell_c(\rho) = -\frac{n}{2}\bigl(\ln(2\pi) + 1\bigr) - \frac{n}{2}\ln\bigl(\hat{\sigma}^2_{\text{ML}}(\rho)\bigr) + \ln\det(I_n - \rho W), \qquad \hat{\sigma}^2_{\text{ML}}(\rho) = \frac{\mathrm{SSE}(\rho)}{n}.$$
- **SEM (Spatial Error, Anselin 1988):** $y = X\beta + u$, $u = \lambda W u + \varepsilon$, evaluated via filtered QR on $B(\lambda)y = B(\lambda)X\beta + \varepsilon$ with block-orthogonal Expected Fisher Information $\mathcal{I}_{\text{SEM}}$.
- **SDM (Spatial Durbin, LeSage & Pace 2009):** $y = \rho W y + X\beta + W X^*\theta + \varepsilon$, excluding constant columns from $W X^*$ under `DurbinSpec::AllNonConstant` to prevent $W\mathbf{1}_n = \mathbf{1}_n$ rank deficiency. Includes Common Factor LR ($H_0: \theta + \rho\beta^* = 0$ vs. SEM), Durbin LR ($H_0: \theta = 0$ vs. SAR), and Wald $W_\theta$ tests.
- **Covariance & OLS Diagnostics:** Exact Expected Fisher Information (parallel sparse triangular solves for $\operatorname{tr}(G), \operatorname{tr}(G^2), \operatorname{tr}(G^\top G)$ where $G = W A^{-1}$), Hutchinson traces, Lee (2004) QMLE sandwich estimator, observed `fdHess`, Cliff–Ord OLS residual Moran's *I*, and all five Anselin (1988) / Anselin et al. (1996) LM tests ($LM_{\text{err}}, LM_{\text{lag}}, RLM_{\text{err}}, RLM_{\text{lag}}, LM_{\text{sarma}}$).

### 5. LeSage & Pace (2009) Impact Decomposition

For each non-intercept covariate $r$ with $S_r(W) = (I_n - \rho W)^{-1}(\beta_r I_n + \theta_r W)$ ($\theta_r = 0$ for SAR):

$$\bar{M}_{\text{direct}}(r) = \frac{1}{n}\operatorname{tr}\bigl(S_r(W)\bigr), \qquad \bar{M}_{\text{total}}(r) = \frac{1}{n}\mathbf{1}_n^\top S_r(W)\mathbf{1}_n, \qquad \bar{M}_{\text{indirect}}(r) = \bar{M}_{\text{total}}(r) - \bar{M}_{\text{direct}}(r).$$

Total impacts use the exact closed form $(\beta_r + \theta_r)/(1 - \rho)$ on island-free row-standardized $W$, and the general two-solve form otherwise. Uncertainty draws $B$ samples from $\mathcal{N}(\hat{\psi}, \hat{\Sigma}_\psi)$ via Cholesky factorization with stationary-domain rejection sampling and parallel power-series traces (falling back to exact Sparse LU when $|\rho|\rho_{\text{spec}}(W) \ge 0.92$).

### Key Academic References

- **Anselin, L. (1988).** *Spatial Econometrics: Methods and Models*. Kluwer Academic Publishers.
- **Anselin, L. (1995).** Local Indicators of Spatial Association—LISA. *Geographical Analysis*, 27(2), 93–115.
- **Anselin, L., Bera, A. K., Florax, R., & Yoon, M. J. (1996).** Simple diagnostic tests for spatial dependence. *Regional Science and Urban Economics*, 26(1), 77–104.
- **Barry, R. P., & Pace, R. K. (1999).** Monte Carlo estimates of the log determinant of large sparse matrices. *Linear Algebra and its Applications*, 289(1–3), 41–54.
- **Benjamini, Y., & Hochberg, Y. (1995).** Controlling the false discovery rate. *JRSS: Series B*, 57(1), 289–300.
- **Brent, R. P. (1973).** *Algorithms for Minimization without Derivatives*. Prentice-Hall.
- **Cliff, A. D., & Ord, J. K. (1981).** *Spatial Processes: Models & Applications*. Pion.
- **Geary, R. C. (1954).** The contiguity ratio and statistical mapping. *The Incorporated Statistician*, 5(3), 115–146.
- **Getis, A., & Ord, J. K. (1992).** The analysis of spatial association by use of distance statistics. *Geographical Analysis*, 24(3), 189–206.
- **Gilbert, J. R., & Peierls, T. (1988).** Sparse partial pivoting in time proportional to arithmetic operations. *SIAM J. Sci. Stat. Comput.*, 9(5), 862–874.
- **Lee, L.-F. (2004).** Asymptotic distributions of quasi-maximum likelihood estimators for spatial autoregressive models. *Econometrica*, 72(6), 1899–1925.
- **LeSage, J., & Pace, R. K. (2009).** *Introduction to Spatial Econometrics*. CRC Press / Chapman & Hall.
- **Ord, J. K. (1975).** Estimation methods for models of spatial interaction. *JASA*, 70(349), 120–126.
- **Ord, J. K., & Getis, A. (1995).** Local spatial autocorrelation statistics. *Geographical Analysis*, 27(4), 286–306.
- **Pace, R. K., & Barry, R. (1997).** Quick computation of spatial autoregressive estimators. *Geographical Analysis*, 29(3), 232–247.
- **Phipson, B., & Smyth, G. K. (2010).** Permutation P-values should never be zero. *Stat. Appl. Genet. Mol. Biol.*, 9(1), Article 39.
- **Sokal, R. R., Oden, N. L., & Thomson, B. A. (1998).** Local spatial autocorrelation in a biological model. *Geographical Analysis*, 30(4), 331–354.
- **Tiefelsdorf, M., Griffith, D. A., & Boots, B. (1999).** A variance-stabilizing coding scheme for spatial link matrices. *Environment and Planning A*, 31(1), 165–180.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

Compiles `target/release/spatial` using only the Rust standard library (`std`).

### CLI Commands (`estimate`, `parity`, `bench`, `demo`)

```bash
# Self-contained synthetic 20x20 Queen contiguity demonstration
./target/release/spatial demo

# Full spatial diagnostics, SAR/SEM/SDM MLE & LeSage-Pace impacts on CSV data
./target/release/spatial estimate \
  --input benchmarks/data/real_cdc_places.csv \
  --k 6 --metric euclidean \
  --model all \
  --permutations 9999 \
  --impacts-draws 1000 \
  --seed 42 \
  --output real_out.json

# Exact-precision parity suite (n=400, 1e-10 autocorr / 1e-7 MLE)
./target/release/spatial parity \
  --input benchmarks/data/parity.csv \
  --k 6 --metric haversine \
  --output rust_parity.json

# Cold + warm timing benchmarks with per-stage breakdowns
./target/release/spatial bench \
  --input benchmarks/data/scale.csv \
  --k 6 --metric haversine \
  --permutations 9999 \
  --impacts-draws 1000 \
  --runs 3 --seed 42 \
  --output rust_bench.json
```

Additional subcommands: `weights` (build/summarize/export CSR weights as COO CSV), `autocorr` (Moran's *I*, Geary's *C*, LISA, $G_i^*$), `fit` (alias for `estimate`), `impacts` (fit SAR/SDM and decompose impacts), and `info` (JSON build metadata).

### Rust Library API Example

```rust
use spatial_core::{
    compute_impacts, fit_sdm_mle, moran_i, DenseMatrix, DistanceMetric, ImpactsConfig,
    PermutationConfig, SpatialMleConfig, SpatialResult, SpatialWeights, WeightStyle,
};

fn run_spatial(
    coords: &[[f64; 2]], // (lat_deg, lon_deg)
    y: &[f64],
    x: &DenseMatrix,     // column 0 = intercept
    x_names: &[String],
) -> SpatialResult<()> {
    let w = SpatialWeights::knn(coords, 6, DistanceMetric::HaversineKm, WeightStyle::Row)?;

    let moran = moran_i(y, &w, Some(&PermutationConfig::default()))?;
    println!("Moran's I = {:.6} (p_rand = {:.3e})", moran.statistic, moran.p_randomization);

    let sdm = fit_sdm_mle(y, x, &w, Some(x_names), &SpatialMleConfig::default())?;
    println!(
        "SDM rho = {:.6} (SE = {:.6}), logLik = {:.4}",
        sdm.spatial_param, sdm.spatial_param_se, sdm.log_lik
    );

    let impacts = compute_impacts(&sdm, &w, &ImpactsConfig::default())?;
    for v in &impacts.variables {
        println!(
            "{}: direct={:.4}, indirect={:.4}, total={:.4}",
            v.name, v.direct.point, v.indirect.point, v.total.point
        );
    }
    Ok(())
}
```

### Foreign Language Wrappers (Python, R, Stata)

Zero-FFI wrappers invoke the compiled `spatial` CLI over temporary CSV/JSON without adding dependencies:
- **Python (`wrappers/python/spatial_py.py`):** stdlib + `numpy` (`python3 wrappers/python/spatial_py.py --doctest`).
- **R (`wrappers/r/spatial.R`):** base R (`Rscript wrappers/r/spatial.R`).
- **Stata (`wrappers/stata/spatial.ado`):** Stata 16+ `eclass` command with native Mata JSON parsing.

---

## Numerical Parity & Verification

Parity targets are **$\le 10^{-10}$** absolute error for autocorrelation statistics (Moran's *I*, Geary's *C*, analytical moments, LISA, $G_i^*$, Cliff–Ord invariants) and **$\le 10^{-7}$** absolute error for spatial MLE estimates ($\hat{\rho}$, $\hat{\lambda}$, $\hat{\beta}$, $\hat{\theta}$, $\hat{\sigma}^2_{\text{ML}}$, $\ell$, SEs, LM diagnostics, nested tests, and exact point impacts).

### Table 4 — Scale Parity (`scale.csv`, $n=3{,}108$, $k=6$) from `benchmarks/results.json`

Comparing `rust_ms5.key_estimates` against `python_ms5.scale`, `r_m5.scale_key_estimates`, and `stata_mm4.scale_key_estimates`:

| Parameter | Rust (`rust_ms5`) | vs. Python/SciPy | vs. R `4.6.2` | vs. StataNow `19.5 SE` | Target Tol | Status |
|---|---:|---:|---:|---:|---:|---|
| Moran's *I* | `0.43027096505532353` | `2.220e-16` | `7.216e-16` | `5.551e-17` | `1e-10` | PASS |
| Geary's *C* | `0.5734243579396755` | `1.110e-16` | `4.108e-15` | `1.110e-16` | `1e-10` | PASS |
| SAR $\hat{\rho}$ | `0.5623170984908713` | `2.604e-09` | `5.485e-09` | `3.231e-09` | `1e-07` | PASS |
| SAR $\ell$ | `-3685.4862405602585` | `9.095e-13` | `4.547e-13` | `4.547e-13` | `1e-07` | PASS |
| SEM $\hat{\lambda}$ | `0.7738066938223358` | `2.028e-08` | `9.012e-09` | `5.575e-09` | `1e-07` | PASS |
| SEM $\ell$ | `-3969.8745818082157` | `4.547e-13` | `4.093e-12` | `4.547e-13` | `1e-07` | PASS |
| SDM $\hat{\rho}$ | `0.4921575768827003` | `1.685e-08` | `3.789e-09` | `1.231e-09` | `1e-07` | PASS |
| SDM $\ell$ | `-3581.7720788506363` | `0.000e+00` | `1.364e-12` | `4.547e-13` | `1e-07` | PASS |

**Cross-host Rust determinism:** `rust_ms5` vs. `rust_m5`, `rust_mm4`, and `rust_m4` yields `max_abs_diff = 0.000e+00` across all numeric `key_estimates`.

### Table 5 — Full Cross-Engine Parity Suites (`benchmarks/results.json` & `benchmarks/compare_parity.py`)

| Benchmark Suite | Oracle | Source | Autocorr Max Abs Diff (Tol `1e-10`) | MLE Max Abs Diff (Tol `1e-07`) | Status |
|---|---|---|---:|---:|---|
| `parity.csv` ($n=400$, $k=6$ Haversine) | Python / SciPy (`python_ms5.parity`) | `results.json` | `2.274e-13` (30 checks) | `5.611e-08` (224 checks) | PASS |
| `parity.csv` ($n=400$, $k=6$ Haversine) | R `4.6.2` (`r_m5.parity_metrics`) | `results.json` | `4.775e-12` (30 checks) | `5.454e-08` (224 checks) | PASS |
| `parity.csv` ($n=400$, $k=6$ Haversine) | StataNow `19.5 SE` Mata (`stata_mm4.parity_metrics`) | `results.json` | `2.274e-13` (30 checks) | `3.369e-09` (224 checks) | PASS |
| `parity.csv` ($n=400$, built-in `regress`/`spregress, ml`/`estat impact`) | StataNow `19.5 SE` Built-in (`stata_mm4.stata_builtin_checks`) | `results.json` | — | `5.010e-08` (14 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | Python / SciPy (`python_ms5.scale`) | `results.json` | `2.220e-16` (2 checks) | `2.028e-08` (12 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | R `4.6.2` (`r_m5.scale_key_estimates`) | `results.json` | `4.108e-15` (2 checks) | `9.012e-09` (12 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | StataNow `19.5 SE` Mata (`stata_mm4.scale_key_estimates`) | `results.json` | `1.110e-16` (2 checks) | `5.575e-09` (12 checks) | PASS |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | Python / SciPy | `compare_parity.py` | `1.421e-14` (30 checks) | `7.149e-09` (224 checks) | PASS |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | StataNow `19.5 SE` Mata | `compare_parity.py` | `3.553e-15` (30 checks) | `7.910e-09` (224 checks) | PASS |
| `real_cdc_places.csv` ($n=2{,}149$ tracts) | Python / SciPy | `compare_parity.py` | `1.819e-12` (30 checks) | `6.448e-08` rel (188 checks) | PASS |

### Local CI & Reproduction

CI is 100% local (zero `.github/workflows/` files). Run the full ship gate and parity suite:

```bash
# 1. Zero-workflow guard, rustfmt, clippy (-D warnings), and all 66 release tests
bash scripts/verify.sh

# 2. Cross-engine parity verification against Python/SciPy (and R/Stata JSON artifacts if present)
python3 benchmarks/compare_parity.py
```

See [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) for the adversarial numerical, concurrency, and benchmark-fairness audit (including all 7 fixes resolved prior to ship), [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) for federal source provenance, and [docs/EMPIRICAL_RESULTS.md](docs/EMPIRICAL_RESULTS.md) for full real-data tables.

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. where C/BLAS edges ahead:** On `ms5`, Rust beats Python by **19.75×** on SDM MLE, **16.06×** on SAR MLE, **15.57×** on Moran's *I*, **15.43×** on Geary's *C*, **15.52×** on SEM MLE, **12.43×** on LeSage–Pace impacts, **10.98×** on Getis-Ord $G_i^*$, and **9.02×** on LISA (and beats StataNow Mata on `mm4` by **934.76×** on weights, **698.87×** on Anselin LM, **118.87×** on Geary's *C*, and **70.61×–90.14×** on MLE). On the sub-millisecond dense Anselin LM micro-kernel (`1.18 ms` vs. `0.95 ms` on `ms5`; `1.52 ms` vs. `0.90 ms` on `m4`) and `m4` k-NN weights (`4.77 ms` vs. `3.36 ms`), NumPy/SciPy C/BLAS slightly edges out pure-Rust loops.
- **Single-core vs. multi-core scaling:** Thread scaling from 1 thread to all cores cuts `scale.csv` runtime by **6.35×** on `ms5` (1T `1,926.27 ms` → 18T `303.36 ms`), **4.18×** on `m5` (1T `1,918.03 ms` → 10T `459.30 ms`), **3.35×** on `mm4` (1T `2,336.87 ms` → 10T `696.56 ms`), and **3.60×** on `m4` (1T `2,380.59 ms` → 10T `661.88 ms`). Individual Gilbert–Peierls Sparse LU factorizations and sequential Brent polish steps remain single-threaded, while the Pace–Barry spline grid, exact Fisher Information trace columns, permutation tests, and Monte Carlo impact draws parallelize via `std::thread::scope`.
- **Conservative permutation workload:** `spatial-core` draws independent per-unit neighbor subsets ($n \times M$ draws) for LISA and $G_i^*$, whereas Python/R/Stata reuse shared permutation batches across units.
- **Optimization tolerance difference:** SciPy's `minimize_scalar(method="bounded")` enforces an internal $\sqrt{\epsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$ relative floor, explaining the `5.611e-08` gap vs. Python compared with `3.369e-09` vs. StataNow Mata's exact Brent (`zeps = 1e-16`).
- **Large-$n$ & edge-case boundaries:** Sparse LU fill-in grows on dense or non-planar graphs; for very large matrices where LU fill-in dominates, switch to `--logdet mc` (Barry & Pace 1999). Power-series impact traces automatically fall back to exact Sparse LU when $|\rho|\rho_{\text{spec}}(W) \ge 0.92$. Units with zero neighbors (islands) are rejected by default under `IslandPolicy::Reject`; opt into `IslandPolicy::ZeroRow` explicitly for disconnected graphs.

---

## Repository Layout

```text
spatial-rs/
├── Cargo.toml                  # Workspace definition (release opt-level=3, fat LTO)
├── crates/
│   ├── spatial-core/           # Pure base Rust library ([dependencies] empty, #![forbid(unsafe_code)])
│   │   ├── src/                # weights, autocorr, logdet, models, impacts, linalg, optimize, rng, io, error
│   │   └── tests/              # Unit, property, analytical, edge-case & real-data tests
│   └── spatial-cli/            # Zero-dependency CLI binary (`spatial`, depends only on spatial-core)
├── benchmarks/                 # Python/R/Stata oracle scripts, parity checker, results.json (data/*.csv gitignored)
├── docs/                       # MATH_SPEC.md, AUDIT_REPORT.md, DATA_PROVENANCE.md, EMPIRICAL_RESULTS.md
├── wrappers/                   # Zero-dependency Python (`spatial_py.py`), R (`spatial.R`), and Stata (`spatial.ado`) wrappers
└── scripts/verify.sh           # 100% local CI gate (no .github/workflows/)
```

## License

MIT License — see [LICENSE](LICENSE).
