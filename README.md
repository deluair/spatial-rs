# spatial-rs

**Spatial Econometrics (SAR, SEM, SDM, Moran's *I*, Geary's *C*, LISA, Getis-Ord *G<sub>i</sub>\**) in Pure Base Rust.**

`spatial-rs` is a zero-dependency Rust library (`spatial-core`) and command-line tool (`spatial-cli`) for spatial autocorrelation testing, exact sparse-LU maximum likelihood estimation, and LeSage–Pace (2009) impact decomposition. It targets U.S. county- and tract-scale spatial cross-sections without dense $O(n^3)$ matrix inversions, external linear-algebra stacks, or runtime dependencies.

## Why Pure Base Rust Matters

Spatial econometrics hits two distinct computational bottlenecks in standard scripted workflows:

1. **Exact Jacobian evaluation on asymmetric graphs.** Constructing $\ln\det(I_n - \rho W)$ across $k$-nearest-neighbor weights cannot rely on symmetric eigenvalue shortcuts because $k$-NN matrices are generally asymmetric ($W \neq W^\top$). `spatial-core` implements Gilbert–Peierls (1988) left-looking Sparse LU with partial pivoting and fill-reducing ordering (RCM / Minimum Degree), paired with Pace & Barry (1997) parallel cubic-spline interpolation with boundary-pole subtraction, exact-LU Brent polishing ($\tau_{\text{abs}} = \tau_{\text{rel}} = 10^{-11}$), and analytical score polish.
2. **Permutation & simulation throughput.** Running $9{,}999$ global and local permutations (Moran's *I*, Geary's *C*, LISA, Getis-Ord $G_i^*$) plus $1{,}000$ LeSage–Pace (2009) Monte Carlo impact draws is dominated by tight sparse loops and random sampling. Using `std::thread::scope` and deterministic per-item PRNG seeding (`SplitMix64` + `Xoshiro256PlusPlus`), `spatial-rs` parallelizes these workloads with bit-for-bit identical output across hosts and thread counts (`0.000e+00` max diff across `ms5` 18-thread and `m5`/`mm4`/`m4` 10-thread runs).

Zero-dependency guarantees:

- `crates/spatial-core/Cargo.toml` has an **empty `[dependencies]` table** (`std` only).
- `crates/spatial-cli/Cargo.toml` depends solely on `spatial-core` (no `clap`, `serde`, or `rand` crates).
- `#![forbid(unsafe_code)]` is active in both crates, with **zero `unwrap()` / `expect()` / `panic!()`** calls in library or CLI source files.
- Zero BLAS, LAPACK, SuperLU, PySAL, or R ABI drift across machines or replication archives.

---

## Live Measured Benchmarks

All figures in Tables 1 and 2 come exclusively from `benchmarks/results.json`, recorded at **`2026-12-29T10:48:45Z`**.

**Workload (`benchmarks/data/scale.csv`):** $n = 3{,}108$ spatial units (matching the 3,108 contiguous U.S. counties), $k = 6$ tie-free Haversine nearest neighbors ($\mathrm{nnz} = 18{,}648$, row-standardized), $p = 6$ covariates plus intercept ($k_X = 7$), $M = 9{,}999$ permutations for Moran's *I*, Geary's *C*, LISA, and Getis-Ord $G_i^*$, OLS + Cliff–Ord residual Moran's *I* + 5 Anselin LM tests, SAR/SEM/SDM MLE + exact Expected Fisher Information, 3 nested LR/Wald tests, and $B = 1{,}000$ SDM LeSage–Pace Monte Carlo impact draws ($Q = 100$, $P = 200$ Hutchinson probes). Warm timings report the median of 3 runs unless noted.

### Table 1 — Same-Host Fleet End-to-End Benchmark (`benchmarks/results.json`, `scale.csv`)

| Entry | Host & Hardware | Engine / Version | Threads | Median (ms) | Min – Max (ms) | Cold Compute / E2E (ms) | CSV Load (ms) | Peak RSS (MiB) | Same-Host Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rust_ms5` | `ms5` (Apple M5 Max, 36 GB, arm64) | Rust `--release` `0.1.0` | 18 | **1,602.14** | 1,457.81 – 1,670.89 | 1,413.23 / 1,416.37 | 3.14 | —† | **1.00×** |
| `python_ms5` | `ms5` (Apple M5 Max, 36 GB, arm64) | Python `3.12.14` / SciPy `SuperLU` | — | 4,459.57 | 4,289.23 – 4,471.68 | — | 1.22 | 400.70 (415.03 proc) | **2.78× slower** |
| `rust_m5` | `m5` (Apple M5, 24 GB, arm64) | Rust `--release` `0.1.0` | 10 | **2,106.20** | 2,006.49 – 2,241.54 | 2,068.34 / 2,071.70 | 3.35 | — | **1.00×** |
| `r_m5` | `m5` (Apple M5, 24 GB, arm64) | R `4.6.2` (`2026-10-29`) | — | 8,204.00 | 7,646.00 – 9,130.00 | — | — | — | **3.90× slower** |
| `rust_mm4` | `mm4` (Apple M4 Mac Mini, arm64) | Rust `--release` `0.1.0` | 10 | **2,960.36** | 2,576.66 – 3,844.67 | 3,672.22 / 3,688.36 | 16.14 | — | **1.00×** |
| `stata_mm4` | `mm4` (Apple M4 Mac Mini, arm64) | StataNow `19.5 SE` (Mata) | — | 42,272.00‡ | 42,272.00 (1 of 3) | 42,272.00 / 42,310.00 | 38.00 | — | **14.28× slower** |
| `rust_m4` | `m4` (Apple M4 MacBook Air, arm64) | Rust `--release` `0.1.0` | 10 | **2,298.24** | 2,231.94 – 2,523.53 | 2,397.53 / 2,402.70 | 5.16 | — | **1.00×** |
| `python_m4` | `m4` (Apple M4 MacBook Air, arm64) | Python `3.12.13` / SciPy `SuperLU` | — | 4,937.65 | 4,914.38 – 4,954.53 | — | 1.43 | 372.42 (386.50 proc) | **2.15× slower** |
| `rust_b1` | `b1` (Linux x86_64) | — | — | *not populated (`null`)* | — | — | — | — | — |

- †`benchmarks/results.json` does not record `peak_rss_mb` for Rust entries. In a standalone `python3 benchmarks/compare_parity.py` run on `ms5`, Rust `--release` peaked at **85.30 MiB** RSS on `scale.csv` versus **411.92 MiB** Python process RSS (**4.83×** lower memory footprint).
- ‡StataNow 19.5 SE was capped to 1 of 3 iterations on `scale.csv` because a single pass exceeded 22 s (keeping total Stata benchmark runtime under 60 s). Same-host speedup on `mm4` is **14.28×**; cross-host comparison against `rust_ms5` (`1,602.14 ms`) is **26.38×**.
- `r_m5` `parity.csv` ($n=400$) runtime: `505.00 ms` (vs. `rust_parity` on `ms5`: `131.34 ms`); `stata_mm4` `parity.csv` ($n=400$) runtime: `1,557.00 ms` total (`1,296.00 ms` compute, `252.00 ms` Queen).
- Honest disclosure: `engines.rust_b1` is `null` in `benchmarks/results.json` (unpopulated in the `2026-12-29T10:48:45Z` sweep, even though `diagnostics.b1_rc = 0`).

### Table 2 — Per-Stage Median Breakdown (`benchmarks/results.json`, `scale.csv`)

| Stage | `ms5` Rust (ms) | `ms5` Python (ms) | `ms5` Speedup | `m4` Rust (ms) | `m4` Python (ms) | `m4` Speedup | `mm4` Rust (ms) | `mm4` Stata (ms) | `mm4` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Weights (`knn`, $k=6$ Haversine) | 2.10 | 2.97 | **1.41×** | 5.64 | 3.38 | 0.60× | 7.04 | 7,243.00 | **1,028.39×** |
| Global Moran's *I* (9,999 perms) | 14.46 | 195.23 | **13.50×** | 33.15 | 231.72 | **6.99×** | 37.39 | 4,052.00 | **108.36×** |
| Global Geary's *C* (9,999 perms) | 12.84 | 211.26 | **16.45×** | 36.49 | 242.43 | **6.64×** | 38.41 | 4,451.00 | **115.87×** |
| Local Moran LISA (9,999 cond. perms) | 73.11 | 586.34 | **8.02×** | 185.11 | 698.44 | **3.77×** | 267.48 | 1,420.00 | **5.31×** |
| Getis-Ord $G_i^*$ (9,999 cond. perms) | 72.20 | 602.14 | **8.34×** | 150.42 | 690.33 | **4.59×** | 231.06 | 1,361.00 | **5.89×** |
| Anselin LM Diagnostics (5 tests) | 1.32 | 0.96 | 0.73× | 1.33 | 0.96 | 0.72× | 2.72 | 851.00 | **312.64×** |
| SAR MLE + Fisher Info | 370.07 | 865.03 | **2.34×** | 510.40 | 954.32 | **1.87×** | 594.65 | 8,836.00 | **14.86×** |
| SEM MLE + Fisher Info | 437.17 | 882.91 | **2.02×** | 577.49 | 966.54 | **1.67×** | 647.32 | 7,139.00 | **11.03×** |
| SDM MLE + Fisher Info | 548.66 | 948.40 | **1.73×** | 737.55 | 1,017.79 | **1.38×** | 806.54 | 6,460.00 | **8.01×** |
| LeSage–Pace Impacts (1,000 MC draws) | 24.40 | 108.86 | **4.46×** | 59.31 | 119.41 | **2.01×** | 73.39 | 454.00 | **6.19×** |

*Note on `m5`:* `rust_m5` per-stage medians (ms) are `weights 3.26`, `moran 26.03`, `geary 26.01`, `lisa 153.12`, `getis_ord 115.79`, `anselin_lm 1.30`, `sar_mle 527.57`, `sem_mle 527.16`, `sdm_mle 671.94`, `impacts 44.67`. `r_m5` only records aggregate `scale_ms_median` (`8,204.00 ms`) and `scale_runs_ms` (`9,130.00 / 8,204.00 / 7,646.00 ms`) in `benchmarks/results.json`.

### Table 3 — Real Empirical Validation (`CDC PLACES + ACS 5-Year 2017–2021`)

Validated on `benchmarks/data/real_cdc_places.csv` ($n = 2{,}149$ complete U.S. Census tracts across 29 states and 228 counties, dependent variable `POV150`, $k = 6$ Euclidean nearest neighbors; see [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)). Exact estimates come from `benchmarks/results.json` (`python_ms5.real_cdc_places`, Python total `662.61 ms`); Rust parity diffs and runtime come from the standalone `python3 benchmarks/compare_parity.py` check on `ms5`:

| Metric | Estimate | Rust vs. Python Check |
|---|---:|---|
| Global Moran's *I* | `0.403367` ($p_{\text{rand}} = 9.03 \times 10^{-257}$) | Autocorr `max_abs_diff = 1.82e-12` (30 checks, tol `1e-10`) |
| Global Geary's *C* | `0.598897` ($p_{\text{rand}} = 9.78 \times 10^{-199}$) | PASS |
| SAR MLE ($\hat{\rho}$, $\text{SE}$, $\ell$) | $\hat{\rho} = 0.238774$ ($\text{SE} = 0.018617$), $\ell = -7631.2580$ ($\hat{\sigma}^2_{\text{ML}} = 70.5038$) | MLE `max_abs_diff = 5.90e-08` (188 checks, tol `1e-07`) |
| SEM MLE ($\hat{\lambda}$, $\text{SE}$, $\ell$) | $\hat{\lambda} = 0.452489$ ($\text{SE} = 0.025316$), $\ell = -7607.7528$ ($\hat{\sigma}^2_{\text{ML}} = 67.1317$) | PASS |
| SDM MLE ($\hat{\rho}$, $\text{SE}$, $\ell$) | $\hat{\rho} = 0.366012$ ($\text{SE} = 0.028186$), $\ell = -7554.3937$ ($\hat{\sigma}^2_{\text{ML}} = 64.7676$) | PASS |
| Standalone `compare_parity.py` (`ms5`) | Rust `73.87 ms` (`21.23 MiB` RSS) vs. Python `646.13 ms` | **8.75×** faster |

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge-case contracts, and degree-of-freedom conventions are documented in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

### 1. CSR Spatial Weights Matrix $W$

$W \in \mathbb{R}^{n \times n}$ is stored in Compressed Sparse Row (CSR) format with strictly ascending column indices per row and zero diagonal ($w_{ii} = 0$). Supported constructors: $k$-NN (Euclidean & WGS-84 Haversine with deterministic `(distance, index)` tie-breaking), Queen/Rook lattice and general polygon contiguity, distance bands, and inverse-distance decay ($d^{-\alpha}$). Standardization schemes: `Row` (`W`), `Binary` (`B`), `GlobalSum` (`C`), `VarianceStabilizing` (`S`, Tiefelsdorf et al. 1999), and Sinkhorn–Knopp `DoublyStochastic` (`DS`). Cliff–Ord invariants:

$$S_0 = \sum_{i,j} w_{ij}, \qquad S_1 = \frac{1}{2}\sum_{i,j}(w_{ij}+w_{ji})^2 = \operatorname{tr}(W^\top W + W^2), \qquad S_2 = \sum_{i=1}^n (w_{i\cdot} + w_{\cdot i})^2.$$

The nonsingular real parameter domain is $(\omega_{\min}^{-1}, \omega_{\max}^{-1})$, where $\omega_{\min} < 0 < \omega_{\max}$ are the extreme real eigenvalues of $W$ (complex conjugate pairs contribute strictly positive factors $(1-\rho a)^2 + (\rho b)^2 > 0$).

### 2. Global & Local Spatial Autocorrelation

With centered values $z_i = y_i - \bar{y}$ and population kurtosis $b_2 = m_4 / m_2^2$:

$$I = \frac{n}{S_0}\frac{z^\top W z}{z^\top z}, \qquad C = \frac{n-1}{2S_0}\frac{\sum_{i,j} w_{ij}(z_i - z_j)^2}{z^\top z}.$$

- Exact analytical Cliff & Ord (1981) normality and randomization moments ($n \ge 4$).
- Parallel $9{,}999$-permutation inference reporting Phipson & Smyth (2010) pseudo-$p$-values $(c + 1) / (M + 1)$.
- **Local Moran's $I_i$ (LISA, Anselin 1995):** supports both population ($m_2 = \sum z^2/n$, exact proportionality $\sum I_i / S_0 = I$) and sample ($s^2 = \sum z^2/(n-1)$) scaling, Sokal, Oden & Thomson (1998) conditional moments, HH/LL/HL/LH/NS quadrants, and Bonferroni / Benjamini–Hochberg FDR / Anselin local multiplicity adjustments.
- **Getis–Ord $G_i$ and $G_i^*$ (Ord & Getis 1995):** centered shift-invariant and row-scale-invariant numerators with conditional (fix-self) and unconditional permutation modes.

### 3. Sparse Log-Determinant Engine: $\ln\det(I_n - \rho W)$

Four backends share the `LogDetEngine` interface:
1. **`SparseLu`:** Gilbert–Peierls (1988) left-looking Sparse LU with partial pivoting, RCM or Minimum-Degree fill-reducing ordering, sign verification, and Kahan summation of $\sum \ln|u_{jj}|$.
2. **`PaceBarryGrid`:** Parallel Chebyshev/uniform knot evaluation of Pace & Barry (1997) cubic-spline interpolation with boundary-pole subtraction, followed by bounded Brent (1973) polishing with exact Sparse LU ($\tau_{\text{abs}} = \tau_{\text{rel}} = 10^{-11}$) and analytical score polish.
3. **`ExactEigen`:** Ord (1975) exact eigenvalues via Householder tridiagonalization + implicit symmetric QR for similarity-symmetric contiguity graphs.
4. **`MonteCarloTrace`:** Barry & Pace (1999) Rademacher Hutchinson trace expansion for ultra-large sparse graphs.

### 4. Spatial MLE Models & Diagnostics

- **SAR (Spatial Lag, Anselin 1988):** $y = \rho W y + X\beta + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$, concentrated via a single Householder QR of $X$:
  $$\ell_c(\rho) = -\frac{n}{2}\bigl(\ln(2\pi) + 1\bigr) - \frac{n}{2}\ln\bigl(\hat{\sigma}^2_{\text{ML}}(\rho)\bigr) + \ln\det(I_n - \rho W).$$
- **SEM (Spatial Error, Anselin 1988):** $y = X\beta + u$, $u = \lambda W u + \varepsilon$, evaluated via filtered QR on $B(\lambda)y = B(\lambda)X\beta + \varepsilon$ with block-orthogonal Expected Fisher Information $\mathcal{I}_{\text{SEM}}$.
- **SDM (Spatial Durbin, LeSage & Pace 2009):** $y = \rho W y + X\beta + W X^*\theta + \varepsilon$, auto-excluding constant columns from $W X^*$ under `DurbinSpec::AllNonConstant` to avoid $W\mathbf{1}_n = \mathbf{1}_n$ rank deficiency. Includes Common Factor LR test ($H_0: \theta + \rho\beta^* = 0$ vs. SEM), Durbin LR test ($H_0: \theta = 0$ vs. SAR), and Wald test $W_\theta$.
- **Covariance Options:** Exact Expected Fisher Information (via parallel sparse triangular solves for $\operatorname{tr}(G), \operatorname{tr}(G^2), \operatorname{tr}(G^\top G)$ where $G = W A^{-1}$), Hutchinson stochastic traces, Lee (2004) QMLE sandwich estimator, and observed finite-difference Hessian (`fdHess`).
- **Anselin (1988) & Anselin et al. (1996) OLS Diagnostics:** Cliff–Ord residual Moran's *I* plus all five LM tests ($LM_{\text{err}}, LM_{\text{lag}}, RLM_{\text{err}}, RLM_{\text{lag}}, LM_{\text{sarma}}$).

### 5. LeSage & Pace (2009) Impact Decomposition

For each non-intercept covariate $r$ with partial-derivative matrix $S_r(W) = (I_n - \rho W)^{-1}(\beta_r I_n + \theta_r W)$ ($\theta_r = 0$ for SAR):

$$\bar{M}_{\text{direct}}(r) = \frac{1}{n}\operatorname{tr}\bigl(S_r(W)\bigr), \qquad \bar{M}_{\text{total}}(r) = \frac{1}{n}\mathbf{1}_n^\top S_r(W)\mathbf{1}_n, \qquad \bar{M}_{\text{indirect}}(r) = \bar{M}_{\text{total}}(r) - \bar{M}_{\text{direct}}(r).$$

Total impacts use the exact closed form $(\beta_r + \theta_r) / (1 - \rho)$ on island-free row-standardized $W$, and the general two-solve form otherwise. Uncertainty intervals draw $B$ parametric samples from $\mathcal{N}(\hat{\psi}, \hat{\Sigma}_\psi)$ via Cholesky factorization with stationary-domain rejection sampling and parallel evaluation of power-series traces (automatically falling back to exact Sparse LU when $|\rho|\rho_{\text{spec}}(W) \ge 0.92$).

### Academic References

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

This compiles `target/release/spatial` using only the Rust standard library (no crates downloaded).

### CLI Examples

```bash
# Self-contained synthetic 20x20 Queen contiguity demonstration
./target/release/spatial demo

# Estimate SAR, SEM, SDM + Moran's I, Geary's C, LISA, Gi*, LM tests & impacts on CSV data
./target/release/spatial estimate \
  --input benchmarks/data/real_cdc_places.csv \
  --k 6 --metric euclidean \
  --model all \
  --permutations 9999 \
  --impacts-draws 1000 \
  --seed 42 \
  --output real_out.json

# Run the exact-precision parity suite (n=400, 1e-10 autocorr / 1e-7 MLE)
./target/release/spatial parity \
  --input benchmarks/data/parity.csv \
  --k 6 --metric haversine \
  --output rust_parity.json

# Run cold + warm end-to-end benchmarks with per-stage timing breakdown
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

---

## Foreign Language Wrappers (Python, R & Stata)

Call the compiled pure-Rust `spatial` binary (`spatial-cli`) directly from Python, R, or Stata with zero extra Rust crates, zero FFI/PyO3 builds, and automatic full-precision temporary CSV/JSON marshaling. Build once with `cargo build --release` (all three wrappers auto-discover `target/release/spatial`, `CARGO_TARGET_DIR`, `SPATIAL_BIN`, or `PATH`).

### Python (`wrappers/python/spatial_py.py`)

Requires only the Python standard library + `numpy` (duck-types `pandas` DataFrames and `scipy.sparse` matrices without importing them). Returns typed dataclasses backed by `np.ndarray` vectors (`betas`, `thetas`, `params`, `std_errors`, `impacts_sdm.direct`/`indirect`/`total`).

```python
import numpy as np
from wrappers.python import spatial_py as sp

res = sp.estimate(
    y, X, coords=coords, x_names=["income", "density"],
    k=6, metric="haversine", model="all", permutations=999, impacts_draws=1000,
)
print(res.summary())
rho, betas, direct = res.sdm.spatial_param, res.sdm.betas, res.impacts_sdm.direct
```

Runnable doctest and synthetic SDM example:

```bash
python3 wrappers/python/spatial_py.py --doctest
python3 wrappers/python/spatial_py.py
```

Also provides `fit_sar`, `fit_sem`, `fit_sdm`, `estimate_csv`, `autocorr`, `impacts`, `weights`, `demo`, and `info`.

### R (`wrappers/r/spatial.R`)

Marshals data via `data.table::fwrite` (falling back to `utils::write.csv` if absent) and parses JSON with `jsonlite` or a built-in base-R parser (zero CRAN dependencies required). Returns an S3 `"spatial_fit"` object with tidy `data.frame` tables (`$coefficients`, `$model_summary`, `$impacts`, `$anselin_lm`, `$nested_tests`) plus `print()`, `summary()`, and `coef()` methods.

```r
source("wrappers/r/spatial.R")

fit <- spatial_estimate(
  df, y ~ income + density,
  coords = c("lat", "lon"), k = 6, metric = "haversine",
  model = "all", permutations = 999, impacts_draws = 1000
)
print(fit)
fit$coefficients
fit$impacts
```

Run the standalone self-test directly with `Rscript wrappers/r/spatial.R`. Also provides `spatial_sar`, `spatial_sem`, `spatial_sdm`, `spatial_autocorr`, `spatial_impacts`, and `spatial_info`.

### Stata (`wrappers/stata/spatial.ado`)

Native `eclass` command (Stata 16+, zero SSC dependencies) that exports active `if`/`in` observations via full-precision temporary CSV, invokes `spatial` through `shell`, parses JSON in native Mata, and posts results directly into `e()` (`e(b)`, `e(V)`, `e(table)`, `e(impacts)`, `e(lm)`, `e(rho)`/`e(lambda)`, `e(ll)`, `e(aic)`, `e(bic)`, `e(moran_i)`, `e(geary_c)`, LM and nested LR/Wald scalars) and `r()`.

```stata
adopath ++ "wrappers/stata"

* Fit SAR, SEM, and SDM (posts SDM to e() plus comparison scalars for SAR/SEM)
spatial y income density, coords(lat lon) k(6) metric(haversine) model(all)

* Inspect posted results
ereturn list
return list
matrix list e(impacts)

* Global & local spatial autocorrelation (Moran's I, Geary's C, LISA, Gi*)
spatial y, coords(lat lon) k(6) metric(haversine) model(autocorr) permutations(9999)
```

---

## Numerical Parity & Verification

Parity targets are **$\le 10^{-10}$** absolute error for autocorrelation statistics (Moran's *I*, Geary's *C*, analytical moments, LISA, $G_i^*$, Cliff–Ord invariants) and **$\le 10^{-7}$** absolute error for spatial MLE estimates ($\hat{\rho}$, $\hat{\lambda}$, $\hat{\beta}$, $\hat{\theta}$, $\hat{\sigma}^2_{\text{ML}}$, $\ell$, SEs, LM diagnostics, nested tests, and exact point impacts).

### Table 4 — Exact Scale Parity (`scale.csv`, $n=3{,}108$, $k=6$) from `benchmarks/results.json`

Comparing `rust_ms5` against `python_ms5.scale`, `r_m5.scale_key_estimates`, and `stata_mm4.scale_key_estimates`:

| Parameter | Rust (`rust_ms5`) | vs. Python/SciPy | vs. R `4.6.2` | vs. StataNow `19.5 SE` | Target Tol | Status |
|---|---:|---:|---:|---:|---:|---|
| Moran's *I* | `0.43027096505532353` | `2.220e-16` | `7.216e-16` | `5.551e-17` | `1e-10` | PASS |
| Geary's *C* | `0.5734243579396755` | `1.110e-16` | `4.108e-15` | `1.110e-16` | `1e-10` | PASS |
| SAR $\hat{\rho}$ | `0.5623171011300898` | `3.572e-11` | `2.846e-09` | `5.917e-10` | `1e-07` | PASS |
| SAR $\ell$ | `-3685.4862405602585` | `9.095e-13` | `4.547e-13` | `4.547e-13` | `1e-07` | PASS |
| SEM $\hat{\lambda}$ | `0.7738066958888621` | `1.822e-08` | `6.945e-09` | `7.641e-09` | `1e-07` | PASS |
| SEM $\ell$ | `-3969.8745818082157` | `4.547e-13` | `4.093e-12` | `4.547e-13` | `1e-07` | PASS |
| SDM $\hat{\rho}$ | `0.49215756607810845` | `6.044e-09` | `7.015e-09` | `9.573e-09` | `1e-07` | PASS |
| SDM $\ell$ | `-3581.7720788506367` | `4.547e-13` | `9.095e-13` | `0.000e+00` | `1e-07` | PASS |

**Cross-host Rust determinism:** `rust_ms5` vs. `rust_m5`, `rust_mm4`, and `rust_m4` yields `max_abs_diff = 0.000e+00` across all numeric `key_estimates`.

### Table 5 — Full Cross-Engine Parity Suites (`benchmarks/results.json` & `benchmarks/compare_parity.py`)

| Benchmark Suite | Oracle | Source | Autocorr Max Abs Diff (Tol `1e-10`) | MLE Max Abs Diff (Tol `1e-07`) | Status |
|---|---|---|---:|---:|---|
| `parity.csv` ($n=400$, $k=6$ Haversine) | Python / SciPy (`python_ms5.parity`) | `results.json` | `2.274e-13` (30 checks) | `5.611e-08` (224 checks) | PASS |
| `parity.csv` ($n=400$, $k=6$ Haversine) | R `4.6.2` (`r_m5.parity_metrics`) | `results.json` | `4.775e-12` (30 checks) | `5.454e-08` (224 checks) | PASS |
| `parity.csv` ($n=400$, $k=6$ Haversine) | StataNow `19.5 SE` Mata (`stata_mm4.parity_metrics`) | `results.json` | `2.274e-13` (30 checks) | `3.369e-09` (224 checks) | PASS |
| `parity.csv` ($n=400$, built-in `regress`/`spregress, ml`/`estat impact`) | StataNow `19.5 SE` Built-in (`stata_mm4.stata_builtin_checks`) | `results.json` | — | `5.010e-08` (14 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | Python / SciPy (`python_ms5.scale`) | `results.json` | `2.220e-16` (2 checks) | `1.822e-08` (10 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | R `4.6.2` (`r_m5.scale_key_estimates`) | `results.json` | `4.108e-15` (2 checks) | `7.015e-09` (10 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | StataNow `19.5 SE` Mata (`stata_mm4.scale_key_estimates`) | `results.json` | `1.110e-16` (2 checks) | `9.573e-09` (10 checks) | PASS |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | Python / SciPy | `compare_parity.py` | `1.42e-14` (30 checks) | `7.15e-09` (224 checks) | PASS |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | StataNow `19.5 SE` Mata | `compare_parity.py` | `3.55e-15` (30 checks) | `7.91e-09` (224 checks) | PASS |
| `real_cdc_places.csv` ($n=2{,}149$ tracts) | Python / SciPy | `compare_parity.py` | `1.82e-12` (30 checks) | `5.90e-08` (188 checks) | PASS |

### Local CI & Reproduction

CI is 100% local (zero `.github/workflows/` files). Run the full ship gate and parity suite:

```bash
# 1. Zero-workflow guard, rustfmt, clippy (-D warnings), and all 66 release tests
bash scripts/verify.sh

# 2. Cross-engine parity verification against Python/SciPy (plus R/Stata JSON artifacts if present)
python3 benchmarks/compare_parity.py
```

See [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) for the complete adversarial numerical, concurrency, and benchmark-fairness audit (including all 7 fixes applied before release) and [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) for source documentation of the empirical datasets.

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. where C/BLAS edges ahead:** On `ms5`, Rust delivers the largest speedups on permutation and Monte Carlo loops (Geary's *C* **16.45×**, Moran's *I* **13.50×**, Getis-Ord $G_i^*$ **8.34×**, LISA **8.02×**, LeSage–Pace impacts **4.46×** vs. Python; up to **115.87×** on Geary's *C* and **1,028.39×** on k-NN weights vs. StataNow Mata on `mm4`) and uses **4.83×** less RAM (`85.30 MiB` vs. `411.92 MiB` Python RSS in `compare_parity.py`). On the sub-millisecond dense Anselin LM micro-kernel (`1.32 ms` vs. `0.96 ms` on `ms5`; `1.33 ms` vs. `0.96 ms` on `m4`) and `m4` k-NN weights (`5.64 ms` vs. `3.38 ms`), NumPy/SciPy C/BLAS slightly edges out pure-Rust loops.
- **Single-core vs. multi-core scaling:** Moving from 10 threads (`m5` `2,106.20 ms`, `m4` `2,298.24 ms`) to 18 threads (`ms5` `1,602.14 ms`) cuts permutation and impact runtimes by ~`1.6×–2.8×`. However, individual Gilbert–Peierls Sparse LU factorizations and sequential Brent polish steps run single-threaded, bounding SAR/SEM/SDM MLE speedups over SuperLU to **1.73×–2.34×** on `ms5` (**1.38×–1.87×** on `m4`).
- **Conservative permutation benchmark:** `spatial-core` draws independent per-unit neighbor subsets ($n \times M$ draws) for LISA and $G_i^*$, whereas Python/R/Stata reuse shared permutation batches across units.
- **Optimization tolerance difference:** SciPy's `minimize_scalar(method="bounded")` enforces an internal $\sqrt{\epsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$ relative floor, which explains the `5.611e-08` gap vs. Python compared with `3.369e-09` vs. StataNow Mata's exact Brent (`zeps = 1e-16`).
- **Large-$n$ & edge-case boundaries:** Sparse LU fill-in grows on dense or non-planar graphs; for very large matrices where LU fill-in dominates, switch to `--logdet mc` (Barry & Pace 1999). Power-series impact traces automatically fall back to exact Sparse LU when $|\rho|\rho_{\text{spec}}(W) \ge 0.92$. Units with zero neighbors (islands) are rejected by default under `IslandPolicy::Reject`; opt into `IslandPolicy::ZeroRow` explicitly when modeling disconnected graphs.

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
├── docs/                       # MATH_SPEC.md, AUDIT_REPORT.md, DATA_PROVENANCE.md
├── wrappers/                   # Zero-dependency Python (`spatial_py.py`), R (`spatial.R`), and Stata (`spatial.ado`) wrappers
└── scripts/verify.sh           # 100% local CI gate (no .github/workflows/)
```

## License

MIT License — see [LICENSE](LICENSE).
