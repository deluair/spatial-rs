# spatial-rs

**Spatial Econometrics (SAR, SEM, SDM, Moran's *I*, Geary's *C*, LISA, Getis-Ord *G<sub>i</sub>\**) in Pure Base Rust.**

`spatial-rs` is a zero-dependency Rust library (`spatial-core`) and command-line tool (`spatial-cli`) for spatial autocorrelation testing, exact sparse-LU maximum likelihood estimation, and LeSage–Pace (2009) impact decomposition. It targets U.S. county- and tract-scale spatial cross-sections without dense $O(n^3)$ matrix inversions, external linear-algebra stacks, or runtime dependencies.

## Why Pure Base Rust Matters

Spatial econometrics hits two distinct computational bottlenecks in standard scripted workflows:

1. **Exact Jacobian evaluation on asymmetric graphs.** Constructing $\ln\det(I_n - \rho W)$ across $k$-nearest-neighbor weights cannot rely on symmetric eigenvalue shortcuts because $k$-NN matrices are generally asymmetric ($W \neq W^\top$). `spatial-core` implements Gilbert–Peierls (1988) left-looking Sparse LU with partial pivoting and fill-reducing ordering (RCM / Minimum Degree), paired with Pace & Barry (1997) parallel cubic-spline interpolation and exact-LU Brent polishing down to $10^{-11}$.
2. **Permutation & simulation throughput.** Running $9{,}999$ global and local permutations (Moran's *I*, Geary's *C*, LISA, Getis-Ord $G_i^*$) plus $1{,}000$ LeSage–Pace (2009) Monte Carlo impact draws is dominated by tight sparse loops and random sampling. Using `std::thread::scope` and deterministic per-item PRNG seeding (`SplitMix64` + `Xoshiro256PlusPlus`), `spatial-rs` parallelizes these workloads with bit-for-bit identical output regardless of thread count.

Zero-dependency design guarantees:

- `crates/spatial-core/Cargo.toml` has an **empty `[dependencies]` table** (`std` only).
- `crates/spatial-cli/Cargo.toml` depends solely on `spatial-core` (no `clap`, `serde`, or `rand` crates).
- `#![forbid(unsafe_code)]` is active in both crates, with **zero `unwrap()` / `expect()` / `panic!()`** calls in library or CLI source files.
- No BLAS, LAPACK, SuperLU, PySAL, R, or C-toolchain ABI drift across machines or replication archives.

---

## Live Measured Benchmarks

All figures in Tables 1 and 2 come exclusively from `benchmarks/results.json`, recorded at **`2026-12-29T10:10:02Z`**.

**Workload (`benchmarks/data/scale.csv`):** $n = 3{,}108$ spatial units (matching the 3,108 contiguous U.S. counties), $k = 6$ tie-free Haversine nearest neighbors ($\mathrm{nnz} = 18{,}648$, row-standardized), $p = 6$ covariates plus intercept ($k_X = 7$), $M = 9{,}999$ permutations for Moran's *I*, Geary's *C*, LISA, and Getis-Ord $G_i^*$, OLS + residual Moran's *I* + 5 Anselin LM tests, SAR/SEM/SDM MLE + exact Expected Fisher Information, 3 nested LR/Wald tests, and $B = 1{,}000$ SDM LeSage–Pace Monte Carlo impact draws ($Q = 100$, $P = 200$ Hutchinson probes). Warm timings report the median of 3 runs.

### Table 1 — Fleet End-to-End Benchmark (`benchmarks/results.json`)

| Entry | Host & CPU | Engine / Version | Threads | Median (ms) | Min – Max (ms) | Cold Compute (ms) | CSV Load (ms) | Peak RSS (MiB) | Speedup vs. Same-Host Rust |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rust_ms5` | `ms5` (Apple M5 Max, 36 GB, arm64) | Rust `--release` `0.1.0` | 18 | **1,527.10** | 1,413.45 – 1,613.80 | 1,555.13 | 2.92 | —† | **1.00×** |
| `python_ms5` | `ms5` (Apple M5 Max, 36 GB, arm64) | Python `3.12.14` / SciPy `SuperLU` | — | 4,314.36 | 4,302.27 – 4,408.80 | — | 1.27 | 399.73 (413.98 proc) | **2.83× slower** |
| `rust_m4` | `m4` (Apple M4, arm64) | Rust `--release` `0.1.0` | 10 | **1,982.65** | 1,979.70 – 2,013.27 | 2,370.60 | 3.35 | — | **1.00×** |
| `python_m4` | `m4` (Apple M4, arm64) | Python `3.12.13` / SciPy `SuperLU` | — | 4,937.35 | 4,933.18 – 4,944.58 | — | 1.31 | 372.50 (386.59 proc) | **2.49× slower** |

`rust_ms5` cold end-to-end time (including CSV load) is `1,558.05 ms`; `rust_m4` cold end-to-end time is `2,373.95 ms`.

†`benchmarks/results.json` does not store `peak_rss_mb` for Rust entries. In the standalone `benchmarks/compare_parity.py` run on `ms5`, Rust `--release` peaked at **96.59 MiB** RSS versus **400.39 MiB** for Python/SciPy (**4.15×** lower memory footprint).

**Unpopulated / Failed Fleet Slots in `benchmarks/results.json`:**
- `r_m5`: `null` (`diagnostics.r_rc = -1`; remote `rsync` returned exit code 12: `benchmarks/results.json: No such file or directory`).
- `stata_mm4`: `null` (`diagnostics.stata_rc = -1`; remote aggregation slot empty).
- `rust_m5`, `rust_mm4`, `rust_b1`: `null` (not populated in the `2026-12-29T10:10:02Z` sweep).

### Table 2 — Per-Stage Median Breakdown (`benchmarks/results.json`, `scale.csv`)

| Stage | `ms5` Rust (ms) | `ms5` Python (ms) | `ms5` Speedup | `m4` Rust (ms) | `m4` Python (ms) | `m4` Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Weights (`knn`, $k=6$ Haversine) | 1.91 | 2.96 | **1.55×** | 3.31 | 3.27 | 0.99× |
| Global Moran's *I* (9,999 perms) | 11.90 | 203.20 | **17.08×** | 23.40 | 219.73 | **9.39×** |
| Global Geary's *C* (9,999 perms) | 12.54 | 196.20 | **15.65×** | 23.61 | 225.84 | **9.57×** |
| Local Moran LISA (9,999 cond. perms) | 67.93 | 580.35 | **8.54×** | 142.69 | 682.28 | **4.78×** |
| Getis-Ord $G_i^*$ (9,999 cond. perms) | 60.97 | 578.71 | **9.49×** | 118.93 | 678.31 | **5.70×** |
| Anselin LM Diagnostics (5 tests) | 1.18 | 1.16 | 0.98× | 1.23 | 0.87 | 0.70× |
| SAR MLE + Fisher Info | 330.96 | 841.36 | **2.54×** | 443.93 | 973.68 | **2.19×** |
| SEM MLE + Fisher Info | 387.76 | 874.41 | **2.26×** | 514.33 | 986.80 | **1.92×** |
| SDM MLE + Fisher Info | 528.34 | 969.21 | **1.83×** | 668.36 | 1,047.78 | **1.57×** |
| LeSage–Pace Impacts (1,000 MC draws) | 17.85 | 107.24 | **6.01×** | 45.21 | 116.65 | **2.58×** |

### Table 3 — Standalone R 4.6.2 & StataNow 19.5 SE Oracle Artifacts

The following two oracle JSON files sit alongside `results.json` in `benchmarks/` and were verified against Rust by `benchmarks/compare_parity.py`. Because R and Stata ran on dedicated fleet hosts rather than `ms5`, cross-host speedup ratios below are indicative; Tables 1–2 give exact same-host comparisons.

| Artifact | Engine / Version | `scale.csv` Median (ms) | Runs (ms) | Parity `n=400` (ms) | Ratio vs. `rust_ms5` (`1,527.10 ms`) | Ratio in `compare_parity.py` (`1,400.86 ms`) |
|---|---|---:|---|---:|---:|---:|
| `benchmarks/r_results.json` | R `4.6.2` (`2026-10-29`) | **7,352.00** | 7,757 / 7,352 / 7,220 | 429.00 | **4.81×** | **5.25×** |
| `benchmarks/stata_results.json` | StataNow `19.5 SE` (Mata) | **40,102.00**‡ | 40,102 (1 of 3) | 1,304.00 (k-NN6) / 228.00 (Queen) | **26.26×** | **28.63×** |

‡StataNow 19.5 SE was capped to 1 of 3 iterations on `scale.csv` because a single pass exceeded 22 s (cold end-to-end including load: `40,132.00 ms`; CSV load: `30.00 ms`). Stata per-stage breakdown on `scale.csv`: `weights 5,769 ms`, `moran 3,915 ms`, `geary 4,186 ms`, `lisa 1,403 ms`, `getis_ord 1,354 ms`, `anselin_lm 382 ms`, `sar_mle 9,218 ms`, `sem_mle 6,756 ms`, `sdm_mle 6,418 ms`, `impacts 696 ms` (`total 40,101 ms`).

### Real Empirical Validation (`CDC PLACES + ACS 5-Year 2017–2021`)

Validated on `benchmarks/data/real_cdc_places.csv` ($n = 2{,}149$ complete U.S. Census tracts across 29 states and 228 counties, dependent variable `POV150`, $k = 6$ Euclidean nearest neighbors; see [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)). Exact empirical values from `benchmarks/results.json` (`python_ms5.real_cdc_places`) and parity diffs from `benchmarks/compare_parity.py`:

| Metric | Estimate | Rust vs. Python Check |
|---|---:|---|
| Global Moran's *I* | `0.403367` ($p_{\text{rand}} = 9.03 \times 10^{-257}$) | Autocorr `max_abs_diff = 1.82e-12` (30 checks, tol `1e-10`) |
| Global Geary's *C* | `0.598897` ($p_{\text{rand}} = 9.78 \times 10^{-199}$) | PASS |
| SAR MLE ($\hat{\rho}$, $\ell$) | $\hat{\rho} = 0.238774$, $\ell = -7631.2580$ ($\hat{\sigma}^2_{\text{ML}} = 70.5038$) | MLE `max_abs_diff = 5.90e-08` (188 checks, tol `1e-07`) |
| SEM MLE ($\hat{\lambda}$, $\ell$) | $\hat{\lambda} = 0.452489$, $\ell = -7607.7528$ ($\hat{\sigma}^2_{\text{ML}} = 67.1317$) | PASS |
| SDM MLE ($\hat{\rho}$, $\ell$) | $\hat{\rho} = 0.366012$, $\ell = -7554.3937$ ($\hat{\sigma}^2_{\text{ML}} = 64.7676$) | PASS |
| Runtime (`ms5`) | Rust `73.38 ms` (21.44 MiB RSS) vs. Python `638.49 ms` | **8.70×** (`compare_parity.py`) |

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

## Numerical Parity & Verification

Parity targets are **$\le 10^{-10}$** absolute error for autocorrelation statistics (Moran's *I*, Geary's *C*, analytical moments, LISA, $G_i^*$, Cliff–Ord invariants) and **$\le 10^{-7}$** absolute error for spatial MLE estimates ($\hat{\rho}$, $\hat{\lambda}$, $\hat{\beta}$, $\hat{\theta}$, $\hat{\sigma}^2_{\text{ML}}$, $\ell$, SEs, LM diagnostics, nested tests, and exact point impacts).

### Table 4 — Exact Parity from `benchmarks/results.json` (Rust vs. Python/SciPy on `ms5`)

| Parameter | `scale.csv` ($n=3{,}108$, $k=6$) `abs_diff` | `parity.csv` ($n=400$, $k=6$) `abs_diff` | Target Tol | Status |
|---|---:|---:|---:|---|
| Moran's *I* | `2.220e-16` | `5.551e-17` | `1e-10` | PASS |
| Geary's *C* | `1.110e-16` | `1.110e-16` | `1e-10` | PASS |
| OLS Residual Moran's *I* | — | `4.996e-16` | `1e-10` | PASS |
| SAR $\hat{\rho}$ | `3.572e-11` | `4.136e-09` | `1e-07` | PASS |
| SAR SE($\hat{\rho}$) | `5.064e-13` | `1.518e-10` | `1e-07` | PASS |
| SAR $\ell$ | `9.095e-13` | `5.684e-14` | `1e-07` | PASS |
| SEM $\hat{\lambda}$ | `1.822e-08` | `3.620e-09` | `1e-07` | PASS |
| SEM $\ell$ | `4.547e-13` | `0.000e+00` | `1e-07` | PASS |
| SDM $\hat{\rho}$ | `6.044e-09` | `8.720e-09` | `1e-07` | PASS |
| SDM $\ell$ | `4.547e-13` | `5.684e-14` | `1e-07` | PASS |

### Table 5 — Full Cross-Engine Parity Summary (`benchmarks/compare_parity.py` & [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md))

| Benchmark Suite | Oracle | Autocorr Max Abs Diff (Tol `1e-10`) | MLE Max Abs Diff (Tol `1e-07`) | Status |
|---|---|---:|---:|---|
| `parity.csv` ($n=400$, $k=6$ Haversine) | Python / SciPy | `2.27e-13` (30 checks) | `5.61e-08` (224 checks) | PASS |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | Python / SciPy | `1.42e-14` (30 checks) | `7.15e-09` (224 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | Python / SciPy | `2.22e-16` (2 checks) | `1.82e-08` (10 checks) | PASS |
| `real_cdc_places.csv` ($n=2{,}149$ tracts) | Python / SciPy | `1.82e-12` (30 checks) | `5.90e-08` (188 checks) | PASS |
| `parity.csv` ($n=400$, $k=6$ Haversine) | R `4.6.2` | `4.77e-12` (30 checks) | `5.45e-08` (224 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | R `4.6.2` | `4.11e-15` (2 checks) | `7.02e-09` (10 checks) | PASS |
| `parity.csv` ($n=400$, $k=6$ Haversine) | StataNow `19.5 SE` Mata | `2.27e-13` (30 checks) | `3.37e-09` (224 checks) | PASS |
| `parity.csv` ($n=400$, $20\times 20$ Queen) | StataNow `19.5 SE` Mata | `3.55e-15` (30 checks) | `7.91e-09` (224 checks) | PASS |
| `scale.csv` ($n=3{,}108$, $k=6$ Haversine) | StataNow `19.5 SE` Mata | `1.11e-16` (2 checks) | `9.57e-09` (10 checks) | PASS |
| `parity.csv` ($n=400$, built-in `regress`/`spregress, ml`/`estat impact`) | StataNow `19.5 SE` Built-in | — | `5.01e-08` (14 checks) | PASS |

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

- **Where Rust wins most vs. where BLAS ties:** Rust delivers the largest speedups on permutation and Monte Carlo loops (Moran's *I* **17.08×**, Geary's *C* **15.65×**, Getis-Ord $G_i^*$ **9.49×**, LISA **8.54×**, LeSage–Pace impacts **6.01×** on `ms5`) and uses ~**4×** less RAM (`96.59 MiB` vs. `400.39 MiB` Python RSS in `compare_parity.py`). On the ~1 ms dense Anselin LM micro-kernel, vendor BLAS edges out pure-Rust loops slightly (`1.18 ms` vs. `1.16 ms` on `ms5`; `1.23 ms` vs. `0.87 ms` on `m4`).
- **Multi-core vs. serial bottlenecks:** Moving from 10 threads (`m4`, `1,982.65 ms`) to 18 threads (`ms5`, `1,527.10 ms`) scales permutation tests and impacts sharply (`2.0×–2.5×`). However, individual Gilbert–Peierls Sparse LU factorizations and sequential Brent polish iterations run single-threaded, capping SAR/SEM/SDM MLE speedups over SuperLU at **1.83×–2.54×**.
- **Conservative permutation benchmark:** `spatial-core` draws independent per-unit neighbor subsets ($n \times M$ draws) for LISA and $G_i^*$, whereas Python/R/Stata reuse shared permutation batches across units.
- **Optimization tolerance difference:** SciPy's `minimize_scalar(method="bounded")` enforces an internal $\sqrt{\epsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$ relative floor, which accounts for the ~$5.6 \times 10^{-8}$ gap vs. Rust; against StataNow Mata's exact Brent (`zeps = 1e-16`), Rust agrees to `3.37e-09`.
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
└── scripts/verify.sh           # 100% local CI gate (no .github/workflows/)
```

## License

MIT License — see [LICENSE](LICENSE).
