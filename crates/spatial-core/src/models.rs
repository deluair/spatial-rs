//! Maximum Likelihood Estimation for SAR, SEM, and SDM plus Anselin (1988) LM diagnostics.

use std::f64::consts::PI;

use crate::autocorr::resolve_threads;
use crate::error::{SpatialError, SpatialResult};
use crate::linalg::{
    chi2_survival_p, kahan_dot, kahan_sum, normal_two_sided_p, student_t_two_sided_p,
    CholeskyDecomposition, ComplexEigenvalue, DenseLu, DenseMatrix, NeumaierAccumulator,
    QrDecomposition, SemQrWorkspace, SparseLuFactors, SymmetricEigen,
};
use crate::logdet::{LogDetEngine, LogDetMethod};
use crate::optimize::{
    brent_minimize, brent_minimize_with_coarse_scan, central_diff_hessian_with_steps, BrentConfig,
};
use crate::rng::derive_task_rng;
use crate::weights::SpatialWeights;

/// Supported Gaussian spatial econometric maximum likelihood specifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialModelKind {
    /// Spatial Autoregressive / Spatial Lag model: `y = rho * W y + X beta + eps`.
    Sar,
    /// Spatial Error model: `y = X beta + u`, `u = lambda * W u + eps`.
    Sem,
    /// Spatial Durbin model: `y = rho * W y + X beta + W X* theta + eps`.
    Sdm,
}

/// Column selection policy for spatially lagged covariates `W X*` in SDM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DurbinSpec {
    /// Automatically lag all non-constant columns of `X` (excludes intercepts to prevent `W 1 = 1` collinearity).
    AllNonConstant,
    /// Explicitly lag the specified zero-based column indices of `X`.
    Columns(Vec<usize>),
}

/// Method used to compute the asymptotic parameter covariance matrix at the MLE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceMethod {
    /// Exact analytical expected Fisher Information (Anselin 1988; LeSage & Pace 2009) using exact traces of `G`.
    ExpectedFisherExact,
    /// Expected Fisher Information with parallel Hutchinson Rademacher trace estimation for very large `n`.
    ExpectedFisherHutchinson {
        /// Number of Rademacher probe vectors `P`.
        probes: usize,
        /// Deterministic seed.
        seed: u64,
    },
    /// Numerical observed Hessian (`fdHess`, Bivand et al. 2013) inverted at the MLE.
    ObservedFdHess,
    /// Quasi-Maximum Likelihood (QMLE) sandwich covariance `I^{-1} (I + Omega) I^{-1}` (Lee 2004, Econometrica)
    /// robust to non-Gaussian disturbance skewness and excess kurtosis.
    QmleSandwich,
}

/// Configuration for SAR, SEM, and SDM maximum likelihood estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialMleConfig {
    /// Log-determinant engine method (`PaceBarryGrid`, `SparseLu`, `ExactEigen`, or `MonteCarloTrace`).
    pub logdet_method: LogDetMethod,
    /// 1D Brent profile likelihood optimizer configuration.
    pub brent: BrentConfig,
    /// Asymptotic covariance estimation strategy.
    pub covariance: CovarianceMethod,
    /// Covariate lagging policy (used by `fit_sdm_mle`).
    pub durbin: DurbinSpec,
    /// Optional worker thread override for parallel steps.
    pub threads: Option<usize>,
}

impl Default for SpatialMleConfig {
    fn default() -> Self {
        Self {
            logdet_method: LogDetMethod::default(),
            brent: BrentConfig::default(),
            covariance: CovarianceMethod::ExpectedFisherExact,
            durbin: DurbinSpec::AllNonConstant,
            threads: None,
        }
    }
}

/// Point estimate, standard error, z-statistic, and two-sided normal p-value for a single parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct CoefficientEstimate {
    /// Covariate or parameter label.
    pub name: String,
    /// Maximum likelihood estimate.
    pub estimate: f64,
    /// Asymptotic standard error from the inverse Fisher Information / Hessian.
    pub std_error: f64,
    /// Asymptotic Wald z-statistic (`estimate / std_error`).
    pub z_stat: f64,
    /// Two-sided normal p-value.
    pub p_value: f64,
}

/// Scalar hypothesis test statistic (Wald, Likelihood Ratio, or Lagrange Multiplier) following `chi^2(df)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TestStatistic {
    /// Test identifier (e.g., `"LM_lag"`, `"LR_vs_OLS"`, `"LR_common_factor"`).
    pub name: &'static str,
    /// Observed chi-squared test statistic.
    pub statistic: f64,
    /// Degrees of freedom.
    pub df: usize,
    /// Upper-tail chi-squared p-value `P(chi^2_df >= statistic)`.
    pub p_value: f64,
}

/// Five canonical OLS Lagrange Multiplier diagnostics (Anselin 1988; Anselin et al. 1996).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnselinLmDiagnostics {
    /// Standard LM test for spatial error dependence (`df = 1`).
    pub lm_error: TestStatistic,
    /// Standard LM test for spatial lag dependence (`df = 1`).
    pub lm_lag: TestStatistic,
    /// Locally robust LM test for spatial error dependence in the presence of a lag (`df = 1`).
    pub rlm_error: TestStatistic,
    /// Locally robust LM test for spatial lag dependence in the presence of error dependence (`df = 1`).
    pub rlm_lag: TestStatistic,
    /// Joint SARMA LM test (`RLM_lag + LM_err == RLM_err + LM_lag`, `df = 2`).
    pub lm_sarma: TestStatistic,
}

/// Baseline Ordinary Least Squares fit used for LR comparisons and LM diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsFit {
    /// Estimated OLS coefficient vector `beta_hat` of length `k`.
    pub betas: Vec<f64>,
    /// Classical homoskedastic OLS standard errors `sqrt(diag(sigma2_dof * (X^T X)^{-1}))`.
    pub std_errors: Vec<f64>,
    /// White HC1 heteroskedasticity-robust standard errors `sqrt(diag((n/(n-k)) (X^T X)^{-1} (X^T diag(e^2) X) (X^T X)^{-1}))`.
    pub hc1_std_errors: Vec<f64>,
    /// Classical Student-t statistics `betas[j] / std_errors[j]`.
    pub t_stats: Vec<f64>,
    /// Two-sided Student-t p-values with `n - k` degrees of freedom.
    pub p_values: Vec<f64>,
    /// Residual vector `e = y - X beta_hat` of length `n`.
    pub residuals: Vec<f64>,
    /// Fitted values `y_hat = X beta_hat` of length `n`.
    pub fitted: Vec<f64>,
    /// Residual sum of squares `e^T e`.
    pub sse: f64,
    /// MLE disturbance variance `SSE / n`.
    pub sigma2_ml: f64,
    /// Unbiased OLS disturbance variance `SSE / (n - k)`.
    pub sigma2_dof: f64,
    /// Maximized Gaussian OLS log-likelihood.
    pub log_lik: f64,
    /// Coefficient of determination `R^2`.
    pub r2: f64,
    /// Degrees-of-freedom adjusted `R^2`.
    pub adj_r2: f64,
    /// Akaike Information Criterion `-2 * log_lik + 2 * (k + 1)`.
    pub aic: f64,
    /// Schwarz/Bayesian Information Criterion `-2 * log_lik + (k + 1) * ln(n)`.
    pub bic: f64,
}

/// Complete maximum likelihood estimation output for SAR, SEM, or SDM.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialMleResult {
    /// Fitted model family (`Sar`, `Sem`, or `Sdm`).
    pub kind: SpatialModelKind,
    /// Number of spatial units `n`.
    pub n: usize,
    /// Number of direct regressors `k` in `X`.
    pub k_x: usize,
    /// Number of spatially lagged regressors `k*` in `W X*` (`0` for SAR and SEM).
    pub k_wx: usize,
    /// Estimated spatial autoregressive parameter (`rho` for SAR/SDM, `lambda` for SEM).
    pub spatial_param: f64,
    /// Asymptotic standard error of `spatial_param`.
    pub spatial_param_se: f64,
    /// Asymptotic z-statistic for `spatial_param`.
    pub spatial_param_z: f64,
    /// Two-sided normal p-value for `spatial_param`.
    pub spatial_param_p: f64,
    /// Direct regression coefficient estimates `beta` (length `k_x`).
    pub betas: Vec<CoefficientEstimate>,
    /// Spatially lagged regression coefficient estimates `theta` (length `k_wx`; empty for SAR/SEM).
    pub thetas: Vec<CoefficientEstimate>,
    /// Zero-based indices in `X` corresponding to each entry in `thetas`.
    pub durbin_col_indices: Vec<usize>,
    /// Auto-detected constant intercept column index in `X` (`None` if no constant column exists).
    pub intercept_col: Option<usize>,
    /// MLE disturbance variance `SSE / n`.
    pub sigma2_ml: f64,
    /// DOF-adjusted diagnostic variance `SSE / (n - k_x - k_wx)`.
    pub sigma2_dof: f64,
    /// Maximized full Gaussian log-likelihood `ell(theta_hat)`.
    pub log_lik: f64,
    /// Baseline OLS log-likelihood on `X` (or `[X, W X*]` for SDM comparison).
    pub log_lik_ols: f64,
    /// Akaike Information Criterion `-2 * log_lik + 2 * (k_x + k_wx + 2)`.
    pub aic: f64,
    /// Bayesian Information Criterion `-2 * log_lik + (k_x + k_wx + 2) * ln(n)`.
    pub bic: f64,
    /// Likelihood ratio test of the spatial parameter against OLS (`df = 1`).
    pub lr_vs_ols: TestStatistic,
    /// Wald test on the spatial parameter (`df = 1`).
    pub wald_spatial: TestStatistic,
    /// Nagelkerke pseudo-`R^2` (`1 - exp(-(2/n) * (ell - ell_null))`).
    pub pseudo_r2_nagelkerke: f64,
    /// Reduced-form squared correlation `Corr(y, y_hat_RF)^2`.
    pub pseudo_r2_corr: f64,
    /// In-sample conditional predictor squared correlation `Corr(y, rho W y + Z gamma)^2` (SAR/SDM).
    pub pseudo_r2_full: Option<f64>,
    /// Full asymptotic covariance matrix ordered as `[beta..., (theta...), spatial_param, sigma2]`.
    pub covariance: DenseMatrix,
    /// Reduced-form fitted values (`A^{-1} Z gamma` for SAR/SDM; `X beta` for SEM).
    pub fitted: Vec<f64>,
    /// Disturbance residuals (`A y - Z gamma` for SAR/SDM; `B (y - X beta)` for SEM).
    pub residuals: Vec<f64>,
    /// Number of Brent iterations executed.
    pub iterations: usize,
    /// Total log-determinant evaluations performed during estimation.
    pub logdet_evals: usize,
}

/// Fits baseline Ordinary Least Squares via Householder QR.
pub fn fit_ols(y: &[f64], x: &DenseMatrix) -> SpatialResult<OlsFit> {
    let n = y.len();
    let k = x.ncols();
    if n != x.nrows() {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("y length {}", x.nrows()),
            actual: format!("y length {n}"),
        });
    }
    if k == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "x",
            detail: "design matrix must have at least one column".to_string(),
        });
    }
    if n <= k {
        return Err(SpatialError::InsufficientSampleSize {
            required: k + 1,
            actual: n,
            context: "models::fit_ols",
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(SpatialError::NonFiniteInput {
            context: "models::fit_ols",
        });
    }

    let qr = QrDecomposition::compute(x)?;
    let betas = qr.solve_least_squares(y)?;
    let fitted = x.matvec(&betas)?;
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let sse = kahan_dot(&residuals, &residuals);
    if !sse.is_finite() || sse <= 0.0 {
        return Err(SpatialError::DegenerateVariance {
            context: "models::fit_ols (zero residual sum of squares)",
        });
    }

    let n_f = n as f64;
    let k_f = k as f64;
    let sigma2_ml = sse / n_f;
    let sigma2_dof = sse / (n_f - k_f);
    let log_lik = -0.5 * n_f * ((2.0 * PI).ln() + 1.0 + sigma2_ml.ln());

    let y_mean = kahan_sum(y) / n_f;
    let y_centered: Vec<f64> = y.iter().map(|&yi| yi - y_mean).collect();
    let tss = kahan_dot(&y_centered, &y_centered);
    let r2 = if tss > 0.0 { 1.0 - sse / tss } else { 0.0 };
    let adj_r2 = if tss > 0.0 && n > k && n > 1 {
        1.0 - (sse / (n_f - k_f)) / (tss / (n_f - 1.0))
    } else {
        r2
    };

    let p_eff = (k + 1) as f64;
    let aic = -2.0 * log_lik + 2.0 * p_eff;
    let bic = -2.0 * log_lik + p_eff * n_f.ln();

    let xtx_inv = qr.xtx_inverse()?;
    let dof = n_f - k_f;
    let hc1_scale = n_f / dof;
    let x_slice = x.as_slice();
    let mut meat = DenseMatrix::zeros(k, k)?;
    let meat_slice = meat.as_mut_slice();
    for r in 0..n {
        let e2 = residuals[r] * residuals[r];
        let row = &x_slice[r * k..(r + 1) * k];
        for i in 0..k {
            let e2_ri = e2 * row[i];
            for j in i..k {
                meat_slice[i * k + j] += e2_ri * row[j];
            }
        }
    }
    for i in 0..k {
        for j in (i + 1)..k {
            meat_slice[j * k + i] = meat_slice[i * k + j];
        }
    }
    let hc_cov = xtx_inv.matmul(&meat)?.matmul(&xtx_inv)?;

    let mut std_errors = Vec::with_capacity(k);
    let mut hc1_std_errors = Vec::with_capacity(k);
    let mut t_stats = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);
    for (j, &beta_j) in betas.iter().enumerate() {
        let se = (sigma2_dof * xtx_inv.get(j, j)?.max(0.0)).sqrt();
        let hc_se = (hc1_scale * hc_cov.get(j, j)?.max(0.0)).sqrt();
        let t = if se > 0.0 { beta_j / se } else { 0.0 };
        let p = student_t_two_sided_p(t, dof)?;
        std_errors.push(se);
        hc1_std_errors.push(hc_se);
        t_stats.push(t);
        p_values.push(p);
    }

    Ok(OlsFit {
        betas,
        std_errors,
        hc1_std_errors,
        t_stats,
        p_values,
        residuals,
        fitted,
        sse,
        sigma2_ml,
        sigma2_dof,
        log_lik,
        r2,
        adj_r2,
        aic,
        bic,
    })
}

/// Computes the five Anselin (1988) / Anselin et al. (1996) OLS Lagrange Multiplier diagnostics.
pub fn anselin_lm_diagnostics(
    y: &[f64],
    x: &DenseMatrix,
    w: &SpatialWeights,
) -> SpatialResult<AnselinLmDiagnostics> {
    let n = y.len();
    if n != x.nrows() || n != w.n() {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("y, X, and W all having n = {}", w.n()),
            actual: format!("y={}, X={}, W={}", n, x.nrows(), w.n()),
        });
    }
    let k = x.ncols();
    if n <= k {
        return Err(SpatialError::InsufficientSampleSize {
            required: k + 1,
            actual: n,
            context: "models::anselin_lm_diagnostics",
        });
    }

    let qr = QrDecomposition::compute(x)?;
    let betas = qr.solve_least_squares(y)?;
    let y_hat = x.matvec(&betas)?;
    let e: Vec<f64> = y
        .iter()
        .zip(y_hat.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let sse = kahan_dot(&e, &e);
    if !sse.is_finite() || sse <= 0.0 {
        return Err(SpatialError::DegenerateVariance {
            context: "models::anselin_lm_diagnostics",
        });
    }
    let sigma2 = sse / (n as f64);

    let summary = w.summary()?;
    let t_trace = summary.s1; // Exact tr(W^2 + W^T W)
    if !t_trace.is_finite() || t_trace <= 0.0 {
        return Err(SpatialError::DegenerateVariance {
            context: "models::anselin_lm_diagnostics (S1 <= 0)",
        });
    }

    let wy = w.spmv(y)?;
    let we = w.spmv(&e)?;
    let wy_hat = w.spmv(&y_hat)?;

    // ||M (W y_hat)||_2^2 = sum_{i=k}^{n-1} (Q^T W y_hat)_i^2
    let qt_wy_hat = qr.apply_qt(&wy_hat)?;
    let m_wy_hat_sq = kahan_dot(&qt_wy_hat[k..], &qt_wy_hat[k..]);

    let d_denom = m_wy_hat_sq / sigma2 + t_trace;
    if !d_denom.is_finite() || d_denom - t_trace <= 1e-12 * t_trace {
        return Err(SpatialError::DegenerateVariance {
            context: "models::anselin_lm_diagnostics (D <= T)",
        });
    }

    let d_y = kahan_dot(&e, &wy) / sigma2;
    let d_e = kahan_dot(&e, &we) / sigma2;

    let lm_err_stat = (d_e * d_e) / t_trace;
    let lm_lag_stat = (d_y * d_y) / d_denom;
    let ratio = t_trace / d_denom;
    let rlm_err_stat = (d_e - ratio * d_y).powi(2) / (t_trace * (1.0 - ratio));
    let rlm_lag_stat = (d_y - d_e).powi(2) / (d_denom - t_trace);
    let lm_sarma_stat = rlm_lag_stat + lm_err_stat;

    Ok(AnselinLmDiagnostics {
        lm_error: make_test("LM_error", lm_err_stat, 1)?,
        lm_lag: make_test("LM_lag", lm_lag_stat, 1)?,
        rlm_error: make_test("RLM_error", rlm_err_stat, 1)?,
        rlm_lag: make_test("RLM_lag", rlm_lag_stat, 1)?,
        lm_sarma: make_test("LM_sarma", lm_sarma_stat, 2)?,
    })
}

/// Fits a Spatial Autoregressive (SAR / Spatial Lag) model by concentrated Maximum Likelihood.
pub fn fit_sar_mle(
    y: &[f64],
    x: &DenseMatrix,
    w: &SpatialWeights,
    x_names: Option<&[String]>,
    config: &SpatialMleConfig,
) -> SpatialResult<SpatialMleResult> {
    let k_x = x.ncols();
    let names = resolve_x_names(k_x, x_names)?;
    fit_sar_or_sdm_internal(SpatialModelKind::Sar, y, x, w, &names, &[], config)
}

/// Fits a Spatial Durbin Model (SDM) by concentrated Maximum Likelihood.
pub fn fit_sdm_mle(
    y: &[f64],
    x: &DenseMatrix,
    w: &SpatialWeights,
    x_names: Option<&[String]>,
    config: &SpatialMleConfig,
) -> SpatialResult<SpatialMleResult> {
    let k_x = x.ncols();
    let names = resolve_x_names(k_x, x_names)?;
    let durbin_cols = select_durbin_columns(x, &config.durbin)?;
    if durbin_cols.is_empty() {
        return Err(SpatialError::InvalidParameter {
            name: "durbin",
            detail: "SDM requires at least one non-constant covariate to spatially lag".to_string(),
        });
    }
    fit_sar_or_sdm_internal(SpatialModelKind::Sdm, y, x, w, &names, &durbin_cols, config)
}

/// Fits a Spatial Error Model (SEM) by concentrated Maximum Likelihood.
pub fn fit_sem_mle(
    y: &[f64],
    x: &DenseMatrix,
    w: &SpatialWeights,
    x_names: Option<&[String]>,
    config: &SpatialMleConfig,
) -> SpatialResult<SpatialMleResult> {
    let n = y.len();
    let k = x.ncols();
    if n != x.nrows() || n != w.n() {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("y, X, and W all having n = {}", w.n()),
            actual: format!("y={}, X={}, W={}", n, x.nrows(), w.n()),
        });
    }
    if n <= k {
        return Err(SpatialError::InsufficientSampleSize {
            required: k + 1,
            actual: n,
            context: "models::fit_sem_mle",
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(SpatialError::NonFiniteInput {
            context: "models::fit_sem_mle",
        });
    }

    let names = resolve_x_names(k, x_names)?;
    let ols = fit_ols(y, x)?;
    let engine = LogDetEngine::prepare(w, config.logdet_method, config.brent.boundary_margin)?;
    let bounds = engine.domain_bounds();
    let lo = bounds.rho_min + config.brent.boundary_margin;
    let hi = bounds.rho_max - config.brent.boundary_margin;

    let y_l = w.spmv(y)?;
    let x_l = w.lag_matrix(x)?;
    let n_f = n as f64;
    let const_term = 0.5 * n_f * ((2.0 * PI).ln() + 1.0);

    // Precompute contiguous column-major X and W X once for zero-allocation SEM profile QR.
    let x_slice = x.as_slice();
    let xl_slice = x_l.as_slice();
    let mut x_cols_flat = vec![0.0_f64; k * n];
    let mut xl_cols_flat = vec![0.0_f64; k * n];
    for r in 0..n {
        let row_off = r * k;
        for c in 0..k {
            x_cols_flat[c * n + r] = x_slice[row_off + c];
            xl_cols_flat[c * n + r] = xl_slice[row_off + c];
        }
    }

    let mut sem_ws = SemQrWorkspace::new(n, k);
    let (mut lu_ws, mut lu_vals) = engine.new_sparse_lu_workspace();
    let is_sparse_lu = matches!(config.logdet_method, LogDetMethod::SparseLu { .. });

    let mut logdet_evals = 0usize;
    let inv_ols_sse = 1.0 / ols.sse;
    let brent_res = brent_minimize_with_coarse_scan(
        |lambda| {
            let ld = if is_sparse_lu {
                engine.eval_exact_scalar_with_workspace(lambda, &mut lu_ws, &mut lu_vals)?
            } else {
                engine.eval(lambda)?.log_det
            };
            logdet_evals += 1;
            let sse = sem_ws.eval_sse(y, &y_l, &x_cols_flat, &xl_cols_flat, lambda)?;
            // Center profile objective at lambda = 0 (dropping const_term) to preserve mantissa bits near the minimum.
            Ok(0.5 * n_f * (sse * inv_ols_sse).ln() - ld)
        },
        lo,
        hi,
        &config.brent,
    )?;

    let mut lambda_hat = brent_res.x_min;
    let mut total_iters = brent_res.iterations;

    if let LogDetMethod::PaceBarryGrid {
        knots,
        polish_exact: true,
        threads,
        ..
    } = config.logdet_method
    {
        let half_step = (1.6 * (hi - lo) / (knots.saturating_sub(1).max(2) as f64)).max(2e-3);
        let tight_d = (0.04 * half_step).max(1e-4).min(0.25 * half_step);
        let t_lo = (lambda_hat - tight_d).max(lo);
        let t_hi = (lambda_hat + tight_d).min(hi);

        let num_threads = resolve_threads(threads, 3);
        let mut pts = [t_lo, lambda_hat, t_hi];
        let mut vals = [f64::INFINITY; 3];
        if num_threads >= 3 && t_lo < lambda_hat && lambda_hat < t_hi {
            let mut thread_err: Option<SpatialError> = None;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(3);
                for (idx, val_slot) in vals.iter_mut().enumerate() {
                    let lam_pt = pts[idx];
                    let eng_ref = &engine;
                    let xl_ref = &xl_cols_flat;
                    let xc_ref = &x_cols_flat;
                    let yl_ref = &y_l;
                    handles.push(s.spawn(move || -> SpatialResult<()> {
                        let (mut ws_l, mut vb_l) = eng_ref.new_sparse_lu_workspace();
                        let mut qr_l = SemQrWorkspace::new(n, k);
                        let ld = eng_ref
                            .eval_exact_scalar_with_workspace(lam_pt, &mut ws_l, &mut vb_l)?;
                        let sse = qr_l.eval_sse(y, yl_ref, xc_ref, xl_ref, lam_pt)?;
                        *val_slot = 0.5 * n_f * (sse * inv_ols_sse).ln() - ld;
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if thread_err.is_none() {
                                thread_err = Some(e);
                            }
                        }
                        Err(_) => {
                            if thread_err.is_none() {
                                thread_err = Some(SpatialError::InvalidParameter {
                                    name: "threads",
                                    detail: "worker thread panicked during SEM polish bracket"
                                        .to_string(),
                                });
                            }
                        }
                    }
                }
            });
            if let Some(err) = thread_err {
                return Err(err);
            }
            logdet_evals += 3;
        } else {
            pts = [t_lo, lambda_hat, t_hi];
            for idx in 0..3 {
                let ld =
                    engine.eval_exact_scalar_with_workspace(pts[idx], &mut lu_ws, &mut lu_vals)?;
                logdet_evals += 1;
                let sse = sem_ws.eval_sse(y, &y_l, &x_cols_flat, &xl_cols_flat, pts[idx])?;
                vals[idx] = 0.5 * n_f * (sse * inv_ols_sse).ln() - ld;
            }
        }

        let (best_pt, best_val) = if vals[0] <= vals[1] && vals[0] <= vals[2] {
            (pts[0], vals[0])
        } else if vals[2] <= vals[1] {
            (pts[2], vals[2])
        } else {
            (pts[1], vals[1])
        };

        let (p_lo, p_hi) =
            if t_lo < lambda_hat && lambda_hat < t_hi && vals[1] <= vals[0] && vals[1] <= vals[2] {
                (t_lo, t_hi)
            } else {
                (
                    (lambda_hat - half_step).max(lo),
                    (lambda_hat + half_step).min(hi),
                )
            };
        if p_lo < p_hi {
            let polish = brent_minimize(
                |lambda| {
                    let ld = engine.eval_exact_scalar_with_workspace(
                        lambda,
                        &mut lu_ws,
                        &mut lu_vals,
                    )?;
                    logdet_evals += 1;
                    let sse = sem_ws.eval_sse(y, &y_l, &x_cols_flat, &xl_cols_flat, lambda)?;
                    Ok(0.5 * n_f * (sse * inv_ols_sse).ln() - ld)
                },
                p_lo,
                p_hi,
                &config.brent,
            )?;
            if polish.f_min <= best_val {
                lambda_hat = polish.x_min;
            } else {
                lambda_hat = best_pt;
            }
            total_iters += polish.iterations;
        } else {
            lambda_hat = best_pt;
        }
    }

    // Safeguarded 1D Envelope-Theorem analytical score secant polish when exact eigenvalues
    // (real symmetric or cached n <= 400 complex) are available (reaches ~1e-14 precision).
    let allow_exact_polish = !matches!(
        config.logdet_method,
        LogDetMethod::MonteCarloTrace { .. }
            | LogDetMethod::PaceBarryGrid {
                polish_exact: false,
                ..
            }
    );
    if allow_exact_polish {
        let real_eigs = engine.exact_eigenvalues();
        let complex_eigs = if real_eigs.is_none() && n <= 400 {
            w.cached_complex_eigenvalues().ok().flatten()
        } else {
            None
        };
        if real_eigs.is_some() || complex_eigs.is_some() {
            let mut wu_buf = vec![0.0_f64; n];
            let mut eval_sem_score = |lam: f64| -> Option<(f64, f64)> {
                let (ld, tr_h, _) =
                    eval_eigen_logdet_traces(lam, real_eigs, complex_eigs.as_deref())?;
                let sse = sem_ws
                    .eval_sse(y, &y_l, &x_cols_flat, &xl_cols_flat, lam)
                    .ok()?;
                let (beta, resid) = sem_ws.extract_solution();
                wu_buf.copy_from_slice(&y_l);
                for (c, &bc) in beta.iter().enumerate() {
                    if bc != 0.0 {
                        let xl_col = &xl_cols_flat[c * n..(c + 1) * n];
                        for r in 0..n {
                            wu_buf[r] -= bc * xl_col[r];
                        }
                    }
                }
                let score = n_f * (kahan_dot(&wu_buf, &resid) / sse) - tr_h;
                let obj = 0.5 * n_f * (sse * inv_ols_sse).ln() - ld;
                if score.is_finite() && obj.is_finite() {
                    Some((obj, score))
                } else {
                    None
                }
            };

            if let Some((mut obj_cur, mut g_cur)) = eval_sem_score(lambda_hat) {
                if g_cur.abs() > 1e-11 {
                    let h = 1e-6 * (1.0 + lambda_hat.abs());
                    let lam_probe = if lambda_hat + h < hi {
                        lambda_hat + h
                    } else if lambda_hat - h > lo {
                        lambda_hat - h
                    } else {
                        lambda_hat
                    };
                    if lam_probe != lambda_hat {
                        if let Some((obj_p, g_p)) = eval_sem_score(lam_probe) {
                            let mut dg = (g_p - g_cur) / (lam_probe - lambda_hat);
                            if obj_p < obj_cur && g_p.abs() < g_cur.abs() {
                                lambda_hat = lam_probe;
                                obj_cur = obj_p;
                                g_cur = g_p;
                            }
                            for _ in 0..8 {
                                if !dg.is_finite() || dg >= 0.0 {
                                    break;
                                }
                                let step = -g_cur / dg;
                                let cand = lambda_hat + step;
                                if !cand.is_finite() || cand <= lo || cand >= hi {
                                    break;
                                }
                                let Some((obj_cand, g_cand)) = eval_sem_score(cand) else {
                                    break;
                                };
                                if obj_cand <= obj_cur + 1e-13 * (1.0 + obj_cur.abs())
                                    && g_cand.abs() < g_cur.abs()
                                {
                                    let dlam = cand - lambda_hat;
                                    dg = if dlam.abs() > 0.0 {
                                        (g_cand - g_cur) / dlam
                                    } else {
                                        break;
                                    };
                                    lambda_hat = cand;
                                    obj_cur = obj_cand;
                                    g_cur = g_cand;
                                    total_iters += 1;
                                    if step.abs() <= 1e-14 * (1.0 + lambda_hat.abs())
                                        || g_cur.abs() <= 1e-11
                                    {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let sse = sem_ws.eval_sse(y, &y_l, &x_cols_flat, &xl_cols_flat, lambda_hat)?;
    let (beta_hat, residuals) = sem_ws.extract_solution();
    let sigma2_ml = sse / n_f;
    let sigma2_dof = sse / ((n - k) as f64);

    let (log_det_final, lu_factors) = match config.logdet_method {
        LogDetMethod::MonteCarloTrace { .. } => {
            let ld = engine.eval(lambda_hat)?.log_det;
            let (_, lu) = engine.eval_exact_with_factors(lambda_hat)?;
            logdet_evals += 1;
            (ld, lu)
        }
        LogDetMethod::ExactEigen => {
            let ld = engine.eval_exact_scalar(lambda_hat)?;
            let (_, lu) = engine.eval_exact_with_factors(lambda_hat)?;
            logdet_evals += 1;
            (ld, lu)
        }
        _ => {
            let (ld, lu) = engine.eval_exact_with_factors(lambda_hat)?;
            logdet_evals += 1;
            (ld, lu)
        }
    };

    let log_lik = -const_term - 0.5 * n_f * sigma2_ml.ln() + log_det_final;

    // Asymptotic covariance of [beta..., lambda, sigma2].
    let covariance = match config.covariance {
        CovarianceMethod::ExpectedFisherExact
        | CovarianceMethod::ExpectedFisherHutchinson { .. }
        | CovarianceMethod::QmleSandwich => {
            let (tr_h, tr_h2, tr_hth, diag_h) = compute_g_traces(
                w,
                &lu_factors,
                lambda_hat,
                engine.exact_eigenvalues(),
                config.covariance,
                config.threads,
            )?;
            let t_sum = tr_h2 + tr_hth;
            let denom = t_sum - (2.0 / n_f) * tr_h * tr_h;
            if !denom.is_finite() || denom <= 0.0 {
                return Err(SpatialError::NotPositiveDefinite {
                    context: "SEM Fisher Information (lambda/sigma2 block)",
                });
            }
            let xtx_inv = sem_ws.extract_xtx_inverse()?;
            let dim = k + 2;
            let mut info_inv = DenseMatrix::zeros(dim, dim)?;
            for i in 0..k {
                for j in 0..k {
                    info_inv.set(i, j, sigma2_ml * xtx_inv.get(i, j)?)?;
                }
            }
            let var_lam = 1.0 / denom;
            let var_sig2 = (2.0 * sigma2_ml * sigma2_ml / n_f) * (t_sum / denom);
            let cov_lam_sig2 = -(2.0 * sigma2_ml * tr_h) / (n_f * denom);
            info_inv.set(k, k, var_lam)?;
            info_inv.set(k + 1, k + 1, var_sig2)?;
            info_inv.set(k, k + 1, cov_lam_sig2)?;
            info_inv.set(k + 1, k, cov_lam_sig2)?;

            if config.covariance == CovarianceMethod::QmleSandwich {
                let mut xs_data = Vec::with_capacity(n * k);
                for idx in 0..(n * k) {
                    xs_data.push(x_slice[idx] - lambda_hat * xl_slice[idx]);
                }
                let x_star = DenseMatrix::from_vec(n, k, xs_data)?;
                let mut info = DenseMatrix::zeros(dim, dim)?;
                let xst_xs = x_star.gram()?;
                let inv_s2 = 1.0 / sigma2_ml;
                for i in 0..k {
                    for j in 0..k {
                        info.set(i, j, inv_s2 * xst_xs.get(i, j)?)?;
                    }
                }
                info.set(k, k, t_sum)?;
                info.set(k, k + 1, inv_s2 * tr_h)?;
                info.set(k + 1, k, inv_s2 * tr_h)?;
                info.set(k + 1, k + 1, n_f / (2.0 * sigma2_ml * sigma2_ml))?;
                compute_qmle_sandwich(
                    &info, &info_inv, &x_star, None, &diag_h, &residuals, sigma2_ml,
                )?
            } else {
                info_inv
            }
        }
        CovarianceMethod::ObservedFdHess => {
            let mut theta = Vec::with_capacity(k + 2);
            theta.extend_from_slice(&beta_hat);
            theta.push(lambda_hat);
            theta.push(sigma2_ml);
            let neg_full_ll = |th: &[f64]| -> SpatialResult<f64> {
                let b = &th[..k];
                let lam = th[k];
                let sig2 = th[k + 1];
                if sig2 <= 0.0 {
                    return Err(SpatialError::DegenerateVariance {
                        context: "SEM ObservedFdHess",
                    });
                }
                let ld = engine.eval_exact_scalar(lam)?;
                let xb = x.matvec(b)?;
                let u: Vec<f64> = y.iter().zip(xb.iter()).map(|(&yi, &fi)| yi - fi).collect();
                let wu = w.spmv(&u)?;
                let eps: Vec<f64> = u
                    .iter()
                    .zip(wu.iter())
                    .map(|(&ui, &wui)| ui - lam * wui)
                    .collect();
                let s = kahan_dot(&eps, &eps);
                Ok(0.5 * n_f * (2.0 * PI).ln() + 0.5 * n_f * sig2.ln() - ld + s / (2.0 * sig2))
            };
            let qrt_eps = f64::EPSILON.powf(0.25);
            let mut steps: Vec<f64> = theta.iter().map(|&t| qrt_eps * t.abs().max(1.0)).collect();
            let lam_margin = (lambda_hat - bounds.rho_min).min(bounds.rho_max - lambda_hat);
            if !lam_margin.is_finite() || lam_margin <= 0.0 {
                return Err(SpatialError::NonInvertibleSpatialMatrix {
                    parameter: lambda_hat,
                    detail: "SEM estimate lies on or outside eigenvalue boundary in ObservedFdHess"
                        .to_string(),
                });
            }
            steps[k] = steps[k].min(0.25 * lam_margin);
            steps[k + 1] = steps[k + 1].min(0.25 * sigma2_ml);
            let hess = central_diff_hessian_with_steps(neg_full_ll, &theta, &steps)?;
            invert_info_matrix(&hess, "SEM ObservedFdHess")?
        }
    };

    let betas = build_coeff_estimates(&names, &beta_hat, &covariance, 0)?;
    let spatial_var = covariance.get(k, k)?;
    if !spatial_var.is_finite() || spatial_var <= 0.0 {
        return Err(SpatialError::NotPositiveDefinite {
            context: "SEM spatial parameter variance",
        });
    }
    let spatial_param_se = spatial_var.sqrt();
    let spatial_param_z = lambda_hat / spatial_param_se;
    let spatial_param_p = normal_two_sided_p(spatial_param_z)?;

    let fitted = x.matvec(&beta_hat)?;
    let pseudo_r2_corr = squared_correlation(y, &fitted);
    let pseudo_r2_nagelkerke = nagelkerke_r2(y, log_lik)?;

    let p_eff = (k + 2) as f64;
    let aic = -2.0 * log_lik + 2.0 * p_eff;
    let bic = -2.0 * log_lik + p_eff * n_f.ln();

    let lr_vs_ols = likelihood_ratio_test("LR_vs_OLS", log_lik, ols.log_lik, 1)?;
    let wald_spatial = make_test("Wald_lambda", spatial_param_z * spatial_param_z, 1)?;

    Ok(SpatialMleResult {
        kind: SpatialModelKind::Sem,
        n,
        k_x: k,
        k_wx: 0,
        spatial_param: lambda_hat,
        spatial_param_se,
        spatial_param_z,
        spatial_param_p,
        betas,
        thetas: Vec::new(),
        durbin_col_indices: Vec::new(),
        intercept_col: detect_first_constant_column(x)?,
        sigma2_ml,
        sigma2_dof,
        log_lik,
        log_lik_ols: ols.log_lik,
        aic,
        bic,
        lr_vs_ols,
        wald_spatial,
        pseudo_r2_nagelkerke,
        pseudo_r2_corr,
        pseudo_r2_full: None,
        covariance,
        fitted,
        residuals,
        iterations: total_iters,
        logdet_evals,
    })
}

/// Computes a nested Likelihood Ratio test `2 * (ll_unrestricted - ll_restricted) ~ chi^2(df)`.
pub fn likelihood_ratio_test(
    name: &'static str,
    ll_unrestricted: f64,
    ll_restricted: f64,
    df: usize,
) -> SpatialResult<TestStatistic> {
    if !ll_unrestricted.is_finite() || !ll_restricted.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "models::likelihood_ratio_test",
        });
    }
    let stat = (2.0 * (ll_unrestricted - ll_restricted)).max(0.0);
    make_test(name, stat, df)
}

fn fit_sar_or_sdm_internal(
    kind: SpatialModelKind,
    y: &[f64],
    x: &DenseMatrix,
    w: &SpatialWeights,
    x_names: &[String],
    durbin_cols: &[usize],
    config: &SpatialMleConfig,
) -> SpatialResult<SpatialMleResult> {
    let n = y.len();
    let k_x = x.ncols();
    let k_wx = durbin_cols.len();
    let p_reg = k_x + k_wx;

    if n != x.nrows() || n != w.n() {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("y, X, and W all having n = {}", w.n()),
            actual: format!("y={}, X={}, W={}", n, x.nrows(), w.n()),
        });
    }
    if n <= p_reg {
        return Err(SpatialError::InsufficientSampleSize {
            required: p_reg + 1,
            actual: n,
            context: "models::fit_sar_or_sdm",
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(SpatialError::NonFiniteInput {
            context: "models::fit_sar_or_sdm",
        });
    }

    // Build augmented design matrix Z = [X, W X*] and theta names.
    let (z_mat, theta_names) = if k_wx == 0 {
        (x.clone(), Vec::new())
    } else {
        let mut wx_cols = Vec::with_capacity(k_wx);
        let mut t_names = Vec::with_capacity(k_wx);
        for &c in durbin_cols {
            let col = x.column(c)?;
            wx_cols.push(w.spmv(&col)?);
            t_names.push(format!("W_{}", x_names[c]));
        }
        let x_slice = x.as_slice();
        let mut z_data = Vec::with_capacity(n * p_reg);
        for r in 0..n {
            z_data.extend_from_slice(&x_slice[r * k_x..(r + 1) * k_x]);
            for wx_col in &wx_cols {
                z_data.push(wx_col[r]);
            }
        }
        (DenseMatrix::from_vec(n, p_reg, z_data)?, t_names)
    };

    let ols_z = fit_ols(y, &z_mat)?;
    let qr_z = QrDecomposition::compute(&z_mat)?;
    let wy = w.spmv(y)?;

    // Auxiliary OLS regressions: y on Z and W y on Z (computed ONCE).
    let beta0 = qr_z.solve_least_squares(y)?;
    let z_beta0 = z_mat.matvec(&beta0)?;
    let e0: Vec<f64> = y
        .iter()
        .zip(z_beta0.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    let beta_l = qr_z.solve_least_squares(&wy)?;
    let z_beta_l = z_mat.matvec(&beta_l)?;
    let e_l: Vec<f64> = wy
        .iter()
        .zip(z_beta_l.iter())
        .map(|(&wyi, &fi)| wyi - fi)
        .collect();

    let e00 = kahan_dot(&e0, &e0);
    let e0l = kahan_dot(&e0, &e_l);
    let ell = kahan_dot(&e_l, &e_l);

    let sse_of_rho = |rho: f64| -> SpatialResult<f64> {
        let mut sse = e00 - 2.0 * rho * e0l + rho * rho * ell;
        if sse < 1e-8 * e00 || sse <= 0.0 {
            let mut acc = NeumaierAccumulator::new();
            for (&a, &b) in e0.iter().zip(e_l.iter()) {
                let d = a - rho * b;
                acc.add(d * d);
            }
            sse = acc.total();
        }
        if !sse.is_finite() || sse <= 0.0 {
            return Err(SpatialError::DegenerateVariance {
                context: "models::fit_sar_or_sdm (zero SSE)",
            });
        }
        Ok(sse)
    };

    let engine = LogDetEngine::prepare(w, config.logdet_method, config.brent.boundary_margin)?;
    let bounds = engine.domain_bounds();
    let lo = bounds.rho_min + config.brent.boundary_margin;
    let hi = bounds.rho_max - config.brent.boundary_margin;

    let n_f = n as f64;
    let const_term = 0.5 * n_f * ((2.0 * PI).ln() + 1.0);
    let mut logdet_evals = 0usize;
    let (mut lu_ws, mut lu_vals) = engine.new_sparse_lu_workspace();
    let is_sparse_lu = matches!(config.logdet_method, LogDetMethod::SparseLu { .. });

    let inv_e00 = 1.0 / e00;
    let brent_res = brent_minimize_with_coarse_scan(
        |rho| {
            let ld = if is_sparse_lu {
                engine.eval_exact_scalar_with_workspace(rho, &mut lu_ws, &mut lu_vals)?
            } else {
                engine.eval(rho)?.log_det
            };
            logdet_evals += 1;
            let sse = sse_of_rho(rho)?;
            // Center profile objective at rho = 0 (dropping const_term) to preserve mantissa bits near the minimum.
            Ok(0.5 * n_f * (sse * inv_e00).ln() - ld)
        },
        lo,
        hi,
        &config.brent,
    )?;

    let mut rho_hat = brent_res.x_min;
    let mut total_iters = brent_res.iterations;

    // Exact Sparse LU polish pass after Pace-Barry spline search (tight parallel bracket + zero inner allocations).
    if let LogDetMethod::PaceBarryGrid {
        knots,
        polish_exact: true,
        threads,
        ..
    } = config.logdet_method
    {
        let half_step = (1.6 * (hi - lo) / (knots.saturating_sub(1).max(2) as f64)).max(2e-3);
        let tight_d = (0.04 * half_step).max(1e-4).min(0.25 * half_step);
        let t_lo = (rho_hat - tight_d).max(lo);
        let t_hi = (rho_hat + tight_d).min(hi);

        let num_threads = resolve_threads(threads, 3);
        let pts = [t_lo, rho_hat, t_hi];
        let mut vals = [f64::INFINITY; 3];
        if num_threads >= 3 && t_lo < rho_hat && rho_hat < t_hi {
            let mut thread_err: Option<SpatialError> = None;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(3);
                for (idx, val_slot) in vals.iter_mut().enumerate() {
                    let rho_pt = pts[idx];
                    let eng_ref = &engine;
                    let sse_fn = &sse_of_rho;
                    handles.push(s.spawn(move || -> SpatialResult<()> {
                        let (mut ws_l, mut vb_l) = eng_ref.new_sparse_lu_workspace();
                        let ld = eng_ref
                            .eval_exact_scalar_with_workspace(rho_pt, &mut ws_l, &mut vb_l)?;
                        let sse = sse_fn(rho_pt)?;
                        *val_slot = 0.5 * n_f * (sse * inv_e00).ln() - ld;
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if thread_err.is_none() {
                                thread_err = Some(e);
                            }
                        }
                        Err(_) => {
                            if thread_err.is_none() {
                                thread_err = Some(SpatialError::InvalidParameter {
                                    name: "threads",
                                    detail: "worker thread panicked during SAR/SDM polish bracket"
                                        .to_string(),
                                });
                            }
                        }
                    }
                }
            });
            if let Some(err) = thread_err {
                return Err(err);
            }
            logdet_evals += 3;
        } else {
            for idx in 0..3 {
                let ld =
                    engine.eval_exact_scalar_with_workspace(pts[idx], &mut lu_ws, &mut lu_vals)?;
                logdet_evals += 1;
                let sse = sse_of_rho(pts[idx])?;
                vals[idx] = 0.5 * n_f * (sse * inv_e00).ln() - ld;
            }
        }

        let (best_pt, best_val) = if vals[0] <= vals[1] && vals[0] <= vals[2] {
            (pts[0], vals[0])
        } else if vals[2] <= vals[1] {
            (pts[2], vals[2])
        } else {
            (pts[1], vals[1])
        };

        let (p_lo, p_hi) =
            if t_lo < rho_hat && rho_hat < t_hi && vals[1] <= vals[0] && vals[1] <= vals[2] {
                (t_lo, t_hi)
            } else {
                ((rho_hat - half_step).max(lo), (rho_hat + half_step).min(hi))
            };
        if p_lo < p_hi {
            let polish = brent_minimize(
                |rho| {
                    let ld =
                        engine.eval_exact_scalar_with_workspace(rho, &mut lu_ws, &mut lu_vals)?;
                    logdet_evals += 1;
                    let sse = sse_of_rho(rho)?;
                    Ok(0.5 * n_f * (sse * inv_e00).ln() - ld)
                },
                p_lo,
                p_hi,
                &config.brent,
            )?;
            if polish.f_min <= best_val {
                rho_hat = polish.x_min;
            } else {
                rho_hat = best_pt;
            }
            total_iters += polish.iterations;
        } else {
            rho_hat = best_pt;
        }
    }

    // Safeguarded 1D analytical Newton polish when exact eigenvalues (real symmetric or cached
    // n <= 400 complex) are available (reaches ~1e-14 precision in O(n)).
    let allow_exact_polish = !matches!(
        config.logdet_method,
        LogDetMethod::MonteCarloTrace { .. }
            | LogDetMethod::PaceBarryGrid {
                polish_exact: false,
                ..
            }
    );
    if allow_exact_polish {
        let real_eigs = engine.exact_eigenvalues();
        let complex_eigs = if real_eigs.is_none() && n <= 400 {
            w.cached_complex_eigenvalues().ok().flatten()
        } else {
            None
        };
        if real_eigs.is_some() || complex_eigs.is_some() {
            for _ in 0..8 {
                let Ok(sse_cur) = sse_of_rho(rho_hat) else {
                    break;
                };
                let Some((ld_cur, tr_g, tr_g2)) =
                    eval_eigen_logdet_traces(rho_hat, real_eigs, complex_eigs.as_deref())
                else {
                    break;
                };
                let diff_num = e0l - rho_hat * ell;
                let grad = n_f * (diff_num / sse_cur) - tr_g;
                let hess = n_f
                    * ((-ell * sse_cur + 2.0 * diff_num * diff_num) / (sse_cur * sse_cur))
                    - tr_g2;
                if !grad.is_finite() || !hess.is_finite() || hess >= 0.0 {
                    break;
                }
                let step = -grad / hess;
                let cand = rho_hat + step;
                if !cand.is_finite() || cand <= lo || cand >= hi {
                    break;
                }
                if let (Ok(sse_cand), Some((ld_cand, _, _))) = (
                    sse_of_rho(cand),
                    eval_eigen_logdet_traces(cand, real_eigs, complex_eigs.as_deref()),
                ) {
                    let obj_cur = 0.5 * n_f * (sse_cur * inv_e00).ln() - ld_cur;
                    let obj_cand = 0.5 * n_f * (sse_cand * inv_e00).ln() - ld_cand;
                    if obj_cand <= obj_cur + 1e-13 * (1.0 + obj_cur.abs()) {
                        rho_hat = cand;
                        total_iters += 1;
                        if step.abs() <= 1e-14 * (1.0 + rho_hat.abs()) {
                            break;
                        }
                        continue;
                    }
                }
                break;
            }
        }
    }

    let gamma_hat: Vec<f64> = beta0
        .iter()
        .zip(beta_l.iter())
        .map(|(&b0, &bl)| b0 - rho_hat * bl)
        .collect();
    let z_gamma = z_mat.matvec(&gamma_hat)?;
    let residuals: Vec<f64> = (0..n)
        .map(|i| y[i] - rho_hat * wy[i] - z_gamma[i])
        .collect();
    let sse = kahan_dot(&residuals, &residuals);
    if !sse.is_finite() || sse <= 0.0 {
        return Err(SpatialError::DegenerateVariance {
            context: "models::fit_sar_or_sdm (zero MLE SSE)",
        });
    }
    let sigma2_ml = sse / n_f;
    let sigma2_dof = sse / ((n - p_reg) as f64);

    let (log_det_final, lu_factors) = match config.logdet_method {
        LogDetMethod::MonteCarloTrace { .. } => {
            let ld = engine.eval(rho_hat)?.log_det;
            let (_, lu) = engine.eval_exact_with_factors(rho_hat)?;
            logdet_evals += 1;
            (ld, lu)
        }
        LogDetMethod::ExactEigen => {
            let ld = engine.eval_exact_scalar(rho_hat)?;
            let (_, lu) = engine.eval_exact_with_factors(rho_hat)?;
            logdet_evals += 1;
            (ld, lu)
        }
        _ => {
            let (ld, lu) = engine.eval_exact_with_factors(rho_hat)?;
            logdet_evals += 1;
            (ld, lu)
        }
    };

    let log_lik = -const_term - 0.5 * n_f * sigma2_ml.ln() + log_det_final;

    // Reduced-form fitted values y_hat_RF = A(rho_hat)^{-1} Z gamma_hat.
    let fitted = lu_factors.solve(&z_gamma)?;
    let y_full: Vec<f64> = (0..n).map(|i| rho_hat * wy[i] + z_gamma[i]).collect();

    // Asymptotic covariance of [beta..., (theta...), rho, sigma2].
    let covariance = match config.covariance {
        CovarianceMethod::ExpectedFisherExact
        | CovarianceMethod::ExpectedFisherHutchinson { .. }
        | CovarianceMethod::QmleSandwich => {
            let (tr_g, tr_g2, tr_gtg, diag_g) = compute_g_traces(
                w,
                &lu_factors,
                rho_hat,
                engine.exact_eigenvalues(),
                config.covariance,
                config.threads,
            )?;
            let mu_l = w.spmv(&fitted)?;
            let ztz = z_mat.gram()?;
            let zt_mul = z_mat.matvec_transpose(&mu_l)?;
            let mul_sq = kahan_dot(&mu_l, &mu_l);

            let dim = p_reg + 2;
            let inv_s2 = 1.0 / sigma2_ml;
            let mut info = DenseMatrix::zeros(dim, dim)?;
            for (i, &zt_m_i) in zt_mul.iter().enumerate() {
                for j in 0..p_reg {
                    info.set(i, j, inv_s2 * ztz.get(i, j)?)?;
                }
                let cross = inv_s2 * zt_m_i;
                info.set(i, p_reg, cross)?;
                info.set(p_reg, i, cross)?;
            }
            info.set(p_reg, p_reg, tr_g2 + tr_gtg + inv_s2 * mul_sq)?;
            let rho_s2 = inv_s2 * tr_g;
            info.set(p_reg, p_reg + 1, rho_s2)?;
            info.set(p_reg + 1, p_reg, rho_s2)?;
            info.set(p_reg + 1, p_reg + 1, n_f / (2.0 * sigma2_ml * sigma2_ml))?;

            let info_inv = invert_info_matrix(&info, "SAR/SDM Fisher Information")?;
            if config.covariance == CovarianceMethod::QmleSandwich {
                compute_qmle_sandwich(
                    &info,
                    &info_inv,
                    &z_mat,
                    Some(&mu_l),
                    &diag_g,
                    &residuals,
                    sigma2_ml,
                )?
            } else {
                info_inv
            }
        }
        CovarianceMethod::ObservedFdHess => {
            let mut theta = Vec::with_capacity(p_reg + 2);
            theta.extend_from_slice(&gamma_hat);
            theta.push(rho_hat);
            theta.push(sigma2_ml);
            let neg_full_ll = |th: &[f64]| -> SpatialResult<f64> {
                let g = &th[..p_reg];
                let rho = th[p_reg];
                let sig2 = th[p_reg + 1];
                if sig2 <= 0.0 {
                    return Err(SpatialError::DegenerateVariance {
                        context: "SAR/SDM ObservedFdHess",
                    });
                }
                let ld = engine.eval_exact_scalar(rho)?;
                let zg = z_mat.matvec(g)?;
                let eps: Vec<f64> = (0..n).map(|i| y[i] - rho * wy[i] - zg[i]).collect();
                let s = kahan_dot(&eps, &eps);
                Ok(0.5 * n_f * (2.0 * PI).ln() + 0.5 * n_f * sig2.ln() - ld + s / (2.0 * sig2))
            };
            let qrt_eps = f64::EPSILON.powf(0.25);
            let mut steps: Vec<f64> = theta.iter().map(|&t| qrt_eps * t.abs().max(1.0)).collect();
            let rho_margin = (rho_hat - bounds.rho_min).min(bounds.rho_max - rho_hat);
            if !rho_margin.is_finite() || rho_margin <= 0.0 {
                return Err(SpatialError::NonInvertibleSpatialMatrix {
                    parameter: rho_hat,
                    detail:
                        "SAR/SDM estimate lies on or outside eigenvalue boundary in ObservedFdHess"
                            .to_string(),
                });
            }
            steps[p_reg] = steps[p_reg].min(0.25 * rho_margin);
            steps[p_reg + 1] = steps[p_reg + 1].min(0.25 * sigma2_ml);
            let hess = central_diff_hessian_with_steps(neg_full_ll, &theta, &steps)?;
            invert_info_matrix(&hess, "SAR/SDM ObservedFdHess")?
        }
    };

    let betas = build_coeff_estimates(x_names, &gamma_hat[..k_x], &covariance, 0)?;
    let thetas = if k_wx > 0 {
        build_coeff_estimates(&theta_names, &gamma_hat[k_x..], &covariance, k_x)?
    } else {
        Vec::new()
    };

    let spatial_var = covariance.get(p_reg, p_reg)?;
    if !spatial_var.is_finite() || spatial_var <= 0.0 {
        return Err(SpatialError::NotPositiveDefinite {
            context: "SAR/SDM spatial parameter variance",
        });
    }
    let spatial_param_se = spatial_var.sqrt();
    let spatial_param_z = rho_hat / spatial_param_se;
    let spatial_param_p = normal_two_sided_p(spatial_param_z)?;

    let pseudo_r2_corr = squared_correlation(y, &fitted);
    let pseudo_r2_full = Some(squared_correlation(y, &y_full));
    let pseudo_r2_nagelkerke = nagelkerke_r2(y, log_lik)?;

    let p_eff = (p_reg + 2) as f64;
    let aic = -2.0 * log_lik + 2.0 * p_eff;
    let bic = -2.0 * log_lik + p_eff * n_f.ln();

    let lr_vs_ols = likelihood_ratio_test("LR_vs_OLS", log_lik, ols_z.log_lik, 1)?;
    let wald_spatial = make_test("Wald_rho", spatial_param_z * spatial_param_z, 1)?;

    Ok(SpatialMleResult {
        kind,
        n,
        k_x,
        k_wx,
        spatial_param: rho_hat,
        spatial_param_se,
        spatial_param_z,
        spatial_param_p,
        betas,
        thetas,
        durbin_col_indices: durbin_cols.to_vec(),
        intercept_col: detect_first_constant_column(x)?,
        sigma2_ml,
        sigma2_dof,
        log_lik,
        log_lik_ols: ols_z.log_lik,
        aic,
        bic,
        lr_vs_ols,
        wald_spatial,
        pseudo_r2_nagelkerke,
        pseudo_r2_corr,
        pseudo_r2_full,
        covariance,
        fitted,
        residuals,
        iterations: total_iters,
        logdet_evals,
    })
}

/// Computes `(tr(G), tr(G^2), tr(G^T G), diag(G))` for `G = W (I - psi W)^{-1}`.
fn compute_g_traces(
    w: &SpatialWeights,
    lu: &SparseLuFactors,
    psi: f64,
    exact_eigs: Option<&[f64]>,
    cov_method: CovarianceMethod,
    threads: Option<usize>,
) -> SpatialResult<(f64, f64, f64, Vec<f64>)> {
    let n = w.n();

    match cov_method {
        CovarianceMethod::ExpectedFisherHutchinson { probes, seed } => {
            if probes == 0 {
                return Err(SpatialError::InvalidParameter {
                    name: "probes",
                    detail: "Hutchinson trace probes must be >= 1".to_string(),
                });
            }
            let num_threads = resolve_threads(threads, probes);
            let chunk_size = probes.div_ceil(num_threads);
            let mut results = vec![(0.0_f64, 0.0_f64, 0.0_f64); probes];
            let mut thread_err: Option<SpatialError> = None;

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_threads);
                for (chunk_idx, chunk) in results.chunks_mut(chunk_size).enumerate() {
                    let start_p = chunk_idx * chunk_size;
                    handles.push(s.spawn(move || -> SpatialResult<()> {
                        let mut v = vec![0.0_f64; n];
                        let mut work = vec![0.0_f64; n];
                        let mut z1 = vec![0.0_f64; n];
                        let mut gv = vec![0.0_f64; n];
                        let mut z2 = vec![0.0_f64; n];
                        let mut g2v = vec![0.0_f64; n];
                        for (offset, slot) in chunk.iter_mut().enumerate() {
                            let mut rng = derive_task_rng(seed, (start_p + offset) as u64);
                            for x in &mut v {
                                *x = rng.next_rademacher();
                            }
                            lu.solve_into(&v, &mut work, &mut z1)?;
                            w.spmv_into(&z1, &mut gv)?;
                            lu.solve_into(&gv, &mut work, &mut z2)?;
                            w.spmv_into(&z2, &mut g2v)?;
                            *slot = (kahan_dot(&v, &gv), kahan_dot(&v, &g2v), kahan_dot(&gv, &gv));
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if thread_err.is_none() {
                                thread_err = Some(e);
                            }
                        }
                        Err(_) => {
                            if thread_err.is_none() {
                                thread_err = Some(SpatialError::InvalidParameter {
                                    name: "threads",
                                    detail: "worker thread panicked during Fisher trace estimation"
                                        .to_string(),
                                });
                            }
                        }
                    }
                }
            });
            if let Some(err) = thread_err {
                return Err(err);
            }
            let pf = probes as f64;
            let mut acc_g = NeumaierAccumulator::new();
            let mut acc_g2 = NeumaierAccumulator::new();
            let mut acc_gtg = NeumaierAccumulator::new();
            for &(g, g2, gtg) in &results {
                acc_g.add(g);
                acc_g2.add(g2);
                acc_gtg.add(gtg);
            }
            let tr_g = acc_g.total() / pf;
            let tr_g2 = acc_g2.total() / pf;
            let tr_gtg = acc_gtg.total() / pf;
            Ok((tr_g, tr_g2, tr_gtg, vec![tr_g / (n as f64); n]))
        }
        CovarianceMethod::ExpectedFisherExact
        | CovarianceMethod::ObservedFdHess
        | CovarianceMethod::QmleSandwich => {
            // Fast O(n) exact path ONLY when W is literally symmetric (W == W^T), eigenvalues are known,
            // and diagonal of G is not explicitly required by QmleSandwich.
            let summary = w.summary()?;
            if summary.is_symmetric && cov_method != CovarianceMethod::QmleSandwich {
                if let Some(eigs) = exact_eigs {
                    let mut g1 = NeumaierAccumulator::new();
                    let mut g2 = NeumaierAccumulator::new();
                    for &om in eigs {
                        let ratio = om / (1.0 - psi * om);
                        g1.add(ratio);
                        g2.add(ratio * ratio);
                    }
                    let tr_g = g1.total();
                    let tr_g2 = g2.total();
                    return Ok((tr_g, tr_g2, tr_g2, vec![tr_g / (n as f64); n]));
                }
            }

            // General exact parallel 8-wide SIMD batched trace evaluation grouped by pivot order `k`
            // so forward `L` solves start directly at `start_k` (~50% fewer FLOPs on average).
            let need_row_solve = exact_eigs.is_none();
            let num_threads = resolve_threads(threads, n.div_ceil(8));
            let blocks_per_thread = n.div_ceil(8).div_ceil(num_threads);
            let chunk_size = (blocks_per_thread * 8).max(8);
            let mut per_col = vec![(0usize, 0.0_f64, 0.0_f64, 0.0_f64); n];
            let w_row_ptr = w.row_ptr();
            let w_col_idx = w.col_idx();
            let w_values = w.values();
            let mut thread_err: Option<SpatialError> = None;

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_threads);
                for (chunk_idx, chunk) in per_col.chunks_mut(chunk_size).enumerate() {
                    let start_k = chunk_idx * chunk_size;
                    handles.push(s.spawn(move || -> SpatialResult<()> {
                        let mut work = vec![[0.0_f64; 8]; n];
                        let mut z_block = vec![[0.0_f64; 8]; n];
                        let mut g_block = vec![[0.0_f64; 8]; n];
                        let mut r_block = if need_row_solve {
                            vec![[0.0_f64; 8]; n]
                        } else {
                            Vec::new()
                        };
                        let mut old_cols = [0usize; 8];

                        let chunk_len = chunk.len();
                        let mut offset = 0usize;
                        while offset < chunk_len {
                            let count = (chunk_len - offset).min(8);
                            let block_k = start_k + offset;
                            for (lane, slot) in old_cols[..count].iter_mut().enumerate() {
                                *slot = lu.sym_perm[lu.row_perm[block_k + lane]];
                            }
                            lu.solve_unit_pivot_block8(block_k, count, &mut work, &mut z_block);
                            w.spmv_block8(&z_block, &mut g_block);
                            if need_row_solve {
                                lu.solve_transpose_csr_row_list_block8(
                                    w_row_ptr,
                                    w_col_idx,
                                    w_values,
                                    &old_cols[..count],
                                    &mut work,
                                    &mut r_block,
                                );
                            }

                            let mut norm_acc = [NeumaierAccumulator::new(); 8];
                            let mut g2_acc = [NeumaierAccumulator::new(); 8];
                            if need_row_solve {
                                for (gi, ri) in g_block.iter().zip(r_block.iter()) {
                                    for lane in 0..count {
                                        norm_acc[lane].add(gi[lane] * gi[lane]);
                                        g2_acc[lane].add(gi[lane] * ri[lane]);
                                    }
                                }
                            } else {
                                for gi in &g_block {
                                    for lane in 0..count {
                                        norm_acc[lane].add(gi[lane] * gi[lane]);
                                    }
                                }
                            }

                            for lane in 0..count {
                                let old_j = old_cols[lane];
                                chunk[offset + lane] = (
                                    old_j,
                                    g_block[old_j][lane],
                                    g2_acc[lane].total(),
                                    norm_acc[lane].total(),
                                );
                            }
                            offset += count;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if thread_err.is_none() {
                                thread_err = Some(e);
                            }
                        }
                        Err(_) => {
                            if thread_err.is_none() {
                                thread_err = Some(SpatialError::InvalidParameter {
                                    name: "threads",
                                    detail: "worker thread panicked during exact Fisher traces"
                                        .to_string(),
                                });
                            }
                        }
                    }
                }
            });
            if let Some(err) = thread_err {
                return Err(err);
            }

            let mut diag_g = vec![0.0_f64; n];
            let mut acc_gtg = NeumaierAccumulator::new();
            let mut acc_g2 = NeumaierAccumulator::new();
            for &(old_j, d_jj, g2_jj, norm_sq) in &per_col {
                diag_g[old_j] = d_jj;
                acc_g2.add(g2_jj);
                acc_gtg.add(norm_sq);
            }
            let tr_gtg = acc_gtg.total();
            let (tr_g, tr_g2) = if let Some(eigs) = exact_eigs {
                let mut g1 = NeumaierAccumulator::new();
                let mut g2 = NeumaierAccumulator::new();
                for &om in eigs {
                    let ratio = om / (1.0 - psi * om);
                    g1.add(ratio);
                    g2.add(ratio * ratio);
                }
                (g1.total(), g2.total())
            } else {
                (kahan_sum(&diag_g), acc_g2.total())
            };

            Ok((tr_g, tr_g2, tr_gtg, diag_g))
        }
    }
}

/// Computes Lee (2004, Econometrica) QMLE non-normality robust sandwich covariance `I^{-1} (I + Omega) I^{-1}`.
fn compute_qmle_sandwich(
    info: &DenseMatrix,
    info_inv: &DenseMatrix,
    reg_mat: &DenseMatrix,
    mu_l: Option<&[f64]>,
    diag_g: &[f64],
    residuals: &[f64],
    sigma2: f64,
) -> SpatialResult<DenseMatrix> {
    let n = residuals.len();
    let n_f = n as f64;
    let p_reg = reg_mat.ncols();
    let dim = p_reg + 2;

    let mut e3_acc = NeumaierAccumulator::new();
    let mut e4_acc = NeumaierAccumulator::new();
    for &e in residuals {
        let e2 = e * e;
        e3_acc.add(e2 * e);
        e4_acc.add(e2 * e2);
    }
    let mu3 = e3_acc.total() / n_f;
    let mu4 = e4_acc.total() / n_f;
    let s4 = sigma2 * sigma2;
    let gamma1_s3 = mu3; // mu_3
    let gamma2 = (mu4 / s4) - 3.0; // excess kurtosis

    let ones = vec![1.0_f64; n];
    let zt_g = reg_mat.matvec_transpose(diag_g)?;
    let zt_ones = reg_mat.matvec_transpose(&ones)?;
    let g_sq = kahan_dot(diag_g, diag_g);
    let tr_g = kahan_sum(diag_g);
    let mul_ones = mu_l.map_or(0.0, kahan_sum);

    // Build J = I + Omega (score outer-product expectation under non-normal disturbances).
    let mut j_mat = info.clone();

    // Cov(d ell / d gamma, d ell / d psi) += (mu3 / sigma^4) * Z^T diag(G)
    for r in 0..p_reg {
        let add_r_psi = (gamma1_s3 / s4) * zt_g[r];
        let v1 = j_mat.get(r, p_reg)? + add_r_psi;
        j_mat.set(r, p_reg, v1)?;
        j_mat.set(p_reg, r, v1)?;

        // Cov(d ell / d gamma, d ell / d sigma2) += (mu3 / (2 * sigma^6)) * Z^T 1
        let add_r_s2 = (gamma1_s3 / (2.0 * s4 * sigma2)) * zt_ones[r];
        let v2 = j_mat.get(r, p_reg + 1)? + add_r_s2;
        j_mat.set(r, p_reg + 1, v2)?;
        j_mat.set(p_reg + 1, r, v2)?;
    }

    // Var(d ell / d psi) += gamma2 * sum_i G_{ii}^2 + (2 * mu3 / sigma^4) * mu_L^T diag(G)
    let mul_g = mu_l.map_or(0.0, |ml| kahan_dot(ml, diag_g));
    let v_psi = j_mat.get(p_reg, p_reg)? + gamma2 * g_sq + (2.0 * gamma1_s3 / s4) * mul_g;
    j_mat.set(p_reg, p_reg, v_psi)?;

    // Cov(d ell / d psi, d ell / d sigma2) += (gamma2 / (2 * sigma^2)) * tr(G) + (mu3 / (2 * sigma^6)) * mu_L^T 1
    let add_psi_s2 =
        (gamma2 / (2.0 * sigma2)) * tr_g + (gamma1_s3 / (2.0 * s4 * sigma2)) * mul_ones;
    let v_psi_s2 = j_mat.get(p_reg, p_reg + 1)? + add_psi_s2;
    j_mat.set(p_reg, p_reg + 1, v_psi_s2)?;
    j_mat.set(p_reg + 1, p_reg, v_psi_s2)?;

    // Var(d ell / d sigma2) += n * gamma2 / (4 * sigma^4)
    let v_s2 = j_mat.get(p_reg + 1, p_reg + 1)? + (n_f * gamma2) / (4.0 * s4);
    j_mat.set(p_reg + 1, p_reg + 1, v_s2)?;

    let sand = info_inv.matmul(&j_mat)?.matmul(info_inv)?;
    // Symmetrize and verify positive diagonals (falling back to Fisher inverse if small-sample kurtosis underflows).
    let mut out = DenseMatrix::zeros(dim, dim)?;
    for i in 0..dim {
        let d = sand.get(i, i)?;
        if !d.is_finite() || d <= 0.0 {
            return Ok(info_inv.clone());
        }
        out.set(i, i, d)?;
        for j in (i + 1)..dim {
            let avg = 0.5 * (sand.get(i, j)? + sand.get(j, i)?);
            out.set(i, j, avg)?;
            out.set(j, i, avg)?;
        }
    }
    Ok(out)
}

fn invert_info_matrix(info: &DenseMatrix, context: &'static str) -> SpatialResult<DenseMatrix> {
    // Symmetric diagonal equilibration: invert S = D^{-1} I D^{-1} with unit diagonal so
    // arbitrary scaling of y or X (e.g., raw dollars ~ 1e9) never causes false singularity.
    let n = info.nrows();
    if n == 0 || info.ncols() != n {
        return Err(SpatialError::NotPositiveDefinite { context });
    }
    let mut inv_sqrt_d = vec![0.0_f64; n];
    for (i, slot) in inv_sqrt_d.iter_mut().enumerate() {
        let diag = info.get(i, i)?;
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SpatialError::NotPositiveDefinite { context });
        }
        *slot = 1.0 / diag.sqrt();
    }

    let mut scaled = DenseMatrix::zeros(n, n)?;
    for (i, &si) in inv_sqrt_d.iter().enumerate() {
        scaled.set(i, i, 1.0)?;
        for (j, &sj) in inv_sqrt_d.iter().enumerate().skip(i + 1) {
            let avg = 0.5 * (info.get(i, j)? + info.get(j, i)?) * si * sj;
            scaled.set(i, j, avg)?;
            scaled.set(j, i, avg)?;
        }
    }

    let scaled_inv = if let Ok(chol) = CholeskyDecomposition::compute(&scaled) {
        chol.inverse()?
    } else {
        // Verify positive definiteness via exact symmetric eigenvalues before any LU fallback so
        // an indefinite ObservedFdHess saddle point is rejected rather than silently inverted.
        let eig = SymmetricEigen::eigenvalues_only(&scaled)
            .map_err(|_| SpatialError::NotPositiveDefinite { context })?;
        if eig.eigenvalues.first().copied().unwrap_or(0.0) <= 0.0 {
            return Err(SpatialError::NotPositiveDefinite { context });
        }
        let lu =
            DenseLu::compute(&scaled).map_err(|_| SpatialError::NotPositiveDefinite { context })?;
        lu.inverse()?
    };

    let mut sym = DenseMatrix::zeros(n, n)?;
    for (i, &si) in inv_sqrt_d.iter().enumerate() {
        let d = scaled_inv.get(i, i)? * si * si;
        if !d.is_finite() || d <= 0.0 {
            return Err(SpatialError::NotPositiveDefinite { context });
        }
        sym.set(i, i, d)?;
        for (j, &sj) in inv_sqrt_d.iter().enumerate().skip(i + 1) {
            let avg = 0.5 * (scaled_inv.get(i, j)? + scaled_inv.get(j, i)?) * si * sj;
            sym.set(i, j, avg)?;
            sym.set(j, i, avg)?;
        }
    }
    Ok(sym)
}

/// Evaluates exact `(ln det(I - psi W), tr(G), tr(G^2))` from cached real or complex eigenvalues.
fn eval_eigen_logdet_traces(
    psi: f64,
    real_eigs: Option<&[f64]>,
    complex_eigs: Option<&[ComplexEigenvalue]>,
) -> Option<(f64, f64, f64)> {
    if let Some(eigs) = real_eigs {
        let mut ld_acc = NeumaierAccumulator::new();
        let mut g1_acc = NeumaierAccumulator::new();
        let mut g2_acc = NeumaierAccumulator::new();
        for &om in eigs {
            let denom = 1.0 - psi * om;
            if denom <= 0.0 || !denom.is_finite() {
                return None;
            }
            ld_acc.add(denom.ln());
            let r = om / denom;
            g1_acc.add(r);
            g2_acc.add(r * r);
        }
        return Some((ld_acc.total(), g1_acc.total(), g2_acc.total()));
    }
    if let Some(eigs) = complex_eigs {
        let mut ld_acc = NeumaierAccumulator::new();
        let mut g1_acc = NeumaierAccumulator::new();
        let mut g2_acc = NeumaierAccumulator::new();
        for ev in eigs {
            let a = ev.re;
            let b = ev.im;
            let om_ra = 1.0 - psi * a;
            let rb = psi * b;
            if b.abs() <= 1e-10 * (1.0 + a.abs()) && om_ra <= 0.0 {
                return None;
            }
            let den = om_ra * om_ra + rb * rb;
            if den <= 0.0 || !den.is_finite() {
                return None;
            }
            ld_acc.add(0.5 * den.ln());
            let r_re = (a - psi * (a * a + b * b)) / den;
            let r_im = b / den;
            g1_acc.add(r_re);
            g2_acc.add(r_re * r_re - r_im * r_im);
        }
        return Some((ld_acc.total(), g1_acc.total(), g2_acc.total()));
    }
    None
}

fn build_coeff_estimates(
    names: &[String],
    estimates: &[f64],
    covariance: &DenseMatrix,
    offset: usize,
) -> SpatialResult<Vec<CoefficientEstimate>> {
    let mut out = Vec::with_capacity(estimates.len());
    for (i, (&est, name)) in estimates.iter().zip(names.iter()).enumerate() {
        let var = covariance.get(offset + i, offset + i)?;
        if !var.is_finite() || var <= 0.0 {
            return Err(SpatialError::NotPositiveDefinite {
                context: "coefficient covariance diagonal",
            });
        }
        let se = var.sqrt();
        let z = est / se;
        let p = normal_two_sided_p(z)?;
        out.push(CoefficientEstimate {
            name: name.clone(),
            estimate: est,
            std_error: se,
            z_stat: z,
            p_value: p,
        });
    }
    Ok(out)
}

fn resolve_x_names(k: usize, x_names: Option<&[String]>) -> SpatialResult<Vec<String>> {
    match x_names {
        Some(names) => {
            if names.len() != k {
                return Err(SpatialError::DimensionMismatch {
                    expected: format!("{k} column names"),
                    actual: format!("{} column names", names.len()),
                });
            }
            Ok(names.to_vec())
        }
        None => Ok((0..k).map(|i| format!("x{i}")).collect()),
    }
}

fn select_durbin_columns(x: &DenseMatrix, spec: &DurbinSpec) -> SpatialResult<Vec<usize>> {
    let k = x.ncols();
    match spec {
        DurbinSpec::AllNonConstant => {
            let mut cols = Vec::new();
            for c in 0..k {
                let col = x.column(c)?;
                let mut min_v = f64::INFINITY;
                let mut max_v = f64::NEG_INFINITY;
                for &v in &col {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
                let scale = 1.0 + min_v.abs().max(max_v.abs());
                if (max_v - min_v) > 1e-12 * scale {
                    cols.push(c);
                }
            }
            Ok(cols)
        }
        DurbinSpec::Columns(indices) => {
            let mut seen = vec![false; k];
            let mut cols = Vec::with_capacity(indices.len());
            for &c in indices {
                if c >= k {
                    return Err(SpatialError::DimensionMismatch {
                        expected: format!("column index < {k}"),
                        actual: format!("{c}"),
                    });
                }
                if seen[c] {
                    return Err(SpatialError::InvalidParameter {
                        name: "durbin",
                        detail: format!("duplicate Durbin column index {c}"),
                    });
                }
                seen[c] = true;
                cols.push(c);
            }
            Ok(cols)
        }
    }
}

fn make_test(name: &'static str, statistic: f64, df: usize) -> SpatialResult<TestStatistic> {
    if !statistic.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "models::make_test",
        });
    }
    let clean = statistic.max(0.0);
    let p_value = chi2_survival_p(clean, df)?;
    Ok(TestStatistic {
        name,
        statistic: clean,
        df,
        p_value,
    })
}

fn squared_correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 || b.len() != n {
        return 0.0;
    }
    let nf = n as f64;
    let ma = kahan_sum(a) / nf;
    let mb = kahan_sum(b) / nf;
    let za: Vec<f64> = a.iter().map(|&x| x - ma).collect();
    let zb: Vec<f64> = b.iter().map(|&x| x - mb).collect();
    let va = kahan_dot(&za, &za);
    let vb = kahan_dot(&zb, &zb);
    if va <= 0.0 || vb <= 0.0 {
        return 0.0;
    }
    let cov = kahan_dot(&za, &zb);
    let r = cov / (va * vb).sqrt();
    (r * r).clamp(0.0, 1.0)
}

fn nagelkerke_r2(y: &[f64], log_lik: f64) -> SpatialResult<f64> {
    let n_f = y.len() as f64;
    let mean = kahan_sum(y) / n_f;
    let z: Vec<f64> = y.iter().map(|&v| v - mean).collect();
    let tss = kahan_dot(&z, &z);
    if tss <= 0.0 || !tss.is_finite() {
        return Err(SpatialError::ConstantVariable {
            context: "models::nagelkerke_r2",
        });
    }
    let ll_null = -0.5 * n_f * ((2.0 * PI).ln() + 1.0 + (tss / n_f).ln());
    Ok(-(-(2.0 / n_f) * (log_lik - ll_null)).exp_m1())
}

fn detect_first_constant_column(x: &DenseMatrix) -> SpatialResult<Option<usize>> {
    for c in 0..x.ncols() {
        let col = x.column(c)?;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in &col {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let scale = 1.0 + min_v.abs().max(max_v.abs());
        if (max_v - min_v) <= 1e-12 * scale {
            return Ok(Some(c));
        }
    }
    Ok(None)
}

/// Likelihood Ratio Common Factor Test (`H0: theta + rho * beta* = 0`, SDM vs. SEM, `df = k*`).
pub fn common_factor_lr_test(
    sdm: &SpatialMleResult,
    sem: &SpatialMleResult,
) -> SpatialResult<TestStatistic> {
    if sdm.kind != SpatialModelKind::Sdm || sem.kind != SpatialModelKind::Sem {
        return Err(SpatialError::InvalidParameter {
            name: "models",
            detail: "common_factor_lr_test requires an SDM fit and an SEM fit".to_string(),
        });
    }
    if sdm.n != sem.n || sdm.k_x != sem.k_x || sdm.k_wx == 0 {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("matching (n={}, k_x={}) with k_wx > 0", sdm.n, sdm.k_x),
            actual: format!("SEM (n={}, k_x={}), SDM k_wx={}", sem.n, sem.k_x, sdm.k_wx),
        });
    }
    likelihood_ratio_test("LR_common_factor", sdm.log_lik, sem.log_lik, sdm.k_wx)
}

/// Likelihood Ratio test of Spatial Durbin against Spatial Lag (`H0: theta = 0`, SDM vs. SAR, `df = k*`).
pub fn sdm_vs_sar_lr_test(
    sdm: &SpatialMleResult,
    sar: &SpatialMleResult,
) -> SpatialResult<TestStatistic> {
    if sdm.kind != SpatialModelKind::Sdm || sar.kind != SpatialModelKind::Sar {
        return Err(SpatialError::InvalidParameter {
            name: "models",
            detail: "sdm_vs_sar_lr_test requires an SDM fit and a SAR fit".to_string(),
        });
    }
    if sdm.n != sar.n || sdm.k_x != sar.k_x || sdm.k_wx == 0 {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("matching (n={}, k_x={}) with k_wx > 0", sdm.n, sdm.k_x),
            actual: format!("SAR (n={}, k_x={}), SDM k_wx={}", sar.n, sar.k_x, sdm.k_wx),
        });
    }
    likelihood_ratio_test("LR_sdm_vs_sar", sdm.log_lik, sar.log_lik, sdm.k_wx)
}

/// Joint Wald test on the spatially lagged covariate coefficients (`H0: theta = 0`, `df = k*`) in SDM.
pub fn wald_durbin_test(sdm: &SpatialMleResult) -> SpatialResult<TestStatistic> {
    if sdm.kind != SpatialModelKind::Sdm || sdm.k_wx == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "sdm",
            detail: "wald_durbin_test requires a fitted SDM model with k_wx >= 1".to_string(),
        });
    }
    let m = sdm.k_wx;
    let offset = sdm.k_x;
    let mut theta_vec = Vec::with_capacity(m);
    for th in &sdm.thetas {
        theta_vec.push(th.estimate);
    }
    let mut cov_sub = DenseMatrix::zeros(m, m)?;
    for i in 0..m {
        for j in 0..m {
            cov_sub.set(i, j, sdm.covariance.get(offset + i, offset + j)?)?;
        }
    }
    let sol = match CholeskyDecomposition::compute(&cov_sub) {
        Ok(chol) => chol.solve(&theta_vec)?,
        Err(_) => DenseLu::compute(&cov_sub)?.solve(&theta_vec)?,
    };
    let stat = kahan_dot(&theta_vec, &sol).max(0.0);
    make_test("Wald_theta", stat, m)
}
