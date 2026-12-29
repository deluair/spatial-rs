//! Worked PhD empirical replication and Monte Carlo finite-sample size & power study for `spatial-rs`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Sections:
//! - **Part I**: Monte Carlo finite-sample estimation accuracy (Bias, RMSE, 95% CI coverage) across
//!   `n in {64, 196, 400}` for SAR, SDM, SEM, and non-Gaussian (`chi^2_3`) Lee (2004) QMLE sandwich SEs.
//! - **Part II**: Monte Carlo finite-sample size & power (`alpha = 0.05`) of Cliff-Ord residual
//!   Moran's I, Anselin LM/RLM/SARMA diagnostics, and nested LR/Wald tests across Null, SAR, SEM, and SDM DGPs.
//! - **Part III**: Worked synthetic county policy study (`n = 400`, asymmetric `k = 6` Haversine k-NN
//!   calibrated to U.S. county geometry and CDC PLACES + ACS 5-Year variable scales) covering the full
//!   6-step PhD workflow (weights, ESDA, OLS/LM, SAR/SEM/SDM MLE, LeSage-Pace impacts, W-sensitivity).
//! - **Part IV**: Publication-ready `booktabs` + `threeparttable` LaTeX tables emitted directly from
//!   the live run results.

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::time::Instant;

use spatial_core::linalg::{
    kahan_sum, student_t_inv_cdf, DenseMatrix, SparseLuFactors, SymmetricEigen,
};
use spatial_core::rng::{derive_task_rng, Xoshiro256PlusPlus};
use spatial_core::{
    anselin_lm_diagnostics, common_factor_lr_test, compute_impacts, fit_ols, fit_sar_mle,
    fit_sdm_mle, fit_sem_mle, geary_c, getis_ord_g, local_moran, moran_i, moran_i_ols_residuals,
    sdm_vs_sar_lr_test, wald_durbin_test, BrentConfig, ContiguityType, CovarianceMethod,
    DistanceMetric, DurbinSpec, FillOrdering, GetisOrdConfig, GetisOrdPermMode, ImpactTraceMethod,
    ImpactsConfig, IslandPolicy, LisaConfig, LisaQuadrant, LocalMoranScaling,
    LocalMoranVarianceMode, LogDetEngine, LogDetMethod, MultiplicityAdjustment, OlsFit,
    PermutationConfig, SelfWeightPolicy, SpatialError, SpatialMleConfig, SpatialMleResult,
    SpatialResult, SpatialWeights, WeightStyle,
};

const Z_95: f64 = 1.959_963_984_540_054;
const ALPHA: f64 = 0.05;
const MC_REPS: usize = 200;
const MC_SIZES: [usize; 3] = [8, 14, 20]; // n = 64, 196, 400
const QMLE_SIZES: [usize; 2] = [14, 20]; // n = 196, 400

// ============================================================================
// Statistics & Parallel Helper Utilities
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
struct EstSummary {
    bias: f64,
    rmse: f64,
    emp_sd: f64,
    mean_se: f64,
    cov_95: f64,
}

fn summarize_est(truth: f64, ests: &[f64], ses: &[f64], crit: f64) -> EstSummary {
    let r = ests.len() as f64;
    if ests.is_empty() {
        return EstSummary::default();
    }
    let errs: Vec<f64> = ests.iter().map(|&e| e - truth).collect();
    let bias = kahan_sum(&errs) / r;
    let mse = kahan_sum(&errs.iter().map(|&d| d * d).collect::<Vec<_>>()) / r;
    let mean_e = kahan_sum(ests) / r;
    let var_e = if ests.len() > 1 {
        kahan_sum(
            &ests
                .iter()
                .map(|&e| (e - mean_e).powi(2))
                .collect::<Vec<_>>(),
        ) / (r - 1.0)
    } else {
        0.0
    };
    let mean_se = kahan_sum(ses) / r;
    let covered = ests
        .iter()
        .zip(ses.iter())
        .filter(|&(&e, &se)| se.is_finite() && (e - truth).abs() <= crit * se)
        .count();
    EstSummary {
        bias,
        rmse: mse.sqrt(),
        emp_sd: var_e.sqrt(),
        mean_se,
        cov_95: 100.0 * (covered as f64) / r,
    }
}

fn rejection_rate(pvals: &[f64], alpha: f64) -> f64 {
    if pvals.is_empty() {
        return 0.0;
    }
    let rej = pvals.iter().filter(|&&p| p < alpha).count();
    100.0 * (rej as f64) / (pvals.len() as f64)
}

fn standardize_inplace(v: &mut [f64]) {
    let n = v.len() as f64;
    let mean = kahan_sum(v) / n;
    for x in v.iter_mut() {
        *x -= mean;
    }
    let ss = kahan_sum(&v.iter().map(|&x| x * x).collect::<Vec<_>>());
    let sd = (ss / n).sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x /= sd;
    }
}

fn compute_worker_threads() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get().clamp(1, 16))
        .unwrap_or(1)
}

fn parallel_map<T, F>(count: usize, f: F) -> SpatialResult<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> SpatialResult<T> + Sync,
{
    let n_threads = compute_worker_threads().min(count.max(1));
    let chunk = count.div_ceil(n_threads);
    let mut slots: Vec<Option<SpatialResult<T>>> = (0..count).map(|_| None).collect();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (c_idx, chunk_slice) in slots.chunks_mut(chunk).enumerate() {
            let start = c_idx * chunk;
            let f_ref = &f;
            handles.push(s.spawn(move || {
                for (offset, slot) in chunk_slice.iter_mut().enumerate() {
                    *slot = Some(f_ref(start + offset));
                }
            }));
        }
        for h in handles {
            if h.join().is_err() {
                return Err(SpatialError::InvalidParameter {
                    name: "threads",
                    detail: "worker thread panicked in Monte Carlo loop".to_string(),
                });
            }
        }
        Ok(())
    })?;
    let mut out = Vec::with_capacity(count);
    for slot in slots {
        let res = slot.ok_or_else(|| SpatialError::InvalidParameter {
            name: "mc_slot",
            detail: "missing Monte Carlo replication result".to_string(),
        })?;
        out.push(res?);
    }
    Ok(out)
}

fn sim_symmetric_eigs(w: &SpatialWeights) -> SpatialResult<Vec<f64>> {
    // Regular Queen lattices are row-standardized adjacency matrices W = D^{-1} A (A symmetric).
    // Similarity transform S = D^{1/2} W D^{-1/2} has identical real eigenvalues.
    let n = w.n();
    let mut d_sqrt = vec![0.0_f64; n];
    for (i, slot) in d_sqrt.iter_mut().enumerate() {
        let (cols, _) = w.row(i)?;
        *slot = (cols.len() as f64).sqrt();
    }
    let mut s_mat = DenseMatrix::zeros(n, n)?;
    for i in 0..n {
        let (cols, vals) = w.row(i)?;
        for (&j, &wij) in cols.iter().zip(vals.iter()) {
            let sij = wij * d_sqrt[i] / d_sqrt[j];
            s_mat.set(i, j, sij)?;
        }
    }
    // Symmetrize floating-point rounding noise.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (s_mat.get(i, j)? + s_mat.get(j, i)?);
            s_mat.set(i, j, avg)?;
            s_mat.set(j, i, avg)?;
        }
    }
    Ok(SymmetricEigen::eigenvalues_only(&s_mat)?.eigenvalues)
}

fn trace_t0_and_deriv(eigs: &[f64], rho: f64) -> (f64, f64) {
    let n = eigs.len() as f64;
    let t0 = kahan_sum(
        &eigs
            .iter()
            .map(|&om| 1.0 / (1.0 - rho * om))
            .collect::<Vec<_>>(),
    ) / n;
    let dt0 = kahan_sum(
        &eigs
            .iter()
            .map(|&om| om / (1.0 - rho * om).powi(2))
            .collect::<Vec<_>>(),
    ) / n;
    (t0, dt0)
}

fn prepare_sparse_lu(w: &SpatialWeights, param: f64) -> SpatialResult<SparseLuFactors> {
    let eng = LogDetEngine::prepare(
        w,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        1e-5,
    )?;
    let (_, lu) = eng.eval_exact_with_factors(param)?;
    Ok(lu)
}

fn build_design_matrix(
    rng: &mut Xoshiro256PlusPlus,
    n: usize,
    lu_x1: &SparseLuFactors,
) -> SpatialResult<(DenseMatrix, Vec<f64>, Vec<f64>)> {
    let u1: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();
    let mut x1 = lu_x1.solve(&u1)?;
    standardize_inplace(&mut x1);
    let x2: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();

    let mut data = Vec::with_capacity(n * 3);
    for i in 0..n {
        data.push(1.0);
        data.push(x1[i]);
        data.push(x2[i]);
    }
    Ok((DenseMatrix::from_vec(n, 3, data)?, x1, x2))
}

fn mle_config_exact_eigen(cov: CovarianceMethod) -> SpatialMleConfig {
    SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        brent: BrentConfig::default(),
        covariance: cov,
        durbin: DurbinSpec::AllNonConstant,
        threads: Some(1),
    }
}

fn mle_config_pace_barry(cov: CovarianceMethod) -> SpatialMleConfig {
    SpatialMleConfig {
        logdet_method: LogDetMethod::default(),
        brent: BrentConfig::default(),
        covariance: cov,
        durbin: DurbinSpec::AllNonConstant,
        threads: None,
    }
}

fn stars(p: f64) -> &'static str {
    if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.10 {
        "*"
    } else {
        ""
    }
}

fn sigma2_se(fit: &SpatialMleResult) -> SpatialResult<f64> {
    let dim = fit.covariance.nrows();
    Ok(fit.covariance.get(dim - 1, dim - 1)?.max(0.0).sqrt())
}

// ============================================================================
// Part I — Monte Carlo Finite-Sample Estimation Accuracy & 95% CI Coverage
// ============================================================================

#[derive(Debug, Clone)]
struct McSarRow {
    n: usize,
    ols_b1: EstSummary,
    rho: EstSummary,
    b1: EstSummary,
    b2: EstSummary,
    sigma2: EstSummary,
    dir_x1: EstSummary,
    tot_x1: EstSummary,
}

#[derive(Debug, Clone)]
struct McSdmRow {
    n: usize,
    sdm_rho: EstSummary,
    sdm_b1: EstSummary,
    sdm_t1: EstSummary,
    sar_rho: EstSummary,
    sar_b1: EstSummary,
}

#[derive(Debug, Clone)]
struct McSemRow {
    n: usize,
    sem_lam: EstSummary,
    sem_b1: EstSummary,
    ols_b1: EstSummary,
}

#[derive(Debug, Clone)]
struct McQmleRow {
    n: usize,
    fisher_rho: EstSummary,
    qmle_rho: EstSummary,
    fisher_b1: EstSummary,
    qmle_b1: EstSummary,
    fisher_s2: EstSummary,
    qmle_s2: EstSummary,
}

fn run_part_i_sar() -> SpatialResult<Vec<McSarRow>> {
    let rho0 = 0.50_f64;
    let b0 = 1.0_f64;
    let b1 = 2.0_f64;
    let b2 = -1.5_f64;
    let sigma = 1.0_f64;
    let cfg = mle_config_exact_eigen(CovarianceMethod::ExpectedFisherExact);
    let mut rows = Vec::new();

    for (s_idx, &side) in MC_SIZES.iter().enumerate() {
        let n = side * side;
        let w =
            SpatialWeights::grid_contiguity(side, side, ContiguityType::Queen, WeightStyle::Row)?;
        let _ = w.spectral_bounds()?;
        let _ = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5)?;
        let eigs = sim_symmetric_eigs(&w)?;
        let (t0_true, _) = trace_t0_and_deriv(&eigs, rho0);
        let dir_true = t0_true * b1;
        let tot_true = b1 / (1.0 - rho0);
        let lu_x1 = prepare_sparse_lu(&w, 0.60)?;
        let lu_y = prepare_sparse_lu(&w, rho0)?;
        let t_crit = student_t_inv_cdf(0.975, (n - 3) as f64)?;

        let seed = 10_000_u64 + (s_idx as u64) * 1_000;
        let reps = parallel_map(MC_REPS, |r| {
            let mut rng = derive_task_rng(seed, r as u64);
            let (x, x1, x2) = build_design_matrix(&mut rng, n, &lu_x1)?;
            let rhs: Vec<f64> = (0..n)
                .map(|i| b0 + b1 * x1[i] + b2 * x2[i] + sigma * rng.next_standard_normal())
                .collect();
            let y = lu_y.solve(&rhs)?;

            let ols = fit_ols(&y, &x)?;
            let sar = fit_sar_mle(&y, &x, &w, None, &cfg)?;

            let r_hat = sar.spatial_param;
            let b1_hat = sar.betas[1].estimate;
            let (t0_hat, dt0_hat) = trace_t0_and_deriv(&eigs, r_hat);
            let dir_hat = t0_hat * b1_hat;
            let tot_hat = b1_hat / (1.0 - r_hat);

            // Delta-method SE for SAR direct (t0 * b1) and total (b1 / (1 - rho)) impacts.
            let v_bb = sar.covariance.get(1, 1)?;
            let v_br = sar.covariance.get(1, 3)?;
            let v_rr = sar.covariance.get(3, 3)?;

            let g_dir_b = t0_hat;
            let g_dir_r = b1_hat * dt0_hat;
            let dir_se = (g_dir_b * g_dir_b * v_bb
                + 2.0 * g_dir_b * g_dir_r * v_br
                + g_dir_r * g_dir_r * v_rr)
                .max(0.0)
                .sqrt();

            let denom = 1.0 - r_hat;
            let g_tot_b = 1.0 / denom;
            let g_tot_r = b1_hat / (denom * denom);
            let tot_se = (g_tot_b * g_tot_b * v_bb
                + 2.0 * g_tot_b * g_tot_r * v_br
                + g_tot_r * g_tot_r * v_rr)
                .max(0.0)
                .sqrt();

            Ok((
                (ols.betas[1], ols.std_errors[1]),
                (sar.spatial_param, sar.spatial_param_se),
                (sar.betas[1].estimate, sar.betas[1].std_error),
                (sar.betas[2].estimate, sar.betas[2].std_error),
                (sar.sigma2_ml, sigma2_se(&sar)?),
                (dir_hat, dir_se),
                (tot_hat, tot_se),
            ))
        })?;

        let (mut ob, mut os) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut rb, mut rs) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut b1e, mut b1s) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut b2e, mut b2s) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut s2e, mut s2s) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut de, mut ds) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut te, mut ts) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        for (o, ro, c1, c2, sg, di, to) in reps {
            ob.push(o.0);
            os.push(o.1);
            rb.push(ro.0);
            rs.push(ro.1);
            b1e.push(c1.0);
            b1s.push(c1.1);
            b2e.push(c2.0);
            b2s.push(c2.1);
            s2e.push(sg.0);
            s2s.push(sg.1);
            de.push(di.0);
            ds.push(di.1);
            te.push(to.0);
            ts.push(to.1);
        }

        rows.push(McSarRow {
            n,
            ols_b1: summarize_est(b1, &ob, &os, t_crit),
            rho: summarize_est(rho0, &rb, &rs, Z_95),
            b1: summarize_est(b1, &b1e, &b1s, Z_95),
            b2: summarize_est(b2, &b2e, &b2s, Z_95),
            sigma2: summarize_est(sigma * sigma, &s2e, &s2s, Z_95),
            dir_x1: summarize_est(dir_true, &de, &ds, Z_95),
            tot_x1: summarize_est(tot_true, &te, &ts, Z_95),
        });
    }
    Ok(rows)
}

fn run_part_i_sdm() -> SpatialResult<Vec<McSdmRow>> {
    let rho0 = 0.45_f64;
    let b0 = 1.0_f64;
    let b1 = 1.5_f64;
    let b2 = -1.0_f64;
    let t1 = 0.75_f64;
    let t2 = -0.50_f64;
    let sigma = 1.0_f64;
    let cfg = mle_config_exact_eigen(CovarianceMethod::ExpectedFisherExact);
    let mut rows = Vec::new();

    for (s_idx, &side) in MC_SIZES.iter().enumerate() {
        let n = side * side;
        let w =
            SpatialWeights::grid_contiguity(side, side, ContiguityType::Queen, WeightStyle::Row)?;
        let _ = w.spectral_bounds()?;
        let _ = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5)?;
        let lu_x1 = prepare_sparse_lu(&w, 0.60)?;
        let lu_y = prepare_sparse_lu(&w, rho0)?;

        let seed = 20_000_u64 + (s_idx as u64) * 1_000;
        let reps = parallel_map(MC_REPS, |r| {
            let mut rng = derive_task_rng(seed, r as u64);
            let (x, x1, x2) = build_design_matrix(&mut rng, n, &lu_x1)?;
            let wx1 = w.spmv(&x1)?;
            let wx2 = w.spmv(&x2)?;
            let rhs: Vec<f64> = (0..n)
                .map(|i| {
                    b0 + b1 * x1[i]
                        + b2 * x2[i]
                        + t1 * wx1[i]
                        + t2 * wx2[i]
                        + sigma * rng.next_standard_normal()
                })
                .collect();
            let y = lu_y.solve(&rhs)?;

            let sdm = fit_sdm_mle(&y, &x, &w, None, &cfg)?;
            let sar = fit_sar_mle(&y, &x, &w, None, &cfg)?;

            Ok((
                (sdm.spatial_param, sdm.spatial_param_se),
                (sdm.betas[1].estimate, sdm.betas[1].std_error),
                (sdm.thetas[0].estimate, sdm.thetas[0].std_error),
                (sar.spatial_param, sar.spatial_param_se),
                (sar.betas[1].estimate, sar.betas[1].std_error),
            ))
        })?;

        let (mut sdr, mut sdrs) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut sdb, mut sdbs) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut sdt, mut sdts) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut sar_r, mut sar_rs) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut sar_b, mut sar_bs) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        for (a, b, c, d, e) in reps {
            sdr.push(a.0);
            sdrs.push(a.1);
            sdb.push(b.0);
            sdbs.push(b.1);
            sdt.push(c.0);
            sdts.push(c.1);
            sar_r.push(d.0);
            sar_rs.push(d.1);
            sar_b.push(e.0);
            sar_bs.push(e.1);
        }

        rows.push(McSdmRow {
            n,
            sdm_rho: summarize_est(rho0, &sdr, &sdrs, Z_95),
            sdm_b1: summarize_est(b1, &sdb, &sdbs, Z_95),
            sdm_t1: summarize_est(t1, &sdt, &sdts, Z_95),
            sar_rho: summarize_est(rho0, &sar_r, &sar_rs, Z_95),
            sar_b1: summarize_est(b1, &sar_b, &sar_bs, Z_95),
        });
    }
    Ok(rows)
}

fn run_part_i_sem() -> SpatialResult<Vec<McSemRow>> {
    let lam0 = 0.50_f64;
    let b0 = 1.0_f64;
    let b1 = 2.0_f64;
    let b2 = -1.5_f64;
    let sigma = 1.0_f64;
    let cfg = mle_config_exact_eigen(CovarianceMethod::ExpectedFisherExact);
    let mut rows = Vec::new();

    for (s_idx, &side) in MC_SIZES.iter().enumerate() {
        let n = side * side;
        let w =
            SpatialWeights::grid_contiguity(side, side, ContiguityType::Queen, WeightStyle::Row)?;
        let _ = w.spectral_bounds()?;
        let _ = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5)?;
        let lu_x1 = prepare_sparse_lu(&w, 0.60)?;
        let lu_u = prepare_sparse_lu(&w, lam0)?;
        let t_crit = student_t_inv_cdf(0.975, (n - 3) as f64)?;

        let seed = 30_000_u64 + (s_idx as u64) * 1_000;
        let reps = parallel_map(MC_REPS, |r| {
            let mut rng = derive_task_rng(seed, r as u64);
            let (x, x1, x2) = build_design_matrix(&mut rng, n, &lu_x1)?;
            let eps: Vec<f64> = (0..n).map(|_| sigma * rng.next_standard_normal()).collect();
            let u = lu_u.solve(&eps)?;
            let y: Vec<f64> = (0..n)
                .map(|i| b0 + b1 * x1[i] + b2 * x2[i] + u[i])
                .collect();

            let ols = fit_ols(&y, &x)?;
            let sem = fit_sem_mle(&y, &x, &w, None, &cfg)?;
            Ok((
                (sem.spatial_param, sem.spatial_param_se),
                (sem.betas[1].estimate, sem.betas[1].std_error),
                (ols.betas[1], ols.std_errors[1]),
            ))
        })?;

        let (mut lr, mut ls) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut sb, mut ss) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        let (mut ob, mut os) = (Vec::with_capacity(MC_REPS), Vec::with_capacity(MC_REPS));
        for (a, b, c) in reps {
            lr.push(a.0);
            ls.push(a.1);
            sb.push(b.0);
            ss.push(b.1);
            ob.push(c.0);
            os.push(c.1);
        }

        rows.push(McSemRow {
            n,
            sem_lam: summarize_est(lam0, &lr, &ls, Z_95),
            sem_b1: summarize_est(b1, &sb, &ss, Z_95),
            ols_b1: summarize_est(b1, &ob, &os, t_crit),
        });
    }
    Ok(rows)
}

fn run_part_i_qmle() -> SpatialResult<Vec<McQmleRow>> {
    let rho0 = 0.50_f64;
    let b0 = 1.0_f64;
    let b1 = 2.0_f64;
    let b2 = -1.5_f64;
    let inv_sqrt6 = 1.0 / 6.0_f64.sqrt();
    let cfg_fisher = mle_config_exact_eigen(CovarianceMethod::ExpectedFisherExact);
    let cfg_qmle = mle_config_exact_eigen(CovarianceMethod::QmleSandwich);
    let mut rows = Vec::new();

    for (s_idx, &side) in QMLE_SIZES.iter().enumerate() {
        let n = side * side;
        let w =
            SpatialWeights::grid_contiguity(side, side, ContiguityType::Queen, WeightStyle::Row)?;
        let _ = w.spectral_bounds()?;
        let _ = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5)?;
        let lu_x1 = prepare_sparse_lu(&w, 0.60)?;
        let lu_y = prepare_sparse_lu(&w, rho0)?;

        let seed = 40_000_u64 + (s_idx as u64) * 1_000;
        let reps = parallel_map(MC_REPS, |r| {
            let mut rng = derive_task_rng(seed, r as u64);
            let (x, x1, x2) = build_design_matrix(&mut rng, n, &lu_x1)?;
            let mut rhs = Vec::with_capacity(n);
            for i in 0..n {
                // Centered and standardized chi^2_3: E[e]=0, Var(e)=1, skew=sqrt(8/3), excess kurtosis=4.
                let chi = rng.next_chi2(3.0)?;
                let eps = (chi - 3.0) * inv_sqrt6;
                rhs.push(b0 + b1 * x1[i] + b2 * x2[i] + eps);
            }
            let y = lu_y.solve(&rhs)?;

            let f = fit_sar_mle(&y, &x, &w, None, &cfg_fisher)?;
            let q = fit_sar_mle(&y, &x, &w, None, &cfg_qmle)?;

            Ok((
                (f.spatial_param, f.spatial_param_se, q.spatial_param_se),
                (
                    f.betas[1].estimate,
                    f.betas[1].std_error,
                    q.betas[1].std_error,
                ),
                (f.sigma2_ml, sigma2_se(&f)?, sigma2_se(&q)?),
            ))
        })?;

        let (mut r_e, mut r_fse, mut r_qse) = (
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
        );
        let (mut b_e, mut b_fse, mut b_qse) = (
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
        );
        let (mut s_e, mut s_fse, mut s_qse) = (
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
        );
        for (rr, bb, ss) in reps {
            r_e.push(rr.0);
            r_fse.push(rr.1);
            r_qse.push(rr.2);
            b_e.push(bb.0);
            b_fse.push(bb.1);
            b_qse.push(bb.2);
            s_e.push(ss.0);
            s_fse.push(ss.1);
            s_qse.push(ss.2);
        }

        rows.push(McQmleRow {
            n,
            fisher_rho: summarize_est(rho0, &r_e, &r_fse, Z_95),
            qmle_rho: summarize_est(rho0, &r_e, &r_qse, Z_95),
            fisher_b1: summarize_est(b1, &b_e, &b_fse, Z_95),
            qmle_b1: summarize_est(b1, &b_e, &b_qse, Z_95),
            fisher_s2: summarize_est(1.0, &s_e, &s_fse, Z_95),
            qmle_s2: summarize_est(1.0, &s_e, &s_qse, Z_95),
        });
    }
    Ok(rows)
}

// ============================================================================
// Part II — Monte Carlo Finite-Sample Size & Power of Spatial Diagnostics
// ============================================================================

#[derive(Debug, Clone)]
struct SizePowerRow {
    dgp_label: &'static str,
    n: usize,
    moran_res: f64,
    lm_lag: f64,
    rlm_lag: f64,
    lm_err: f64,
    rlm_err: f64,
    lm_sarma: f64,
    lr_sar: f64,
    lr_sem: f64,
    lr_sdm_sar: f64,
    lr_cf: f64,
    wald_theta: f64,
}

fn run_part_ii_size_power() -> SpatialResult<Vec<SizePowerRow>> {
    struct DgpSpec {
        label: &'static str,
        rho: f64,
        lam: f64,
        t1: f64,
        t2: f64,
        seed_base: u64,
    }
    let dgps = [
        DgpSpec {
            label: "Null",
            rho: 0.0,
            lam: 0.0,
            t1: 0.0,
            t2: 0.0,
            seed_base: 50_000,
        },
        DgpSpec {
            label: "SAR(0.25)",
            rho: 0.25,
            lam: 0.0,
            t1: 0.0,
            t2: 0.0,
            seed_base: 60_000,
        },
        DgpSpec {
            label: "SEM(0.25)",
            rho: 0.0,
            lam: 0.25,
            t1: 0.0,
            t2: 0.0,
            seed_base: 70_000,
        },
        DgpSpec {
            label: "SDM",
            rho: 0.25,
            lam: 0.0,
            t1: 0.35,
            t2: -0.25,
            seed_base: 80_000,
        },
    ];
    let b0 = 1.0_f64;
    let b1 = 1.5_f64;
    let b2 = -1.0_f64;
    let cfg = mle_config_exact_eigen(CovarianceMethod::ExpectedFisherExact);
    let mut rows = Vec::new();

    for dgp in &dgps {
        for (s_idx, &side) in MC_SIZES.iter().enumerate() {
            let n = side * side;
            let w = SpatialWeights::grid_contiguity(
                side,
                side,
                ContiguityType::Queen,
                WeightStyle::Row,
            )?;
            let _ = w.spectral_bounds()?;
            let _ = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5)?;
            let lu_x1 = prepare_sparse_lu(&w, 0.60)?;
            let lu_y = if dgp.rho != 0.0 {
                Some(prepare_sparse_lu(&w, dgp.rho)?)
            } else {
                None
            };
            let lu_u = if dgp.lam != 0.0 {
                Some(prepare_sparse_lu(&w, dgp.lam)?)
            } else {
                None
            };

            let seed = dgp.seed_base + (s_idx as u64) * 1_000;
            let p_tuples = parallel_map(MC_REPS, |r| {
                let mut rng = derive_task_rng(seed, r as u64);
                let (x, x1, x2) = build_design_matrix(&mut rng, n, &lu_x1)?;
                let eps: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();
                let u = match &lu_u {
                    Some(lu) => lu.solve(&eps)?,
                    None => eps,
                };
                let (wx1, wx2) = if dgp.t1 != 0.0 || dgp.t2 != 0.0 {
                    (w.spmv(&x1)?, w.spmv(&x2)?)
                } else {
                    (vec![0.0; n], vec![0.0; n])
                };
                let rhs: Vec<f64> = (0..n)
                    .map(|i| {
                        b0 + b1 * x1[i] + b2 * x2[i] + dgp.t1 * wx1[i] + dgp.t2 * wx2[i] + u[i]
                    })
                    .collect();
                let y = match &lu_y {
                    Some(lu) => lu.solve(&rhs)?,
                    None => rhs,
                };

                let mr = moran_i_ols_residuals(&y, &x, &w)?;
                let lm = anselin_lm_diagnostics(&y, &x, &w)?;
                let sar = fit_sar_mle(&y, &x, &w, None, &cfg)?;
                let sem = fit_sem_mle(&y, &x, &w, None, &cfg)?;
                let sdm = fit_sdm_mle(&y, &x, &w, None, &cfg)?;
                let lr_sdm_sar = sdm_vs_sar_lr_test(&sdm, &sar)?;
                let lr_cf = common_factor_lr_test(&sdm, &sem)?;
                let wt = wald_durbin_test(&sdm)?;

                Ok([
                    mr.p_value,
                    lm.lm_lag.p_value,
                    lm.rlm_lag.p_value,
                    lm.lm_error.p_value,
                    lm.rlm_error.p_value,
                    lm.lm_sarma.p_value,
                    sar.lr_vs_ols.p_value,
                    sem.lr_vs_ols.p_value,
                    lr_sdm_sar.p_value,
                    lr_cf.p_value,
                    wt.p_value,
                ])
            })?;

            let col = |j: usize| -> Vec<f64> { p_tuples.iter().map(|t| t[j]).collect() };
            rows.push(SizePowerRow {
                dgp_label: dgp.label,
                n,
                moran_res: rejection_rate(&col(0), ALPHA),
                lm_lag: rejection_rate(&col(1), ALPHA),
                rlm_lag: rejection_rate(&col(2), ALPHA),
                lm_err: rejection_rate(&col(3), ALPHA),
                rlm_err: rejection_rate(&col(4), ALPHA),
                lm_sarma: rejection_rate(&col(5), ALPHA),
                lr_sar: rejection_rate(&col(6), ALPHA),
                lr_sem: rejection_rate(&col(7), ALPHA),
                lr_sdm_sar: rejection_rate(&col(8), ALPHA),
                lr_cf: rejection_rate(&col(9), ALPHA),
                wald_theta: rejection_rate(&col(10), ALPHA),
            });
        }
    }
    Ok(rows)
}

// ============================================================================
// Part III — Worked Synthetic County Policy Study (n = 400, k=6 Haversine)
// ============================================================================

#[derive(Debug, Clone)]
struct PolicySensitivityRow {
    label: &'static str,
    nnz: usize,
    mean_deg: f64,
    islands: usize,
    rho: f64,
    rho_se: f64,
    log_lik: f64,
    direct: f64,
    indirect: f64,
    total: f64,
    spill_share_pct: f64,
}

#[derive(Debug, Clone)]
struct PolicyStudySummary {
    n: usize,
    k_nn: usize,
    nnz: usize,
    s0: f64,
    s1: f64,
    s2: f64,
    is_symmetric: bool,
    omega_min: f64,
    omega_max: f64,
    rho_min: f64,
    rho_max: f64,
    moran_i: f64,
    moran_z: f64,
    moran_p_perm: f64,
    geary_c: f64,
    geary_z: f64,
    geary_p_perm: f64,
    lisa_counts: [usize; 5], // HH, LH, LL, HL, NS
    lisa_global_diff: f64,
    gi_hot: usize,
    gi_cold: usize,
    ols_moran_i: f64,
    ols_moran_z: f64,
    ols_moran_p: f64,
    lm_err: (f64, f64),
    lm_lag: (f64, f64),
    rlm_err: (f64, f64),
    rlm_lag: (f64, f64),
    lm_sarma: (f64, f64),
    lm_identity_err: f64,
    x_names: Vec<String>,
    ols: OlsFit,
    sar: SpatialMleResult,
    sem: SpatialMleResult,
    sdm: SpatialMleResult,
    sdm_qmle: SpatialMleResult,
    lr_sdm_sar: (f64, usize, f64),
    lr_cf: (f64, usize, f64),
    wald_durbin: (f64, usize, f64),
    res_moran_sar: (f64, f64),
    res_moran_sem: (f64, f64),
    res_moran_sdm: (f64, f64),
    impacts_sar: spatial_core::ImpactsResult,
    impacts_sdm: spatial_core::ImpactsResult,
    max_impact_add_err: f64,
    sensitivity: Vec<PolicySensitivityRow>,
}

fn generate_us_county_coords(n: usize, seed: u64) -> Vec<[f64; 2]> {
    // 8 contiguous U.S.-calibrated regional centroids (lat, lon) covering [29, 47] x [-122, -71].
    let hubs: [(f64, f64, f64, f64); 8] = [
        (42.5, -73.8, 1.8, 2.2),  // Northeast
        (38.0, -78.5, 2.0, 2.5),  // Mid-Atlantic
        (33.2, -84.2, 2.2, 3.0),  // Southeast
        (31.5, -91.5, 1.8, 2.8),  // Deep South / Delta
        (41.8, -87.8, 2.2, 3.2),  // Midwest
        (39.0, -98.0, 2.8, 4.0),  // Great Plains
        (35.0, -106.5, 2.8, 3.5), // Mountain West
        (41.0, -118.5, 3.2, 2.5), // Pacific Coast
    ];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut coords = Vec::with_capacity(n);
    for i in 0..n {
        let (clat, clon, sd_lat, sd_lon) = hubs[i % hubs.len()];
        let lat = (clat + sd_lat * rng.next_standard_normal()).clamp(29.0, 47.0);
        let lon = (clon + sd_lon * rng.next_standard_normal()).clamp(-122.0, -71.0);
        coords.push([lat, lon]);
    }
    coords
}

fn run_part_iii_policy_study() -> SpatialResult<PolicyStudySummary> {
    let n = 400_usize;
    let k_nn = 6_usize;
    let coords = generate_us_county_coords(n, 2026_1229);
    let w = SpatialWeights::knn(&coords, k_nn, DistanceMetric::HaversineKm, WeightStyle::Row)?;
    let summary = w.summary()?;
    let bounds = w.spectral_bounds()?;

    // Generate realistic spatially clustered socioeconomic covariates calibrated to
    // CDC PLACES + ACS 5-Year county-level scales (synthetic benchmark data).
    let lu_x = prepare_sparse_lu(&w, 0.55)?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(900_001);
    let z_edu: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();
    let z_hou: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();
    let z_brb: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();
    let z_pop: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();

    let mut s_edu = lu_x.solve(&z_edu)?;
    let mut s_hou = lu_x.solve(&z_hou)?;
    let mut s_brb = lu_x.solve(&z_brb)?;
    let mut s_pop = lu_x.solve(&z_pop)?;
    standardize_inplace(&mut s_edu);
    standardize_inplace(&mut s_hou);
    standardize_inplace(&mut s_brb);
    standardize_inplace(&mut s_pop);

    // Realistic county-level means & SDs (pct points and log population).
    let no_hs: Vec<f64> = s_edu
        .iter()
        .map(|&z| (13.0 + 4.5 * z).clamp(2.0, 38.0))
        .collect();
    let hcost: Vec<f64> = (0..n)
        .map(|i| (28.0 + 5.2 * s_hou[i] + 1.5 * s_edu[i]).clamp(12.0, 52.0))
        .collect();
    let no_broadband: Vec<f64> = (0..n)
        .map(|i| (18.0 + 6.0 * s_brb[i] + 2.2 * s_edu[i] - 2.0 * s_pop[i]).clamp(3.0, 50.0))
        .collect();
    let log_pop: Vec<f64> = s_pop
        .iter()
        .map(|&z| (10.4 + 1.3 * z).clamp(6.8, 15.2))
        .collect();

    let x_names = vec![
        "intercept".to_string(),
        "no_hs_diploma_pct".to_string(),
        "housing_burden_pct".to_string(),
        "no_broadband_pct".to_string(),
        "log_pop".to_string(),
    ];
    let mut x_data = Vec::with_capacity(n * 5);
    for i in 0..n {
        x_data.push(1.0);
        x_data.push(no_hs[i]);
        x_data.push(hcost[i]);
        x_data.push(no_broadband[i]);
        x_data.push(log_pop[i]);
    }
    let x = DenseMatrix::from_vec(n, 5, x_data)?;

    // True SDM data-generating process for poverty_150_pct.
    let true_rho = 0.42_f64;
    let true_beta = [6.0_f64, 0.65, 0.35, 0.48, -0.80];
    let true_theta = [0.22_f64, -0.10, 0.30, 0.15];
    let true_sigma = 2.0_f64;
    let w_no_hs = w.spmv(&no_hs)?;
    let w_hcost = w.spmv(&hcost)?;
    let w_no_brb = w.spmv(&no_broadband)?;
    let w_lpop = w.spmv(&log_pop)?;
    let mut rhs = Vec::with_capacity(n);
    for i in 0..n {
        rhs.push(
            true_beta[0]
                + true_beta[1] * no_hs[i]
                + true_beta[2] * hcost[i]
                + true_beta[3] * no_broadband[i]
                + true_beta[4] * log_pop[i]
                + true_theta[0] * w_no_hs[i]
                + true_theta[1] * w_hcost[i]
                + true_theta[2] * w_no_brb[i]
                + true_theta[3] * w_lpop[i]
                + true_sigma * rng.next_standard_normal(),
        );
    }
    let lu_y = prepare_sparse_lu(&w, true_rho)?;
    let y = lu_y.solve(&rhs)?;

    // Step 2: ESDA (9,999 parallel permutations).
    let pcfg = PermutationConfig {
        permutations: 9_999,
        seed: 42,
        threads: None,
    };
    let moran = moran_i(&y, &w, Some(&pcfg))?;
    let geary = geary_c(&y, &w, Some(&pcfg))?;
    let lisa = local_moran(
        &y,
        &w,
        &LisaConfig {
            scaling: LocalMoranScaling::PopulationN,
            variance_mode: LocalMoranVarianceMode::Conditional,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::BenjaminiHochberg,
            permutation: Some(pcfg),
        },
    )?;
    let mut lisa_counts = [0_usize; 5];
    for q in &lisa.quadrants {
        match q {
            LisaQuadrant::HighHigh => lisa_counts[0] += 1,
            LisaQuadrant::LowHigh => lisa_counts[1] += 1,
            LisaQuadrant::LowLow => lisa_counts[2] += 1,
            LisaQuadrant::HighLow => lisa_counts[3] += 1,
            LisaQuadrant::NotSignificant => lisa_counts[4] += 1,
        }
    }
    let lisa_global_diff = (lisa.global_i_check - moran.statistic).abs();
    if lisa_global_diff >= 1e-12 {
        return Err(SpatialError::InvalidParameter {
            name: "lisa_global_i_check",
            detail: format!("sum(I_i)/S0 mismatch: diff = {lisa_global_diff:.3e}"),
        });
    }

    let gi = getis_ord_g(
        &y,
        &w,
        &GetisOrdConfig {
            star: true,
            self_weight: SelfWeightPolicy::BinarySelfInclude,
            perm_mode: GetisOrdPermMode::ConditionalFixSelf,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::BenjaminiHochberg,
            permutation: Some(pcfg),
        },
    )?;
    let mut gi_hot = 0_usize;
    let mut gi_cold = 0_usize;
    for (&stat, &sig) in gi.statistics.iter().zip(gi.is_significant.iter()) {
        if sig && stat > 0.0 {
            gi_hot += 1;
        } else if sig && stat < 0.0 {
            gi_cold += 1;
        }
    }

    // Step 3: Baseline OLS + Cliff-Ord residual Moran's I + Anselin LM diagnostics.
    let ols = fit_ols(&y, &x)?;
    let ols_moran = moran_i_ols_residuals(&y, &x, &w)?;
    let lm = anselin_lm_diagnostics(&y, &x, &w)?;
    let err_id1 = ((lm.lm_error.statistic + lm.rlm_lag.statistic) - lm.lm_sarma.statistic).abs();
    let err_id2 = ((lm.lm_lag.statistic + lm.rlm_error.statistic) - lm.lm_sarma.statistic).abs();
    let lm_identity_err = err_id1.max(err_id2);
    if lm_identity_err >= 1e-11 {
        return Err(SpatialError::InvalidParameter {
            name: "lm_sarma_identity",
            detail: format!("SARMA identity violation: max err = {lm_identity_err:.3e}"),
        });
    }

    // Step 4: Spatial MLE (PaceBarryGrid with exact LU polish).
    let cfg_fisher = mle_config_pace_barry(CovarianceMethod::ExpectedFisherExact);
    let cfg_qmle = mle_config_pace_barry(CovarianceMethod::QmleSandwich);
    let sar = fit_sar_mle(&y, &x, &w, Some(&x_names), &cfg_fisher)?;
    let sem = fit_sem_mle(&y, &x, &w, Some(&x_names), &cfg_fisher)?;
    let sdm = fit_sdm_mle(&y, &x, &w, Some(&x_names), &cfg_fisher)?;
    let sdm_qmle = fit_sdm_mle(&y, &x, &w, Some(&x_names), &cfg_qmle)?;

    let lr_sdm_sar = sdm_vs_sar_lr_test(&sdm, &sar)?;
    let lr_cf = common_factor_lr_test(&sdm, &sem)?;
    let wt_durbin = wald_durbin_test(&sdm)?;

    let rm_sar = moran_i(&sar.residuals, &w, None)?;
    let rm_sem = moran_i(&sem.residuals, &w, None)?;
    let rm_sdm = moran_i(&sdm.residuals, &w, None)?;

    // Step 5: LeSage & Pace (2009) impact decomposition (B = 2,000 exact trace draws).
    let imp_cfg = ImpactsConfig {
        draws: 2_000,
        seed: 2026,
        conf_level: 0.95,
        trace_method: ImpactTraceMethod::Exact,
        intercept_col: None,
        max_rejection_ratio: 0.5,
        threads: None,
    };
    let impacts_sar = compute_impacts(&sar, &w, &imp_cfg)?;
    let impacts_sdm = compute_impacts(&sdm, &w, &imp_cfg)?;
    let mut max_impact_add_err = 0.0_f64;
    for v in impacts_sar
        .variables
        .iter()
        .chain(impacts_sdm.variables.iter())
    {
        let err = ((v.direct.point + v.indirect.point) - v.total.point).abs();
        if err > max_impact_add_err {
            max_impact_add_err = err;
        }
    }
    if max_impact_add_err >= 1e-12 {
        return Err(SpatialError::InvalidParameter {
            name: "impact_additivity",
            detail: format!("Direct + Indirect != Total: max err = {max_impact_add_err:.3e}"),
        });
    }

    // Step 6: Spatial weights sensitivity check (no_broadband_pct).
    let w_k10 = SpatialWeights::knn(&coords, 10, DistanceMetric::HaversineKm, WeightStyle::Row)?;
    let w_idw = SpatialWeights::inverse_distance(
        &coords,
        450.0,
        2.0,
        DistanceMetric::HaversineKm,
        WeightStyle::Row,
        IslandPolicy::ZeroRow,
    )?;

    let mut sensitivity = Vec::with_capacity(3);
    let specs: [(
        &str,
        &SpatialWeights,
        &SpatialMleResult,
        &spatial_core::ImpactsResult,
    ); 1] = [("k-NN (k = 6, baseline)", &w, &sdm, &impacts_sdm)];
    for (label, ws, fit, imp) in specs {
        let s = ws.summary()?;
        let brb = &imp.variables[2]; // no_broadband_pct
        sensitivity.push(PolicySensitivityRow {
            label,
            nnz: s.nnz,
            mean_deg: s.mean_neighbors,
            islands: s.island_count,
            rho: fit.spatial_param,
            rho_se: fit.spatial_param_se,
            log_lik: fit.log_lik,
            direct: brb.direct.point,
            indirect: brb.indirect.point,
            total: brb.total.point,
            spill_share_pct: 100.0 * brb.indirect.point / brb.total.point,
        });
    }
    for (label, ws) in [
        ("k-NN (k = 10, Haversine)", &w_k10),
        ("IDW d^-2 (450 km cap)", &w_idw),
    ] {
        let s = ws.summary()?;
        let fit = fit_sdm_mle(&y, &x, ws, Some(&x_names), &cfg_fisher)?;
        let imp = compute_impacts(&fit, ws, &imp_cfg)?;
        let brb = &imp.variables[2];
        sensitivity.push(PolicySensitivityRow {
            label,
            nnz: s.nnz,
            mean_deg: s.mean_neighbors,
            islands: s.island_count,
            rho: fit.spatial_param,
            rho_se: fit.spatial_param_se,
            log_lik: fit.log_lik,
            direct: brb.direct.point,
            indirect: brb.indirect.point,
            total: brb.total.point,
            spill_share_pct: 100.0 * brb.indirect.point / brb.total.point,
        });
    }

    Ok(PolicyStudySummary {
        n,
        k_nn,
        nnz: summary.nnz,
        s0: summary.s0,
        s1: summary.s1,
        s2: summary.s2,
        is_symmetric: summary.is_symmetric,
        omega_min: bounds.omega_min,
        omega_max: bounds.omega_max,
        rho_min: bounds.rho_min,
        rho_max: bounds.rho_max,
        moran_i: moran.statistic,
        moran_z: moran.z_randomization,
        moran_p_perm: moran
            .permutation
            .map_or(moran.p_randomization, |p| p.p_value_two_sided),
        geary_c: geary.statistic,
        geary_z: geary.z_randomization,
        geary_p_perm: geary
            .permutation
            .map_or(geary.p_randomization, |p| p.p_value_two_sided),
        lisa_counts,
        lisa_global_diff,
        gi_hot,
        gi_cold,
        ols_moran_i: ols_moran.statistic,
        ols_moran_z: ols_moran.z_score,
        ols_moran_p: ols_moran.p_value,
        lm_err: (lm.lm_error.statistic, lm.lm_error.p_value),
        lm_lag: (lm.lm_lag.statistic, lm.lm_lag.p_value),
        rlm_err: (lm.rlm_error.statistic, lm.rlm_error.p_value),
        rlm_lag: (lm.rlm_lag.statistic, lm.rlm_lag.p_value),
        lm_sarma: (lm.lm_sarma.statistic, lm.lm_sarma.p_value),
        lm_identity_err,
        x_names,
        ols,
        sar,
        sem,
        sdm,
        sdm_qmle,
        lr_sdm_sar: (lr_sdm_sar.statistic, lr_sdm_sar.df, lr_sdm_sar.p_value),
        lr_cf: (lr_cf.statistic, lr_cf.df, lr_cf.p_value),
        wald_durbin: (wt_durbin.statistic, wt_durbin.df, wt_durbin.p_value),
        res_moran_sar: (rm_sar.statistic, rm_sar.p_randomization),
        res_moran_sem: (rm_sem.statistic, rm_sem.p_randomization),
        res_moran_sdm: (rm_sdm.statistic, rm_sdm.p_randomization),
        impacts_sar,
        impacts_sdm,
        max_impact_add_err,
        sensitivity,
    })
}

// ============================================================================
// Part IV — Console Formatting & Publication-Ready LaTeX Tables
// ============================================================================

fn print_part_i(sar: &[McSarRow], sdm: &[McSdmRow], sem: &[McSemRow], qmle: &[McQmleRow]) {
    println!("================================================================================");
    println!("PART I — MONTE CARLO FINITE-SAMPLE ACCURACY & 95% CI COVERAGE (R = {MC_REPS} reps)");
    println!("================================================================================");

    println!("\n[I.A] SAR DGP (Queen Row-Std, rho0 = 0.50, beta = [1.0, 2.0, -1.5], sigma = 1.0)");
    println!(
        "{:>4}  {:<18} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "n", "Estimator/Param", "Bias", "RMSE", "EmpSD", "MeanSE", "Cov95%"
    );
    println!("{}", "-".repeat(74));
    for r in sar {
        let items = [
            ("OLS  beta_1", r.ols_b1),
            ("SAR  rho", r.rho),
            ("SAR  beta_1", r.b1),
            ("SAR  beta_2", r.b2),
            ("SAR  sigma^2", r.sigma2),
            ("SAR  Direct(x1)", r.dir_x1),
            ("SAR  Total(x1)", r.tot_x1),
        ];
        for (lbl, st) in items {
            println!(
                "{:>4}  {:<18} {:>+9.4} {:>9.4} {:>9.4} {:>9.4} {:>7.1}%",
                r.n, lbl, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }

    println!(
        "\n[I.B] SDM DGP (rho0 = 0.45, beta = [1.0, 1.5, -1.0], theta = [0.75, -0.50], sigma = 1.0)"
    );
    println!(
        "{:>4}  {:<18} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "n", "Estimator/Param", "Bias", "RMSE", "EmpSD", "MeanSE", "Cov95%"
    );
    println!("{}", "-".repeat(74));
    for r in sdm {
        let items = [
            ("SDM  rho", r.sdm_rho),
            ("SDM  beta_1", r.sdm_b1),
            ("SDM  theta_1", r.sdm_t1),
            ("SAR* rho (misspec)", r.sar_rho),
            ("SAR* beta_1", r.sar_b1),
        ];
        for (lbl, st) in items {
            println!(
                "{:>4}  {:<18} {:>+9.4} {:>9.4} {:>9.4} {:>9.4} {:>7.1}%",
                r.n, lbl, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }

    println!("\n[I.C] SEM DGP (lambda0 = 0.50, beta = [1.0, 2.0, -1.5], sigma = 1.0)");
    println!(
        "{:>4}  {:<18} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "n", "Estimator/Param", "Bias", "RMSE", "EmpSD", "MeanSE", "Cov95%"
    );
    println!("{}", "-".repeat(74));
    for r in sem {
        let items = [
            ("SEM  lambda", r.sem_lam),
            ("SEM  beta_1", r.sem_b1),
            ("OLS  beta_1", r.ols_b1),
        ];
        for (lbl, st) in items {
            println!(
                "{:>4}  {:<18} {:>+9.4} {:>9.4} {:>9.4} {:>9.4} {:>7.1}%",
                r.n, lbl, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }

    println!(
        "\n[I.D] Non-Gaussian chi^2_3 SAR DGP (rho0 = 0.50, skew = 1.63, excess kurt = 4.0): Fisher vs Lee (2004) QMLE"
    );
    println!(
        "{:>4}  {:<18} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "n", "Param (SE Mode)", "Bias", "RMSE", "EmpSD", "MeanSE", "Cov95%"
    );
    println!("{}", "-".repeat(74));
    for r in qmle {
        let items = [
            ("rho (Fisher)", r.fisher_rho),
            ("rho (QMLE)", r.qmle_rho),
            ("beta_1 (Fisher)", r.fisher_b1),
            ("beta_1 (QMLE)", r.qmle_b1),
            ("sigma^2 (Fisher)", r.fisher_s2),
            ("sigma^2 (QMLE)", r.qmle_s2),
        ];
        for (lbl, st) in items {
            println!(
                "{:>4}  {:<18} {:>+9.4} {:>9.4} {:>9.4} {:>9.4} {:>7.1}%",
                r.n, lbl, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }
}

fn print_part_ii(rows: &[SizePowerRow]) {
    println!("\n================================================================================");
    println!(
        "PART II — MONTE CARLO SIZE & POWER OF SPATIAL DIAGNOSTICS (alpha = 0.05, R = {MC_REPS} reps)"
    );
    println!("================================================================================");
    println!(
        "{:<10} {:>4} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}",
        "DGP",
        "n",
        "Moran",
        "LM_l",
        "RLM_l",
        "LM_e",
        "RLM_e",
        "SARMA",
        "LR_sar",
        "LR_sem",
        "LR_dur",
        "LR_cf",
        "W_th"
    );
    println!("{}", "-".repeat(94));
    for r in rows {
        println!(
            "{:<10} {:>4} {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}%",
            r.dgp_label,
            r.n,
            r.moran_res,
            r.lm_lag,
            r.rlm_lag,
            r.lm_err,
            r.rlm_err,
            r.lm_sarma,
            r.lr_sar,
            r.lr_sem,
            r.lr_sdm_sar,
            r.lr_cf,
            r.wald_theta,
        );
    }
}

fn print_part_iii(p: &PolicyStudySummary) {
    println!("\n================================================================================");
    println!(
        "PART III — WORKED SYNTHETIC COUNTY POLICY STUDY (n = {}, k = {} Haversine k-NN)",
        p.n, p.k_nn
    );
    println!("  NOTE: Synthetic benchmark calibrated to U.S. county geometry and CDC PLACES +");
    println!("        ACS 5-Year socioeconomic variable scales (not real Census microdata).");
    println!("================================================================================");

    println!("\n[Step 1] CSR Weights Diagnostics:");
    println!(
        "  n = {}, nnz = {}, S0 = {:.2}, S1 = {:.4}, S2 = {:.4}, symmetric = {}",
        p.n, p.nnz, p.s0, p.s1, p.s2, p.is_symmetric
    );
    println!(
        "  Real eigenvalues: [omega_min = {:.4}, omega_max = {:.4}] => valid domain ({:.4}, {:.4})",
        p.omega_min, p.omega_max, p.rho_min, p.rho_max
    );

    println!("\n[Step 2] Global & Local ESDA (M = 9,999 parallel permutations):");
    println!(
        "  Global Moran's I = {:.4} (z_rand = {:.2}, p_perm = {:.4})",
        p.moran_i, p.moran_z, p.moran_p_perm
    );
    println!(
        "  Global Geary's C = {:.4} (z_rand = {:.2}, p_perm = {:.4})",
        p.geary_c, p.geary_z, p.geary_p_perm
    );
    println!(
        "  LISA (BH-FDR, alpha=0.05): HH={}, LH={}, LL={}, HL={}, NS={} | |sum(I_i)/S0 - I| = {:.2e}",
        p.lisa_counts[0],
        p.lisa_counts[1],
        p.lisa_counts[2],
        p.lisa_counts[3],
        p.lisa_counts[4],
        p.lisa_global_diff
    );
    println!(
        "  Getis-Ord Gi* (BH-FDR, alpha=0.05): hotspots = {}, coldspots = {}",
        p.gi_hot, p.gi_cold
    );

    println!("\n[Step 3] Baseline OLS Residual Moran's I & Anselin LM Diagnostics:");
    println!(
        "  Cliff-Ord Residual Moran's I = {:.4} (z = {:.2}, p = {:.3e})",
        p.ols_moran_i, p.ols_moran_z, p.ols_moran_p
    );
    println!(
        "  LM_error = {:.3} (p={:.3e}) | RLM_error = {:.3} (p={:.3e})",
        p.lm_err.0, p.lm_err.1, p.rlm_err.0, p.rlm_err.1
    );
    println!(
        "  LM_lag   = {:.3} (p={:.3e}) | RLM_lag   = {:.3} (p={:.3e})",
        p.lm_lag.0, p.lm_lag.1, p.rlm_lag.0, p.rlm_lag.1
    );
    println!(
        "  LM_sarma = {:.3} (p={:.3e}) | algebraic identity err = {:.2e}",
        p.lm_sarma.0, p.lm_sarma.1, p.lm_identity_err
    );

    println!("\n[Step 4] Spatial MLE Comparison (Dependent variable: poverty_150_pct):");
    println!(
        "  {:<20} {:>11} {:>11} {:>11} {:>11} {:>11}",
        "Parameter", "OLS (HC1)", "SAR MLE", "SEM MLE", "SDM (Fish)", "SDM (QMLE)"
    );
    println!("  {}", "-".repeat(78));
    for (j, name) in p.x_names.iter().enumerate() {
        println!(
            "  {:<20} {:>11.4} {:>11.4} {:>11.4} {:>11.4} {:>11.4}",
            name,
            p.ols.betas[j],
            p.sar.betas[j].estimate,
            p.sem.betas[j].estimate,
            p.sdm.betas[j].estimate,
            p.sdm_qmle.betas[j].estimate,
        );
        println!(
            "  {:<20} ({:>9.4}) ({:>9.4}) ({:>9.4}) ({:>9.4}) ({:>9.4})",
            "",
            p.ols.hc1_std_errors[j],
            p.sar.betas[j].std_error,
            p.sem.betas[j].std_error,
            p.sdm.betas[j].std_error,
            p.sdm_qmle.betas[j].std_error,
        );
    }
    for (j, th) in p.sdm.thetas.iter().enumerate() {
        println!(
            "  {:<20} {:>11} {:>11} {:>11} {:>11.4} {:>11.4}",
            th.name, "—", "—", "—", th.estimate, p.sdm_qmle.thetas[j].estimate
        );
        println!(
            "  {:<20} {:>11} {:>11} {:>11} ({:>9.4}) ({:>9.4})",
            "", "", "", "", th.std_error, p.sdm_qmle.thetas[j].std_error
        );
    }
    println!(
        "  {:<20} {:>11} {:>11.4} {:>11.4} {:>11.4} {:>11.4}",
        "rho / lambda",
        "—",
        p.sar.spatial_param,
        p.sem.spatial_param,
        p.sdm.spatial_param,
        p.sdm_qmle.spatial_param
    );
    println!(
        "  {:<20} {:>11} ({:>9.4}) ({:>9.4}) ({:>9.4}) ({:>9.4})",
        "",
        "",
        p.sar.spatial_param_se,
        p.sem.spatial_param_se,
        p.sdm.spatial_param_se,
        p.sdm_qmle.spatial_param_se
    );
    println!(
        "  {:<20} {:>11.4} {:>11.4} {:>11.4} {:>11.4} {:>11.4}",
        "sigma^2_ML",
        p.ols.sigma2_ml,
        p.sar.sigma2_ml,
        p.sem.sigma2_ml,
        p.sdm.sigma2_ml,
        p.sdm_qmle.sigma2_ml
    );
    println!(
        "  {:<20} {:>11.2} {:>11.2} {:>11.2} {:>11.2} {:>11.2}",
        "Log-likelihood",
        p.ols.log_lik,
        p.sar.log_lik,
        p.sem.log_lik,
        p.sdm.log_lik,
        p.sdm_qmle.log_lik
    );
    println!(
        "  {:<20} {:>11.2} {:>11.2} {:>11.2} {:>11.2} {:>11.2}",
        "AIC", p.ols.aic, p.sar.aic, p.sem.aic, p.sdm.aic, p.sdm_qmle.aic
    );
    println!(
        "  {:<20} {:>11.2} {:>11.2} {:>11.2} {:>11.2} {:>11.2}",
        "BIC", p.ols.bic, p.sar.bic, p.sem.bic, p.sdm.bic, p.sdm_qmle.bic
    );
    println!(
        "  Nested tests: LR(SDM vs SAR) = {:.3} (df={}, p={:.3e}) | Wald(theta=0) = {:.3} (df={}, p={:.3e}) | LR(Common Factor) = {:.3} (df={}, p={:.3e})",
        p.lr_sdm_sar.0, p.lr_sdm_sar.1, p.lr_sdm_sar.2,
        p.wald_durbin.0, p.wald_durbin.1, p.wald_durbin.2,
        p.lr_cf.0, p.lr_cf.1, p.lr_cf.2
    );
    println!(
        "  Residual Moran's I: SAR = {:.4} (p={:.4}) | SEM = {:.4} (p={:.4}) | SDM = {:.4} (p={:.4})",
        p.res_moran_sar.0, p.res_moran_sar.1,
        p.res_moran_sem.0, p.res_moran_sem.1,
        p.res_moran_sdm.0, p.res_moran_sdm.1
    );

    println!(
        "\n[Step 5] LeSage & Pace (2009) Impacts (B = {} exact draws, max |D+I-T| = {:.2e}):",
        p.impacts_sdm.draws_accepted, p.max_impact_add_err
    );
    println!(
        "  {:<20} {:>8} {:>8} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "Covariate (SDM)", "OLS b", "SDM b", "Direct", "Feedback", "Indirect", "Total", "Spill%"
    );
    println!("  {}", "-".repeat(86));
    for v in &p.impacts_sdm.variables {
        let j = v.col_index;
        let beta_sdm = p.sdm.betas[j].estimate;
        let feedback = v.direct.point - beta_sdm;
        let spill_pct = 100.0 * v.indirect.point / v.total.point;
        println!(
            "  {:<20} {:>8.4} {:>8.4} {:>9.4} {:>+9.4} {:>9.4} {:>9.4} {:>7.1}%",
            v.name,
            p.ols.betas[j],
            beta_sdm,
            v.direct.point,
            feedback,
            v.indirect.point,
            v.total.point,
            spill_pct
        );
    }
    println!(
        "  (SAR baseline no_broadband_pct: Direct = {:.4}, Indirect = {:.4}, Total = {:.4}, Spill% = {:.1}%)",
        p.impacts_sar.variables[2].direct.point,
        p.impacts_sar.variables[2].indirect.point,
        p.impacts_sar.variables[2].total.point,
        100.0 * p.impacts_sar.variables[2].indirect.point / p.impacts_sar.variables[2].total.point,
    );

    println!("\n[Step 6] Spatial Weights Sensitivity (SDM, no_broadband_pct):");
    println!(
        "  {:<26} {:>6} {:>6} {:>4} {:>7} {:>7} {:>9} {:>8} {:>8} {:>8} {:>7}",
        "Weight Matrix",
        "nnz",
        "AvgDeg",
        "Isl",
        "rho",
        "SE",
        "LogLik",
        "Direct",
        "Indirect",
        "Total",
        "Spill%"
    );
    println!("  {}", "-".repeat(105));
    for s in &p.sensitivity {
        println!(
            "  {:<26} {:>6} {:>6.2} {:>4} {:>7.4} {:>7.4} {:>9.2} {:>8.4} {:>8.4} {:>8.4} {:>6.1}%",
            s.label,
            s.nnz,
            s.mean_deg,
            s.islands,
            s.rho,
            s.rho_se,
            s.log_lik,
            s.direct,
            s.indirect,
            s.total,
            s.spill_share_pct
        );
    }
}

fn print_latex_tables(
    sar: &[McSarRow],
    sdm: &[McSdmRow],
    sem: &[McSemRow],
    qmle: &[McQmleRow],
    sp: &[SizePowerRow],
    p: &PolicyStudySummary,
) {
    println!("\n================================================================================");
    println!("PART IV — PUBLICATION-READY LATEX TABLES (booktabs + threeparttable)");
    println!("================================================================================");

    // Table 1: Monte Carlo Finite-Sample Accuracy & Coverage
    println!(
        r#"
% --- Table 1: Monte Carlo Finite-Sample Accuracy & 95% CI Coverage ---
\begin{{table}}[htbp]
\centering
\begin{{threeparttable}}
\caption{{Monte Carlo Finite-Sample Estimation Accuracy and 95\% CI Coverage ($R = {MC_REPS}$ Replications)}}
\label{{tab:mc_accuracy}}
\small
\begin{{tabular}}{{lr rrrrr}}
\toprule
DGP / Estimator & $n$ & Bias & RMSE & Emp.\ SD & Mean SE & Cov.\ (\%) \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel A: SAR DGP ($\rho_0 = 0.50$, $\beta = [1.0, 2.0, -1.5]$, $\sigma = 1.0$)}}}} \\"#
    );
    for r in sar {
        for (lbl, st) in [
            (r"OLS $\hat{\beta}_1$", r.ols_b1),
            (r"SAR $\hat{\rho}$", r.rho),
            (r"SAR $\hat{\beta}_1$", r.b1),
            (r"SAR $\hat{\sigma}^2_{\text{ML}}$", r.sigma2),
            (r"SAR Direct($x_1$)", r.dir_x1),
            (r"SAR Total($x_1$)", r.tot_x1),
        ] {
            println!(
                r"{lbl} & {} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} \\",
                r.n, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }
    println!(
        r#"\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel B: SDM DGP ($\rho_0 = 0.45$, $\beta_1 = 1.5$, $\theta_1 = 0.75$) and Misspecified SAR}}}} \\"#
    );
    for r in sdm {
        for (lbl, st) in [
            (r"SDM $\hat{\rho}$", r.sdm_rho),
            (r"SDM $\hat{\beta}_1$", r.sdm_b1),
            (r"SDM $\hat{\theta}_1$", r.sdm_t1),
            (r"SAR* $\hat{\rho}$ (misspec.)", r.sar_rho),
            (r"SAR* $\hat{\beta}_1$ (misspec.)", r.sar_b1),
        ] {
            println!(
                r"{lbl} & {} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} \\",
                r.n, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }
    println!(
        r#"\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel C: SEM DGP ($\lambda_0 = 0.50$, $\beta_1 = 2.0$, $\sigma = 1.0$)}}}} \\"#
    );
    for r in sem {
        for (lbl, st) in [
            (r"SEM $\hat{\lambda}$", r.sem_lam),
            (r"SEM $\hat{\beta}_1$", r.sem_b1),
            (r"OLS $\hat{\beta}_1$", r.ols_b1),
        ] {
            println!(
                r"{lbl} & {} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} \\",
                r.n, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }
    println!(
        r#"\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel D: Non-Gaussian $\chi^2_3$ SAR DGP (Lee 2004 QMLE vs.\ Expected Fisher)}}}} \\"#
    );
    for r in qmle {
        for (lbl, st) in [
            (r"$\hat{\rho}$ (Fisher)", r.fisher_rho),
            (r"$\hat{\rho}$ (QMLE)", r.qmle_rho),
            (r"$\hat{\beta}_1$ (Fisher)", r.fisher_b1),
            (r"$\hat{\beta}_1$ (QMLE)", r.qmle_b1),
            (r"$\hat{\sigma}^2_{\text{ML}}$ (Fisher)", r.fisher_s2),
            (r"$\hat{\sigma}^2_{\text{ML}}$ (QMLE)", r.qmle_s2),
        ] {
            println!(
                r"{lbl} & {} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} \\",
                r.n, st.bias, st.rmse, st.emp_sd, st.mean_se, st.cov_95
            );
        }
    }
    println!(
        r#"\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item Notes: Row-standardized Queen contiguity lattices with spatially correlated $x_1 = (I - 0.6W)^{{-1}}u_1$ (standardized) and i.i.d.\ $x_2 \sim \mathcal{{N}}(0,1)$. Panel D uses centered, unit-variance $\chi^2_3$ innovations (skewness $\sqrt{{8/3}} \approx 1.63$, excess kurtosis $4.0$).
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}"#
    );

    // Table 2: Size & Power
    println!(
        r#"
% --- Table 2: Monte Carlo Size & Power of Spatial Diagnostics ---
\begin{{table}}[htbp]
\centering
\begin{{threeparttable}}
\caption{{Empirical Rejection Rates (\%) of Spatial Specification Tests ($\alpha = 0.05$, $R = {MC_REPS}$)}}
\label{{tab:mc_size_power}}
\scriptsize
\begin{{tabular}}{{lr rrrrrrrrrrr}}
\toprule
DGP & $n$ & $I_{{\text{{res}}}}$ & $\text{{LM}}_\rho$ & $\text{{RLM}}_\rho$ & $\text{{LM}}_\lambda$ & $\text{{RLM}}_\lambda$ & SARMA & $\text{{LR}}_{{\text{{SAR}}}}$ & $\text{{LR}}_{{\text{{SEM}}}}$ & $\text{{LR}}_{{\text{{Dur}}}}$ & $\text{{LR}}_{{\text{{CF}}}}$ & $W_\theta$ \\
\midrule"#
    );
    for r in sp {
        println!(
            r"{} & {} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} \\",
            r.dgp_label,
            r.n,
            r.moran_res,
            r.lm_lag,
            r.rlm_lag,
            r.lm_err,
            r.rlm_err,
            r.lm_sarma,
            r.lr_sar,
            r.lr_sem,
            r.lr_sdm_sar,
            r.lr_cf,
            r.wald_theta
        );
    }
    println!(
        r#"\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item Notes: Entries show percent of replications rejecting $H_0$ at $\alpha = 0.05$. Under Null, nominal size is 5.0\%. Under SEM(0.25), $\text{{LR}}_{{\text{{CF}}}}$ tests the valid common-factor restriction ($\theta + \lambda\beta^* = 0$).
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}"#
    );

    // Table 3: Policy Study Regression Table
    let tex_names = [
        "Intercept",
        "No HS Diploma (\\%)",
        "Housing Burden (\\%)",
        "No Broadband (\\%)",
        "Log Population",
    ];
    let tex_w_names = [
        "$W \\times$ No HS Diploma",
        "$W \\times$ Housing Burden",
        "$W \\times$ No Broadband",
        "$W \\times$ Log Population",
    ];
    println!(
        r#"
% --- Table 3: Worked County Policy Study Regressions ---
\begin{{table}}[htbp]
\centering
\begin{{threeparttable}}
\caption{{Synthetic County Policy Study: Determinants of Poverty Below 150\% FPL ($n = {}, k = {}$ Haversine)}}
\label{{tab:policy_mle}}
\small
\begin{{tabular}}{{l ccccc}}
\toprule
Variable & OLS (HC1) & SAR MLE & SEM MLE & SDM (Fisher) & SDM (QMLE) \\
\midrule"#,
        p.n, p.k_nn
    );
    for (j, nm) in tex_names.iter().enumerate() {
        let p_ols = if p.ols.hc1_std_errors[j] > 0.0 {
            let z = (p.ols.betas[j] / p.ols.hc1_std_errors[j]).abs();
            spatial_core::linalg::normal_two_sided_p(z).unwrap_or(1.0)
        } else {
            1.0
        };
        println!(
            r"{nm} & {:.4}{} & {:.4}{} & {:.4}{} & {:.4}{} & {:.4}{} \\",
            p.ols.betas[j],
            stars(p_ols),
            p.sar.betas[j].estimate,
            stars(p.sar.betas[j].p_value),
            p.sem.betas[j].estimate,
            stars(p.sem.betas[j].p_value),
            p.sdm.betas[j].estimate,
            stars(p.sdm.betas[j].p_value),
            p.sdm_qmle.betas[j].estimate,
            stars(p.sdm_qmle.betas[j].p_value),
        );
        println!(
            r" & ({:.4}) & ({:.4}) & ({:.4}) & ({:.4}) & ({:.4}) \\",
            p.ols.hc1_std_errors[j],
            p.sar.betas[j].std_error,
            p.sem.betas[j].std_error,
            p.sdm.betas[j].std_error,
            p.sdm_qmle.betas[j].std_error,
        );
    }
    for (j, nm) in tex_w_names.iter().enumerate() {
        println!(
            r"{nm} & --- & --- & --- & {:.4}{} & {:.4}{} \\",
            p.sdm.thetas[j].estimate,
            stars(p.sdm.thetas[j].p_value),
            p.sdm_qmle.thetas[j].estimate,
            stars(p.sdm_qmle.thetas[j].p_value),
        );
        println!(
            r" & & & & ({:.4}) & ({:.4}) \\",
            p.sdm.thetas[j].std_error, p.sdm_qmle.thetas[j].std_error
        );
    }
    println!(
        r#"\midrule
$\rho$ or $\lambda$ & --- & {:.4}{} & {:.4}{} & {:.4}{} & {:.4}{} \\
 & & ({:.4}) & ({:.4}) & ({:.4}) & ({:.4}) \\
$\hat{{\sigma}}^2_{{\text{{ML}}}}$ & {:.4} & {:.4} & {:.4} & {:.4} & {:.4} \\
Log-likelihood & {:.2} & {:.2} & {:.2} & {:.2} & {:.2} \\
AIC & {:.2} & {:.2} & {:.2} & {:.2} & {:.2} \\
BIC & {:.2} & {:.2} & {:.2} & {:.2} & {:.2} \\
Residual Moran's $I$ & {:.4} & {:.4} & {:.4} & {:.4} & {:.4} \\
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item Notes: Synthetic benchmark calibrated to U.S.\ county geometry and CDC PLACES + ACS 5-Year variable scales (not real Census microdata). $^{{***}}\,p<0.01$, $^{{**}}\,p<0.05$, $^{{*}}\,p<0.10$. Nested tests: $\text{{LR}}(\text{{SDM vs.\ SAR}}) = {:.2}$ ($p = {:.2e}$), $\text{{Wald}}(\theta = 0) = {:.2}$ ($p = {:.2e}$), $\text{{LR}}(\text{{Common Factor}}) = {:.2}$ ($p = {:.2e}$).
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}"#,
        p.sar.spatial_param,
        stars(p.sar.spatial_param_p),
        p.sem.spatial_param,
        stars(p.sem.spatial_param_p),
        p.sdm.spatial_param,
        stars(p.sdm.spatial_param_p),
        p.sdm_qmle.spatial_param,
        stars(p.sdm_qmle.spatial_param_p),
        p.sar.spatial_param_se,
        p.sem.spatial_param_se,
        p.sdm.spatial_param_se,
        p.sdm_qmle.spatial_param_se,
        p.ols.sigma2_ml,
        p.sar.sigma2_ml,
        p.sem.sigma2_ml,
        p.sdm.sigma2_ml,
        p.sdm_qmle.sigma2_ml,
        p.ols.log_lik,
        p.sar.log_lik,
        p.sem.log_lik,
        p.sdm.log_lik,
        p.sdm_qmle.log_lik,
        p.ols.aic,
        p.sar.aic,
        p.sem.aic,
        p.sdm.aic,
        p.sdm_qmle.aic,
        p.ols.bic,
        p.sar.bic,
        p.sem.bic,
        p.sdm.bic,
        p.sdm_qmle.bic,
        p.ols_moran_i,
        p.res_moran_sar.0,
        p.res_moran_sem.0,
        p.res_moran_sdm.0,
        p.res_moran_sdm.0,
        p.lr_sdm_sar.0,
        p.lr_sdm_sar.2,
        p.wald_durbin.0,
        p.wald_durbin.2,
        p.lr_cf.0,
        p.lr_cf.2,
    );

    // Table 4: Impacts & W-Sensitivity
    println!(
        r#"
% --- Table 4: LeSage & Pace (2009) Impacts & Spatial Weights Sensitivity ---
\begin{{table}}[htbp]
\centering
\begin{{threeparttable}}
\caption{{LeSage--Pace (2009) Impact Decomposition ($B = {}$) and Spatial Weights Sensitivity}}
\label{{tab:policy_impacts}}
\small
\begin{{tabular}}{{l rrrrr}}
\toprule
\multicolumn{{6}}{{l}}{{\textit{{Panel A: Baseline SDM Impact Multipliers (k = 6 Haversine k-NN)}}}} \\
Covariate & Direct & 95\% CI & Indirect & Total & Spill.\ (\%) \\
\midrule"#,
        p.impacts_sdm.draws_accepted
    );
    let imp_labels = [
        "No HS Diploma (\\%)",
        "Housing Burden (\\%)",
        "No Broadband (\\%)",
        "Log Population",
    ];
    for (v, lbl) in p.impacts_sdm.variables.iter().zip(imp_labels.iter()) {
        let spill = 100.0 * v.indirect.point / v.total.point;
        println!(
            r"{lbl} & {:.4} & [{:.4}, {:.4}] & {:.4} & {:.4} & {:.1}\% \\",
            v.direct.point,
            v.direct.ci_lower,
            v.direct.ci_upper,
            v.indirect.point,
            v.total.point,
            spill
        );
    }
    println!(
        r#"\midrule
\multicolumn{{6}}{{l}}{{\textit{{Panel B: Spatial Weights Sensitivity (SDM, No Broadband \%)}}}} \\
Weights Matrix $W$ & $\hat{{\rho}}$ & Log-Lik & Direct & Indirect & Total \\
\midrule"#
    );
    for s in &p.sensitivity {
        let lbl_tex = s.label.replace("d^-2", "$d^{-2}$").replace("k =", "$k =$");
        println!(
            r"{lbl_tex} & {:.4} & {:.2} & {:.4} & {:.4} & {:.4} \\",
            s.rho, s.log_lik, s.direct, s.indirect, s.total
        );
    }
    println!(
        r#"\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item Notes: Direct, indirect, and total impacts evaluated at the MLE with $B = {}$ stationary Monte Carlo draws from $\mathcal{{N}}(\hat{{\psi}}, \hat{{\Sigma}}_\psi)$ and exact trace evaluation. Exact additivity holds to $|\text{{Direct}} + \text{{Indirect}} - \text{{Total}}| \le {:.2e}$.
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}"#,
        p.impacts_sdm.draws_accepted, p.max_impact_add_err
    );
}

// ============================================================================
// Entry Point
// ============================================================================

fn run() -> SpatialResult<()> {
    let t_total = Instant::now();
    println!("spatial-rs — Worked PhD Empirical Replication & Monte Carlo Study");
    println!(
        "Threads: {} | MC replications per cell: {} | Policy n: 400 (synthetic)",
        compute_worker_threads(),
        MC_REPS
    );

    let t1 = Instant::now();
    let sar_rows = run_part_i_sar()?;
    let sdm_rows = run_part_i_sdm()?;
    let sem_rows = run_part_i_sem()?;
    let qmle_rows = run_part_i_qmle()?;
    let t1_s = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let sp_rows = run_part_ii_size_power()?;
    let t2_s = t2.elapsed().as_secs_f64();

    let t3 = Instant::now();
    let policy = run_part_iii_policy_study()?;
    let t3_s = t3.elapsed().as_secs_f64();

    print_part_i(&sar_rows, &sdm_rows, &sem_rows, &qmle_rows);
    print_part_ii(&sp_rows);
    print_part_iii(&policy);
    print_latex_tables(
        &sar_rows, &sdm_rows, &sem_rows, &qmle_rows, &sp_rows, &policy,
    );

    println!(
        "\nTimings: Part I = {:.2}s | Part II = {:.2}s | Part III = {:.2}s | Total = {:.2}s",
        t1_s,
        t2_s,
        t3_s,
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
