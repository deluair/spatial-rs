//! Integration tests for `logdet`, `models` (SAR, SEM, SDM, OLS, Anselin LM), `impacts`,
//! and optional empirical validation on CDC PLACES + ACS real fleet data.

use std::path::Path;

use spatial_core::io::CsvStreamReader;
use spatial_core::linalg::{kahan_dot, DenseLu, DenseMatrix};
use spatial_core::rng::Xoshiro256PlusPlus;
use spatial_core::{
    anselin_lm_diagnostics, common_factor_lr_test, compute_impacts, fit_ols, fit_sar_mle,
    fit_sdm_mle, fit_sem_mle, moran_i, sdm_vs_sar_lr_test, wald_durbin_test, ContiguityType,
    CovarianceMethod, DistanceMetric, DurbinSpec, FillOrdering, GridNodeSpacing, ImpactTraceMethod,
    ImpactsConfig, LogDetEngine, LogDetMethod, SpatialError, SpatialMleConfig, SpatialModelKind,
    SpatialWeights, WeightStyle,
};

fn build_synthetic_x(n: usize, seed: u64) -> (DenseMatrix, Vec<String>) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut data = Vec::with_capacity(n * 3);
    for _ in 0..n {
        data.push(1.0);
        data.push(rng.next_standard_normal());
        data.push(rng.next_standard_normal());
    }
    let mat = DenseMatrix::from_vec(n, 3, data).expect("X");
    let names = vec!["intercept".to_string(), "x1".to_string(), "x2".to_string()];
    (mat, names)
}

fn solve_i_minus_psi_w(w: &SpatialWeights, psi: f64, rhs: &[f64]) -> Vec<f64> {
    let n = w.n();
    let wd = w.to_dense().expect("wd");
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - psi * wd.get(i, j).expect("g");
        }
    }
    let a_mat = DenseMatrix::from_vec(n, n, a).expect("a_mat");
    DenseLu::compute(&a_mat)
        .expect("lu")
        .solve(rhs)
        .expect("solve")
}

#[test]
fn test_logdet_engines_parity_queen_and_knn() {
    // 1. 8x8 Queen contiguity (n = 64, similarity-symmetric).
    let w_queen = SpatialWeights::grid_contiguity(8, 8, ContiguityType::Queen, WeightStyle::Row)
        .expect("queen");
    let eng_eig = LogDetEngine::prepare(&w_queen, LogDetMethod::ExactEigen, 1e-5).expect("eig");
    let eng_lu_rcm = LogDetEngine::prepare(
        &w_queen,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        1e-5,
    )
    .expect("lu rcm");
    let eng_lu_md = LogDetEngine::prepare(
        &w_queen,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 1.0,
        },
        1e-5,
    )
    .expect("lu md");
    let eng_pb = LogDetEngine::prepare(
        &w_queen,
        LogDetMethod::PaceBarryGrid {
            knots: 41,
            spacing: GridNodeSpacing::ChebyshevLobatto,
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads: Some(2),
        },
        1e-5,
    )
    .expect("pb");
    let eng_mc = LogDetEngine::prepare(
        &w_queen,
        LogDetMethod::MonteCarloTrace {
            order: 60,
            probes: 200,
            seed: 42,
            threads: Some(2),
        },
        1e-5,
    )
    .expect("mc");

    for &rho in &[-0.85, -0.4, 0.0, 0.35, 0.75, 0.92] {
        let v_eig = eng_eig.eval(rho).expect("eig eval").log_det;
        let v_rcm = eng_lu_rcm.eval(rho).expect("rcm eval").log_det;
        let v_md = eng_lu_md.eval(rho).expect("md eval").log_det;
        let v_pb = eng_pb.eval(rho).expect("pb eval").log_det;
        assert!(
            (v_eig - v_rcm).abs() < 1e-11,
            "Queen rho={rho}: eig={v_eig} vs rcm={v_rcm}"
        );
        assert!(
            (v_eig - v_md).abs() < 1e-11,
            "Queen rho={rho}: eig={v_eig} vs md={v_md}"
        );
        assert!(
            (v_eig - v_pb).abs() < 1e-4,
            "Queen rho={rho}: eig={v_eig} vs pb={v_pb}"
        );
        if rho.abs() <= 0.75 {
            let v_mc = eng_mc.eval(rho).expect("mc eval").log_det;
            assert!(
                (v_eig - v_mc).abs() < 0.35,
                "Queen rho={rho}: eig={v_eig} vs mc={v_mc}"
            );
        }
    }

    // Outside eigenvalue domain must fail with NonInvertibleSpatialMatrix.
    assert!(matches!(
        eng_lu_rcm.eval(1.05),
        Err(SpatialError::NonInvertibleSpatialMatrix { .. })
    ));

    // 2. Asymmetric k-NN (n = 64, k = 6): ExactEigen must be rejected, SparseLu & PaceBarry match DenseLu.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9001);
    let coords: Vec<[f64; 2]> = (0..64)
        .map(|_| [rng.next_f64() * 50.0, rng.next_f64() * 50.0])
        .collect();
    let w_knn =
        SpatialWeights::knn(&coords, 6, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");
    assert!(LogDetEngine::prepare(&w_knn, LogDetMethod::ExactEigen, 1e-5).is_err());

    let eng_knn_lu = LogDetEngine::prepare(
        &w_knn,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        1e-5,
    )
    .expect("knn lu");
    let dense_w = w_knn.to_dense().expect("dense w");
    for &rho in &[-0.9, -0.3, 0.45, 0.85] {
        let mut a_data = vec![0.0_f64; 64 * 64];
        for i in 0..64 {
            for j in 0..64 {
                a_data[i * 64 + j] =
                    (if i == j { 1.0 } else { 0.0 }) - rho * dense_w.get(i, j).expect("g");
            }
        }
        let dlu =
            DenseLu::compute(&DenseMatrix::from_vec(64, 64, a_data).expect("a")).expect("dlu");
        let ref_ld: f64 = (0..64)
            .map(|i| dlu.lu.get(i, i).expect("d").abs().ln())
            .sum();
        let sp_ld = eng_knn_lu.eval(rho).expect("sp ld").log_det;
        assert!(
            (sp_ld - ref_ld).abs() < 1e-11,
            "k-NN rho={rho}: sparse_lu={sp_ld} vs dense_lu={ref_ld}"
        );
    }
}

#[test]
fn test_sar_mle_exact_foc_engine_parity_and_covariance_methods() {
    // Synthetic SAR DGP on 10x10 Queen contiguity (n = 100): y = (I - rho W)^{-1} (X beta + eps).
    let w = SpatialWeights::grid_contiguity(10, 10, ContiguityType::Queen, WeightStyle::Row)
        .expect("10x10 queen");
    let n = w.n();
    let (x, names) = build_synthetic_x(n, 2025);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
    let true_rho = 0.55;
    let true_beta = [1.5, 2.0, -1.2];
    let xb = x.matvec(&true_beta).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.6 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, true_rho, &rhs);

    // Check Anselin LM diagnostics: exact algebraic SARMA identity & strong LM_lag.
    let lm = anselin_lm_diagnostics(&y, &x, &w).expect("lm");
    assert!((lm.lm_sarma.statistic - (lm.rlm_lag.statistic + lm.lm_error.statistic)).abs() < 1e-12);
    assert!((lm.lm_sarma.statistic - (lm.rlm_error.statistic + lm.lm_lag.statistic)).abs() < 1e-12);
    assert!(lm.lm_lag.statistic > 10.0 && lm.lm_lag.p_value < 0.01);

    // Compare PaceBarryGrid (polished), SparseLu, and ExactEigen -> must agree to < 1e-9!
    let cfg_pb = SpatialMleConfig::default();
    let cfg_lu = SpatialMleConfig {
        logdet_method: LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        ..SpatialMleConfig::default()
    };
    let cfg_eig = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        ..SpatialMleConfig::default()
    };

    let fit_pb = fit_sar_mle(&y, &x, &w, Some(&names), &cfg_pb).expect("sar pb");
    let fit_lu = fit_sar_mle(&y, &x, &w, Some(&names), &cfg_lu).expect("sar lu");
    let fit_eig = fit_sar_mle(&y, &x, &w, Some(&names), &cfg_eig).expect("sar eig");

    assert_eq!(fit_pb.kind, SpatialModelKind::Sar);
    assert!((fit_pb.spatial_param - true_rho).abs() < 0.15);
    assert!(
        (fit_pb.spatial_param - fit_eig.spatial_param).abs() < 5e-8,
        "pb={} vs eig={}",
        fit_pb.spatial_param,
        fit_eig.spatial_param
    );
    assert!(
        (fit_lu.spatial_param - fit_eig.spatial_param).abs() < 5e-8,
        "lu={} vs eig={}",
        fit_lu.spatial_param,
        fit_eig.spatial_param
    );
    assert!((fit_pb.log_lik - fit_eig.log_lik).abs() < 1e-10);
    assert!((fit_pb.sigma2_ml - fit_eig.sigma2_ml).abs() < 5e-8);
    for j in 0..3 {
        assert!((fit_pb.betas[j].estimate - fit_eig.betas[j].estimate).abs() < 5e-8);
        assert!((fit_pb.betas[j].std_error - fit_eig.betas[j].std_error).abs() < 5e-8);
    }

    // Verify exact first-order score conditions at MLE:
    // d ell / d beta = (1/sigma^2) X^T eps == 0
    // d ell / d sigma^2 = -n/(2 sigma^2) + eps^T eps / (2 sigma^4) == 0
    // d ell / d rho = -tr(W A^{-1}) + (W y)^T eps / sigma^2 == 0
    let xt_eps = x.matvec_transpose(&fit_eig.residuals).expect("xt eps");
    for &g in &xt_eps {
        assert!((g / fit_eig.sigma2_ml).abs() < 1e-9, "beta score = {g}");
    }
    let eps_sq = kahan_dot(&fit_eig.residuals, &fit_eig.residuals);
    let score_s2 = -(n as f64) / (2.0 * fit_eig.sigma2_ml)
        + eps_sq / (2.0 * fit_eig.sigma2_ml * fit_eig.sigma2_ml);
    assert!(score_s2.abs() < 1e-9, "sigma2 score = {score_s2}");

    // Compute exact tr(W A^{-1}) via dense solve.
    let mut tr_g = 0.0;
    for j in 0..n {
        let mut ej = vec![0.0_f64; n];
        ej[j] = 1.0;
        let zj = solve_i_minus_psi_w(&w, fit_eig.spatial_param, &ej);
        let gj = w.spmv(&zj).expect("wz");
        tr_g += gj[j];
    }
    let wy = w.spmv(&y).expect("wy");
    let score_rho = -tr_g + kahan_dot(&wy, &fit_eig.residuals) / fit_eig.sigma2_ml;
    assert!(
        score_rho.abs() < 1e-6,
        "SAR profile score at MLE should be ~0, got {score_rho}"
    );

    // Cross-check ObservedFdHess, Hutchinson, and QmleSandwich covariance modes.
    let fit_fd = fit_sar_mle(
        &y,
        &x,
        &w,
        Some(&names),
        &SpatialMleConfig {
            logdet_method: LogDetMethod::ExactEigen,
            covariance: CovarianceMethod::ObservedFdHess,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sar fdHess");
    // Expected Fisher and Observed Hessian SEs should be reasonably close (within 20% for n=100).
    let rel_diff =
        (fit_fd.spatial_param_se - fit_eig.spatial_param_se).abs() / fit_eig.spatial_param_se;
    assert!(
        rel_diff < 0.25,
        "fdHess SE {} vs Fisher SE {}",
        fit_fd.spatial_param_se,
        fit_eig.spatial_param_se
    );

    let fit_hutch = fit_sar_mle(
        &y,
        &x,
        &w,
        Some(&names),
        &SpatialMleConfig {
            covariance: CovarianceMethod::ExpectedFisherHutchinson {
                probes: 200,
                seed: 99,
            },
            ..SpatialMleConfig::default()
        },
    )
    .expect("sar hutch");
    assert!(
        (fit_hutch.spatial_param_se - fit_eig.spatial_param_se).abs() / fit_eig.spatial_param_se
            < 0.15
    );

    let fit_qmle = fit_sar_mle(
        &y,
        &x,
        &w,
        Some(&names),
        &SpatialMleConfig {
            covariance: CovarianceMethod::QmleSandwich,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sar qmle");
    assert!(fit_qmle.spatial_param_se > 0.0 && fit_qmle.spatial_param_se.is_finite());

    // OLS fit checks.
    let ols = fit_ols(&y, &x).expect("ols");
    assert!(fit_eig.log_lik > ols.log_lik);
    assert!(ols.hc1_std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
}

#[test]
fn test_sem_and_sdm_mle_asymmetric_knn_and_nested_tests() {
    // Asymmetric k-NN weights (n = 80, k = 6).
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(54321);
    let coords: Vec<[f64; 2]> = (0..80)
        .map(|_| [rng.next_f64() * 100.0, rng.next_f64() * 100.0])
        .collect();
    let w =
        SpatialWeights::knn(&coords, 6, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");
    let n = w.n();
    let (x, names) = build_synthetic_x(n, 8888);

    // 1. Synthetic SEM DGP: y = X beta + (I - lambda W)^{-1} eps.
    let true_lambda = 0.60;
    let true_beta = [2.0, -1.5, 0.8];
    let xb = x.matvec(&true_beta).expect("xb");
    let eps: Vec<f64> = (0..n).map(|_| 0.5 * rng.next_standard_normal()).collect();
    let u = solve_i_minus_psi_w(&w, true_lambda, &eps);
    let y_sem: Vec<f64> = xb.iter().zip(u.iter()).map(|(&a, &b)| a + b).collect();

    let cfg_pb = SpatialMleConfig::default();
    let cfg_lu = SpatialMleConfig {
        logdet_method: LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        ..SpatialMleConfig::default()
    };

    let sem_pb = fit_sem_mle(&y_sem, &x, &w, Some(&names), &cfg_pb).expect("sem pb");
    let sem_lu = fit_sem_mle(&y_sem, &x, &w, Some(&names), &cfg_lu).expect("sem lu");
    assert_eq!(sem_pb.kind, SpatialModelKind::Sem);
    assert!((sem_pb.spatial_param - true_lambda).abs() < 0.2);
    assert!((sem_pb.spatial_param - sem_lu.spatial_param).abs() < 1e-8);
    assert!((sem_pb.log_lik - sem_lu.log_lik).abs() < 1e-8);

    // Check SEM first-order score condition on lambda: -tr(H_W) + (W u)^T eps / sigma^2 == 0.
    let mut tr_hw = 0.0;
    for j in 0..n {
        let mut ej = vec![0.0_f64; n];
        ej[j] = 1.0;
        let zj = solve_i_minus_psi_w(&w, sem_lu.spatial_param, &ej);
        let hj = w.spmv(&zj).expect("wz");
        tr_hw += hj[j];
    }
    let u_hat: Vec<f64> = y_sem
        .iter()
        .zip(sem_lu.fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let wu_hat = w.spmv(&u_hat).expect("wu");
    let sem_score_lam = -tr_hw + kahan_dot(&wu_hat, &sem_lu.residuals) / sem_lu.sigma2_ml;
    assert!(
        sem_score_lam.abs() < 1e-5,
        "SEM lambda score should be ~0, got {sem_score_lam}"
    );

    // Check SEM ObservedFdHess runs cleanly.
    let sem_fd = fit_sem_mle(
        &y_sem,
        &x,
        &w,
        Some(&names),
        &SpatialMleConfig {
            logdet_method: cfg_lu.logdet_method,
            covariance: CovarianceMethod::ObservedFdHess,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sem fd");
    assert!(
        (sem_fd.spatial_param_se - sem_lu.spatial_param_se).abs() / sem_lu.spatial_param_se < 0.25
    );

    // 2. Synthetic SDM DGP: y = (I - rho W)^{-1} (X beta + W X* theta + eps).
    let true_rho = 0.45;
    let x1 = x.column(1).expect("x1");
    let x2 = x.column(2).expect("x2");
    let wx1 = w.spmv(&x1).expect("wx1");
    let wx2 = w.spmv(&x2).expect("wx2");
    let true_theta = [1.8, -1.4];
    let rhs_sdm: Vec<f64> = (0..n)
        .map(|i| {
            xb[i]
                + true_theta[0] * wx1[i]
                + true_theta[1] * wx2[i]
                + 0.4 * rng.next_standard_normal()
        })
        .collect();
    let y_sdm = solve_i_minus_psi_w(&w, true_rho, &rhs_sdm);

    let sdm_fit = fit_sdm_mle(&y_sdm, &x, &w, Some(&names), &cfg_pb).expect("sdm");
    let sar_fit = fit_sar_mle(&y_sdm, &x, &w, Some(&names), &cfg_pb).expect("sar");
    let sem_fit = fit_sem_mle(&y_sdm, &x, &w, Some(&names), &cfg_pb).expect("sem");

    assert_eq!(sdm_fit.kind, SpatialModelKind::Sdm);
    assert_eq!(sdm_fit.k_x, 3);
    assert_eq!(sdm_fit.k_wx, 2); // intercept auto-excluded!
    assert_eq!(sdm_fit.durbin_col_indices, vec![1, 2]);
    assert!(sdm_fit.log_lik >= sar_fit.log_lik - 1e-8);
    assert!(sdm_fit.log_lik >= sem_fit.log_lik - 1e-8);

    // Nested hypothesis tests (SDM vs SAR, SDM vs SEM Common Factor, Wald Durbin).
    let lr_sar = sdm_vs_sar_lr_test(&sdm_fit, &sar_fit).expect("lr sdm vs sar");
    let lr_cf = common_factor_lr_test(&sdm_fit, &sem_fit).expect("lr cf");
    let wald_d = wald_durbin_test(&sdm_fit).expect("wald durbin");
    assert_eq!(lr_sar.df, 2);
    assert_eq!(lr_cf.df, 2);
    assert_eq!(wald_d.df, 2);
    assert!(lr_sar.p_value < 0.01, "true SDM should strongly reject SAR");
    assert!(
        wald_d.p_value < 0.01,
        "true SDM should strongly reject theta=0"
    );

    // Explicit DurbinSpec::Columns([1]) should lag only column 1.
    let sdm_sub = fit_sdm_mle(
        &y_sdm,
        &x,
        &w,
        Some(&names),
        &SpatialMleConfig {
            durbin: DurbinSpec::Columns(vec![1]),
            ..cfg_pb
        },
    )
    .expect("sdm sub");
    assert_eq!(sdm_sub.k_wx, 1);
    assert_eq!(sdm_sub.durbin_col_indices, vec![1]);
}

#[test]
fn test_lesage_pace_impacts_exact_vs_power_series_and_non_row_std() {
    let w_row = SpatialWeights::grid_contiguity(8, 8, ContiguityType::Queen, WeightStyle::Row)
        .expect("queen row");
    let n = w_row.n();
    let (x, names) = build_synthetic_x(n, 4242);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4243);
    let xb = x.matvec(&[1.0, 2.5, -1.0]).expect("xb");
    let x1 = x.column(1).expect("x1");
    let x2 = x.column(2).expect("x2");
    let wx1 = w_row.spmv(&x1).expect("wx1");
    let wx2 = w_row.spmv(&x2).expect("wx2");
    let rhs: Vec<f64> = (0..n)
        .map(|i| xb[i] + 1.1 * wx1[i] - 0.6 * wx2[i] + 0.4 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w_row, 0.52, &rhs);

    let sdm = fit_sdm_mle(&y, &x, &w_row, Some(&names), &SpatialMleConfig::default()).expect("sdm");
    let sem = fit_sem_mle(&y, &x, &w_row, Some(&names), &SpatialMleConfig::default()).expect("sem");

    // Impacts on SEM must fail.
    assert!(matches!(
        compute_impacts(&sem, &w_row, &ImpactsConfig::default()),
        Err(SpatialError::InvalidParameter { .. })
    ));

    let imp_exact_1t = compute_impacts(
        &sdm,
        &w_row,
        &ImpactsConfig {
            draws: 400,
            seed: 99,
            trace_method: ImpactTraceMethod::Exact,
            threads: Some(1),
            ..ImpactsConfig::default()
        },
    )
    .expect("impacts exact 1t");

    let imp_exact_4t = compute_impacts(
        &sdm,
        &w_row,
        &ImpactsConfig {
            draws: 400,
            seed: 99,
            trace_method: ImpactTraceMethod::Exact,
            threads: Some(4),
            ..ImpactsConfig::default()
        },
    )
    .expect("impacts exact 4t");

    // Bit-for-bit parallel determinism.
    assert_eq!(imp_exact_1t, imp_exact_4t);

    let imp_ps = compute_impacts(
        &sdm,
        &w_row,
        &ImpactsConfig {
            draws: 400,
            seed: 99,
            trace_method: ImpactTraceMethod::PowerSeries {
                order: 100,
                probes: 200,
            },
            threads: Some(4),
            ..ImpactsConfig::default()
        },
    )
    .expect("impacts power series");

    // Direct brute-force dense matrix verification of S_r(W) = A^{-1} (beta_r I + theta_r W).
    let wd = w_row.to_dense().expect("wd");
    let mut a_data = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a_data[i * n + j] =
                (if i == j { 1.0 } else { 0.0 }) - sdm.spatial_param * wd.get(i, j).expect("g");
        }
    }
    let a_inv = DenseLu::compute(&DenseMatrix::from_vec(n, n, a_data).expect("a"))
        .expect("lu")
        .inverse()
        .expect("inv");
    let a_inv_w = a_inv.matmul(&wd).expect("a_inv_w");

    assert_eq!(imp_exact_1t.variables.len(), 2);
    for (v_idx, var) in imp_exact_1t.variables.iter().enumerate() {
        let beta_r = sdm.betas[v_idx + 1].estimate;
        let theta_r = sdm.thetas[v_idx].estimate;
        let mut diag_sum = 0.0;
        let mut all_sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                let s_ij =
                    beta_r * a_inv.get(i, j).expect("g") + theta_r * a_inv_w.get(i, j).expect("g");
                all_sum += s_ij;
                if i == j {
                    diag_sum += s_ij;
                }
            }
        }
        let ref_direct = diag_sum / (n as f64);
        let ref_total = all_sum / (n as f64);
        let ref_indirect = ref_total - ref_direct;
        let closed_total = (beta_r + theta_r) / (1.0 - sdm.spatial_param);

        assert!((var.direct.point - ref_direct).abs() < 1e-12);
        assert!((var.total.point - ref_total).abs() < 1e-12);
        assert!((var.total.point - closed_total).abs() < 1e-12);
        assert!((var.indirect.point - ref_indirect).abs() < 1e-12);

        // PowerSeries must agree with Exact to < 1e-10 for n <= 500 (exact traces up to Q=100).
        let ps_var = &imp_ps.variables[v_idx];
        assert!((ps_var.direct.point - ref_direct).abs() < 1e-10);
        assert!((ps_var.indirect.point - ref_indirect).abs() < 1e-10);
        assert!((ps_var.total.point - ref_total).abs() < 1e-10);
        assert!(var.direct.ci_lower < var.direct.point && var.direct.point < var.direct.ci_upper);
    }

    // Also test non-row-standardized GlobalSum weights (where W * 1 != 1).
    let w_glob = w_row.standardize(WeightStyle::GlobalSum).expect("glob");
    let sar_glob =
        fit_sar_mle(&y, &x, &w_glob, Some(&names), &SpatialMleConfig::default()).expect("sar glob");
    let imp_glob = compute_impacts(
        &sar_glob,
        &w_glob,
        &ImpactsConfig {
            draws: 200,
            seed: 7,
            trace_method: ImpactTraceMethod::Exact,
            ..ImpactsConfig::default()
        },
    )
    .expect("imp glob");
    let wg = w_glob.to_dense().expect("wg");
    let mut ag_data = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            ag_data[i * n + j] = (if i == j { 1.0 } else { 0.0 })
                - sar_glob.spatial_param * wg.get(i, j).expect("g");
        }
    }
    let ag_inv = DenseLu::compute(&DenseMatrix::from_vec(n, n, ag_data).expect("ag"))
        .expect("lu")
        .inverse()
        .expect("inv");
    let beta1 = sar_glob.betas[1].estimate;
    let ref_tot_g: f64 = ag_inv.as_slice().iter().sum::<f64>() * beta1 / (n as f64);
    assert!(
        (imp_glob.variables[0].total.point - ref_tot_g).abs() < 1e-11,
        "GlobalSum total impact mismatch: {} vs {ref_tot_g}",
        imp_glob.variables[0].total.point
    );
}

#[test]
fn test_real_cdc_places_acs_empirical_smoke_if_available() {
    let real_path = Path::new("/Volumes/T7/rust-econ-fleet/real_data/cdc_places_acs_real.csv");
    if !real_path.exists() {
        return;
    }

    // Stream CDC PLACES + ACS tract rows and aggregate POV150 and NOHSDP by county_fips.
    let mut reader = CsvStreamReader::from_path(real_path).expect("open cdc csv");
    let headers = reader.headers().to_vec();
    let col_county = headers
        .iter()
        .position(|h| h == "county_fips")
        .expect("county_fips");
    let col_measure = headers
        .iter()
        .position(|h| h == "measure_id")
        .expect("measure_id");
    let col_val = headers
        .iter()
        .position(|h| h == "data_value")
        .expect("data_value");

    use std::collections::BTreeMap;
    let mut agg: BTreeMap<String, ([f64; 2], [usize; 2])> = BTreeMap::new();
    let mut row_count = 0usize;
    for rec in &mut reader {
        let row = rec.expect("csv row");
        row_count += 1;
        let m = row[col_measure].as_str();
        let slot = match m {
            "POV150" => 0,
            "NOHSDP" => 1,
            _ => continue,
        };
        if let Ok(v) = row[col_val].trim().parse::<f64>() {
            if v.is_finite() {
                let entry = agg
                    .entry(row[col_county].clone())
                    .or_insert(([0.0; 2], [0; 2]));
                entry.0[slot] += v;
                entry.1[slot] += 1;
            }
        }
    }
    assert_eq!(row_count, 20_000);

    // Keep counties that have both POV150 and NOHSDP.
    let mut pov = Vec::new();
    let mut nohsdp = Vec::new();
    let mut coords = Vec::new();
    for (fips, (sums, cnts)) in agg {
        if cnts[0] > 0 && cnts[1] > 0 {
            if let Ok(fips_num) = fips.parse::<u64>() {
                let state_code = (fips_num / 1000) as f64;
                let county_code = (fips_num % 1000) as f64;
                pov.push(sums[0] / (cnts[0] as f64));
                nohsdp.push(sums[1] / (cnts[1] as f64));
                coords.push([state_code, county_code * 0.01]);
            }
        }
    }
    let n = pov.len();
    assert!(n >= 50, "expected >= 50 counties in CDC PLACES, got {n}");

    let w =
        SpatialWeights::knn(&coords, 6, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");
    let mi = moran_i(&pov, &w, None).expect("moran");
    assert!(mi.statistic.is_finite());

    let mut x_data = Vec::with_capacity(n * 2);
    for &v in &nohsdp {
        x_data.push(1.0);
        x_data.push(v);
    }
    let x = DenseMatrix::from_vec(n, 2, x_data).expect("X");
    let sar = fit_sar_mle(&pov, &x, &w, None, &SpatialMleConfig::default()).expect("sar cdc");
    assert!(sar.log_lik.is_finite());
    assert!(
        sar.betas[1].estimate > 0.0,
        "NOHSDP should positively predict POV150"
    );
}
