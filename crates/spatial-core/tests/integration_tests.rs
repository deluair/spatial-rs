//! Comprehensive Stage-6 integration and property test suite for `spatial-core`.
//!
//! Covers:
//! A. Exact closed-form analytical solutions (checked to 1e-10 / 1e-12)
//! B. Finite-difference verification of analytical gradients, Jacobians, and Hessians
//! C. Monte Carlo unbiasedness and confidence-interval coverage on synthetic DGPs
//! D. Numerical invariance (row permutations, scaling, rigid motion, thread determinism)
//! E. Edge-case & robustness checks (collinearity, NaN/Inf, tiny N, islands, extreme parameters)

use std::f64::consts::PI;

use spatial_core::io::{parse_csv_str, read_gal, read_gwt, CooEdge, JsonValue};
use spatial_core::linalg::{
    chi2_cdf, f_cdf, kahan_dot, normal_cdf, student_t_cdf, CholeskyDecomposition, DenseLu,
    DenseMatrix, QrDecomposition,
};
use spatial_core::logdet::CubicSpline1D;
use spatial_core::optimize::{
    brent_minimize, central_diff_hessian, central_diff_hessian_with_steps, BrentConfig,
};
use spatial_core::rng::Xoshiro256PlusPlus;
use spatial_core::{
    anselin_lm_diagnostics, common_factor_lr_test, compute_impacts, fit_ols, fit_sar_mle,
    fit_sdm_mle, fit_sem_mle, geary_c, getis_ord_g, local_moran, moran_i, moran_i_ols_residuals,
    sdm_vs_sar_lr_test, wald_durbin_test, ContiguityType, CovarianceMethod, DistanceMetric,
    DurbinSpec, FillOrdering, GetisOrdConfig, GetisOrdPermMode, GridNodeSpacing, ImpactTraceMethod,
    ImpactsConfig, IslandPolicy, LisaConfig, LisaQuadrant, LocalMoranScaling,
    LocalMoranVarianceMode, LogDetEngine, LogDetMethod, MultiplicityAdjustment, PermutationConfig,
    PolygonGeometry, SelfWeightPolicy, SpatialError, SpatialMleConfig, SpatialWeights, WeightStyle,
};

// ---------------------------------------------------------------------------
// Shared test helpers
// ---------------------------------------------------------------------------

fn build_circulant_weights(n: usize, style: WeightStyle) -> SpatialWeights {
    let mut edges = Vec::with_capacity(2 * n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let next = (i + 1) % n;
        edges.push(CooEdge {
            row: i,
            col: prev,
            weight: 1.0,
        });
        edges.push(CooEdge {
            row: i,
            col: next,
            weight: 1.0,
        });
    }
    SpatialWeights::from_coo(n, &edges, style, IslandPolicy::Reject).expect("circulant weights")
}

fn build_x_with_intercept(n: usize, p_non_const: usize, seed: u64) -> (DenseMatrix, Vec<String>) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let cols = 1 + p_non_const;
    let mut data = Vec::with_capacity(n * cols);
    for _ in 0..n {
        let mut row_ok = Vec::with_capacity(cols);
        row_ok.push(1.0);
        for _ in 0..p_non_const {
            row_ok.push(rng.next_standard_normal());
        }
        data.extend_from_slice(&row_ok);
    }
    let mut names = Vec::with_capacity(cols);
    names.push("intercept".to_string());
    for j in 1..=p_non_const {
        names.push(format!("x{j}"));
    }
    (DenseMatrix::from_vec(n, cols, data).expect("X"), names)
}

fn solve_i_minus_psi_w(w: &SpatialWeights, psi: f64, rhs: &[f64]) -> Vec<f64> {
    let n = w.n();
    let wd = w.to_dense().expect("dense w");
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let eye = if i == j { 1.0 } else { 0.0 };
            a[i * n + j] = eye - psi * wd.get(i, j).expect("w_ij");
        }
    }
    let mat = DenseMatrix::from_vec(n, n, a).expect("A");
    DenseLu::compute(&mat)
        .expect("LU")
        .solve(rhs)
        .expect("solve")
}

fn exact_log_det_dense(w: &SpatialWeights, psi: f64) -> f64 {
    let n = w.n();
    let wd = w.to_dense().expect("dense w");
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let eye = if i == j { 1.0 } else { 0.0 };
            a[i * n + j] = eye - psi * wd.get(i, j).expect("w_ij");
        }
    }
    let mat = DenseMatrix::from_vec(n, n, a).expect("A");
    let lu = DenseLu::compute(&mat).expect("LU");
    (0..n)
        .map(|i| lu.lu.get(i, i).expect("diag").abs().ln())
        .sum()
}

fn compute_g_matrix(w: &SpatialWeights, psi: f64) -> DenseMatrix {
    let n = w.n();
    let wd = w.to_dense().expect("dense w");
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let eye = if i == j { 1.0 } else { 0.0 };
            a[i * n + j] = eye - psi * wd.get(i, j).expect("w_ij");
        }
    }
    let a_mat = DenseMatrix::from_vec(n, n, a).expect("A");
    let a_inv = DenseLu::compute(&a_mat)
        .expect("LU")
        .inverse()
        .expect("A^-1");
    wd.matmul(&a_inv).expect("W A^-1")
}

fn sar_log_lik(y: &[f64], x: &DenseMatrix, w: &SpatialWeights, theta: &[f64]) -> f64 {
    let n = y.len();
    let k = x.ncols();
    let beta = &theta[..k];
    let rho = theta[k];
    let sigma2 = theta[k + 1];
    let ld = exact_log_det_dense(w, rho);
    let wy = w.spmv(y).expect("wy");
    let xb = x.matvec(beta).expect("xb");
    let eps: Vec<f64> = (0..n).map(|i| y[i] - rho * wy[i] - xb[i]).collect();
    let sse = kahan_dot(&eps, &eps);
    let nf = n as f64;
    -0.5 * nf * (2.0 * PI).ln() - 0.5 * nf * sigma2.ln() + ld - sse / (2.0 * sigma2)
}

fn sem_log_lik(y: &[f64], x: &DenseMatrix, w: &SpatialWeights, theta: &[f64]) -> f64 {
    let n = y.len();
    let k = x.ncols();
    let beta = &theta[..k];
    let lam = theta[k];
    let sigma2 = theta[k + 1];
    let ld = exact_log_det_dense(w, lam);
    let xb = x.matvec(beta).expect("xb");
    let u: Vec<f64> = y.iter().zip(xb.iter()).map(|(&yi, &fi)| yi - fi).collect();
    let wu = w.spmv(&u).expect("wu");
    let eps: Vec<f64> = u
        .iter()
        .zip(wu.iter())
        .map(|(&ui, &wui)| ui - lam * wui)
        .collect();
    let sse = kahan_dot(&eps, &eps);
    let nf = n as f64;
    -0.5 * nf * (2.0 * PI).ln() - 0.5 * nf * sigma2.ln() + ld - sse / (2.0 * sigma2)
}

fn sdm_log_lik(
    y: &[f64],
    x: &DenseMatrix,
    wx: &DenseMatrix,
    w: &SpatialWeights,
    theta: &[f64],
) -> f64 {
    let n = y.len();
    let kx = x.ncols();
    let kwx = wx.ncols();
    let beta = &theta[..kx];
    let gamma_wx = &theta[kx..(kx + kwx)];
    let rho = theta[kx + kwx];
    let sigma2 = theta[kx + kwx + 1];
    let ld = exact_log_det_dense(w, rho);
    let wy = w.spmv(y).expect("wy");
    let xb = x.matvec(beta).expect("xb");
    let wxg = wx.matvec(gamma_wx).expect("wxg");
    let eps: Vec<f64> = (0..n)
        .map(|i| y[i] - rho * wy[i] - xb[i] - wxg[i])
        .collect();
    let sse = kahan_dot(&eps, &eps);
    let nf = n as f64;
    -0.5 * nf * (2.0 * PI).ln() - 0.5 * nf * sigma2.ln() + ld - sse / (2.0 * sigma2)
}

fn permute_weights(w: &SpatialWeights, perm: &[usize]) -> SpatialWeights {
    // perm[new_i] = old_i => inv_perm[old_i] = new_i
    let n = w.n();
    let mut inv_perm = vec![0usize; n];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv_perm[old_i] = new_i;
    }
    let mut edges = Vec::with_capacity(w.nnz());
    for (new_i, &old_i) in perm.iter().enumerate() {
        let (cols, vals) = w.row(old_i).expect("row");
        for (&old_j, &wt) in cols.iter().zip(vals.iter()) {
            edges.push(CooEdge {
                row: new_i,
                col: inv_perm[old_j],
                weight: wt,
            });
        }
    }
    SpatialWeights::from_coo(n, &edges, WeightStyle::Binary, IslandPolicy::Reject)
        .and_then(|raw| {
            // Preserve exact input weights directly via CSR without re-normalizing away original values.
            let _ = raw;
            let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for e in edges {
                rows[e.row].push((e.col, e.weight));
            }
            let mut row_ptr = Vec::with_capacity(n + 1);
            let mut col_idx = Vec::with_capacity(w.nnz());
            let mut values = Vec::with_capacity(w.nnz());
            row_ptr.push(0);
            for r in &mut rows {
                r.sort_unstable_by_key(|&(c, _)| c);
                for &(c, v) in r.iter() {
                    col_idx.push(c);
                    values.push(v);
                }
                row_ptr.push(col_idx.len());
            }
            SpatialWeights::from_csr(
                n,
                row_ptr,
                col_idx,
                values,
                WeightStyle::Row,
                IslandPolicy::Reject,
            )
        })
        .expect("permuted CSR")
}

// ===========================================================================
// SECTION A: Exact Closed-Form Analytical Solutions (checked to 1e-10 / 1e-12)
// ===========================================================================

#[test]
fn test_a1_exact_moran_i_and_geary_c_4_cycle() {
    // 4-cycle graph: 0-1-2-3-0 (2-regular symmetric, row-standardized W has entries 0.5).
    // y = [1, 3, 1, 3] => mean = 2, z = [-1, 1, -1, 1].
    // Every neighbor of z_i = -1 has z_j = +1, and vice versa => Wz = [1, -1, 1, -1] = -z.
    // Hence Moran's I = (4 / 4) * (-4 / 4) = -1.0 exactly!
    // Geary's C: (y_i - y_j)^2 = 4 for every edge, sum w_ij (y_i - y_j)^2 = 4 * 4 = 16.
    // C = (4 - 1) * 16 / (2 * 4 * 4) = 48 / 32 = 1.5? Wait: let's check exact formula:
    // sum z_i^2 = 4. sum_{i,j} w_ij (y_i - y_j)^2 = 4 * (0.5*4 + 0.5*4) = 16.
    // C = (n-1) * sum w_ij (y_i - y_j)^2 / (2 * S0 * sum z_i^2) = 3 * 16 / (2 * 4 * 4) = 1.5.
    let w = build_circulant_weights(4, WeightStyle::Row);
    let y = [1.0, 3.0, 1.0, 3.0];

    let summary = w.summary().expect("summary");
    assert_eq!(summary.n, 4);
    assert_eq!(summary.nnz, 8);
    assert!((summary.s0 - 4.0).abs() < 1e-14);
    // S1 = 0.5 * sum (w_ij + w_ji)^2 = 0.5 * 8 * (1.0)^2 = 4.0.
    assert!((summary.s1 - 4.0).abs() < 1e-14);
    // S2 = sum_i (w_{i.} + w_{.i})^2 = 4 * (1 + 1)^2 = 16.0.
    assert!((summary.s2 - 16.0).abs() < 1e-14);

    let m = moran_i(&y, &w, None).expect("moran");
    assert!((m.statistic - (-1.0)).abs() < 1e-12);
    assert!((m.expected - (-1.0 / 3.0)).abs() < 1e-12);
    // b2 = m4 / m2^2 = 1 / 1 = 1.0 for z = [-1, 1, -1, 1].
    assert!((m.kurtosis_b2 - 1.0).abs() < 1e-12);

    // Cliff-Ord Normality variance for n=4, S0=4, S1=4, S2=16:
    // E_N[I^2] = (4^2 * 4 - 4 * 16 + 3 * 16) / (16 * (16 - 1)) = (64 - 64 + 48) / 240 = 0.2.
    // Var_N(I) = 0.2 - (-1/3)^2 = 0.2 - 1/9 = 4/45.
    let expected_var_n = 4.0 / 45.0;
    assert!((m.var_normality - expected_var_n).abs() < 1e-12);

    let g = geary_c(&y, &w, None).expect("geary");
    assert!((g.statistic - 1.5).abs() < 1e-12);
    assert!((g.expected - 1.0).abs() < 1e-12);
}

#[test]
fn test_a2_exact_lisa_and_getis_ord_closed_form() {
    // 4-cycle row-standardized W, y = [1.0, 2.0, 5.0, 4.0] -> mean = 3.0, z = [-2, -1, 2, 1].
    // sum z^2 = 4 + 1 + 4 + 1 = 10, m2 = 2.5.
    let w = build_circulant_weights(4, WeightStyle::Row);
    let y = [1.0, 2.0, 5.0, 4.0];
    let m2 = 2.5_f64;

    let lisa = local_moran(
        &y,
        &w,
        &LisaConfig {
            scaling: LocalMoranScaling::PopulationN,
            variance_mode: LocalMoranVarianceMode::Conditional,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: None,
        },
    )
    .expect("lisa");
    // Symmetric alternating cancellation yields zero local Moran on this vector.
    assert!(lisa.local_i[0].abs() < 1e-14);

    // Asymmetric y2 = [0, 1, 3, 4], mean = 2.0, z2 = [-2, -1, 1, 2], m2_2 = 2.5.
    let y2 = [0.0, 1.0, 3.0, 4.0];
    let z2 = [-2.0, -1.0, 1.0, 2.0];
    let m2_2 = (4.0 + 1.0 + 1.0 + 4.0) / 4.0; // 2.5
    let lisa2 = local_moran(
        &y2,
        &w,
        &LisaConfig {
            scaling: LocalMoranScaling::PopulationN,
            variance_mode: LocalMoranVarianceMode::Conditional,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: None,
        },
    )
    .expect("lisa2");

    // Unit 0: neighbors 1 (z=-1), 3 (z=2) => lag = 0.5*(-1 + 2) = 0.5 => I_0 = (-2 * 0.5) / 2.5 = -0.4.
    // Unit 1: neighbors 0 (z=-2), 2 (z=1) => lag = -0.5 => I_1 = (-1 * -0.5) / 2.5 = +0.2.
    let expected_lag = [0.5, -0.5, 0.5, -0.5];
    let expected_i = [
        z2[0] * expected_lag[0] / m2_2,
        z2[1] * expected_lag[1] / m2_2,
        z2[2] * expected_lag[2] / m2_2,
        z2[3] * expected_lag[3] / m2_2,
    ];
    for i in 0..4 {
        assert!((lisa2.spatial_lag[i] - expected_lag[i]).abs() < 1e-12);
        assert!((lisa2.local_i[i] - expected_i[i]).abs() < 1e-12);
        // Conditional E[I_i] = -w_i * z_i^2 / ((n - 1) * m2) = -1 * z_i^2 / (3 * 2.5).
        let exp_e = -z2[i] * z2[i] / (3.0 * m2_2);
        assert!((lisa2.expected[i] - exp_e).abs() < 1e-12);
    }

    // Closed-form Getis-Ord G_i* with BinarySelfInclude on y2 = [0, 1, 3, 4]:
    // Row 0 includes {0, 1, 3} with weights 1 => sum w* y = 0 + 1 + 4 = 5, sum w* = 3, sum w*^2 = 3.
    // mean(y) = 2.0, s_pop = sqrt(2.5).
    // G_0* = (5 - 2*3) / (sqrt(2.5) * sqrt((4*3 - 9)/3)) = -1 / (sqrt(2.5) * 1) = -1 / sqrt(2.5).
    let gi_star = getis_ord_g(
        &y2,
        &w,
        &GetisOrdConfig {
            star: true,
            self_weight: SelfWeightPolicy::BinarySelfInclude,
            perm_mode: GetisOrdPermMode::ConditionalFixSelf,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: None,
        },
    )
    .expect("gi_star");
    let expected_g0 = -1.0 / m2.sqrt();
    assert!((gi_star.statistics[0] - expected_g0).abs() < 1e-12);
}

#[test]
fn test_a3_exact_circulant_eigenvalues_and_logdet_across_engines() {
    // 12-node row-standardized 2-nearest-neighbor cycle has exact eigenvalues omega_j = cos(2*pi*j/12).
    // Therefore ln det(I - rho * W) = sum_{j=0}^{11} ln(1 - rho * cos(2*pi*j/12)) analytically!
    let n = 12;
    let w = build_circulant_weights(n, WeightStyle::Row);
    let eng_eig = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5).expect("eig");
    let eng_lu = LogDetEngine::prepare(
        &w,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 1.0,
        },
        1e-5,
    )
    .expect("lu");
    let eng_pb = LogDetEngine::prepare(
        &w,
        LogDetMethod::PaceBarryGrid {
            knots: 61,
            spacing: GridNodeSpacing::ChebyshevLobatto,
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads: Some(2),
        },
        1e-5,
    )
    .expect("pb");

    for &rho in &[-0.85, -0.5, 0.0, 0.4, 0.78, 0.91] {
        let analytical: f64 = (0..n)
            .map(|j| {
                let omega = (2.0 * PI * (j as f64) / (n as f64)).cos();
                (1.0 - rho * omega).ln()
            })
            .sum();
        let v_eig = eng_eig.eval(rho).expect("eig").log_det;
        let v_lu = eng_lu.eval(rho).expect("lu").log_det;
        let v_pb = eng_pb.eval(rho).expect("pb").log_det;

        assert!(
            (v_eig - analytical).abs() < 1e-12,
            "ExactEigen mismatch at rho={rho}: {v_eig} vs {analytical}"
        );
        assert!(
            (v_lu - analytical).abs() < 1e-12,
            "SparseLu mismatch at rho={rho}: {v_lu} vs {analytical}"
        );
        assert!(
            (v_pb - analytical).abs() < 1e-4,
            "PaceBarry spline mismatch at rho={rho}: {v_pb} vs {analytical}"
        );
    }
}

#[test]
fn test_a4_exact_ols_and_hc1_closed_form() {
    // Orthogonal design matrix X = [[1, -1], [1, -1], [1, 1], [1, 1]], y = [1, 3, 5, 7].
    // X^T X = diag(4, 4), X^T y = [16, 8] => beta_hat = [4, 2].
    // fitted = [2, 2, 6, 6], residuals = [-1, 1, -1, 1], SSE = 4.
    // sigma2_ml = 1.0, sigma2_dof = 4 / (4 - 2) = 2.0.
    // classical SE = sqrt(2.0 * 0.25) = sqrt(0.5).
    // HC1 meat: sum e_i^2 x_i x_i^T = diag(4, 4), hc1_scale = 4/2 = 2,
    // HC1 var = 2 * (1/4 * 4 * 1/4) = 0.5 => HC1 SE = sqrt(0.5).
    let x = DenseMatrix::from_vec(4, 2, vec![1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]).expect("X");
    let y = [1.0, 3.0, 5.0, 7.0];

    let ols = fit_ols(&y, &x).expect("ols");
    assert!((ols.betas[0] - 4.0).abs() < 1e-13);
    assert!((ols.betas[1] - 2.0).abs() < 1e-13);
    assert!((ols.sse - 4.0).abs() < 1e-13);
    assert!((ols.sigma2_ml - 1.0).abs() < 1e-13);
    assert!((ols.sigma2_dof - 2.0).abs() < 1e-13);
    let expected_se = 0.5_f64.sqrt();
    assert!((ols.std_errors[0] - expected_se).abs() < 1e-13);
    assert!((ols.std_errors[1] - expected_se).abs() < 1e-13);
    assert!((ols.hc1_std_errors[0] - expected_se).abs() < 1e-13);
    assert!((ols.hc1_std_errors[1] - expected_se).abs() < 1e-13);
    // TSS = (1-4)^2 + (3-4)^2 + (5-4)^2 + (7-4)^2 = 20 => R2 = 1 - 4/20 = 0.8.
    assert!((ols.r2 - 0.8).abs() < 1e-13);
    // adj_R2 = 1 - (4/2) / (20/3) = 1 - 0.3 = 0.7.
    assert!((ols.adj_r2 - 0.7).abs() < 1e-13);
    let expected_ll = -2.0 * ((2.0 * PI).ln() + 1.0 + 1.0_f64.ln());
    assert!((ols.log_lik - expected_ll).abs() < 1e-13);
}

#[test]
fn test_a5_exact_anselin_lm_closed_form_and_sarma_identity() {
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Queen, WeightStyle::Row)
        .expect("4x4 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 111);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(222);
    let xb = x.matvec(&[1.0, 2.0, -1.0]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.4 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.4, &rhs);

    let lm = anselin_lm_diagnostics(&y, &x, &w).expect("lm");

    // Independent dense matrix calculation of Anselin (1988) / Anselin et al. (1996) LM formulas.
    let qr = QrDecomposition::compute(&x).expect("qr");
    let b = qr.solve_least_squares(&y).expect("b");
    let y_hat = x.matvec(&b).expect("yhat");
    let e: Vec<f64> = y.iter().zip(y_hat.iter()).map(|(&a, &c)| a - c).collect();
    let s2 = kahan_dot(&e, &e) / (n as f64);

    let wd = w.to_dense().expect("wd");
    let wt = wd.transpose().expect("wt");
    let w2 = wd.matmul(&wd).expect("w2");
    let wtw = wt.matmul(&wd).expect("wtw");
    let t_trace: f64 = (0..n)
        .map(|i| w2.get(i, i).expect("g") + wtw.get(i, i).expect("g"))
        .sum();

    let xtx_inv = qr.xtx_inverse().expect("xtx_inv");
    let p_mat = x
        .matmul(&xtx_inv)
        .expect("m1")
        .matmul(&x.transpose().expect("xt"))
        .expect("m2");
    let mut m_mat = DenseMatrix::identity(n).expect("I");
    for i in 0..n {
        for j in 0..n {
            let v = m_mat.get(i, j).expect("g") - p_mat.get(i, j).expect("g");
            m_mat.set(i, j, v).expect("s");
        }
    }

    let wy = w.spmv(&y).expect("wy");
    let we = w.spmv(&e).expect("we");
    let wy_hat = w.spmv(&y_hat).expect("wy_hat");
    let m_wy_hat = m_mat.matvec(&wy_hat).expect("m_wy_hat");
    let d_denom = kahan_dot(&m_wy_hat, &m_wy_hat) / s2 + t_trace;

    let d_e = kahan_dot(&e, &we) / s2;
    let d_y = kahan_dot(&e, &wy) / s2;
    let lm_err = d_e * d_e / t_trace;
    let lm_lag = d_y * d_y / d_denom;
    let ratio = t_trace / d_denom;
    let rlm_err = (d_e - ratio * d_y).powi(2) / (t_trace * (1.0 - ratio));
    let rlm_lag = (d_y - d_e).powi(2) / (d_denom - t_trace);
    let lm_sarma = lm_err + rlm_lag;

    assert!((lm.lm_error.statistic - lm_err).abs() < 1e-12);
    assert!((lm.lm_lag.statistic - lm_lag).abs() < 1e-12);
    assert!((lm.rlm_error.statistic - rlm_err).abs() < 1e-12);
    assert!((lm.rlm_lag.statistic - rlm_lag).abs() < 1e-12);
    assert!((lm.lm_sarma.statistic - lm_sarma).abs() < 1e-12);
    assert!((lm_sarma - (lm_lag + rlm_err)).abs() < 1e-12);
}

#[test]
fn test_a6_exact_sar_impact_closed_form_circulant_graph() {
    // On a row-standardized circulant graph of size n=16:
    // Every row sums to 1 => Total impact of covariate r is exact: beta_r / (1 - rho).
    // Direct impact of covariate r is exact: (beta_r / n) * sum_{j=0}^{n-1} 1 / (1 - rho * cos(2*pi*j/n)).
    let n = 16;
    let w = build_circulant_weights(n, WeightStyle::Row);
    let (x, names) = build_x_with_intercept(n, 2, 303);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(304);
    let xb = x.matvec(&[1.0, 2.5, -1.5]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.3 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.45, &rhs);

    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        ..SpatialMleConfig::default()
    };
    let sar = fit_sar_mle(&y, &x, &w, Some(&names), &cfg).expect("sar");
    let imp = compute_impacts(
        &sar,
        &w,
        &ImpactsConfig {
            draws: 200,
            seed: 42,
            trace_method: ImpactTraceMethod::Exact,
            threads: Some(2),
            ..ImpactsConfig::default()
        },
    )
    .expect("impacts");

    let rho = sar.spatial_param;
    let t0_exact: f64 = (0..n)
        .map(|j| {
            let omega = (2.0 * PI * (j as f64) / (n as f64)).cos();
            1.0 / (1.0 - rho * omega)
        })
        .sum::<f64>()
        / (n as f64);

    assert_eq!(imp.variables.len(), 2);
    for (idx, v) in imp.variables.iter().enumerate() {
        let beta = sar.betas[idx + 1].estimate;
        let exp_direct = beta * t0_exact;
        let exp_total = beta / (1.0 - rho);
        let exp_indirect = exp_total - exp_direct;
        assert!(
            (v.direct.point - exp_direct).abs() < 1e-11,
            "direct mismatch: {} vs {exp_direct}",
            v.direct.point
        );
        assert!(
            (v.total.point - exp_total).abs() < 1e-11,
            "total mismatch: {} vs {exp_total}",
            v.total.point
        );
        assert!(
            (v.indirect.point - exp_indirect).abs() < 1e-11,
            "indirect mismatch: {} vs {exp_indirect}",
            v.indirect.point
        );
    }
}

#[test]
fn test_a7_exact_sdm_common_factor_algebraic_identity() {
    // Common factor hypothesis: when theta = -rho * beta*,
    // SDM: (I - rho W) y = X beta - rho W X* beta* + eps
    // is algebraically identical to SEM: (I - rho W)(y - X beta) = eps
    // whenever W 1 = 1 (row-standardized with no islands), because (I - rho W)(beta_0 * 1) = (1 - rho) * beta_0 * 1.
    let w = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Rook, WeightStyle::Row)
        .expect("6x6 rook");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 404);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(405);
    let true_beta = [2.0, 1.4, -0.9];
    let true_lam = 0.52;
    let xb = x.matvec(&true_beta).expect("xb");
    let eps: Vec<f64> = (0..n).map(|_| 0.4 * rng.next_standard_normal()).collect();
    let u = solve_i_minus_psi_w(&w, true_lam, &eps);
    let y: Vec<f64> = xb.iter().zip(u.iter()).map(|(&a, &b)| a + b).collect();

    // Evaluate SDM log-likelihood at beta_sdm = [beta_0*(1 - lam), beta_1, beta_2],
    // theta = [-lam*beta_1, -lam*beta_2], rho = lam: must equal SEM log-likelihood at (true_beta, lam)!
    let wx1 = w.spmv(&x.column(1).expect("c1")).expect("wx1");
    let wx2 = w.spmv(&x.column(2).expect("c2")).expect("wx2");
    let mut wx_data = Vec::with_capacity(n * 2);
    for i in 0..n {
        wx_data.push(wx1[i]);
        wx_data.push(wx2[i]);
    }
    let wx = DenseMatrix::from_vec(n, 2, wx_data).expect("wx");

    let sigma2 = 0.16;
    let ll_sem = sem_log_lik(
        &y,
        &x,
        &w,
        &[true_beta[0], true_beta[1], true_beta[2], true_lam, sigma2],
    );
    let ll_sdm = sdm_log_lik(
        &y,
        &x,
        &wx,
        &w,
        &[
            true_beta[0] * (1.0 - true_lam),
            true_beta[1],
            true_beta[2],
            -true_lam * true_beta[1],
            -true_lam * true_beta[2],
            true_lam,
            sigma2,
        ],
    );
    assert!(
        (ll_sem - ll_sdm).abs() < 1e-11,
        "common factor identity violated: sem={ll_sem} vs sdm={ll_sdm}"
    );

    // Also verify fitted common_factor_lr_test runs and yields >= 0 with df = 2.
    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        ..SpatialMleConfig::default()
    };
    let sem_fit = fit_sem_mle(&y, &x, &w, None, &cfg).expect("sem");
    let sdm_fit = fit_sdm_mle(&y, &x, &w, None, &cfg).expect("sdm");
    let cf = common_factor_lr_test(&sdm_fit, &sem_fit).expect("cf lr");
    assert_eq!(cf.df, 2);
    assert!(cf.statistic >= 0.0);
    // On an exact SEM DGP, common factor null should not be rejected at p < 0.001.
    assert!(
        cf.p_value > 0.001,
        "unexpected common-factor rejection p={}",
        cf.p_value
    );
}

#[test]
fn test_a8_exact_ols_residual_moran_moments() {
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Rook, WeightStyle::Row)
        .expect("4x4 rook");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 505);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(506);
    let xb = x.matvec(&[1.0, -0.5, 0.8]).expect("xb");
    let y: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.7 * rng.next_standard_normal())
        .collect();

    let res = moran_i_ols_residuals(&y, &x, &w).expect("ols resid moran");

    // Exact dense matrix verification of Cliff & Ord (1981) OLS residual Moran expectation & variance.
    let qr = QrDecomposition::compute(&x).expect("qr");
    let beta = qr.solve_least_squares(&y).expect("ls");
    let y_hat = x.matvec(&beta).expect("yhat");
    let e: Vec<f64> = y.iter().zip(y_hat.iter()).map(|(&a, &b)| a - b).collect();
    let k = x.ncols();
    let s0 = w.summary().expect("sum").s0;
    let we = w.spmv(&e).expect("we");
    let expected_i = ((n as f64) / s0) * kahan_dot(&e, &we) / kahan_dot(&e, &e);
    assert!((res.statistic - expected_i).abs() < 1e-12);

    let wd = w.to_dense().expect("wd");
    let wt = wd.transpose().expect("wt");
    let mut v = DenseMatrix::zeros(n, n).expect("V");
    for i in 0..n {
        for j in 0..n {
            v.set(
                i,
                j,
                0.5 * (wd.get(i, j).expect("g") + wt.get(i, j).expect("g")),
            )
            .expect("s");
        }
    }
    let xtx_inv = qr.xtx_inverse().expect("inv");
    let p_mat = x
        .matmul(&xtx_inv)
        .expect("m1")
        .matmul(&x.transpose().expect("t"))
        .expect("m2");
    let mut m_mat = DenseMatrix::identity(n).expect("I");
    for i in 0..n {
        for j in 0..n {
            m_mat
                .set(
                    i,
                    j,
                    m_mat.get(i, j).expect("g") - p_mat.get(i, j).expect("g"),
                )
                .expect("s");
        }
    }
    let a = m_mat.matmul(&v).expect("mv").matmul(&m_mat).expect("mvm");
    let a2 = a.matmul(&a).expect("a2");
    let tr_a: f64 = (0..n).map(|i| a.get(i, i).expect("g")).sum();
    let tr_a2: f64 = (0..n).map(|i| a2.get(i, i).expect("g")).sum();
    let df = (n - k) as f64;
    let scale = (n as f64) / s0;
    let exp_mean = scale * (tr_a / df);
    let exp_var = scale * scale * ((2.0 * (df * tr_a2 - tr_a * tr_a)) / (df * df * (df + 2.0)));
    assert!((res.expected - exp_mean).abs() < 1e-12);
    assert!((res.variance - exp_var).abs() < 1e-12);
}

// ===========================================================================
// SECTION B: Finite-Difference Verification of Analytical Gradients / Hessians
// ===========================================================================

#[test]
fn test_b1_fd_verify_logdet_derivative_symmetric_and_asymmetric() {
    // d/d(rho) ln det(I - rho W) == -tr(W (I - rho W)^{-1}).
    let w_sym = SpatialWeights::grid_contiguity(5, 5, ContiguityType::Queen, WeightStyle::Row)
        .expect("5x5 queen");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(601);
    let coords: Vec<[f64; 2]> = (0..25)
        .map(|_| [rng.next_f64() * 10.0, rng.next_f64() * 10.0])
        .collect();
    let w_knn =
        SpatialWeights::knn(&coords, 5, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");

    let h = 1e-4;
    for w in [&w_sym, &w_knn] {
        let eng = LogDetEngine::prepare(
            w,
            LogDetMethod::SparseLu {
                ordering: FillOrdering::ReverseCuthillMckee,
                pivot_threshold: 0.1,
            },
            1e-5,
        )
        .expect("lu eng");

        for &rho in &[-0.6, -0.15, 0.0, 0.35, 0.72] {
            let f_p1 = eng.eval(rho + h).expect("+h").log_det;
            let f_m1 = eng.eval(rho - h).expect("-h").log_det;
            let f_p2 = eng.eval(rho + 2.0 * h).expect("+2h").log_det;
            let f_m2 = eng.eval(rho - 2.0 * h).expect("-2h").log_det;
            // 4th-order Richardson central difference: (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / (12h)
            let fd_deriv = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h);

            let g = compute_g_matrix(w, rho);
            let tr_g: f64 = (0..w.n()).map(|i| g.get(i, i).expect("g_ii")).sum();
            let analytical_deriv = -tr_g;

            assert!(
                (fd_deriv - analytical_deriv).abs() < 1e-10,
                "d/drho logdet mismatch at rho={rho}: fd={fd_deriv} vs analytical={analytical_deriv}"
            );
        }
    }
}

#[test]
fn test_b2_fd_verify_sar_full_gradient_and_profile_score() {
    let w = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Queen, WeightStyle::Row)
        .expect("6x6 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 701);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(702);
    let xb = x.matvec(&[1.2, 1.8, -0.9]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.5 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.48, &rhs);
    let wy = w.spmv(&y).expect("wy");

    // Check analytical gradient of SAR log-likelihood at BOTH an arbitrary off-optimum point and the MLE.
    let sar = fit_sar_mle(
        &y,
        &x,
        &w,
        None,
        &SpatialMleConfig {
            logdet_method: LogDetMethod::ExactEigen,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sar");

    let test_points = [
        vec![0.8, 1.3, -0.5, 0.25, 0.4],
        vec![
            sar.betas[0].estimate,
            sar.betas[1].estimate,
            sar.betas[2].estimate,
            sar.spatial_param,
            sar.sigma2_ml,
        ],
    ];

    let h = 1e-6;
    for (idx, pt) in test_points.iter().enumerate() {
        let k = x.ncols();
        let beta = &pt[..k];
        let rho = pt[k];
        let sigma2 = pt[k + 1];
        let xb_cur = x.matvec(beta).expect("xb");
        let eps: Vec<f64> = (0..n).map(|i| y[i] - rho * wy[i] - xb_cur[i]).collect();
        let sse = kahan_dot(&eps, &eps);
        let xt_eps = x.matvec_transpose(&eps).expect("xt_eps");
        let g = compute_g_matrix(&w, rho);
        let tr_g: f64 = (0..n).map(|i| g.get(i, i).expect("g_ii")).sum();

        let mut grad = Vec::with_capacity(k + 2);
        for &g_b in &xt_eps {
            grad.push(g_b / sigma2);
        }
        grad.push(-tr_g + kahan_dot(&wy, &eps) / sigma2);
        grad.push(-(n as f64) / (2.0 * sigma2) + sse / (2.0 * sigma2 * sigma2));

        for d in 0..pt.len() {
            let mut p_hi = pt.clone();
            let mut p_lo = pt.clone();
            p_hi[d] += h;
            p_lo[d] -= h;
            let fd = (sar_log_lik(&y, &x, &w, &p_hi) - sar_log_lik(&y, &x, &w, &p_lo)) / (2.0 * h);
            assert!(
                (fd - grad[d]).abs() < 1e-7,
                "SAR score mismatch at point {idx}, dim {d}: fd={fd} vs analytical={}",
                grad[d]
            );
            if idx == 1 {
                assert!(
                    grad[d].abs() < 1e-6,
                    "SAR MLE FOC not zero at dim {d}: {}",
                    grad[d]
                );
            }
        }
    }

    // Verify SAR concentrated profile log-likelihood derivative d ell_p(rho) / d rho.
    let qr = QrDecomposition::compute(&x).expect("qr");
    let b0 = qr.solve_least_squares(&y).expect("b0");
    let bl = qr.solve_least_squares(&wy).expect("bl");
    let xb0 = x.matvec(&b0).expect("xb0");
    let xbl = x.matvec(&bl).expect("xbl");
    let e0: Vec<f64> = y.iter().zip(xb0.iter()).map(|(&a, &b)| a - b).collect();
    let el: Vec<f64> = wy.iter().zip(xbl.iter()).map(|(&a, &b)| a - b).collect();
    let prof_ll = |r: f64| -> f64 {
        let eps: Vec<f64> = e0.iter().zip(el.iter()).map(|(&a, &b)| a - r * b).collect();
        let s2 = kahan_dot(&eps, &eps) / (n as f64);
        let nf = n as f64;
        -0.5 * nf * ((2.0 * PI).ln() + 1.0 + s2.ln()) + exact_log_det_dense(&w, r)
    };
    for &rho in &[-0.4, 0.1, sar.spatial_param, 0.65] {
        let fd = (prof_ll(rho + h) - prof_ll(rho - h)) / (2.0 * h);
        let eps: Vec<f64> = e0
            .iter()
            .zip(el.iter())
            .map(|(&a, &b)| a - rho * b)
            .collect();
        let s2 = kahan_dot(&eps, &eps) / (n as f64);
        let g = compute_g_matrix(&w, rho);
        let tr_g: f64 = (0..n).map(|i| g.get(i, i).expect("g_ii")).sum();
        let analytical = -tr_g + kahan_dot(&el, &eps) / s2;
        assert!(
            (fd - analytical).abs() < 1e-7,
            "SAR profile score mismatch at rho={rho}: fd={fd} vs {analytical}"
        );
    }
}

#[test]
fn test_b3_fd_verify_sem_full_gradient_and_profile_score() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(801);
    let coords: Vec<[f64; 2]> = (0..30)
        .map(|_| [rng.next_f64() * 20.0, rng.next_f64() * 20.0])
        .collect();
    let w =
        SpatialWeights::knn(&coords, 5, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 802);
    let xb = x.matvec(&[1.0, -1.5, 2.2]).expect("xb");
    let eps_dgp: Vec<f64> = (0..n).map(|_| 0.45 * rng.next_standard_normal()).collect();
    let u_dgp = solve_i_minus_psi_w(&w, -0.35, &eps_dgp);
    let y: Vec<f64> = xb.iter().zip(u_dgp.iter()).map(|(&a, &b)| a + b).collect();

    let sem = fit_sem_mle(
        &y,
        &x,
        &w,
        None,
        &SpatialMleConfig {
            logdet_method: LogDetMethod::SparseLu {
                ordering: FillOrdering::ReverseCuthillMckee,
                pivot_threshold: 0.1,
            },
            ..SpatialMleConfig::default()
        },
    )
    .expect("sem");

    let pts = [
        vec![0.5, -1.1, 1.9, -0.2, 0.3],
        vec![
            sem.betas[0].estimate,
            sem.betas[1].estimate,
            sem.betas[2].estimate,
            sem.spatial_param,
            sem.sigma2_ml,
        ],
    ];
    let wx = w.lag_matrix(&x).expect("wx");
    let h = 1e-6;

    for (idx, pt) in pts.iter().enumerate() {
        let k = x.ncols();
        let beta = &pt[..k];
        let lam = pt[k];
        let sigma2 = pt[k + 1];
        let xb_cur = x.matvec(beta).expect("xb");
        let u: Vec<f64> = y.iter().zip(xb_cur.iter()).map(|(&a, &b)| a - b).collect();
        let wu = w.spmv(&u).expect("wu");
        let eps: Vec<f64> = u
            .iter()
            .zip(wu.iter())
            .map(|(&a, &b)| a - lam * b)
            .collect();
        let sse = kahan_dot(&eps, &eps);
        let x_star = {
            let mut d = Vec::with_capacity(n * k);
            for i in 0..n {
                for j in 0..k {
                    d.push(x.get(i, j).expect("g") - lam * wx.get(i, j).expect("g"));
                }
            }
            DenseMatrix::from_vec(n, k, d).expect("x*")
        };
        let xs_t_eps = x_star.matvec_transpose(&eps).expect("xs_t_eps");
        let g = compute_g_matrix(&w, lam);
        let tr_g: f64 = (0..n).map(|i| g.get(i, i).expect("g_ii")).sum();

        let mut grad = Vec::with_capacity(k + 2);
        for &gb in &xs_t_eps {
            grad.push(gb / sigma2);
        }
        grad.push(-tr_g + kahan_dot(&wu, &eps) / sigma2);
        grad.push(-(n as f64) / (2.0 * sigma2) + sse / (2.0 * sigma2 * sigma2));

        for d in 0..pt.len() {
            let mut p_hi = pt.clone();
            let mut p_lo = pt.clone();
            p_hi[d] += h;
            p_lo[d] -= h;
            let fd = (sem_log_lik(&y, &x, &w, &p_hi) - sem_log_lik(&y, &x, &w, &p_lo)) / (2.0 * h);
            assert!(
                (fd - grad[d]).abs() < 1e-7,
                "SEM score mismatch at point {idx}, dim {d}: fd={fd} vs analytical={}",
                grad[d]
            );
            if idx == 1 {
                assert!(
                    grad[d].abs() < 1e-6,
                    "SEM MLE FOC not zero at dim {d}: {}",
                    grad[d]
                );
            }
        }
    }
}

#[test]
fn test_b4_fd_verify_sdm_full_gradient_including_theta() {
    let w = SpatialWeights::grid_contiguity(5, 5, ContiguityType::Queen, WeightStyle::Row)
        .expect("5x5 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 901);
    let wx1 = w.spmv(&x.column(1).expect("c1")).expect("wx1");
    let wx2 = w.spmv(&x.column(2).expect("c2")).expect("wx2");
    let mut wx_data = Vec::with_capacity(n * 2);
    for i in 0..n {
        wx_data.push(wx1[i]);
        wx_data.push(wx2[i]);
    }
    let wx = DenseMatrix::from_vec(n, 2, wx_data).expect("wx");

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(902);
    let xb = x.matvec(&[1.0, 2.0, -1.0]).expect("xb");
    let wxg = wx.matvec(&[0.7, -0.5]).expect("wxg");
    let rhs: Vec<f64> = (0..n)
        .map(|i| xb[i] + wxg[i] + 0.4 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.42, &rhs);
    let wy = w.spmv(&y).expect("wy");

    let sdm = fit_sdm_mle(
        &y,
        &x,
        &w,
        None,
        &SpatialMleConfig {
            logdet_method: LogDetMethod::ExactEigen,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sdm");

    let pts = [
        vec![0.7, 1.4, -0.8, 0.3, -0.2, 0.25, 0.35],
        vec![
            sdm.betas[0].estimate,
            sdm.betas[1].estimate,
            sdm.betas[2].estimate,
            sdm.thetas[0].estimate,
            sdm.thetas[1].estimate,
            sdm.spatial_param,
            sdm.sigma2_ml,
        ],
    ];
    let h = 1e-6;
    for (idx, pt) in pts.iter().enumerate() {
        let beta = &pt[..3];
        let th = &pt[3..5];
        let rho = pt[5];
        let sigma2 = pt[6];
        let xb_c = x.matvec(beta).expect("xb");
        let wxg_c = wx.matvec(th).expect("wxg");
        let eps: Vec<f64> = (0..n)
            .map(|i| y[i] - rho * wy[i] - xb_c[i] - wxg_c[i])
            .collect();
        let sse = kahan_dot(&eps, &eps);
        let xt_eps = x.matvec_transpose(&eps).expect("xt_eps");
        let wxt_eps = wx.matvec_transpose(&eps).expect("wxt_eps");
        let g = compute_g_matrix(&w, rho);
        let tr_g: f64 = (0..n).map(|i| g.get(i, i).expect("g_ii")).sum();

        let mut grad = Vec::with_capacity(7);
        for &v in &xt_eps {
            grad.push(v / sigma2);
        }
        for &v in &wxt_eps {
            grad.push(v / sigma2);
        }
        grad.push(-tr_g + kahan_dot(&wy, &eps) / sigma2);
        grad.push(-(n as f64) / (2.0 * sigma2) + sse / (2.0 * sigma2 * sigma2));

        for d in 0..7 {
            let mut p_hi = pt.clone();
            let mut p_lo = pt.clone();
            p_hi[d] += h;
            p_lo[d] -= h;
            let fd = (sdm_log_lik(&y, &x, &wx, &w, &p_hi) - sdm_log_lik(&y, &x, &wx, &w, &p_lo))
                / (2.0 * h);
            assert!(
                (fd - grad[d]).abs() < 1e-7,
                "SDM score mismatch at pt {idx}, dim {d}: fd={fd} vs {}",
                grad[d]
            );
            if idx == 1 {
                assert!(
                    grad[d].abs() < 1e-6,
                    "SDM MLE FOC nonzero at dim {d}: {}",
                    grad[d]
                );
            }
        }
    }
}

#[test]
fn test_b5_fd_verify_sar_observed_hessian_and_fisher_information() {
    let w = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Queen, WeightStyle::Row)
        .expect("6x6 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 1001);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1002);
    let xb = x.matvec(&[1.0, 2.0, -1.0]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.5 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.45, &rhs);

    let fit_fd = fit_sar_mle(
        &y,
        &x,
        &w,
        None,
        &SpatialMleConfig {
            logdet_method: LogDetMethod::ExactEigen,
            covariance: CovarianceMethod::ObservedFdHess,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sar fdHess");

    let theta_hat = vec![
        fit_fd.betas[0].estimate,
        fit_fd.betas[1].estimate,
        fit_fd.betas[2].estimate,
        fit_fd.spatial_param,
        fit_fd.sigma2_ml,
    ];
    let qrt_eps = f64::EPSILON.powf(0.25);
    let steps: Vec<f64> = theta_hat
        .iter()
        .map(|&t| qrt_eps * t.abs().max(1.0))
        .collect();
    let neg_ll = |th: &[f64]| -> Result<f64, SpatialError> { Ok(-sar_log_lik(&y, &x, &w, th)) };
    let hess = central_diff_hessian_with_steps(neg_ll, &theta_hat, &steps).expect("hess");
    let cov_ref = CholeskyDecomposition::compute(&hess)
        .expect("chol")
        .inverse()
        .expect("inv");

    for i in 0..5 {
        for j in 0..5 {
            let a = fit_fd.covariance.get(i, j).expect("g");
            let b = cov_ref.get(i, j).expect("g");
            assert!(
                (a - b).abs() < 1e-7,
                "ObservedFdHess SAR mismatch at ({i},{j}): {a} vs {b}"
            );
        }
    }

    // Verify Expected Fisher Information matches exact analytical Hessian expectation:
    // At the expectation E[y] = A^{-1} X beta (i.e. eps = 0), (-nabla^2 ell) equals Expected Fisher
    // except for the (rho, rho) block where Cov(W y) = sigma^2 G G^T adds tr(G^T G) + tr(G^2)
    // vs. exact -d^2/drho^2 (log det) = tr(G^2). Verify the exact analytical relationship!
    let fit_fisher = fit_sar_mle(
        &y,
        &x,
        &w,
        None,
        &SpatialMleConfig {
            logdet_method: LogDetMethod::ExactEigen,
            covariance: CovarianceMethod::ExpectedFisherExact,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sar fisher");
    let info_fisher = CholeskyDecomposition::compute(&fit_fisher.covariance)
        .expect("chol")
        .inverse()
        .expect("info");

    // In SAR, beta-beta block and sigma2-sigma2 block of Observed Hessian at MLE equal Expected Fisher EXACTLY!
    for i in 0..3 {
        for j in 0..3 {
            let h_ij = hess.get(i, j).expect("h");
            let f_ij = info_fisher.get(i, j).expect("f");
            assert!(
                (h_ij - f_ij).abs() < 1e-6,
                "SAR beta-beta Hessian vs Fisher mismatch at ({i},{j}): {h_ij} vs {f_ij}"
            );
        }
    }
    let h_ss = hess.get(4, 4).expect("h_ss");
    let f_ss = info_fisher.get(4, 4).expect("f_ss");
    assert!(
        (h_ss - f_ss).abs() / f_ss.abs() < 1e-5,
        "SAR sigma2-sigma2 Hessian vs Fisher mismatch: {h_ss} vs {f_ss}"
    );
}

#[test]
fn test_b6_fd_verify_sem_and_sdm_observed_hessian_exact() {
    let w = SpatialWeights::grid_contiguity(5, 5, ContiguityType::Rook, WeightStyle::Row)
        .expect("5x5 rook");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 1101);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1102);
    let xb = x.matvec(&[1.0, 1.5, -0.8]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.5 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.35, &rhs);

    let cfg_fd = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        covariance: CovarianceMethod::ObservedFdHess,
        ..SpatialMleConfig::default()
    };
    let sem_fd = fit_sem_mle(&y, &x, &w, None, &cfg_fd).expect("sem fd");
    let th_sem = vec![
        sem_fd.betas[0].estimate,
        sem_fd.betas[1].estimate,
        sem_fd.betas[2].estimate,
        sem_fd.spatial_param,
        sem_fd.sigma2_ml,
    ];
    let qrt_eps = f64::EPSILON.powf(0.25);
    let steps_sem: Vec<f64> = th_sem.iter().map(|&t| qrt_eps * t.abs().max(1.0)).collect();
    let hess_sem =
        central_diff_hessian_with_steps(|th| Ok(-sem_log_lik(&y, &x, &w, th)), &th_sem, &steps_sem)
            .expect("hess sem");
    let cov_sem_ref = DenseLu::compute(&hess_sem)
        .expect("lu")
        .inverse()
        .expect("inv");
    for i in 0..5 {
        for j in 0..5 {
            assert!(
                (sem_fd.covariance.get(i, j).expect("g") - cov_sem_ref.get(i, j).expect("g")).abs()
                    < 1e-7
            );
        }
    }

    let sdm_fd = fit_sdm_mle(&y, &x, &w, None, &cfg_fd).expect("sdm fd");
    let wx1 = w.spmv(&x.column(1).expect("c1")).expect("wx1");
    let wx2 = w.spmv(&x.column(2).expect("c2")).expect("wx2");
    let mut wx_data = Vec::with_capacity(n * 2);
    for i in 0..n {
        wx_data.push(wx1[i]);
        wx_data.push(wx2[i]);
    }
    let wx = DenseMatrix::from_vec(n, 2, wx_data).expect("wx");
    let th_sdm = vec![
        sdm_fd.betas[0].estimate,
        sdm_fd.betas[1].estimate,
        sdm_fd.betas[2].estimate,
        sdm_fd.thetas[0].estimate,
        sdm_fd.thetas[1].estimate,
        sdm_fd.spatial_param,
        sdm_fd.sigma2_ml,
    ];
    let steps_sdm: Vec<f64> = th_sdm.iter().map(|&t| qrt_eps * t.abs().max(1.0)).collect();
    let hess_sdm = central_diff_hessian_with_steps(
        |th| Ok(-sdm_log_lik(&y, &x, &wx, &w, th)),
        &th_sdm,
        &steps_sdm,
    )
    .expect("hess sdm");
    let cov_sdm_ref = DenseLu::compute(&hess_sdm)
        .expect("lu")
        .inverse()
        .expect("inv");
    for i in 0..7 {
        for j in 0..7 {
            assert!(
                (sdm_fd.covariance.get(i, j).expect("g") - cov_sdm_ref.get(i, j).expect("g")).abs()
                    < 1e-7
            );
        }
    }
}

#[test]
fn test_b7_fd_verify_impact_jacobian_and_delta_method() {
    // Verify Delta-method variance using finite-difference Jacobian of SDM direct & total impacts
    // matches LeSage-Pace Monte Carlo impact standard errors within sampling tolerance!
    let w = SpatialWeights::grid_contiguity(10, 10, ContiguityType::Queen, WeightStyle::Row)
        .expect("10x10 queen");
    let n = w.n();
    let (x, names) = build_x_with_intercept(n, 2, 1201);
    let wx1 = w.spmv(&x.column(1).expect("c1")).expect("wx1");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1202);
    let xb = x.matvec(&[1.0, 2.0, -1.5]).expect("xb");
    let rhs: Vec<f64> = (0..n)
        .map(|i| xb[i] + 0.8 * wx1[i] + 0.25 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.40, &rhs);

    let sdm = fit_sdm_mle(
        &y,
        &x,
        &w,
        Some(&names),
        &SpatialMleConfig {
            logdet_method: LogDetMethod::ExactEigen,
            ..SpatialMleConfig::default()
        },
    )
    .expect("sdm");
    let imp = compute_impacts(
        &sdm,
        &w,
        &ImpactsConfig {
            draws: 4_000,
            seed: 77,
            trace_method: ImpactTraceMethod::Exact,
            threads: Some(2),
            ..ImpactsConfig::default()
        },
    )
    .expect("imp");

    // For covariate 1 (index 1 in betas, index 0 in thetas), compute direct(beta1, theta1, rho)
    // and total(beta1, theta1, rho) = (beta1 + theta1) / (1 - rho).
    let b1 = sdm.betas[1].estimate;
    let th1 = sdm.thetas[0].estimate;
    let rho = sdm.spatial_param;

    let direct_fn = |b: f64, th: f64, r: f64| -> f64 {
        let a_inv = {
            let wd = w.to_dense().expect("wd");
            let mut a = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - r * wd.get(i, j).expect("g");
                }
            }
            DenseLu::compute(&DenseMatrix::from_vec(n, n, a).expect("a"))
                .expect("lu")
                .inverse()
                .expect("inv")
        };
        let wd = w.to_dense().expect("wd");
        let a_inv_w = a_inv.matmul(&wd).expect("aw");
        let t0: f64 = (0..n).map(|i| a_inv.get(i, i).expect("g")).sum::<f64>() / (n as f64);
        let t1: f64 = (0..n).map(|i| a_inv_w.get(i, i).expect("g")).sum::<f64>() / (n as f64);
        b * t0 + th * t1
    };

    let h = 1e-6;
    let j_dir = [
        (direct_fn(b1 + h, th1, rho) - direct_fn(b1 - h, th1, rho)) / (2.0 * h),
        (direct_fn(b1, th1 + h, rho) - direct_fn(b1, th1 - h, rho)) / (2.0 * h),
        (direct_fn(b1, th1, rho + h) - direct_fn(b1, th1, rho - h)) / (2.0 * h),
    ];
    let total_fn = |b: f64, th: f64, r: f64| -> f64 { (b + th) / (1.0 - r) };
    let j_tot = [
        (total_fn(b1 + h, th1, rho) - total_fn(b1 - h, th1, rho)) / (2.0 * h),
        (total_fn(b1, th1 + h, rho) - total_fn(b1, th1 - h, rho)) / (2.0 * h),
        (total_fn(b1, th1, rho + h) - total_fn(b1, th1, rho - h)) / (2.0 * h),
    ];
    // Verify analytical Jacobian of total impact: [1/(1-rho), 1/(1-rho), (b1+th1)/(1-rho)^2].
    assert!((j_tot[0] - 1.0 / (1.0 - rho)).abs() < 1e-9);
    assert!((j_tot[1] - 1.0 / (1.0 - rho)).abs() < 1e-9);
    assert!((j_tot[2] - (b1 + th1) / (1.0 - rho).powi(2)).abs() < 1e-8);

    // Sub-covariance for (beta1 [idx 1], theta1 [idx 3], rho [idx 5]).
    let idxs = [1usize, 3usize, 5usize];
    let mut var_dir_delta = 0.0;
    let mut var_tot_delta = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            let c = sdm.covariance.get(idxs[a], idxs[b]).expect("cov");
            var_dir_delta += j_dir[a] * c * j_dir[b];
            var_tot_delta += j_tot[a] * c * j_tot[b];
        }
    }
    let se_dir_delta = var_dir_delta.sqrt();
    let se_tot_delta = var_tot_delta.sqrt();

    let v0 = &imp.variables[0];
    assert!(
        (v0.direct.mc_std_error - se_dir_delta).abs() / se_dir_delta < 0.08,
        "direct MC SE {} vs Delta SE {}",
        v0.direct.mc_std_error,
        se_dir_delta
    );
    assert!(
        (v0.total.mc_std_error - se_tot_delta).abs() / se_tot_delta < 0.08,
        "total MC SE {} vs Delta SE {}",
        v0.total.mc_std_error,
        se_tot_delta
    );
}

#[test]
fn test_b8_fd_verify_cubic_spline_and_probability_cdfs() {
    // 1. CubicSpline1D: C^0, C^1, C^2 continuity at interior knots & exact match to sin(x) derivative.
    let knots: Vec<f64> = (0..=20).map(|i| (i as f64) * 0.1).collect();
    let vals: Vec<f64> = knots.iter().map(|&x| x.sin()).collect();
    let sp = CubicSpline1D::fit(knots, vals).expect("spline");
    let h = 1e-6;
    for &x in &[0.45, 0.75, 1.15, 1.45] {
        let fd = (sp.eval(x + h).expect("e+") - sp.eval(x - h).expect("e-")) / (2.0 * h);
        assert!(
            (fd - x.cos()).abs() < 1e-4,
            "spline derivative at {x}: {fd} vs {}",
            x.cos()
        );
    }

    // 2. Probability distribution CDF derivatives match analytical PDFs.
    // Normal PDF: exp(-z^2 / 2) / sqrt(2*pi)
    for &z in &[-2.1, -0.5, 0.0, 1.25] {
        let fd = (normal_cdf(z + h) - normal_cdf(z - h)) / (2.0 * h);
        let pdf = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
        assert!(
            (fd - pdf).abs() < 1e-9,
            "normal pdf at z={z}: {fd} vs {pdf}"
        );
    }
    // Chi2(df=2) PDF: 0.5 * exp(-x / 2)
    for &x in &[0.5, 2.0, 5.5] {
        let fd = (chi2_cdf(x + h, 2).expect("c+") - chi2_cdf(x - h, 2).expect("c-")) / (2.0 * h);
        let pdf = 0.5 * (-0.5 * x).exp();
        assert!(
            (fd - pdf).abs() < 1e-9,
            "chi2(2) pdf at x={x}: {fd} vs {pdf}"
        );
    }
    // Student-t(df=1) = Cauchy PDF: 1 / (pi * (1 + t^2))
    for &t in &[-1.5, -0.5, 0.5, 2.3] {
        let fd = (student_t_cdf(t + h, 1.0).expect("t+") - student_t_cdf(t - h, 1.0).expect("t-"))
            / (2.0 * h);
        let pdf = 1.0 / (PI * (1.0 + t * t));
        assert!((fd - pdf).abs() < 1e-9, "t(1) pdf at t={t}: {fd} vs {pdf}");
    }
    // F(df1=2, df2=2) CDF = x / (1 + x), PDF = 1 / (1 + x)^2
    for &x in &[0.4, 1.0, 3.0] {
        let fd =
            (f_cdf(x + h, 2.0, 2.0).expect("f+") - f_cdf(x - h, 2.0, 2.0).expect("f-")) / (2.0 * h);
        let pdf = 1.0 / (1.0 + x).powi(2);
        assert!(
            (fd - pdf).abs() < 1e-9,
            "F(2,2) pdf at x={x}: {fd} vs {pdf}"
        );
    }
}

// ===========================================================================
// SECTION C: Monte Carlo Unbiasedness & Confidence Interval Coverage
// ===========================================================================

#[test]
fn test_c1_mc_sar_unbiasedness_and_ci_coverage() {
    let w = SpatialWeights::grid_contiguity(8, 8, ContiguityType::Queen, WeightStyle::Row)
        .expect("8x8 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 2001);
    let true_rho = 0.45;
    let true_beta = [1.0, 2.0, -1.5];
    let true_sigma = 0.5;
    let xb = x.matvec(&true_beta).expect("xb");

    let eng = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5).expect("eig");
    let (_, lu_true) = eng.eval_exact_with_factors(true_rho).expect("lu");
    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        ..SpatialMleConfig::default()
    };

    let reps = 50usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2002);
    let mut rho_sum = 0.0;
    let mut beta_sums = [0.0; 3];
    let mut rho_cov = 0usize;
    let mut beta_cov = [0usize; 3];
    let z_crit = 1.959_963_984_540_054;

    for _ in 0..reps {
        let rhs: Vec<f64> = xb
            .iter()
            .map(|&v| v + true_sigma * rng.next_standard_normal())
            .collect();
        let y = lu_true.solve(&rhs).expect("solve");
        let fit = fit_sar_mle(&y, &x, &w, None, &cfg).expect("sar");
        rho_sum += fit.spatial_param;
        if (fit.spatial_param - true_rho).abs() <= z_crit * fit.spatial_param_se {
            rho_cov += 1;
        }
        for j in 0..3 {
            let b = fit.betas[j].estimate;
            let se = fit.betas[j].std_error;
            beta_sums[j] += b;
            if (b - true_beta[j]).abs() <= z_crit * se {
                beta_cov[j] += 1;
            }
        }
    }

    let rho_bias = (rho_sum / (reps as f64)) - true_rho;
    assert!(
        rho_bias.abs() < 0.05,
        "SAR rho MC bias too large: {rho_bias}"
    );
    for j in 0..3 {
        let b_bias = (beta_sums[j] / (reps as f64)) - true_beta[j];
        assert!(
            b_bias.abs() < 0.06,
            "SAR beta[{j}] MC bias too large: {b_bias}"
        );
        let cov_rate = (beta_cov[j] as f64) / (reps as f64);
        assert!(
            (0.82..=1.0).contains(&cov_rate),
            "SAR beta[{j}] 95% CI coverage out of range: {cov_rate}"
        );
    }
    let rho_cov_rate = (rho_cov as f64) / (reps as f64);
    assert!(
        (0.82..=1.0).contains(&rho_cov_rate),
        "SAR rho 95% CI coverage out of range: {rho_cov_rate}"
    );
}

#[test]
fn test_c2_mc_sem_unbiasedness_and_ci_coverage() {
    let w = SpatialWeights::grid_contiguity(12, 12, ContiguityType::Queen, WeightStyle::Row)
        .expect("12x12 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 2101);
    let true_lam = 0.50;
    let true_beta = [0.5, -1.8, 1.2];
    let true_sigma = 0.35;
    let xb = x.matvec(&true_beta).expect("xb");

    let eng = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5).expect("eig");
    let (_, lu_true) = eng.eval_exact_with_factors(true_lam).expect("lu");
    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        ..SpatialMleConfig::default()
    };

    let reps = 60usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2102);
    let mut lam_sum = 0.0;
    let mut beta_sums = [0.0; 3];
    let mut lam_cov = 0usize;
    let mut beta_cov = [0usize; 3];
    let z_crit = 1.959_963_984_540_054;

    for _ in 0..reps {
        let eps: Vec<f64> = (0..n)
            .map(|_| true_sigma * rng.next_standard_normal())
            .collect();
        let u = lu_true.solve(&eps).expect("solve");
        let y: Vec<f64> = xb.iter().zip(u.iter()).map(|(&a, &b)| a + b).collect();
        let fit = fit_sem_mle(&y, &x, &w, None, &cfg).expect("sem");
        lam_sum += fit.spatial_param;
        if (fit.spatial_param - true_lam).abs() <= z_crit * fit.spatial_param_se {
            lam_cov += 1;
        }
        for j in 0..3 {
            let b = fit.betas[j].estimate;
            let se = fit.betas[j].std_error;
            beta_sums[j] += b;
            if (b - true_beta[j]).abs() <= z_crit * se {
                beta_cov[j] += 1;
            }
        }
    }

    let lam_bias = (lam_sum / (reps as f64)) - true_lam;
    assert!(
        lam_bias.abs() < 0.06,
        "SEM lambda MC bias too large: {lam_bias}"
    );
    for j in 0..3 {
        let b_bias = (beta_sums[j] / (reps as f64)) - true_beta[j];
        assert!(
            b_bias.abs() < 0.06,
            "SEM beta[{j}] MC bias too large: {b_bias}"
        );
        let cov_rate = (beta_cov[j] as f64) / (reps as f64);
        assert!(
            (0.82..=1.0).contains(&cov_rate),
            "SEM beta[{j}] 95% CI coverage out of range: {cov_rate}"
        );
    }
    let lam_cov_rate = (lam_cov as f64) / (reps as f64);
    assert!(
        (0.82..=1.0).contains(&lam_cov_rate),
        "SEM lambda 95% CI coverage out of range: {lam_cov_rate}"
    );
}

#[test]
fn test_c3_mc_sdm_unbiasedness_and_impact_ci_coverage() {
    let w = SpatialWeights::grid_contiguity(12, 12, ContiguityType::Queen, WeightStyle::Row)
        .expect("12x12 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 1, 2201);
    let x1 = x.column(1).expect("c1");
    let wx1 = w.spmv(&x1).expect("wx1");

    let true_rho = 0.40;
    let true_beta = [1.0, 2.0];
    let true_theta1 = 0.8;
    let true_sigma = 0.35;
    let xb = x.matvec(&true_beta).expect("xb");

    let eng = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5).expect("eig");
    let (_, lu_true) = eng.eval_exact_with_factors(true_rho).expect("lu");

    // Exact true total impact = (beta1 + theta1) / (1 - rho).
    let true_total_imp = (true_beta[1] + true_theta1) / (1.0 - true_rho);
    // Exact true direct impact via (I - rho W)^{-1}:
    let t0_true = {
        let mut s = 0.0;
        let mut t1 = 0.0;
        for j in 0..n {
            let mut ej = vec![0.0; n];
            ej[j] = 1.0;
            let col = lu_true.solve(&ej).expect("solve");
            s += col[j];
            let wcol = w.spmv(&col).expect("wcol");
            t1 += wcol[j];
        }
        (s / (n as f64), t1 / (n as f64))
    };
    let true_direct_imp = true_beta[1] * t0_true.0 + true_theta1 * t0_true.1;

    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        ..SpatialMleConfig::default()
    };

    let reps = 60usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2202);
    let mut rho_sum = 0.0;
    let mut theta_sum = 0.0;
    let mut dir_cov = 0usize;
    let mut tot_cov = 0usize;

    for r in 0..reps {
        let rhs: Vec<f64> = (0..n)
            .map(|i| xb[i] + true_theta1 * wx1[i] + true_sigma * rng.next_standard_normal())
            .collect();
        let y = lu_true.solve(&rhs).expect("solve");
        let fit = fit_sdm_mle(&y, &x, &w, None, &cfg).expect("sdm");
        rho_sum += fit.spatial_param;
        theta_sum += fit.thetas[0].estimate;

        let imp = compute_impacts(
            &fit,
            &w,
            &ImpactsConfig {
                draws: 400,
                seed: 500 + r as u64,
                trace_method: ImpactTraceMethod::Exact,
                threads: Some(2),
                ..ImpactsConfig::default()
            },
        )
        .expect("imp");
        let v = &imp.variables[0];
        if true_direct_imp >= v.direct.ci_lower && true_direct_imp <= v.direct.ci_upper {
            dir_cov += 1;
        }
        if true_total_imp >= v.total.ci_lower && true_total_imp <= v.total.ci_upper {
            tot_cov += 1;
        }
    }

    let rho_bias = (rho_sum / (reps as f64)) - true_rho;
    let theta_bias = (theta_sum / (reps as f64)) - true_theta1;
    assert!(rho_bias.abs() < 0.06, "SDM rho bias: {rho_bias}");
    assert!(theta_bias.abs() < 0.08, "SDM theta bias: {theta_bias}");
    let dir_rate = (dir_cov as f64) / (reps as f64);
    let tot_rate = (tot_cov as f64) / (reps as f64);
    assert!(
        (0.80..=1.0).contains(&dir_rate),
        "SDM direct impact 95% CI coverage: {dir_rate}"
    );
    assert!(
        (0.80..=1.0).contains(&tot_rate),
        "SDM total impact 95% CI coverage: {tot_rate}"
    );
}

#[test]
fn test_c4_mc_null_calibration_moran_and_lm_type1_error() {
    let w = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Queen, WeightStyle::Row)
        .expect("6x6 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 2301);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2302);

    let reps = 100usize;
    let mut moran_sum = 0.0;
    let mut moran_rej = 0usize;
    let mut lm_lag_rej = 0usize;
    let mut lm_err_rej = 0usize;

    for _ in 0..reps {
        let y: Vec<f64> = (0..n).map(|_| rng.next_standard_normal()).collect();
        let mi = moran_i(&y, &w, None).expect("moran");
        moran_sum += mi.statistic;
        if mi.p_randomization < 0.05 {
            moran_rej += 1;
        }
        let lm = anselin_lm_diagnostics(&y, &x, &w).expect("lm");
        if lm.lm_lag.p_value < 0.05 {
            lm_lag_rej += 1;
        }
        if lm.lm_error.p_value < 0.05 {
            lm_err_rej += 1;
        }
    }

    let mean_i = moran_sum / (reps as f64);
    let expected_i = -1.0 / ((n - 1) as f64);
    assert!(
        (mean_i - expected_i).abs() < 0.03,
        "Moran null mean {mean_i} vs expected {expected_i}"
    );
    let m_rate = (moran_rej as f64) / (reps as f64);
    let lag_rate = (lm_lag_rej as f64) / (reps as f64);
    let err_rate = (lm_err_rej as f64) / (reps as f64);
    assert!(
        (0.01..=0.14).contains(&m_rate),
        "Moran Type I rate: {m_rate}"
    );
    assert!(
        (0.01..=0.14).contains(&lag_rate),
        "LM_lag Type I rate: {lag_rate}"
    );
    assert!(
        (0.01..=0.14).contains(&err_rate),
        "LM_error Type I rate: {err_rate}"
    );
}

// ===========================================================================
// SECTION D: Numerical Invariance & Parallel Determinism
// ===========================================================================

#[test]
fn test_d1_invariance_row_permutation_equivariance() {
    let w = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Queen, WeightStyle::Row)
        .expect("6x6 queen");
    let n = w.n();
    let (x, names) = build_x_with_intercept(n, 2, 3001);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3002);
    let xb = x.matvec(&[1.5, 2.0, -1.2]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.4 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.5, &rhs);

    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm).expect("shuffle");

    let w_p = permute_weights(&w, &perm);
    let y_p: Vec<f64> = perm.iter().map(|&old| y[old]).collect();
    let mut x_p_data = Vec::with_capacity(n * 3);
    for &old in &perm {
        for c in 0..3 {
            x_p_data.push(x.get(old, c).expect("g"));
        }
    }
    let x_p = DenseMatrix::from_vec(n, 3, x_p_data).expect("x_p");

    let m1 = moran_i(&y, &w, None).expect("m1");
    let m2 = moran_i(&y_p, &w_p, None).expect("m2");
    assert!((m1.statistic - m2.statistic).abs() < 1e-12);
    assert!((m1.var_randomization - m2.var_randomization).abs() < 1e-12);

    let g1 = geary_c(&y, &w, None).expect("g1");
    let g2 = geary_c(&y_p, &w_p, None).expect("g2");
    assert!((g1.statistic - g2.statistic).abs() < 1e-12);

    let l1 = local_moran(
        &y,
        &w,
        &LisaConfig {
            permutation: None,
            ..LisaConfig::default()
        },
    )
    .expect("l1");
    let l2 = local_moran(
        &y_p,
        &w_p,
        &LisaConfig {
            permutation: None,
            ..LisaConfig::default()
        },
    )
    .expect("l2");
    for (new_i, &old_i) in perm.iter().enumerate() {
        assert!((l2.local_i[new_i] - l1.local_i[old_i]).abs() < 1e-12);
    }

    let gi1 = getis_ord_g(
        &y,
        &w,
        &GetisOrdConfig {
            permutation: None,
            ..GetisOrdConfig::default()
        },
    )
    .expect("gi1");
    let gi2 = getis_ord_g(
        &y_p,
        &w_p,
        &GetisOrdConfig {
            permutation: None,
            ..GetisOrdConfig::default()
        },
    )
    .expect("gi2");
    for (new_i, &old_i) in perm.iter().enumerate() {
        assert!((gi2.statistics[new_i] - gi1.statistics[old_i]).abs() < 1e-12);
    }

    let lm1 = anselin_lm_diagnostics(&y, &x, &w).expect("lm1");
    let lm2 = anselin_lm_diagnostics(&y_p, &x_p, &w_p).expect("lm2");
    assert!((lm1.lm_lag.statistic - lm2.lm_lag.statistic).abs() < 1e-11);
    assert!((lm1.lm_error.statistic - lm2.lm_error.statistic).abs() < 1e-11);

    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        ..SpatialMleConfig::default()
    };
    let sar1 = fit_sar_mle(&y, &x, &w, Some(&names), &cfg).expect("sar1");
    let sar2 = fit_sar_mle(&y_p, &x_p, &w_p, Some(&names), &cfg).expect("sar2");
    assert!((sar1.spatial_param - sar2.spatial_param).abs() < 1e-7);
    assert!((sar1.log_lik - sar2.log_lik).abs() < 1e-10);

    let sem1 = fit_sem_mle(&y, &x, &w, Some(&names), &cfg).expect("sem1");
    let sem2 = fit_sem_mle(&y_p, &x_p, &w_p, Some(&names), &cfg).expect("sem2");
    assert!((sem1.spatial_param - sem2.spatial_param).abs() < 1e-7);

    let sdm1 = fit_sdm_mle(&y, &x, &w, Some(&names), &cfg).expect("sdm1");
    let sdm2 = fit_sdm_mle(&y_p, &x_p, &w_p, Some(&names), &cfg).expect("sdm2");
    assert!((sdm1.spatial_param - sdm2.spatial_param).abs() < 1e-7);
    for j in 0..2 {
        assert!((sdm1.thetas[j].estimate - sdm2.thetas[j].estimate).abs() < 1e-7);
    }
}

#[test]
fn test_d2_invariance_dependent_and_covariate_scaling() {
    let w = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Queen, WeightStyle::Row)
        .expect("6x6 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 3101);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3102);
    let xb = x.matvec(&[1.0, 2.0, -1.0]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.5 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.48, &rhs);

    // Scale y -> 10.0 * y and column 1 -> 0.25 * x1.
    let c_y = 10.0;
    let s_x1 = 0.25;
    let y_s: Vec<f64> = y.iter().map(|&v| c_y * v).collect();
    let mut x_s_data = x.as_slice().to_vec();
    for r in 0..n {
        x_s_data[r * 3 + 1] *= s_x1;
    }
    let x_s = DenseMatrix::from_vec(n, 3, x_s_data).expect("x_s");

    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        ..SpatialMleConfig::default()
    };

    let sar1 = fit_sar_mle(&y, &x, &w, None, &cfg).expect("sar1");
    let sar2 = fit_sar_mle(&y_s, &x_s, &w, None, &cfg).expect("sar2");
    assert!((sar1.spatial_param - sar2.spatial_param).abs() < 1e-7);
    assert!((sar2.betas[0].estimate / c_y - sar1.betas[0].estimate).abs() < 1e-7);
    assert!((sar2.betas[1].estimate * s_x1 / c_y - sar1.betas[1].estimate).abs() < 1e-7);
    assert!((sar2.betas[2].estimate / c_y - sar1.betas[2].estimate).abs() < 1e-7);
    assert!((sar2.sigma2_ml / (c_y * c_y) - sar1.sigma2_ml).abs() < 1e-7);

    let sdm1 = fit_sdm_mle(&y, &x, &w, None, &cfg).expect("sdm1");
    let sdm2 = fit_sdm_mle(&y_s, &x_s, &w, None, &cfg).expect("sdm2");
    assert!((sdm1.spatial_param - sdm2.spatial_param).abs() < 1e-7);
    assert!((sdm2.thetas[0].estimate * s_x1 / c_y - sdm1.thetas[0].estimate).abs() < 1e-7);
}

#[test]
fn test_d3_invariance_rigid_motion_knn_and_distance_band() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3201);
    let coords: Vec<[f64; 2]> = (0..40)
        .map(|_| [rng.next_f64() * 100.0, rng.next_f64() * 100.0])
        .collect();
    let angle = 0.73_f64;
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let rotated: Vec<[f64; 2]> = coords
        .iter()
        .map(|&[x, y]| [cos_a * x - sin_a * y + 250.0, sin_a * x + cos_a * y - 120.0])
        .collect();

    let w1 = SpatialWeights::knn(&coords, 6, DistanceMetric::Euclidean, WeightStyle::Row)
        .expect("knn 1");
    let w2 = SpatialWeights::knn(&rotated, 6, DistanceMetric::Euclidean, WeightStyle::Row)
        .expect("knn 2");
    assert_eq!(w1.row_ptr(), w2.row_ptr());
    assert_eq!(w1.col_idx(), w2.col_idx());
    for (&a, &b) in w1.values().iter().zip(w2.values().iter()) {
        assert!((a - b).abs() < 1e-14);
    }

    let db1 = SpatialWeights::distance_band(
        &coords,
        0.0,
        35.0,
        DistanceMetric::Euclidean,
        WeightStyle::Row,
        IslandPolicy::ZeroRow,
    )
    .expect("db 1");
    let db2 = SpatialWeights::distance_band(
        &rotated,
        0.0,
        35.0,
        DistanceMetric::Euclidean,
        WeightStyle::Row,
        IslandPolicy::ZeroRow,
    )
    .expect("db 2");
    assert_eq!(db1.row_ptr(), db2.row_ptr());
    assert_eq!(db1.col_idx(), db2.col_idx());
}

#[test]
fn test_d4_determinism_multithread_vs_singlethread_all_engines() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3301);
    let coords: Vec<[f64; 2]> = (0..80)
        .map(|_| [rng.next_f64() * 50.0, rng.next_f64() * 50.0])
        .collect();
    let w1 = SpatialWeights::knn_with_threads(
        &coords,
        6,
        DistanceMetric::Euclidean,
        WeightStyle::Row,
        Some(1),
    )
    .expect("w 1t");
    let w4 = SpatialWeights::knn_with_threads(
        &coords,
        6,
        DistanceMetric::Euclidean,
        WeightStyle::Row,
        Some(4),
    )
    .expect("w 4t");
    assert_eq!(w1.row_ptr(), w4.row_ptr());
    assert_eq!(w1.col_idx(), w4.col_idx());
    assert_eq!(w1.values(), w4.values());

    let (x, _) = build_x_with_intercept(80, 2, 3302);
    let xb = x.matvec(&[1.0, 1.5, -1.0]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.5 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w1, 0.45, &rhs);

    let p1 = PermutationConfig {
        permutations: 999,
        seed: 777,
        threads: Some(1),
    };
    let p4 = PermutationConfig {
        permutations: 999,
        seed: 777,
        threads: Some(4),
    };

    let m1 = moran_i(&y, &w1, Some(&p1)).expect("m1");
    let m4 = moran_i(&y, &w1, Some(&p4)).expect("m4");
    assert_eq!(m1.statistic.to_bits(), m4.statistic.to_bits());
    assert_eq!(m1.permutation, m4.permutation);

    let l1 = local_moran(
        &y,
        &w1,
        &LisaConfig {
            permutation: Some(p1),
            ..LisaConfig::default()
        },
    )
    .expect("l1");
    let l4 = local_moran(
        &y,
        &w1,
        &LisaConfig {
            permutation: Some(p4),
            ..LisaConfig::default()
        },
    )
    .expect("l4");
    assert_eq!(l1.p_permutation_two_sided, l4.p_permutation_two_sided);

    let g1 = getis_ord_g(
        &y,
        &w1,
        &GetisOrdConfig {
            permutation: Some(p1),
            ..GetisOrdConfig::default()
        },
    )
    .expect("g1");
    let g4 = getis_ord_g(
        &y,
        &w1,
        &GetisOrdConfig {
            permutation: Some(p4),
            ..GetisOrdConfig::default()
        },
    )
    .expect("g4");
    assert_eq!(g1.p_permutation_two_sided, g4.p_permutation_two_sided);

    let cfg1 = SpatialMleConfig {
        logdet_method: LogDetMethod::PaceBarryGrid {
            knots: 41,
            spacing: GridNodeSpacing::ChebyshevLobatto,
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads: Some(1),
        },
        covariance: CovarianceMethod::ExpectedFisherHutchinson {
            probes: 100,
            seed: 99,
        },
        threads: Some(1),
        ..SpatialMleConfig::default()
    };
    let cfg4 = SpatialMleConfig {
        logdet_method: LogDetMethod::PaceBarryGrid {
            knots: 41,
            spacing: GridNodeSpacing::ChebyshevLobatto,
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads: Some(4),
        },
        covariance: CovarianceMethod::ExpectedFisherHutchinson {
            probes: 100,
            seed: 99,
        },
        threads: Some(4),
        ..SpatialMleConfig::default()
    };

    let sdm1 = fit_sdm_mle(&y, &x, &w1, None, &cfg1).expect("sdm1");
    let sdm4 = fit_sdm_mle(&y, &x, &w1, None, &cfg4).expect("sdm4");
    assert!((sdm1.spatial_param - sdm4.spatial_param).abs() < 1e-12);
    assert!((sdm1.spatial_param_se - sdm4.spatial_param_se).abs() < 1e-12);

    let imp1 = compute_impacts(
        &sdm1,
        &w1,
        &ImpactsConfig {
            draws: 500,
            seed: 123,
            trace_method: ImpactTraceMethod::PowerSeries {
                order: 60,
                probes: 50,
            },
            threads: Some(1),
            ..ImpactsConfig::default()
        },
    )
    .expect("imp1");
    let imp4 = compute_impacts(
        &sdm4,
        &w1,
        &ImpactsConfig {
            draws: 500,
            seed: 123,
            trace_method: ImpactTraceMethod::PowerSeries {
                order: 60,
                probes: 50,
            },
            threads: Some(4),
            ..ImpactsConfig::default()
        },
    )
    .expect("imp4");
    assert!((imp1.variables[0].total.mc_mean - imp4.variables[0].total.mc_mean).abs() < 1e-12);
    assert!(
        (imp1.variables[0].total.mc_std_error - imp4.variables[0].total.mc_std_error).abs() < 1e-12
    );
}

#[test]
fn test_d5_invariance_logdet_backends_and_orderings() {
    let w = SpatialWeights::grid_contiguity(8, 8, ContiguityType::Queen, WeightStyle::Row)
        .expect("8x8 queen");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 3401);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3402);
    let xb = x.matvec(&[1.0, 1.5, -0.7]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.5 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.52, &rhs);

    let methods = [
        LogDetMethod::ExactEigen,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::Natural,
            pivot_threshold: 0.1,
        },
        LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        LogDetMethod::SparseLu {
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 1.0,
        },
        LogDetMethod::PaceBarryGrid {
            knots: 41,
            spacing: GridNodeSpacing::Uniform,
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads: Some(2),
        },
        LogDetMethod::PaceBarryGrid {
            knots: 41,
            spacing: GridNodeSpacing::ChebyshevLobatto,
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads: Some(2),
        },
    ];

    let base = fit_sar_mle(
        &y,
        &x,
        &w,
        None,
        &SpatialMleConfig {
            logdet_method: methods[0],
            ..SpatialMleConfig::default()
        },
    )
    .expect("base sar");

    for (idx, &m) in methods.iter().enumerate().skip(1) {
        let fit = fit_sar_mle(
            &y,
            &x,
            &w,
            None,
            &SpatialMleConfig {
                logdet_method: m,
                ..SpatialMleConfig::default()
            },
        )
        .expect("sar method");
        assert!(
            (fit.spatial_param - base.spatial_param).abs() < 1e-8,
            "method {idx} rho {} vs {}",
            fit.spatial_param,
            base.spatial_param
        );
        assert!(
            (fit.log_lik - base.log_lik).abs() < 1e-10,
            "method {idx} loglik {} vs {}",
            fit.log_lik,
            base.log_lik
        );
    }
}

// ===========================================================================
// SECTION E: Edge Cases, Robustness, Boundary Constraints (ZERO panics)
// ===========================================================================

#[test]
fn test_e1_robustness_nan_and_inf_rejected_cleanly() {
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Rook, WeightStyle::Row)
        .expect("4x4 rook");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 4001);
    let mut y_ok: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5).collect();
    y_ok[5] = f64::NAN;
    assert!(matches!(
        moran_i(&y_ok, &w, None),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        geary_c(&y_ok, &w, None),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        local_moran(&y_ok, &w, &LisaConfig::default()),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        getis_ord_g(&y_ok, &w, &GetisOrdConfig::default()),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        fit_ols(&y_ok, &x),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        fit_sar_mle(&y_ok, &x, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        fit_sem_mle(&y_ok, &x, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        fit_sdm_mle(&y_ok, &x, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::NonFiniteInput { .. })
    ));

    y_ok[5] = f64::INFINITY;
    assert!(matches!(
        moran_i(&y_ok, &w, None),
        Err(SpatialError::NonFiniteInput { .. })
    ));

    assert!(matches!(
        DenseMatrix::from_vec(2, 2, vec![1.0, f64::NEG_INFINITY, 0.0, 1.0]),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        SpatialWeights::knn(
            &[[0.0, 0.0], [f64::NAN, 1.0], [2.0, 2.0]],
            1,
            DistanceMetric::Euclidean,
            WeightStyle::Row,
        ),
        Err(SpatialError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        brent_minimize(|v| Ok(v * v), f64::NAN, 1.0, &BrentConfig::default()),
        Err(SpatialError::InvalidParameter { .. })
    ));
    assert!(matches!(
        central_diff_hessian(|_| Ok(1.0), &[0.0, f64::INFINITY]),
        Err(SpatialError::NonFiniteInput { .. })
    ));
}

#[test]
fn test_e2_robustness_collinear_and_rank_deficient_designs() {
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Rook, WeightStyle::Row)
        .expect("4x4 rook");
    let n = w.n();
    let y: Vec<f64> = (0..n).map(|i| (i as f64) * 1.1 + 0.3).collect();

    // Column 2 = 2 * Column 1 (exact collinearity).
    let mut x_col_data = Vec::with_capacity(n * 3);
    for i in 0..n {
        let v = (i as f64) * 0.5;
        x_col_data.push(1.0);
        x_col_data.push(v);
        x_col_data.push(2.0 * v);
    }
    let x_col = DenseMatrix::from_vec(n, 3, x_col_data).expect("x_col");

    assert!(matches!(
        fit_ols(&y, &x_col),
        Err(SpatialError::RankDeficientDesign { .. })
    ));
    assert!(matches!(
        anselin_lm_diagnostics(&y, &x_col, &w),
        Err(SpatialError::RankDeficientDesign { .. })
    ));
    assert!(matches!(
        moran_i_ols_residuals(&y, &x_col, &w),
        Err(SpatialError::RankDeficientDesign { .. })
    ));
    assert!(matches!(
        fit_sar_mle(&y, &x_col, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::RankDeficientDesign { .. })
    ));
    assert!(matches!(
        fit_sem_mle(&y, &x_col, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::RankDeficientDesign { .. })
    ));
    assert!(matches!(
        fit_sdm_mle(&y, &x_col, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::RankDeficientDesign { .. })
    ));

    // Constant-only X passed to SDM must reject because no non-constant column exists to lag.
    let x_const = DenseMatrix::from_vec(n, 1, vec![1.0; n]).expect("const X");
    assert!(matches!(
        fit_sdm_mle(&y, &x_const, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::InvalidParameter { name: "durbin", .. })
    ));
}

#[test]
fn test_e3_robustness_dimension_mismatches() {
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Rook, WeightStyle::Row)
        .expect("4x4 rook");
    let (x, _) = build_x_with_intercept(16, 2, 4101);
    let y_short = vec![1.0; 15];

    assert!(matches!(
        moran_i(&y_short, &w, None),
        Err(SpatialError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        fit_ols(&y_short, &x),
        Err(SpatialError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        fit_sar_mle(&y_short, &x, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        fit_sem_mle(&y_short, &x, &w, None, &SpatialMleConfig::default()),
        Err(SpatialError::DimensionMismatch { .. })
    ));

    let bad_names = vec!["only_one".to_string()];
    let y_ok: Vec<f64> = (0..16).map(|i| i as f64).collect();
    assert!(matches!(
        fit_sar_mle(
            &y_ok,
            &x,
            &w,
            Some(&bad_names),
            &SpatialMleConfig::default()
        ),
        Err(SpatialError::DimensionMismatch { .. })
    ));

    // Out-of-bounds & duplicate Durbin column specifications.
    assert!(matches!(
        fit_sdm_mle(
            &y_ok,
            &x,
            &w,
            None,
            &SpatialMleConfig {
                durbin: DurbinSpec::Columns(vec![99]),
                ..SpatialMleConfig::default()
            }
        ),
        Err(SpatialError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        fit_sdm_mle(
            &y_ok,
            &x,
            &w,
            None,
            &SpatialMleConfig {
                durbin: DurbinSpec::Columns(vec![1, 1]),
                ..SpatialMleConfig::default()
            }
        ),
        Err(SpatialError::InvalidParameter { name: "durbin", .. })
    ));
}

#[test]
fn test_e4_robustness_constant_variable_and_zero_sse() {
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Rook, WeightStyle::Row)
        .expect("4x4 rook");
    let n = w.n();
    let (x, _) = build_x_with_intercept(n, 2, 4201);
    let y_const = vec![42.0; n];

    assert!(matches!(
        moran_i(&y_const, &w, None),
        Err(SpatialError::ConstantVariable { .. })
    ));
    assert!(matches!(
        geary_c(&y_const, &w, None),
        Err(SpatialError::ConstantVariable { .. })
    ));
    assert!(matches!(
        local_moran(&y_const, &w, &LisaConfig::default()),
        Err(SpatialError::ConstantVariable { .. })
    ));
    assert!(matches!(
        getis_ord_g(&y_const, &w, &GetisOrdConfig::default()),
        Err(SpatialError::ConstantVariable { .. })
    ));

    // Exact noiseless linear relation on orthogonal power-of-two X -> SSE == 0.0 -> DegenerateVariance.
    let w4 = SpatialWeights::grid_contiguity(2, 2, ContiguityType::Rook, WeightStyle::Row)
        .expect("2x2 rook");
    let x_exact = DenseMatrix::from_vec(4, 2, vec![1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
        .expect("x_exact");
    let y_exact = [2.0, 2.0, 6.0, 6.0];
    assert!(matches!(
        fit_ols(&y_exact, &x_exact),
        Err(SpatialError::DegenerateVariance { .. })
    ));
    assert!(matches!(
        anselin_lm_diagnostics(&y_exact, &x_exact, &w4),
        Err(SpatialError::DegenerateVariance { .. })
    ));
    let _ = x;
}

#[test]
fn test_e5_robustness_tiny_n_and_insufficient_sample_size() {
    // n = 0 CSR rejected
    assert!(matches!(
        SpatialWeights::from_csr(
            0,
            vec![0],
            vec![],
            vec![],
            WeightStyle::Row,
            IslandPolicy::ZeroRow
        ),
        Err(SpatialError::InsufficientSampleSize { .. })
    ));
    // k-NN with k >= n rejected
    assert!(matches!(
        SpatialWeights::knn(
            &[[0.0, 0.0], [1.0, 1.0]],
            2,
            DistanceMetric::Euclidean,
            WeightStyle::Row,
        ),
        Err(SpatialError::InvalidParameter { .. })
    ));
    // 1x1 grid rejected
    assert!(matches!(
        SpatialWeights::grid_contiguity(1, 1, ContiguityType::Queen, WeightStyle::Row),
        Err(SpatialError::InsufficientSampleSize { .. })
    ));
    // n = 3 in moran_i (requires >= 4 for Cliff-Ord (n-2)(n-3) denominator)
    let w3 = build_circulant_weights(3, WeightStyle::Row);
    assert!(matches!(
        moran_i(&[1.0, 2.0, 3.0], &w3, None),
        Err(SpatialError::InsufficientSampleSize { .. })
    ));
    assert!(matches!(
        geary_c(&[1.0, 2.0, 3.0], &w3, None),
        Err(SpatialError::InsufficientSampleSize { .. })
    ));
    // n <= k in OLS / SAR / SEM
    let x3 =
        DenseMatrix::from_vec(3, 3, vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]).expect("x3");
    assert!(matches!(
        fit_ols(&[1.0, 2.0, 3.0], &x3),
        Err(SpatialError::InsufficientSampleSize { .. })
    ));
    assert!(matches!(
        fit_sar_mle(
            &[1.0, 2.0, 3.0],
            &x3,
            &w3,
            None,
            &SpatialMleConfig::default()
        ),
        Err(SpatialError::InsufficientSampleSize { .. })
    ));
}

#[test]
fn test_e6_robustness_islands_and_disconnected_components() {
    // 5 units: 0-1-2-3 form a 4-cycle, unit 4 is an isolated island.
    let mut edges = Vec::new();
    for i in 0..4 {
        edges.push(CooEdge {
            row: i,
            col: (i + 3) % 4,
            weight: 1.0,
        });
        edges.push(CooEdge {
            row: i,
            col: (i + 1) % 4,
            weight: 1.0,
        });
    }
    assert!(matches!(
        SpatialWeights::from_coo(5, &edges, WeightStyle::Row, IslandPolicy::Reject),
        Err(SpatialError::IslandDetected {
            count: 1,
            first_index: 4
        })
    ));

    let w_zero = SpatialWeights::from_coo(5, &edges, WeightStyle::Row, IslandPolicy::ZeroRow)
        .expect("zero row island");
    assert_eq!(w_zero.summary().expect("sum").island_count, 1);

    let y = [1.0, 2.5, 4.0, 3.0, 5.0];
    let mi = moran_i(&y, &w_zero, None).expect("moran with island");
    assert!(mi.statistic.is_finite());

    let lisa = local_moran(
        &y,
        &w_zero,
        &LisaConfig {
            permutation: None,
            ..LisaConfig::default()
        },
    )
    .expect("lisa with island");
    assert_eq!(lisa.quadrants[4], LisaQuadrant::NotSignificant);
    assert!((lisa.local_i[4]).abs() < 1e-15);

    let gi_no_star = getis_ord_g(
        &y,
        &w_zero,
        &GetisOrdConfig {
            star: false,
            permutation: None,
            ..GetisOrdConfig::default()
        },
    )
    .expect("gi with island");
    assert!(!gi_no_star.is_significant[4]);

    // Polygon contiguity with disconnected island polygon.
    let polys = vec![
        PolygonGeometry {
            rings: vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]],
        },
        PolygonGeometry {
            rings: vec![vec![[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]]],
        },
        PolygonGeometry {
            rings: vec![vec![[10.0, 10.0], [11.0, 10.0], [11.0, 11.0], [10.0, 11.0]]],
        },
    ];
    assert!(matches!(
        SpatialWeights::polygon_contiguity(
            &polys,
            ContiguityType::Queen,
            1e-9,
            WeightStyle::Row,
            IslandPolicy::Reject,
        ),
        Err(SpatialError::IslandDetected {
            count: 1,
            first_index: 2
        })
    ));
}

#[test]
fn test_e7_robustness_extreme_parameters_and_boundary_constraints() {
    let w = SpatialWeights::grid_contiguity(8, 8, ContiguityType::Queen, WeightStyle::Row)
        .expect("8x8 queen");
    let n = w.n();
    let (x, names) = build_x_with_intercept(n, 2, 4301);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4302);
    let xb = x.matvec(&[1.0, 1.5, -0.8]).expect("xb");

    for &extreme_rho in &[-0.90_f64, 0.94_f64] {
        let rhs: Vec<f64> = xb
            .iter()
            .map(|&v| v + 0.3 * rng.next_standard_normal())
            .collect();
        let y = solve_i_minus_psi_w(&w, extreme_rho, &rhs);
        let fit = fit_sar_mle(
            &y,
            &x,
            &w,
            Some(&names),
            &SpatialMleConfig {
                logdet_method: LogDetMethod::ExactEigen,
                ..SpatialMleConfig::default()
            },
        )
        .expect("extreme rho SAR");
        assert!(fit.spatial_param.is_finite());
        assert!((fit.spatial_param - extreme_rho).abs() < 0.12);
    }

    // Domain boundary rejection in LogDetEngine.
    let eng = LogDetEngine::prepare(&w, LogDetMethod::ExactEigen, 1e-5).expect("eng");
    let bounds = eng.domain_bounds();
    assert!(matches!(
        eng.eval(bounds.rho_max),
        Err(SpatialError::NonInvertibleSpatialMatrix { .. })
    ));
    assert!(matches!(
        eng.eval(bounds.rho_min),
        Err(SpatialError::NonInvertibleSpatialMatrix { .. })
    ));

    // Invalid Brent bounds and max_iter == 0.
    assert!(matches!(
        brent_minimize(Ok, 1.0, 1.0, &BrentConfig::default()),
        Err(SpatialError::InvalidParameter { name: "bounds", .. })
    ));
    assert!(matches!(
        brent_minimize(
            |v| Ok(v * v),
            -1.0,
            1.0,
            &BrentConfig {
                max_iter: 0,
                ..BrentConfig::default()
            }
        ),
        Err(SpatialError::InvalidParameter {
            name: "max_iter",
            ..
        })
    ));

    // Impacts rejected for SEM, draws == 0, and invalid conf_level.
    let rhs_s: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.4 * rng.next_standard_normal())
        .collect();
    let sem = fit_sem_mle(&rhs_s, &x, &w, Some(&names), &SpatialMleConfig::default()).expect("sem");
    assert!(matches!(
        compute_impacts(&sem, &w, &ImpactsConfig::default()),
        Err(SpatialError::InvalidParameter { .. })
    ));
    let sar = fit_sar_mle(&rhs_s, &x, &w, Some(&names), &SpatialMleConfig::default()).expect("sar");
    assert!(matches!(
        compute_impacts(
            &sar,
            &w,
            &ImpactsConfig {
                draws: 0,
                ..ImpactsConfig::default()
            }
        ),
        Err(SpatialError::InvalidParameter { name: "draws", .. })
    ));
    assert!(matches!(
        compute_impacts(
            &sar,
            &w,
            &ImpactsConfig {
                conf_level: 1.5,
                ..ImpactsConfig::default()
            }
        ),
        Err(SpatialError::InvalidParameter {
            name: "conf_level",
            ..
        })
    ));

    // Nested test mismatches (SAR passed as SEM).
    assert!(matches!(
        common_factor_lr_test(&sar, &sem),
        Err(SpatialError::InvalidParameter { .. })
    ));
    assert!(matches!(
        sdm_vs_sar_lr_test(&sar, &sar),
        Err(SpatialError::InvalidParameter { .. })
    ));
    assert!(matches!(
        wald_durbin_test(&sar),
        Err(SpatialError::InvalidParameter { .. })
    ));
}

#[test]
fn test_e8_robustness_invalid_csr_and_malformed_parsers() {
    // Unsorted column indices within row 0 (col 2 followed by col 1).
    assert!(matches!(
        SpatialWeights::from_csr(
            3,
            vec![0, 2, 3, 4],
            vec![2, 1, 0, 0],
            vec![0.5, 0.5, 1.0, 1.0],
            WeightStyle::Row,
            IslandPolicy::Reject,
        ),
        Err(SpatialError::InvalidCsrStructure { .. })
    ));
    // Self-loop diagonal entry.
    assert!(matches!(
        SpatialWeights::from_csr(
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![1.0, 1.0],
            WeightStyle::Binary,
            IslandPolicy::Reject,
        ),
        Err(SpatialError::InvalidCsrStructure { .. })
    ));
    // Duplicate column index in row 0.
    assert!(matches!(
        SpatialWeights::from_csr(
            2,
            vec![0, 2, 3],
            vec![1, 1, 0],
            vec![0.5, 0.5, 1.0],
            WeightStyle::Row,
            IslandPolicy::Reject,
        ),
        Err(SpatialError::InvalidCsrStructure { .. })
    ));
    // Wrong row_ptr length.
    assert!(matches!(
        SpatialWeights::from_csr(
            2,
            vec![0, 1],
            vec![1],
            vec![1.0],
            WeightStyle::Row,
            IslandPolicy::Reject,
        ),
        Err(SpatialError::InvalidCsrStructure { .. })
    ));

    // Malformed CSV (ragged row length).
    assert!(matches!(
        parse_csv_str("a,b\n1,2\n3\n"),
        Err(SpatialError::ParseError { .. })
    ));
    // Empty CSV.
    assert!(matches!(
        parse_csv_str(""),
        Err(SpatialError::ParseError { .. })
    ));
    // Non-existent GAL / GWT files cleanly return Io error.
    assert!(matches!(
        read_gal(std::path::Path::new("/nonexistent/spatial_rs_missing.gal")),
        Err(SpatialError::Io(_))
    ));
    assert!(matches!(
        read_gwt(std::path::Path::new("/nonexistent/spatial_rs_missing.gwt")),
        Err(SpatialError::Io(_))
    ));
    // JSON formatter handles NaN cleanly as null without panicking.
    let j = JsonValue::Number(f64::NAN);
    assert_eq!(j.to_json_string(), "null");
}

#[test]
fn test_e9_property_row_standardized_spectral_bounds_and_perron_frobenius() {
    // Property test: for any row-standardized non-negative W with zero islands,
    // 1) W * 1 == 1 exactly,
    // 2) omega_max == 1.0 (rho_max == 1.0),
    // 3) -1.0 <= omega_min < 0.0 (so rho_min <= -1.0), hence (-1, 1) is always a valid open subset.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4401);
    for &(n, k) in &[(16usize, 4usize), (25, 5), (36, 6)] {
        let coords: Vec<[f64; 2]> = (0..n)
            .map(|_| [rng.next_f64() * 50.0, rng.next_f64() * 50.0])
            .collect();
        let w = SpatialWeights::knn(&coords, k, DistanceMetric::Euclidean, WeightStyle::Row)
            .expect("knn");
        let ones = vec![1.0; n];
        let w1 = w.spmv(&ones).expect("w1");
        for &val in &w1 {
            assert!((val - 1.0).abs() < 1e-14);
        }
        let bounds = w.spectral_bounds().expect("bounds");
        assert!((bounds.omega_max - 1.0).abs() < 1e-10);
        assert!((bounds.rho_max - 1.0).abs() < 1e-10);
        assert!(bounds.omega_min < 0.0 && bounds.omega_min >= -1.0 - 1e-10);
        assert!(bounds.rho_min <= -1.0 + 1e-10);
    }
}

#[test]
fn test_e10_audit_lanczos_invariant_subspace_breakdown_disconnected_large_n() {
    // Disconnected symmetric graph with n = 407 (> 400 so Lanczos is invoked):
    // 135 disjoint triangles (eigenvalues {1.0, -0.5}) + 1 disjoint K_2 edge (eigenvalues {1.0, -1.0}).
    // Krylov subspace breaks down at m <= 3 << n; spectral_bounds() must restart safely and
    // never underestimate |omega_min| = 1.0 (so rho_min must remain >= -1.0, never crossing -1.0).
    let n_tri = 135usize;
    let n = 3 * n_tri + 2;
    let mut edges = Vec::with_capacity(6 * n_tri + 2);
    for t in 0..n_tri {
        let a = 3 * t;
        let b = a + 1;
        let c = a + 2;
        for &(u, v) in &[(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)] {
            edges.push(CooEdge {
                row: u,
                col: v,
                weight: 1.0,
            });
        }
    }
    let u = 3 * n_tri;
    let v = u + 1;
    edges.push(CooEdge {
        row: u,
        col: v,
        weight: 1.0,
    });
    edges.push(CooEdge {
        row: v,
        col: u,
        weight: 1.0,
    });

    let w = SpatialWeights::from_coo(n, &edges, WeightStyle::Row, IslandPolicy::Reject).expect("w");
    let bounds = w.spectral_bounds().expect("bounds");
    assert!(
        (bounds.omega_max - 1.0).abs() < 1e-10,
        "omega_max={}",
        bounds.omega_max
    );
    assert!(
        bounds.omega_min <= -1.0 + 1e-10,
        "Lanczos breakdown underestimated |omega_min|: got {}",
        bounds.omega_min
    );
    assert!(
        bounds.rho_min >= -1.0 - 1e-10,
        "rho_min crossed true singularity at -1.0: got {}",
        bounds.rho_min
    );
    let eng = LogDetEngine::prepare(
        &w,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::ReverseCuthillMckee,
            pivot_threshold: 0.1,
        },
        1e-5,
    )
    .expect("logdet engine");
    // Analytical log det(I - rho W) = 135 * (ln(1 - rho) + 2*ln(1 + 0.5*rho)) + ln(1 - rho) + ln(1 + rho)
    let rho = -0.75_f64;
    let exact = (n_tri as f64) * ((1.0 - rho).ln() + 2.0 * (1.0 + 0.5 * rho).ln())
        + (1.0 - rho).ln()
        + (1.0 + rho).ln();
    let got = eng.eval(rho).expect("eval").log_det;
    assert!((got - exact).abs() < 1e-10, "got={got}, exact={exact}");
}

#[test]
fn test_e11_audit_knn_euclidean_subnormal_squared_distance_underflow() {
    // 1. Mixed-scale coordinates (max_coord_abs = 1.0 enters EuclideanSq path):
    // Distances 1e-200 and 2e-200 both underflow to 0.0 when squared in IEEE-754 f64.
    // Exact hypot fallback must still identify point 1 as strictly closer to point 2 than point 0.
    // For point 3 at 1.0, 1.0 - 2e-200 == 1.0 in IEEE-754 f64, so deterministic tie-breaking picks 0.
    let coords = [[0.0, 0.0], [1e-200, 0.0], [2e-200, 0.0], [1.0, 0.0]];
    let w = SpatialWeights::knn(&coords, 1, DistanceMetric::Euclidean, WeightStyle::Row)
        .expect("knn underflow");
    assert_eq!(w.row(0).expect("r0").0, &[1]);
    assert_eq!(w.row(1).expect("r1").0, &[0]);
    assert_eq!(w.row(2).expect("r2").0, &[1]);
    assert_eq!(w.row(3).expect("r3").0, &[0]);

    // 2. Pure tiny-scale coordinates (max_coord_abs = 4e-200 <= 1e-140 enters ExactFallback directly):
    // Point 3 at 4e-200 must strictly prefer point 2 (dist 2e-200) over point 1 (3e-200) and 0 (4e-200).
    let coords_tiny = [[0.0, 0.0], [1e-200, 0.0], [2e-200, 0.0], [4e-200, 0.0]];
    let w_tiny = SpatialWeights::knn(&coords_tiny, 1, DistanceMetric::Euclidean, WeightStyle::Row)
        .expect("knn tiny");
    assert_eq!(w_tiny.row(0).expect("r0").0, &[1]);
    assert_eq!(w_tiny.row(1).expect("r1").0, &[0]);
    assert_eq!(w_tiny.row(2).expect("r2").0, &[1]);
    assert_eq!(w_tiny.row(3).expect("r3").0, &[2]);
}

#[test]
fn test_e12_audit_lisa_complete_equal_weight_graph_degenerate_permutation() {
    // Complete graph K_5 with equal row weights 0.25: every conditional permutation of the
    // other n - 1 = 4 units yields the exact same neighbor sum (-z_i), so p_perm must equal 1.0
    // for all sites with zero 1-ULP false rejections.
    let n = 5usize;
    let mut edges = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j {
                edges.push(CooEdge {
                    row: i,
                    col: j,
                    weight: 1.0,
                });
            }
        }
    }
    let w =
        SpatialWeights::from_coo(n, &edges, WeightStyle::Row, IslandPolicy::Reject).expect("K5");
    let y = [1.0, 2.5, 4.0, 7.0, 11.5];
    let lisa = local_moran(
        &y,
        &w,
        &LisaConfig {
            scaling: LocalMoranScaling::PopulationN,
            variance_mode: LocalMoranVarianceMode::Conditional,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: Some(PermutationConfig {
                permutations: 999,
                seed: 77,
                threads: Some(2),
            }),
        },
    )
    .expect("lisa K5");
    let p_perm = lisa.p_permutation_two_sided.expect("perm p-values");
    for (i, &p) in p_perm.iter().enumerate() {
        assert!(
            (p - 1.0).abs() < 1e-15,
            "site {i}: degenerate complete-graph LISA p_perm should be 1.0, got {p}"
        );
    }
}

#[test]
fn test_e13_audit_asymmetric_knn_exact_analytical_score_foc_polish() {
    // Asymmetric k-NN weights (n = 50, complex eigenvalues) with default SparseLu mode:
    // verify SAR, SEM, and SDM achieve machine-precision concentrated profile score FOC (< 1e-10)
    // via safeguarded 1D analytical Newton / Envelope-Theorem score polish.
    let n = 50usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(8101);
    let coords: Vec<[f64; 2]> = (0..n)
        .map(|_| [rng.next_f64() * 20.0, rng.next_f64() * 20.0])
        .collect();
    let w =
        SpatialWeights::knn(&coords, 6, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");
    let (x, names) = build_x_with_intercept(n, 3, 8102);
    let xb = x.matvec(&[1.5, 0.9, -0.7, 0.5]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.6 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.44, &rhs);

    let cfg = SpatialMleConfig::default();
    let sar = fit_sar_mle(&y, &x, &w, Some(&names), &cfg).expect("sar");
    let sem = fit_sem_mle(&y, &x, &w, Some(&names), &cfg).expect("sem");
    let sdm = fit_sdm_mle(&y, &x, &w, Some(&names), &cfg).expect("sdm");

    // 1) SAR profile score: -tr(G) + (1/sigma2_ml) * e^T W y == 0.
    let g_sar = compute_g_matrix(&w, sar.spatial_param);
    let tr_g_sar: f64 = (0..n).map(|i| g_sar.get(i, i).expect("g")).sum();
    let wy = w.spmv(&y).expect("wy");
    let sar_score = -tr_g_sar + kahan_dot(&sar.residuals, &wy) / sar.sigma2_ml;
    assert!(
        sar_score.abs() < 1e-10,
        "SAR profile score FOC too large: {sar_score:.3e}"
    );

    // 2) SEM profile score (Envelope Theorem): -tr(G) + (1/sigma2_ml) * e^T W u == 0,
    //    where u = y - X beta_hat and e = (I - lambda W) u.
    let g_sem = compute_g_matrix(&w, sem.spatial_param);
    let tr_g_sem: f64 = (0..n).map(|i| g_sem.get(i, i).expect("g")).sum();
    let beta_sem: Vec<f64> = sem.betas.iter().map(|c| c.estimate).collect();
    let xb_sem = x.matvec(&beta_sem).expect("xb_sem");
    let u_sem: Vec<f64> = y
        .iter()
        .zip(xb_sem.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let wu_sem = w.spmv(&u_sem).expect("wu_sem");
    let sem_score = -tr_g_sem + kahan_dot(&sem.residuals, &wu_sem) / sem.sigma2_ml;
    assert!(
        sem_score.abs() < 1e-10,
        "SEM profile score FOC too large: {sem_score:.3e}"
    );

    // 3) SDM profile score: -tr(G) + (1/sigma2_ml) * e^T W y == 0.
    let g_sdm = compute_g_matrix(&w, sdm.spatial_param);
    let tr_g_sdm: f64 = (0..n).map(|i| g_sdm.get(i, i).expect("g")).sum();
    let sdm_score = -tr_g_sdm + kahan_dot(&sdm.residuals, &wy) / sdm.sigma2_ml;
    assert!(
        sdm_score.abs() < 1e-10,
        "SDM profile score FOC too large: {sdm_score:.3e}"
    );
}

#[test]
fn test_e14_audit_impacts_custom_small_boundary_margin() {
    // Verify compute_impacts adapts its draw-rejection margin when BrentConfig::boundary_margin < 1e-5.
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Queen, WeightStyle::Row)
        .expect("4x4 queen");
    let n = w.n();
    let (x, names) = build_x_with_intercept(n, 2, 8201);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(8202);
    let xb = x.matvec(&[1.0, 1.5, -0.8]).expect("xb");
    let rhs: Vec<f64> = xb
        .iter()
        .map(|&v| v + 0.35 * rng.next_standard_normal())
        .collect();
    let y = solve_i_minus_psi_w(&w, 0.55, &rhs);

    let cfg = SpatialMleConfig {
        logdet_method: LogDetMethod::ExactEigen,
        brent: BrentConfig {
            boundary_margin: 1e-7,
            ..BrentConfig::default()
        },
        ..SpatialMleConfig::default()
    };
    let mut sar = fit_sar_mle(&y, &x, &w, Some(&names), &cfg).expect("sar");
    // Simulate a fitted spatial_param strictly inside the tighter 1e-7 boundary margin,
    // closer than the legacy hardcoded 1e-5 margin.
    let bounds = w.spectral_bounds().expect("bounds");
    sar.spatial_param = bounds.rho_max - 2e-6;
    sar.spatial_param_se = 1e-7;
    let p = sar.covariance.nrows();
    sar.covariance
        .set(p - 2, p - 2, 1e-14)
        .expect("set var(rho)");
    for j in 0..p {
        if j != p - 2 {
            sar.covariance.set(p - 2, j, 0.0).expect("zero cov");
            sar.covariance.set(j, p - 2, 0.0).expect("zero cov");
        }
    }
    let imp = compute_impacts(
        &sar,
        &w,
        &ImpactsConfig {
            draws: 64,
            seed: 9,
            trace_method: ImpactTraceMethod::Exact,
            threads: Some(2),
            ..ImpactsConfig::default()
        },
    )
    .expect("impacts with tight boundary margin");
    assert_eq!(imp.variables.len(), 2);
    assert!(imp.variables[0].direct.point.is_finite());
    assert!(imp.variables[0].total.point.is_finite());
}

#[test]
fn test_e15_audit_complete_graph_k7_getis_ord_and_lisa_1ulp_degeneracy() {
    // Complete graph K_7 with equal row weights 1/6 (non-dyadic binary fraction):
    // algebraically (n - 1) * S1_i - W_i^2 == 0 and n * S1_i^* - (W_i^*)^2 == 0,
    // yet IEEE-754 rounding yields +1.11e-16 > 0. Verify both analytical and permutation
    // statistics cleanly recognize degeneracy with zero spurious z-scores or rejections.
    let n = 7usize;
    let mut edges = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j {
                edges.push(CooEdge {
                    row: i,
                    col: j,
                    weight: 1.0,
                });
            }
        }
    }
    let w =
        SpatialWeights::from_coo(n, &edges, WeightStyle::Row, IslandPolicy::Reject).expect("K7");
    let y = [1.0, 2.5, 4.0, 7.0, 11.5, 13.0, 19.2];

    let lisa = local_moran(
        &y,
        &w,
        &LisaConfig {
            scaling: LocalMoranScaling::PopulationN,
            variance_mode: LocalMoranVarianceMode::Conditional,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: Some(PermutationConfig {
                permutations: 499,
                seed: 19,
                threads: Some(2),
            }),
        },
    )
    .expect("lisa K7");
    for i in 0..n {
        assert_eq!(lisa.variance[i], 0.0, "K7 LISA var[{i}] must be 0");
        assert_eq!(lisa.z_score[i], 0.0, "K7 LISA z[{i}] must be 0");
        assert_eq!(lisa.p_analytical[i], 1.0, "K7 LISA p_anal[{i}] must be 1");
    }
    for &p in lisa.p_permutation_two_sided.as_ref().expect("perm") {
        assert!((p - 1.0).abs() < 1e-15);
    }

    // Getis-Ord G_i (self-exclusive) with 1/6 weights on K_7:
    let gi = getis_ord_g(
        &y,
        &w,
        &GetisOrdConfig {
            star: false,
            permutation: Some(PermutationConfig {
                permutations: 499,
                seed: 19,
                threads: Some(2),
            }),
            ..GetisOrdConfig::default()
        },
    )
    .expect("gi K7");
    for i in 0..n {
        assert_eq!(gi.statistics[i], 0.0, "K7 G_i[{i}] must be 0");
        assert_eq!(gi.p_analytical[i], 1.0, "K7 G_i p_anal[{i}] must be 1");
        assert!(!gi.is_significant[i]);
    }

    // Getis-Ord G_i* with RowNormalizedWithSelf (weights 1/7) on K_7:
    let gi_star = getis_ord_g(
        &y,
        &w,
        &GetisOrdConfig {
            star: true,
            self_weight: SelfWeightPolicy::RowNormalizedWithSelf,
            permutation: Some(PermutationConfig {
                permutations: 499,
                seed: 19,
                threads: Some(2),
            }),
            ..GetisOrdConfig::default()
        },
    )
    .expect("gi* K7");
    for i in 0..n {
        assert_eq!(gi_star.statistics[i], 0.0, "K7 G_i*[{i}] must be 0");
        assert_eq!(
            gi_star.p_analytical[i], 1.0,
            "K7 G_i* p_anal[{i}] must be 1"
        );
        assert!(!gi_star.is_significant[i]);
    }
}

#[test]
fn test_e16_audit_numerical_stability_varstab_general_eig_and_tail_quantiles() {
    // 1. VarianceStabilizing standardization must not overflow on extreme raw edge weights (1e200).
    let edges = vec![
        CooEdge {
            row: 0,
            col: 1,
            weight: 1e200,
        },
        CooEdge {
            row: 1,
            col: 0,
            weight: 1e200,
        },
        CooEdge {
            row: 1,
            col: 2,
            weight: 2e200,
        },
        CooEdge {
            row: 2,
            col: 1,
            weight: 2e200,
        },
        CooEdge {
            row: 2,
            col: 0,
            weight: 1e200,
        },
        CooEdge {
            row: 0,
            col: 2,
            weight: 1e200,
        },
    ];
    let w_vs = SpatialWeights::from_coo(
        3,
        &edges,
        WeightStyle::VarianceStabilizing,
        IslandPolicy::Reject,
    )
    .expect("VarianceStabilizing extreme weights");
    assert!((w_vs.summary().expect("sum").s0 - 3.0).abs() < 1e-12);
    assert!(w_vs.values().iter().all(|v| v.is_finite() && *v > 0.0));

    // 2. general_eigenvalues must handle matrices with subnormal off-diagonal entries cleanly.
    let sub_mat = DenseMatrix::from_vec(
        4,
        4,
        vec![
            1.0, 2.0, 0.0, 0.0, //
            1e-315, 3.0, 1.0, 0.0, //
            0.0, 1e-315, 5.0, 1.0, //
            0.0, 0.0, 1e-315, 7.0,
        ],
    )
    .expect("sub_mat");
    let eigs = spatial_core::linalg::general_eigenvalues(&sub_mat).expect("general eigs");
    assert_eq!(eigs.len(), 4);
    assert!(eigs.iter().all(|e| e.re.is_finite() && e.im.is_finite()));
    let mut re_vals: Vec<f64> = eigs.iter().map(|e| e.re).collect();
    re_vals.sort_by(f64::total_cmp);
    for (&got, &exp) in re_vals.iter().zip([1.0, 3.0, 5.0, 7.0].iter()) {
        assert!((got - exp).abs() < 1e-12, "eig {got} vs {exp}");
    }

    // 3. Extreme tail inverse CDFs must return finite values or clean Err without hanging/Inf/NaN.
    let q_chi = spatial_core::linalg::chi2_inv_cdf(1.0 - 1e-12, 5).expect("chi2 tail");
    assert!(q_chi.is_finite() && q_chi > 40.0);
    let q_t = spatial_core::linalg::student_t_inv_cdf(1.0 - 1e-12, 10.0).expect("t tail");
    assert!(q_t.is_finite() && q_t > 10.0);
    let q_f = spatial_core::linalg::f_inv_cdf(1.0 - 1e-10, 5.0, 20.0).expect("f tail");
    assert!(q_f.is_finite() && q_f > 20.0);
}
