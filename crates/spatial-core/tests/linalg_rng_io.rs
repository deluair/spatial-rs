//! Integration tests for `linalg`, `rng`, `io`, and `optimize`.

use std::f64::consts::PI;

use spatial_core::io::{
    parse_csv_str, read_coo_csv, read_csv, read_gal, read_gwt, write_coo_csv, write_csv, CooEdge,
    CsvStreamReader, CsvTable, JsonValue,
};
use spatial_core::linalg::{
    chi2_cdf, chi2_inv_cdf, chi2_survival_p, erfc_approx, f_cdf, f_inv_cdf, f_survival_p,
    general_eigenvalues, kahan_dot, kahan_sum, ln_beta, ln_gamma, minimum_degree_ordering,
    normal_cdf, normal_inv_cdf, normal_two_sided_p, regularized_incomplete_beta,
    reverse_cuthill_mckee, student_t_cdf, student_t_inv_cdf, student_t_two_sided_p,
    CholeskyDecomposition, DenseLu, DenseMatrix, QrDecomposition, SparseLuFactors, SymmetricEigen,
    WelfordStats,
};
use spatial_core::optimize::{
    brent_minimize, brent_minimize_with_coarse_scan, central_diff_hessian, BrentConfig,
};
use spatial_core::rng::{derive_task_rng, Xoshiro256PlusPlus, Xoshiro256StarStar};
use spatial_core::{
    ContiguityType, DistanceMetric, IslandPolicy, SpatialError, SpatialWeights, WeightStyle,
};

#[test]
fn test_qr_cholesky_dense_lu_exactness() {
    // Overdetermined well-conditioned design matrix X (6 x 3).
    let x = DenseMatrix::from_vec(
        6,
        3,
        vec![
            1.0, 0.5, -1.2, //
            1.0, 1.5, 0.3, //
            1.0, 2.0, 1.1, //
            1.0, 3.2, -0.4, //
            1.0, 4.1, 2.0, //
            1.0, 5.0, -0.8,
        ],
    )
    .expect("valid X");
    let true_beta = [2.5, -1.3, 0.75];
    let y = x.matvec(&true_beta).expect("matvec");

    let qr = QrDecomposition::compute(&x).expect("qr");
    let est = qr.solve_least_squares(&y).expect("ls");
    for (a, b) in est.iter().zip(true_beta.iter()) {
        assert!((a - b).abs() < 1e-13, "QR beta mismatch: {a} vs {b}");
    }

    // Verify (X^T X)^{-1} via QR matches Cholesky inverse and DenseLu inverse.
    let gram = x.gram().expect("gram");
    let inv_qr = qr.xtx_inverse().expect("xtx_inv");
    let chol = CholeskyDecomposition::compute(&gram).expect("chol");
    let inv_chol = chol.inverse().expect("chol inv");
    let lu = DenseLu::compute(&gram).expect("lu");
    let inv_lu = lu.inverse().expect("lu inv");

    for i in 0..3 {
        for j in 0..3 {
            let a = inv_qr.get(i, j).expect("get");
            let b = inv_chol.get(i, j).expect("get");
            let c = inv_lu.get(i, j).expect("get");
            assert!(
                (a - b).abs() < 1e-12,
                "QR vs Chol inv mismatch at ({i},{j})"
            );
            assert!((a - c).abs() < 1e-12, "QR vs LU inv mismatch at ({i},{j})");
        }
    }

    // Verify Cholesky solve and DenseLu solve on Gram * beta = X^T y.
    let xty = x.matvec_transpose(&y).expect("xty");
    let sol_chol = chol.solve(&xty).expect("chol solve");
    let sol_lu = lu.solve(&xty).expect("lu solve");
    for i in 0..3 {
        assert!((sol_chol[i] - true_beta[i]).abs() < 1e-12);
        assert!((sol_lu[i] - true_beta[i]).abs() < 1e-12);
    }

    // Rank-deficient matrix must return RankDeficientDesign.
    let bad = DenseMatrix::from_vec(
        4,
        3,
        vec![
            1.0, 2.0, 4.0, //
            1.0, 3.0, 6.0, //
            1.0, 4.0, 8.0, //
            1.0, 5.0, 10.0,
        ],
    )
    .expect("bad X");
    assert!(matches!(
        QrDecomposition::compute(&bad),
        Err(SpatialError::RankDeficientDesign { .. })
    ));

    // Non-PD matrix must fail Cholesky.
    let indefinite = DenseMatrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0]).expect("mat");
    assert!(matches!(
        CholeskyDecomposition::compute(&indefinite),
        Err(SpatialError::NotPositiveDefinite { .. })
    ));
}

#[test]
fn test_symmetric_and_general_eigenvalues() {
    // 1. Symmetric path graph adjacency matrix of size n=10 has exact eigenvalues 2*cos(k*pi/(n+1)).
    let n = 10;
    let mut a = DenseMatrix::zeros(n, n).expect("zeros");
    for i in 0..(n - 1) {
        a.set(i, i + 1, 1.0).expect("set");
        a.set(i + 1, i, 1.0).expect("set");
    }
    let eig = SymmetricEigen::eigenvalues_only(&a).expect("sym eig");
    let mut expected: Vec<f64> = (1..=n)
        .map(|k| 2.0 * (PI * (k as f64) / ((n + 1) as f64)).cos())
        .collect();
    expected.sort_by(f64::total_cmp);
    for (got, exp) in eig.eigenvalues.iter().zip(expected.iter()) {
        assert!(
            (got - exp).abs() < 1e-12,
            "symmetric eigenvalue mismatch: got {got}, expected {exp}"
        );
    }

    // 2. Asymmetric k-NN weights matrix (n=25, k=4): verify trace == 0 and det(I - rho W) == prod(1 - rho * mu_i).
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
    let coords: Vec<[f64; 2]> = (0..25)
        .map(|_| [rng.next_f64() * 10.0, rng.next_f64() * 10.0])
        .collect();
    let w =
        SpatialWeights::knn(&coords, 4, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");
    let dense_w = w.to_dense().expect("dense_w");
    let eigs = general_eigenvalues(&dense_w).expect("general eigs");
    assert_eq!(eigs.len(), 25);

    let sum_re: f64 = eigs.iter().map(|e| e.re).sum();
    let sum_im: f64 = eigs.iter().map(|e| e.im).sum();
    assert!(sum_re.abs() < 1e-11, "trace(W) should be 0, got {sum_re}");
    assert!(
        sum_im.abs() < 1e-11,
        "sum Im(eig) should be 0, got {sum_im}"
    );

    // Compare ln det(I - rho * W) via eigenvalues against DenseLu.
    let rho = 0.65;
    let mut log_det_eig = 0.0_f64;
    for ev in &eigs {
        let re = 1.0 - rho * ev.re;
        let im = -rho * ev.im;
        log_det_eig += 0.5 * (re * re + im * im).ln();
    }

    let mut a_data = vec![0.0_f64; 25 * 25];
    for i in 0..25 {
        for j in 0..25 {
            a_data[i * 25 + j] =
                (if i == j { 1.0 } else { 0.0 }) - rho * dense_w.get(i, j).expect("g");
        }
    }
    let a_mat = DenseMatrix::from_vec(25, 25, a_data).expect("a_mat");
    let lu = DenseLu::compute(&a_mat).expect("dense lu");
    let mut log_det_lu = 0.0_f64;
    for i in 0..25 {
        log_det_lu += lu.lu.get(i, i).expect("u_ii").abs().ln();
    }
    assert!(
        (log_det_eig - log_det_lu).abs() < 1e-11,
        "eigenvalue logdet {log_det_eig} vs DenseLu {log_det_lu}"
    );
}

#[test]
fn test_sparse_lu_solve_and_transpose_solve_all_orderings() {
    // Asymmetric k-NN graph (n = 40, k = 5) with RCM, MinimumDegree, and Natural orderings.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
    let coords: Vec<[f64; 2]> = (0..40)
        .map(|_| [rng.next_f64() * 20.0, rng.next_f64() * 20.0])
        .collect();
    let w =
        SpatialWeights::knn(&coords, 5, DistanceMetric::Euclidean, WeightStyle::Row).expect("knn");
    let n = w.n();
    let rho = 0.72;

    // Dense reference A = I - rho * W.
    let dense_w = w.to_dense().expect("dense");
    let mut a_data = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a_data[i * n + j] =
                (if i == j { 1.0 } else { 0.0 }) - rho * dense_w.get(i, j).expect("g");
        }
    }
    let a_dense = DenseMatrix::from_vec(n, n, a_data).expect("a_dense");
    let dense_lu = DenseLu::compute(&a_dense).expect("dense_lu");
    let mut ref_log_det = 0.0;
    for i in 0..n {
        ref_log_det += dense_lu.lu.get(i, i).expect("diag").abs().ln();
    }

    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();

    // Build undirected adjacency pattern for RCM & MinimumDegree.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let (cols, _) = w.row(i).expect("row");
        for &j in cols {
            adj[i].push(j);
            adj[j].push(i);
        }
    }
    let mut adj_ptr = vec![0usize];
    let mut adj_idx = Vec::new();
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
        adj_idx.extend_from_slice(row);
        adj_ptr.push(adj_idx.len());
    }

    let orderings = vec![
        (0..n).collect::<Vec<_>>(),
        reverse_cuthill_mckee(n, &adj_ptr, &adj_idx).expect("rcm"),
        minimum_degree_ordering(n, &adj_ptr, &adj_idx).expect("md"),
    ];

    for perm in orderings {
        // Build permuted CSC of Q (I - rho W) Q^T.
        let mut inv_p = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_p[old_i] = new_i;
        }
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for old_i in 0..n {
            let new_i = inv_p[old_i];
            cols[new_i].push((new_i, 1.0));
            let (row_cols, row_vals) = w.row(old_i).expect("row");
            for (&old_j, &v) in row_cols.iter().zip(row_vals.iter()) {
                cols[inv_p[old_j]].push((new_i, -rho * v));
            }
        }
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        for col in &mut cols {
            col.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in col.iter() {
                row_idx.push(r);
                values.push(v);
            }
            col_ptr.push(row_idx.len());
        }
        let a_csc = spatial_core::linalg::CscMatrix {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        };

        let factors = SparseLuFactors::factorize(&a_csc, perm, 0.1).expect("sparse lu");
        let ld = factors.log_det_positive(rho).expect("log_det");
        assert!(
            (ld - ref_log_det).abs() < 1e-12,
            "sparse LU logdet {ld} vs dense {ref_log_det}"
        );

        let x = factors.solve(&b).expect("solve");
        let ax = a_dense.matvec(&x).expect("matvec");
        let max_res = ax
            .iter()
            .zip(b.iter())
            .map(|(&a, &bi)| (a - bi).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_res < 1e-12, "forward residual {max_res}");

        let xt = factors.solve_transpose(&b).expect("solve_transpose");
        let at_xt = a_dense.matvec_transpose(&xt).expect("matvec_t");
        let max_res_t = at_xt
            .iter()
            .zip(b.iter())
            .map(|(&a, &bi)| (a - bi).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_res_t < 1e-12, "transpose residual {max_res_t}");
    }
}

#[test]
fn test_probability_distributions_and_special_functions() {
    // Gamma / Beta identities.
    assert!((ln_gamma(1.0)).abs() < 1e-14);
    assert!((ln_gamma(5.0) - (24.0_f64).ln()).abs() < 1e-13);
    assert!((ln_gamma(0.5) - 0.5 * PI.ln()).abs() < 1e-13);
    assert!((ln_beta(2.0, 3.0) - (1.0_f64 / 12.0).ln()).abs() < 1e-13);
    assert!((regularized_incomplete_beta(0.5, 2.0, 2.0) - 0.5).abs() < 1e-14);

    // erfc & Normal CDF / inv CDF round-trip to 1e-13.
    assert!((erfc_approx(0.0) - 1.0).abs() < 1e-15);
    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
    assert!((normal_two_sided_p(1.959_963_984_540_054).expect("p") - 0.05).abs() < 1e-12);
    for &p in &[1e-6, 0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1.0 - 1e-6] {
        let z = normal_inv_cdf(p).expect("inv_cdf");
        let p_back = normal_cdf(z);
        assert!(
            (p_back - p).abs() < 1e-13,
            "Normal round-trip failed for p={p}"
        );
    }

    // Chi-squared CDF / survival / inv CDF exact identities.
    // For df=2, P(X >= x) = exp(-x/2).
    for &x in &[0.5, 2.0, 5.991464547107979, 10.0] {
        let s = chi2_survival_p(x, 2).expect("chi2");
        assert!((s - (-0.5 * x).exp()).abs() < 1e-13);
        let c = chi2_cdf(x, 2).expect("chi2 cdf");
        assert!((c + s - 1.0).abs() < 1e-14);
    }
    for &df in &[1usize, 2, 5, 20] {
        for &p in &[0.05, 0.5, 0.95, 0.99] {
            let q = chi2_inv_cdf(p, df).expect("chi2 inv");
            let p_back = chi2_cdf(q, df).expect("chi2 cdf");
            assert!(
                (p_back - p).abs() < 1e-12,
                "chi2 round-trip df={df} p={p}: {p_back}"
            );
        }
    }

    // Student-t CDF / inv CDF (Cauchy df=1 exact formula + df=10 round-trip).
    assert!((student_t_cdf(1.0, 1.0).expect("t") - 0.75).abs() < 1e-13);
    assert!((student_t_two_sided_p(1.0, 1.0).expect("t2") - 0.5).abs() < 1e-13);
    for &df in &[1.0, 3.0, 10.0, 100.0] {
        for &p in &[0.025, 0.1, 0.5, 0.9, 0.975] {
            let t = student_t_inv_cdf(p, df).expect("t inv");
            let p_back = student_t_cdf(t, df).expect("t cdf");
            assert!(
                (p_back - p).abs() < 1e-12,
                "t round-trip df={df} p={p}: {p_back}"
            );
        }
    }

    // F distribution CDF / survival / inv CDF.
    for &(df1, df2) in &[(1.0, 10.0), (5.0, 20.0), (12.0, 40.0)] {
        for &p in &[0.05, 0.5, 0.95] {
            let fv = f_inv_cdf(p, df1, df2).expect("f inv");
            let p_back = f_cdf(fv, df1, df2).expect("f cdf");
            let surv = f_survival_p(fv, df1, df2).expect("f surv");
            assert!((p_back - p).abs() < 1e-12);
            assert!((p_back + surv - 1.0).abs() < 1e-13);
        }
    }
}

#[test]
fn test_kahan_welford_and_rng_samplers() {
    // Kahan summation resists cancellation.
    let mut vals = vec![1e16_f64, 1.0, -1e16_f64, 2.0];
    assert!((kahan_sum(&vals) - 3.0).abs() < 1e-12);
    vals.push(0.5);
    assert!((kahan_dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]) - 32.0).abs() < 1e-14);

    // Welford variance invariance under large shift.
    let mut wf = WelfordStats::new();
    for x in [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0] {
        wf.push(x);
    }
    assert!((wf.mean() - (1e9 + 2.5)).abs() < 1e-7);
    assert!((wf.variance_population().expect("vp") - 1.25).abs() < 1e-12);
    assert!((wf.variance_sample().expect("vs") - (5.0 / 3.0)).abs() < 1e-12);

    // Deterministic Xoshiro256** and Xoshiro256++ samplers.
    let mut rng_ss = Xoshiro256StarStar::seed_from_u64(42);
    let mut rng_ss2 = Xoshiro256StarStar::seed_from_u64(42);
    for _ in 0..100 {
        assert_eq!(rng_ss.next_u64(), rng_ss2.next_u64());
    }

    // Moment sanity checks over 20,000 draws.
    let mut wf_norm = WelfordStats::new();
    let mut wf_gamma_small = WelfordStats::new();
    let mut wf_gamma_large = WelfordStats::new();
    let mut wf_beta = WelfordStats::new();
    for _ in 0..20_000 {
        let (b1, b2) = rng_ss.next_box_muller_pair();
        wf_norm.push(b1);
        wf_norm.push(b2);
        wf_gamma_small.push(rng_ss.next_gamma(0.5, 2.0).expect("gamma<1")); // mean 1.0, var 2.0
        wf_gamma_large.push(rng_ss.next_gamma(3.0, 2.0).expect("gamma>=1")); // mean 6.0, var 12.0
        wf_beta.push(rng_ss.next_beta(2.0, 5.0).expect("beta")); // mean 2/7
    }
    assert!(wf_norm.mean().abs() < 0.03);
    assert!((wf_norm.variance_sample().expect("v") - 1.0).abs() < 0.05);
    assert!((wf_gamma_small.mean() - 1.0).abs() < 0.06);
    assert!((wf_gamma_large.mean() - 6.0).abs() < 0.12);
    assert!((wf_beta.mean() - (2.0 / 7.0)).abs() < 0.01);

    let dir = rng_ss.next_dirichlet(&[1.0, 2.0, 3.0]).expect("dirichlet");
    assert_eq!(dir.len(), 3);
    assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(dir.iter().all(|&v| v > 0.0 && v < 1.0));

    // Partial Fisher-Yates without replacement (both small k <= 32 and large k > 32).
    let mut rng_pp = derive_task_rng(99, 7);
    let mut sampled = Vec::new();
    for &k in &[6usize, 40usize] {
        rng_pp
            .sample_indices_excluding(60, k, 13, &mut sampled)
            .expect("sample excl");
        assert_eq!(sampled.len(), k);
        assert!(!sampled.contains(&13));
        let mut sorted = sampled.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), k, "sampled indices must be strictly distinct");
    }
}

#[test]
fn test_brent_and_central_diff_hessian() {
    let cfg = BrentConfig::default();
    // Minimize f(x) = (x - 0.314159265)^2 on [-2, 2] (reaches full tol < 1e-10).
    let res0 =
        brent_minimize(|x| Ok((x - 0.314_159_265).powi(2)), -2.0, 2.0, &cfg).expect("brent zero");
    assert!(res0.converged);
    assert!(
        (res0.x_min - 0.314_159_265).abs() < 1e-10,
        "x_min = {}, err = {}",
        res0.x_min,
        (res0.x_min - 0.314_159_265).abs()
    );
    assert!(res0.f_min < 1e-20);

    // Nonzero minimum f(x) = (x - 0.314159265)^2 + 1.0 hits the IEEE-754 sqrt(eps) ~ 1.5e-8 floor.
    let res =
        brent_minimize(|x| Ok((x - 0.314_159_265).powi(2) + 1.0), -2.0, 2.0, &cfg).expect("brent");
    assert!(res.converged);
    assert!(
        (res.x_min - 0.314_159_265).abs() < 5e-8,
        "x_min = {}, err = {}",
        res.x_min,
        (res.x_min - 0.314_159_265).abs()
    );
    assert!((res.f_min - 1.0).abs() < 1e-14);

    // Multimodal objective: coarse scan finds global minimum at x = 0.7 rather than local at -0.7.
    let res_multi =
        brent_minimize_with_coarse_scan(|x| Ok((x * x - 0.49).powi(2) - 0.2 * x), -1.5, 1.5, &cfg)
            .expect("coarse brent");
    assert!(
        res_multi.x_min > 0.5,
        "should find positive global min, got {}",
        res_multi.x_min
    );

    // Exact Hessian of f(a, b, c) = 3 a^2 + 2 a b + 5 b^2 + 0.5 c^2 - 4 b c.
    // H = [[6, 2, 0], [2, 10, -4], [0, -4, 1]]
    let hess = central_diff_hessian(
        |th| {
            let (a, b, c) = (th[0], th[1], th[2]);
            Ok(3.0 * a * a + 2.0 * a * b + 5.0 * b * b + 0.5 * c * c - 4.0 * b * c)
        },
        &[1.2, -0.4, 1e-6],
    )
    .expect("hess");
    let expected = [[6.0, 2.0, 0.0], [2.0, 10.0, -4.0], [0.0, -4.0, 1.0]];
    for (i, exp_row) in expected.iter().enumerate() {
        for (j, &exp_val) in exp_row.iter().enumerate() {
            let err = (hess.get(i, j).expect("h") - exp_val).abs();
            assert!(err < 1e-6, "Hessian({i},{j}) err = {err}");
        }
    }
}

#[test]
fn test_csv_streaming_weights_io_and_json() {
    let raw_csv = "\u{feff}id,label,val,cnt\n1,\"alpha, \"\"quoted\"\"\",1.5,10\n2,\"multi\nline\",-2.25,20\n";
    let tbl = parse_csv_str(raw_csv).expect("parse csv");
    assert_eq!(tbl.nrows(), 2);
    assert_eq!(tbl.ncols(), 4);
    assert_eq!(
        tbl.extract_string_column("label").expect("str"),
        vec!["alpha, \"quoted\"", "multi\nline"]
    );
    assert_eq!(
        tbl.extract_f64_column("val").expect("f64"),
        vec![1.5, -2.25]
    );
    assert_eq!(tbl.extract_i64_column("cnt").expect("i64"), vec![10, 20]);

    let (design, names) = tbl
        .extract_design_matrix(&["val", "cnt"], true)
        .expect("design");
    assert_eq!(names, vec!["intercept", "val", "cnt"]);
    assert_eq!(design.nrows(), 2);
    assert_eq!(design.ncols(), 3);
    assert_eq!(design.get(0, 0).expect("g"), 1.0);
    assert_eq!(design.get(1, 1).expect("g"), -2.25);

    // Round-trip CSV, COO, GAL, GWT via temp directory.
    let tmp = std::env::temp_dir().join(format!("spatial_rs_io_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let csv_path = tmp.join("test.csv");
    write_csv(&csv_path, &tbl).expect("write_csv");
    let tbl_back = read_csv(&csv_path).expect("read_csv");
    assert_eq!(tbl, tbl_back);

    let stream = CsvStreamReader::from_path(&csv_path).expect("stream");
    assert_eq!(stream.headers(), &["id", "label", "val", "cnt"]);
    let streamed_rows: Vec<Vec<String>> = stream.map(|r| r.expect("row")).collect();
    assert_eq!(streamed_rows, tbl.rows);

    let w_grid = SpatialWeights::grid_contiguity(3, 3, ContiguityType::Rook, WeightStyle::Row)
        .expect("grid");
    let coo_path = tmp.join("w.coo.csv");
    write_coo_csv(&coo_path, &w_grid.to_coo_edges()).expect("write_coo");
    let (n_coo, edges_coo) = read_coo_csv(&coo_path).expect("read_coo");
    assert_eq!(n_coo, 9);
    let w_from_coo =
        SpatialWeights::from_coo(n_coo, &edges_coo, WeightStyle::Row, IslandPolicy::Reject)
            .expect("from_coo");
    assert_eq!(w_from_coo.nnz(), w_grid.nnz());

    // GAL and GWT parsing.
    let gal_path = tmp.join("mini.gal");
    std::fs::write(&gal_path, "0 3\nA 1\nB\nB 2\nA C\nC 1\nB\n").expect("write gal");
    let (n_gal, edges_gal) = read_gal(&gal_path).expect("read_gal");
    assert_eq!(n_gal, 3);
    assert_eq!(edges_gal.len(), 4);

    let gwt_path = tmp.join("mini.gwt");
    std::fs::write(&gwt_path, "0 3\n1 2 0.5\n2 1 0.5\n2 3 0.5\n3 2 0.5\n").expect("write gwt");
    let (n_gwt, edges_gwt) = read_gwt(&gwt_path).expect("read_gwt");
    assert_eq!(n_gwt, 3);
    assert_eq!(
        edges_gwt,
        vec![
            CooEdge {
                row: 0,
                col: 1,
                weight: 0.5
            },
            CooEdge {
                row: 1,
                col: 0,
                weight: 0.5
            },
            CooEdge {
                row: 1,
                col: 2,
                weight: 0.5
            },
            CooEdge {
                row: 2,
                col: 1,
                weight: 0.5
            },
        ]
    );

    let _ = std::fs::remove_dir_all(&tmp);

    // JSON serialization.
    let jv = JsonValue::Object(vec![
        (
            "msg".to_string(),
            JsonValue::String("a\"b\\c\n".to_string()),
        ),
        ("nan".to_string(), JsonValue::Number(f64::NAN)),
        ("neg_zero".to_string(), JsonValue::Number(-0.0)),
        ("tiny".to_string(), JsonValue::Number(1.25e-50)),
        (
            "arr".to_string(),
            JsonValue::Array(vec![
                JsonValue::Bool(true),
                JsonValue::Number(42.0),
                JsonValue::Null,
            ]),
        ),
    ]);
    assert_eq!(
        jv.to_json_string(),
        r#"{"msg":"a\"b\\c\n","nan":null,"neg_zero":0,"tiny":1.25e-50,"arr":[true,42,null]}"#
    );
    assert!(jv.to_json_pretty().contains('\n'));
    let _ = CsvTable {
        headers: vec![],
        rows: vec![],
    };
}
