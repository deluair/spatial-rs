//! Integration tests for `weights` and `autocorr` (Moran's I, Geary's C, LISA, Getis-Ord Gi*, OLS residual Moran).

use spatial_core::linalg::DenseMatrix;
use spatial_core::rng::Xoshiro256PlusPlus;
use spatial_core::{
    adjust_p_values, geary_c, getis_ord_g, local_moran, moran_i, moran_i_ols_residuals,
    ContiguityType, DistanceMetric, GetisOrdConfig, GetisOrdPermMode, IslandPolicy, LisaConfig,
    LisaQuadrant, LocalMoranScaling, LocalMoranVarianceMode, MultiplicityAdjustment,
    PermutationConfig, PolygonGeometry, SelfWeightPolicy, SpatialError, SpatialWeights,
    WeightStyle,
};

fn build_tiled_unit_squares(rows: usize, cols: usize) -> Vec<PolygonGeometry> {
    let mut polys = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let x0 = c as f64;
            let y0 = r as f64;
            polys.push(PolygonGeometry {
                rings: vec![vec![
                    [x0, y0],
                    [x0 + 1.0, y0],
                    [x0 + 1.0, y0 + 1.0],
                    [x0, y0 + 1.0],
                ]],
            });
        }
    }
    polys
}

#[test]
fn test_weights_grid_polygon_and_standardizations() {
    // Polygon contiguity on a 3x3 tiled square grid must match grid_contiguity identically for Queen & Rook.
    let polys = build_tiled_unit_squares(3, 3);
    for ct in [ContiguityType::Rook, ContiguityType::Queen] {
        let w_grid = SpatialWeights::grid_contiguity(3, 3, ct, WeightStyle::Row).expect("grid");
        let w_poly = SpatialWeights::polygon_contiguity(
            &polys,
            ct,
            1e-9,
            WeightStyle::Row,
            IslandPolicy::Reject,
        )
        .expect("poly");
        assert_eq!(w_grid.row_ptr(), w_poly.row_ptr());
        assert_eq!(w_grid.col_idx(), w_poly.col_idx());
        for (a, b) in w_grid.values().iter().zip(w_poly.values().iter()) {
            assert!((a - b).abs() < 1e-15);
        }
    }

    // Exact Cliff-Ord invariants on 4x4 Rook binary grid:
    // 4 corners (deg 2), 8 edges (deg 3), 4 interiors (deg 4) => nnz = 8 + 24 + 16 = 48.
    let w_bin = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Rook, WeightStyle::Binary)
        .expect("rook bin");
    let s_bin = w_bin.summary().expect("summary");
    assert_eq!(s_bin.n, 16);
    assert_eq!(s_bin.nnz, 48);
    assert!((s_bin.s0 - 48.0).abs() < 1e-13);
    assert!((s_bin.s1 - 96.0).abs() < 1e-13); // binary symmetric: S1 = 2 * nnz
                                              // S2 = sum (2 * deg_i)^2 = 4*(4*4 + 8*9 + 4*16) = 4*(16 + 72 + 64) = 608
    assert!((s_bin.s2 - 608.0).abs() < 1e-13);
    assert!(s_bin.is_symmetric);
    assert!(!s_bin.is_row_standardized);

    // Row standardization: S0 = 16, every row sums to 1.
    let w_row = w_bin.standardize(WeightStyle::Row).expect("row");
    let s_row = w_row.summary().expect("summary row");
    assert!((s_row.s0 - 16.0).abs() < 1e-13);
    assert!(s_row.is_row_standardized);
    assert!(!s_row.is_symmetric);

    // GlobalSum & VarianceStabilizing both normalize S0 = n.
    let w_glob = w_bin.standardize(WeightStyle::GlobalSum).expect("glob");
    assert!((w_glob.summary().expect("s").s0 - 16.0).abs() < 1e-13);

    let w_var = w_bin
        .standardize(WeightStyle::VarianceStabilizing)
        .expect("var");
    assert!((w_var.summary().expect("s").s0 - 16.0).abs() < 1e-12);

    // DoublyStochastic (Sinkhorn-Knopp): all row sums == 1 and all column sums == 1.
    let w_ds = w_bin
        .standardize(WeightStyle::DoublyStochastic {
            max_iter: 500,
            tol: 1e-12,
        })
        .expect("ds");
    let s_ds = w_ds.summary().expect("ds summary");
    assert!(s_ds.is_row_standardized);
    assert!((s_ds.s0 - 16.0).abs() < 1e-11);
    assert!((s_ds.s2 - 4.0 * 16.0).abs() < 1e-10); // w_{i.} = w_{.i} = 1 => (1+1)^2 * 16 = 64
}

#[test]
fn test_knn_haversine_distance_band_and_islands() {
    // Haversine k-NN on 5 US cities (NYC, Boston, Philly, DC, Chicago).
    let cities = [
        [40.7128, -74.0060], // 0: NYC
        [42.3601, -71.0589], // 1: Boston
        [39.9526, -75.1652], // 2: Philadelphia
        [38.9072, -77.0369], // 3: DC
        [41.8781, -87.6298], // 4: Chicago
    ];
    let w_knn = SpatialWeights::knn(&cities, 2, DistanceMetric::HaversineKm, WeightStyle::Row)
        .expect("knn");
    let (nyc_nbrs, nyc_wts) = w_knn.row(0).expect("nyc");
    assert_eq!(nyc_nbrs, &[1, 2]); // Boston & Philly are NYC's 2 nearest neighbors.
    assert!((nyc_wts[0] - 0.5).abs() < 1e-15);

    // Island detection under distance_band.
    let coords_island = [[0.0, 0.0], [0.5, 0.0], [100.0, 100.0]];
    assert!(matches!(
        SpatialWeights::distance_band(
            &coords_island,
            0.0,
            1.0,
            DistanceMetric::Euclidean,
            WeightStyle::Row,
            IslandPolicy::Reject
        ),
        Err(SpatialError::IslandDetected {
            count: 1,
            first_index: 2
        })
    ));
    let w_zero_row = SpatialWeights::distance_band(
        &coords_island,
        0.0,
        1.0,
        DistanceMetric::Euclidean,
        WeightStyle::Row,
        IslandPolicy::ZeroRow,
    )
    .expect("zero row");
    assert_eq!(w_zero_row.summary().expect("s").island_count, 1);

    // ZeroDistance rejection in inverse_distance.
    assert!(matches!(
        SpatialWeights::inverse_distance(
            &[[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
            5.0,
            1.0,
            DistanceMetric::Euclidean,
            WeightStyle::Row,
            IslandPolicy::Reject
        ),
        Err(SpatialError::ZeroDistance { i: 0, j: 1 })
    ));
}

#[test]
fn test_moran_and_geary_exact_moments_and_parallel_determinism() {
    let w = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Queen, WeightStyle::Row)
        .expect("queen 6x6");
    let n = w.n();

    // Strongly positively autocorrelated smooth spatial field y(r, c) = r + 0.5 * c + noise.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(101);
    let mut y = Vec::with_capacity(n);
    for r in 0..6 {
        for c in 0..6 {
            y.push((r as f64) + 0.5 * (c as f64) + 0.05 * rng.next_standard_normal());
        }
    }

    // Parallel permutation determinism: 1 thread vs 4 threads must match bit-for-bit.
    let p1 = PermutationConfig {
        permutations: 999,
        seed: 2026,
        threads: Some(1),
    };
    let p4 = PermutationConfig {
        permutations: 999,
        seed: 2026,
        threads: Some(4),
    };

    let m1 = moran_i(&y, &w, Some(&p1)).expect("moran 1t");
    let m4 = moran_i(&y, &w, Some(&p4)).expect("moran 4t");
    assert_eq!(m1.statistic.to_bits(), m4.statistic.to_bits());
    assert_eq!(m1.permutation, m4.permutation);
    assert!(
        m1.statistic > 0.6,
        "expected strong positive Moran's I, got {}",
        m1.statistic
    );
    assert!(m1.p_randomization < 1e-6);
    assert!(m1.permutation.expect("perm").p_value_one_sided <= 0.002);

    // Affine invariance: y' = 1e6 + 7.5 * y gives identical Moran's I and Geary's C.
    let y_shifted: Vec<f64> = y.iter().map(|&v| 1e6 + 7.5 * v).collect();
    let m_shift = moran_i(&y_shifted, &w, None).expect("moran shifted");
    assert!((m_shift.statistic - m1.statistic).abs() < 1e-10);
    assert!((m_shift.var_randomization - m1.var_randomization).abs() < 1e-10);

    let g1 = geary_c(&y, &w, Some(&p1)).expect("geary 1t");
    let g4 = geary_c(&y, &w, Some(&p4)).expect("geary 4t");
    assert_eq!(g1.statistic.to_bits(), g4.statistic.to_bits());
    assert_eq!(g1.permutation, g4.permutation);
    assert!(
        g1.statistic < 0.4,
        "expected C < 1 for positive autocorrelation, got {}",
        g1.statistic
    );
    assert!(g1.z_randomization < -4.0);

    let g_shift = geary_c(&y_shifted, &w, None).expect("geary shifted");
    assert!((g_shift.statistic - g1.statistic).abs() < 1e-10);

    // Algebraic Cliff-Ord identity: at Gaussian kurtosis E_N[b2] = 3(n-1)/(n+1), Var_R === Var_N.
    let s = w.summary().expect("s");
    let nf = n as f64;
    let b2_gauss = 3.0 * (nf - 1.0) / (nf + 1.0);
    let s0_sq = s.s0 * s.s0;
    let e_i = -1.0 / (nf - 1.0);
    let var_r_moran_at_gauss = (nf * ((nf * nf - 3.0 * nf + 3.0) * s.s1 - nf * s.s2 + 3.0 * s0_sq)
        - b2_gauss * ((nf * nf - nf) * s.s1 - 2.0 * nf * s.s2 + 6.0 * s0_sq))
        / ((nf - 1.0) * (nf - 2.0) * (nf - 3.0) * s0_sq)
        - e_i * e_i;
    assert!((var_r_moran_at_gauss - m1.var_normality).abs() < 1e-14);

    let var_r_geary_at_gauss = ((nf - 1.0)
        * s.s1
        * (nf * nf - 3.0 * nf + 3.0 - (nf - 1.0) * b2_gauss)
        - 0.25 * (nf - 1.0) * s.s2 * (nf * nf + 3.0 * nf - 6.0 - (nf * nf - nf + 2.0) * b2_gauss)
        + s0_sq * (nf * nf - 3.0 - (nf - 1.0) * (nf - 1.0) * b2_gauss))
        / (nf * (nf - 2.0) * (nf - 3.0) * s0_sq);
    assert!((var_r_geary_at_gauss - g1.var_normality).abs() < 1e-14);

    // Complete equal-weight graph has identically zero Moran variance -> DegenerateVariance.
    let coords_k = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 2.0]];
    let w_complete = SpatialWeights::knn(&coords_k, 4, DistanceMetric::Euclidean, WeightStyle::Row)
        .expect("complete");
    assert!(matches!(
        moran_i(&[1.0, 2.0, 4.0, 8.0, 16.0], &w_complete, None),
        Err(SpatialError::DegenerateVariance { .. })
    ));
}

#[test]
fn test_lisa_exact_conditional_moments_proportionality_and_quadrants() {
    // Exhaustive enumeration test of exact conditional LISA moments on n = 6!
    // (5! = 120 permutations of z_{-i} holding z_i fixed.)
    let w = SpatialWeights::grid_contiguity(2, 3, ContiguityType::Rook, WeightStyle::Row)
        .expect("2x3 rook");
    let y = [1.2, 3.8, -0.5, 4.1, 0.2, 2.7];
    let n = y.len();
    let mean = y.iter().sum::<f64>() / (n as f64);
    let z: Vec<f64> = y.iter().map(|&v| v - mean).collect();
    let m2 = z.iter().map(|v| v * v).sum::<f64>() / (n as f64);

    let cfg_pop = LisaConfig {
        scaling: LocalMoranScaling::PopulationN,
        variance_mode: LocalMoranVarianceMode::Conditional,
        alpha: 0.05,
        adjustment: MultiplicityAdjustment::None,
        permutation: None,
    };
    let res_pop = local_moran(&y, &w, &cfg_pop).expect("lisa pop");

    // Verify exact LISA proportionality: (1 / S0) * sum I_i == Global Moran's I.
    let global = moran_i(&y, &w, None).expect("global moran");
    assert!(
        (res_pop.global_i_check - global.statistic).abs() < 1e-14,
        "LISA global sum {} != global Moran {}",
        res_pop.global_i_check,
        global.statistic
    );

    // Verify SampleNMinus1 scales I_i by (n-1)/n, E[I_i] by (n-1)/n, Var(I_i) by ((n-1)/n)^2.
    let cfg_samp = LisaConfig {
        scaling: LocalMoranScaling::SampleNMinus1,
        ..cfg_pop
    };
    let res_samp = local_moran(&y, &w, &cfg_samp).expect("lisa samp");
    let ratio = ((n - 1) as f64) / (n as f64);
    for i in 0..n {
        assert!((res_samp.local_i[i] - ratio * res_pop.local_i[i]).abs() < 1e-14);
        assert!((res_samp.expected[i] - ratio * res_pop.expected[i]).abs() < 1e-14);
        assert!((res_samp.variance[i] - ratio * ratio * res_pop.variance[i]).abs() < 1e-14);
    }

    // Exhaustive enumeration over all (n-1)! = 120 permutations for each site i.
    fn permute(arr: &mut [usize], start: usize, out: &mut Vec<Vec<usize>>) {
        if start == arr.len() {
            out.push(arr.to_vec());
            return;
        }
        for i in start..arr.len() {
            arr.swap(start, i);
            permute(arr, start + 1, out);
            arr.swap(start, i);
        }
    }

    for i in 0..n {
        let (cols, vals) = w.row(i).expect("row");
        let k_i = cols.len();
        let mut others: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        let mut perms = Vec::new();
        permute(&mut others, 0, &mut perms);
        assert_eq!(perms.len(), 120);

        let mut sim_vals = Vec::with_capacity(120);
        for p in &perms {
            let mut lag = 0.0;
            for r in 0..k_i {
                lag += vals[r] * z[p[r]];
            }
            sim_vals.push((z[i] / m2) * lag);
        }
        let exact_mean = sim_vals.iter().sum::<f64>() / 120.0;
        let exact_var = sim_vals
            .iter()
            .map(|&v| (v - exact_mean).powi(2))
            .sum::<f64>()
            / 120.0;
        assert!(
            (res_pop.expected[i] - exact_mean).abs() < 1e-13,
            "site {i} E[I_i|z_i] mismatch: {} vs {exact_mean}",
            res_pop.expected[i]
        );
        assert!(
            (res_pop.variance[i] - exact_var).abs() < 1e-13,
            "site {i} Var(I_i|z_i) mismatch: {} vs {exact_var}",
            res_pop.variance[i]
        );
    }

    // Parallel determinism + quadrant check on a 6x6 hot/cold grid.
    let w6 = SpatialWeights::grid_contiguity(6, 6, ContiguityType::Queen, WeightStyle::Row)
        .expect("6x6");
    let mut y6 = vec![0.0_f64; 36];
    for r in 0..6 {
        for c in 0..6 {
            y6[r * 6 + c] = if r < 3 { 10.0 } else { -10.0 };
        }
    }
    let l1 = local_moran(
        &y6,
        &w6,
        &LisaConfig {
            permutation: Some(PermutationConfig {
                permutations: 499,
                seed: 7,
                threads: Some(1),
            }),
            ..LisaConfig::default()
        },
    )
    .expect("l1");
    let l4 = local_moran(
        &y6,
        &w6,
        &LisaConfig {
            permutation: Some(PermutationConfig {
                permutations: 499,
                seed: 7,
                threads: Some(4),
            }),
            ..LisaConfig::default()
        },
    )
    .expect("l4");
    assert_eq!(l1.p_permutation_two_sided, l4.p_permutation_two_sided);
    // Interior cells (1,1)=index 7 and (4,4)=index 28 have 8 neighbors all of matching sign.
    assert_eq!(l1.quadrants[7], LisaQuadrant::HighHigh);
    assert_eq!(l1.quadrants[28], LisaQuadrant::LowLow);
}

#[test]
fn test_getis_ord_gi_and_gi_star_invariances_and_multiplicity() {
    let w_bin = SpatialWeights::grid_contiguity(5, 5, ContiguityType::Queen, WeightStyle::Binary)
        .expect("5x5 bin");
    let w_row = w_bin.standardize(WeightStyle::Row).expect("5x5 row");
    let mut y = vec![0.0_f64; 25];
    for r in 0..5 {
        for c in 0..5 {
            y[r * 5 + c] = if r <= 1 && c <= 1 {
                10.0
            } else if r >= 3 && c >= 3 {
                -10.0
            } else {
                0.2 * (r as f64) - 0.1 * (c as f64)
            };
        }
    }

    // Shift invariance: adding 1e7 must leave G_i* unchanged to 1e-10.
    let y_shifted: Vec<f64> = y.iter().map(|&v| v + 1e7).collect();
    let cfg_star = GetisOrdConfig {
        star: true,
        self_weight: SelfWeightPolicy::BinarySelfInclude,
        perm_mode: GetisOrdPermMode::ConditionalFixSelf,
        alpha: 0.05,
        adjustment: MultiplicityAdjustment::BenjaminiHochberg,
        permutation: Some(PermutationConfig {
            permutations: 499,
            seed: 55,
            threads: Some(2),
        }),
    };
    let g_base = getis_ord_g(&y, &w_row, &cfg_star).expect("gi* base");
    let g_shift = getis_ord_g(&y_shifted, &w_row, &cfg_star).expect("gi* shift");
    for i in 0..25 {
        assert!((g_base.statistics[i] - g_shift.statistics[i]).abs() < 1e-9);
    }

    // Row-scale invariance: BinarySelfInclude on W_bin == RowNormalizedWithSelf on W_row (both equal weights on N(i) U {i}).
    let cfg_norm = GetisOrdConfig {
        self_weight: SelfWeightPolicy::RowNormalizedWithSelf,
        permutation: None,
        ..cfg_star
    };
    let g_norm = getis_ord_g(&y, &w_row, &cfg_norm).expect("gi* norm");
    for i in 0..25 {
        assert!(
            (g_base.statistics[i] - g_norm.statistics[i]).abs() < 1e-13,
            "row-scale invariance failed at {i}"
        );
    }
    assert!(g_base.statistics[0] > 2.0, "top-left hotspot expected");
    assert!(
        g_base.statistics[24] < -2.0,
        "bottom-right coldspot expected"
    );

    // Self-exclusive G_i brute-force verification against Ord & Getis (1995) eq. 2.
    let cfg_no_star = GetisOrdConfig {
        star: false,
        permutation: None,
        adjustment: MultiplicityAdjustment::None,
        ..cfg_star
    };
    let g_excl = getis_ord_g(&y, &w_row, &cfg_no_star).expect("gi");
    let n = y.len();
    for i in 0..n {
        let (cols, vals) = w_row.row(i).expect("row");
        let y_bar_i: f64 = (0..n).filter(|&j| j != i).map(|j| y[j]).sum::<f64>() / ((n - 1) as f64);
        let s_i = ((0..n)
            .filter(|&j| j != i)
            .map(|j| (y[j] - y_bar_i).powi(2))
            .sum::<f64>()
            / ((n - 1) as f64))
            .sqrt();
        let w_sum: f64 = vals.iter().sum();
        let s1_i: f64 = vals.iter().map(|v| v * v).sum();
        let num: f64 = cols
            .iter()
            .zip(vals.iter())
            .map(|(&j, &w_ij)| w_ij * (y[j] - y_bar_i))
            .sum();
        let expected_gi =
            num / (s_i * (((n - 1) as f64 * s1_i - w_sum * w_sum) / ((n - 2) as f64)).sqrt());
        assert!(
            (g_excl.statistics[i] - expected_gi).abs() < 1e-12,
            "G_i mismatch at {i}: {} vs {expected_gi}",
            g_excl.statistics[i]
        );
    }

    // Multiplicity adjustment monotonicity checks.
    let raw = [0.001, 0.02, 0.04, 0.5];
    let bonf = adjust_p_values(&raw, None, MultiplicityAdjustment::Bonferroni).expect("bonf");
    assert!((bonf[0] - 0.004).abs() < 1e-15);
    assert!((bonf[3] - 1.0).abs() < 1e-15);
    let bh = adjust_p_values(&raw, None, MultiplicityAdjustment::BenjaminiHochberg).expect("bh");
    assert!((bh[0] - 0.004).abs() < 1e-15);
    assert!((bh[1] - 0.04).abs() < 1e-15);
    assert!((bh[2] - (0.04 * 4.0 / 3.0)).abs() < 1e-15);
    let ans = adjust_p_values(
        &raw,
        Some(&[4, 4, 3, 2]),
        MultiplicityAdjustment::AnselinLocal,
    )
    .expect("ans");
    assert!((ans[0] - 0.005).abs() < 1e-15);
}

#[test]
fn test_ols_residual_moran_matches_exact_dense_projection_traces() {
    // Verify moran_i_ols_residuals against brute-force dense M = I - X (X^T X)^{-1} X^T, V = 0.5*(W + W^T).
    let w = SpatialWeights::grid_contiguity(4, 4, ContiguityType::Queen, WeightStyle::Row)
        .expect("4x4 queen");
    let n = w.n();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(31415);
    let mut x_data = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_data.push(1.0);
        x_data.push(x1);
        x_data.push(x2);
        y.push(1.0 + 2.0 * x1 - 0.5 * x2 + rng.next_standard_normal());
    }
    let x = DenseMatrix::from_vec(n, 3, x_data).expect("X");
    let res = moran_i_ols_residuals(&y, &x, &w).expect("lm.morantest");

    // Dense reference M and V.
    let xtx_inv = spatial_core::linalg::QrDecomposition::compute(&x)
        .expect("qr")
        .xtx_inverse()
        .expect("inv");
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
    let wd = w.to_dense().expect("wd");
    let wt = wd.transpose().expect("wt");
    let mut v_mat = DenseMatrix::zeros(n, n).expect("v");
    for i in 0..n {
        for j in 0..n {
            v_mat
                .set(
                    i,
                    j,
                    0.5 * (wd.get(i, j).expect("g") + wt.get(i, j).expect("g")),
                )
                .expect("s");
        }
    }
    let mv = m_mat.matmul(&v_mat).expect("mv");
    let mv2 = mv.matmul(&mv).expect("mv2");
    let mut tr_mv = 0.0;
    let mut tr_mv2 = 0.0;
    for i in 0..n {
        tr_mv += mv.get(i, i).expect("g");
        tr_mv2 += mv2.get(i, i).expect("g");
    }
    let s0 = w.summary().expect("s").s0;
    let df = (n - 3) as f64;
    let scale = (n as f64) / s0;
    let exp_ref = scale * (tr_mv / df);
    let var_ref = scale * scale * (2.0 * (df * tr_mv2 - tr_mv * tr_mv)) / (df * df * (df + 2.0));

    assert!(
        (res.expected - exp_ref).abs() < 1e-13,
        "OLS residual Moran expected mismatch: {} vs {exp_ref}",
        res.expected
    );
    assert!(
        (res.variance - var_ref).abs() < 1e-13,
        "OLS residual Moran variance mismatch: {} vs {var_ref}",
        res.variance
    );
}
