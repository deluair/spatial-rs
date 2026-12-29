//! Global and local spatial autocorrelation statistics with parallel permutation inference.
//!
//! Implements Global Moran's `I`, Global Geary's `C`, Local Moran's `I_i` (LISA),
//! and Local Getis-Ord `G_i` / `G_i*` with deterministic `std::thread::scope` 9,999-permutation testing.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{SpatialError, SpatialResult};
use crate::linalg::{
    kahan_dot, kahan_sum, normal_two_sided_p, DenseMatrix, NeumaierAccumulator, QrDecomposition,
    WelfordStats,
};
use crate::rng::{derive_task_rng, BoundedSamplerTable};
use crate::weights::SpatialWeights;

/// Configuration for deterministic parallel Monte Carlo permutation inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PermutationConfig {
    /// Number of random permutations `M` (default `9_999`, giving minimum p-value `1e-4`).
    pub permutations: usize,
    /// Master 64-bit deterministic seed.
    pub seed: u64,
    /// Optional worker thread override (`None` uses `std::thread::available_parallelism`).
    pub threads: Option<usize>,
}

impl Default for PermutationConfig {
    fn default() -> Self {
        Self {
            permutations: 9_999,
            seed: 42,
            threads: None,
        }
    }
}

/// Summary statistics from global permutation inference (Phipson & Smyth 2010 pseudo-p-values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PermutationSummary {
    /// Number of permutations executed (`M`).
    pub permutations: usize,
    /// Empirical permutation mean.
    pub mean: f64,
    /// Empirical permutation sample standard deviation (divisor `M - 1`).
    pub std_dev: f64,
    /// Standardized permutation z-score `(observed - mean) / std_dev`.
    pub z_score: f64,
    /// Directional one-sided pseudo-p-value `(min(count_ge, count_le) + 1) / (M + 1)`.
    pub p_value_one_sided: f64,
    /// Two-sided pseudo-p-value `min(1.0, 2.0 * p_value_one_sided)`.
    pub p_value_two_sided: f64,
    /// Count of simulated statistics greater than or equal to observed.
    pub count_ge: usize,
    /// Count of simulated statistics less than or equal to observed.
    pub count_le: usize,
}

/// Global Moran's `I` statistic with analytical normality/randomization and optional permutation inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoranResult {
    /// Observed Moran's `I` statistic.
    pub statistic: f64,
    /// Exact analytical expectation `-1 / (n - 1)`.
    pub expected: f64,
    /// Analytical variance under the normality assumption (Cliff & Ord 1981).
    pub var_normality: f64,
    /// Analytical variance under the randomization assumption (Cliff & Ord 1981).
    pub var_randomization: f64,
    /// Standardized z-score under normality.
    pub z_normality: f64,
    /// Standardized z-score under randomization.
    pub z_randomization: f64,
    /// Two-sided normal p-value under normality.
    pub p_normality: f64,
    /// Two-sided normal p-value under randomization.
    pub p_randomization: f64,
    /// Sample kurtosis `b2 = m4 / m2^2` used in the randomization variance.
    pub kurtosis_b2: f64,
    /// Optional parallel permutation inference summary.
    pub permutation: Option<PermutationSummary>,
}

/// Global Geary's `C` statistic with analytical normality/randomization and optional permutation inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearyResult {
    /// Observed Geary's `C` statistic (`C < 1` indicates positive autocorrelation).
    pub statistic: f64,
    /// Exact analytical expectation (`1.0`).
    pub expected: f64,
    /// Analytical variance under the normality assumption (Cliff & Ord 1981).
    pub var_normality: f64,
    /// Analytical variance under the randomization assumption (Cliff & Ord 1981).
    pub var_randomization: f64,
    /// Standardized z-score `(C - 1) / sd_N` under normality.
    pub z_normality: f64,
    /// Standardized z-score `(C - 1) / sd_R` under randomization.
    pub z_randomization: f64,
    /// Two-sided normal p-value under normality.
    pub p_normality: f64,
    /// Two-sided normal p-value under randomization.
    pub p_randomization: f64,
    /// Sample kurtosis `b2 = m4 / m2^2`.
    pub kurtosis_b2: f64,
    /// Optional parallel permutation inference summary.
    pub permutation: Option<PermutationSummary>,
}

/// Variance denominator convention for Local Moran's `I_i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalMoranScaling {
    /// Population moment `m2 = (1/n) * sum z_k^2` (Anselin 1995; `spdep mlvar=TRUE`; `sum I_i / S0 = I`).
    PopulationN,
    /// Sample variance `s^2 = (1/(n-1)) * sum z_k^2` (PySAL `esda.Moran_Local`; `spdep mlvar=FALSE`).
    SampleNMinus1,
}

/// Analytical expectation and variance formulation for Local Moran's `I_i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalMoranVarianceMode {
    /// Exact conditional randomization holding `z_i` fixed (Sokal, Oden & Thomson 1998).
    Conditional,
    /// Unconditional randomization moments (Anselin 1995, eqs. 14-15).
    Unconditional,
}

/// Multiplicity adjustment applied to local p-values across `n` spatial units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiplicityAdjustment {
    /// No adjustment (`p_adj = p`).
    None,
    /// Conservative Bonferroni bound `min(1, n * p_i)`.
    Bonferroni,
    /// Benjamini-Hochberg (1995) step-up FDR q-values.
    BenjaminiHochberg,
    /// Anselin local effective-degree adjustment `min(1, (k_i + 1) * p_i)`.
    AnselinLocal,
}

/// Moran scatterplot cluster/outlier quadrant classification for Local Moran's `I_i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LisaQuadrant {
    /// High value surrounded by high neighbors (`z_i > 0`, `(Wz)_i > 0`).
    HighHigh,
    /// Low value surrounded by high neighbors (`z_i < 0`, `(Wz)_i > 0`).
    LowHigh,
    /// Low value surrounded by low neighbors (`z_i < 0`, `(Wz)_i < 0`).
    LowLow,
    /// High value surrounded by low neighbors (`z_i > 0`, `(Wz)_i < 0`).
    HighLow,
    /// Not statistically significant at configured `alpha` (or zero-neighbor island).
    NotSignificant,
}

/// Configuration for Local Moran's `I_i` (LISA).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LisaConfig {
    /// Denominator scaling convention (`PopulationN` vs `SampleNMinus1`).
    pub scaling: LocalMoranScaling,
    /// Analytical variance formulation (`Conditional` vs `Unconditional`).
    pub variance_mode: LocalMoranVarianceMode,
    /// Significance threshold `alpha` used for quadrant classification (default `0.05`).
    pub alpha: f64,
    /// Multiplicity adjustment applied before classifying significant clusters.
    pub adjustment: MultiplicityAdjustment,
    /// Optional parallel conditional permutation configuration (default `9_999` permutations).
    pub permutation: Option<PermutationConfig>,
}

impl Default for LisaConfig {
    fn default() -> Self {
        Self {
            scaling: LocalMoranScaling::PopulationN,
            variance_mode: LocalMoranVarianceMode::Conditional,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: Some(PermutationConfig::default()),
        }
    }
}

/// Full Local Moran's `I_i` (LISA) output across all `n` spatial units.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalMoranResult {
    /// Local Moran statistic `I_i` for each unit `i`.
    pub local_i: Vec<f64>,
    /// Spatial lag `(W z)_i` of centered values.
    pub spatial_lag: Vec<f64>,
    /// Analytical expectation `E[I_i]` (conditional or unconditional per config).
    pub expected: Vec<f64>,
    /// Analytical variance `Var(I_i)` (conditional or unconditional per config).
    pub variance: Vec<f64>,
    /// Analytical standardized z-score `(I_i - E[I_i]) / sqrt(Var(I_i))`.
    pub z_score: Vec<f64>,
    /// Two-sided analytical normal p-value per unit.
    pub p_analytical: Vec<f64>,
    /// Optional one-sided conditional permutation pseudo-p-values.
    pub p_permutation_one_sided: Option<Vec<f64>>,
    /// Optional two-sided conditional permutation pseudo-p-values.
    pub p_permutation_two_sided: Option<Vec<f64>>,
    /// Multiplicity-adjusted p-values used for quadrant assignment.
    pub p_adjusted: Vec<f64>,
    /// Significant Moran scatterplot cluster/outlier quadrants.
    pub quadrants: Vec<LisaQuadrant>,
    /// Cross-check global sum `(1 / S0) * sum_i I_i` (equals Global Moran's `I` under `PopulationN`).
    pub global_i_check: f64,
}

/// Policy for constructing self-weight `w_{ii}*` in Getis-Ord `G_i*`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelfWeightPolicy {
    /// Binary self-inclusion: `w_{ij}* = 1` for `j in N(i) union {i}` (row-scale invariant).
    BinarySelfInclude,
    /// Retain neighbor weights `w_{ij}` and inject a constant self weight `w_{ii}* = self_weight`.
    PreserveNeighborWeights {
        /// Strictly positive self weight `w_{ii}*`.
        self_weight: f64,
    },
    /// Re-normalize row `i` with self included so `w_{ii}* = 1/(k_i+1)` and `w_{ij}* = (k_i/(k_i+1)) w_{ij}`.
    RowNormalizedWithSelf,
}

/// Permutation scheme for Getis-Ord `G_i*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GetisOrdPermMode {
    /// Hold `y_i` fixed at self location `i` and permute `k_i` neighbors from `y_{-i}` (PySAL default).
    ConditionalFixSelf,
    /// Draw `k_i + 1` distinct values from all `n` observations without holding `y_i` fixed.
    UnconditionalAll,
}

/// Configuration for Local Getis-Ord `G_i` and `G_i*`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GetisOrdConfig {
    /// If `true`, compute self-inclusive `G_i*`; if `false`, compute self-exclusive `G_i`.
    pub star: bool,
    /// Policy for self-weight `w_{ii}*` (only used when `star == true`).
    pub self_weight: SelfWeightPolicy,
    /// Permutation sampling mode when `star == true`.
    pub perm_mode: GetisOrdPermMode,
    /// Significance threshold `alpha` for hotspot/coldspot flagging.
    pub alpha: f64,
    /// Multiplicity adjustment applied to local p-values.
    pub adjustment: MultiplicityAdjustment,
    /// Optional parallel permutation configuration.
    pub permutation: Option<PermutationConfig>,
}

impl Default for GetisOrdConfig {
    fn default() -> Self {
        Self {
            star: true,
            self_weight: SelfWeightPolicy::BinarySelfInclude,
            perm_mode: GetisOrdPermMode::ConditionalFixSelf,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: Some(PermutationConfig::default()),
        }
    }
}

/// Local Getis-Ord `G_i` / `G_i*` standardized z-statistics and inference results.
#[derive(Debug, Clone, PartialEq)]
pub struct GetisOrdResult {
    /// `true` if `G_i*` (self-inclusive), `false` if `G_i` (self-exclusive).
    pub star: bool,
    /// Standardized Ord-Getis (1995) statistic per spatial unit.
    pub statistics: Vec<f64>,
    /// Two-sided analytical normal p-values.
    pub p_analytical: Vec<f64>,
    /// Optional one-sided permutation pseudo-p-values.
    pub p_permutation_one_sided: Option<Vec<f64>>,
    /// Optional two-sided permutation pseudo-p-values.
    pub p_permutation_two_sided: Option<Vec<f64>>,
    /// Multiplicity-adjusted p-values.
    pub p_adjusted: Vec<f64>,
    /// Boolean significance indicators (`p_adjusted[i] <= alpha`).
    pub is_significant: Vec<bool>,
}

struct CenteredData {
    n: usize,
    z: Vec<f64>,
    sum_z2: f64,
    m2: f64,
    b2: f64,
}

fn validate_and_center(
    y: &[f64],
    w: &SpatialWeights,
    min_n: usize,
    context: &'static str,
) -> SpatialResult<CenteredData> {
    let n = y.len();
    if n != w.n() {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("y length {}", w.n()),
            actual: format!("y length {n}"),
        });
    }
    if n < min_n {
        return Err(SpatialError::InsufficientSampleSize {
            required: min_n,
            actual: n,
            context,
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(SpatialError::NonFiniteInput { context });
    }
    let n_f = n as f64;
    let mean = kahan_sum(y) / n_f;
    let z: Vec<f64> = y.iter().map(|&v| v - mean).collect();
    let max_abs_z = z.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !max_abs_z.is_finite() || max_abs_z == 0.0 {
        return Err(SpatialError::ConstantVariable { context });
    }
    let (sum_z2, m2, b2) = if !(1e-100..=1e100).contains(&max_abs_z) {
        let inv_max = 1.0 / max_abs_z;
        let u: Vec<f64> = z.iter().map(|&zi| zi * inv_max).collect();
        let sum_u2 = kahan_dot(&u, &u);
        if !sum_u2.is_finite() || sum_u2 <= 0.0 {
            return Err(SpatialError::ConstantVariable { context });
        }
        let rms_u = (sum_u2 / n_f).sqrt();
        let inv_rms = 1.0 / rms_u;
        let mut s4_acc = NeumaierAccumulator::new();
        for &ui in &u {
            let s = ui * inv_rms;
            let s2 = s * s;
            s4_acc.add(s2 * s2);
        }
        let b2_val = s4_acc.total() / n_f;
        let sum_z2_val = sum_u2 * max_abs_z * max_abs_z;
        let m2_val = sum_z2_val / n_f;
        if !sum_z2_val.is_finite() || sum_z2_val <= 0.0 || !b2_val.is_finite() {
            return Err(SpatialError::NonFiniteInput { context });
        }
        (sum_z2_val, m2_val, b2_val)
    } else {
        let sum_z2_val = kahan_dot(&z, &z);
        if !sum_z2_val.is_finite() || sum_z2_val <= 0.0 {
            return Err(SpatialError::ConstantVariable { context });
        }
        let m2_val = sum_z2_val / n_f;
        let inv_sd = 1.0 / m2_val.sqrt();
        let mut s4_acc = NeumaierAccumulator::new();
        for &zi in &z {
            let s = zi * inv_sd;
            let s2 = s * s;
            s4_acc.add(s2 * s2);
        }
        let b2_val = s4_acc.total() / n_f;
        (sum_z2_val, m2_val, b2_val)
    };

    Ok(CenteredData {
        n,
        z,
        sum_z2,
        m2,
        b2,
    })
}

pub(crate) fn resolve_threads(override_threads: Option<usize>, work_items: usize) -> usize {
    let base = match override_threads {
        Some(t) => t.max(1),
        None => std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1),
    };
    base.min(work_items.max(1)).max(1)
}

fn summarize_global_permutations(observed: f64, sim_values: &[f64]) -> PermutationSummary {
    let m = sim_values.len();
    let mut stats = WelfordStats::new();
    let mut count_ge = 0usize;
    let mut count_le = 0usize;
    for &v in sim_values {
        stats.push(v);
        if v >= observed {
            count_ge += 1;
        }
        if v <= observed {
            count_le += 1;
        }
    }
    let mean = stats.mean();
    let std_dev = stats.variance_sample().unwrap_or(0.0).max(0.0).sqrt();
    let z_score = if std_dev > 0.0 {
        (observed - mean) / std_dev
    } else {
        0.0
    };
    let tail = count_ge.min(count_le);
    let p_one = ((tail + 1) as f64) / ((m + 1) as f64);
    let p_two = (2.0 * p_one).min(1.0);
    PermutationSummary {
        permutations: m,
        mean,
        std_dev,
        z_score,
        p_value_one_sided: p_one,
        p_value_two_sided: p_two,
        count_ge,
        count_le,
    }
}

/// Computes Global Moran's `I` with exact analytical normality/randomization moments and optional
/// parallel permutation inference.
pub fn moran_i(
    y: &[f64],
    w: &SpatialWeights,
    perm: Option<&PermutationConfig>,
) -> SpatialResult<MoranResult> {
    let cd = validate_and_center(y, w, 4, "autocorr::moran_i")?;
    let summary = w.summary()?;
    if summary.s0 <= 0.0 || !summary.s0.is_finite() {
        return Err(SpatialError::InvalidParameter {
            name: "weights",
            detail: format!("weight sum S0 must be > 0, got {}", summary.s0),
        });
    }

    let n_f = cd.n as f64;
    let s0 = summary.s0;
    let s1 = summary.s1;
    let s2 = summary.s2;
    let s0_sq = s0 * s0;

    let wz = w.spmv(&cd.z)?;
    let z_wz = kahan_dot(&cd.z, &wz);
    let factor = n_f / (s0 * cd.sum_z2);
    let statistic = factor * z_wz;
    let expected = -1.0 / (n_f - 1.0);

    let e_i2_n = (n_f * n_f * s1 - n_f * s2 + 3.0 * s0_sq) / ((n_f * n_f - 1.0) * s0_sq);
    let var_normality = e_i2_n - expected * expected;

    let num_r = n_f * ((n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0_sq)
        - cd.b2 * ((n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0_sq);
    let den_r = (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * s0_sq;
    let var_randomization = num_r / den_r - expected * expected;

    if !var_normality.is_finite()
        || var_normality <= 0.0
        || !var_randomization.is_finite()
        || var_randomization <= 0.0
    {
        return Err(SpatialError::DegenerateVariance {
            context: "autocorr::moran_i",
        });
    }

    let z_normality = (statistic - expected) / var_normality.sqrt();
    let z_randomization = (statistic - expected) / var_randomization.sqrt();
    let p_normality = normal_two_sided_p(z_normality)?;
    let p_randomization = normal_two_sided_p(z_randomization)?;

    let permutation = if let Some(pcfg) = perm {
        if pcfg.permutations == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "permutations",
                detail: "permutations must be >= 1".to_string(),
            });
        }
        let m = pcfg.permutations;
        let threads = resolve_threads(pcfg.threads, m);
        let chunk_size = m.div_ceil(threads);
        let mut sim_vals = vec![0.0_f64; m];
        let row_ptr = w.row_ptr();
        let col_idx = w.col_idx();
        let values = w.values();
        let z_ref = &cd.z;
        let seed = pcfg.seed;
        let n = cd.n;

        let mut thread_err: Option<SpatialError> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for (chunk_idx, chunk) in sim_vals.chunks_mut(chunk_size).enumerate() {
                let start_m = chunk_idx * chunk_size;
                handles.push(s.spawn(move || -> SpatialResult<()> {
                    let mut buf = vec![0.0_f64; n];
                    for (offset, slot) in chunk.iter_mut().enumerate() {
                        let perm_id = (start_m + offset) as u64;
                        let mut rng = derive_task_rng(seed, perm_id);
                        buf.copy_from_slice(z_ref);
                        rng.shuffle(&mut buf)?;
                        let mut quad = 0.0_f64;
                        for i in 0..n {
                            let zi = buf[i];
                            let start = row_ptr[i];
                            let end = row_ptr[i + 1];
                            let cols = &col_idx[start..end];
                            let vals = &values[start..end];
                            let mut l0 = 0.0_f64;
                            let mut l1 = 0.0_f64;
                            let mut l2 = 0.0_f64;
                            let mut l3 = 0.0_f64;
                            let mut p = 0usize;
                            let len = vals.len();
                            while p + 4 <= len {
                                l0 += vals[p] * buf[cols[p]];
                                l1 += vals[p + 1] * buf[cols[p + 1]];
                                l2 += vals[p + 2] * buf[cols[p + 2]];
                                l3 += vals[p + 3] * buf[cols[p + 3]];
                                p += 4;
                            }
                            let mut lag = (l0 + l1) + (l2 + l3);
                            while p < len {
                                lag += vals[p] * buf[cols[p]];
                                p += 1;
                            }
                            quad += zi * lag;
                        }
                        *slot = factor * quad;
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
                                detail: "worker thread panicked during Moran permutation"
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
        Some(summarize_global_permutations(statistic, &sim_vals))
    } else {
        None
    };

    Ok(MoranResult {
        statistic,
        expected,
        var_normality,
        var_randomization,
        z_normality,
        z_randomization,
        p_normality,
        p_randomization,
        kurtosis_b2: cd.b2,
        permutation,
    })
}

/// Computes Global Geary's `C` with exact analytical normality/randomization moments and optional
/// parallel permutation inference.
pub fn geary_c(
    y: &[f64],
    w: &SpatialWeights,
    perm: Option<&PermutationConfig>,
) -> SpatialResult<GearyResult> {
    let cd = validate_and_center(y, w, 4, "autocorr::geary_c")?;
    let summary = w.summary()?;
    if summary.s0 <= 0.0 || !summary.s0.is_finite() {
        return Err(SpatialError::InvalidParameter {
            name: "weights",
            detail: format!("weight sum S0 must be > 0, got {}", summary.s0),
        });
    }

    let n = cd.n;
    let n_f = n as f64;
    let s0 = summary.s0;
    let s1 = summary.s1;
    let s2 = summary.s2;
    let s0_sq = s0 * s0;

    let row_ptr = w.row_ptr();
    let col_idx = w.col_idx();
    let values = w.values();

    // Compensated sum of w_{ij} * (z_i - z_j)^2.
    let mut diff_acc = NeumaierAccumulator::new();
    for i in 0..n {
        let zi = cd.z[i];
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        for idx in start..end {
            let d = zi - cd.z[col_idx[idx]];
            diff_acc.add(values[idx] * d * d);
        }
    }
    let factor = (n_f - 1.0) / (2.0 * s0 * cd.sum_z2);
    let statistic = factor * diff_acc.total();
    let expected = 1.0;

    let var_normality = ((2.0 * s1 + s2) * (n_f - 1.0) - 4.0 * s0_sq) / (2.0 * (n_f + 1.0) * s0_sq);

    let term1 = (n_f - 1.0) * s1 * (n_f * n_f - 3.0 * n_f + 3.0 - (n_f - 1.0) * cd.b2);
    let term2 =
        0.25 * (n_f - 1.0) * s2 * (n_f * n_f + 3.0 * n_f - 6.0 - (n_f * n_f - n_f + 2.0) * cd.b2);
    let term3 = s0_sq * (n_f * n_f - 3.0 - (n_f - 1.0) * (n_f - 1.0) * cd.b2);
    let var_randomization = (term1 - term2 + term3) / (n_f * (n_f - 2.0) * (n_f - 3.0) * s0_sq);

    if !var_normality.is_finite()
        || var_normality <= 0.0
        || !var_randomization.is_finite()
        || var_randomization <= 0.0
    {
        return Err(SpatialError::DegenerateVariance {
            context: "autocorr::geary_c",
        });
    }

    let z_normality = (statistic - expected) / var_normality.sqrt();
    let z_randomization = (statistic - expected) / var_randomization.sqrt();
    let p_normality = normal_two_sided_p(z_normality)?;
    let p_randomization = normal_two_sided_p(z_randomization)?;

    let permutation = if let Some(pcfg) = perm {
        if pcfg.permutations == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "permutations",
                detail: "permutations must be >= 1".to_string(),
            });
        }
        let m = pcfg.permutations;
        let threads = resolve_threads(pcfg.threads, m);
        let chunk_size = m.div_ceil(threads);
        let mut sim_vals = vec![0.0_f64; m];
        let z_ref = &cd.z;
        let seed = pcfg.seed;

        let mut thread_err: Option<SpatialError> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for (chunk_idx, chunk) in sim_vals.chunks_mut(chunk_size).enumerate() {
                let start_m = chunk_idx * chunk_size;
                handles.push(s.spawn(move || -> SpatialResult<()> {
                    let mut buf = vec![0.0_f64; n];
                    for (offset, slot) in chunk.iter_mut().enumerate() {
                        let perm_id = (start_m + offset) as u64;
                        let mut rng = derive_task_rng(seed, perm_id);
                        buf.copy_from_slice(z_ref);
                        rng.shuffle(&mut buf)?;
                        let mut acc = 0.0_f64;
                        for i in 0..n {
                            let zi = buf[i];
                            let start = row_ptr[i];
                            let end = row_ptr[i + 1];
                            let cols = &col_idx[start..end];
                            let vals = &values[start..end];
                            let mut a0 = 0.0_f64;
                            let mut a1 = 0.0_f64;
                            let mut a2 = 0.0_f64;
                            let mut a3 = 0.0_f64;
                            let mut p = 0usize;
                            let len = vals.len();
                            while p + 4 <= len {
                                let d0 = zi - buf[cols[p]];
                                let d1 = zi - buf[cols[p + 1]];
                                let d2 = zi - buf[cols[p + 2]];
                                let d3 = zi - buf[cols[p + 3]];
                                a0 += vals[p] * d0 * d0;
                                a1 += vals[p + 1] * d1 * d1;
                                a2 += vals[p + 2] * d2 * d2;
                                a3 += vals[p + 3] * d3 * d3;
                                p += 4;
                            }
                            let mut row_acc = (a0 + a1) + (a2 + a3);
                            while p < len {
                                let d = zi - buf[cols[p]];
                                row_acc += vals[p] * d * d;
                                p += 1;
                            }
                            acc += row_acc;
                        }
                        *slot = factor * acc;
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
                                detail: "worker thread panicked during Geary permutation"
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
        Some(summarize_global_permutations(statistic, &sim_vals))
    } else {
        None
    };

    Ok(GearyResult {
        statistic,
        expected,
        var_normality,
        var_randomization,
        z_normality,
        z_randomization,
        p_normality,
        p_randomization,
        kurtosis_b2: cd.b2,
        permutation,
    })
}

/// Computes Local Moran's `I_i` (LISA) across all `n` spatial units with parallel conditional
/// permutation inference and Moran scatterplot quadrant classification.
pub fn local_moran(
    y: &[f64],
    w: &SpatialWeights,
    config: &LisaConfig,
) -> SpatialResult<LocalMoranResult> {
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "alpha",
            detail: format!("alpha must lie strictly in (0, 1), got {}", config.alpha),
        });
    }
    let cd = validate_and_center(y, w, 3, "autocorr::local_moran")?;
    let summary = w.summary()?;
    let n = cd.n;
    let n_f = n as f64;
    let (kappa, denom) = match config.scaling {
        LocalMoranScaling::PopulationN => (1.0, cd.m2),
        LocalMoranScaling::SampleNMinus1 => ((n_f - 1.0) / n_f, cd.sum_z2 / (n_f - 1.0)),
    };

    let mut local_i = vec![0.0_f64; n];
    let mut spatial_lag = vec![0.0_f64; n];
    let mut expected = vec![0.0_f64; n];
    let mut variance = vec![0.0_f64; n];
    let mut z_score = vec![0.0_f64; n];
    let mut p_analytical = vec![1.0_f64; n];
    let mut degrees = vec![0usize; n];
    let mut cond_degenerate = vec![false; n];

    for i in 0..n {
        let (cols, vals) = w.row(i)?;
        degrees[i] = cols.len();
        if cols.is_empty() {
            cond_degenerate[i] = true;
            continue;
        }
        let mut lag_acc = NeumaierAccumulator::new();
        for (&j, &wij) in cols.iter().zip(vals.iter()) {
            lag_acc.add(wij * cd.z[j]);
        }
        let lag_i = lag_acc.total();
        let zi = cd.z[i];
        let ii = (zi / denom) * lag_i;
        spatial_lag[i] = lag_i;
        local_i[i] = ii;

        let wi_sum = kahan_sum(vals);
        let wi2_sum = kahan_dot(vals, vals);
        let w_var_term = (n_f - 1.0) * wi2_sum - wi_sum * wi_sum;
        let w_var_scale = ((n_f - 1.0) * wi2_sum)
            .abs()
            .max(wi_sum * wi_sum)
            .max(1e-30);
        let weights_degenerate = w_var_term <= 1e-13 * w_var_scale;
        if zi == 0.0 || (cols.len() == n - 1 && weights_degenerate) {
            cond_degenerate[i] = true;
        }

        let (exp_pop, var_pop) = match config.variance_mode {
            LocalMoranVarianceMode::Conditional => {
                let zi2 = zi * zi;
                let s_minus_i_2 = cd.sum_z2 - zi2;
                let exp_p = -(wi_sum * zi2) / ((n_f - 1.0) * cd.m2);
                let var_p = if weights_degenerate {
                    0.0
                } else {
                    (zi2 / (cd.m2 * cd.m2))
                        * (((n_f - 1.0) * s_minus_i_2 - zi2)
                            / ((n_f - 1.0) * (n_f - 1.0) * (n_f - 2.0)))
                        * w_var_term
                };
                (exp_p, var_p)
            }
            LocalMoranVarianceMode::Unconditional => {
                let wi_sum_sq = wi_sum * wi_sum;
                let exp_p = -wi_sum / (n_f - 1.0);
                let var_p = (wi2_sum * (n_f - cd.b2)) / (n_f - 1.0)
                    + ((wi_sum_sq - wi2_sum) * (2.0 * cd.b2 - n_f)) / ((n_f - 1.0) * (n_f - 2.0))
                    - wi_sum_sq / ((n_f - 1.0) * (n_f - 1.0));
                (exp_p, var_p)
            }
        };

        let exp_i = kappa * exp_pop;
        let var_i = (kappa * kappa * var_pop).max(0.0);
        expected[i] = exp_i;
        variance[i] = var_i;
        if var_i > 0.0 && var_i.is_finite() {
            let z_i = (ii - exp_i) / var_i.sqrt();
            z_score[i] = z_i;
            p_analytical[i] = normal_two_sided_p(z_i)?;
        }
    }

    let (p_perm_one, p_perm_two) = if let Some(pcfg) = config.permutation {
        if pcfg.permutations == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "permutations",
                detail: "permutations must be >= 1".to_string(),
            });
        }
        let m = pcfg.permutations;
        let threads = resolve_threads(pcfg.threads, n);
        let tile_size = 32usize.min(n.div_ceil(threads)).max(1);
        let mut p_one = vec![1.0_f64; n];
        let mut p_two = vec![1.0_f64; n];
        let z_ref = &cd.z;
        let local_i_ref = &local_i;
        let cond_deg_ref = &cond_degenerate;
        let row_ptr = w.row_ptr();
        let values = w.values();
        let seed = pcfg.seed;
        let max_k = summary.max_neighbors;
        let sampler_table = BoundedSamplerTable::new(n - 1, max_k);
        let table_ref = &sampler_table;
        let next_start = AtomicUsize::new(0);
        let next_start_ref = &next_start;

        let mut thread_err: Option<SpatialError> = None;
        let mut collected: Vec<Vec<(usize, f64, f64)>> = Vec::with_capacity(threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                handles.push(s.spawn(move || -> SpatialResult<Vec<(usize, f64, f64)>> {
                    let mut sampled = vec![0usize; max_k];
                    let mut scratch_map: HashMap<usize, usize> = if max_k > 32 {
                        HashMap::with_capacity(max_k)
                    } else {
                        HashMap::new()
                    };
                    let mut local = Vec::with_capacity(n.div_ceil(threads) + tile_size);
                    loop {
                        let start_i = next_start_ref.fetch_add(tile_size, Ordering::Relaxed);
                        if start_i >= n {
                            break;
                        }
                        let end_i = (start_i + tile_size).min(n);
                        for i in start_i..end_i {
                            let start = row_ptr[i];
                            let end = row_ptr[i + 1];
                            let k_i = end - start;
                            if k_i == 0 || cond_deg_ref[i] {
                                local.push((i, 1.0, 1.0));
                                continue;
                            }
                            let row_vals = &values[start..end];
                            let scale_i = z_ref[i] / denom;
                            let obs_i = local_i_ref[i];
                            let mut rng = derive_task_rng(seed, i as u64);
                            let mut c_ge = 0usize;
                            let mut c_le = 0usize;
                            let sample_slice = &mut sampled[..k_i];
                            for _ in 0..m {
                                rng.sample_indices_excluding_into_fast(
                                    table_ref,
                                    i,
                                    sample_slice,
                                    &mut scratch_map,
                                );
                                let mut s0 = 0.0_f64;
                                let mut s1 = 0.0_f64;
                                let mut s2 = 0.0_f64;
                                let mut s3 = 0.0_f64;
                                let mut r = 0usize;
                                while r + 4 <= k_i {
                                    s0 += row_vals[r] * z_ref[sample_slice[r]];
                                    s1 += row_vals[r + 1] * z_ref[sample_slice[r + 1]];
                                    s2 += row_vals[r + 2] * z_ref[sample_slice[r + 2]];
                                    s3 += row_vals[r + 3] * z_ref[sample_slice[r + 3]];
                                    r += 4;
                                }
                                let mut sim_lag = (s0 + s1) + (s2 + s3);
                                while r < k_i {
                                    sim_lag += row_vals[r] * z_ref[sample_slice[r]];
                                    r += 1;
                                }
                                let sim_i = scale_i * sim_lag;
                                if sim_i >= obs_i {
                                    c_ge += 1;
                                }
                                if sim_i <= obs_i {
                                    c_le += 1;
                                }
                            }
                            let po = ((c_ge.min(c_le) + 1) as f64) / ((m + 1) as f64);
                            local.push((i, po, (2.0 * po).min(1.0)));
                        }
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(local)) => collected.push(local),
                    Ok(Err(e)) => {
                        if thread_err.is_none() {
                            thread_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if thread_err.is_none() {
                            thread_err = Some(SpatialError::InvalidParameter {
                                name: "threads",
                                detail: "worker thread panicked during LISA permutation"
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
        for local in collected {
            for (i, po, pt) in local {
                p_one[i] = po;
                p_two[i] = pt;
            }
        }
        (Some(p_one), Some(p_two))
    } else {
        (None, None)
    };

    let raw_p = p_perm_two.as_deref().unwrap_or(&p_analytical);
    let p_adjusted = adjust_p_values(raw_p, Some(&degrees), config.adjustment)?;

    let mut quadrants = Vec::with_capacity(n);
    for i in 0..n {
        if degrees[i] == 0 || p_adjusted[i] > config.alpha {
            quadrants.push(LisaQuadrant::NotSignificant);
        } else {
            let zi = cd.z[i];
            let li = spatial_lag[i];
            let q = if zi > 0.0 && li > 0.0 {
                LisaQuadrant::HighHigh
            } else if zi < 0.0 && li > 0.0 {
                LisaQuadrant::LowHigh
            } else if zi < 0.0 && li < 0.0 {
                LisaQuadrant::LowLow
            } else if zi > 0.0 && li < 0.0 {
                LisaQuadrant::HighLow
            } else {
                LisaQuadrant::NotSignificant
            };
            quadrants.push(q);
        }
    }

    let global_i_check = if summary.s0 > 0.0 {
        kahan_sum(&local_i) / summary.s0
    } else {
        0.0
    };

    Ok(LocalMoranResult {
        local_i,
        spatial_lag,
        expected,
        variance,
        z_score,
        p_analytical,
        p_permutation_one_sided: p_perm_one,
        p_permutation_two_sided: p_perm_two,
        p_adjusted,
        quadrants,
        global_i_check,
    })
}

/// Computes Local Getis-Ord `G_i` or `G_i*` standardized statistics with optional parallel
/// permutation inference.
pub fn getis_ord_g(
    y: &[f64],
    w: &SpatialWeights,
    config: &GetisOrdConfig,
) -> SpatialResult<GetisOrdResult> {
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "alpha",
            detail: format!("alpha must lie strictly in (0, 1), got {}", config.alpha),
        });
    }
    if let SelfWeightPolicy::PreserveNeighborWeights { self_weight } = config.self_weight {
        if !self_weight.is_finite() || self_weight <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "self_weight",
                detail: format!("self_weight must be finite and > 0, got {self_weight}"),
            });
        }
    }

    let cd = validate_and_center(y, w, 3, "autocorr::getis_ord_g")?;
    let n = cd.n;
    let n_f = n as f64;
    let s_pop = cd.m2.sqrt();

    let mut statistics = vec![0.0_f64; n];
    let mut p_analytical = vec![1.0_f64; n];
    let mut degrees = vec![0usize; n];
    // Precompute numerator targets & denominator validity for fast permutation comparison.
    let mut obs_numerators = vec![0.0_f64; n];
    let mut valid_denom = vec![false; n];

    let summary = w.summary()?;
    let max_k = summary.max_neighbors;
    let mut nbr_w_buf: Vec<f64> = Vec::with_capacity(max_k);

    for i in 0..n {
        let (cols, vals) = w.row(i)?;
        let k_i = cols.len();
        degrees[i] = k_i;

        if config.star {
            let self_w = fill_star_row_weights(vals, config.self_weight, &mut nbr_w_buf);
            let w_sum = self_w + kahan_sum(&nbr_w_buf);
            let s1_i = self_w * self_w + kahan_dot(&nbr_w_buf, &nbr_w_buf);
            let rad_num = n_f * s1_i - w_sum * w_sum;
            let rad_scale = (n_f * s1_i).abs().max(w_sum * w_sum).max(1e-30);
            let rad = rad_num / (n_f - 1.0);
            if rad_num > 1e-13 * rad_scale && rad.is_finite() {
                let mut num_acc = NeumaierAccumulator::new();
                num_acc.add(self_w * cd.z[i]);
                for (&j, &wj) in cols.iter().zip(nbr_w_buf.iter()) {
                    num_acc.add(wj * cd.z[j]);
                }
                let num = num_acc.total();
                let denom = s_pop * rad.sqrt();
                let stat = num / denom;
                statistics[i] = stat;
                p_analytical[i] = normal_two_sided_p(stat)?;
                obs_numerators[i] = num;
                valid_denom[i] = true;
            }
        } else {
            if k_i == 0 {
                continue;
            }
            let z_shift = cd.z[i] / (n_f - 1.0);
            let mut var_i = (cd.sum_z2 - (n_f / (n_f - 1.0)) * cd.z[i] * cd.z[i]) / (n_f - 1.0);
            if var_i < 1e-8 * cd.m2 {
                let mut v_acc = NeumaierAccumulator::new();
                for (j, &zj) in cd.z.iter().enumerate() {
                    if j != i {
                        let d = zj + z_shift;
                        v_acc.add(d * d);
                    }
                }
                var_i = v_acc.total() / (n_f - 1.0);
            }
            let w_sum = kahan_sum(vals);
            let s1_i = kahan_dot(vals, vals);
            let rad_num = (n_f - 1.0) * s1_i - w_sum * w_sum;
            let rad_scale = ((n_f - 1.0) * s1_i).abs().max(w_sum * w_sum).max(1e-30);
            let rad = rad_num / (n_f - 2.0);
            if var_i > 1e-30 * cd.m2
                && rad_num > 1e-13 * rad_scale
                && var_i.is_finite()
                && rad.is_finite()
            {
                let mut num_acc = NeumaierAccumulator::new();
                for (&j, &wj) in cols.iter().zip(vals.iter()) {
                    // Use centered identity y_j - y_bar_{(i)} = z_j + z_i / (n - 1) for shift invariance.
                    num_acc.add(wj * (cd.z[j] + z_shift));
                }
                let num = num_acc.total();
                let denom = var_i.sqrt() * rad.sqrt();
                let stat = num / denom;
                statistics[i] = stat;
                p_analytical[i] = normal_two_sided_p(stat)?;
                obs_numerators[i] = num;
                valid_denom[i] = true;
            }
        }
    }

    let (p_perm_one, p_perm_two) = if let Some(pcfg) = config.permutation {
        if pcfg.permutations == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "permutations",
                detail: "permutations must be >= 1".to_string(),
            });
        }
        let m = pcfg.permutations;
        let threads = resolve_threads(pcfg.threads, n);
        let tile_size = 32usize.min(n.div_ceil(threads)).max(1);
        let mut p_one = vec![1.0_f64; n];
        let mut p_two = vec![1.0_f64; n];
        let z_ref = &cd.z;
        let row_ptr = w.row_ptr();
        let values = w.values();
        let obs_num_ref = &obs_numerators;
        let valid_ref = &valid_denom;
        let seed = pcfg.seed;
        let star = config.star;
        let self_policy = config.self_weight;
        let perm_mode = config.perm_mode;
        let excl_table = BoundedSamplerTable::new(n - 1, max_k);
        let all_table = BoundedSamplerTable::new(n, max_k + 1);
        let excl_table_ref = &excl_table;
        let all_table_ref = &all_table;
        let next_start = AtomicUsize::new(0);
        let next_start_ref = &next_start;

        let mut thread_err: Option<SpatialError> = None;
        let mut collected: Vec<Vec<(usize, f64, f64)>> = Vec::with_capacity(threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                handles.push(s.spawn(move || -> SpatialResult<Vec<(usize, f64, f64)>> {
                    let mut sampled = vec![0usize; max_k + 1];
                    let mut nbr_w = Vec::with_capacity(max_k);
                    let mut scratch_map: HashMap<usize, usize> = if max_k + 1 > 32 {
                        HashMap::with_capacity(max_k + 1)
                    } else {
                        HashMap::new()
                    };
                    let mut local = Vec::with_capacity(n.div_ceil(threads) + tile_size);
                    loop {
                        let start_i = next_start_ref.fetch_add(tile_size, Ordering::Relaxed);
                        if start_i >= n {
                            break;
                        }
                        let end_i = (start_i + tile_size).min(n);
                        for i in start_i..end_i {
                            if !valid_ref[i] {
                                local.push((i, 1.0, 1.0));
                                continue;
                            }
                            let start = row_ptr[i];
                            let end = row_ptr[i + 1];
                            let k_i = end - start;
                            let row_vals = &values[start..end];
                            let obs_num = obs_num_ref[i];
                            let mut rng = derive_task_rng(seed, i as u64);
                            let mut c_ge = 0usize;
                            let mut c_le = 0usize;

                            if star {
                                let self_w =
                                    fill_star_row_weights(row_vals, self_policy, &mut nbr_w);
                                let is_binary_self =
                                    matches!(self_policy, SelfWeightPolicy::BinarySelfInclude);
                                match perm_mode {
                                    GetisOrdPermMode::ConditionalFixSelf => {
                                        let self_term = self_w * z_ref[i];
                                        let sample_slice = &mut sampled[..k_i];
                                        if is_binary_self {
                                            for _ in 0..m {
                                                rng.sample_indices_excluding_into_fast(
                                                    excl_table_ref,
                                                    i,
                                                    sample_slice,
                                                    &mut scratch_map,
                                                );
                                                let mut s0 = 0.0_f64;
                                                let mut s1 = 0.0_f64;
                                                let mut s2 = 0.0_f64;
                                                let mut s3 = 0.0_f64;
                                                let mut r = 0usize;
                                                while r + 4 <= k_i {
                                                    s0 += z_ref[sample_slice[r]];
                                                    s1 += z_ref[sample_slice[r + 1]];
                                                    s2 += z_ref[sample_slice[r + 2]];
                                                    s3 += z_ref[sample_slice[r + 3]];
                                                    r += 4;
                                                }
                                                let mut sim_num = self_term + (s0 + s1) + (s2 + s3);
                                                while r < k_i {
                                                    sim_num += z_ref[sample_slice[r]];
                                                    r += 1;
                                                }
                                                if sim_num >= obs_num {
                                                    c_ge += 1;
                                                }
                                                if sim_num <= obs_num {
                                                    c_le += 1;
                                                }
                                            }
                                        } else {
                                            for _ in 0..m {
                                                rng.sample_indices_excluding_into_fast(
                                                    excl_table_ref,
                                                    i,
                                                    sample_slice,
                                                    &mut scratch_map,
                                                );
                                                let mut s0 = 0.0_f64;
                                                let mut s1 = 0.0_f64;
                                                let mut s2 = 0.0_f64;
                                                let mut s3 = 0.0_f64;
                                                let mut r = 0usize;
                                                while r + 4 <= k_i {
                                                    s0 += nbr_w[r] * z_ref[sample_slice[r]];
                                                    s1 += nbr_w[r + 1] * z_ref[sample_slice[r + 1]];
                                                    s2 += nbr_w[r + 2] * z_ref[sample_slice[r + 2]];
                                                    s3 += nbr_w[r + 3] * z_ref[sample_slice[r + 3]];
                                                    r += 4;
                                                }
                                                let mut sim_num = self_term + (s0 + s1) + (s2 + s3);
                                                while r < k_i {
                                                    sim_num += nbr_w[r] * z_ref[sample_slice[r]];
                                                    r += 1;
                                                }
                                                if sim_num >= obs_num {
                                                    c_ge += 1;
                                                }
                                                if sim_num <= obs_num {
                                                    c_le += 1;
                                                }
                                            }
                                        }
                                    }
                                    GetisOrdPermMode::UnconditionalAll => {
                                        let sample_slice = &mut sampled[..(k_i + 1)];
                                        for _ in 0..m {
                                            rng.sample_indices_into_fast(
                                                all_table_ref,
                                                sample_slice,
                                                &mut scratch_map,
                                            );
                                            let mut s0 = 0.0_f64;
                                            let mut s1 = 0.0_f64;
                                            let mut s2 = 0.0_f64;
                                            let mut s3 = 0.0_f64;
                                            let mut r = 0usize;
                                            while r + 4 <= k_i {
                                                s0 += nbr_w[r] * z_ref[sample_slice[r + 1]];
                                                s1 += nbr_w[r + 1] * z_ref[sample_slice[r + 2]];
                                                s2 += nbr_w[r + 2] * z_ref[sample_slice[r + 3]];
                                                s3 += nbr_w[r + 3] * z_ref[sample_slice[r + 4]];
                                                r += 4;
                                            }
                                            let mut sim_num = self_w * z_ref[sample_slice[0]]
                                                + (s0 + s1)
                                                + (s2 + s3);
                                            while r < k_i {
                                                sim_num += nbr_w[r] * z_ref[sample_slice[r + 1]];
                                                r += 1;
                                            }
                                            if sim_num >= obs_num {
                                                c_ge += 1;
                                            }
                                            if sim_num <= obs_num {
                                                c_le += 1;
                                            }
                                        }
                                    }
                                }
                            } else {
                                let z_shift = z_ref[i] / (n_f - 1.0);
                                let sample_slice = &mut sampled[..k_i];
                                for _ in 0..m {
                                    rng.sample_indices_excluding_into_fast(
                                        excl_table_ref,
                                        i,
                                        sample_slice,
                                        &mut scratch_map,
                                    );
                                    let mut s0 = 0.0_f64;
                                    let mut s1 = 0.0_f64;
                                    let mut s2 = 0.0_f64;
                                    let mut s3 = 0.0_f64;
                                    let mut r = 0usize;
                                    while r + 4 <= k_i {
                                        s0 += row_vals[r] * (z_ref[sample_slice[r]] + z_shift);
                                        s1 += row_vals[r + 1]
                                            * (z_ref[sample_slice[r + 1]] + z_shift);
                                        s2 += row_vals[r + 2]
                                            * (z_ref[sample_slice[r + 2]] + z_shift);
                                        s3 += row_vals[r + 3]
                                            * (z_ref[sample_slice[r + 3]] + z_shift);
                                        r += 4;
                                    }
                                    let mut sim_num = (s0 + s1) + (s2 + s3);
                                    while r < k_i {
                                        sim_num += row_vals[r] * (z_ref[sample_slice[r]] + z_shift);
                                        r += 1;
                                    }
                                    if sim_num >= obs_num {
                                        c_ge += 1;
                                    }
                                    if sim_num <= obs_num {
                                        c_le += 1;
                                    }
                                }
                            }

                            let po = ((c_ge.min(c_le) + 1) as f64) / ((m + 1) as f64);
                            local.push((i, po, (2.0 * po).min(1.0)));
                        }
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(local)) => collected.push(local),
                    Ok(Err(e)) => {
                        if thread_err.is_none() {
                            thread_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if thread_err.is_none() {
                            thread_err = Some(SpatialError::InvalidParameter {
                                name: "threads",
                                detail: "worker thread panicked during Getis-Ord permutation"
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
        for local in collected {
            for (i, po, pt) in local {
                p_one[i] = po;
                p_two[i] = pt;
            }
        }
        (Some(p_one), Some(p_two))
    } else {
        (None, None)
    };

    let raw_p = p_perm_two.as_deref().unwrap_or(&p_analytical);
    let p_adjusted = adjust_p_values(raw_p, Some(&degrees), config.adjustment)?;
    let is_significant = p_adjusted.iter().map(|&p| p <= config.alpha).collect();

    Ok(GetisOrdResult {
        star: config.star,
        statistics,
        p_analytical,
        p_permutation_one_sided: p_perm_one,
        p_permutation_two_sided: p_perm_two,
        p_adjusted,
        is_significant,
    })
}

fn fill_star_row_weights(vals: &[f64], policy: SelfWeightPolicy, out: &mut Vec<f64>) -> f64 {
    out.clear();
    match policy {
        SelfWeightPolicy::BinarySelfInclude => {
            out.resize(vals.len(), 1.0);
            1.0
        }
        SelfWeightPolicy::PreserveNeighborWeights { self_weight } => {
            out.extend_from_slice(vals);
            self_weight
        }
        SelfWeightPolicy::RowNormalizedWithSelf => {
            let kf = vals.len() as f64;
            let self_w = 1.0 / (kf + 1.0);
            if !vals.is_empty() {
                let rsum = kahan_sum(vals);
                if rsum > 0.0 && rsum.is_finite() {
                    let scale = kf / ((kf + 1.0) * rsum);
                    out.extend(vals.iter().map(|&v| v * scale));
                } else {
                    out.extend_from_slice(vals);
                }
            }
            self_w
        }
    }
}

/// Applies the selected multiplicity adjustment (`None`, `Bonferroni`, `BenjaminiHochberg`, or `AnselinLocal`)
/// to a slice of raw local p-values.
pub fn adjust_p_values(
    p_values: &[f64],
    degrees: Option<&[usize]>,
    method: MultiplicityAdjustment,
) -> SpatialResult<Vec<f64>> {
    for &p in p_values {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(SpatialError::InvalidParameter {
                name: "p_values",
                detail: format!("p-value {p} must be finite and in [0, 1]"),
            });
        }
    }
    let n = p_values.len();
    match method {
        MultiplicityAdjustment::None => Ok(p_values.to_vec()),
        MultiplicityAdjustment::Bonferroni => {
            let nf = n as f64;
            Ok(p_values.iter().map(|&p| (p * nf).min(1.0)).collect())
        }
        MultiplicityAdjustment::BenjaminiHochberg => {
            if n == 0 {
                return Ok(Vec::new());
            }
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));
            let nf = n as f64;
            let mut adjusted = vec![0.0_f64; n];
            let mut running_min = 1.0_f64;
            for rank_rev in (0..n).rev() {
                let idx = order[rank_rev];
                let rank = (rank_rev + 1) as f64;
                let q = (p_values[idx] * nf / rank).min(running_min).min(1.0);
                running_min = q;
                adjusted[idx] = q;
            }
            Ok(adjusted)
        }
        MultiplicityAdjustment::AnselinLocal => {
            let Some(degs) = degrees else {
                return Err(SpatialError::InvalidParameter {
                    name: "degrees",
                    detail: "AnselinLocal multiplicity adjustment requires neighbor degree counts"
                        .to_string(),
                });
            };
            if degs.len() != n {
                return Err(SpatialError::DimensionMismatch {
                    expected: format!("degrees length {n}"),
                    actual: format!("degrees length {}", degs.len()),
                });
            }
            Ok(p_values
                .iter()
                .zip(degs.iter())
                .map(|(&p, &k)| (p * ((k + 1) as f64)).min(1.0))
                .collect())
        }
    }
}

/// Exact Cliff & Ord (1981) / Anselin (1988) Moran's `I` test on OLS regression residuals `e = M y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OlsResidualMoranResult {
    /// Observed residual Moran's `I` statistic `(n / S0) * (e^T W e) / (e^T e)`.
    pub statistic: f64,
    /// Exact Gaussian finite-sample expectation `(n / (S0 * (n - k))) * tr(M W)`.
    pub expected: f64,
    /// Exact Gaussian finite-sample variance accounting for projection matrix `M = I - X (X^T X)^{-1} X^T`.
    pub variance: f64,
    /// Standardized z-statistic `(statistic - expected) / sqrt(variance)`.
    pub z_score: f64,
    /// Two-sided normal p-value.
    pub p_value: f64,
}

/// Computes the exact Cliff & Ord (1981, §8.2.3) Moran's `I` test for spatial autocorrelation
/// in OLS residuals (`spdep::lm.morantest` equivalent) in `O(k * nnz + n * k^2)` time.
pub fn moran_i_ols_residuals(
    y: &[f64],
    x: &DenseMatrix,
    w: &SpatialWeights,
) -> SpatialResult<OlsResidualMoranResult> {
    let n = y.len();
    let k = x.ncols();
    if n != x.nrows() || n != w.n() {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("y, X, and W all having n = {}", w.n()),
            actual: format!("y={}, X={}, W={}", n, x.nrows(), w.n()),
        });
    }
    if n <= k + 2 {
        return Err(SpatialError::InsufficientSampleSize {
            required: k + 3,
            actual: n,
            context: "autocorr::moran_i_ols_residuals",
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(SpatialError::NonFiniteInput {
            context: "autocorr::moran_i_ols_residuals",
        });
    }

    let summary = w.summary()?;
    if summary.s0 <= 0.0 || !summary.s0.is_finite() {
        return Err(SpatialError::InvalidParameter {
            name: "weights",
            detail: format!("weight sum S0 must be > 0, got {}", summary.s0),
        });
    }

    let qr = QrDecomposition::compute(x)?;
    let beta = qr.solve_least_squares(y)?;
    let fitted = x.matvec(&beta)?;
    let e: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let sse = kahan_dot(&e, &e);
    if !sse.is_finite() || sse <= 0.0 {
        return Err(SpatialError::ConstantVariable {
            context: "autocorr::moran_i_ols_residuals (zero SSE)",
        });
    }
    let we = w.spmv(&e)?;
    let n_f = n as f64;
    let s0 = summary.s0;
    let statistic = (n_f / s0) * (kahan_dot(&e, &we) / sse);

    // Build orthonormal basis Q1 (n x k) of col(X) directly via Householder reflectors Q * e_c
    // so ||Q1^T Q1 - I_k|| = O(eps_mach) regardless of condition number kappa(X).
    let mut q_flat = vec![0.0_f64; k * n];
    let mut b_flat = vec![0.0_f64; k * n];
    let mut e_col = vec![0.0_f64; n];
    let mut w_qc = vec![0.0_f64; n];
    let mut wt_qc = vec![0.0_f64; n];
    let mut wt_comp = vec![0.0_f64; n];
    for c in 0..k {
        e_col[c] = 1.0;
        let qc = qr.apply_q(&e_col)?;
        e_col[c] = 0.0;
        w.spmv_into(&qc, &mut w_qc)?;
        w.spmv_transpose_into(&qc, &mut wt_qc, &mut wt_comp)?;
        q_flat[c * n..(c + 1) * n].copy_from_slice(&qc);
        let b_col = &mut b_flat[c * n..(c + 1) * n];
        for i in 0..n {
            b_col[i] = 0.5 * (w_qc[i] + wt_qc[i]);
        }
    }

    // tau1 = tr(M V) = -tr(Q1^T B), C_k = Q1^T B (symmetric k x k), ||B||_F^2
    let mut tau1 = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;
    let mut norm_c_sq = 0.0_f64;
    for c1 in 0..k {
        let q1 = &q_flat[c1 * n..(c1 + 1) * n];
        let b1 = &b_flat[c1 * n..(c1 + 1) * n];
        norm_b_sq += kahan_dot(b1, b1);
        for c2 in 0..k {
            let b2 = &b_flat[c2 * n..(c2 + 1) * n];
            let cij = kahan_dot(q1, b2);
            if c1 == c2 {
                tau1 -= cij;
            }
            norm_c_sq += cij * cij;
        }
    }

    let tau2 = 0.5 * summary.s1 - 2.0 * norm_b_sq + norm_c_sq;
    let d_f = (n - k) as f64;
    let scale = n_f / s0;
    let expected = scale * (tau1 / d_f);
    let variance = (scale * scale) * (2.0 * (d_f * tau2 - tau1 * tau1)) / (d_f * d_f * (d_f + 2.0));

    if !variance.is_finite() || variance <= 0.0 {
        return Err(SpatialError::DegenerateVariance {
            context: "autocorr::moran_i_ols_residuals",
        });
    }
    let z_score = (statistic - expected) / variance.sqrt();
    let p_value = normal_two_sided_p(z_score)?;

    Ok(OlsResidualMoranResult {
        statistic,
        expected,
        variance,
        z_score,
        p_value,
    })
}
