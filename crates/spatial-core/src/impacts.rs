//! LeSage & Pace (2009) Monte Carlo direct, indirect, and total impact decomposition for SAR and SDM.

use std::sync::OnceLock;

use crate::autocorr::resolve_threads;
use crate::error::{SpatialError, SpatialResult};
use crate::linalg::{
    kahan_sum, normal_two_sided_p, CholeskyDecomposition, ComplexEigenvalue, DenseLu, DenseMatrix,
    NeumaierAccumulator, WelfordStats,
};
use crate::logdet::{FillOrdering, LogDetEngine, LogDetMethod};
use crate::models::{SpatialMleResult, SpatialModelKind};
use crate::rng::derive_task_rng;
use crate::weights::SpatialWeights;

/// Trace computation strategy for `t_0(rho) = (1/n) tr((I - rho W)^{-1})` and `t_1(rho) = (1/n) tr((I - rho W)^{-1} W)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpactTraceMethod {
    /// Exact Sparse LU trace evaluation (recommended for parity verification and small/medium `n`).
    Exact,
    /// LeSage & Pace (2009, §4.6.2) precomputed power-series traces `T_m = (1/n) tr(W^m)` up to `order`.
    PowerSeries {
        /// Truncation order `Q` (default `100`).
        order: usize,
        /// Number of Rademacher Hutchinson probes `P` for `m >= 3` when `n > 500` (default `200`).
        probes: usize,
    },
}

impl Default for ImpactTraceMethod {
    fn default() -> Self {
        Self::PowerSeries {
            order: 100,
            probes: 200,
        }
    }
}

/// Configuration for LeSage & Pace (2009) Monte Carlo impact simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactsConfig {
    /// Number of accepted Monte Carlo parameter draws `B` (default `1_000`).
    pub draws: usize,
    /// Master deterministic 64-bit RNG seed.
    pub seed: u64,
    /// Two-sided percentile confidence level in `(0, 1)` (default `0.95`).
    pub conf_level: f64,
    /// Trace evaluation method (`Exact` vs. `PowerSeries`).
    pub trace_method: ImpactTraceMethod,
    /// Optional explicit intercept column index to exclude from impacts (`None` auto-detects constant column).
    pub intercept_col: Option<usize>,
    /// Maximum allowed fraction of draws rejected for violating the stationarity domain (default `0.5`).
    pub max_rejection_ratio: f64,
    /// Optional worker thread count for parallel Monte Carlo simulation.
    pub threads: Option<usize>,
}

impl Default for ImpactsConfig {
    fn default() -> Self {
        Self {
            draws: 1_000,
            seed: 42,
            conf_level: 0.95,
            trace_method: ImpactTraceMethod::default(),
            intercept_col: None,
            max_rejection_ratio: 0.5,
            threads: None,
        }
    }
}

/// Point estimate and Monte Carlo distribution summary for one impact component (Direct, Indirect, or Total).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactComponentStats {
    /// Point impact evaluated at the MLE `(beta_hat, theta_hat, rho_hat)`.
    pub point: f64,
    /// Simulated Monte Carlo mean across accepted draws.
    pub mc_mean: f64,
    /// Simulated Monte Carlo sample standard error (divisor `B - 1`).
    pub mc_std_error: f64,
    /// Simulated z-statistic (`point / mc_std_error`).
    pub z_stat: f64,
    /// Two-sided normal approximation p-value based on `z_stat`.
    pub p_value_normal: f64,
    /// Two-sided empirical Monte Carlo p-value `2 * min(P(draw <= 0), P(draw >= 0))`.
    pub p_value_empirical: f64,
    /// Lower confidence interval quantile `(1 - conf_level) / 2`.
    pub ci_lower: f64,
    /// Upper confidence interval quantile `1 - (1 - conf_level) / 2`.
    pub ci_upper: f64,
}

/// Complete direct, indirect (spillover), and total impact decomposition for one covariate.
#[derive(Debug, Clone, PartialEq)]
pub struct VariableImpact {
    /// Covariate name.
    pub name: String,
    /// Zero-based column index of this covariate in `X`.
    pub col_index: usize,
    /// Average direct impact `(1/n) tr(S_r(W))`.
    pub direct: ImpactComponentStats,
    /// Average indirect (spillover) impact `total - direct`.
    pub indirect: ImpactComponentStats,
    /// Average total impact `(1/n) 1^T S_r(W) 1`.
    pub total: ImpactComponentStats,
}

/// Complete LeSage & Pace (2009) impact decomposition output across all non-intercept covariates.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpactsResult {
    /// Model family (`Sar` or `Sdm`; SEM has zero spatial spillovers in `E[y | X]`).
    pub model_kind: SpatialModelKind,
    /// Number of accepted stationary Monte Carlo draws `B`.
    pub draws_accepted: usize,
    /// Number of candidate draws rejected for violating `(1/omega_min, 1/omega_max)`.
    pub draws_rejected: usize,
    /// Confidence interval level used for `ci_lower` and `ci_upper`.
    pub conf_level: f64,
    /// Impact summaries per non-intercept regressor.
    pub variables: Vec<VariableImpact>,
}

/// Precomputes normalized power-series traces `T_m = (1/n) tr(W^m)` for `m = 0..=order`.
///
/// Exact for `m = 0, 1, 2` (`T_0 = 1`, `T_1 = 0`, `T_2 = (1/n) sum w_{ij} w_{ji}`); exact sparse
/// traces for `n <= 500`, or parallel Hutchinson Rademacher for `n > 500`.
pub fn precompute_weight_traces(
    w: &SpatialWeights,
    order: usize,
    probes: usize,
    seed: u64,
    threads: Option<usize>,
) -> SpatialResult<Vec<f64>> {
    let n = w.n();
    let n_f = n as f64;
    let mut traces = vec![0.0_f64; order + 1];
    traces[0] = 1.0;
    if order >= 1 {
        traces[1] = 0.0;
    }
    if order >= 2 {
        traces[2] = w.trace_w2() / n_f;
    }
    if order < 3 {
        return Ok(traces);
    }

    let stride = order + 1;
    if n <= 500 {
        // Exact trace propagation for small/medium graphs using contiguous flat buffer & ping-pong SpMV.
        let num_threads = resolve_threads(threads, n);
        let cols_per_chunk = n.div_ceil(num_threads);
        let mut col_diags = vec![0.0_f64; n * stride];
        let mut thread_err: Option<SpatialError> = None;

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for (chunk_idx, chunk) in col_diags.chunks_mut(cols_per_chunk * stride).enumerate() {
                let start_j = chunk_idx * cols_per_chunk;
                handles.push(s.spawn(move || -> SpatialResult<()> {
                    let mut cur = vec![0.0_f64; n];
                    let mut next = vec![0.0_f64; n];
                    let local_cols = chunk.len() / stride;
                    for offset in 0..local_cols {
                        let j = start_j + offset;
                        cur.fill(0.0);
                        cur[j] = 1.0;
                        let row_out = &mut chunk[offset * stride..(offset + 1) * stride];
                        for (m, slot) in row_out.iter_mut().enumerate().skip(1) {
                            w.spmv_compensated_unchecked(&cur, &mut next);
                            std::mem::swap(&mut cur, &mut next);
                            if m >= 3 {
                                *slot = cur[j];
                            }
                        }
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
                                detail: "worker thread panicked during exact weight trace series"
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

        for m in 3..=order {
            let mut acc = NeumaierAccumulator::new();
            for j in 0..n {
                acc.add(col_diags[j * stride + m]);
            }
            traces[m] = acc.total() / n_f;
        }
        return Ok(traces);
    }

    if probes == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "probes",
            detail: "Hutchinson probes must be >= 1 for n > 500".to_string(),
        });
    }

    let n_blocks = probes.div_ceil(8);
    let num_threads = resolve_threads(threads, n_blocks);
    let blocks_per_chunk = n_blocks.div_ceil(num_threads);
    let probes_per_chunk = blocks_per_chunk * 8;
    let mut probe_rows = vec![0.0_f64; probes * stride];
    let mut thread_err: Option<SpatialError> = None;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        for (chunk_idx, chunk) in probe_rows.chunks_mut(probes_per_chunk * stride).enumerate() {
            let start_p = chunk_idx * probes_per_chunk;
            handles.push(s.spawn(move || -> SpatialResult<()> {
                let mut v0 = vec![[0.0_f64; 8]; n];
                let mut cur = vec![[0.0_f64; 8]; n];
                let mut next = vec![[0.0_f64; 8]; n];
                let local_probes = chunk.len() / stride;
                let mut offset = 0usize;
                while offset < local_probes {
                    let count = (local_probes - offset).min(8);
                    for lane in 0..count {
                        let mut rng = derive_task_rng(seed, (start_p + offset + lane) as u64);
                        for v_row in &mut v0 {
                            v_row[lane] = rng.next_rademacher();
                        }
                    }
                    if count < 8 {
                        for v_row in &mut v0 {
                            for v in &mut v_row[count..8] {
                                *v = 0.0;
                            }
                        }
                    }
                    cur.copy_from_slice(&v0);
                    for m in 1..=order {
                        w.spmv_fast_block8(&cur, &mut next);
                        std::mem::swap(&mut cur, &mut next);
                        if m >= 3 {
                            let mut acc = [NeumaierAccumulator::new(); 8];
                            for (vr, cr) in v0.iter().zip(cur.iter()) {
                                for lane in 0..count {
                                    acc[lane].add(vr[lane] * cr[lane]);
                                }
                            }
                            for lane in 0..count {
                                chunk[(offset + lane) * stride + m] = acc[lane].total();
                            }
                        }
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
                            detail: "worker thread panicked during Hutchinson power-series traces"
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

    let denom = n_f * (probes as f64);
    for m in 3..=order {
        let mut acc = NeumaierAccumulator::new();
        for p in 0..probes {
            acc.add(probe_rows[p * stride + m]);
        }
        traces[m] = acc.total() / denom;
    }

    Ok(traces)
}

enum ImpactTraceEvaluator {
    Eigen {
        eigenvalues: Vec<f64>,
        dense_w: Option<DenseMatrix>,
        w_ones: Vec<f64>,
        is_row_std_no_islands: bool,
    },
    ComplexEigen {
        eigenvalues: Vec<ComplexEigenvalue>,
        dense_w: Option<DenseMatrix>,
        w_ones: Vec<f64>,
        is_row_std_no_islands: bool,
    },
    PowerSeries {
        traces: Vec<f64>,
        ones_series: Option<Vec<f64>>,
        safe_abs_rho: f64,
        fallback_margin: f64,
        fallback_engine: OnceLock<LogDetEngine>,
        w_ones: Vec<f64>,
        is_row_std_no_islands: bool,
    },
    ExactSparseLu {
        engine: LogDetEngine,
        w_ones: Vec<f64>,
        is_row_std_no_islands: bool,
    },
}

fn solve_exact_u0_u1_dense(
    dense_w: &DenseMatrix,
    w_ones: &[f64],
    rho: f64,
) -> SpatialResult<(f64, f64)> {
    let n = dense_w.nrows();
    let n_f = n as f64;
    let w_slice = dense_w.as_slice();
    let mut a_data = vec![0.0_f64; n * n];
    for i in 0..n {
        let off = i * n;
        for j in 0..n {
            a_data[off + j] = -rho * w_slice[off + j];
        }
        a_data[off + i] += 1.0;
    }
    let a_mat = DenseMatrix::from_vec(n, n, a_data)?;
    let lu = DenseLu::compute(&a_mat)?;
    let ones = vec![1.0_f64; n];
    let u_sol = lu.solve(&ones)?;
    let v_sol = lu.solve(w_ones)?;
    Ok((kahan_sum(&u_sol) / n_f, kahan_sum(&v_sol) / n_f))
}

fn eval_exact_sparse_lu(
    engine: &LogDetEngine,
    w_ones: &[f64],
    is_row_std_no_islands: bool,
    threads: Option<usize>,
    rho: f64,
    w: &SpatialWeights,
) -> SpatialResult<(f64, f64, f64, f64)> {
    let n = w.n();
    let n_f = n as f64;
    let (_, lu) = engine.eval_exact_with_factors(rho)?;
    let num_threads = resolve_threads(threads, n.div_ceil(8));
    let blocks_per_thread = n.div_ceil(8).div_ceil(num_threads);
    let chunk_size = (blocks_per_thread * 8).max(8);
    let mut diags = vec![(0.0_f64, 0.0_f64); n];
    let mut thread_err: Option<SpatialError> = None;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        for (chunk_idx, chunk) in diags.chunks_mut(chunk_size).enumerate() {
            let start_k = chunk_idx * chunk_size;
            let lu_ref = &lu;
            handles.push(s.spawn(move || -> SpatialResult<()> {
                let mut work = vec![[0.0_f64; 8]; n];
                let mut z_block = vec![[0.0_f64; 8]; n];
                let chunk_len = chunk.len();
                let mut offset = 0usize;
                while offset < chunk_len {
                    let count = (chunk_len - offset).min(8);
                    let block_k = start_k + offset;
                    lu_ref.solve_unit_pivot_block8(block_k, count, &mut work, &mut z_block);
                    for lane in 0..count {
                        let old_j = lu_ref.sym_perm[lu_ref.row_perm[block_k + lane]];
                        let (cols, vals) = w.row(old_j)?;
                        let mut wz_jj = NeumaierAccumulator::new();
                        for (&c, &val) in cols.iter().zip(vals.iter()) {
                            wz_jj.add(val * z_block[c][lane]);
                        }
                        chunk[offset + lane] = (z_block[old_j][lane], wz_jj.total());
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
                            detail: "worker thread panicked during ExactSparseLu impact traces"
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

    let mut acc_t0 = NeumaierAccumulator::new();
    let mut acc_t1 = NeumaierAccumulator::new();
    for &(d0, d1) in &diags {
        acc_t0.add(d0);
        acc_t1.add(d1);
    }
    let t0 = acc_t0.total() / n_f;
    let t1 = acc_t1.total() / n_f;
    let (u0, u1) = if is_row_std_no_islands {
        let s = 1.0 / (1.0 - rho);
        (s, s)
    } else {
        let ones = vec![1.0_f64; n];
        let u_sol = lu.solve(&ones)?;
        let v_sol = lu.solve(w_ones)?;
        (kahan_sum(&u_sol) / n_f, kahan_sum(&v_sol) / n_f)
    };
    Ok((t0, t1, u0, u1))
}

impl ImpactTraceEvaluator {
    /// Returns `(t0(rho), t1(rho), u0(rho), u1(rho))` where:
    /// - `t0 = (1/n) tr(A^{-1})`, `t1 = (1/n) tr(A^{-1} W)`
    /// - `u0 = (1/n) 1^T A^{-1} 1`, `u1 = (1/n) 1^T A^{-1} W 1`
    fn eval_scalars(
        &self,
        rho: f64,
        w: &SpatialWeights,
        inner_threads: Option<usize>,
    ) -> SpatialResult<(f64, f64, f64, f64)> {
        let n = w.n();
        let n_f = n as f64;
        match self {
            Self::Eigen {
                eigenvalues,
                dense_w,
                w_ones,
                is_row_std_no_islands,
            } => {
                let mut t0_acc = NeumaierAccumulator::new();
                let mut t1_acc = NeumaierAccumulator::new();
                for &om in eigenvalues {
                    let inv = 1.0 / (1.0 - rho * om);
                    t0_acc.add(inv);
                    t1_acc.add(om * inv);
                }
                let t0 = t0_acc.total() / n_f;
                let t1 = t1_acc.total() / n_f;
                let (u0, u1) = if *is_row_std_no_islands {
                    let s = 1.0 / (1.0 - rho);
                    (s, s)
                } else if let Some(ref dw) = dense_w {
                    solve_exact_u0_u1_dense(dw, w_ones, rho)?
                } else {
                    let s = 1.0 / (1.0 - rho);
                    (s, s)
                };
                Ok((t0, t1, u0, u1))
            }
            Self::ComplexEigen {
                eigenvalues,
                dense_w,
                w_ones,
                is_row_std_no_islands,
            } => {
                // For each eigenvalue mu = a + i b, Re(1 / (1 - rho * mu)) = (1 - rho * a) / ((1 - rho * a)^2 + (rho * b)^2),
                // and Re(mu / (1 - rho * mu)) = (a - rho * (a^2 + b^2)) / ((1 - rho * a)^2 + (rho * b)^2).
                let mut t0_acc = NeumaierAccumulator::new();
                let mut t1_acc = NeumaierAccumulator::new();
                for ev in eigenvalues {
                    let one_minus_ra = 1.0 - rho * ev.re;
                    let rb = rho * ev.im;
                    let den = one_minus_ra * one_minus_ra + rb * rb;
                    t0_acc.add(one_minus_ra / den);
                    t1_acc.add((ev.re - rho * (ev.re * ev.re + ev.im * ev.im)) / den);
                }
                let t0 = t0_acc.total() / n_f;
                let t1 = t1_acc.total() / n_f;
                let (u0, u1) = if *is_row_std_no_islands {
                    let s = 1.0 / (1.0 - rho);
                    (s, s)
                } else if let Some(ref dw) = dense_w {
                    solve_exact_u0_u1_dense(dw, w_ones, rho)?
                } else {
                    let s = 1.0 / (1.0 - rho);
                    (s, s)
                };
                Ok((t0, t1, u0, u1))
            }
            Self::PowerSeries {
                traces,
                ones_series,
                safe_abs_rho,
                fallback_margin,
                fallback_engine,
                w_ones,
                is_row_std_no_islands,
            } => {
                if rho.abs() >= *safe_abs_rho {
                    let eng = if let Some(e) = fallback_engine.get() {
                        e
                    } else {
                        let built = LogDetEngine::prepare(
                            w,
                            LogDetMethod::SparseLu {
                                ordering: FillOrdering::MinimumDegree,
                                pivot_threshold: 0.1,
                            },
                            *fallback_margin,
                        )?;
                        let _ = fallback_engine.set(built);
                        fallback_engine
                            .get()
                            .ok_or_else(|| SpatialError::InvalidParameter {
                                name: "fallback_engine",
                                detail: "failed to initialize lazy Sparse LU fallback engine"
                                    .to_string(),
                            })?
                    };
                    return eval_exact_sparse_lu(
                        eng,
                        w_ones,
                        *is_row_std_no_islands,
                        inner_threads,
                        rho,
                        w,
                    );
                }
                let t0 = eval_horner_0(traces, rho);
                let t1 = eval_horner_1(traces, rho);
                let (u0, u1) = if *is_row_std_no_islands {
                    let s = 1.0 / (1.0 - rho);
                    (s, s)
                } else if let Some(ref us) = ones_series {
                    (eval_horner_0(us, rho), eval_horner_1(us, rho))
                } else {
                    let s = 1.0 / (1.0 - rho);
                    (s, s)
                };
                Ok((t0, t1, u0, u1))
            }
            Self::ExactSparseLu {
                engine,
                w_ones,
                is_row_std_no_islands,
            } => eval_exact_sparse_lu(
                engine,
                w_ones,
                *is_row_std_no_islands,
                inner_threads,
                rho,
                w,
            ),
        }
    }
}

#[inline]
fn eval_horner_0(series: &[f64], rho: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in series.iter().rev() {
        acc = acc * rho + c;
    }
    acc
}

#[inline]
fn eval_horner_1(series: &[f64], rho: f64) -> f64 {
    if series.len() <= 1 {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for &c in series[1..].iter().rev() {
        acc = acc * rho + c;
    }
    acc
}

fn precompute_ones_series(w: &SpatialWeights, order: usize) -> SpatialResult<Vec<f64>> {
    let n = w.n();
    let n_f = n as f64;
    let mut series = Vec::with_capacity(order + 1);
    let mut cur = vec![1.0_f64; n];
    let mut next = vec![0.0_f64; n];
    series.push(1.0);
    for _ in 1..=order {
        w.spmv_compensated_unchecked(&cur, &mut next);
        std::mem::swap(&mut cur, &mut next);
        series.push(kahan_sum(&cur) / n_f);
    }
    Ok(series)
}

/// Computes LeSage & Pace (2009) direct, indirect, and total impact point estimates and
/// parallel Monte Carlo inference for a fitted SAR or SDM model.
///
/// Returns `SpatialError::InvalidParameter` if called on a `SpatialModelKind::Sem` fit.
pub fn compute_impacts(
    fit: &SpatialMleResult,
    w: &SpatialWeights,
    config: &ImpactsConfig,
) -> SpatialResult<ImpactsResult> {
    if fit.kind == SpatialModelKind::Sem {
        return Err(SpatialError::InvalidParameter {
            name: "model_kind",
            detail: "LeSage-Pace spatial impacts are defined for SAR and SDM, not SEM".to_string(),
        });
    }
    if fit.n != w.n() {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("weights dimension n = {}", fit.n),
            actual: format!("weights dimension n = {}", w.n()),
        });
    }
    if config.draws < 2 {
        return Err(SpatialError::InvalidParameter {
            name: "draws",
            detail: format!(
                "Monte Carlo impacts require draws >= 2, got {}",
                config.draws
            ),
        });
    }
    if !config.conf_level.is_finite() || config.conf_level <= 0.0 || config.conf_level >= 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "conf_level",
            detail: format!(
                "conf_level must lie strictly in (0, 1), got {}",
                config.conf_level
            ),
        });
    }
    if !config.max_rejection_ratio.is_finite()
        || config.max_rejection_ratio <= 0.0
        || config.max_rejection_ratio >= 1.0
    {
        return Err(SpatialError::InvalidParameter {
            name: "max_rejection_ratio",
            detail: format!(
                "max_rejection_ratio must lie strictly in (0, 1), got {}",
                config.max_rejection_ratio
            ),
        });
    }

    if let Some(ic) = config.intercept_col {
        if ic >= fit.k_x {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("intercept_col < {}", fit.k_x),
                actual: format!("{ic}"),
            });
        }
    }

    // Identify non-intercept covariates and link SDM theta indices.
    let mut cov_specs: Vec<(usize, String, Option<usize>)> = Vec::new();
    for c in 0..fit.k_x {
        let is_intercept = match config.intercept_col {
            Some(ic) => c == ic,
            None => {
                fit.intercept_col == Some(c) || {
                    let nm = fit.betas[c].name.as_str();
                    nm.eq_ignore_ascii_case("intercept")
                        || nm.eq_ignore_ascii_case("(intercept)")
                        || nm.eq_ignore_ascii_case("const")
                }
            }
        };
        if is_intercept {
            continue;
        }
        let theta_pos = fit
            .durbin_col_indices
            .iter()
            .position(|&dc| dc == c)
            .map(|pos| fit.k_x + pos);
        cov_specs.push((c, fit.betas[c].name.clone(), theta_pos));
    }

    if cov_specs.is_empty() {
        return Err(SpatialError::InvalidParameter {
            name: "intercept_col",
            detail: "no non-intercept covariates available for impact decomposition".to_string(),
        });
    }

    // Extract parameter subvector psi = [beta..., theta..., rho] and its Cholesky covariance factor.
    let p_reg = fit.k_x + fit.k_wx;
    let p_sub = p_reg + 1;
    let mut psi_hat = Vec::with_capacity(p_sub);
    for b in &fit.betas {
        psi_hat.push(b.estimate);
    }
    for th in &fit.thetas {
        psi_hat.push(th.estimate);
    }
    psi_hat.push(fit.spatial_param);

    let mut sigma_psi = DenseMatrix::zeros(p_sub, p_sub)?;
    for i in 0..p_sub {
        for j in 0..p_sub {
            sigma_psi.set(i, j, fit.covariance.get(i, j)?)?;
        }
    }
    let chol = CholeskyDecomposition::compute(&sigma_psi)?;
    let l_mat = &chol.lower;

    let bounds = w.spectral_bounds()?;
    let summary = w.summary()?;
    let is_row_std_no_islands = summary.is_row_standardized && summary.island_count == 0;
    let avail_margin = (fit.spatial_param - bounds.rho_min).min(bounds.rho_max - fit.spatial_param);
    let margin = if avail_margin > 0.0 && avail_margin.is_finite() {
        1e-5_f64.min(0.25 * avail_margin).max(1e-12)
    } else {
        1e-5
    };
    let lo_rho = bounds.rho_min + margin;
    let hi_rho = bounds.rho_max - margin;

    // Select trace evaluator.
    let w_ones = if is_row_std_no_islands {
        Vec::new()
    } else {
        w.spmv(&vec![1.0_f64; w.n()])?
    };
    let evaluator = match config.trace_method {
        ImpactTraceMethod::Exact => {
            if w.n() <= 400 {
                if let Some(eigs) = w.cached_symmetric_eigenvalues()? {
                    let dense_w = if is_row_std_no_islands {
                        None
                    } else {
                        Some(w.to_dense()?)
                    };
                    ImpactTraceEvaluator::Eigen {
                        eigenvalues: eigs,
                        dense_w,
                        w_ones,
                        is_row_std_no_islands,
                    }
                } else if let Some(eigs) = w.cached_complex_eigenvalues()? {
                    let dense_w = if is_row_std_no_islands {
                        None
                    } else {
                        Some(w.to_dense()?)
                    };
                    ImpactTraceEvaluator::ComplexEigen {
                        eigenvalues: eigs,
                        dense_w,
                        w_ones,
                        is_row_std_no_islands,
                    }
                } else {
                    let engine = LogDetEngine::prepare(
                        w,
                        LogDetMethod::SparseLu {
                            ordering: FillOrdering::MinimumDegree,
                            pivot_threshold: 0.1,
                        },
                        margin,
                    )?;
                    ImpactTraceEvaluator::ExactSparseLu {
                        engine,
                        w_ones,
                        is_row_std_no_islands,
                    }
                }
            } else {
                let engine = LogDetEngine::prepare(
                    w,
                    LogDetMethod::SparseLu {
                        ordering: FillOrdering::MinimumDegree,
                        pivot_threshold: 0.1,
                    },
                    margin,
                )?;
                ImpactTraceEvaluator::ExactSparseLu {
                    engine,
                    w_ones,
                    is_row_std_no_islands,
                }
            }
        }
        ImpactTraceMethod::PowerSeries { order, probes } => {
            let mut spec_radius = bounds
                .omega_max
                .abs()
                .max(bounds.omega_min.abs())
                .max(1e-12);
            if w.has_negative_weights() {
                spec_radius = spec_radius.max(w.norm_inf());
            }
            let safe_abs_rho = 0.92 / spec_radius;
            let eff_order = if fit.spatial_param.abs() * spec_radius > 0.85 {
                order.max(200)
            } else {
                order.max(2)
            };
            let traces = precompute_weight_traces(
                w,
                eff_order,
                probes,
                config.seed ^ 0x517C_C1B7_2722_0A95,
                config.threads,
            )?;
            let ones_series = if is_row_std_no_islands {
                None
            } else {
                Some(precompute_ones_series(w, eff_order)?)
            };
            ImpactTraceEvaluator::PowerSeries {
                traces,
                ones_series,
                safe_abs_rho,
                fallback_margin: margin,
                fallback_engine: OnceLock::new(),
                w_ones,
                is_row_std_no_islands,
            }
        }
    };

    // Point estimates at MLE psi_hat.
    let (t0_hat, t1_hat, u0_hat, u1_hat) =
        evaluator.eval_scalars(fit.spatial_param, w, config.threads)?;
    let num_vars = cov_specs.len();
    let mut point_direct = Vec::with_capacity(num_vars);
    let mut point_indirect = Vec::with_capacity(num_vars);
    let mut point_total = Vec::with_capacity(num_vars);

    for &(beta_idx, _, theta_opt) in &cov_specs {
        let beta_r = psi_hat[beta_idx];
        let theta_r = theta_opt.map_or(0.0, |ti| psi_hat[ti]);
        let direct = beta_r * t0_hat + theta_r * t1_hat;
        let total = beta_r * u0_hat + theta_r * u1_hat;
        let indirect = total - direct;
        point_direct.push(direct);
        point_indirect.push(indirect);
        point_total.push(total);
    }

    // Parallel deterministic Monte Carlo simulation across `B = config.draws` draws using flat contiguous storage.
    let b_draws = config.draws;
    let num_threads = resolve_threads(config.threads, b_draws);
    let draws_per_chunk = b_draws.div_ceil(num_threads);
    let draw_stride = num_vars * 3;

    let mut rejected_counts = vec![0usize; b_draws];
    let mut flat_impacts = vec![0.0_f64; b_draws * draw_stride];
    let mut thread_err: Option<SpatialError> = None;

    let psi_hat_ref = &psi_hat;
    let l_slice = l_mat.as_slice();
    let cov_specs_ref = &cov_specs;
    let eval_ref = &evaluator;
    let seed = config.seed;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        let mut rej_chunks = rejected_counts.chunks_mut(draws_per_chunk);
        let mut imp_chunks = flat_impacts.chunks_mut(draws_per_chunk * draw_stride);
        let mut chunk_idx = 0usize;
        while let (Some(r_chunk), Some(i_chunk)) = (rej_chunks.next(), imp_chunks.next()) {
            let start_b = chunk_idx * draws_per_chunk;
            chunk_idx += 1;
            handles.push(s.spawn(move || -> SpatialResult<()> {
                let mut z = vec![0.0_f64; p_sub];
                let mut psi_draw = vec![0.0_f64; p_sub];
                for (offset, rej_slot) in r_chunk.iter_mut().enumerate() {
                    let draw_id = (start_b + offset) as u64;
                    let mut rng = derive_task_rng(seed, draw_id);
                    let mut rejected_here = 0usize;
                    let mut accepted = false;
                    for _attempt in 0..200 {
                        for zi in &mut z {
                            *zi = rng.next_standard_normal();
                        }
                        for r in 0..p_sub {
                            let mut sum = psi_hat_ref[r];
                            let row_off = r * p_sub;
                            for c in 0..=r {
                                sum += l_slice[row_off + c] * z[c];
                            }
                            psi_draw[r] = sum;
                        }
                        let rho_b = psi_draw[p_reg];
                        if rho_b > lo_rho && rho_b < hi_rho {
                            accepted = true;
                            break;
                        }
                        rejected_here += 1;
                    }
                    if !accepted {
                        return Err(SpatialError::StationarityRejectionExceeded {
                            rejected: rejected_here,
                            attempts: rejected_here,
                        });
                    }
                    let rho_b = psi_draw[p_reg];
                    let (t0, t1, u0, u1) = eval_ref.eval_scalars(rho_b, w, Some(1))?;
                    let out_slice = &mut i_chunk[offset * draw_stride..(offset + 1) * draw_stride];
                    for (v_idx, &(beta_idx, _, theta_opt)) in cov_specs_ref.iter().enumerate() {
                        let beta_r = psi_draw[beta_idx];
                        let theta_r = theta_opt.map_or(0.0, |ti| psi_draw[ti]);
                        let direct = beta_r * t0 + theta_r * t1;
                        let total = beta_r * u0 + theta_r * u1;
                        let indirect = total - direct;
                        let base = v_idx * 3;
                        out_slice[base] = direct;
                        out_slice[base + 1] = indirect;
                        out_slice[base + 2] = total;
                    }
                    *rej_slot = rejected_here;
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
                            detail: "worker thread panicked during Monte Carlo impacts".to_string(),
                        });
                    }
                }
            }
        }
    });
    if let Some(err) = thread_err {
        return Err(err);
    }

    let draws_rejected: usize = rejected_counts.iter().sum();
    let total_attempts = b_draws + draws_rejected;
    if (draws_rejected as f64) / (total_attempts as f64) > config.max_rejection_ratio {
        return Err(SpatialError::StationarityRejectionExceeded {
            rejected: draws_rejected,
            attempts: total_attempts,
        });
    }

    let alpha_half = 0.5 * (1.0 - config.conf_level);
    let mut variables = Vec::with_capacity(num_vars);
    let mut dir_draws = vec![0.0_f64; b_draws];
    let mut ind_draws = vec![0.0_f64; b_draws];
    let mut tot_draws = vec![0.0_f64; b_draws];
    for (v_idx, &(col_index, ref name, _)) in cov_specs.iter().enumerate() {
        let base = v_idx * 3;
        for b in 0..b_draws {
            let off = b * draw_stride + base;
            dir_draws[b] = flat_impacts[off];
            ind_draws[b] = flat_impacts[off + 1];
            tot_draws[b] = flat_impacts[off + 2];
        }

        variables.push(VariableImpact {
            name: name.clone(),
            col_index,
            direct: summarize_component(point_direct[v_idx], &mut dir_draws, alpha_half)?,
            indirect: summarize_component(point_indirect[v_idx], &mut ind_draws, alpha_half)?,
            total: summarize_component(point_total[v_idx], &mut tot_draws, alpha_half)?,
        });
    }

    Ok(ImpactsResult {
        model_kind: fit.kind,
        draws_accepted: b_draws,
        draws_rejected,
        conf_level: config.conf_level,
        variables,
    })
}

fn summarize_component(
    point: f64,
    draws: &mut [f64],
    alpha_half: f64,
) -> SpatialResult<ImpactComponentStats> {
    let mut stats = WelfordStats::new();
    let mut le_zero = 0usize;
    let mut ge_zero = 0usize;
    for &v in draws.iter() {
        stats.push(v);
        if v <= 0.0 {
            le_zero += 1;
        }
        if v >= 0.0 {
            ge_zero += 1;
        }
    }
    let mc_mean = stats.mean();
    let mc_std_error = stats.variance_sample().unwrap_or(0.0).max(0.0).sqrt();
    let (z_stat, p_value_normal) = if mc_std_error > 0.0 {
        let z = point / mc_std_error;
        (z, normal_two_sided_p(z)?)
    } else {
        (0.0, 1.0)
    };
    let bf = draws.len() as f64;
    let p_value_empirical = (2.0 * ((le_zero.min(ge_zero) as f64) / bf)).min(1.0);

    draws.sort_by(f64::total_cmp);
    let ci_lower = percentile_linear(draws, alpha_half);
    let ci_upper = percentile_linear(draws, 1.0 - alpha_half);

    Ok(ImpactComponentStats {
        point,
        mc_mean,
        mc_std_error,
        z_stat,
        p_value_normal,
        p_value_empirical,
        ci_lower,
        ci_upper,
    })
}

fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}
