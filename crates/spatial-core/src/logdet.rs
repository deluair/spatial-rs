//! Sparse log-determinant engine for `ln det(I_n - rho * W)`.
//!
//! Supports exact Gilbert-Peierls Sparse LU with fill-reducing ordering, Pace & Barry (1997)
//! parallel grid interpolation with exact LU polishing, exact Ord (1975) symmetric eigenvalues,
//! and Barry & Pace (1999) Monte Carlo Hutchinson power-series traces.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::autocorr::resolve_threads;
use crate::error::{SpatialError, SpatialResult};
use crate::linalg::{
    kahan_dot, minimum_degree_ordering, reverse_cuthill_mckee, sparse_lu_factorize_static_diag,
    sparse_lu_log_det_static_diag, sparse_lu_log_det_with_workspace, CscMatrix,
    NeumaierAccumulator, SparseLuFactors, SparseLuWorkspace, StaticDiagLuPattern,
};
use crate::rng::derive_task_rng;
use crate::weights::{SpatialWeights, SpectralBounds};

/// Symmetric fill-reducing ordering strategy applied to `pattern(W + W^T)` prior to Sparse LU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillOrdering {
    /// Reverse Cuthill-McKee bandwidth-reducing ordering.
    ReverseCuthillMckee,
    /// Greedy Minimum Degree fill-reducing ordering.
    MinimumDegree,
    /// Natural input ordering (no permutation).
    Natural,
}

/// Knot distribution for the Pace & Barry (1997) grid interpolant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridNodeSpacing {
    /// Chebyshev-Lobatto nodes clustering near the steep boundary asymptotes.
    ChebyshevLobatto,
    /// Equally spaced Pace & Barry (1997) grid knots.
    Uniform,
}

/// Algorithm used to evaluate `ln det(I_n - rho * W)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LogDetMethod {
    /// Exact Gilbert-Peierls Sparse LU factorization at every query point.
    SparseLu {
        /// Symmetric fill-reducing permutation strategy.
        ordering: FillOrdering,
        /// Partial pivoting threshold in `(0.0, 1.0]` (`1.0` = full partial pivoting).
        pivot_threshold: f64,
    },
    /// Pace & Barry (1997) parallel Sparse-LU grid + natural cubic spline with optional exact LU polish.
    PaceBarryGrid {
        /// Number of interpolation knots across the valid parameter interval (default `41`).
        knots: usize,
        /// Knot spacing rule (`ChebyshevLobatto` or `Uniform`).
        spacing: GridNodeSpacing,
        /// Fill-reducing ordering used for each knot's Sparse LU factorization.
        ordering: FillOrdering,
        /// Partial pivoting threshold in `(0.0, 1.0]`.
        pivot_threshold: f64,
        /// Whether to polish the optimum with exact Sparse LU evaluations.
        polish_exact: bool,
        /// Optional worker thread count for parallel knot evaluation.
        threads: Option<usize>,
    },
    /// Exact Ord (1975) eigenvalue summation for similarity-symmetric `W = D^{-1} A` (`A = A^T`).
    ExactEigen,
    /// Barry & Pace (1999) / LeSage & Pace (2009) Monte Carlo power-series trace approximation.
    MonteCarloTrace {
        /// Polynomial truncation order `Q` (default `100`).
        order: usize,
        /// Number of Rademacher Hutchinson probe vectors `P` (default `200`).
        probes: usize,
        /// Deterministic master seed.
        seed: u64,
        /// Optional worker thread count.
        threads: Option<usize>,
    },
}

impl Default for LogDetMethod {
    fn default() -> Self {
        Self::PaceBarryGrid {
            knots: 41,
            spacing: GridNodeSpacing::ChebyshevLobatto,
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads: None,
        }
    }
}

/// Result of a single log-determinant evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogDetEvaluation {
    /// Evaluated autoregressive parameter (`rho` or `lambda`).
    pub parameter: f64,
    /// Value of `ln det(I_n - parameter * W)`.
    pub log_det: f64,
    /// Whether the value was produced by an exact method (Sparse LU or ExactEigen) vs. interpolation/MC.
    pub exact: bool,
}

/// Natural cubic spline coefficients over strictly ascending knots `(x_m, y_m)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CubicSpline1D {
    /// Strictly ascending knot coordinates.
    pub knots: Vec<f64>,
    /// Function values at knots (`a` coefficients).
    pub a: Vec<f64>,
    /// Linear spline coefficients (`b`).
    pub b: Vec<f64>,
    /// Quadratic spline coefficients (`c`).
    pub c: Vec<f64>,
    /// Cubic spline coefficients (`d`).
    pub d: Vec<f64>,
}

impl CubicSpline1D {
    /// Fits a natural cubic spline (`S''(x_0) = S''(x_{q-1}) = 0`) via the Thomas tridiagonal solver.
    pub fn fit(knots: Vec<f64>, values: Vec<f64>) -> SpatialResult<Self> {
        let q = knots.len();
        if q < 2 {
            return Err(SpatialError::InvalidParameter {
                name: "knots",
                detail: format!("cubic spline requires at least 2 knots, got {q}"),
            });
        }
        if values.len() != q {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("{q} spline values"),
                actual: format!("{} spline values", values.len()),
            });
        }
        for i in 0..q {
            if !knots[i].is_finite() || !values[i].is_finite() {
                return Err(SpatialError::NonFiniteInput {
                    context: "CubicSpline1D::fit",
                });
            }
            if i > 0 && knots[i] <= knots[i - 1] {
                return Err(SpatialError::InvalidParameter {
                    name: "knots",
                    detail: format!(
                        "spline knots must be strictly ascending: knots[{}]={} >= knots[{}]={}",
                        i - 1,
                        knots[i - 1],
                        i,
                        knots[i]
                    ),
                });
            }
        }

        let m = q - 1;
        let h: Vec<f64> = (0..m).map(|i| knots[i + 1] - knots[i]).collect();

        let mut c = vec![0.0_f64; q];
        if q >= 3 {
            // Solve symmetric positive definite tridiagonal system for interior c[1..q-1].
            let inner = q - 2;
            let mut diag = vec![0.0_f64; inner];
            let mut sub = vec![0.0_f64; inner];
            let mut sup = vec![0.0_f64; inner];
            let mut rhs = vec![0.0_f64; inner];

            for i in 1..m {
                let row = i - 1;
                sub[row] = h[i - 1];
                diag[row] = 2.0 * (h[i - 1] + h[i]);
                sup[row] = h[i];
                rhs[row] = 3.0
                    * ((values[i + 1] - values[i]) / h[i] - (values[i] - values[i - 1]) / h[i - 1]);
            }

            // Thomas forward elimination.
            for row in 1..inner {
                let factor = sub[row] / diag[row - 1];
                diag[row] -= factor * sup[row - 1];
                rhs[row] -= factor * rhs[row - 1];
            }

            // Back substitution.
            c[inner] = rhs[inner - 1] / diag[inner - 1];
            for row in (0..(inner - 1)).rev() {
                c[row + 1] = (rhs[row] - sup[row] * c[row + 2]) / diag[row];
            }
        }

        let mut b = vec![0.0_f64; m];
        let mut d = vec![0.0_f64; m];
        for i in 0..m {
            b[i] = (values[i + 1] - values[i]) / h[i] - h[i] * (2.0 * c[i] + c[i + 1]) / 3.0;
            d[i] = (c[i + 1] - c[i]) / (3.0 * h[i]);
        }

        Ok(Self {
            knots,
            a: values,
            b,
            c,
            d,
        })
    }

    /// Evaluates the fitted cubic spline at `x` inside `[knots[0], knots[last]]`.
    pub fn eval(&self, x: f64) -> SpatialResult<f64> {
        if !x.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "CubicSpline1D::eval",
            });
        }
        let lo = self.knots[0];
        let hi = self.knots[self.knots.len() - 1];
        let tol = 1e-12 * (hi - lo).max(1.0);
        if x < lo - tol || x > hi + tol {
            return Err(SpatialError::InvalidParameter {
                name: "x",
                detail: format!("spline query {x} outside knot range [{lo}, {hi}]"),
            });
        }
        let xc = x.clamp(lo, hi);
        let pos = self.knots.partition_point(|&k| k <= xc);
        let seg = pos.saturating_sub(1).min(self.knots.len() - 2);
        let dx = xc - self.knots[seg];
        Ok(self.a[seg] + dx * (self.b[seg] + dx * (self.c[seg] + dx * self.d[seg])))
    }
}

/// Precomputed CSC sparsity template for `Q (I_n - rho * W) Q^T` enabling zero-allocation updates.
#[derive(Debug, Clone)]
struct ShiftedCscTemplate {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    base_vals: Vec<f64>,
    diag_pos: Vec<usize>,
    max_w_col_abs_sum: f64,
}

impl ShiftedCscTemplate {
    fn from_permuted_w(permuted_w: &CscMatrix) -> Self {
        let n = permuted_w.ncols;
        let nnz_out = permuted_w.values.len() + n;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(nnz_out);
        let mut base_vals = Vec::with_capacity(nnz_out);
        let mut diag_pos = vec![0usize; n];
        let mut max_w_col_abs_sum = 0.0_f64;
        col_ptr.push(0);

        for (j, dpos_slot) in diag_pos.iter_mut().enumerate() {
            let start = permuted_w.col_ptr[j];
            let end = permuted_w.col_ptr[j + 1];
            let mut diag_inserted = false;
            let mut col_abs = 0.0_f64;
            for idx in start..end {
                let r = permuted_w.row_idx[idx];
                if !diag_inserted && r > j {
                    *dpos_slot = row_idx.len();
                    row_idx.push(j);
                    base_vals.push(0.0);
                    diag_inserted = true;
                }
                let v = permuted_w.values[idx];
                col_abs += v.abs();
                row_idx.push(r);
                base_vals.push(v);
            }
            if col_abs > max_w_col_abs_sum {
                max_w_col_abs_sum = col_abs;
            }
            if !diag_inserted {
                *dpos_slot = row_idx.len();
                row_idx.push(j);
                base_vals.push(0.0);
            }
            col_ptr.push(row_idx.len());
        }

        Self {
            n,
            col_ptr,
            row_idx,
            base_vals,
            diag_pos,
            max_w_col_abs_sum,
        }
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.base_vals.len()
    }

    #[inline]
    fn fill_values(&self, rho: f64, vals_buf: &mut [f64]) {
        let neg_rho = -rho;
        let (d_chunks, d_rem) = vals_buf.as_chunks_mut::<4>();
        let (s_chunks, s_rem) = self.base_vals.as_chunks::<4>();
        for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
            dc[0] = neg_rho * sc[0];
            dc[1] = neg_rho * sc[1];
            dc[2] = neg_rho * sc[2];
            dc[3] = neg_rho * sc[3];
        }
        for (d, &s) in d_rem.iter_mut().zip(s_rem.iter()) {
            *d = neg_rho * s;
        }
        for &pos in &self.diag_pos {
            vals_buf[pos] = 1.0;
        }
    }
}

/// Preprocessed state backing repeated `ln det(I_n - rho * W)` evaluations during MLE optimization.
#[derive(Debug, Clone)]
pub struct LogDetEngine {
    n: usize,
    method: LogDetMethod,
    bounds: SpectralBounds,
    sym_perm: Vec<usize>,
    permuted_w_csc: Option<CscMatrix>,
    shifted_template: ShiftedCscTemplate,
    static_diag_pat: Option<StaticDiagLuPattern>,
    spline: Option<CubicSpline1D>,
    spline_subtract_left_pole: bool,
    spline_subtract_right_pole: bool,
    eigenvalues: Option<Vec<f64>>,
    trace_series: Option<Vec<f64>>,
}

#[inline]
fn boundary_pole_term(
    x: f64,
    bounds: SpectralBounds,
    subtract_left: bool,
    subtract_right: bool,
) -> f64 {
    let mut pole = 0.0_f64;
    if subtract_right {
        pole += (-x / bounds.rho_max).ln_1p();
    }
    if subtract_left {
        pole += (-x / bounds.rho_min).ln_1p();
    }
    pole
}

impl LogDetEngine {
    /// Prepares a `LogDetEngine` for `w` using `method` (computing fill-reducing ordering,
    /// spectral bounds, and any grid spline, eigenvalues, or trace series once up front).
    pub fn prepare(
        w: &SpatialWeights,
        method: LogDetMethod,
        boundary_margin: f64,
    ) -> SpatialResult<Self> {
        if !boundary_margin.is_finite() || boundary_margin <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "boundary_margin",
                detail: format!("boundary_margin must be finite and > 0, got {boundary_margin}"),
            });
        }

        let n = w.n();
        let bounds = w.spectral_bounds()?;
        let lo = bounds.rho_min + boundary_margin;
        let hi = bounds.rho_max - boundary_margin;
        if lo >= hi {
            return Err(SpatialError::InvalidParameter {
                name: "boundary_margin",
                detail: format!(
                    "boundary_margin {boundary_margin} leaves empty interval inside ({}, {})",
                    bounds.rho_min, bounds.rho_max
                ),
            });
        }

        let ordering = match method {
            LogDetMethod::SparseLu { ordering, .. }
            | LogDetMethod::PaceBarryGrid { ordering, .. } => ordering,
            LogDetMethod::ExactEigen | LogDetMethod::MonteCarloTrace { .. } => {
                FillOrdering::ReverseCuthillMckee
            }
        };

        let sym_perm = match ordering {
            FillOrdering::Natural => (0..n).collect(),
            FillOrdering::ReverseCuthillMckee => {
                let (adj_ptr, adj_idx) = w.undirected_pattern();
                reverse_cuthill_mckee(n, &adj_ptr, &adj_idx)?
            }
            FillOrdering::MinimumDegree => {
                let (adj_ptr, adj_idx) = w.undirected_pattern();
                minimum_degree_ordering(n, &adj_ptr, &adj_idx)?
            }
        };
        let permuted_w_csc = w.to_permuted_csc(&sym_perm)?;
        let shifted_template = ShiftedCscTemplate::from_permuted_w(&permuted_w_csc);
        let static_diag_pat = if matches!(
            method,
            LogDetMethod::SparseLu { .. } | LogDetMethod::PaceBarryGrid { .. }
        ) {
            const MAX_STATIC_LU_NNZ: usize = 4_000_000;
            StaticDiagLuPattern::build_from_permuted_w(&permuted_w_csc, MAX_STATIC_LU_NNZ)
        } else {
            None
        };

        let mut spline = None;
        let mut spline_subtract_left_pole = false;
        let mut spline_subtract_right_pole = false;
        let mut eigenvalues = None;
        let mut trace_series = None;

        match method {
            LogDetMethod::SparseLu {
                pivot_threshold, ..
            } => {
                validate_pivot_threshold(pivot_threshold)?;
            }
            LogDetMethod::PaceBarryGrid {
                knots,
                spacing,
                pivot_threshold,
                threads,
                ..
            } => {
                if knots < 3 {
                    return Err(SpatialError::InvalidParameter {
                        name: "knots",
                        detail: format!("PaceBarryGrid requires at least 3 knots, got {knots}"),
                    });
                }
                validate_pivot_threshold(pivot_threshold)?;

                let mut xs = Vec::with_capacity(knots);
                let mid = 0.5 * (lo + hi);
                let half = 0.5 * (hi - lo);
                for m in 0..knots {
                    let x = match spacing {
                        GridNodeSpacing::Uniform => {
                            lo + (hi - lo) * (m as f64) / ((knots - 1) as f64)
                        }
                        GridNodeSpacing::ChebyshevLobatto => {
                            let theta = std::f64::consts::PI * (m as f64) / ((knots - 1) as f64);
                            mid - half * theta.cos()
                        }
                    };
                    xs.push(x);
                }
                // Guarantee exact endpoints without cosine rounding drift.
                xs[0] = lo;
                xs[knots - 1] = hi;

                let mut ys = vec![0.0_f64; knots];
                let num_threads = resolve_threads(threads, knots);
                let tmpl_ref = &shifted_template;
                let w_csc_ref = &permuted_w_csc;
                let static_pat_ref = static_diag_pat.as_ref();
                let xs_ref = &xs;
                let base_nnz = tmpl_ref.nnz();
                let next_knot = AtomicUsize::new(0);
                let next_knot_ref = &next_knot;

                let mut thread_err: Option<SpatialError> = None;
                let mut collected: Vec<Vec<(usize, f64)>> = Vec::with_capacity(num_threads);
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(num_threads);
                    for _ in 0..num_threads {
                        handles.push(s.spawn(move || -> SpatialResult<Vec<(usize, f64)>> {
                            let mut ws = SparseLuWorkspace::new(n, base_nnz);
                            let mut vals_buf = vec![0.0_f64; base_nnz];
                            let mut local = Vec::with_capacity(knots.div_ceil(num_threads) + 2);
                            loop {
                                let m = next_knot_ref.fetch_add(1, Ordering::Relaxed);
                                if m >= knots {
                                    break;
                                }
                                let rho = xs_ref[m];
                                if rho == 0.0 {
                                    local.push((m, 0.0));
                                    continue;
                                }
                                if let Some(pat) = static_pat_ref {
                                    if let Some(ld) = sparse_lu_log_det_static_diag(
                                        w_csc_ref,
                                        tmpl_ref.max_w_col_abs_sum,
                                        pat,
                                        pivot_threshold,
                                        rho,
                                        &mut ws,
                                    )? {
                                        local.push((m, ld));
                                        continue;
                                    }
                                }
                                tmpl_ref.fill_values(rho, &mut vals_buf);
                                let ld = sparse_lu_log_det_with_workspace(
                                    tmpl_ref.n,
                                    &tmpl_ref.col_ptr,
                                    &tmpl_ref.row_idx,
                                    &vals_buf,
                                    pivot_threshold,
                                    rho,
                                    &mut ws,
                                )?;
                                local.push((m, ld));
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
                                        detail: "worker thread panicked during Pace-Barry grid LU"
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
                    for (m, val) in local {
                        ys[m] = val;
                    }
                }

                // Subtract known logarithmic boundary singularities before fitting the cubic spline
                // so extreme curvature near 1/omega_max and 1/omega_min does not cause interior ringing.
                spline_subtract_right_pole = true;
                spline_subtract_left_pole = bounds.is_exact;
                for m in 0..knots {
                    ys[m] -= boundary_pole_term(
                        xs[m],
                        bounds,
                        spline_subtract_left_pole,
                        spline_subtract_right_pole,
                    );
                }

                spline = Some(CubicSpline1D::fit(xs, ys)?);
            }
            LogDetMethod::ExactEigen => {
                let Some(eigs) = w.cached_symmetric_eigenvalues()? else {
                    return Err(SpatialError::InvalidParameter {
                        name: "logdet_method",
                        detail:
                            "ExactEigen requires W to be similarity-equivalent to a symmetric matrix"
                                .to_string(),
                    });
                };
                eigenvalues = Some(eigs);
            }
            LogDetMethod::MonteCarloTrace {
                order,
                probes,
                seed,
                threads,
            } => {
                if order < 2 {
                    return Err(SpatialError::InvalidParameter {
                        name: "order",
                        detail: format!("MonteCarloTrace order must be >= 2, got {order}"),
                    });
                }
                if probes == 0 {
                    return Err(SpatialError::InvalidParameter {
                        name: "probes",
                        detail: "MonteCarloTrace probes must be >= 1".to_string(),
                    });
                }
                let traces = compute_unnormalized_mc_traces(w, order, probes, seed, threads)?;
                trace_series = Some(traces);
            }
        }

        Ok(Self {
            n,
            method,
            bounds,
            sym_perm,
            permuted_w_csc: Some(permuted_w_csc),
            shifted_template,
            static_diag_pat,
            spline,
            spline_subtract_left_pole,
            spline_subtract_right_pole,
            eigenvalues,
            trace_series,
        })
    }

    /// Returns the spatial dimension `n`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Returns the active `LogDetMethod`.
    #[must_use]
    pub const fn method(&self) -> LogDetMethod {
        self.method
    }

    /// Returns the spectral bounds and valid open parameter interval `(rho_min, rho_max)`.
    #[must_use]
    pub const fn domain_bounds(&self) -> SpectralBounds {
        self.bounds
    }

    /// Returns the symmetric fill-reducing permutation `Q` (if computed).
    #[must_use]
    pub fn sym_perm(&self) -> &[usize] {
        &self.sym_perm
    }

    /// Returns exact eigenvalues when prepared with `LogDetMethod::ExactEigen`.
    #[must_use]
    pub(crate) fn exact_eigenvalues(&self) -> Option<&[f64]> {
        self.eigenvalues.as_deref()
    }

    /// Returns the active pivot threshold for exact Sparse LU factorizations.
    #[must_use]
    fn pivot_threshold(&self) -> f64 {
        match self.method {
            LogDetMethod::SparseLu {
                pivot_threshold, ..
            }
            | LogDetMethod::PaceBarryGrid {
                pivot_threshold, ..
            } => pivot_threshold,
            LogDetMethod::ExactEigen | LogDetMethod::MonteCarloTrace { .. } => 0.1,
        }
    }

    /// Evaluates `ln det(I_n - parameter * W)` using the configured engine backend.
    pub fn eval(&self, parameter: f64) -> SpatialResult<LogDetEvaluation> {
        if !parameter.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "LogDetEngine::eval",
            });
        }
        if parameter <= self.bounds.rho_min || parameter >= self.bounds.rho_max {
            return Err(SpatialError::NonInvertibleSpatialMatrix {
                parameter,
                detail: format!(
                    "parameter outside open eigenvalue domain ({}, {})",
                    self.bounds.rho_min, self.bounds.rho_max
                ),
            });
        }
        if parameter == 0.0 {
            return Ok(LogDetEvaluation {
                parameter: 0.0,
                log_det: 0.0,
                exact: true,
            });
        }

        match self.method {
            LogDetMethod::SparseLu { .. } => {
                let log_det = self.eval_exact_scalar(parameter)?;
                Ok(LogDetEvaluation {
                    parameter,
                    log_det,
                    exact: true,
                })
            }
            LogDetMethod::PaceBarryGrid { .. } => {
                if let Some(ref sp) = self.spline {
                    if let Ok(val) = sp.eval(parameter) {
                        let pole = boundary_pole_term(
                            parameter,
                            self.bounds,
                            self.spline_subtract_left_pole,
                            self.spline_subtract_right_pole,
                        );
                        return Ok(LogDetEvaluation {
                            parameter,
                            log_det: val + pole,
                            exact: false,
                        });
                    }
                }
                let log_det = self.eval_exact_scalar(parameter)?;
                Ok(LogDetEvaluation {
                    parameter,
                    log_det,
                    exact: true,
                })
            }
            LogDetMethod::ExactEigen => {
                let eigs =
                    self.eigenvalues
                        .as_ref()
                        .ok_or_else(|| SpatialError::InvalidParameter {
                            name: "eigenvalues",
                            detail: "ExactEigen engine missing precomputed eigenvalues".to_string(),
                        })?;
                let mut acc = NeumaierAccumulator::new();
                for &w_i in eigs {
                    let factor = 1.0 - parameter * w_i;
                    if factor <= 0.0 || !factor.is_finite() {
                        return Err(SpatialError::NonInvertibleSpatialMatrix {
                            parameter,
                            detail: format!("1 - parameter * omega_i = {factor} <= 0"),
                        });
                    }
                    acc.add(factor.ln());
                }
                Ok(LogDetEvaluation {
                    parameter,
                    log_det: acc.total(),
                    exact: true,
                })
            }
            LogDetMethod::MonteCarloTrace { .. } => {
                // Mercator power series -sum (rho^m / m) tr(W^m) converges only for |rho| < 1 / rho_spec(W).
                // When |parameter| approaches or exceeds the spectral convergence radius (e.g., negative rho < -1
                // inside (1/omega_min, 1/omega_max)), fall back cleanly to exact Sparse LU instead of diverging.
                let spec_radius = self
                    .bounds
                    .omega_max
                    .abs()
                    .max(self.bounds.omega_min.abs())
                    .max(1e-12);
                if parameter.abs() * spec_radius >= 0.95 {
                    let log_det = self.eval_exact_scalar(parameter)?;
                    return Ok(LogDetEvaluation {
                        parameter,
                        log_det,
                        exact: true,
                    });
                }
                let traces =
                    self.trace_series
                        .as_ref()
                        .ok_or_else(|| SpatialError::InvalidParameter {
                            name: "trace_series",
                            detail: "MonteCarloTrace engine missing precomputed traces".to_string(),
                        })?;
                let mut acc = NeumaierAccumulator::new();
                let mut pow = parameter;
                for (m, &tr_m) in traces.iter().enumerate().skip(1) {
                    if m >= 2 {
                        pow *= parameter;
                        acc.add(-(pow / (m as f64)) * tr_m);
                    }
                }
                Ok(LogDetEvaluation {
                    parameter,
                    log_det: acc.total(),
                    exact: false,
                })
            }
        }
    }

    /// Allocates a reusable `(SparseLuWorkspace, vals_buf)` pair for zero-allocation exact log-determinant queries.
    #[must_use]
    pub(crate) fn new_sparse_lu_workspace(&self) -> (SparseLuWorkspace, Vec<f64>) {
        let nnz = self.shifted_template.nnz();
        (SparseLuWorkspace::new(self.n, nnz), vec![0.0_f64; nnz])
    }

    /// Evaluates exact `ln det(I_n - parameter * W)` reusing `ws` and `vals_buf` (zero inner heap allocations).
    pub(crate) fn eval_exact_scalar_with_workspace(
        &self,
        parameter: f64,
        ws: &mut SparseLuWorkspace,
        vals_buf: &mut [f64],
    ) -> SpatialResult<f64> {
        if !parameter.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "LogDetEngine::eval_exact_scalar_with_workspace",
            });
        }
        if parameter <= self.bounds.rho_min || parameter >= self.bounds.rho_max {
            return Err(SpatialError::NonInvertibleSpatialMatrix {
                parameter,
                detail: format!(
                    "parameter outside open eigenvalue domain ({}, {})",
                    self.bounds.rho_min, self.bounds.rho_max
                ),
            });
        }
        if parameter == 0.0 {
            return Ok(0.0);
        }
        if let Some(ref eigs) = self.eigenvalues {
            let mut acc = NeumaierAccumulator::new();
            for &w_i in eigs {
                let factor = 1.0 - parameter * w_i;
                if factor <= 0.0 || !factor.is_finite() {
                    return Err(SpatialError::NonInvertibleSpatialMatrix {
                        parameter,
                        detail: format!("1 - parameter * omega_i = {factor} <= 0"),
                    });
                }
                acc.add(factor.ln());
            }
            return Ok(acc.total());
        }
        if let (Some(ref pat), Some(ref w_csc)) = (&self.static_diag_pat, &self.permuted_w_csc) {
            if let Some(ld) = sparse_lu_log_det_static_diag(
                w_csc,
                self.shifted_template.max_w_col_abs_sum,
                pat,
                self.pivot_threshold(),
                parameter,
                ws,
            )? {
                return Ok(ld);
            }
        }
        self.shifted_template.fill_values(parameter, vals_buf);
        sparse_lu_log_det_with_workspace(
            self.shifted_template.n,
            &self.shifted_template.col_ptr,
            &self.shifted_template.row_idx,
            vals_buf,
            self.pivot_threshold(),
            parameter,
            ws,
        )
    }

    /// Evaluates exact `ln det(I_n - parameter * W)` via `ExactEigen` (if available) or Sparse LU.
    pub(crate) fn eval_exact_scalar(&self, parameter: f64) -> SpatialResult<f64> {
        let (mut ws, mut vals_buf) = self.new_sparse_lu_workspace();
        self.eval_exact_scalar_with_workspace(parameter, &mut ws, &mut vals_buf)
    }

    /// Evaluates exact `ln det(I_n - parameter * W)` via Sparse LU and returns the reusable `L, U` factors.
    ///
    /// Used for exact MLE polishing, Fisher Information traces, and LeSage-Pace impact solves.
    pub fn eval_exact_with_factors(&self, parameter: f64) -> SpatialResult<(f64, SparseLuFactors)> {
        if !parameter.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "LogDetEngine::eval_exact_with_factors",
            });
        }
        if parameter <= self.bounds.rho_min || parameter >= self.bounds.rho_max {
            return Err(SpatialError::NonInvertibleSpatialMatrix {
                parameter,
                detail: format!(
                    "parameter outside open eigenvalue domain ({}, {})",
                    self.bounds.rho_min, self.bounds.rho_max
                ),
            });
        }
        let w_csc = self
            .permuted_w_csc
            .as_ref()
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "permuted_w_csc",
                detail: "LogDetEngine missing permuted CSC matrix".to_string(),
            })?;
        if let Some(ref pat) = self.static_diag_pat {
            if let Some(res) = sparse_lu_factorize_static_diag(
                w_csc,
                self.shifted_template.max_w_col_abs_sum,
                pat,
                &self.sym_perm,
                self.pivot_threshold(),
                parameter,
            )? {
                return Ok(res);
            }
        }
        let a_csc = build_shifted_csc(w_csc, parameter);
        let lu = SparseLuFactors::factorize(&a_csc, self.sym_perm.clone(), self.pivot_threshold())?;
        let log_det = lu.log_det_positive(parameter)?;
        Ok((log_det, lu))
    }
}

fn validate_pivot_threshold(pivot_threshold: f64) -> SpatialResult<()> {
    if !pivot_threshold.is_finite() || pivot_threshold <= 0.0 || pivot_threshold > 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "pivot_threshold",
            detail: format!("pivot_threshold must lie in (0.0, 1.0], got {pivot_threshold}"),
        });
    }
    Ok(())
}

/// Constructs `Q (I_n - rho * W) Q^T` in CSC format from zero-diagonal `Q W Q^T` in `O(n + nnz)`.
fn build_shifted_csc(permuted_w: &CscMatrix, rho: f64) -> CscMatrix {
    let n = permuted_w.ncols;
    let nnz_out = permuted_w.values.len() + n;
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(nnz_out);
    let mut values = Vec::with_capacity(nnz_out);
    col_ptr.push(0);

    for j in 0..n {
        let start = permuted_w.col_ptr[j];
        let end = permuted_w.col_ptr[j + 1];
        let mut diag_inserted = false;
        for idx in start..end {
            let r = permuted_w.row_idx[idx];
            if !diag_inserted && r > j {
                row_idx.push(j);
                values.push(1.0);
                diag_inserted = true;
            }
            let scaled = -rho * permuted_w.values[idx];
            if scaled != 0.0 {
                row_idx.push(r);
                values.push(scaled);
            }
        }
        if !diag_inserted {
            row_idx.push(j);
            values.push(1.0);
        }
        col_ptr.push(row_idx.len());
    }

    CscMatrix {
        nrows: n,
        ncols: n,
        col_ptr,
        row_idx,
        values,
    }
}

/// Computes `tr(W^m)` for `m = 0..=order` (`m = 0, 1, 2` exact; `m >= 3` parallel Hutchinson Rademacher).
fn compute_unnormalized_mc_traces(
    w: &SpatialWeights,
    order: usize,
    probes: usize,
    seed: u64,
    threads: Option<usize>,
) -> SpatialResult<Vec<f64>> {
    let n = w.n();
    let mut traces = vec![0.0_f64; order + 1];
    traces[0] = n as f64;
    if order >= 1 {
        traces[1] = 0.0;
    }
    if order >= 2 {
        traces[2] = w.trace_w2();
    }
    if order < 3 {
        return Ok(traces);
    }

    let stride = order + 1;
    let num_threads = resolve_threads(threads, probes);
    let probes_per_chunk = probes.div_ceil(num_threads);
    let mut probe_results = vec![0.0_f64; probes * stride];

    let mut thread_err: Option<SpatialError> = None;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        for (chunk_idx, chunk) in probe_results
            .chunks_mut(probes_per_chunk * stride)
            .enumerate()
        {
            let start_p = chunk_idx * probes_per_chunk;
            handles.push(s.spawn(move || -> SpatialResult<()> {
                let mut v0 = vec![0.0_f64; n];
                let mut cur = vec![0.0_f64; n];
                let mut next = vec![0.0_f64; n];
                let local_probes = chunk.len() / stride;
                for offset in 0..local_probes {
                    let probe_id = (start_p + offset) as u64;
                    let mut rng = derive_task_rng(seed, probe_id);
                    for x in &mut v0 {
                        *x = rng.next_rademacher();
                    }
                    cur.copy_from_slice(&v0);
                    let row_out = &mut chunk[offset * stride..(offset + 1) * stride];
                    for (m, slot) in row_out.iter_mut().enumerate().skip(1) {
                        w.spmv_fast_into(&cur, &mut next);
                        std::mem::swap(&mut cur, &mut next);
                        if m >= 3 {
                            *slot = kahan_dot(&v0, &cur);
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
                            detail: "worker thread panicked during Hutchinson trace estimation"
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

    let p_f = probes as f64;
    for m in 3..=order {
        let mut acc = NeumaierAccumulator::new();
        for p in 0..probes {
            acc.add(probe_results[p * stride + m]);
        }
        traces[m] = acc.total() / p_f;
    }

    Ok(traces)
}
