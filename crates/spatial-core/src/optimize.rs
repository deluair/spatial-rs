//! 1D bounded Brent profile likelihood optimization and numerical Hessian helpers.

use crate::error::{SpatialError, SpatialResult};
use crate::linalg::DenseMatrix;

/// Configuration for 1D bounded Brent's minimization (Brent 1973).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrentConfig {
    /// Absolute convergence tolerance on the scalar parameter `x`.
    pub abs_tol: f64,
    /// Relative convergence tolerance on the scalar parameter `x`.
    pub rel_tol: f64,
    /// Maximum number of Brent iterations.
    pub max_iter: usize,
    /// Number of interior coarse-scan knots used to bracket the global minimum safely.
    pub coarse_grid_points: usize,
    /// Safety margin inward from the eigenvalue domain endpoints `(1/omega_min, 1/omega_max)`.
    pub boundary_margin: f64,
}

impl Default for BrentConfig {
    fn default() -> Self {
        Self {
            abs_tol: 1e-11,
            rel_tol: 1e-11,
            max_iter: 200,
            coarse_grid_points: 25,
            boundary_margin: 1e-5,
        }
    }
}

/// Result of 1D bounded Brent minimization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrentResult {
    /// Estimated minimizer `x*` inside `[lower, upper]`.
    pub x_min: f64,
    /// Objective value `f(x*)`.
    pub f_min: f64,
    /// Number of Brent iterations executed.
    pub iterations: usize,
    /// Total objective function evaluations performed.
    pub function_evals: usize,
    /// Whether the stopping tolerance was satisfied before `max_iter`.
    pub converged: bool,
}

/// Minimizes a univariate fallible objective `f(x)` on `[lower, upper]` via Brent's algorithm.
pub fn brent_minimize<F>(
    mut f: F,
    lower: f64,
    upper: f64,
    config: &BrentConfig,
) -> SpatialResult<BrentResult>
where
    F: FnMut(f64) -> SpatialResult<f64>,
{
    if !lower.is_finite() || !upper.is_finite() || lower >= upper {
        return Err(SpatialError::InvalidParameter {
            name: "bounds",
            detail: format!(
                "Brent bounds must be finite with lower < upper, got [{lower}, {upper}]"
            ),
        });
    }
    if !config.abs_tol.is_finite()
        || config.abs_tol <= 0.0
        || !config.rel_tol.is_finite()
        || config.rel_tol <= 0.0
    {
        return Err(SpatialError::InvalidParameter {
            name: "tol",
            detail: "Brent tolerances must be finite and strictly positive".to_string(),
        });
    }
    if config.max_iter == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "max_iter",
            detail: "Brent max_iter must be >= 1".to_string(),
        });
    }

    const CGOLD: f64 = 0.381_966_011_250_105_1; // (3 - sqrt(5)) / 2

    let mut a = lower;
    let mut b = upper;
    let mut x = a + CGOLD * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x)?;
    if !fx.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "optimize::brent_minimize",
        });
    }
    let mut fw = fx;
    let mut fv = fx;
    let mut evals = 1usize;

    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for iter in 1..=config.max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = config.rel_tol * x.abs() + config.abs_tol;
        let tol2 = 2.0 * tol1;

        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok(BrentResult {
                x_min: x,
                f_min: fx,
                iterations: iter - 1,
                function_evals: evals,
                converged: true,
            });
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm - x >= 0.0 { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }

        let u = if d.abs() >= tol1 {
            x + d
        } else if d >= 0.0 {
            x + tol1
        } else {
            x - tol1
        };

        let fu = f(u)?;
        evals += 1;
        if !fu.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "optimize::brent_minimize",
            });
        }

        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    Ok(BrentResult {
        x_min: x,
        f_min: fx,
        iterations: config.max_iter,
        function_evals: evals,
        converged: false,
    })
}

/// Evaluates `f` across a coarse interior grid on `[lower, upper]` to identify the global
/// minimizing sub-bracket, then refines with Brent's algorithm.
pub fn brent_minimize_with_coarse_scan<F>(
    mut f: F,
    lower: f64,
    upper: f64,
    config: &BrentConfig,
) -> SpatialResult<BrentResult>
where
    F: FnMut(f64) -> SpatialResult<f64>,
{
    if !lower.is_finite() || !upper.is_finite() || lower >= upper {
        return Err(SpatialError::InvalidParameter {
            name: "bounds",
            detail: format!("bounds must be finite with lower < upper, got [{lower}, {upper}]"),
        });
    }
    let q = config.coarse_grid_points.max(3);
    let mut xs = Vec::with_capacity(q);
    let mut best_idx = 0usize;
    let mut best_val = f64::INFINITY;
    let mut scan_evals = 0usize;

    for i in 0..q {
        let t = (i as f64) / ((q - 1) as f64);
        let x = lower + t * (upper - lower);
        xs.push(x);
        let val = f(x)?;
        scan_evals += 1;
        if val.is_finite() && val < best_val {
            best_val = val;
            best_idx = i;
        }
    }
    if !best_val.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "optimize::brent_minimize_with_coarse_scan",
        });
    }

    let sub_lo = xs[best_idx.saturating_sub(1)];
    let sub_hi = xs[(best_idx + 1).min(q - 1)];
    let mut res = brent_minimize(&mut f, sub_lo, sub_hi, config)?;
    res.function_evals += scan_evals;

    if best_val < res.f_min {
        res.x_min = xs[best_idx];
        res.f_min = best_val;
    }
    Ok(res)
}

/// Computes a central finite-difference Hessian of a scalar objective `f(theta)` at `theta`.
///
/// Used as an observed-information cross-check and fallback (`fdHess` in Bivand et al. 2013).
pub fn central_diff_hessian<F>(f: F, theta: &[f64]) -> SpatialResult<DenseMatrix>
where
    F: FnMut(&[f64]) -> SpatialResult<f64>,
{
    let qrt_eps = f64::EPSILON.powf(0.25);
    let steps: Vec<f64> = theta.iter().map(|&t| qrt_eps * t.abs().max(1.0)).collect();
    central_diff_hessian_with_steps(f, theta, &steps)
}

/// Computes a central finite-difference Hessian of `f(theta)` using explicit per-coordinate steps.
pub fn central_diff_hessian_with_steps<F>(
    mut f: F,
    theta: &[f64],
    steps: &[f64],
) -> SpatialResult<DenseMatrix>
where
    F: FnMut(&[f64]) -> SpatialResult<f64>,
{
    let p = theta.len();
    if p == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "theta",
            detail: "parameter vector must be non-empty".to_string(),
        });
    }
    if steps.len() != p {
        return Err(SpatialError::DimensionMismatch {
            expected: format!("{p} step sizes"),
            actual: format!("{} step sizes", steps.len()),
        });
    }
    if theta.iter().any(|v| !v.is_finite()) || steps.iter().any(|&h| !h.is_finite() || h <= 0.0) {
        return Err(SpatialError::NonFiniteInput {
            context: "optimize::central_diff_hessian",
        });
    }

    let f0 = f(theta)?;
    if !f0.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "optimize::central_diff_hessian",
        });
    }

    let mut hess = DenseMatrix::zeros(p, p)?;
    let mut work = theta.to_vec();

    // Diagonal second derivatives.
    for i in 0..p {
        let hi = steps[i];
        work[i] = theta[i] + hi;
        let fp = f(&work)?;
        work[i] = theta[i] - hi;
        let fm = f(&work)?;
        work[i] = theta[i];
        let diag = (fp - 2.0 * f0 + fm) / (hi * hi);
        hess.set(i, i, diag)?;
    }

    // Off-diagonal mixed partial derivatives.
    for i in 0..p {
        let hi = steps[i];
        for j in (i + 1)..p {
            let hj = steps[j];

            work[i] = theta[i] + hi;
            work[j] = theta[j] + hj;
            let fpp = f(&work)?;

            work[j] = theta[j] - hj;
            let fpm = f(&work)?;

            work[i] = theta[i] - hi;
            work[j] = theta[j] + hj;
            let fmp = f(&work)?;

            work[j] = theta[j] - hj;
            let fmm = f(&work)?;

            work[i] = theta[i];
            work[j] = theta[j];

            let mixed = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj);
            hess.set(i, j, mixed)?;
            hess.set(j, i, mixed)?;
        }
    }

    Ok(hess)
}
