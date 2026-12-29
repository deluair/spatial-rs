//! Pure-`std` dense and sparse linear algebra, compensated summation, and probability distributions.
//!
//! All decompositions check numerical conditioning and return `SpatialResult` with zero panics.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::error::{SpatialError, SpatialResult};

/// Row-major dense matrix of IEEE-754 `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl DenseMatrix {
    /// Creates a new row-major dense matrix after verifying length and finiteness.
    pub fn from_vec(nrows: usize, ncols: usize, data: Vec<f64>) -> SpatialResult<Self> {
        let expected_len =
            nrows
                .checked_mul(ncols)
                .ok_or_else(|| SpatialError::InvalidParameter {
                    name: "dimensions",
                    detail: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
                })?;
        if data.len() != expected_len {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("{nrows}x{ncols} ({expected_len} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "DenseMatrix::from_vec",
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Creates an `nrows x ncols` zero-initialized matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> SpatialResult<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "dimensions",
                detail: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
            })?;
        Ok(Self {
            nrows,
            ncols,
            data: vec![0.0; len],
        })
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> SpatialResult<Self> {
        let mut mat = Self::zeros(n, n)?;
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        Ok(mat)
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns a slice of the underlying row-major data.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a mutable slice of the underlying row-major data.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element access at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> SpatialResult<f64> {
        if row >= self.nrows || col >= self.ncols {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("row < {}, col < {}", self.nrows, self.ncols),
                actual: format!("({row}, {col})"),
            });
        }
        Ok(self.data[row * self.ncols + col])
    }

    /// Checked element mutation at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> SpatialResult<()> {
        if row >= self.nrows || col >= self.ncols {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("row < {}, col < {}", self.nrows, self.ncols),
                actual: format!("({row}, {col})"),
            });
        }
        if !value.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "DenseMatrix::set",
            });
        }
        self.data[row * self.ncols + col] = value;
        Ok(())
    }

    /// Returns a copy of column `col`.
    pub fn column(&self, col: usize) -> SpatialResult<Vec<f64>> {
        if col >= self.ncols {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("col < {}", self.ncols),
                actual: format!("{col}"),
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            out.push(self.data[r * self.ncols + col]);
        }
        Ok(out)
    }

    /// Computes the transpose `self^T` using cache-blocked 32x32 tiles for large matrices.
    pub fn transpose(&self) -> SpatialResult<Self> {
        const TILE: usize = 32;
        let mut out = Self::zeros(self.ncols, self.nrows)?;
        let m = self.nrows;
        let n = self.ncols;
        let mut r0 = 0usize;
        while r0 < m {
            let r_end = (r0 + TILE).min(m);
            let mut c0 = 0usize;
            while c0 < n {
                let c_end = (c0 + TILE).min(n);
                for r in r0..r_end {
                    let src_off = r * n;
                    for c in c0..c_end {
                        out.data[c * m + r] = self.data[src_off + c];
                    }
                }
                c0 += TILE;
            }
            r0 += TILE;
        }
        Ok(out)
    }

    /// Computes dense matrix-vector product `self * x`.
    pub fn matvec(&self, x: &[f64]) -> SpatialResult<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("vector length {}", self.ncols),
                actual: format!("vector length {}", x.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "DenseMatrix::matvec",
            });
        }
        let mut out = vec![0.0; self.nrows];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.ncols..(r + 1) * self.ncols];
            *slot = kahan_dot(row, x);
        }
        Ok(out)
    }

    /// Computes dense transposed matrix-vector product `self^T * x` with 4x-unrolled branchless TwoSum.
    pub fn matvec_transpose(&self, x: &[f64]) -> SpatialResult<Vec<f64>> {
        if x.len() != self.nrows {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("vector length {}", self.nrows),
                actual: format!("vector length {}", x.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "DenseMatrix::matvec_transpose",
            });
        }
        let ncols = self.ncols;
        let mut out = vec![0.0_f64; ncols];
        let mut comp = vec![0.0_f64; ncols];
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            let row = &self.data[r * ncols..(r + 1) * ncols];
            two_sum_axpy_unrolled4(&mut out, &mut comp, xr, row);
        }
        for c in 0..ncols {
            out[c] += comp[c];
        }
        Ok(out)
    }

    /// Computes dense matrix-matrix product `self * other` with cache-blocked tiling and 4x unrolling.
    pub fn matmul(&self, other: &Self) -> SpatialResult<Self> {
        if self.ncols != other.nrows {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("{} rows", self.ncols),
                actual: format!("{} rows", other.nrows),
            });
        }
        let mut out = Self::zeros(self.nrows, other.ncols)?;
        let m = self.nrows;
        let k = self.ncols;
        let p = other.ncols;
        if m.saturating_mul(k).saturating_mul(p) < 64 * 64 * 16 {
            for i in 0..m {
                let a_row = &self.data[i * k..(i + 1) * k];
                let c_row = &mut out.data[i * p..(i + 1) * p];
                for (r, &a_ir) in a_row.iter().enumerate() {
                    if a_ir == 0.0 {
                        continue;
                    }
                    let b_row = &other.data[r * p..(r + 1) * p];
                    axpy_pos_unrolled4(c_row, a_ir, b_row);
                }
            }
        } else {
            // Preserve exact r = 0..k summation order inside every (i, j) tile for bit-exact IEEE-754 parity.
            const TILE_I: usize = 32;
            const TILE_K: usize = 64;
            const TILE_J: usize = 64;
            let mut i0 = 0usize;
            while i0 < m {
                let i_end = (i0 + TILE_I).min(m);
                let mut j0 = 0usize;
                while j0 < p {
                    let j_end = (j0 + TILE_J).min(p);
                    let mut r0 = 0usize;
                    while r0 < k {
                        let r_end = (r0 + TILE_K).min(k);
                        for i in i0..i_end {
                            let a_off = i * k;
                            let c_slice = &mut out.data[i * p + j0..i * p + j_end];
                            for r in r0..r_end {
                                let a_ir = self.data[a_off + r];
                                if a_ir == 0.0 {
                                    continue;
                                }
                                let b_slice = &other.data[r * p + j0..r * p + j_end];
                                axpy_pos_unrolled4(c_slice, a_ir, b_slice);
                            }
                        }
                        r0 += TILE_K;
                    }
                    j0 += TILE_J;
                }
                i0 += TILE_I;
            }
        }
        if out.data.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "DenseMatrix::matmul",
            });
        }
        Ok(out)
    }

    /// Computes the symmetric Gram matrix `self^T * self` with cache-blocked TwoSum compensated updates.
    pub fn gram(&self) -> SpatialResult<Self> {
        let n = self.nrows;
        let k = self.ncols;
        let mut out = Self::zeros(k, k)?;
        let mut comp = vec![0.0_f64; k * k];
        const ROW_TILE: usize = 64;
        let mut r0 = 0usize;
        while r0 < n {
            let r_end = (r0 + ROW_TILE).min(n);
            for r in r0..r_end {
                let row = &self.data[r * k..(r + 1) * k];
                for i in 0..k {
                    let xi = row[i];
                    if xi == 0.0 {
                        continue;
                    }
                    let out_row = &mut out.data[i * k + i..(i + 1) * k];
                    let comp_row = &mut comp[i * k + i..(i + 1) * k];
                    two_sum_axpy_unrolled4(out_row, comp_row, xi, &row[i..]);
                }
            }
            r0 += ROW_TILE;
        }
        for i in 0..k {
            for j in i..k {
                let val = out.data[i * k + j] + comp[i * k + j];
                out.data[i * k + j] = val;
                out.data[j * k + i] = val;
            }
        }
        Ok(out)
    }
}

/// Thin Householder QR decomposition `X = Q R` for numerically stable least squares.
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Number of rows `n` of the original matrix.
    pub nrows: usize,
    /// Number of columns `k` of the original matrix.
    pub ncols: usize,
    /// Householder reflectors and upper triangular `R` stored compactly.
    pub factors: DenseMatrix,
    /// Householder scalar coefficients `tau` (length `k`).
    pub tau: Vec<f64>,
    /// Upper-triangular `k x k` factor `R`.
    pub r: DenseMatrix,
}

impl QrDecomposition {
    /// Computes the Householder QR factorization of `x` (`n x k`, `n >= k`) with rank-deficiency detection.
    pub fn compute(x: &DenseMatrix) -> SpatialResult<Self> {
        let n = x.nrows;
        let k = x.ncols;
        if k == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "x",
                detail: "design matrix must have at least one column".to_string(),
            });
        }
        if n < k {
            return Err(SpatialError::RankDeficientDesign { rank: n, cols: k });
        }

        let mut factors = x.clone();
        let mut tau = vec![0.0; k];
        let mut col_norms = vec![0.0_f64; k];
        for (j, cn_slot) in col_norms.iter_mut().enumerate() {
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                let a = factors.data[i * k + j].abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs > 0.0 {
                let mut sum_sq = 0.0_f64;
                for i in 0..n {
                    let s = factors.data[i * k + j] / max_abs;
                    sum_sq += s * s;
                }
                *cn_slot = max_abs * sum_sq.sqrt();
            }
        }

        for (j, tau_j) in tau.iter_mut().enumerate() {
            // Compute column norm with overflow-safe scaling.
            let mut max_abs = 0.0_f64;
            for i in j..n {
                let a = factors.data[i * k + j].abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                *tau_j = 0.0;
                continue;
            }
            let mut sum_sq = 0.0_f64;
            for i in j..n {
                let scaled = factors.data[i * k + j] / max_abs;
                sum_sq += scaled * scaled;
            }
            let norm_x = max_abs * sum_sq.sqrt();
            let x0 = factors.data[j * k + j];
            let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
            let v0 = x0 - alpha;

            factors.data[j * k + j] = alpha;
            for i in (j + 1)..n {
                factors.data[i * k + j] /= v0;
            }
            let t = -v0 / alpha;
            *tau_j = t;

            // Apply H_j = I - tau * v * v^T to remaining columns c > j.
            for c in (j + 1)..k {
                let mut dot = factors.data[j * k + c];
                for i in (j + 1)..n {
                    dot += factors.data[i * k + j] * factors.data[i * k + c];
                }
                let scale = t * dot;
                factors.data[j * k + c] -= scale;
                for i in (j + 1)..n {
                    let vij = factors.data[i * k + j];
                    factors.data[i * k + c] -= scale * vij;
                }
            }
        }

        let mut r = DenseMatrix::zeros(k, k)?;
        for i in 0..k {
            for j in i..k {
                r.data[i * k + j] = factors.data[i * k + j];
            }
        }

        let scale_factor = f64::EPSILON * (n.max(k) as f64);
        let mut rank = 0usize;
        for (i, &cn) in col_norms.iter().enumerate() {
            let d = r.data[i * k + i].abs();
            if cn > 0.0 && d > scale_factor * cn && d > 0.0 {
                rank += 1;
            }
        }
        if rank < k {
            return Err(SpatialError::RankDeficientDesign { rank, cols: k });
        }

        Ok(Self {
            nrows: n,
            ncols: k,
            factors,
            tau,
            r,
        })
    }

    /// Computes `Q^T * y` (all `n` components, where the first `k` correspond to the column space).
    pub fn apply_qt(&self, y: &[f64]) -> SpatialResult<Vec<f64>> {
        if y.len() != self.nrows {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("vector length {}", self.nrows),
                actual: format!("vector length {}", y.len()),
            });
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "QrDecomposition::apply_qt",
            });
        }
        let n = self.nrows;
        let k = self.ncols;
        let mut qty = y.to_vec();
        for j in 0..k {
            let t = self.tau[j];
            if t == 0.0 {
                continue;
            }
            let mut dot = qty[j];
            for (i, &qi) in qty.iter().enumerate().take(n).skip(j + 1) {
                dot += self.factors.data[i * k + j] * qi;
            }
            let scale = t * dot;
            qty[j] -= scale;
            for (i, qi) in qty.iter_mut().enumerate().take(n).skip(j + 1) {
                *qi -= scale * self.factors.data[i * k + j];
            }
        }
        Ok(qty)
    }

    /// Computes `Q * y` (applying orthogonal Householder reflectors `H_0 ... H_{k-1}` to `y`).
    pub fn apply_q(&self, y: &[f64]) -> SpatialResult<Vec<f64>> {
        if y.len() != self.nrows {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("vector length {}", self.nrows),
                actual: format!("vector length {}", y.len()),
            });
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "QrDecomposition::apply_q",
            });
        }
        let n = self.nrows;
        let k = self.ncols;
        let mut qy = y.to_vec();
        for j in (0..k).rev() {
            let t = self.tau[j];
            if t == 0.0 {
                continue;
            }
            let mut dot = qy[j];
            for (i, &qi) in qy.iter().enumerate().take(n).skip(j + 1) {
                dot += self.factors.data[i * k + j] * qi;
            }
            let scale = t * dot;
            qy[j] -= scale;
            for (i, qi) in qy.iter_mut().enumerate().take(n).skip(j + 1) {
                *qi -= scale * self.factors.data[i * k + j];
            }
        }
        Ok(qy)
    }

    /// Solves the least-squares problem `min_beta ||x * beta - y||_2` using the precomputed QR factors.
    pub fn solve_least_squares(&self, y: &[f64]) -> SpatialResult<Vec<f64>> {
        let qty = self.apply_qt(y)?;
        let k = self.ncols;
        let mut beta = vec![0.0; k];
        for i in (0..k).rev() {
            let mut sum = qty[i];
            for (j, &bj) in beta.iter().enumerate().take(k).skip(i + 1) {
                sum -= self.r.data[i * k + j] * bj;
            }
            let diag = self.r.data[i * k + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(SpatialError::RankDeficientDesign { rank: i, cols: k });
            }
            beta[i] = sum / diag;
        }
        Ok(beta)
    }

    /// Computes `(X^T X)^{-1} = R^{-1} R^{-T}` without forming normal equations.
    pub fn xtx_inverse(&self) -> SpatialResult<DenseMatrix> {
        let k = self.ncols;
        let mut r_inv = DenseMatrix::zeros(k, k)?;
        for col in 0..k {
            for i in (0..=col).rev() {
                let mut sum = if i == col { 1.0 } else { 0.0 };
                for j in (i + 1)..=col {
                    sum -= self.r.data[i * k + j] * r_inv.data[j * k + col];
                }
                let diag = self.r.data[i * k + i];
                if diag == 0.0 || !diag.is_finite() {
                    return Err(SpatialError::RankDeficientDesign { rank: i, cols: k });
                }
                r_inv.data[i * k + col] = sum / diag;
            }
        }

        let mut inv = DenseMatrix::zeros(k, k)?;
        for i in 0..k {
            for j in i..k {
                let mut sum = 0.0;
                for m in j..k {
                    sum += r_inv.data[i * k + m] * r_inv.data[j * k + m];
                }
                inv.data[i * k + j] = sum;
                inv.data[j * k + i] = sum;
            }
        }
        Ok(inv)
    }
}

/// Lower-triangular Cholesky decomposition `A = L L^T` for symmetric positive definite matrices.
#[derive(Debug, Clone)]
pub struct CholeskyDecomposition {
    /// Lower-triangular factor `L`.
    pub lower: DenseMatrix,
}

impl CholeskyDecomposition {
    /// Computes `A = L L^T`, returning `SpatialError::NotPositiveDefinite` if any pivot is `<= 0`.
    pub fn compute(a: &DenseMatrix) -> SpatialResult<Self> {
        if a.nrows != a.ncols || a.nrows == 0 {
            return Err(SpatialError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{}x{}", a.nrows, a.ncols),
            });
        }
        let n = a.nrows;
        for i in 0..n {
            for j in (i + 1)..n {
                let aij = a.data[i * n + j];
                let aji = a.data[j * n + i];
                let scale = 1.0 + aij.abs().max(aji.abs());
                if (aij - aji).abs() > 1e-8 * scale {
                    return Err(SpatialError::NotPositiveDefinite {
                        context: "CholeskyDecomposition::compute (asymmetric matrix)",
                    });
                }
            }
        }

        let mut lower = DenseMatrix::zeros(n, n)?;
        for i in 0..n {
            for j in 0..i {
                let sum = 0.5 * (a.data[i * n + j] + a.data[j * n + i])
                    - dot_unrolled4(&lower.data[i * n..i * n + j], &lower.data[j * n..j * n + j]);
                lower.data[i * n + j] = sum / lower.data[j * n + j];
            }
            let row_prefix = &lower.data[i * n..i * n + i];
            let diag_sq = a.data[i * n + i] - dot_unrolled4(row_prefix, row_prefix);
            if !diag_sq.is_finite() || diag_sq <= 0.0 {
                return Err(SpatialError::NotPositiveDefinite {
                    context: "CholeskyDecomposition::compute",
                });
            }
            lower.data[i * n + i] = diag_sq.sqrt();
        }
        Ok(Self { lower })
    }

    /// Solves `A x = b` via forward and backward triangular substitution.
    pub fn solve(&self, b: &[f64]) -> SpatialResult<Vec<f64>> {
        let n = self.lower.nrows;
        if b.len() != n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("vector length {n}"),
                actual: format!("vector length {}", b.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "CholeskyDecomposition::solve",
            });
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = b[i];
            for (j, &yj) in y.iter().enumerate().take(i) {
                sum -= self.lower.data[i * n + j] * yj;
            }
            y[i] = sum / self.lower.data[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for (j, &xj) in x.iter().enumerate().take(n).skip(i + 1) {
                sum -= self.lower.data[j * n + i] * xj;
            }
            x[i] = sum / self.lower.data[i * n + i];
        }
        Ok(x)
    }

    /// Computes the explicit symmetric matrix inverse `A^{-1} = L^{-T} L^{-1}`.
    pub fn inverse(&self) -> SpatialResult<DenseMatrix> {
        let n = self.lower.nrows;
        let mut l_inv = DenseMatrix::zeros(n, n)?;
        for col in 0..n {
            l_inv.data[col * n + col] = 1.0 / self.lower.data[col * n + col];
            for row in (col + 1)..n {
                let mut sum = 0.0;
                for k in col..row {
                    sum -= self.lower.data[row * n + k] * l_inv.data[k * n + col];
                }
                l_inv.data[row * n + col] = sum / self.lower.data[row * n + row];
            }
        }
        let mut inv = DenseMatrix::zeros(n, n)?;
        for i in 0..n {
            for j in i..n {
                let mut sum = 0.0;
                for k in j..n {
                    sum += l_inv.data[k * n + i] * l_inv.data[k * n + j];
                }
                inv.data[i * n + j] = sum;
                inv.data[j * n + i] = sum;
            }
        }
        Ok(inv)
    }
}

/// Dense LU decomposition with partial pivoting `P A = L U`.
#[derive(Debug, Clone)]
pub struct DenseLu {
    /// Matrix dimension `n`.
    pub n: usize,
    /// Packed `L` (unit lower) and `U` (upper) factors.
    pub lu: DenseMatrix,
    /// Row pivot permutation vector of length `n`.
    pub perm: Vec<usize>,
    /// Sign of the row permutation (`+1.0` or `-1.0`).
    pub perm_sign: f64,
}

impl DenseLu {
    /// Factorizes an `n x n` dense matrix with partial pivoting.
    pub fn compute(a: &DenseMatrix) -> SpatialResult<Self> {
        if a.nrows != a.ncols || a.nrows == 0 {
            return Err(SpatialError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{}x{}", a.nrows, a.ncols),
            });
        }
        let n = a.nrows;
        let mut lu = a.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut perm_sign = 1.0_f64;

        let mut norm_inf = 0.0_f64;
        for i in 0..n {
            let mut row_sum = 0.0_f64;
            for j in 0..n {
                row_sum += lu.data[i * n + j].abs();
            }
            if row_sum > norm_inf {
                norm_inf = row_sum;
            }
        }
        if !norm_inf.is_finite() || norm_inf == 0.0 {
            return Err(SpatialError::RankDeficientDesign { rank: 0, cols: n });
        }
        let eps_sing = 1e-14 * norm_inf;

        for k in 0..n {
            let mut pivot_row = k;
            let mut max_val = lu.data[k * n + k].abs();
            for i in (k + 1)..n {
                let v = lu.data[i * n + k].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = i;
                }
            }
            if !max_val.is_finite() || max_val <= eps_sing {
                return Err(SpatialError::RankDeficientDesign { rank: k, cols: n });
            }
            if pivot_row != k {
                for j in 0..n {
                    lu.data.swap(k * n + j, pivot_row * n + j);
                }
                perm.swap(k, pivot_row);
                perm_sign = -perm_sign;
            }
            let piv = lu.data[k * n + k];
            let (top, bottom) = lu.data.split_at_mut((k + 1) * n);
            let piv_tail = &top[k * n + (k + 1)..(k + 1) * n];
            for i_rel in 0..(n - (k + 1)) {
                let row_slice = &mut bottom[i_rel * n..(i_rel + 1) * n];
                let lik = row_slice[k] / piv;
                row_slice[k] = lik;
                axpy_neg_unrolled4(&mut row_slice[(k + 1)..], lik, piv_tail);
            }
        }

        Ok(Self {
            n,
            lu,
            perm,
            perm_sign,
        })
    }

    /// Solves `A x = b`.
    pub fn solve(&self, b: &[f64]) -> SpatialResult<Vec<f64>> {
        let n = self.n;
        if b.len() != n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("vector length {n}"),
                actual: format!("vector length {}", b.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "DenseLu::solve",
            });
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = b[self.perm[i]];
            for (j, &yj) in y.iter().enumerate().take(i) {
                sum -= self.lu.data[i * n + j] * yj;
            }
            y[i] = sum;
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for (j, &xj) in x.iter().enumerate().take(n).skip(i + 1) {
                sum -= self.lu.data[i * n + j] * xj;
            }
            x[i] = sum / self.lu.data[i * n + i];
        }
        Ok(x)
    }

    /// Computes the explicit matrix inverse `A^{-1}`.
    pub fn inverse(&self) -> SpatialResult<DenseMatrix> {
        let n = self.n;
        let mut inv = DenseMatrix::zeros(n, n)?;
        let mut rhs = vec![0.0; n];
        for col in 0..n {
            rhs[col] = 1.0;
            let sol = self.solve(&rhs)?;
            rhs[col] = 0.0;
            for (row, &val) in sol.iter().enumerate() {
                inv.data[row * n + col] = val;
            }
        }
        Ok(inv)
    }
}

/// Eigenvalues of a real symmetric matrix via Householder tridiagonalization + implicit QL (`tred1`/`tql1`).
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in ascending order.
    pub eigenvalues: Vec<f64>,
}

impl SymmetricEigen {
    /// Computes all real eigenvalues of a symmetric matrix `a`.
    pub fn eigenvalues_only(a: &DenseMatrix) -> SpatialResult<Self> {
        if a.nrows != a.ncols || a.nrows == 0 {
            return Err(SpatialError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{}x{}", a.nrows, a.ncols),
            });
        }
        let n = a.nrows;
        if n == 1 {
            return Ok(Self {
                eigenvalues: vec![a.data[0]],
            });
        }
        if n == 2 {
            let a00 = a.data[0];
            let a11 = a.data[3];
            let b = 0.5 * (a.data[1] + a.data[2]);
            let mid = 0.5 * (a00 + a11);
            let half_diff = 0.5 * (a00 - a11);
            let rad = half_diff.hypot(b);
            let mut vals = vec![mid - rad, mid + rad];
            vals.sort_by(f64::total_cmp);
            return Ok(Self { eigenvalues: vals });
        }

        // Symmetrize into a working lower-triangle copy.
        let mut mat = vec![0.0; n * n];
        for i in 0..n {
            mat[i * n + i] = a.data[i * n + i];
            for j in 0..i {
                let sym = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
                mat[i * n + j] = sym;
                mat[j * n + i] = sym;
            }
        }

        let mut d = vec![0.0; n];
        let mut e = vec![0.0; n];

        // EISPACK tred1: Householder reduction to symmetric tridiagonal form.
        for i in (1..n).rev() {
            let l = i - 1;
            let mut scale = 0.0_f64;
            for k in 0..=l {
                scale += mat[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = mat[i * n + l];
                continue;
            }
            let mut h = 0.0_f64;
            for k in 0..=l {
                mat[i * n + k] /= scale;
                let v = mat[i * n + k];
                h += v * v;
            }
            let f = mat[i * n + l];
            let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
            e[i] = scale * g;
            h -= f * g;
            mat[i * n + l] = f - g;

            let mut f_acc = 0.0_f64;
            for j in 0..=l {
                let mut g_acc = 0.0_f64;
                for k in 0..=j {
                    g_acc += mat[j * n + k] * mat[i * n + k];
                }
                for k in (j + 1)..=l {
                    g_acc += mat[k * n + j] * mat[i * n + k];
                }
                e[j] = g_acc / h;
                f_acc += e[j] * mat[i * n + j];
            }
            let hh = f_acc / (h + h);
            for j in 0..=l {
                let fj = mat[i * n + j];
                let gj = e[j] - hh * fj;
                e[j] = gj;
                for k in 0..=j {
                    mat[j * n + k] -= fj * e[k] + gj * mat[i * n + k];
                }
            }
        }
        for i in 0..n {
            d[i] = mat[i * n + i];
        }

        // Shift off-diagonal e[1..n] into e[0..n-1].
        for i in 1..n {
            e[i - 1] = e[i];
        }
        e[n - 1] = 0.0;

        // Implicit QL with Wilkinson shift and per-iteration deflation scan (LAPACK dsteqr fix).
        let mut f_scale = 0.0_f64;
        let mut tst1 = 0.0_f64;
        let max_iter = (30 * n).max(120);
        for l in 0..n {
            let h_mag = d[l].abs() + e[l].abs();
            if tst1 < h_mag {
                tst1 = h_mag;
            }
            let mut iter = 0usize;
            loop {
                let mut m = l;
                while m < n - 1 {
                    let local_mag = (d[m].abs() + d[m + 1].abs()).max(tst1);
                    if e[m].abs() <= f64::EPSILON * local_mag {
                        e[m] = 0.0;
                        break;
                    }
                    m += 1;
                }
                if m == l {
                    break;
                }
                iter += 1;
                if iter > max_iter {
                    return Err(SpatialError::ConvergenceFailed {
                        algorithm: "SymmetricEigen::tql1",
                        iterations: iter,
                        detail: format!("failed to converge eigenvalue index {l}"),
                    });
                }
                let g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let r = p.hypot(1.0);
                let denom = p + if p >= 0.0 { r } else { -r };
                d[l] = e[l] / denom;
                d[l + 1] = e[l] * denom;
                let dl1 = d[l + 1];
                let h = g - d[l];
                for di in d.iter_mut().skip(l + 2) {
                    *di -= h;
                }
                f_scale += h;

                p = d[m];
                let mut c = 1.0_f64;
                let mut c2 = 1.0_f64;
                let mut c3 = 1.0_f64;
                let el1 = e[l + 1];
                let mut s = 0.0_f64;
                let mut s2 = 0.0_f64;

                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g_i = c * e[i];
                    let h_i = c * p;
                    let r_i = p.hypot(e[i]);
                    e[i + 1] = s * r_i;
                    s = e[i] / r_i;
                    c = p / r_i;
                    p = c * d[i] - s * g_i;
                    d[i + 1] = h_i + s * (c * g_i + s * d[i]);
                }

                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            }
            d[l] += f_scale;
        }

        d.sort_by(f64::total_cmp);
        Ok(Self { eigenvalues: d })
    }
}

/// Complex eigenvalue `(re, im)` of a real non-symmetric matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexEigenvalue {
    /// Real part of the eigenvalue.
    pub re: f64,
    /// Imaginary part of the eigenvalue.
    pub im: f64,
}

/// Computes all complex eigenvalues of a real general `n x n` matrix via orthogonal
/// Householder Hessenberg reduction (`orthes`) and Francis double-shift QR (`hqr`).
pub fn general_eigenvalues(a: &DenseMatrix) -> SpatialResult<Vec<ComplexEigenvalue>> {
    if a.nrows != a.ncols || a.nrows == 0 {
        return Err(SpatialError::DimensionMismatch {
            expected: "non-empty square matrix".to_string(),
            actual: format!("{}x{}", a.nrows, a.ncols),
        });
    }
    let n = a.nrows;
    if n == 1 {
        return Ok(vec![ComplexEigenvalue {
            re: a.data[0],
            im: 0.0,
        }]);
    }

    let mut h = a.data.clone();

    // 1. Orthogonal reduction to upper Hessenberg form (EISPACK orthes).
    let mut ort = vec![0.0_f64; n];
    if n >= 3 {
        for m in 1..(n - 1) {
            let mut scale = 0.0_f64;
            for i in m..n {
                scale += h[i * n + (m - 1)].abs();
            }
            if scale == 0.0 {
                continue;
            }
            let mut mp = 0.0_f64;
            for i in (m..n).rev() {
                ort[i] = h[i * n + (m - 1)] / scale;
                mp += ort[i] * ort[i];
            }
            let g = if ort[m] >= 0.0 { -mp.sqrt() } else { mp.sqrt() };
            mp -= ort[m] * g;
            ort[m] -= g;

            // Left Householder application: H[m..n, m..n] -= ort * (ort^T H) / mp
            for j in m..n {
                let mut f = 0.0_f64;
                for i in (m..n).rev() {
                    f += ort[i] * h[i * n + j];
                }
                f /= mp;
                for i in m..n {
                    h[i * n + j] -= f * ort[i];
                }
            }

            // Right Householder application: H[0..n, m..n] -= (H ort) * ort^T / mp
            for i in 0..n {
                let mut f = 0.0_f64;
                for j in (m..n).rev() {
                    f += ort[j] * h[i * n + j];
                }
                f /= mp;
                for j in m..n {
                    h[i * n + j] -= f * ort[j];
                }
            }

            ort[m] *= scale;
            h[m * n + (m - 1)] = scale * g;
            for i in (m + 1)..n {
                h[i * n + (m - 1)] = 0.0;
            }
        }
    }

    // 2. Francis double-shift QR iteration on upper Hessenberg H (EISPACK hqr).
    let mut anorm = 0.0_f64;
    for i in 0..n {
        for j in i.saturating_sub(1)..n {
            anorm += h[i * n + j].abs();
        }
    }
    if anorm == 0.0 {
        return Ok(vec![ComplexEigenvalue { re: 0.0, im: 0.0 }; n]);
    }

    let mut out = Vec::with_capacity(n);
    let mut nn = n;
    let mut t_shift = 0.0_f64;
    let max_its = (40 * n).max(160);

    while nn > 0 {
        let mut its = 0usize;
        let en = nn - 1;
        loop {
            let mut l = en;
            while l > 0 {
                let mut s = h[(l - 1) * n + (l - 1)].abs() + h[l * n + l].abs();
                if s == 0.0 {
                    s = anorm;
                }
                if h[l * n + (l - 1)].abs() <= f64::EPSILON * s {
                    h[l * n + (l - 1)] = 0.0;
                    break;
                }
                l -= 1;
            }

            let mut x = h[en * n + en];
            if l == en {
                // 1x1 real eigenvalue deflated.
                out.push(ComplexEigenvalue {
                    re: x + t_shift,
                    im: 0.0,
                });
                nn -= 1;
                break;
            }

            let mut y = h[(en - 1) * n + (en - 1)];
            let mut w = h[en * n + (en - 1)] * h[(en - 1) * n + en];
            if l == en - 1 {
                // 2x2 block deflated.
                let p = 0.5 * (y - x);
                let q = p * p + w;
                let z = q.abs().sqrt();
                x += t_shift;
                if q >= 0.0 {
                    let z_signed = if p >= 0.0 { p + z } else { p - z };
                    let r1 = x + z_signed;
                    let r2 = if z_signed == 0.0 { x } else { x - w / z_signed };
                    out.push(ComplexEigenvalue { re: r1, im: 0.0 });
                    out.push(ComplexEigenvalue { re: r2, im: 0.0 });
                } else {
                    out.push(ComplexEigenvalue { re: x + p, im: z });
                    out.push(ComplexEigenvalue { re: x + p, im: -z });
                }
                nn -= 2;
                break;
            }

            if its >= max_its {
                return Err(SpatialError::ConvergenceFailed {
                    algorithm: "linalg::general_eigenvalues (Francis QR)",
                    iterations: its,
                    detail: format!("failed to deflate Hessenberg submatrix of size {nn}"),
                });
            }

            if its > 0 && its.is_multiple_of(10) {
                // Exceptional Wilkinson shift to break cyclic symmetries.
                t_shift += x;
                for i in 0..=en {
                    h[i * n + i] -= x;
                }
                let s = h[en * n + (en - 1)].abs() + h[(en - 1) * n + (en - 2)].abs();
                x = 0.75 * s;
                y = x;
                w = -0.4375 * s * s;
            }
            its += 1;

            // Locate starting index m for Francis double-shift bulge without dividing by h[m+1, m]
            // (multiplying the bulge vector by h21 preserves both the Householder reflection and the
            // scale-invariant deflation test while eliminating subnormal overflow to Inf/NaN).
            let mut m = en - 2;
            let mut p;
            let mut q;
            let mut r;
            loop {
                let zz = h[m * n + m];
                let h21 = h[(m + 1) * n + m];
                r = x - zz;
                let s = y - zz;
                p = (r * s - w) + h[m * n + (m + 1)] * h21;
                q = (h[(m + 1) * n + (m + 1)] - zz - r - s) * h21;
                r = h[(m + 2) * n + (m + 1)] * h21;
                let scale = p.abs() + q.abs() + r.abs();
                if scale > 0.0 {
                    p /= scale;
                    q /= scale;
                    r /= scale;
                }
                if m == l {
                    break;
                }
                let u = h[m * n + (m - 1)].abs() * (q.abs() + r.abs());
                let v = p.abs()
                    * (h[(m - 1) * n + (m - 1)].abs() + zz.abs() + h[(m + 1) * n + (m + 1)].abs());
                if u <= f64::EPSILON * v {
                    break;
                }
                m -= 1;
            }

            for i in (m + 2)..=en {
                h[i * n + (i - 2)] = 0.0;
                if i > m + 2 {
                    h[i * n + (i - 3)] = 0.0;
                }
            }

            // Bulge chase from k = m to en - 1.
            for k in m..en {
                let notlast = k != en - 1;
                if k != m {
                    p = h[k * n + (k - 1)];
                    q = h[(k + 1) * n + (k - 1)];
                    r = if notlast {
                        h[(k + 2) * n + (k - 1)]
                    } else {
                        0.0
                    };
                    let x_scale = p.abs() + q.abs() + r.abs();
                    if x_scale == 0.0 {
                        continue;
                    }
                    p /= x_scale;
                    q /= x_scale;
                    r /= x_scale;
                }
                let s_norm = (p * p + q * q + r * r).sqrt();
                if s_norm == 0.0 {
                    continue;
                }
                let s_signed = if p >= 0.0 { s_norm } else { -s_norm };
                if k != m {
                    h[k * n + (k - 1)] = -s_signed
                        * (h[k * n + (k - 1)].abs()
                            + h[(k + 1) * n + (k - 1)].abs()
                            + if notlast {
                                h[(k + 2) * n + (k - 1)].abs()
                            } else {
                                0.0
                            });
                    h[(k + 1) * n + (k - 1)] = 0.0;
                    if notlast {
                        h[(k + 2) * n + (k - 1)] = 0.0;
                    }
                } else if l != m {
                    h[k * n + (k - 1)] = -h[k * n + (k - 1)];
                }
                p += s_signed;
                let x_f = p / s_signed;
                let y_f = q / s_signed;
                let z_f = r / s_signed;
                q /= p;
                r /= p;

                // Row modification.
                for j in k..=en {
                    let mut pp = h[k * n + j] + q * h[(k + 1) * n + j];
                    if notlast {
                        pp += r * h[(k + 2) * n + j];
                        h[(k + 2) * n + j] -= pp * z_f;
                    }
                    h[(k + 1) * n + j] -= pp * y_f;
                    h[k * n + j] -= pp * x_f;
                }

                // Column modification.
                let j_max = en.min(k + 3);
                for i in l..=j_max {
                    let mut pp = x_f * h[i * n + k] + y_f * h[i * n + (k + 1)];
                    if notlast {
                        pp += z_f * h[i * n + (k + 2)];
                        h[i * n + (k + 2)] -= pp * r;
                    }
                    h[i * n + (k + 1)] -= pp * q;
                    h[i * n + k] -= pp;
                }
            }
        }
    }

    Ok(out)
}

/// Compressed Sparse Column (CSC) matrix used by the Gilbert-Peierls sparse LU solver.
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix {
    /// Number of rows `n`.
    pub nrows: usize,
    /// Number of columns `m`.
    pub ncols: usize,
    /// Column pointers of length `ncols + 1`.
    pub col_ptr: Vec<usize>,
    /// Row indices of length `nnz`.
    pub row_idx: Vec<usize>,
    /// Nonzero entries of length `nnz`.
    pub values: Vec<f64>,
}

/// Sparse LU factorization `P (Q A Q^T) = L U` produced by Gilbert-Peierls left-looking elimination.
#[derive(Debug, Clone)]
pub struct SparseLuFactors {
    /// Matrix dimension `n`.
    pub n: usize,
    /// Symmetric fill-reducing ordering permutation `Q` (new index -> old index).
    pub sym_perm: Vec<usize>,
    /// Inverse symmetric ordering permutation `Q^{-1}` (old index -> new index).
    pub sym_inv_perm: Vec<usize>,
    /// Row pivot permutation `P` applied during numeric factorization.
    pub row_perm: Vec<usize>,
    /// Sign of `det(P)` (`+1` or `-1`).
    pub row_perm_sign: i8,
    /// Unit lower-triangular sparse factor `L` in CSC format (diagonal ones stored implicitly).
    pub l: CscMatrix,
    /// Upper-triangular sparse factor `U` in CSC format (diagonal stored as last entry of each column).
    pub u: CscMatrix,
    /// Diagonal pivots `u_{jj}` extracted for rapid log-determinant and solve access.
    pub u_diag: Vec<f64>,
}

impl SparseLuFactors {
    /// Computes Gilbert-Peierls sparse LU with threshold partial pivoting on a permuted CSC matrix.
    pub fn factorize(
        permuted_csc: &CscMatrix,
        sym_perm: Vec<usize>,
        pivot_threshold: f64,
    ) -> SpatialResult<Self> {
        let n = permuted_csc.nrows;
        if n == 0 || permuted_csc.ncols != n {
            return Err(SpatialError::DimensionMismatch {
                expected: "non-empty square CSC matrix".to_string(),
                actual: format!("{}x{}", permuted_csc.nrows, permuted_csc.ncols),
            });
        }
        if permuted_csc.col_ptr.len() != n + 1
            || permuted_csc.col_ptr[n] != permuted_csc.row_idx.len()
            || permuted_csc.row_idx.len() != permuted_csc.values.len()
        {
            return Err(SpatialError::InvalidCsrStructure {
                detail: "inconsistent CSC array lengths in SparseLuFactors::factorize".to_string(),
            });
        }
        if sym_perm.len() != n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("sym_perm length {n}"),
                actual: format!("sym_perm length {}", sym_perm.len()),
            });
        }
        if !pivot_threshold.is_finite() || pivot_threshold <= 0.0 || pivot_threshold > 1.0 {
            return Err(SpatialError::InvalidParameter {
                name: "pivot_threshold",
                detail: format!("pivot_threshold must be in (0.0, 1.0], got {pivot_threshold}"),
            });
        }

        // Validate sym_perm is a bijection and build inverse.
        let mut sym_inv_perm = vec![usize::MAX; n];
        for (new_idx, &old_idx) in sym_perm.iter().enumerate() {
            if old_idx >= n || sym_inv_perm[old_idx] != usize::MAX {
                return Err(SpatialError::InvalidParameter {
                    name: "sym_perm",
                    detail: "sym_perm is not a valid permutation of 0..n".to_string(),
                });
            }
            sym_inv_perm[old_idx] = new_idx;
        }

        // Compute 1-norm (max column abs sum) for singularity detection.
        let mut norm_1 = 0.0_f64;
        for j in 0..n {
            let mut col_sum = 0.0_f64;
            let start = permuted_csc.col_ptr[j];
            let end = permuted_csc.col_ptr[j + 1];
            for idx in start..end {
                let v = permuted_csc.values[idx];
                if !v.is_finite() {
                    return Err(SpatialError::NonFiniteInput {
                        context: "SparseLuFactors::factorize",
                    });
                }
                col_sum += v.abs();
            }
            if col_sum > norm_1 {
                norm_1 = col_sum;
            }
        }
        let eps_sing = 1e-14 * norm_1.max(1.0);

        let nnz_est = (permuted_csc.values.len() * 4).max(n);
        let mut l_col_ptr = Vec::with_capacity(n + 1);
        let mut l_row_idx = Vec::with_capacity(nnz_est);
        let mut l_val = Vec::with_capacity(nnz_est);
        l_col_ptr.push(0);

        let mut u_col_ptr = Vec::with_capacity(n + 1);
        let mut u_row_idx = Vec::with_capacity(nnz_est);
        let mut u_val = Vec::with_capacity(nnz_est);
        u_col_ptr.push(0);

        let mut u_diag = vec![0.0; n];

        // pinv[unpermuted_row] = pivot column k, or usize::MAX if not yet pivotal.
        let mut pinv = vec![usize::MAX; n];
        // p_order[k] = unpermuted_row chosen as pivot at step k.
        let mut p_order = vec![0usize; n];

        // Reusable sparse workspace across all columns.
        let mut x = vec![0.0_f64; n];
        let mut piv_stamp = vec![usize::MAX; n];
        let mut low_stamp = vec![usize::MAX; n];
        let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
        let mut topo_post: Vec<usize> = Vec::new();
        let mut lower_rows: Vec<usize> = Vec::new();
        let mut u_entries: Vec<(usize, f64)> = Vec::new();

        for j in 0..n {
            topo_post.clear();
            lower_rows.clear();

            let col_start = permuted_csc.col_ptr[j];
            let col_end = permuted_csc.col_ptr[j + 1];

            // Scatter A[:, j] into x and seed iterative DFS from pivotal rows.
            for idx in col_start..col_end {
                let row = permuted_csc.row_idx[idx];
                if row >= n {
                    return Err(SpatialError::InvalidCsrStructure {
                        detail: format!("CSC row index {row} out of bounds for n = {n}"),
                    });
                }
                x[row] += permuted_csc.values[idx];
                let k = pinv[row];
                if k == usize::MAX {
                    if low_stamp[row] != j {
                        low_stamp[row] = j;
                        lower_rows.push(row);
                    }
                } else if piv_stamp[k] != j {
                    piv_stamp[k] = j;
                    dfs_stack.push((k, l_col_ptr[k]));
                    while let Some((cur_k, cur_ptr)) = dfs_stack.pop() {
                        let end_k = l_col_ptr[cur_k + 1];
                        if cur_ptr < end_k {
                            // Resume cur_k at cur_ptr + 1 after exploring child.
                            dfs_stack.push((cur_k, cur_ptr + 1));
                            let child_row = l_row_idx[cur_ptr];
                            let child_k = pinv[child_row];
                            if child_k == usize::MAX {
                                if low_stamp[child_row] != j {
                                    low_stamp[child_row] = j;
                                    lower_rows.push(child_row);
                                }
                            } else if piv_stamp[child_k] != j {
                                piv_stamp[child_k] = j;
                                dfs_stack.push((child_k, l_col_ptr[child_k]));
                            }
                        } else {
                            topo_post.push(cur_k);
                        }
                    }
                }
            }

            // Sparse triangular solve L_{0:j, 0:j} * x = A[:, j] in topological order (4x unrolled).
            for &k in topo_post.iter().rev() {
                let piv_row = p_order[k];
                let xk = x[piv_row];
                if xk == 0.0 {
                    continue;
                }
                let start_k = l_col_ptr[k];
                let end_k = l_col_ptr[k + 1];
                let rows_k = &l_row_idx[start_k..end_k];
                let vals_k = &l_val[start_k..end_k];
                let mut p = 0usize;
                let len_k = vals_k.len();
                while p + 4 <= len_k {
                    x[rows_k[p]] -= vals_k[p] * xk;
                    x[rows_k[p + 1]] -= vals_k[p + 1] * xk;
                    x[rows_k[p + 2]] -= vals_k[p + 2] * xk;
                    x[rows_k[p + 3]] -= vals_k[p + 3] * xk;
                    p += 4;
                }
                while p < len_k {
                    x[rows_k[p]] -= vals_k[p] * xk;
                    p += 1;
                }
            }

            // Threshold partial pivoting over non-pivotal rows in lower_rows.
            let mut max_abs = 0.0_f64;
            let mut max_row = usize::MAX;
            for &r in &lower_rows {
                let v = x[r].abs();
                if v > max_abs {
                    max_abs = v;
                    max_row = r;
                }
            }
            if max_row == usize::MAX || !max_abs.is_finite() || max_abs <= eps_sing {
                // Clean up workspace before returning error.
                for &k in &topo_post {
                    x[p_order[k]] = 0.0;
                }
                for &r in &lower_rows {
                    x[r] = 0.0;
                }
                return Err(SpatialError::NonInvertibleSpatialMatrix {
                    parameter: 0.0,
                    detail: format!(
                        "zero or near-zero pivot ({max_abs:.3e}) at column {j} in sparse LU"
                    ),
                });
            }

            let piv_row = if pinv[j] == usize::MAX
                && low_stamp[j] == j
                && x[j].abs() >= pivot_threshold * max_abs
                && x[j].abs() > eps_sing
            {
                j
            } else {
                max_row
            };

            let piv_val = x[piv_row];
            pinv[piv_row] = j;
            p_order[j] = piv_row;
            u_diag[j] = piv_val;

            // Emit column j of U (sorted by row index k < j, with diagonal j last).
            u_entries.clear();
            for &k in &topo_post {
                let val = x[p_order[k]];
                x[p_order[k]] = 0.0;
                if val != 0.0 {
                    u_entries.push((k, val));
                }
            }
            u_entries.sort_unstable_by_key(|&(k, _)| k);
            for &(k, val) in &u_entries {
                u_row_idx.push(k);
                u_val.push(val);
            }
            u_row_idx.push(j);
            u_val.push(piv_val);
            u_col_ptr.push(u_row_idx.len());

            // Emit column j of L (still using unpermuted row indices; remapped at the end).
            for &r in &lower_rows {
                let val = x[r];
                x[r] = 0.0;
                if r != piv_row && val != 0.0 {
                    l_row_idx.push(r);
                    l_val.push(val / piv_val);
                }
            }
            l_col_ptr.push(l_row_idx.len());
        }

        // Remap L row indices through pinv so L is lower-triangular in P-row coordinates,
        // and sort each column's row indices for canonical CSC layout.
        let mut col_buf: Vec<(usize, f64)> = Vec::new();
        for j in 0..n {
            let start = l_col_ptr[j];
            let end = l_col_ptr[j + 1];
            col_buf.clear();
            for idx in start..end {
                let perm_row = pinv[l_row_idx[idx]];
                col_buf.push((perm_row, l_val[idx]));
            }
            col_buf.sort_unstable_by_key(|&(r, _)| r);
            for (offset, &(r, v)) in col_buf.iter().enumerate() {
                l_row_idx[start + offset] = r;
                l_val[start + offset] = v;
            }
        }

        let row_perm_sign = permutation_sign(&p_order);

        Ok(Self {
            n,
            sym_perm,
            sym_inv_perm,
            row_perm: p_order,
            row_perm_sign,
            l: CscMatrix {
                nrows: n,
                ncols: n,
                col_ptr: l_col_ptr,
                row_idx: l_row_idx,
                values: l_val,
            },
            u: CscMatrix {
                nrows: n,
                ncols: n,
                col_ptr: u_col_ptr,
                row_idx: u_row_idx,
                values: u_val,
            },
            u_diag,
        })
    }

    /// Computes sign-verified `ln det(A)` via Kahan summation over `ln |u_{jj}|`.
    ///
    /// Returns `SpatialError::NonInvertibleSpatialMatrix` if the determinant is non-positive or singular.
    pub fn log_det_positive(&self, parameter: f64) -> SpatialResult<f64> {
        let mut sign: i8 = self.row_perm_sign;
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for &u in &self.u_diag {
            if !u.is_finite() || u == 0.0 {
                return Err(SpatialError::NonInvertibleSpatialMatrix {
                    parameter,
                    detail: "singular U pivot encountered in log_det_positive".to_string(),
                });
            }
            if u < 0.0 {
                sign = -sign;
            }
            let term = u.abs().ln();
            let t = sum + term;
            if sum.abs() >= term.abs() {
                comp += (sum - t) + term;
            } else {
                comp += (term - t) + sum;
            }
            sum = t;
        }
        if sign <= 0 {
            return Err(SpatialError::NonInvertibleSpatialMatrix {
                parameter,
                detail: "det(I - parameter * W) <= 0 (outside connected eigenvalue domain)"
                    .to_string(),
            });
        }
        Ok(sum + comp)
    }

    /// Solves `A x = b` into preallocated `out` using workspace `work` (zero heap allocations).
    pub fn solve_into(&self, b: &[f64], work: &mut [f64], out: &mut [f64]) -> SpatialResult<()> {
        let n = self.n;
        if b.len() != n || work.len() != n || out.len() != n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("slices of length {n}"),
                actual: format!("b={}, work={}, out={}", b.len(), work.len(), out.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "SparseLuFactors::solve_into",
            });
        }

        // work = P Q b
        for k in 0..n {
            work[k] = b[self.sym_perm[self.row_perm[k]]];
        }

        // Forward solve L * work = P Q b
        for j in 0..n {
            let yj = work[j];
            if yj == 0.0 {
                continue;
            }
            let start = self.l.col_ptr[j];
            let end = self.l.col_ptr[j + 1];
            for idx in start..end {
                work[self.l.row_idx[idx]] -= self.l.values[idx] * yj;
            }
        }

        // Backward solve U * z = work
        for j in (0..n).rev() {
            let zj = work[j] / self.u_diag[j];
            work[j] = zj;
            if zj == 0.0 {
                continue;
            }
            let start = self.u.col_ptr[j];
            let end = self.u.col_ptr[j + 1];
            for idx in start..end.saturating_sub(1) {
                work[self.u.row_idx[idx]] -= self.u.values[idx] * zj;
            }
        }

        // out = Q^T z
        for new_idx in 0..n {
            out[self.sym_perm[new_idx]] = work[new_idx];
        }
        Ok(())
    }

    /// Solves `A x = b` in the original (unpermuted) coordinate order.
    pub fn solve(&self, b: &[f64]) -> SpatialResult<Vec<f64>> {
        let mut work = vec![0.0_f64; self.n];
        let mut out = vec![0.0_f64; self.n];
        self.solve_into(b, &mut work, &mut out)?;
        Ok(out)
    }

    /// Solves `A^T x = b` into preallocated `out` using workspace `work` (zero heap allocations).
    pub fn solve_transpose_into(
        &self,
        b: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) -> SpatialResult<()> {
        let n = self.n;
        if b.len() != n || work.len() != n || out.len() != n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("slices of length {n}"),
                actual: format!("b={}, work={}, out={}", b.len(), work.len(), out.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "SparseLuFactors::solve_transpose_into",
            });
        }

        // work = Q b, tracking first nonzero index to skip leading zeros in U^T forward sweep.
        let mut first_nz = n;
        for new_idx in 0..n {
            let val = b[self.sym_perm[new_idx]];
            work[new_idx] = val;
            if val != 0.0 && new_idx < first_nz {
                first_nz = new_idx;
            }
        }

        // Forward solve U^T * work = Q b
        for j in first_nz..n {
            let start = self.u.col_ptr[j];
            let end = self.u.col_ptr[j + 1];
            let mut sum = work[j];
            for idx in start..end.saturating_sub(1) {
                let r = self.u.row_idx[idx];
                if r >= first_nz {
                    sum -= self.u.values[idx] * work[r];
                }
            }
            work[j] = sum / self.u_diag[j];
        }

        // Backward solve L^T * z = work
        for j in (0..n).rev() {
            let start = self.l.col_ptr[j];
            let end = self.l.col_ptr[j + 1];
            let mut sum = work[j];
            for idx in start..end {
                sum -= self.l.values[idx] * work[self.l.row_idx[idx]];
            }
            work[j] = sum;
        }

        // out = Q^T P^T z
        for k in 0..n {
            out[self.sym_perm[self.row_perm[k]]] = work[k];
        }
        Ok(())
    }

    /// Solves `A^T x = b` in the original (unpermuted) coordinate order.
    pub fn solve_transpose(&self, b: &[f64]) -> SpatialResult<Vec<f64>> {
        let mut work = vec![0.0_f64; self.n];
        let mut out = vec![0.0_f64; self.n];
        self.solve_transpose_into(b, &mut work, &mut out)?;
        Ok(out)
    }

    /// Solves `A Z = [e_{j_0}, ..., e_{j_{count-1}}]` for up to 8 pivot-ordered unit basis columns
    /// `k in start_k..start_k+count` simultaneously (`j_lane = sym_perm[row_perm[start_k + lane]]`).
    ///
    /// Grouping by pivot row index `k` guarantees `min_k = start_k`, skipping ~50% of forward `L`
    /// elimination on average while preserving strict IEEE-754 parity.
    pub(crate) fn solve_unit_pivot_block8(
        &self,
        start_k: usize,
        count: usize,
        work: &mut [[f64; 8]],
        out: &mut [[f64; 8]],
    ) {
        let n = self.n;
        work.fill([0.0; 8]);
        for lane in 0..count {
            work[start_k + lane][lane] = 1.0;
        }

        // Forward solve L * work = P Q E_block starting directly at `start_k`.
        for j in start_k..n {
            let yj = work[j];
            if yj == [0.0; 8] {
                continue;
            }
            let start = self.l.col_ptr[j];
            let end = self.l.col_ptr[j + 1];
            for idx in start..end {
                let r = self.l.row_idx[idx];
                let lv = self.l.values[idx];
                let dst = &mut work[r];
                for lane in 0..8 {
                    dst[lane] -= lv * yj[lane];
                }
            }
        }

        // Backward solve U * z = work.
        for j in (0..n).rev() {
            let diag = self.u_diag[j];
            let mut zj = work[j];
            if zj == [0.0; 8] {
                continue;
            }
            let inv_d = 1.0 / diag;
            for v in &mut zj {
                *v *= inv_d;
            }
            work[j] = zj;
            let start = self.u.col_ptr[j];
            let end = self.u.col_ptr[j + 1].saturating_sub(1);
            for idx in start..end {
                let r = self.u.row_idx[idx];
                let uv = self.u.values[idx];
                let dst = &mut work[r];
                for lane in 0..8 {
                    dst[lane] -= uv * zj[lane];
                }
            }
        }

        // out = Q^T z
        for new_idx in 0..n {
            out[self.sym_perm[new_idx]] = work[new_idx];
        }
    }

    /// Solves `A^T R = [b_0, ..., b_{count-1}]` for up to 8 arbitrary sparse CSR rows simultaneously
    /// using contiguous 8-wide SIMD FMAs and zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_transpose_csr_row_list_block8(
        &self,
        w_row_ptr: &[usize],
        w_col_idx: &[usize],
        w_values: &[f64],
        rows: &[usize],
        work: &mut [[f64; 8]],
        out: &mut [[f64; 8]],
    ) {
        let n = self.n;
        work.fill([0.0; 8]);
        let mut first_nz = n;
        for (lane, &row) in rows.iter().enumerate() {
            let s = w_row_ptr[row];
            let e = w_row_ptr[row + 1];
            for idx in s..e {
                let v = w_values[idx];
                if v != 0.0 {
                    let new_idx = self.sym_inv_perm[w_col_idx[idx]];
                    work[new_idx][lane] = v;
                    if new_idx < first_nz {
                        first_nz = new_idx;
                    }
                }
            }
        }

        // Forward solve U^T * work = Q B_block starting from first_nz.
        for j in first_nz..n {
            let start = self.u.col_ptr[j];
            let end = self.u.col_ptr[j + 1].saturating_sub(1);
            let mut sum = work[j];
            for idx in start..end {
                let r = self.u.row_idx[idx];
                if r >= first_nz {
                    let uv = self.u.values[idx];
                    let wr = work[r];
                    for lane in 0..8 {
                        sum[lane] -= uv * wr[lane];
                    }
                }
            }
            let inv_d = 1.0 / self.u_diag[j];
            for v in &mut sum {
                *v *= inv_d;
            }
            work[j] = sum;
        }

        // Backward solve L^T * z = work.
        for j in (0..n).rev() {
            let start = self.l.col_ptr[j];
            let end = self.l.col_ptr[j + 1];
            let mut sum = work[j];
            for idx in start..end {
                let lv = self.l.values[idx];
                let wr = work[self.l.row_idx[idx]];
                for lane in 0..8 {
                    sum[lane] -= lv * wr[lane];
                }
            }
            work[j] = sum;
        }

        // out = Q^T P^T z
        for k in 0..n {
            out[self.sym_perm[self.row_perm[k]]] = work[k];
        }
    }
}

/// Precomputed symbolic LU sparsity pattern assuming diagonal pivoting (`P = I`).
///
/// For diagonally dominant or M-matrix-like `Q (I - rho * W) Q^T`, this eliminates all DFS
/// graph traversal, topological sorting, and dynamic `Vec` pushes during numeric factorization.
/// Numeric execution still checks `pivot_threshold` at every column and falls back immediately
/// to full Gilbert-Peierls threshold partial pivoting if any column requires a row swap.
#[derive(Debug, Clone)]
pub(crate) struct StaticDiagLuPattern {
    n: usize,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    u_col_ptr: Vec<usize>,
    u_row_idx: Vec<usize>,
}

impl StaticDiagLuPattern {
    /// Builds the symbolic LU structure for `Q (I - rho * W) Q^T` from zero-diagonal `Q W Q^T`.
    ///
    /// Returns `None` if symbolic fill exceeds `max_nnz`, signaling dynamic fallback.
    pub(crate) fn build_from_permuted_w(permuted_w: &CscMatrix, max_nnz: usize) -> Option<Self> {
        let n = permuted_w.ncols;
        let mut l_col_ptr = Vec::with_capacity(n + 1);
        let mut l_row_idx = Vec::with_capacity((permuted_w.values.len() * 3).max(n));
        let mut u_col_ptr = Vec::with_capacity(n + 1);
        let mut u_row_idx = Vec::with_capacity((permuted_w.values.len() * 3).max(n));
        l_col_ptr.push(0);
        u_col_ptr.push(0);

        let mut u_stamp = vec![0usize; n];
        let mut l_stamp = vec![0usize; n];
        let mut stack: Vec<usize> = Vec::with_capacity(n);
        let mut col_u: Vec<usize> = Vec::with_capacity(64);
        let mut col_l: Vec<usize> = Vec::with_capacity(64);

        for j in 0..n {
            let mark = j + 1;
            col_u.clear();
            col_l.clear();
            let cs = permuted_w.col_ptr[j];
            let ce = permuted_w.col_ptr[j + 1];

            for &row in &permuted_w.row_idx[cs..ce] {
                if row > j {
                    if l_stamp[row] != mark {
                        l_stamp[row] = mark;
                        col_l.push(row);
                    }
                } else if row < j && u_stamp[row] != mark {
                    u_stamp[row] = mark;
                    col_u.push(row);
                    stack.push(row);
                    while let Some(cur) = stack.pop() {
                        let ls = l_col_ptr[cur];
                        let le = l_col_ptr[cur + 1];
                        for &child in &l_row_idx[ls..le] {
                            if child < j {
                                if u_stamp[child] != mark {
                                    u_stamp[child] = mark;
                                    col_u.push(child);
                                    stack.push(child);
                                }
                            } else if child > j && l_stamp[child] != mark {
                                l_stamp[child] = mark;
                                col_l.push(child);
                            }
                        }
                    }
                }
            }

            if l_row_idx.len() + col_l.len() + u_row_idx.len() + col_u.len() > max_nnz {
                return None;
            }
            col_u.sort_unstable();
            col_l.sort_unstable();
            u_row_idx.extend_from_slice(&col_u);
            l_row_idx.extend_from_slice(&col_l);
            u_col_ptr.push(u_row_idx.len());
            l_col_ptr.push(l_row_idx.len());
        }

        Some(Self {
            n,
            l_col_ptr,
            l_row_idx,
            u_col_ptr,
            u_row_idx,
        })
    }

    #[inline]
    pub(crate) fn l_nnz(&self) -> usize {
        self.l_row_idx.len()
    }
}

/// Reusable workspace for zero-allocation Gilbert-Peierls Sparse LU log-determinant evaluations.
#[derive(Debug, Clone)]
pub(crate) struct SparseLuWorkspace {
    x: Vec<f64>,
    pinv: Vec<usize>,
    p_order: Vec<usize>,
    piv_stamp: Vec<usize>,
    low_stamp: Vec<usize>,
    stamp_gen: usize,
    dfs_stack: Vec<(usize, usize)>,
    topo_post: Vec<usize>,
    lower_rows: Vec<usize>,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_val: Vec<f64>,
    static_l_val: Vec<f64>,
    u_diag: Vec<f64>,
    visited: Vec<bool>,
}

impl SparseLuWorkspace {
    /// Allocates a reusable Sparse LU workspace sized for `n` spatial units and estimated `nnz`.
    #[must_use]
    pub(crate) fn new(n: usize, base_nnz: usize) -> Self {
        let nnz_est = (base_nnz * 4).max(n);
        Self {
            x: vec![0.0_f64; n],
            pinv: vec![usize::MAX; n],
            p_order: vec![0usize; n],
            piv_stamp: vec![0usize; n],
            low_stamp: vec![0usize; n],
            stamp_gen: 0,
            dfs_stack: Vec::with_capacity(n),
            topo_post: Vec::with_capacity(n),
            lower_rows: Vec::with_capacity(n),
            l_col_ptr: Vec::with_capacity(n + 1),
            l_row_idx: Vec::with_capacity(nnz_est),
            l_val: Vec::with_capacity(nnz_est),
            static_l_val: Vec::new(),
            u_diag: vec![0.0_f64; n],
            visited: vec![false; n],
        }
    }

    /// Pre-sizes static `L` numeric storage when a [`StaticDiagLuPattern`] is available.
    pub(crate) fn ensure_static_capacity(&mut self, l_nnz: usize) {
        if self.static_l_val.len() < l_nnz {
            self.static_l_val.resize(l_nnz, 0.0_f64);
        }
    }
}

/// Fast zero-DFS numeric Sparse LU log-determinant using a precomputed diagonal-pivot pattern.
///
/// Returns `Ok(Some(log_det))` when diagonal pivoting satisfies `pivot_threshold` at every column,
/// `Ok(None)` when any column needs an off-diagonal pivot swap (caller falls back to dynamic
/// Gilbert-Peierls), or `Err(...)` when the matrix is singular or has non-positive determinant.
pub(crate) fn sparse_lu_log_det_static_diag(
    permuted_w: &CscMatrix,
    max_w_col_abs_sum: f64,
    pat: &StaticDiagLuPattern,
    pivot_threshold: f64,
    rho: f64,
    ws: &mut SparseLuWorkspace,
) -> SpatialResult<Option<f64>> {
    let n = pat.n;
    ws.ensure_static_capacity(pat.l_nnz());
    let neg_rho = -rho;
    let eps_sing = 1e-14 * (1.0 + rho.abs() * max_w_col_abs_sum).max(1.0);
    let mut sign: i8 = 1;

    for j in 0..n {
        // Scatter column j of I - rho * W.
        let cs = permuted_w.col_ptr[j];
        let ce = permuted_w.col_ptr[j + 1];
        for idx in cs..ce {
            ws.x[permuted_w.row_idx[idx]] += neg_rho * permuted_w.values[idx];
        }
        ws.x[j] += 1.0;

        // Eliminate strictly upper nonzeros in ascending (exact topological) order.
        let us = pat.u_col_ptr[j];
        let ue = pat.u_col_ptr[j + 1];
        let u_rows = &pat.u_row_idx[us..ue];
        for &k in u_rows {
            let xk = ws.x[k];
            if xk != 0.0 {
                let ls = pat.l_col_ptr[k];
                let le = pat.l_col_ptr[k + 1];
                let rows_k = &pat.l_row_idx[ls..le];
                let vals_k = &ws.static_l_val[ls..le];
                let mut p = 0usize;
                let len_k = vals_k.len();
                while p + 4 <= len_k {
                    ws.x[rows_k[p]] -= vals_k[p] * xk;
                    ws.x[rows_k[p + 1]] -= vals_k[p + 1] * xk;
                    ws.x[rows_k[p + 2]] -= vals_k[p + 2] * xk;
                    ws.x[rows_k[p + 3]] -= vals_k[p + 3] * xk;
                    p += 4;
                }
                while p < len_k {
                    ws.x[rows_k[p]] -= vals_k[p] * xk;
                    p += 1;
                }
            }
        }

        let diag = ws.x[j];
        let diag_abs = diag.abs();
        let ls_j = pat.l_col_ptr[j];
        let le_j = pat.l_col_ptr[j + 1];
        let l_rows_j = &pat.l_row_idx[ls_j..le_j];
        let mut max_abs = diag_abs;
        let mut any_non_finite = !diag.is_finite();
        for &r in l_rows_j {
            let v = ws.x[r];
            if !v.is_finite() {
                any_non_finite = true;
                break;
            }
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        if any_non_finite
            || max_abs <= eps_sing
            || diag_abs <= eps_sing
            || diag_abs < pivot_threshold * max_abs
        {
            for &k in u_rows {
                ws.x[k] = 0.0;
            }
            ws.x[j] = 0.0;
            for &r in l_rows_j {
                ws.x[r] = 0.0;
            }
            return Ok(None);
        }

        ws.u_diag[j] = diag;
        if diag < 0.0 {
            sign = -sign;
        }
        let inv_diag = 1.0 / diag;
        let vals_j = &mut ws.static_l_val[ls_j..le_j];
        for (dst, &r) in vals_j.iter_mut().zip(l_rows_j.iter()) {
            *dst = ws.x[r] * inv_diag;
            ws.x[r] = 0.0;
        }
        ws.x[j] = 0.0;
        for &k in u_rows {
            ws.x[k] = 0.0;
        }
    }

    if sign <= 0 {
        return Err(SpatialError::NonInvertibleSpatialMatrix {
            parameter: rho,
            detail: "det(I - parameter * W) <= 0 (outside connected eigenvalue domain)".to_string(),
        });
    }
    let mut acc = NeumaierAccumulator::new();
    for &u in &ws.u_diag {
        acc.add(u.abs().ln());
    }
    Ok(Some(acc.total()))
}

/// Fast zero-DFS Sparse LU factorization using a precomputed diagonal-pivot pattern.
///
/// Returns `Ok(Some((log_det, factors)))` when diagonal pivoting succeeds at every column,
/// or `Ok(None)` so the caller falls back to full threshold partial pivoting.
pub(crate) fn sparse_lu_factorize_static_diag(
    permuted_w: &CscMatrix,
    max_w_col_abs_sum: f64,
    pat: &StaticDiagLuPattern,
    sym_perm: &[usize],
    pivot_threshold: f64,
    rho: f64,
) -> SpatialResult<Option<(f64, SparseLuFactors)>> {
    let n = pat.n;
    let neg_rho = -rho;
    let eps_sing = 1e-14 * (1.0 + rho.abs() * max_w_col_abs_sum).max(1.0);
    let mut sign: i8 = 1;

    let mut x = vec![0.0_f64; n];
    let mut l_val = vec![0.0_f64; pat.l_nnz()];
    let mut u_val = Vec::with_capacity(pat.u_row_idx.len() + n);
    let mut u_row_idx = Vec::with_capacity(pat.u_row_idx.len() + n);
    let mut u_col_ptr = Vec::with_capacity(n + 1);
    u_col_ptr.push(0);
    let mut u_diag = vec![0.0_f64; n];

    for j in 0..n {
        let cs = permuted_w.col_ptr[j];
        let ce = permuted_w.col_ptr[j + 1];
        for idx in cs..ce {
            x[permuted_w.row_idx[idx]] += neg_rho * permuted_w.values[idx];
        }
        x[j] += 1.0;

        let us = pat.u_col_ptr[j];
        let ue = pat.u_col_ptr[j + 1];
        let u_rows = &pat.u_row_idx[us..ue];
        for &k in u_rows {
            let xk = x[k];
            if xk != 0.0 {
                let ls = pat.l_col_ptr[k];
                let le = pat.l_col_ptr[k + 1];
                let rows_k = &pat.l_row_idx[ls..le];
                let vals_k = &l_val[ls..le];
                let mut p = 0usize;
                let len_k = vals_k.len();
                while p + 4 <= len_k {
                    x[rows_k[p]] -= vals_k[p] * xk;
                    x[rows_k[p + 1]] -= vals_k[p + 1] * xk;
                    x[rows_k[p + 2]] -= vals_k[p + 2] * xk;
                    x[rows_k[p + 3]] -= vals_k[p + 3] * xk;
                    p += 4;
                }
                while p < len_k {
                    x[rows_k[p]] -= vals_k[p] * xk;
                    p += 1;
                }
            }
        }

        let diag = x[j];
        let diag_abs = diag.abs();
        let ls_j = pat.l_col_ptr[j];
        let le_j = pat.l_col_ptr[j + 1];
        let l_rows_j = &pat.l_row_idx[ls_j..le_j];
        let mut max_abs = diag_abs;
        let mut any_non_finite = !diag.is_finite();
        for &r in l_rows_j {
            let v = x[r];
            if !v.is_finite() {
                any_non_finite = true;
                break;
            }
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        if any_non_finite
            || max_abs <= eps_sing
            || diag_abs <= eps_sing
            || diag_abs < pivot_threshold * max_abs
        {
            return Ok(None);
        }

        u_diag[j] = diag;
        if diag < 0.0 {
            sign = -sign;
        }
        for &k in u_rows {
            let val = x[k];
            x[k] = 0.0;
            if val != 0.0 {
                u_row_idx.push(k);
                u_val.push(val);
            }
        }
        u_row_idx.push(j);
        u_val.push(diag);
        u_col_ptr.push(u_row_idx.len());
        x[j] = 0.0;

        let inv_diag = 1.0 / diag;
        let vals_j = &mut l_val[ls_j..le_j];
        for (dst, &r) in vals_j.iter_mut().zip(l_rows_j.iter()) {
            *dst = x[r] * inv_diag;
            x[r] = 0.0;
        }
    }

    if sign <= 0 {
        return Err(SpatialError::NonInvertibleSpatialMatrix {
            parameter: rho,
            detail: "det(I - parameter * W) <= 0 (outside connected eigenvalue domain)".to_string(),
        });
    }
    let mut acc = NeumaierAccumulator::new();
    for &u in &u_diag {
        acc.add(u.abs().ln());
    }

    let mut sym_inv_perm = vec![0usize; n];
    for (new_idx, &old_idx) in sym_perm.iter().enumerate() {
        sym_inv_perm[old_idx] = new_idx;
    }
    let factors = SparseLuFactors {
        n,
        sym_perm: sym_perm.to_vec(),
        sym_inv_perm,
        row_perm: (0..n).collect(),
        row_perm_sign: 1,
        l: CscMatrix {
            nrows: n,
            ncols: n,
            col_ptr: pat.l_col_ptr.clone(),
            row_idx: pat.l_row_idx.clone(),
            values: l_val,
        },
        u: CscMatrix {
            nrows: n,
            ncols: n,
            col_ptr: u_col_ptr,
            row_idx: u_row_idx,
            values: u_val,
        },
        u_diag,
    };
    Ok(Some((acc.total(), factors)))
}

/// Evaluates exact sign-verified `ln det(A)` via Gilbert-Peierls Sparse LU reusing `ws` (zero inner heap allocations).
pub(crate) fn sparse_lu_log_det_with_workspace(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    pivot_threshold: f64,
    parameter: f64,
    ws: &mut SparseLuWorkspace,
) -> SpatialResult<f64> {
    let mut norm_1 = 0.0_f64;
    for j in 0..n {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        let mut col_sum = 0.0_f64;
        for &v in &values[start..end] {
            if !v.is_finite() {
                return Err(SpatialError::NonFiniteInput {
                    context: "linalg::sparse_lu_log_det_with_workspace",
                });
            }
            col_sum += v.abs();
        }
        if col_sum > norm_1 {
            norm_1 = col_sum;
        }
    }
    let eps_sing = 1e-14 * norm_1.max(1.0);

    ws.pinv.fill(usize::MAX);
    ws.l_col_ptr.clear();
    ws.l_col_ptr.push(0);
    ws.l_row_idx.clear();
    ws.l_val.clear();

    if ws.stamp_gen > usize::MAX - (n + 2) {
        ws.piv_stamp.fill(0);
        ws.low_stamp.fill(0);
        ws.stamp_gen = 0;
    }

    for j in 0..n {
        ws.stamp_gen += 1;
        let mark = ws.stamp_gen;
        ws.topo_post.clear();
        ws.lower_rows.clear();

        let col_start = col_ptr[j];
        let col_end = col_ptr[j + 1];

        for idx in col_start..col_end {
            let row = row_idx[idx];
            ws.x[row] += values[idx];
            let k = ws.pinv[row];
            if k == usize::MAX {
                if ws.low_stamp[row] != mark {
                    ws.low_stamp[row] = mark;
                    ws.lower_rows.push(row);
                }
            } else if ws.piv_stamp[k] != mark {
                ws.piv_stamp[k] = mark;
                ws.dfs_stack.push((k, ws.l_col_ptr[k]));
                while let Some((cur_k, cur_ptr)) = ws.dfs_stack.pop() {
                    let end_k = ws.l_col_ptr[cur_k + 1];
                    if cur_ptr < end_k {
                        ws.dfs_stack.push((cur_k, cur_ptr + 1));
                        let child_row = ws.l_row_idx[cur_ptr];
                        let child_k = ws.pinv[child_row];
                        if child_k == usize::MAX {
                            if ws.low_stamp[child_row] != mark {
                                ws.low_stamp[child_row] = mark;
                                ws.lower_rows.push(child_row);
                            }
                        } else if ws.piv_stamp[child_k] != mark {
                            ws.piv_stamp[child_k] = mark;
                            ws.dfs_stack.push((child_k, ws.l_col_ptr[child_k]));
                        }
                    } else {
                        ws.topo_post.push(cur_k);
                    }
                }
            }
        }

        for &k in ws.topo_post.iter().rev() {
            let piv_row = ws.p_order[k];
            let xk = ws.x[piv_row];
            if xk == 0.0 {
                continue;
            }
            let start_k = ws.l_col_ptr[k];
            let end_k = ws.l_col_ptr[k + 1];
            let rows_k = &ws.l_row_idx[start_k..end_k];
            let vals_k = &ws.l_val[start_k..end_k];
            let mut p = 0usize;
            let len_k = vals_k.len();
            while p + 4 <= len_k {
                ws.x[rows_k[p]] -= vals_k[p] * xk;
                ws.x[rows_k[p + 1]] -= vals_k[p + 1] * xk;
                ws.x[rows_k[p + 2]] -= vals_k[p + 2] * xk;
                ws.x[rows_k[p + 3]] -= vals_k[p + 3] * xk;
                p += 4;
            }
            while p < len_k {
                ws.x[rows_k[p]] -= vals_k[p] * xk;
                p += 1;
            }
        }

        let mut max_abs = 0.0_f64;
        let mut max_row = usize::MAX;
        for &r in &ws.lower_rows {
            let v = ws.x[r].abs();
            if v > max_abs {
                max_abs = v;
                max_row = r;
            }
        }
        if max_row == usize::MAX || !max_abs.is_finite() || max_abs <= eps_sing {
            for &k in &ws.topo_post {
                ws.x[ws.p_order[k]] = 0.0;
            }
            for &r in &ws.lower_rows {
                ws.x[r] = 0.0;
            }
            return Err(SpatialError::NonInvertibleSpatialMatrix {
                parameter,
                detail: format!(
                    "zero or near-zero pivot ({max_abs:.3e}) at column {j} in sparse LU"
                ),
            });
        }

        let piv_row = if ws.pinv[j] == usize::MAX
            && ws.low_stamp[j] == mark
            && ws.x[j].abs() >= pivot_threshold * max_abs
            && ws.x[j].abs() > eps_sing
        {
            j
        } else {
            max_row
        };

        let piv_val = ws.x[piv_row];
        ws.pinv[piv_row] = j;
        ws.p_order[j] = piv_row;
        ws.u_diag[j] = piv_val;

        for &k in &ws.topo_post {
            ws.x[ws.p_order[k]] = 0.0;
        }
        for &r in &ws.lower_rows {
            let val = ws.x[r];
            ws.x[r] = 0.0;
            if r != piv_row && val != 0.0 {
                ws.l_row_idx.push(r);
                ws.l_val.push(val / piv_val);
            }
        }
        ws.l_col_ptr.push(ws.l_row_idx.len());
    }

    // Compute row permutation sign using ws.visited (zero allocation).
    ws.visited.fill(false);
    let mut parity = 0usize;
    for i in 0..n {
        if ws.visited[i] {
            continue;
        }
        let mut cur = i;
        let mut cycle_len = 0usize;
        while !ws.visited[cur] {
            ws.visited[cur] = true;
            cur = ws.p_order[cur];
            cycle_len += 1;
        }
        if cycle_len > 1 {
            parity ^= (cycle_len - 1) & 1;
        }
    }
    let mut sign: i8 = if parity == 0 { 1 } else { -1 };

    let mut acc = NeumaierAccumulator::new();
    for &u in &ws.u_diag {
        if !u.is_finite() || u == 0.0 {
            return Err(SpatialError::NonInvertibleSpatialMatrix {
                parameter,
                detail: "singular U pivot encountered in sparse_lu_log_det".to_string(),
            });
        }
        if u < 0.0 {
            sign = -sign;
        }
        acc.add(u.abs().ln());
    }
    if sign <= 0 {
        return Err(SpatialError::NonInvertibleSpatialMatrix {
            parameter,
            detail: "det(I - parameter * W) <= 0 (outside connected eigenvalue domain)".to_string(),
        });
    }
    Ok(acc.total())
}

/// Zero-allocation column-major Householder QR workspace for repeated SEM profile likelihood evaluations.
#[derive(Debug, Clone)]
pub(crate) struct SemQrWorkspace {
    n: usize,
    k: usize,
    cols_buf: Vec<f64>,
    x_star_cols: Vec<f64>,
    col_norms: Vec<f64>,
    tau: Vec<f64>,
    r_mat: Vec<f64>,
    y_star: Vec<f64>,
    qty: Vec<f64>,
    beta: Vec<f64>,
    resid: Vec<f64>,
}

impl SemQrWorkspace {
    /// Allocates a reusable `(n x k)` SEM profile likelihood QR workspace.
    #[must_use]
    pub(crate) fn new(n: usize, k: usize) -> Self {
        Self {
            n,
            k,
            cols_buf: vec![0.0_f64; k * n],
            x_star_cols: vec![0.0_f64; k * n],
            col_norms: vec![0.0_f64; k],
            tau: vec![0.0_f64; k],
            r_mat: vec![0.0_f64; k * k],
            y_star: vec![0.0_f64; n],
            qty: vec![0.0_f64; n],
            beta: vec![0.0_f64; k],
            resid: vec![0.0_f64; n],
        }
    }

    /// Evaluates filtered `SSE(lambda) = ||(y - lambda W y) - (X - lambda W X) beta_hat(lambda)||_2^2`
    /// with zero heap allocations and 4x-unrolled column operations.
    pub(crate) fn eval_sse(
        &mut self,
        y: &[f64],
        y_l: &[f64],
        x_cols_flat: &[f64],
        xl_cols_flat: &[f64],
        lambda: f64,
    ) -> SpatialResult<f64> {
        let n = self.n;
        let k = self.k;

        // y_star = y - lambda * y_l (4x unrolled)
        self.y_star.copy_from_slice(y);
        axpy_neg_unrolled4(&mut self.y_star, lambda, y_l);

        // x_star_cols = x_cols_flat - lambda * xl_cols_flat (4x unrolled over contiguous k * n)
        self.x_star_cols.copy_from_slice(x_cols_flat);
        axpy_neg_unrolled4(&mut self.x_star_cols, lambda, xl_cols_flat);
        self.cols_buf.copy_from_slice(&self.x_star_cols);

        // Precompute column 2-norms for column-scale-invariant rank checking.
        self.col_norms.fill(0.0);
        for (j, cn_slot) in self.col_norms.iter_mut().enumerate() {
            let col = &self.cols_buf[j * n..(j + 1) * n];
            let mut max_abs = 0.0_f64;
            for &v in col {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs > 0.0 {
                let inv_m = 1.0 / max_abs;
                let mut sum_sq = 0.0_f64;
                for &v in col {
                    let s = v * inv_m;
                    sum_sq += s * s;
                }
                *cn_slot = max_abs * sum_sq.sqrt();
            }
        }

        // Column-major Householder QR factorization on self.cols_buf.
        for j in 0..k {
            let col_off = j * n;
            let mut max_abs = 0.0_f64;
            for &v in &self.cols_buf[col_off + j..col_off + n] {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                self.tau[j] = 0.0;
                continue;
            }
            let inv_max = 1.0 / max_abs;
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let tail_slice = &self.cols_buf[col_off + j..col_off + n];
            let (chunks, rem) = tail_slice.as_chunks::<4>();
            for ch in chunks {
                let a0 = ch[0] * inv_max;
                let a1 = ch[1] * inv_max;
                let a2 = ch[2] * inv_max;
                let a3 = ch[3] * inv_max;
                s0 += a0 * a0;
                s1 += a1 * a1;
                s2 += a2 * a2;
                s3 += a3 * a3;
            }
            let mut sum_sq = (s0 + s1) + (s2 + s3);
            for &v in rem {
                let a = v * inv_max;
                sum_sq += a * a;
            }
            let norm_x = max_abs * sum_sq.sqrt();
            let x0 = self.cols_buf[col_off + j];
            let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
            let v0 = x0 - alpha;

            self.cols_buf[col_off + j] = alpha;
            let inv_v0 = 1.0 / v0;
            for v in &mut self.cols_buf[col_off + j + 1..col_off + n] {
                *v *= inv_v0;
            }
            let t = -v0 / alpha;
            self.tau[j] = t;

            let (left, right) = self.cols_buf.split_at_mut((j + 1) * n);
            let v_tail = &left[col_off + j + 1..col_off + n];
            for c_rel in 0..(k - (j + 1)) {
                let c_slice = &mut right[c_rel * n..(c_rel + 1) * n];
                let dot = c_slice[j] + dot_unrolled4(v_tail, &c_slice[j + 1..n]);
                let scale = t * dot;
                c_slice[j] -= scale;
                axpy_neg_unrolled4(&mut c_slice[j + 1..n], scale, v_tail);
            }
        }

        self.r_mat.fill(0.0);
        for c in 0..k {
            let col_off = c * n;
            for r in 0..=c {
                self.r_mat[r * k + c] = self.cols_buf[col_off + r];
            }
        }

        let scale_factor = f64::EPSILON * (n.max(k) as f64);
        let mut rank = 0usize;
        for (i, &cn) in self.col_norms.iter().enumerate() {
            let d = self.r_mat[i * k + i].abs();
            if cn > 0.0 && d > scale_factor * cn && d > 0.0 {
                rank += 1;
            }
        }
        if rank < k {
            return Err(SpatialError::RankDeficientDesign { rank, cols: k });
        }

        // Apply Q^T to y_star in-place in self.qty.
        self.qty.copy_from_slice(&self.y_star);
        for j in 0..k {
            let t = self.tau[j];
            if t == 0.0 {
                continue;
            }
            let col_off = j * n;
            let v_tail = &self.cols_buf[col_off + j + 1..col_off + n];
            let dot = self.qty[j] + dot_unrolled4(v_tail, &self.qty[j + 1..n]);
            let scale = t * dot;
            self.qty[j] -= scale;
            axpy_neg_unrolled4(&mut self.qty[j + 1..n], scale, v_tail);
        }

        // Back-substitute R * beta = qty[..k].
        for i in (0..k).rev() {
            let mut sum = self.qty[i];
            for j in (i + 1)..k {
                sum -= self.r_mat[i * k + j] * self.beta[j];
            }
            let diag = self.r_mat[i * k + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(SpatialError::RankDeficientDesign { rank: i, cols: k });
            }
            self.beta[i] = sum / diag;
        }

        // Compute resid = y_star - X_star * beta (4x unrolled column accumulation).
        self.resid.copy_from_slice(&self.y_star);
        for c in 0..k {
            let bc = self.beta[c];
            if bc != 0.0 {
                axpy_neg_unrolled4(&mut self.resid, bc, &self.x_star_cols[c * n..(c + 1) * n]);
            }
        }
        let sse = kahan_dot(&self.resid, &self.resid);
        if !sse.is_finite() || sse <= 0.0 {
            return Err(SpatialError::DegenerateVariance {
                context: "models::fit_sem_mle (zero filtered SSE)",
            });
        }
        Ok(sse)
    }

    /// Computes the `(X_star^T X_star)^{-1}` matrix directly from the cached `R` factor of the
    /// most recent `eval_sse` call without re-allocating `X_star` or re-running Householder QR.
    pub(crate) fn extract_xtx_inverse(&self) -> SpatialResult<DenseMatrix> {
        let k = self.k;
        let mut r_inv = DenseMatrix::zeros(k, k)?;
        for col in 0..k {
            for i in (0..=col).rev() {
                let mut sum = if i == col { 1.0 } else { 0.0 };
                for j in (i + 1)..=col {
                    sum -= self.r_mat[i * k + j] * r_inv.data[j * k + col];
                }
                let diag = self.r_mat[i * k + i];
                if diag == 0.0 || !diag.is_finite() {
                    return Err(SpatialError::RankDeficientDesign { rank: i, cols: k });
                }
                r_inv.data[i * k + col] = sum / diag;
            }
        }

        let mut inv = DenseMatrix::zeros(k, k)?;
        for i in 0..k {
            for j in i..k {
                let mut sum = 0.0;
                for m in j..k {
                    sum += r_inv.data[i * k + m] * r_inv.data[j * k + m];
                }
                inv.data[i * k + j] = sum;
                inv.data[j * k + i] = sum;
            }
        }
        Ok(inv)
    }

    /// Returns copies of `(beta_hat, residuals)` from the most recent `eval_sse` call.
    #[must_use]
    pub(crate) fn extract_solution(&self) -> (Vec<f64>, Vec<f64>) {
        (self.beta.clone(), self.resid.clone())
    }
}

/// Computes the sign (`+1` or `-1`) of a permutation `perm` of `0..n`.
fn permutation_sign(perm: &[usize]) -> i8 {
    let n = perm.len();
    let mut visited = vec![false; n];
    let mut parity = 0usize;
    for i in 0..n {
        if visited[i] {
            continue;
        }
        let mut cur = i;
        let mut cycle_len = 0usize;
        while !visited[cur] {
            visited[cur] = true;
            cur = perm[cur];
            cycle_len += 1;
        }
        if cycle_len > 1 {
            parity ^= (cycle_len - 1) & 1;
        }
    }
    if parity == 0 {
        1
    } else {
        -1
    }
}

/// Computes a Reverse Cuthill-McKee (RCM) fill-reducing symmetric permutation for an undirected CSR adjacency list.
pub fn reverse_cuthill_mckee(
    n: usize,
    adj_ptr: &[usize],
    adj_idx: &[usize],
) -> SpatialResult<Vec<usize>> {
    validate_undirected_csr(n, adj_ptr, adj_idx)?;
    if n == 0 {
        return Ok(Vec::new());
    }

    let degrees: Vec<usize> = (0..n).map(|i| adj_ptr[i + 1] - adj_ptr[i]).collect();
    let mut visited = vec![false; n];
    let mut perm = Vec::with_capacity(n);
    let mut queue = VecDeque::new();
    let mut comp_order = Vec::new();
    let mut nbrs = Vec::new();

    // Scratch arrays for George-Liu pseudo-peripheral node finder.
    let mut level = vec![usize::MAX; n];
    let mut touched = Vec::new();

    while perm.len() < n {
        // Pick unvisited vertex of minimum degree.
        let mut start = usize::MAX;
        let mut best_deg = usize::MAX;
        for i in 0..n {
            if !visited[i] && degrees[i] < best_deg {
                best_deg = degrees[i];
                start = i;
            }
        }
        if start == usize::MAX {
            break;
        }

        // George-Liu pseudo-peripheral heuristic.
        let mut current = start;
        let mut best_ecc = 0usize;
        for _ in 0..8 {
            queue.clear();
            touched.clear();
            level[current] = 0;
            touched.push(current);
            queue.push_back(current);
            let mut max_lvl = 0usize;
            while let Some(u) = queue.pop_front() {
                let next_lvl = level[u] + 1;
                for &v in &adj_idx[adj_ptr[u]..adj_ptr[u + 1]] {
                    if !visited[v] && level[v] == usize::MAX {
                        level[v] = next_lvl;
                        if next_lvl > max_lvl {
                            max_lvl = next_lvl;
                        }
                        touched.push(v);
                        queue.push_back(v);
                    }
                }
            }
            let mut candidate = current;
            let mut cand_deg = usize::MAX;
            for &u in &touched {
                if level[u] == max_lvl && degrees[u] < cand_deg {
                    cand_deg = degrees[u];
                    candidate = u;
                }
            }
            for &u in &touched {
                level[u] = usize::MAX;
            }
            if max_lvl > best_ecc {
                best_ecc = max_lvl;
                current = candidate;
            } else {
                break;
            }
        }

        // Cuthill-McKee BFS from pseudo-peripheral vertex `current`.
        comp_order.clear();
        queue.clear();
        visited[current] = true;
        queue.push_back(current);
        while let Some(u) = queue.pop_front() {
            comp_order.push(u);
            nbrs.clear();
            for &v in &adj_idx[adj_ptr[u]..adj_ptr[u + 1]] {
                if !visited[v] {
                    nbrs.push(v);
                }
            }
            nbrs.sort_unstable_by_key(|&v| (degrees[v], v));
            for &v in &nbrs {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp_order.reverse();
        perm.extend_from_slice(&comp_order);
    }

    Ok(perm)
}

/// Computes a greedy Minimum Degree fill-reducing symmetric permutation for an undirected CSR adjacency list.
pub fn minimum_degree_ordering(
    n: usize,
    adj_ptr: &[usize],
    adj_idx: &[usize],
) -> SpatialResult<Vec<usize>> {
    validate_undirected_csr(n, adj_ptr, adj_idx)?;
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut adj: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let mut row: Vec<usize> = adj_idx[adj_ptr[i]..adj_ptr[i + 1]]
                .iter()
                .copied()
                .filter(|&v| v != i)
                .collect();
            row.sort_unstable();
            row.dedup();
            row
        })
        .collect();

    let mut eliminated = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::with_capacity(n * 2);
    for (i, nbrs) in adj.iter().enumerate() {
        heap.push(Reverse((nbrs.len(), i)));
    }

    let mut perm = Vec::with_capacity(n);
    let mut active: Vec<usize> = Vec::with_capacity(64);
    let mut merged: Vec<usize> = Vec::with_capacity(128);
    while perm.len() < n {
        let pivot = loop {
            if let Some(Reverse((deg, u))) = heap.pop() {
                if !eliminated[u] && adj[u].len() == deg {
                    break u;
                }
            } else {
                // Fallback if heap exhausted unexpectedly.
                let Some(u) = (0..n).find(|&idx| !eliminated[idx]) else {
                    return Ok(perm);
                };
                break u;
            }
        };

        eliminated[pivot] = true;
        perm.push(pivot);

        let nbrs = std::mem::take(&mut adj[pivot]);
        // `nbrs` is strictly ascending; filtering preserves ascending order.
        active.clear();
        active.extend(nbrs.into_iter().filter(|&v| !eliminated[v]));
        let active_len = active.len();
        for &u in &active {
            // Single linear two-pointer merge of sorted `adj[u] \ {pivot}` and sorted `active \ {u}`.
            merged.clear();
            let row = &adj[u];
            let mut ia = 0usize;
            let mut ib = 0usize;
            let rlen = row.len();
            while ia < rlen && ib < active_len {
                let a = row[ia];
                let b = active[ib];
                if a == pivot {
                    ia += 1;
                    continue;
                }
                if b == u {
                    ib += 1;
                    continue;
                }
                match a.cmp(&b) {
                    std::cmp::Ordering::Less => {
                        merged.push(a);
                        ia += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        merged.push(b);
                        ib += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        merged.push(a);
                        ia += 1;
                        ib += 1;
                    }
                }
            }
            while ia < rlen {
                let a = row[ia];
                if a != pivot {
                    merged.push(a);
                }
                ia += 1;
            }
            while ib < active_len {
                let b = active[ib];
                if b != u {
                    merged.push(b);
                }
                ib += 1;
            }
            std::mem::swap(&mut adj[u], &mut merged);
        }
        for &u in &active {
            heap.push(Reverse((adj[u].len(), u)));
        }
    }

    Ok(perm)
}

fn validate_undirected_csr(n: usize, adj_ptr: &[usize], adj_idx: &[usize]) -> SpatialResult<()> {
    if adj_ptr.len() != n + 1 {
        return Err(SpatialError::InvalidCsrStructure {
            detail: format!(
                "adjacency row_ptr length {} != n + 1 ({})",
                adj_ptr.len(),
                n + 1
            ),
        });
    }
    if adj_ptr[0] != 0 || adj_ptr[n] != adj_idx.len() {
        return Err(SpatialError::InvalidCsrStructure {
            detail: "adjacency row_ptr endpoints inconsistent with adj_idx".to_string(),
        });
    }
    for i in 0..n {
        if adj_ptr[i] > adj_ptr[i + 1] {
            return Err(SpatialError::InvalidCsrStructure {
                detail: format!("non-monotone adj_ptr at row {i}"),
            });
        }
    }
    for &v in adj_idx {
        if v >= n {
            return Err(SpatialError::InvalidCsrStructure {
                detail: format!("adjacency column index {v} >= n ({n})"),
            });
        }
    }
    Ok(())
}

/// Zero-allocation inline Neumaier compensated summation accumulator.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct NeumaierAccumulator {
    sum: f64,
    comp: f64,
}

impl NeumaierAccumulator {
    /// Creates an empty compensated accumulator.
    #[must_use]
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Incorporates a single term `x` with Neumaier compensation.
    #[inline]
    pub(crate) fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total `sum + comp`.
    #[must_use]
    #[inline]
    pub(crate) fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// 4x-unrolled inner product `a^T b` with pairwise lane reduction for NEON / AVX2 auto-vectorization.
#[must_use]
#[inline]
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += ac[0] * bc[0];
        acc1 += ac[1] * bc[1];
        acc2 += ac[2] * bc[2];
        acc3 += ac[3] * bc[3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

/// 4x-unrolled `dst[i] += scale * src[i]` for NEON / AVX2 auto-vectorization.
#[inline]
pub(crate) fn axpy_pos_unrolled4(dst: &mut [f64], scale: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        dc[0] += scale * sc[0];
        dc[1] += scale * sc[1];
        dc[2] += scale * sc[2];
        dc[3] += scale * sc[3];
    }
    for (d, &s) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d += scale * s;
    }
}

/// 4x-unrolled branchless Knuth TwoSum accumulation: `(out[i], comp[i]) += scale * src[i]`.
#[inline]
pub(crate) fn two_sum_axpy_unrolled4(out: &mut [f64], comp: &mut [f64], scale: f64, src: &[f64]) {
    let n = out.len().min(comp.len()).min(src.len());
    let (o_chunks, o_rem) = out[..n].as_chunks_mut::<4>();
    let (c_chunks, c_rem) = comp[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for ((oc, cc), sc) in o_chunks
        .iter_mut()
        .zip(c_chunks.iter_mut())
        .zip(s_chunks.iter())
    {
        for lane in 0..4 {
            let p = scale * sc[lane];
            let s = oc[lane];
            let t = s + p;
            let v = t - s;
            cc[lane] += (s - (t - v)) + (p - v);
            oc[lane] = t;
        }
    }
    for ((o, c), &s_val) in o_rem.iter_mut().zip(c_rem.iter_mut()).zip(s_rem.iter()) {
        let p = scale * s_val;
        let s = *o;
        let t = s + p;
        let v = t - s;
        *c += (s - (t - v)) + (p - v);
        *o = t;
    }
}

/// 4x-unrolled `dst[i] -= scale * src[i]` for NEON / AVX2 auto-vectorization.
#[inline]
pub(crate) fn axpy_neg_unrolled4(dst: &mut [f64], scale: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        dc[0] -= scale * sc[0];
        dc[1] -= scale * sc[1];
        dc[2] -= scale * sc[2];
        dc[3] -= scale * sc[3];
    }
    for (d, &s) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d -= scale * s;
    }
}

/// Compensated 4x-unrolled Neumaier/Kahan summation over an `f64` slice.
#[must_use]
pub fn kahan_sum(values: &[f64]) -> f64 {
    if values.len() < 16 {
        let mut acc = NeumaierAccumulator::new();
        for &x in values {
            acc.add(x);
        }
        return acc.total();
    }

    let mut acc0 = NeumaierAccumulator::new();
    let mut acc1 = NeumaierAccumulator::new();
    let mut acc2 = NeumaierAccumulator::new();
    let mut acc3 = NeumaierAccumulator::new();

    let (chunks, rem) = values.as_chunks::<4>();
    for ch in chunks {
        acc0.add(ch[0]);
        acc1.add(ch[1]);
        acc2.add(ch[2]);
        acc3.add(ch[3]);
    }
    for &x in rem {
        acc0.add(x);
    }

    let mut out = acc0;
    out.add(acc1.sum);
    out.add(acc2.sum);
    out.add(acc3.sum);
    out.add(acc1.comp);
    out.add(acc2.comp);
    out.add(acc3.comp);
    out.total()
}

/// Compensated 4x-unrolled Neumaier inner product of two equal-length `f64` slices.
#[must_use]
pub fn kahan_dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 16 {
        let mut acc = NeumaierAccumulator::new();
        for (&x, &y) in a[..n].iter().zip(b[..n].iter()) {
            acc.add(x * y);
        }
        return acc.total();
    }

    let mut acc0 = NeumaierAccumulator::new();
    let mut acc1 = NeumaierAccumulator::new();
    let mut acc2 = NeumaierAccumulator::new();
    let mut acc3 = NeumaierAccumulator::new();

    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0.add(ac[0] * bc[0]);
        acc1.add(ac[1] * bc[1]);
        acc2.add(ac[2] * bc[2]);
        acc3.add(ac[3] * bc[3]);
    }
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        acc0.add(x * y);
    }

    let mut out = acc0;
    out.add(acc1.sum);
    out.add(acc2.sum);
    out.add(acc3.sum);
    out.add(acc1.comp);
    out.add(acc2.comp);
    out.add(acc3.comp);
    out.total()
}

/// Numerically stable online mean and variance accumulator (Welford's algorithm).
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    /// Creates an empty accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Incorporates a single finite observation `x`.
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Returns the number of accumulated observations.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Returns the running arithmetic mean.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Returns the sum of squared deviations `sum (x_i - mean)^2`.
    #[must_use]
    pub const fn sum_sq_dev(&self) -> f64 {
        self.m2
    }

    /// Returns the population variance (`m2 / n`), or `None` if `count == 0`.
    #[must_use]
    pub fn variance_population(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }

    /// Returns the unbiased sample variance (`m2 / (n - 1)`), or `None` if `count < 2`.
    #[must_use]
    pub fn variance_sample(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }
}

/// Log-Gamma function `ln Gamma(z)` accurate to ~1e-15 via Lanczos approximation (`g = 7, n = 9`).
#[must_use]
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if !z.is_finite() {
        return f64::NAN;
    }
    if z < 0.5 {
        let sin_val = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - sin_val.abs().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower incomplete gamma function `P(a, x) = gamma(a, x) / Gamma(a)` via power series.
fn gamma_p_series(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..2_000 {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * (f64::EPSILON * 0.5) {
            break;
        }
    }
    let log_pref = a * x.ln() - x - ln_gamma(a);
    (sum * log_pref.exp()).clamp(0.0, 1.0)
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)` via modified Lentz CF.
fn gamma_q_cf(a: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=2_000 {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= f64::EPSILON * 2.0 {
            break;
        }
    }
    let log_pref = a * x.ln() - x - ln_gamma(a);
    (h * log_pref.exp()).clamp(0.0, 1.0)
}

/// Regularized lower incomplete gamma function `P(a, x)` for `a > 0, x >= 0`.
#[must_use]
pub fn gamma_p(a: f64, x: f64) -> f64 {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        (1.0 - gamma_q_cf(a, x)).clamp(0.0, 1.0)
    }
}

/// Regularized upper incomplete gamma function `Q(a, x)` for `a > 0, x >= 0`.
#[must_use]
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        (1.0 - gamma_p_series(a, x)).clamp(0.0, 1.0)
    } else {
        gamma_q_cf(a, x)
    }
}

/// Log-Beta function `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)`.
#[must_use]
pub fn ln_beta(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=500 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= f64::EPSILON * 2.0 {
            break;
        }
    }
    h
}

fn regularized_incomplete_beta_pair(x: f64, one_minus_x: f64, a: f64, b: f64) -> f64 {
    if !x.is_finite()
        || !one_minus_x.is_finite()
        || !a.is_finite()
        || !b.is_finite()
        || a <= 0.0
        || b <= 0.0
    {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if one_minus_x <= 0.0 || x >= 1.0 {
        return 1.0;
    }
    let log_bt = a * x.ln() + b * one_minus_x.ln() - ln_beta(a, b);
    let bt = log_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, one_minus_x) / b).clamp(0.0, 1.0)
    }
}

/// Regularized incomplete beta function `I_x(a, b)` accurate to ~1e-14 via modified Lentz CF.
#[must_use]
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    regularized_incomplete_beta_pair(x, 1.0 - x, a, b)
}

/// High-precision complementary error function `erfc(x)` in pure `f64` (relative error `<= 1e-14`).
#[must_use]
pub fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < 0.0 {
        return (2.0 - erfc_approx(-x)).clamp(0.0, 2.0);
    }
    if x > 27.5 {
        return 0.0;
    }
    gamma_q(0.5, x * x)
}

/// Standard normal cumulative distribution function `Phi(z)`.
#[must_use]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc_approx(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// Inverse standard normal CDF `Phi^{-1}(p)` for `p in (0, 1)` to ~1e-15 accuracy.
pub fn normal_inv_cdf(p: f64) -> SpatialResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "p",
            detail: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    // Peter Acklam's rational approximation as initial guess, followed by Halley refinement.
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for full f64 accuracy.
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for _ in 0..2 {
        let err = normal_cdf(x) - p;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf == 0.0 {
            break;
        }
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Two-sided standard normal p-value `2 * (1 - Phi(|z|)) = erfc(|z| / sqrt(2))`.
pub fn normal_two_sided_p(z: f64) -> SpatialResult<f64> {
    if !z.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "linalg::normal_two_sided_p",
        });
    }
    Ok(erfc_approx(z.abs() * std::f64::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0))
}

/// Chi-squared cumulative distribution function `P(X <= x)` for `df` degrees of freedom.
pub fn chi2_cdf(x: f64, df: usize) -> SpatialResult<f64> {
    if !x.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "linalg::chi2_cdf",
        });
    }
    if df == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: "chi-squared degrees of freedom must be >= 1".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    Ok(gamma_p(0.5 * (df as f64), 0.5 * x).clamp(0.0, 1.0))
}

/// Upper-tail chi-squared survival probability `P(X >= stat)` for `df` degrees of freedom.
pub fn chi2_survival_p(stat: f64, df: usize) -> SpatialResult<f64> {
    if !stat.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "linalg::chi2_survival_p",
        });
    }
    if df == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: "chi-squared degrees of freedom must be >= 1".to_string(),
        });
    }
    if stat <= 0.0 {
        return Ok(1.0);
    }
    Ok(gamma_q(0.5 * (df as f64), 0.5 * stat).clamp(0.0, 1.0))
}

/// Inverse chi-squared CDF (quantile function) for `p in (0, 1)` to ~1e-13 accuracy.
pub fn chi2_inv_cdf(p: f64, df: usize) -> SpatialResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "p",
            detail: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    if df == 0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: "chi-squared degrees of freedom must be >= 1".to_string(),
        });
    }
    if df == 1 {
        let z = normal_inv_cdf(0.5 * (p + 1.0))?;
        return Ok(z * z);
    }
    if df == 2 {
        return Ok(-2.0 * (-p).ln_1p());
    }

    let k = df as f64;
    let a = 0.5 * k;
    let lg_a = ln_gamma(a);

    // Wilson-Hilferty cube-root normal approximation for initial guess.
    let z = normal_inv_cdf(p)?;
    let w = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
    let mut x = if w > 0.05 {
        k * w * w * w
    } else {
        ((p.ln() + a.ln() + lg_a) / a).exp().max(1e-30)
    };

    let mut lo = 0.0_f64;
    let mut hi = (k + 40.0 * (2.0 * k).sqrt()).max(x * 4.0);
    let mut expand_steps = 0usize;
    while gamma_p(a, 0.5 * hi) < p && hi < 1e150 && expand_steps < 100 {
        hi *= 2.0;
        expand_steps += 1;
    }
    if !hi.is_finite() {
        return Err(SpatialError::ConvergenceFailed {
            algorithm: "linalg::chi2_inv_cdf",
            iterations: expand_steps,
            detail: format!("failed to bracket chi2 quantile for p={p}, df={df}"),
        });
    }

    for _ in 0..40 {
        let cdf = gamma_p(a, 0.5 * x);
        let err = cdf - p;
        if err.abs() <= 1e-14 {
            break;
        }
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let log_pdf = (a - 1.0) * (0.5 * x).ln() - 0.5 * x - lg_a - (2.0_f64).ln();
        let pdf = log_pdf.exp();
        let cand = if pdf > 0.0 && pdf.is_finite() {
            x - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        let next_x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next_x - x).abs() <= 1e-14 * (1.0 + x) {
            x = next_x;
            break;
        }
        x = next_x;
    }
    Ok(x)
}

/// Student-t cumulative distribution function `P(T <= t)` for `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> SpatialResult<f64> {
    if !t.is_finite() || !df.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "linalg::student_t_cdf",
        });
    }
    if df <= 0.0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: format!("Student-t df must be > 0, got {df}"),
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let t2 = t * t;
    let denom = df + t2;
    let u = df / denom;
    let one_minus_u = t2 / denom;
    let ib = regularized_incomplete_beta_pair(u, one_minus_u, 0.5 * df, 0.5);
    if t > 0.0 {
        Ok((1.0 - 0.5 * ib).clamp(0.0, 1.0))
    } else {
        Ok((0.5 * ib).clamp(0.0, 1.0))
    }
}

/// Two-sided Student-t p-value `P(|T| >= |t|)` for `df > 0`.
pub fn student_t_two_sided_p(t: f64, df: f64) -> SpatialResult<f64> {
    if !t.is_finite() || !df.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "linalg::student_t_two_sided_p",
        });
    }
    if df <= 0.0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: format!("Student-t df must be > 0, got {df}"),
        });
    }
    if t == 0.0 {
        return Ok(1.0);
    }
    let t2 = t * t;
    let denom = df + t2;
    let u = df / denom;
    let one_minus_u = t2 / denom;
    Ok(regularized_incomplete_beta_pair(u, one_minus_u, 0.5 * df, 0.5).clamp(0.0, 1.0))
}

/// Inverse Student-t CDF (quantile function) for `p in (0, 1)` and `df > 0` to ~1e-13 accuracy.
pub fn student_t_inv_cdf(p: f64, df: f64) -> SpatialResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "p",
            detail: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: format!("Student-t df must be finite and > 0, got {df}"),
        });
    }
    if (p - 0.5).abs() <= f64::EPSILON {
        return Ok(0.0);
    }
    if (df - 1.0).abs() <= 1e-14 {
        return Ok((std::f64::consts::PI * (p - 0.5)).tan());
    }
    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let q_tail = 2.0 * p.min(1.0 - p); // target P(|T| >= |t|) = q_tail

    // Solve regularized_incomplete_beta(u, 0.5 * df, 0.5) = q_tail via safeguarded Newton on t > 0.
    let z = normal_inv_cdf(1.0 - 0.5 * q_tail)?;
    let g1 = (z * z * z + z) / (4.0 * df);
    let mut t = (z + g1).max(1e-8);
    let mut lo = 0.0_f64;
    let mut hi = (t * 4.0 + 10.0).max(10.0);
    let mut expand_steps = 0usize;
    while student_t_two_sided_p(hi, df)? > q_tail && hi < 1e150 && expand_steps < 100 {
        hi *= 2.0;
        expand_steps += 1;
    }
    if !hi.is_finite() {
        return Err(SpatialError::ConvergenceFailed {
            algorithm: "linalg::student_t_inv_cdf",
            iterations: expand_steps,
            detail: format!("failed to bracket Student-t quantile for p={p}, df={df}"),
        });
    }

    let log_norm =
        ln_gamma(0.5 * (df + 1.0)) - ln_gamma(0.5 * df) - 0.5 * (df * std::f64::consts::PI).ln();
    for _ in 0..40 {
        let p_cur = student_t_two_sided_p(t, df)?;
        let err = p_cur - q_tail;
        if err.abs() <= 1e-14 {
            break;
        }
        // Note: p_cur decreases strictly with t > 0.
        if err > 0.0 {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        let two_pdf = 2.0 * (log_norm - 0.5 * (df + 1.0) * (t * t / df).ln_1p()).exp();
        let cand = if two_pdf > 0.0 && two_pdf.is_finite() {
            t + err / two_pdf
        } else {
            0.5 * (lo + hi)
        };
        let next_t = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next_t - t).abs() <= 1e-14 * (1.0 + t) {
            t = next_t;
            break;
        }
        t = next_t;
    }
    Ok(sign * t)
}

/// F-distribution cumulative distribution function `P(F <= f)` for `(df1, df2)` degrees of freedom.
pub fn f_cdf(f: f64, df1: f64, df2: f64) -> SpatialResult<f64> {
    if !f.is_finite() || !df1.is_finite() || !df2.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "linalg::f_cdf",
        });
    }
    if df1 <= 0.0 || df2 <= 0.0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: format!("F degrees of freedom must be > 0, got ({df1}, {df2})"),
        });
    }
    if f <= 0.0 {
        return Ok(0.0);
    }
    let num = df1 * f;
    let denom = num + df2;
    let u = num / denom;
    let one_minus_u = df2 / denom;
    Ok(regularized_incomplete_beta_pair(u, one_minus_u, 0.5 * df1, 0.5 * df2).clamp(0.0, 1.0))
}

/// Upper-tail F-distribution survival probability `P(F >= f)` for `(df1, df2)` degrees of freedom.
pub fn f_survival_p(f: f64, df1: f64, df2: f64) -> SpatialResult<f64> {
    if !f.is_finite() || !df1.is_finite() || !df2.is_finite() {
        return Err(SpatialError::NonFiniteInput {
            context: "linalg::f_survival_p",
        });
    }
    if df1 <= 0.0 || df2 <= 0.0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: format!("F degrees of freedom must be > 0, got ({df1}, {df2})"),
        });
    }
    if f <= 0.0 {
        return Ok(1.0);
    }
    let num = df1 * f;
    let denom = num + df2;
    let u = df2 / denom;
    let one_minus_u = num / denom;
    Ok(regularized_incomplete_beta_pair(u, one_minus_u, 0.5 * df2, 0.5 * df1).clamp(0.0, 1.0))
}

/// Inverse F-distribution CDF (quantile function) for `p in (0, 1)` to ~1e-13 accuracy.
pub fn f_inv_cdf(p: f64, df1: f64, df2: f64) -> SpatialResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SpatialError::InvalidParameter {
            name: "p",
            detail: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(SpatialError::InvalidParameter {
            name: "df",
            detail: format!("F degrees of freedom must be finite and > 0, got ({df1}, {df2})"),
        });
    }
    // Invert beta quantile u = I^{-1}_p(df1/2, df2/2) via safeguarded Newton, then f = df2 * u / (df1 * (1 - u)).
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    let lb = ln_beta(a, b);
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = a / (a + b);
    for _ in 0..50 {
        let cdf = regularized_incomplete_beta(u, a, b);
        let err = cdf - p;
        if err.abs() <= 1e-14 {
            break;
        }
        if err < 0.0 {
            lo = lo.max(u);
        } else {
            hi = hi.min(u);
        }
        let log_pdf = (a - 1.0) * u.ln() + (b - 1.0) * (-u).ln_1p() - lb;
        let pdf = log_pdf.exp();
        let cand = if pdf > 0.0 && pdf.is_finite() {
            u - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        let next_u = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next_u - u).abs() <= 1e-15 {
            u = next_u;
            break;
        }
        u = next_u;
    }
    let one_minus_u = 1.0 - u;
    if one_minus_u <= 0.0 || !u.is_finite() {
        return Err(SpatialError::ConvergenceFailed {
            algorithm: "linalg::f_inv_cdf",
            iterations: 50,
            detail: format!("beta quantile saturated at boundary for p={p}, df=({df1}, {df2})"),
        });
    }
    let val = (df2 * u) / (df1 * one_minus_u);
    if !val.is_finite() {
        return Err(SpatialError::ConvergenceFailed {
            algorithm: "linalg::f_inv_cdf",
            iterations: 50,
            detail: format!("non-finite F quantile for p={p}, df=({df1}, {df2})"),
        });
    }
    Ok(val)
}
