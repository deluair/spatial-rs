//! Error types and result alias for `spatial-core`.

use std::fmt;

/// Convenience result alias used across all fallible `spatial-core` APIs.
pub type SpatialResult<T> = Result<T, SpatialError>;

/// Structured error type covering input validation, numerical failures, and I/O errors.
#[derive(Debug)]
pub enum SpatialError {
    /// Vector or matrix dimensions did not match the mathematical contract.
    DimensionMismatch {
        /// Human-readable expected dimension description.
        expected: String,
        /// Human-readable observed dimension description.
        actual: String,
    },
    /// A `NaN` or infinite IEEE-754 value was encountered in inputs or intermediate results.
    NonFiniteInput {
        /// Name of the input or computation context.
        context: &'static str,
    },
    /// Sample size `n` is too small for the requested estimator or degrees-of-freedom formula.
    InsufficientSampleSize {
        /// Minimum sample size required.
        required: usize,
        /// Observed sample size.
        actual: usize,
        /// Estimator or moment context.
        context: &'static str,
    },
    /// Variable has zero empirical variance (all observations identical).
    ConstantVariable {
        /// Variable or estimator context.
        context: &'static str,
    },
    /// One or more spatial units have zero neighbors under `IslandPolicy::Reject`.
    IslandDetected {
        /// Total count of zero-neighbor units.
        count: usize,
        /// First zero-based index of an isolated unit.
        first_index: usize,
    },
    /// Two distinct spatial units had zero distance under an inverse-distance weight rule.
    ZeroDistance {
        /// First unit index.
        i: usize,
        /// Second unit index.
        j: usize,
    },
    /// A configuration or algorithm parameter violated its mathematical domain.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Explanation of the domain violation.
        detail: String,
    },
    /// Compressed Sparse Row (CSR) invariants were violated.
    InvalidCsrStructure {
        /// Description of the structural defect.
        detail: String,
    },
    /// Design matrix `X` or augmented Durbin matrix `[X, W X*]` is numerically rank-deficient.
    RankDeficientDesign {
        /// Detected numerical rank.
        rank: usize,
        /// Number of columns in the design matrix.
        cols: usize,
    },
    /// Spatial filter matrix `I - rho * W` (or `I - lambda * W`) is singular or crossed an eigenvalue boundary.
    NonInvertibleSpatialMatrix {
        /// Candidate autoregressive parameter (`rho` or `lambda`).
        parameter: f64,
        /// Diagnostic detail.
        detail: String,
    },
    /// A matrix expected to be symmetric positive definite (e.g., Fisher Information or covariance) failed Cholesky factorization.
    NotPositiveDefinite {
        /// Context describing which matrix was not positive definite.
        context: &'static str,
    },
    /// Analytical or permutation variance was non-positive (e.g., complete equal-weight graph).
    DegenerateVariance {
        /// Estimator context.
        context: &'static str,
    },
    /// Iterative numerical solver failed to converge within its iteration budget.
    ConvergenceFailed {
        /// Algorithm name.
        algorithm: &'static str,
        /// Iterations executed before aborting.
        iterations: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Monte Carlo impact draws violated the stationarity domain too frequently to complete safely.
    StationarityRejectionExceeded {
        /// Number of rejected draws.
        rejected: usize,
        /// Total draw attempts executed.
        attempts: usize,
    },
    /// Parsing error when reading CSV, GAL, GWT, or COO files.
    ParseError {
        /// 1-based line number where parsing failed.
        line: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Underlying standard library I/O error.
    Io(std::io::Error),
    /// Placeholder error returned by scaffolded routines prior to Stage 2 implementation.
    NotImplemented {
        /// Name of the routine or feature.
        item: &'static str,
    },
}

impl fmt::Display for SpatialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteInput { context } => {
                write!(f, "non-finite floating-point value in {context}")
            }
            Self::InsufficientSampleSize {
                required,
                actual,
                context,
            } => write!(
                f,
                "insufficient sample size for {context}: required at least {required}, got {actual}"
            ),
            Self::ConstantVariable { context } => {
                write!(f, "constant variable (zero variance) in {context}")
            }
            Self::IslandDetected { count, first_index } => write!(
                f,
                "detected {count} isolated spatial unit(s) with zero neighbors (first index: {first_index})"
            ),
            Self::ZeroDistance { i, j } => {
                write!(f, "zero distance between distinct spatial units {i} and {j}")
            }
            Self::InvalidParameter { name, detail } => {
                write!(f, "invalid parameter '{name}': {detail}")
            }
            Self::InvalidCsrStructure { detail } => {
                write!(f, "invalid CSR sparse matrix structure: {detail}")
            }
            Self::RankDeficientDesign { rank, cols } => write!(
                f,
                "rank-deficient design matrix: numerical rank {rank} < {cols} columns"
            ),
            Self::NonInvertibleSpatialMatrix { parameter, detail } => write!(
                f,
                "non-invertible spatial matrix at parameter {parameter:.8}: {detail}"
            ),
            Self::NotPositiveDefinite { context } => {
                write!(f, "matrix is not symmetric positive definite in {context}")
            }
            Self::DegenerateVariance { context } => {
                write!(f, "degenerate (non-positive) variance in {context}")
            }
            Self::ConvergenceFailed {
                algorithm,
                iterations,
                detail,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations: {detail}"
            ),
            Self::StationarityRejectionExceeded { rejected, attempts } => write!(
                f,
                "Monte Carlo stationarity rejection cap exceeded ({rejected} rejected out of {attempts} attempts)"
            ),
            Self::ParseError { line, detail } => {
                write!(f, "parse error at line {line}: {detail}")
            }
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented { item } => {
                write!(f, "routine not yet implemented: {item}")
            }
        }
    }
}

impl std::error::Error for SpatialError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for SpatialError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
