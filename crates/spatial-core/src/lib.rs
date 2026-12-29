//! # `spatial-core`
//!
//! Pure base Rust spatial econometrics library with zero external dependencies.
//!
//! ## Scope
//! - **Spatial Weights (`weights`)**: Compressed Sparse Row (CSR) spatial weights matrices (`k`-NN
//!   with Euclidean/Haversine metrics, Queen & Rook polygon/lattice contiguity, distance bands,
//!   inverse distance, row/binary/global/variance-stabilizing/doubly-stochastic normalization).
//! - **Spatial Autocorrelation (`autocorr`)**: Global Moran's `I`, Global Geary's `C`, Local
//!   Moran's `I_i` (LISA), and Local Getis-Ord `G_i` / `G_i*` with exact analytical moments and
//!   deterministic parallel 9,999-permutation inference via `std::thread::scope`.
//! - **Sparse Log-Determinant (`logdet`)**: Exact Gilbert-Peierls Sparse LU with fill-reducing
//!   ordering, Pace & Barry (1997) parallel grid spline + exact LU polish, Ord (1975) exact
//!   eigenvalues, and Barry & Pace (1999) Monte Carlo traces.
//! - **Spatial MLE (`models`)**: Spatial Autoregressive (SAR), Spatial Error (SEM), and Spatial
//!   Durbin (SDM) models via concentrated profile likelihood + 1D Brent optimization, exact
//!   analytical Fisher Information covariance, and Anselin (1988) Lagrange Multiplier diagnostics.
//! - **Impact Decomposition (`impacts`)**: LeSage & Pace (2009) parallel Monte Carlo direct,
//!   indirect (spillover), and total impact summaries.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod autocorr;
pub mod error;
pub mod impacts;
pub mod io;
pub mod linalg;
pub mod logdet;
pub mod models;
pub mod optimize;
pub mod rng;
pub mod weights;

pub use autocorr::{
    adjust_p_values, geary_c, getis_ord_g, local_moran, moran_i, moran_i_ols_residuals,
    GearyResult, GetisOrdConfig, GetisOrdPermMode, GetisOrdResult, LisaConfig, LisaQuadrant,
    LocalMoranResult, LocalMoranScaling, LocalMoranVarianceMode, MoranResult,
    MultiplicityAdjustment, OlsResidualMoranResult, PermutationConfig, PermutationSummary,
    SelfWeightPolicy,
};
pub use error::{SpatialError, SpatialResult};
pub use impacts::{
    compute_impacts, precompute_weight_traces, ImpactComponentStats, ImpactTraceMethod,
    ImpactsConfig, ImpactsResult, VariableImpact,
};
pub use linalg::DenseMatrix;
pub use logdet::{FillOrdering, GridNodeSpacing, LogDetEngine, LogDetEvaluation, LogDetMethod};
pub use models::{
    anselin_lm_diagnostics, common_factor_lr_test, fit_ols, fit_sar_mle, fit_sdm_mle, fit_sem_mle,
    likelihood_ratio_test, sdm_vs_sar_lr_test, wald_durbin_test, AnselinLmDiagnostics,
    CoefficientEstimate, CovarianceMethod, DurbinSpec, OlsFit, SpatialMleConfig, SpatialMleResult,
    SpatialModelKind, TestStatistic,
};
pub use optimize::{BrentConfig, BrentResult};
pub use weights::{
    ContiguityType, DistanceMetric, IslandPolicy, PolygonGeometry, SpatialWeights, SpectralBounds,
    WeightStyle, WeightSummary,
};
