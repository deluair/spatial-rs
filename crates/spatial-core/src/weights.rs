//! Compressed Sparse Row (CSR) spatial weights matrices, graph builders, and spectral bounds.

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

use crate::error::{SpatialError, SpatialResult};
use crate::io::CooEdge;
use crate::linalg::{
    axpy_neg_unrolled4, axpy_pos_unrolled4, general_eigenvalues, kahan_dot, kahan_sum,
    ComplexEigenvalue, CscMatrix, DenseMatrix, NeumaierAccumulator, SymmetricEigen,
};

const EARTH_RADIUS_KM: f64 = 6_371.008_8;

/// Distance metric used for `k`-nearest-neighbor and distance-band weight construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Standard Euclidean distance in `R^2` (or `R^d`).
    Euclidean,
    /// Great-circle Haversine distance in kilometers on the WGS-84 mean sphere (`R = 6371.0088 km`).
    ///
    /// Coordinates are expected in `(latitude_deg, longitude_deg)` order.
    HaversineKm,
}

/// Standardization scheme applied to raw spatial weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightStyle {
    /// Row-standardized (`W`): each non-island row sums to `1.0`.
    Row,
    /// Unstandardized binary (`B`): all nonzero weights set to `1.0`.
    Binary,
    /// Globally standardized (`C`): scaled so `S0 = n`.
    GlobalSum,
    /// Variance-stabilizing (`S`, Tiefelsdorf, Griffith & Boots 1999).
    VarianceStabilizing,
    /// Doubly stochastic (`DS`) via iterative Sinkhorn-Knopp scaling.
    DoublyStochastic {
        /// Maximum Sinkhorn-Knopp iterations.
        max_iter: usize,
        /// Stopping tolerance on `max_i |w_{i.} - 1| + max_j |w_{.j} - 1|`.
        tol: f64,
    },
}

/// Policy for spatial units with zero neighbors (islands).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IslandPolicy {
    /// Reject any weight matrix containing isolated units with `SpatialError::IslandDetected`.
    Reject,
    /// Allow isolated units as structurally empty (all-zero) rows.
    ZeroRow,
}

/// Polygon or lattice contiguity definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContiguityType {
    /// Shared boundary vertex or segment (up to 8 neighbors on a regular lattice).
    Queen,
    /// Shared boundary segment of positive length (up to 4 neighbors on a regular lattice).
    Rook,
}

/// Simple 2D multi-ring polygon geometry for contiguity graph construction.
#[derive(Debug, Clone, PartialEq)]
pub struct PolygonGeometry {
    /// One or more closed linear rings of `(x, y)` coordinates representing exterior/hole boundaries.
    pub rings: Vec<Vec<[f64; 2]>>,
}

/// Real eigenvalue bounds and corresponding valid spatial autoregressive parameter domain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralBounds {
    /// Most negative real eigenvalue `omega_min < 0`.
    pub omega_min: f64,
    /// Most positive real eigenvalue `omega_max > 0`.
    pub omega_max: f64,
    /// Lower open boundary `1 / omega_min` for `rho` and `lambda`.
    pub rho_min: f64,
    /// Upper open boundary `1 / omega_max` for `rho` and `lambda`.
    pub rho_max: f64,
    /// Whether `omega_min` and `omega_max` were computed exactly (vs. conservative spectral bounds).
    pub is_exact: bool,
}

/// Cliff-Ord global invariants and structural summary of a `SpatialWeights` matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightSummary {
    /// Number of spatial units `n`.
    pub n: usize,
    /// Number of stored nonzero entries `nnz`.
    pub nnz: usize,
    /// Sum of all weights `S0 = sum_{i,j} w_{ij}`.
    pub s0: f64,
    /// Symmetrized squared sum `S1 = 0.5 * sum_{i,j} (w_{ij} + w_{ji})^2 = tr(W^T W + W^2)`.
    pub s1: f64,
    /// Sum of squared marginal totals `S2 = sum_i (w_{i.} + w_{.i})^2`.
    pub s2: f64,
    /// Minimum neighbor degree across all units.
    pub min_neighbors: usize,
    /// Maximum neighbor degree across all units.
    pub max_neighbors: usize,
    /// Mean number of neighbors per unit (`nnz / n`).
    pub mean_neighbors: f64,
    /// Number of isolated units (degree 0).
    pub island_count: usize,
    /// Whether `W == W^T` numerically within `1e-12`.
    pub is_symmetric: bool,
    /// Whether every non-island row sums to `1.0` within `1e-12`.
    pub is_row_standardized: bool,
}

/// Compressed Sparse Row (CSR) spatial weights matrix `W` of size `n x n` with zero diagonal.
#[derive(Debug, Clone)]
pub struct SpatialWeights {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    style: WeightStyle,
    island_policy: IslandPolicy,
    is_symmetric_pattern: bool,
    cached_summary: WeightSummary,
    cached_bounds: OnceLock<SpectralBounds>,
    cached_sym_eigs: OnceLock<Option<Vec<f64>>>,
    cached_complex_eigs: OnceLock<Option<Vec<ComplexEigenvalue>>>,
}

impl PartialEq for SpatialWeights {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n
            && self.row_ptr == other.row_ptr
            && self.col_idx == other.col_idx
            && self.values == other.values
            && self.style == other.style
            && self.island_policy == other.island_policy
            && self.is_symmetric_pattern == other.is_symmetric_pattern
            && self.cached_summary == other.cached_summary
    }
}

impl SpatialWeights {
    /// Validates and constructs a `SpatialWeights` matrix directly from CSR arrays.
    ///
    /// Enforces strictly sorted column indices per row, zero diagonal (`w_{ii} = 0`), finite
    /// weights, and the configured `island_policy`.
    pub fn from_csr(
        n: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f64>,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SpatialResult<Self> {
        if n == 0 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 1,
                actual: 0,
                context: "SpatialWeights::from_csr",
            });
        }
        if row_ptr.len() != n + 1 {
            return Err(SpatialError::InvalidCsrStructure {
                detail: format!("row_ptr length {} != n + 1 ({})", row_ptr.len(), n + 1),
            });
        }
        if row_ptr[0] != 0 || row_ptr[n] != col_idx.len() || col_idx.len() != values.len() {
            return Err(SpatialError::InvalidCsrStructure {
                detail: "CSR array lengths or endpoints are inconsistent".to_string(),
            });
        }

        let mut island_count = 0usize;
        let mut first_island = 0usize;
        for i in 0..n {
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            if start > end || end > col_idx.len() {
                return Err(SpatialError::InvalidCsrStructure {
                    detail: format!("invalid row_ptr bounds [{start}, {end}) at row {i}"),
                });
            }
            if start == end {
                if island_count == 0 {
                    first_island = i;
                }
                island_count += 1;
                continue;
            }
            let mut prev_col: Option<usize> = None;
            for idx in start..end {
                let c = col_idx[idx];
                if c >= n {
                    return Err(SpatialError::InvalidCsrStructure {
                        detail: format!("column index {c} >= n ({n}) at row {i}"),
                    });
                }
                if c == i {
                    return Err(SpatialError::InvalidCsrStructure {
                        detail: format!("non-zero diagonal entry at ({i}, {i})"),
                    });
                }
                if let Some(prev) = prev_col {
                    if c <= prev {
                        return Err(SpatialError::InvalidCsrStructure {
                            detail: format!(
                                "column indices in row {i} are not strictly ascending ({prev} followed by {c})"
                            ),
                        });
                    }
                }
                prev_col = Some(c);
                if !values[idx].is_finite() {
                    return Err(SpatialError::NonFiniteInput {
                        context: "SpatialWeights::from_csr",
                    });
                }
                if values[idx] == 0.0 {
                    return Err(SpatialError::InvalidCsrStructure {
                        detail: format!("explicit zero weight at ({i}, {c}) violates CSR sparsity"),
                    });
                }
            }
        }

        if island_count > 0 && island_policy == IslandPolicy::Reject {
            return Err(SpatialError::IslandDetected {
                count: island_count,
                first_index: first_island,
            });
        }

        let is_symmetric_pattern = check_symmetric_pattern(n, &row_ptr, &col_idx);
        let cached_summary =
            compute_weight_summary(n, &row_ptr, &col_idx, &values, is_symmetric_pattern);

        Ok(Self {
            n,
            row_ptr,
            col_idx,
            values,
            style,
            island_policy,
            is_symmetric_pattern,
            cached_summary,
            cached_bounds: OnceLock::new(),
            cached_sym_eigs: OnceLock::new(),
            cached_complex_eigs: OnceLock::new(),
        })
    }

    /// Constructs a CSR `SpatialWeights` matrix from a coordinate list of edges and applies `style`.
    pub fn from_coo(
        n: usize,
        edges: &[CooEdge],
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SpatialResult<Self> {
        if n == 0 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 1,
                actual: 0,
                context: "SpatialWeights::from_coo",
            });
        }
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for e in edges {
            if e.row >= n || e.col >= n {
                return Err(SpatialError::DimensionMismatch {
                    expected: format!("indices < {n}"),
                    actual: format!("edge ({}, {})", e.row, e.col),
                });
            }
            if !e.weight.is_finite() {
                return Err(SpatialError::NonFiniteInput {
                    context: "SpatialWeights::from_coo",
                });
            }
            if e.row == e.col {
                if e.weight != 0.0 {
                    return Err(SpatialError::InvalidCsrStructure {
                        detail: format!("non-zero self-loop at ({}, {})", e.row, e.col),
                    });
                }
                continue;
            }
            if e.weight != 0.0 {
                rows[e.row].push((e.col, e.weight));
            }
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(edges.len());
        let mut values = Vec::with_capacity(edges.len());
        row_ptr.push(0);

        for row in &mut rows {
            row.sort_unstable_by_key(|&(c, _)| c);
            let mut idx = 0usize;
            while idx < row.len() {
                let c = row[idx].0;
                let mut sum = row[idx].1;
                idx += 1;
                while idx < row.len() && row[idx].0 == c {
                    sum += row[idx].1;
                    idx += 1;
                }
                if sum != 0.0 {
                    col_idx.push(c);
                    values.push(sum);
                }
            }
            row_ptr.push(col_idx.len());
        }

        let raw = Self::from_csr(
            n,
            row_ptr,
            col_idx,
            values,
            WeightStyle::Binary,
            island_policy,
        )?;
        raw.standardize(style)
    }

    /// Constructs a `k`-nearest-neighbor spatial weights matrix from 2D coordinates.
    ///
    /// Ties are broken deterministically by `(distance, neighbor_index)`. For `DistanceMetric::HaversineKm`,
    /// coordinates must be `(latitude_deg, longitude_deg)`.
    pub fn knn(
        coords: &[[f64; 2]],
        k: usize,
        metric: DistanceMetric,
        style: WeightStyle,
    ) -> SpatialResult<Self> {
        Self::knn_with_threads(coords, k, metric, style, None)
    }

    /// Constructs a `k`-nearest-neighbor spatial weights matrix from 2D coordinates with explicit worker thread control.
    pub fn knn_with_threads(
        coords: &[[f64; 2]],
        k: usize,
        metric: DistanceMetric,
        style: WeightStyle,
        threads: Option<usize>,
    ) -> SpatialResult<Self> {
        let n = coords.len();
        if n < 2 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 2,
                actual: n,
                context: "SpatialWeights::knn",
            });
        }
        if k == 0 || k >= n {
            return Err(SpatialError::InvalidParameter {
                name: "k",
                detail: format!("k must satisfy 1 <= k < n ({n}), got {k}"),
            });
        }
        let max_coord_abs = validate_coords_max_abs(coords, "SpatialWeights::knn")?;

        let num_threads = match threads {
            Some(t) => t.max(1).min(n),
            None => {
                if n >= 128 {
                    std::thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(1)
                        .min(n / 32)
                        .max(1)
                } else {
                    1
                }
            }
        };

        // Precompute Structure-of-Arrays (SoA) flat coordinate representation for 4x-unrolled SIMD distance evaluation.
        // Guard against both overflow (>= 1e150) and underflow (<= 1e-140) in squared Euclidean distances.
        let (soa_x, soa_y, soa_z, mode) = match metric {
            DistanceMetric::Euclidean if max_coord_abs > 1e-140 && max_coord_abs < 1e150 => {
                let mut xs = Vec::with_capacity(n);
                let mut ys = Vec::with_capacity(n);
                for pt in coords {
                    xs.push(pt[0]);
                    ys.push(pt[1]);
                }
                (xs, ys, Vec::new(), KnnMetricMode::EuclideanSq)
            }
            DistanceMetric::Euclidean => (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                KnnMetricMode::ExactFallback,
            ),
            DistanceMetric::HaversineKm => {
                // Unit-sphere embedding: ||u_i - u_j||_2^2 = 4 * h(i, j), strictly monotone with Haversine great-circle distance.
                let mut ux = Vec::with_capacity(n);
                let mut uy = Vec::with_capacity(n);
                let mut uz = Vec::with_capacity(n);
                for pt in coords {
                    let lat = pt[0].to_radians();
                    let lon = pt[1].to_radians();
                    let (sin_lat, cos_lat) = lat.sin_cos();
                    let (sin_lon, cos_lon) = lon.sin_cos();
                    ux.push(cos_lat * cos_lon);
                    uy.push(cos_lat * sin_lon);
                    uz.push(sin_lat);
                }
                (ux, uy, uz, KnnMetricMode::UnitSphereChordSq)
            }
        };

        // Single flat contiguous neighbor buffer of length n * k (zero Vec<Vec<usize>> allocations).
        let mut col_idx = vec![0usize; n * k];
        let xs_ref = &soa_x;
        let ys_ref = &soa_y;
        let zs_ref = &soa_z;

        if num_threads <= 1 {
            fill_knn_chunk(
                0,
                &mut col_idx,
                k,
                coords,
                metric,
                mode,
                xs_ref,
                ys_ref,
                zs_ref,
            );
        } else {
            let rows_per_chunk = n.div_ceil(num_threads);
            let elems_per_chunk = rows_per_chunk * k;
            std::thread::scope(|s| {
                for (chunk_idx, out_chunk) in col_idx.chunks_mut(elems_per_chunk).enumerate() {
                    let row_start = chunk_idx * rows_per_chunk;
                    s.spawn(move || {
                        fill_knn_chunk(
                            row_start, out_chunk, k, coords, metric, mode, xs_ref, ys_ref, zs_ref,
                        );
                    });
                }
            });
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        for i in 0..=n {
            row_ptr.push(i * k);
        }
        let values = vec![1.0_f64; n * k];

        let raw = Self::from_csr(
            n,
            row_ptr,
            col_idx,
            values,
            WeightStyle::Binary,
            IslandPolicy::Reject,
        )?;
        raw.standardize(style)
    }

    /// Constructs a fixed distance-band spatial weights matrix (`min_dist < d <= max_dist`).
    pub fn distance_band(
        coords: &[[f64; 2]],
        min_dist: f64,
        max_dist: f64,
        metric: DistanceMetric,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SpatialResult<Self> {
        let n = coords.len();
        if n < 2 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 2,
                actual: n,
                context: "SpatialWeights::distance_band",
            });
        }
        if !min_dist.is_finite() || !max_dist.is_finite() || min_dist < 0.0 || max_dist <= min_dist
        {
            return Err(SpatialError::InvalidParameter {
                name: "distance_band",
                detail: format!("require 0 <= min_dist < max_dist, got ({min_dist}, {max_dist}]"),
            });
        }
        validate_coords(coords, "SpatialWeights::distance_band")?;

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);

        for i in 0..n {
            let ci = coords[i];
            for (j, &cj) in coords.iter().enumerate() {
                if j == i {
                    continue;
                }
                let d = compute_distance(ci, cj, metric);
                if d > min_dist && d <= max_dist {
                    col_idx.push(j);
                    values.push(1.0);
                }
            }
            row_ptr.push(col_idx.len());
        }

        let raw = Self::from_csr(
            n,
            row_ptr,
            col_idx,
            values,
            WeightStyle::Binary,
            island_policy,
        )?;
        raw.standardize(style)
    }

    /// Constructs an inverse-distance power weights matrix `w_{ij} = d(i, j)^{-power}` for `d <= max_dist`.
    pub fn inverse_distance(
        coords: &[[f64; 2]],
        max_dist: f64,
        power: f64,
        metric: DistanceMetric,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SpatialResult<Self> {
        let n = coords.len();
        if n < 2 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 2,
                actual: n,
                context: "SpatialWeights::inverse_distance",
            });
        }
        if !max_dist.is_finite() || max_dist <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "max_dist",
                detail: format!("max_dist must be finite and > 0, got {max_dist}"),
            });
        }
        if !power.is_finite() || power <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "power",
                detail: format!("power must be finite and > 0, got {power}"),
            });
        }
        validate_coords(coords, "SpatialWeights::inverse_distance")?;

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);

        for i in 0..n {
            let ci = coords[i];
            for (j, &cj) in coords.iter().enumerate() {
                if j == i {
                    continue;
                }
                let d = compute_distance(ci, cj, metric);
                if d == 0.0 {
                    return Err(SpatialError::ZeroDistance { i, j });
                }
                if d <= max_dist {
                    col_idx.push(j);
                    values.push(d.powf(-power));
                }
            }
            row_ptr.push(col_idx.len());
        }

        let raw = Self::from_csr(
            n,
            row_ptr,
            col_idx,
            values,
            WeightStyle::Binary,
            island_policy,
        )?;
        raw.standardize(style)
    }

    /// Constructs a Queen or Rook contiguity matrix on a regular `rows x cols` lattice.
    pub fn grid_contiguity(
        rows: usize,
        cols: usize,
        contiguity: ContiguityType,
        style: WeightStyle,
    ) -> SpatialResult<Self> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "grid_dimensions",
                detail: format!("grid {rows}x{cols} overflows usize"),
            })?;
        if n < 2 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 2,
                actual: n,
                context: "SpatialWeights::grid_contiguity",
            });
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(n * 8);
        let mut values = Vec::with_capacity(n * 8);
        row_ptr.push(0);

        for r in 0..rows {
            for c in 0..cols {
                for dr in -1_isize..=1_isize {
                    for dc in -1_isize..=1_isize {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        if contiguity == ContiguityType::Rook && dr != 0 && dc != 0 {
                            continue;
                        }
                        let nr = r as isize + dr;
                        let nc = c as isize + dc;
                        if nr >= 0 && nr < rows as isize && nc >= 0 && nc < cols as isize {
                            let j = (nr as usize) * cols + (nc as usize);
                            col_idx.push(j);
                            values.push(1.0);
                        }
                    }
                }
                row_ptr.push(col_idx.len());
            }
        }

        let raw = Self::from_csr(
            n,
            row_ptr,
            col_idx,
            values,
            WeightStyle::Binary,
            IslandPolicy::Reject,
        )?;
        raw.standardize(style)
    }

    /// Constructs a Queen or Rook contiguity matrix from polygon boundary rings with vertex snap tolerance `tol`.
    pub fn polygon_contiguity(
        polygons: &[PolygonGeometry],
        contiguity: ContiguityType,
        snap_tol: f64,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SpatialResult<Self> {
        let n = polygons.len();
        if n < 2 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 2,
                actual: n,
                context: "SpatialWeights::polygon_contiguity",
            });
        }
        if !snap_tol.is_finite() || snap_tol < 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "snap_tol",
                detail: format!("snap_tol must be finite and >= 0, got {snap_tol}"),
            });
        }

        // Precompute bounding boxes, vertices, and boundary segments per polygon.
        let mut bboxes: Vec<[f64; 4]> = Vec::with_capacity(n);
        let mut segments: Vec<Vec<([f64; 2], [f64; 2])>> = Vec::with_capacity(n);
        let mut vertices: Vec<Vec<[f64; 2]>> = Vec::with_capacity(n);

        for poly in polygons {
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let mut poly_segs = Vec::new();
            let mut poly_verts = Vec::new();

            for ring in &poly.rings {
                for &pt in ring {
                    if !pt[0].is_finite() || !pt[1].is_finite() {
                        return Err(SpatialError::NonFiniteInput {
                            context: "SpatialWeights::polygon_contiguity",
                        });
                    }
                    min_x = min_x.min(pt[0]);
                    min_y = min_y.min(pt[1]);
                    max_x = max_x.max(pt[0]);
                    max_y = max_y.max(pt[1]);
                    poly_verts.push(pt);
                }
                let m = ring.len();
                if m >= 2 {
                    for k in 0..m {
                        let p = ring[k];
                        let q = ring[(k + 1) % m];
                        if (p[0] - q[0]).hypot(p[1] - q[1]) > snap_tol {
                            poly_segs.push((p, q));
                        }
                    }
                }
            }
            bboxes.push([
                min_x - snap_tol,
                min_y - snap_tol,
                max_x + snap_tol,
                max_y + snap_tol,
            ]);
            segments.push(poly_segs);
            vertices.push(poly_verts);
        }

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            if segments[i].is_empty() && vertices[i].is_empty() {
                continue;
            }
            let bi = bboxes[i];
            for j in (i + 1)..n {
                if segments[j].is_empty() && vertices[j].is_empty() {
                    continue;
                }
                let bj = bboxes[j];
                // Bounding-box rejection test.
                if bi[2] < bj[0] || bj[2] < bi[0] || bi[3] < bj[1] || bj[3] < bi[1] {
                    continue;
                }
                let connected = match contiguity {
                    ContiguityType::Queen => polygons_queen_touch(
                        &vertices[i],
                        &segments[i],
                        &vertices[j],
                        &segments[j],
                        snap_tol,
                    ),
                    ContiguityType::Rook => {
                        polygons_rook_touch(&segments[i], &segments[j], snap_tol)
                    }
                };
                if connected {
                    adj[i].push(j);
                    adj[j].push(i);
                }
            }
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
            for &j in nbrs.iter() {
                col_idx.push(j);
                values.push(1.0);
            }
            row_ptr.push(col_idx.len());
        }

        let raw = Self::from_csr(
            n,
            row_ptr,
            col_idx,
            values,
            WeightStyle::Binary,
            island_policy,
        )?;
        raw.standardize(style)
    }

    /// Returns the number of spatial units `n`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Returns the number of structurally nonzero entries `nnz`.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the CSR row pointer array of length `n + 1`.
    #[must_use]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Returns the CSR column index array of length `nnz`.
    #[must_use]
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Returns the CSR weight values array of length `nnz`.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Returns the active standardization style.
    #[must_use]
    pub const fn style(&self) -> WeightStyle {
        self.style
    }

    /// Returns the island policy under which this matrix was validated.
    #[must_use]
    pub const fn island_policy(&self) -> IslandPolicy {
        self.island_policy
    }

    /// Returns whether the structural sparsity pattern of `W` is symmetric.
    #[must_use]
    pub const fn is_symmetric_pattern(&self) -> bool {
        self.is_symmetric_pattern
    }

    /// Returns the neighbor column indices and weights for spatial unit `i`.
    pub fn row(&self, i: usize) -> SpatialResult<(&[usize], &[f64])> {
        if i >= self.n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("row index < {}", self.n),
                actual: format!("{i}"),
            });
        }
        let start = self.row_ptr[i];
        let end = self.row_ptr[i + 1];
        Ok((&self.col_idx[start..end], &self.values[start..end]))
    }

    /// Returns a re-standardized copy of this weights matrix under `style`.
    pub fn standardize(&self, style: WeightStyle) -> SpatialResult<Self> {
        let mut values = self.values.clone();
        let n = self.n;

        match style {
            WeightStyle::Row => {
                for i in 0..n {
                    let start = self.row_ptr[i];
                    let end = self.row_ptr[i + 1];
                    if start == end {
                        continue;
                    }
                    let row_sum = kahan_sum(&values[start..end]);
                    if row_sum <= 0.0 || !row_sum.is_finite() {
                        return Err(SpatialError::InvalidParameter {
                            name: "style",
                            detail: format!(
                                "row {i} has non-positive weight sum ({row_sum}) for row standardization"
                            ),
                        });
                    }
                    for v in &mut values[start..end] {
                        *v /= row_sum;
                    }
                }
            }
            WeightStyle::Binary => {
                for v in &mut values {
                    if *v <= 0.0 {
                        return Err(SpatialError::InvalidParameter {
                            name: "style",
                            detail: format!(
                                "Binary standardization requires strictly positive stored weights, got {v}"
                            ),
                        });
                    }
                    *v = 1.0;
                }
            }
            WeightStyle::GlobalSum => {
                let s0 = kahan_sum(&values);
                if s0 <= 0.0 || !s0.is_finite() {
                    return Err(SpatialError::InvalidParameter {
                        name: "style",
                        detail: format!(
                            "global weight sum S0 ({s0}) must be strictly positive for GlobalSum standardization"
                        ),
                    });
                }
                let factor = (n as f64) / s0;
                for v in &mut values {
                    *v *= factor;
                }
            }
            WeightStyle::VarianceStabilizing => {
                let mut total_v = 0.0_f64;
                let mut comp = 0.0_f64;
                for i in 0..n {
                    let start = self.row_ptr[i];
                    let end = self.row_ptr[i + 1];
                    if start == end {
                        continue;
                    }
                    let row_slice = &values[start..end];
                    let max_abs = row_slice.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                    let q_i = if max_abs > 0.0 && max_abs.is_finite() {
                        let inv_m = 1.0 / max_abs;
                        let mut sq_acc = NeumaierAccumulator::new();
                        for &v in row_slice {
                            let s = v * inv_m;
                            sq_acc.add(s * s);
                        }
                        max_abs * sq_acc.total().sqrt()
                    } else {
                        0.0
                    };
                    if q_i <= 0.0 || !q_i.is_finite() {
                        return Err(SpatialError::InvalidParameter {
                            name: "style",
                            detail: format!("row {i} has zero L2 norm in VarianceStabilizing"),
                        });
                    }
                    for v in &mut values[start..end] {
                        *v /= q_i;
                        let x = *v;
                        let t = total_v + x;
                        if total_v.abs() >= x.abs() {
                            comp += (total_v - t) + x;
                        } else {
                            comp += (x - t) + total_v;
                        }
                        total_v = t;
                    }
                }
                let s_v = total_v + comp;
                if s_v <= 0.0 || !s_v.is_finite() {
                    return Err(SpatialError::InvalidParameter {
                        name: "style",
                        detail: "variance-stabilizing normalization produced non-positive total"
                            .to_string(),
                    });
                }
                let factor = (n as f64) / s_v;
                for v in &mut values {
                    *v *= factor;
                }
            }
            WeightStyle::DoublyStochastic { max_iter, tol } => {
                if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
                    return Err(SpatialError::InvalidParameter {
                        name: "DoublyStochastic",
                        detail: format!(
                            "require max_iter > 0 and tol > 0, got ({max_iter}, {tol})"
                        ),
                    });
                }
                if values.iter().any(|&v| v < 0.0) {
                    return Err(SpatialError::InvalidParameter {
                        name: "DoublyStochastic",
                        detail: "Sinkhorn-Knopp requires non-negative weights".to_string(),
                    });
                }
                let mut converged = false;
                let mut col_sums = vec![0.0_f64; n];
                let mut row_sums = vec![0.0_f64; n];
                for _iter in 0..max_iter {
                    // Row normalization
                    for i in 0..n {
                        let start = self.row_ptr[i];
                        let end = self.row_ptr[i + 1];
                        let rsum = kahan_sum(&values[start..end]);
                        if rsum <= 0.0 || !rsum.is_finite() {
                            return Err(SpatialError::InvalidParameter {
                                name: "DoublyStochastic",
                                detail: format!(
                                    "zero row sum at row {i} prevents doubly-stochastic scaling"
                                ),
                            });
                        }
                        for v in &mut values[start..end] {
                            *v /= rsum;
                        }
                    }
                    // Column normalization
                    col_sums.fill(0.0);
                    for (&c, &v) in self.col_idx.iter().zip(values.iter()) {
                        col_sums[c] += v;
                    }
                    for (j, &csum) in col_sums.iter().enumerate() {
                        if csum <= 0.0 || !csum.is_finite() {
                            return Err(SpatialError::InvalidParameter {
                                name: "DoublyStochastic",
                                detail: format!(
                                    "zero column sum at col {j} prevents doubly-stochastic scaling"
                                ),
                            });
                        }
                    }
                    for (&c, v) in self.col_idx.iter().zip(values.iter_mut()) {
                        *v /= col_sums[c];
                    }

                    // Measure residual error.
                    col_sums.fill(0.0);
                    let mut max_row_err = 0.0_f64;
                    for (i, rsum_slot) in row_sums.iter_mut().enumerate().take(n) {
                        let start = self.row_ptr[i];
                        let end = self.row_ptr[i + 1];
                        let rsum = kahan_sum(&values[start..end]);
                        *rsum_slot = rsum;
                        max_row_err = max_row_err.max((rsum - 1.0).abs());
                        for idx in start..end {
                            col_sums[self.col_idx[idx]] += values[idx];
                        }
                    }
                    let mut max_col_err = 0.0_f64;
                    for &csum in &col_sums {
                        max_col_err = max_col_err.max((csum - 1.0).abs());
                    }
                    if max_row_err + max_col_err <= tol {
                        converged = true;
                        break;
                    }
                }
                if !converged {
                    return Err(SpatialError::ConvergenceFailed {
                        algorithm: "Sinkhorn-Knopp",
                        iterations: max_iter,
                        detail: format!("failed to reach tolerance {tol:.3e}"),
                    });
                }
            }
        }

        let cached_summary = compute_weight_summary(
            self.n,
            &self.row_ptr,
            &self.col_idx,
            &values,
            self.is_symmetric_pattern,
        );

        Ok(Self {
            n: self.n,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values,
            style,
            island_policy: self.island_policy,
            is_symmetric_pattern: self.is_symmetric_pattern,
            cached_summary,
            cached_bounds: OnceLock::new(),
            cached_sym_eigs: OnceLock::new(),
            cached_complex_eigs: OnceLock::new(),
        })
    }

    /// Computes the sparse spatial lag vector `W * x` into a preallocated slice `out`.
    pub fn spmv_into(&self, x: &[f64], out: &mut [f64]) -> SpatialResult<()> {
        if x.len() != self.n || out.len() != self.n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("slices of length {}", self.n),
                actual: format!("x={}, out={}", x.len(), out.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "SpatialWeights::spmv_into",
            });
        }
        self.spmv_compensated_unchecked(x, out);
        Ok(())
    }

    /// Internal compensated SpMV skipping redundant finiteness checks on pre-validated workspace vectors.
    pub(crate) fn spmv_compensated_unchecked(&self, x: &[f64], out: &mut [f64]) {
        for (i, slot) in out.iter_mut().enumerate().take(self.n) {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut acc = NeumaierAccumulator::new();
            for idx in start..end {
                acc.add(self.values[idx] * x[self.col_idx[idx]]);
            }
            *slot = acc.total();
        }
    }

    /// Internal 4x-unrolled SpMV for high-throughput Hutchinson Monte Carlo probe propagation.
    pub(crate) fn spmv_fast_into(&self, x: &[f64], out: &mut [f64]) {
        for (i, slot) in out.iter_mut().enumerate().take(self.n) {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let cols = &self.col_idx[start..end];
            let vals = &self.values[start..end];
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut p = 0usize;
            let len = vals.len();
            while p + 4 <= len {
                s0 += vals[p] * x[cols[p]];
                s1 += vals[p + 1] * x[cols[p + 1]];
                s2 += vals[p + 2] * x[cols[p + 2]];
                s3 += vals[p + 3] * x[cols[p + 3]];
                p += 4;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            while p < len {
                sum += vals[p] * x[cols[p]];
                p += 1;
            }
            *slot = sum;
        }
    }

    /// Computes 8 sparse matrix-vector products `G_block = W * Z_block` in a single CSR traversal
    /// using branchless TwoSum compensation for strict IEEE-754 accuracy and auto-vectorization.
    pub(crate) fn spmv_block8(&self, z_block: &[[f64; 8]], g_block: &mut [[f64; 8]]) {
        for (i, g_slot) in g_block.iter_mut().enumerate().take(self.n) {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut sum = [0.0_f64; 8];
            let mut comp = [0.0_f64; 8];
            for idx in start..end {
                let w_ij = self.values[idx];
                let z_row = z_block[self.col_idx[idx]];
                for lane in 0..8 {
                    let prod = w_ij * z_row[lane];
                    let s = sum[lane];
                    let t = s + prod;
                    let v = t - s;
                    comp[lane] += (s - (t - v)) + (prod - v);
                    sum[lane] = t;
                }
            }
            for lane in 0..8 {
                sum[lane] += comp[lane];
            }
            *g_slot = sum;
        }
    }

    /// Computes 8 uncompensated 4x-friendly fast SpMVs `next = W * cur` in a single CSR traversal.
    pub(crate) fn spmv_fast_block8(&self, cur: &[[f64; 8]], next: &mut [[f64; 8]]) {
        for (i, out_slot) in next.iter_mut().enumerate().take(self.n) {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let cols = &self.col_idx[start..end];
            let vals = &self.values[start..end];
            let mut acc = [0.0_f64; 8];
            for (&c, &w_ij) in cols.iter().zip(vals.iter()) {
                let z_row = cur[c];
                for lane in 0..8 {
                    acc[lane] += w_ij * z_row[lane];
                }
            }
            *out_slot = acc;
        }
    }

    /// Computes the sparse spatial lag vector `W * x`.
    pub fn spmv(&self, x: &[f64]) -> SpatialResult<Vec<f64>> {
        let mut out = vec![0.0_f64; self.n];
        self.spmv_into(x, &mut out)?;
        Ok(out)
    }

    /// Exports all stored nonzero entries of `W` as `(row, col, weight)` coordinate-list edges.
    #[must_use]
    pub fn to_coo_edges(&self) -> Vec<CooEdge> {
        let mut edges = Vec::with_capacity(self.values.len());
        for i in 0..self.n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                edges.push(CooEdge {
                    row: i,
                    col: self.col_idx[idx],
                    weight: self.values[idx],
                });
            }
        }
        edges
    }

    /// Materializes `W` as a dense `n x n` row-major matrix (intended for small/medium `n`).
    pub fn to_dense(&self) -> SpatialResult<DenseMatrix> {
        let mut mat = DenseMatrix::zeros(self.n, self.n)?;
        let data = mat.as_mut_slice();
        for i in 0..self.n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                data[i * self.n + self.col_idx[idx]] = self.values[idx];
            }
        }
        Ok(mat)
    }

    /// Computes the transposed sparse matrix-vector product `W^T * x` into reusable `out` and `comp` buffers.
    pub(crate) fn spmv_transpose_into(
        &self,
        x: &[f64],
        out: &mut [f64],
        comp: &mut [f64],
    ) -> SpatialResult<()> {
        if x.len() != self.n || out.len() != self.n || comp.len() != self.n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("slices of length {}", self.n),
                actual: format!("x={}, out={}, comp={}", x.len(), out.len(), comp.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SpatialError::NonFiniteInput {
                context: "SpatialWeights::spmv_transpose_into",
            });
        }
        out.fill(0.0);
        comp.fill(0.0);
        for (i, &xi) in x.iter().enumerate().take(self.n) {
            if xi == 0.0 {
                continue;
            }
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                let j = self.col_idx[idx];
                let prod = self.values[idx] * xi;
                let s = out[j];
                let t = s + prod;
                let v = t - s;
                comp[j] += (s - (t - v)) + (prod - v);
                out[j] = t;
            }
        }
        for j in 0..self.n {
            out[j] += comp[j];
        }
        Ok(())
    }

    /// Computes the transposed sparse matrix-vector product `W^T * x`.
    pub fn spmv_transpose(&self, x: &[f64]) -> SpatialResult<Vec<f64>> {
        let mut out = vec![0.0_f64; self.n];
        let mut comp = vec![0.0_f64; self.n];
        self.spmv_transpose_into(x, &mut out, &mut comp)?;
        Ok(out)
    }

    /// Computes the spatially lagged dense matrix `W * X`.
    pub fn lag_matrix(&self, x: &DenseMatrix) -> SpatialResult<DenseMatrix> {
        if x.nrows() != self.n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("{} rows", self.n),
                actual: format!("{} rows", x.nrows()),
            });
        }
        let k = x.ncols();
        let x_slice = x.as_slice();
        let mut out = vec![0.0_f64; self.n * k];
        for i in 0..self.n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let out_row = &mut out[i * k..(i + 1) * k];
            for idx in start..end {
                let w_ij = self.values[idx];
                let j = self.col_idx[idx];
                let x_row = &x_slice[j * k..(j + 1) * k];
                axpy_pos_unrolled4(out_row, w_ij, x_row);
            }
        }
        DenseMatrix::from_vec(self.n, k, out)
    }

    /// Returns cached Cliff-Ord invariants (`S0`, `S1`, `S2`) and degree diagnostics in `O(1)`.
    pub fn summary(&self) -> SpatialResult<WeightSummary> {
        Ok(self.cached_summary)
    }

    /// Looks up weight `w_{ij}` in `O(log deg(i))` time (returns `0.0` if absent).
    #[must_use]
    pub fn weight_at(&self, i: usize, j: usize) -> f64 {
        if i >= self.n || j >= self.n {
            return 0.0;
        }
        let start = self.row_ptr[i];
        let end = self.row_ptr[i + 1];
        match self.col_idx[start..end].binary_search(&j) {
            Ok(pos) => self.values[start + pos],
            Err(_) => 0.0,
        }
    }

    /// Computes the exact trace `tr(W^2) = sum_{i,j} w_{ij} w_{ji}` in `O(nnz log d_max)` with zero allocations.
    #[must_use]
    pub fn trace_w2(&self) -> f64 {
        let mut acc = NeumaierAccumulator::new();
        for i in 0..self.n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                let j = self.col_idx[idx];
                let wji = self.weight_at(j, i);
                if wji != 0.0 {
                    acc.add(self.values[idx] * wji);
                }
            }
        }
        acc.total()
    }

    /// Checks whether `W` is diagonally similar to a symmetric matrix (`D^{1/2} W D^{-1/2}` is symmetric)
    /// and returns the positive diagonal scaling vector `d` (`d_i > 0`) if so.
    pub(crate) fn similarity_diagonal(&self) -> Option<Vec<f64>> {
        if !self.is_symmetric_pattern {
            return None;
        }
        let n = self.n;
        let mut d = vec![0.0_f64; n];
        let mut queue = VecDeque::new();
        for start_node in 0..n {
            if d[start_node] > 0.0 {
                continue;
            }
            d[start_node] = 1.0;
            queue.push_back(start_node);
            while let Some(u) = queue.pop_front() {
                let start = self.row_ptr[u];
                let end = self.row_ptr[u + 1];
                for idx in start..end {
                    let v = self.col_idx[idx];
                    let wuv = self.values[idx];
                    let wvu = self.weight_at(v, u);
                    if wuv * wvu <= 0.0 {
                        return None;
                    }
                    let expected_dv = d[u] * (wuv / wvu);
                    if d[v] == 0.0 {
                        d[v] = expected_dv;
                        queue.push_back(v);
                    } else {
                        let scale = 1.0 + d[v].abs().max(expected_dv.abs());
                        if (d[v] - expected_dv).abs() > 1e-10 * scale {
                            return None;
                        }
                    }
                }
            }
        }
        Some(d)
    }

    /// Builds the dense similarity-symmetric matrix `W_s = D^{1/2} W D^{-1/2}` if `W` is similarity-symmetric.
    pub(crate) fn to_similarity_symmetric_dense(&self) -> SpatialResult<Option<DenseMatrix>> {
        let Some(d) = self.similarity_diagonal() else {
            return Ok(None);
        };
        let n = self.n;
        let sqrt_d: Vec<f64> = d.iter().map(|&v| v.sqrt()).collect();
        let mut mat = DenseMatrix::zeros(n, n)?;
        let data = mat.as_mut_slice();
        for i in 0..n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let si = sqrt_d[i];
            for idx in start..end {
                let j = self.col_idx[idx];
                data[i * n + j] = self.values[idx] * (si / sqrt_d[j]);
            }
        }
        Ok(Some(mat))
    }

    /// Returns the infinity norm `||W||_inf = max_i sum_j |w_{ij}|`.
    #[must_use]
    pub(crate) fn norm_inf(&self) -> f64 {
        let mut norm_inf = 0.0_f64;
        for i in 0..self.n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut row_abs = 0.0_f64;
            for &v in &self.values[start..end] {
                row_abs += v.abs();
            }
            if row_abs > norm_inf {
                norm_inf = row_abs;
            }
        }
        norm_inf
    }

    /// Returns `true` if any stored weight is negative.
    #[must_use]
    pub(crate) fn has_negative_weights(&self) -> bool {
        self.values.iter().any(|&v| v < 0.0)
    }

    /// Computes and caches exact symmetric eigenvalues if `W` is similarity-symmetric.
    pub(crate) fn cached_symmetric_eigenvalues(&self) -> SpatialResult<Option<Vec<f64>>> {
        if let Some(cached) = self.cached_sym_eigs.get() {
            return Ok(cached.clone());
        }
        let res = if let Some(ws) = self.to_similarity_symmetric_dense()? {
            let eig = SymmetricEigen::eigenvalues_only(&ws)?;
            Some(eig.eigenvalues)
        } else {
            None
        };
        let _ = self.cached_sym_eigs.set(res.clone());
        Ok(res)
    }

    /// Computes and caches exact complex eigenvalues for small/medium `W` (`n <= 400`).
    pub(crate) fn cached_complex_eigenvalues(
        &self,
    ) -> SpatialResult<Option<Vec<ComplexEigenvalue>>> {
        if let Some(cached) = self.cached_complex_eigs.get() {
            return Ok(cached.clone());
        }
        if self.n > 400 {
            let _ = self.cached_complex_eigs.set(None);
            return Ok(None);
        }
        let dense_w = self.to_dense()?;
        let eigs = general_eigenvalues(&dense_w)?;
        let _ = self.cached_complex_eigs.set(Some(eigs.clone()));
        Ok(Some(eigs))
    }

    /// Computes real eigenvalue bounds `[omega_min, omega_max]` and valid parameter domain `(rho_min, rho_max)`.
    pub fn spectral_bounds(&self) -> SpatialResult<SpectralBounds> {
        if let Some(&cached) = self.cached_bounds.get() {
            return Ok(cached);
        }
        let summary = self.summary()?;
        if summary.nnz == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "weights",
                detail: "weights matrix has zero nonzero entries".to_string(),
            });
        }
        let n = self.n;
        let all_nonneg = !self.has_negative_weights();
        let norm_inf = self.norm_inf();

        // Exact symmetric eigenvalues for small/medium similarity-symmetric W.
        if let Some(d) = self.similarity_diagonal() {
            if n <= 400 {
                let eigs = if let Some(Some(cached)) = self.cached_sym_eigs.get() {
                    cached.clone()
                } else {
                    let sqrt_d: Vec<f64> = d.iter().map(|&v| v.sqrt()).collect();
                    let mut mat = DenseMatrix::zeros(n, n)?;
                    let data = mat.as_mut_slice();
                    for i in 0..n {
                        let start = self.row_ptr[i];
                        let end = self.row_ptr[i + 1];
                        for idx in start..end {
                            let j = self.col_idx[idx];
                            data[i * n + j] = self.values[idx] * (sqrt_d[i] / sqrt_d[j]);
                        }
                    }
                    let eig = SymmetricEigen::eigenvalues_only(&mat)?;
                    let _ = self.cached_sym_eigs.set(Some(eig.eigenvalues.clone()));
                    eig.eigenvalues
                };
                let omega_min = eigs[0];
                let omega_max = eigs[n - 1];
                if omega_min >= 0.0 || omega_max <= 0.0 {
                    return Err(SpatialError::InvalidParameter {
                        name: "weights",
                        detail: format!(
                            "expected omega_min < 0 < omega_max, got [{omega_min}, {omega_max}]"
                        ),
                    });
                }
                let bounds = SpectralBounds {
                    omega_min,
                    omega_max,
                    rho_min: 1.0 / omega_min,
                    rho_max: 1.0 / omega_max,
                    is_exact: true,
                };
                let _ = self.cached_bounds.set(bounds);
                return Ok(bounds);
            }

            // Large similarity-symmetric W: Lanczos iteration with full reorthogonalization.
            // Pad outward by the full Krylov residual bound `krylov_res` (clamped within [-norm_inf, norm_inf])
            // so `1 / omega` is strictly inside the nonsingular domain without arbitrary downward caps.
            if let Ok((ritz_min, ritz_max, krylov_res)) = self.lanczos_extremal_eigenvalues(&d, 160)
            {
                let mut omega_min = if krylov_res.is_finite() {
                    (ritz_min - krylov_res).max(-norm_inf)
                } else {
                    -norm_inf
                };
                let mut omega_max = if krylov_res.is_finite() {
                    (ritz_max + krylov_res).min(norm_inf)
                } else {
                    norm_inf
                };
                if summary.is_row_standardized && summary.island_count == 0 && all_nonneg {
                    omega_max = 1.0;
                }
                if omega_min >= 0.0 {
                    omega_min = -norm_inf;
                }
                if omega_min < 0.0 && omega_max > 0.0 {
                    let bounds = SpectralBounds {
                        omega_min,
                        omega_max,
                        rho_min: 1.0 / omega_min,
                        rho_max: 1.0 / omega_max,
                        is_exact: krylov_res == 0.0,
                    };
                    let _ = self.cached_bounds.set(bounds);
                    return Ok(bounds);
                }
            }
        }

        // Exact general complex eigenvalues for small/medium asymmetric W (e.g., n <= 400 k-NN parity).
        if n <= 400 {
            if let Ok(Some(eigs)) = self.cached_complex_eigenvalues() {
                let real_tol = 1e-10 * norm_inf.max(1.0);
                let mut omega_min = 0.0_f64;
                let mut omega_max = 0.0_f64;
                for ev in &eigs {
                    if ev.im.abs() <= real_tol {
                        if ev.re < omega_min {
                            omega_min = ev.re;
                        }
                        if ev.re > omega_max {
                            omega_max = ev.re;
                        }
                    }
                }
                if summary.is_row_standardized && summary.island_count == 0 && all_nonneg {
                    omega_max = 1.0;
                }
                if omega_min < 0.0 && omega_max > 0.0 {
                    let bounds = SpectralBounds {
                        omega_min,
                        omega_max,
                        rho_min: 1.0 / omega_min,
                        rho_max: 1.0 / omega_max,
                        is_exact: true,
                    };
                    let _ = self.cached_bounds.set(bounds);
                    return Ok(bounds);
                }
            }
        }

        // Large general (asymmetric) W:
        let omega_max = if summary.is_row_standardized && summary.island_count == 0 && all_nonneg {
            1.0
        } else if all_nonneg {
            self.power_iteration_shifted_perron(norm_inf)
                .unwrap_or(norm_inf)
                .max(1e-12)
        } else {
            norm_inf.max(1e-12)
        };
        // Conservative Gershgorin lower bound: every eigenvalue satisfies |mu| <= ||W||_inf,
        // guaranteeing that (-1 / norm_inf, 1 / omega_max) contains no singularities.
        let omega_min = -norm_inf.max(omega_max);
        let bounds = SpectralBounds {
            omega_min,
            omega_max,
            rho_min: 1.0 / omega_min,
            rho_max: 1.0 / omega_max,
            is_exact: false,
        };
        let _ = self.cached_bounds.set(bounds);
        Ok(bounds)
    }

    fn lanczos_extremal_eigenvalues(
        &self,
        d: &[f64],
        max_steps: usize,
    ) -> SpatialResult<(f64, f64, f64)> {
        let n = self.n;
        let m_max = max_steps.min(n);
        let sqrt_d: Vec<f64> = d.iter().map(|&v| v.sqrt()).collect();
        let inv_sqrt_d: Vec<f64> = sqrt_d.iter().map(|&v| 1.0 / v).collect();

        // Deterministic starting vector (mix of signs to excite both positive & negative modes).
        let mut q0 = vec![0.0_f64; n];
        for (i, v) in q0.iter_mut().enumerate() {
            let phase = ((i as f64) * 1.618_033_988_749_895).sin();
            *v = if i % 2 == 0 {
                1.0 + 0.5 * phase
            } else {
                -1.0 + 0.5 * phase
            };
        }
        let norm0 = kahan_dot(&q0, &q0).sqrt();
        if norm0 == 0.0 {
            return Err(SpatialError::DegenerateVariance {
                context: "SpatialWeights::lanczos_extremal_eigenvalues",
            });
        }
        for v in &mut q0 {
            *v /= norm0;
        }

        // Contiguous flat basis buffer of size m_max * n (zero Vec<Vec<f64>> allocations).
        let mut basis = vec![0.0_f64; m_max * n];
        basis[..n].copy_from_slice(&q0);
        let mut alpha = Vec::with_capacity(m_max);
        let mut beta = Vec::with_capacity(m_max);
        let mut w_buf = vec![0.0_f64; n];
        let mut tmp = vec![0.0_f64; n];
        let mut final_beta = 0.0_f64;
        let mut unresolved_breakdown = false;

        for j in 0..m_max {
            let basis_count = j + 1;
            // w = D^{1/2} W D^{-1/2} q_j
            let qj = &basis[j * n..(j + 1) * n];
            for i in 0..n {
                tmp[i] = inv_sqrt_d[i] * qj[i];
            }
            for i in 0..n {
                let start = self.row_ptr[i];
                let end = self.row_ptr[i + 1];
                let mut sum = 0.0_f64;
                for idx in start..end {
                    sum += self.values[idx] * tmp[self.col_idx[idx]];
                }
                w_buf[i] = sqrt_d[i] * sum;
            }
            let a_j = kahan_dot(qj, &w_buf);
            alpha.push(a_j);

            // Full classical Gram-Schmidt (twice for stability) against all previous basis vectors.
            for _ in 0..2 {
                for p in 0..basis_count {
                    let prev = &basis[p * n..(p + 1) * n];
                    let proj = kahan_dot(prev, &w_buf);
                    axpy_neg_unrolled4(&mut w_buf, proj, prev);
                }
            }
            let b_j = kahan_dot(&w_buf, &w_buf).sqrt();
            final_beta = b_j;
            if j + 1 == m_max {
                break;
            }
            if b_j <= 1e-12 {
                // Invariant subspace breakdown before spanning R^n: restart with a deterministic
                // vector orthogonalized against the existing Krylov basis so disconnected components
                // or orthogonal symmetric subspaces are not missed.
                let mut restarted = false;
                for attempt in 0..4usize {
                    let salt = (basis_count + attempt * 17 + 1) as f64;
                    for (i, slot) in w_buf.iter_mut().enumerate() {
                        *slot = (((i as f64) + 1.0) * salt * 0.731_845_291).cos();
                    }
                    for _ in 0..2 {
                        for p in 0..basis_count {
                            let prev = &basis[p * n..(p + 1) * n];
                            let proj = kahan_dot(prev, &w_buf);
                            axpy_neg_unrolled4(&mut w_buf, proj, prev);
                        }
                    }
                    let r_norm = kahan_dot(&w_buf, &w_buf).sqrt();
                    if r_norm > 1e-12 {
                        beta.push(0.0);
                        let inv_r = 1.0 / r_norm;
                        let next_slice = &mut basis[basis_count * n..(basis_count + 1) * n];
                        for (dst, &w_val) in next_slice.iter_mut().zip(w_buf.iter()) {
                            *dst = w_val * inv_r;
                        }
                        restarted = true;
                        break;
                    }
                }
                if !restarted {
                    unresolved_breakdown = true;
                    break;
                }
                continue;
            }
            beta.push(b_j);
            let inv_bj = 1.0 / b_j;
            let next_slice = &mut basis[basis_count * n..(basis_count + 1) * n];
            for (dst, &w_val) in next_slice.iter_mut().zip(w_buf.iter()) {
                *dst = w_val * inv_bj;
            }
        }

        let m = alpha.len();
        let mut tridiag = DenseMatrix::zeros(m, m)?;
        for i in 0..m {
            tridiag.set(i, i, alpha[i])?;
            if i + 1 < m {
                tridiag.set(i, i + 1, beta[i])?;
                tridiag.set(i + 1, i, beta[i])?;
            }
        }
        let eig = SymmetricEigen::eigenvalues_only(&tridiag)?;
        // Only an exact full-space tridiagonalization (m == n) guarantees zero missed eigenvalues;
        // an unresolved invariant-subspace breakdown at m < n cannot certify the orthogonal complement.
        let safety_pad = if m == n {
            0.0
        } else if unresolved_breakdown {
            f64::INFINITY
        } else {
            final_beta
        };
        Ok((eig.eigenvalues[0], eig.eigenvalues[m - 1], safety_pad))
    }

    /// Shifted power iteration on `M = W + shift * I` (`shift = ||W||_inf`) for non-negative `W`.
    ///
    /// Eliminates bipartite `+/- omega_max` oscillation and validates via the Collatz-Wielandt
    /// upper bound; falls back safely to `norm_inf` if unconverged.
    fn power_iteration_shifted_perron(&self, shift: f64) -> SpatialResult<f64> {
        let n = self.n;
        let mut v = vec![1.0 / (n as f64).sqrt(); n];
        let mut wv = vec![0.0_f64; n];
        let mut lam = 0.0_f64;
        for _ in 0..400 {
            self.spmv_compensated_unchecked(&v, &mut wv);
            let mut cw_max = 0.0_f64;
            let mut all_pos = true;
            for (&wvi, &vi) in wv.iter().zip(v.iter()) {
                if vi > 1e-15 {
                    cw_max = cw_max.max(wvi / vi);
                } else {
                    all_pos = false;
                }
            }
            for (wvi, &vi) in wv.iter_mut().zip(v.iter()) {
                *wvi += shift * vi;
            }
            let norm = kahan_dot(&wv, &wv).sqrt();
            if norm == 0.0 || !norm.is_finite() {
                return Ok(shift);
            }
            let next_lam = kahan_dot(&v, &wv) - shift;
            let inv_norm = 1.0 / norm;
            for (vi, &wvi) in v.iter_mut().zip(wv.iter()) {
                *vi = wvi * inv_norm;
            }
            if (next_lam - lam).abs() <= 1e-11 * (1.0 + next_lam.abs()) {
                // Use Collatz-Wielandt upper bound when v > 0 so 1/omega_max never exceeds the pole.
                let safe_upper = if all_pos && cw_max.is_finite() && cw_max >= next_lam {
                    cw_max.min(shift)
                } else {
                    next_lam.max(1e-12).min(shift)
                };
                return Ok(safe_upper.clamp(1e-12, shift));
            }
            lam = next_lam;
        }
        // Conservative Gershgorin fallback guarantees `1 / omega_max` never crosses a singularity.
        Ok(shift)
    }

    /// Converts this CSR matrix into Compressed Sparse Column (CSC) layout.
    pub fn to_csc(&self) -> SpatialResult<CscMatrix> {
        let n = self.n;
        let nnz = self.values.len();
        let mut col_counts = vec![0usize; n];
        for &c in &self.col_idx {
            col_counts[c] += 1;
        }
        let mut col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            col_ptr[j + 1] = col_ptr[j] + col_counts[j];
        }
        let mut row_idx = vec![0usize; nnz];
        let mut values = vec![0.0_f64; nnz];
        let mut next_pos = col_ptr[..n].to_vec();
        for i in 0..n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                let c = self.col_idx[idx];
                let dst = next_pos[c];
                row_idx[dst] = i;
                values[dst] = self.values[idx];
                next_pos[c] = dst + 1;
            }
        }
        Ok(CscMatrix {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Builds the undirected adjacency pattern `pattern(W + W^T)` in CSR format using flat buffers.
    pub(crate) fn undirected_pattern(&self) -> (Vec<usize>, Vec<usize>) {
        let n = self.n;
        let mut counts = vec![0usize; n];
        for i in 0..n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            counts[i] += end - start;
            for &j in &self.col_idx[start..end] {
                counts[j] += 1;
            }
        }
        let mut raw_ptr = vec![0usize; n + 1];
        for i in 0..n {
            raw_ptr[i + 1] = raw_ptr[i] + counts[i];
        }
        let mut raw_idx = vec![0usize; raw_ptr[n]];
        let mut cursor = raw_ptr[..n].to_vec();
        for i in 0..n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for &j in &self.col_idx[start..end] {
                raw_idx[cursor[i]] = j;
                cursor[i] += 1;
                raw_idx[cursor[j]] = i;
                cursor[j] += 1;
            }
        }

        let mut adj_ptr = Vec::with_capacity(n + 1);
        let mut adj_idx = Vec::with_capacity(raw_idx.len());
        adj_ptr.push(0);
        for i in 0..n {
            let slice = &mut raw_idx[raw_ptr[i]..raw_ptr[i + 1]];
            slice.sort_unstable();
            let mut prev = usize::MAX;
            for &v in slice.iter() {
                if v != prev {
                    adj_idx.push(v);
                    prev = v;
                }
            }
            adj_ptr.push(adj_idx.len());
        }
        (adj_ptr, adj_idx)
    }

    /// Builds the symmetrically permuted matrix `Q W Q^T` in CSC format using flat counting sort.
    pub(crate) fn to_permuted_csc(&self, sym_perm: &[usize]) -> SpatialResult<CscMatrix> {
        let n = self.n;
        if sym_perm.len() != n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("permutation length {n}"),
                actual: format!("permutation length {}", sym_perm.len()),
            });
        }
        let mut inv_perm = vec![usize::MAX; n];
        for (new_idx, &old_idx) in sym_perm.iter().enumerate() {
            if old_idx >= n || inv_perm[old_idx] != usize::MAX {
                return Err(SpatialError::InvalidParameter {
                    name: "sym_perm",
                    detail: "invalid permutation in to_permuted_csc".to_string(),
                });
            }
            inv_perm[old_idx] = new_idx;
        }

        let nnz = self.values.len();
        let mut col_counts = vec![0usize; n];
        for &old_j in &self.col_idx {
            col_counts[inv_perm[old_j]] += 1;
        }
        let mut col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            col_ptr[j + 1] = col_ptr[j] + col_counts[j];
        }
        let mut entries = vec![(0usize, 0.0_f64); nnz];
        let mut cursor = col_ptr[..n].to_vec();
        for old_i in 0..n {
            let new_i = inv_perm[old_i];
            let start = self.row_ptr[old_i];
            let end = self.row_ptr[old_i + 1];
            for idx in start..end {
                let new_j = inv_perm[self.col_idx[idx]];
                let dst = cursor[new_j];
                entries[dst] = (new_i, self.values[idx]);
                cursor[new_j] = dst + 1;
            }
        }

        let mut row_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        for j in 0..n {
            let slice = &mut entries[col_ptr[j]..col_ptr[j + 1]];
            slice.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in slice.iter() {
                row_idx.push(r);
                values.push(v);
            }
        }
        Ok(CscMatrix {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KnnMetricMode {
    EuclideanSq,
    UnitSphereChordSq,
    ExactFallback,
}

#[allow(clippy::too_many_arguments)]
fn fill_knn_chunk(
    row_start: usize,
    out_chunk: &mut [usize],
    k: usize,
    coords: &[[f64; 2]],
    metric: DistanceMetric,
    mode: KnnMetricMode,
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
) {
    let n = coords.len();
    let num_rows = out_chunk.len() / k;

    if k <= 32 && mode != KnnMetricMode::ExactFallback {
        let k_track = if mode == KnnMetricMode::UnitSphereChordSq && k + 1 < n {
            k + 1
        } else {
            k
        };
        let mut exact_dists: Vec<(f64, usize)> = Vec::new();
        for offset in 0..num_rows {
            let i = row_start + offset;
            let mut best_d = [f64::INFINITY; 33];
            let mut best_j = [usize::MAX; 33];
            let mut cutoff = f64::INFINITY;

            match mode {
                KnnMetricMode::EuclideanSq => {
                    let xi = xs[i];
                    let yi = ys[i];
                    let mut j = 0usize;
                    while j + 4 <= n {
                        let dx0 = xi - xs[j];
                        let dy0 = yi - ys[j];
                        let dx1 = xi - xs[j + 1];
                        let dy1 = yi - ys[j + 1];
                        let dx2 = xi - xs[j + 2];
                        let dy2 = yi - ys[j + 2];
                        let dx3 = xi - xs[j + 3];
                        let dy3 = yi - ys[j + 3];
                        let d0 = dx0 * dx0 + dy0 * dy0;
                        let d1 = dx1 * dx1 + dy1 * dy1;
                        let d2 = dx2 * dx2 + dy2 * dy2;
                        let d3 = dx3 * dx3 + dy3 * dy3;

                        if j != i && d0 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d0, j);
                        }
                        if j + 1 != i && d1 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d1, j + 1);
                        }
                        if j + 2 != i && d2 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d2, j + 2);
                        }
                        if j + 3 != i && d3 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d3, j + 3);
                        }
                        j += 4;
                    }
                    while j < n {
                        if j != i {
                            let dx = xi - xs[j];
                            let dy = yi - ys[j];
                            let d = dx * dx + dy * dy;
                            if d <= cutoff {
                                cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d, j);
                            }
                        }
                        j += 1;
                    }
                }
                KnnMetricMode::UnitSphereChordSq => {
                    let xi = xs[i];
                    let yi = ys[i];
                    let zi = zs[i];
                    let mut j = 0usize;
                    while j + 4 <= n {
                        let dx0 = xi - xs[j];
                        let dy0 = yi - ys[j];
                        let dz0 = zi - zs[j];
                        let dx1 = xi - xs[j + 1];
                        let dy1 = yi - ys[j + 1];
                        let dz1 = zi - zs[j + 1];
                        let dx2 = xi - xs[j + 2];
                        let dy2 = yi - ys[j + 2];
                        let dz2 = zi - zs[j + 2];
                        let dx3 = xi - xs[j + 3];
                        let dy3 = yi - ys[j + 3];
                        let dz3 = zi - zs[j + 3];

                        let d0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                        let d1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
                        let d2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
                        let d3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3;

                        if j != i && d0 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d0, j);
                        }
                        if j + 1 != i && d1 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d1, j + 1);
                        }
                        if j + 2 != i && d2 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d2, j + 2);
                        }
                        if j + 3 != i && d3 <= cutoff {
                            cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d3, j + 3);
                        }
                        j += 4;
                    }
                    while j < n {
                        if j != i {
                            let dx = xi - xs[j];
                            let dy = yi - ys[j];
                            let dz = zi - zs[j];
                            let d = dx * dx + dy * dy + dz * dz;
                            if d <= cutoff {
                                cutoff = insert_topk_33(&mut best_d, &mut best_j, k_track, d, j);
                            }
                        }
                        j += 1;
                    }
                }
                KnnMetricMode::ExactFallback => {}
            }

            let dst = &mut out_chunk[offset * k..(offset + 1) * k];
            let need_exact = (mode == KnnMetricMode::UnitSphereChordSq
                && ((k_track > k
                    && (best_d[k] - best_d[k - 1]) <= 1e-11 * best_d[k - 1].max(1e-12))
                    || best_d[k - 1] < 1e-12))
                || (mode == KnnMetricMode::EuclideanSq && best_d[k - 1] < 1e-280);
            if need_exact {
                exact_dists.clear();
                exact_dists.reserve(n - 1);
                let ci = coords[i];
                for (j, &cj) in coords.iter().enumerate() {
                    if j != i {
                        exact_dists.push((compute_distance(ci, cj, metric), j));
                    }
                }
                exact_dists.select_nth_unstable_by(k - 1, |a, b| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                });
                for (slot, &(_, j)) in dst.iter_mut().zip(exact_dists[..k].iter()) {
                    *slot = j;
                }
            } else {
                dst.copy_from_slice(&best_j[..k]);
            }
            dst.sort_unstable();
        }
        return;
    }

    let mut dists: Vec<(f64, usize)> = Vec::with_capacity(n - 1);
    for offset in 0..num_rows {
        let i = row_start + offset;
        dists.clear();
        let ci = coords[i];
        for (j, &cj) in coords.iter().enumerate() {
            if j != i {
                dists.push((compute_distance(ci, cj, metric), j));
            }
        }
        dists.select_nth_unstable_by(k - 1, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        let dst = &mut out_chunk[offset * k..(offset + 1) * k];
        for (slot, &(_, j)) in dst.iter_mut().zip(dists[..k].iter()) {
            *slot = j;
        }
        dst.sort_unstable();
    }
}

#[inline]
fn insert_topk_33(
    best_d: &mut [f64; 33],
    best_j: &mut [usize; 33],
    k: usize,
    d: f64,
    j: usize,
) -> f64 {
    if d.total_cmp(&best_d[k - 1])
        .then_with(|| j.cmp(&best_j[k - 1]))
        != std::cmp::Ordering::Less
    {
        return best_d[k - 1];
    }
    let mut pos = k - 1;
    while pos > 0
        && d.total_cmp(&best_d[pos - 1])
            .then_with(|| j.cmp(&best_j[pos - 1]))
            == std::cmp::Ordering::Less
    {
        best_d[pos] = best_d[pos - 1];
        best_j[pos] = best_j[pos - 1];
        pos -= 1;
    }
    best_d[pos] = d;
    best_j[pos] = j;
    best_d[k - 1]
}

fn compute_weight_summary(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    values: &[f64],
    is_symmetric_pattern: bool,
) -> WeightSummary {
    let nnz = values.len();
    let mut row_sums = vec![0.0_f64; n];
    let mut col_sums = vec![0.0_f64; n];
    let mut col_comp = vec![0.0_f64; n];

    let mut min_neighbors = usize::MAX;
    let mut max_neighbors = 0usize;
    let mut island_count = 0usize;
    let mut is_row_standardized = true;
    let mut any_non_island = false;

    for i in 0..n {
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        let deg = end - start;
        min_neighbors = min_neighbors.min(deg);
        max_neighbors = max_neighbors.max(deg);
        if deg == 0 {
            island_count += 1;
            continue;
        }
        any_non_island = true;
        let rsum = kahan_sum(&values[start..end]);
        row_sums[i] = rsum;
        if (rsum - 1.0).abs() > 1e-12 {
            is_row_standardized = false;
        }
        for idx in start..end {
            let j = col_idx[idx];
            let w = values[idx];
            let s = col_sums[j];
            let t = s + w;
            if s.abs() >= w.abs() {
                col_comp[j] += (s - t) + w;
            } else {
                col_comp[j] += (w - t) + s;
            }
            col_sums[j] = t;
        }
    }
    for j in 0..n {
        col_sums[j] += col_comp[j];
    }
    if !any_non_island {
        min_neighbors = 0;
        is_row_standardized = false;
    }

    let s0 = kahan_sum(&row_sums);

    let mut s1_acc = NeumaierAccumulator::new();
    let mut is_symmetric = is_symmetric_pattern;
    for i in 0..n {
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        for idx in start..end {
            let j = col_idx[idx];
            let wij = values[idx];
            s1_acc.add(wij * wij);
            let j_start = row_ptr[j];
            let j_end = row_ptr[j + 1];
            let wji = match col_idx[j_start..j_end].binary_search(&i) {
                Ok(pos) => values[j_start + pos],
                Err(_) => 0.0,
            };
            if wji != 0.0 {
                s1_acc.add(wij * wji);
            }
            if is_symmetric {
                let scale = 1.0 + wij.abs().max(wji.abs());
                if (wij - wji).abs() > 1e-12 * scale {
                    is_symmetric = false;
                }
            }
        }
    }
    let s1 = s1_acc.total();

    let mut s2_acc = NeumaierAccumulator::new();
    for i in 0..n {
        let m = row_sums[i] + col_sums[i];
        s2_acc.add(m * m);
    }
    let s2 = s2_acc.total();

    WeightSummary {
        n,
        nnz,
        s0,
        s1,
        s2,
        min_neighbors,
        max_neighbors,
        mean_neighbors: (nnz as f64) / (n as f64),
        island_count,
        is_symmetric,
        is_row_standardized,
    }
}

fn validate_coords(coords: &[[f64; 2]], context: &'static str) -> SpatialResult<()> {
    let _ = validate_coords_max_abs(coords, context)?;
    Ok(())
}

fn validate_coords_max_abs(coords: &[[f64; 2]], context: &'static str) -> SpatialResult<f64> {
    let mut max_abs = 0.0_f64;
    for pt in coords {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(SpatialError::NonFiniteInput { context });
        }
        max_abs = max_abs.max(pt[0].abs()).max(pt[1].abs());
    }
    Ok(max_abs)
}

#[inline]
fn compute_distance(a: [f64; 2], b: [f64; 2], metric: DistanceMetric) -> f64 {
    match metric {
        DistanceMetric::Euclidean => (a[0] - b[0]).hypot(a[1] - b[1]),
        DistanceMetric::HaversineKm => {
            let lat1 = a[0].to_radians();
            let lat2 = b[0].to_radians();
            let dlat = (b[0] - a[0]).to_radians();
            let dlon = (b[1] - a[1]).to_radians();
            let s_lat = (0.5 * dlat).sin();
            let s_lon = (0.5 * dlon).sin();
            let h = s_lat * s_lat + lat1.cos() * lat2.cos() * s_lon * s_lon;
            2.0 * EARTH_RADIUS_KM * h.max(0.0).sqrt().min(1.0).asin()
        }
    }
}

fn check_symmetric_pattern(n: usize, row_ptr: &[usize], col_idx: &[usize]) -> bool {
    for i in 0..n {
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        for &j in &col_idx[start..end] {
            let j_start = row_ptr[j];
            let j_end = row_ptr[j + 1];
            if col_idx[j_start..j_end].binary_search(&i).is_err() {
                return false;
            }
        }
    }
    true
}

fn polygons_queen_touch(
    verts_a: &[[f64; 2]],
    segs_a: &[([f64; 2], [f64; 2])],
    verts_b: &[[f64; 2]],
    segs_b: &[([f64; 2], [f64; 2])],
    tol: f64,
) -> bool {
    // 1. Shared vertex within snap_tol.
    if tol == 0.0 && verts_a.len() * verts_b.len() > 64 {
        let mut set: HashMap<(u64, u64), ()> = HashMap::with_capacity(verts_a.len());
        for &p in verts_a {
            set.insert((norm_bits(p[0]), norm_bits(p[1])), ());
        }
        for &q in verts_b {
            if set.contains_key(&(norm_bits(q[0]), norm_bits(q[1]))) {
                return true;
            }
        }
    } else {
        let tol2 = tol * tol;
        for &p in verts_a {
            for &q in verts_b {
                let dx = p[0] - q[0];
                let dy = p[1] - q[1];
                if dx * dx + dy * dy <= tol2 {
                    return true;
                }
            }
        }
    }

    // 2. Intersecting or touching boundary segments.
    for &(a1, a2) in segs_a {
        for &(b1, b2) in segs_b {
            if segments_intersect_or_touch(a1, a2, b1, b2, tol) {
                return true;
            }
        }
    }
    false
}

fn polygons_rook_touch(
    segs_a: &[([f64; 2], [f64; 2])],
    segs_b: &[([f64; 2], [f64; 2])],
    tol: f64,
) -> bool {
    for &(a1, a2) in segs_a {
        for &(b1, b2) in segs_b {
            if segments_share_positive_overlap(a1, a2, b1, b2, tol) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn norm_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 == 0.0 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0);
    let proj_x = a[0] + t * abx;
    let proj_y = a[1] + t * aby;
    (p[0] - proj_x).hypot(p[1] - proj_y)
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn segments_intersect_or_touch(
    a1: [f64; 2],
    a2: [f64; 2],
    b1: [f64; 2],
    b2: [f64; 2],
    tol: f64,
) -> bool {
    // Quick bbox check.
    let ax_min = a1[0].min(a2[0]) - tol;
    let ax_max = a1[0].max(a2[0]) + tol;
    let ay_min = a1[1].min(a2[1]) - tol;
    let ay_max = a1[1].max(a2[1]) + tol;
    let bx_min = b1[0].min(b2[0]);
    let bx_max = b1[0].max(b2[0]);
    let by_min = b1[1].min(b2[1]);
    let by_max = b1[1].max(b2[1]);
    if ax_max < bx_min || bx_max < ax_min || ay_max < by_min || by_max < ay_min {
        return false;
    }

    if point_to_segment_dist(a1, b1, b2) <= tol
        || point_to_segment_dist(a2, b1, b2) <= tol
        || point_to_segment_dist(b1, a1, a2) <= tol
        || point_to_segment_dist(b2, a1, a2) <= tol
    {
        return true;
    }

    let o1 = orient2d(a1, a2, b1);
    let o2 = orient2d(a1, a2, b2);
    let o3 = orient2d(b1, b2, a1);
    let o4 = orient2d(b1, b2, a2);
    ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
}

fn segments_share_positive_overlap(
    a1: [f64; 2],
    a2: [f64; 2],
    b1: [f64; 2],
    b2: [f64; 2],
    tol: f64,
) -> bool {
    let ax = a2[0] - a1[0];
    let ay = a2[1] - a1[1];
    let len_a = ax.hypot(ay);
    let bx = b2[0] - b1[0];
    let by = b2[1] - b1[1];
    let len_b = bx.hypot(by);
    if len_a <= tol || len_b <= tol {
        return false;
    }
    let ux = ax / len_a;
    let uy = ay / len_a;

    // Perpendicular distances of b1 and b2 from line(a1, a2).
    let perp_b1 = ((b1[0] - a1[0]) * (-uy) + (b1[1] - a1[1]) * ux).abs();
    let perp_b2 = ((b2[0] - a1[0]) * (-uy) + (b2[1] - a1[1]) * ux).abs();
    let eff_tol = tol.max(1e-12 * len_a.max(len_b));
    if perp_b1 > eff_tol || perp_b2 > eff_tol {
        return false;
    }

    // Project both segments onto unit direction u of segment A.
    let tb1 = (b1[0] - a1[0]) * ux + (b1[1] - a1[1]) * uy;
    let tb2 = (b2[0] - a1[0]) * ux + (b2[1] - a1[1]) * uy;
    let b_lo = tb1.min(tb2);
    let b_hi = tb1.max(tb2);

    let overlap_lo = 0.0_f64.max(b_lo);
    let overlap_hi = len_a.min(b_hi);
    overlap_hi - overlap_lo > eff_tol
}
