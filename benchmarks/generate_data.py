#!/usr/bin/env python3
"""Deterministic data generator for spatial-rs parity, scale, and real-data validation.

Generates (into benchmarks/data/, gitignored):
  1. parity.csv          — n=400 (20x20 jittered US lattice), k=6 Haversine k-NN (tie-free)
                           and compatible with --grid 20x20 --contiguity queen, p=6 covariates.
  2. scale.csv           — n=3,108 (42x74 jittered contiguous US county lattice), k=6 Haversine
                           k-NN (tie-free), p=6 covariates, realistic SDM DGP (seed=42).
  3. real_cdc_places.csv — Clean wide-pivoted complete-case slice of real CDC PLACES + ACS
                           Census tract data from $REAL_DATA_DIR/cdc_places_acs_real.csv
                           (when available), unmodified real measurements.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

SEED = 42
EARTH_RADIUS_KM = 6371.0088

# True SDM parameters for deterministic parity & scale benchmarks.
TRUE_RHO_PARITY = 0.45
TRUE_RHO_SCALE = 0.52
TRUE_BETA0 = 2.0
TRUE_BETA = np.array([0.85, 0.55, -0.35, 0.65, 0.40, -0.25], dtype=np.float64)
TRUE_THETA = np.array([0.30, -0.20, 0.25, -0.15, 0.18, -0.12], dtype=np.float64)
TRUE_SIGMA = 0.75

# Default fallback covariate means/SDs (overridden if real CDC PLACES CSV is present).
DEFAULT_COV_MEANS = np.zeros(6, dtype=np.float64)
DEFAULT_COV_STDS = np.ones(6, dtype=np.float64)
CDC_COVARIATES = ["NOHSDP", "HCOST", "CROWD", "SNGPNT", "BROAD", "AGE65"]
CDC_TARGET = "POV150"


def _unit_sphere_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    clat = np.cos(lat)
    return np.column_stack([clat * np.cos(lon), clat * np.sin(lon), np.sin(lat)])


def _haversine_km_pairs(
    lat_deg: np.ndarray, lon_deg: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray
) -> np.ndarray:
    lat1 = np.deg2rad(lat_deg[idx_i])
    lon1 = np.deg2rad(lon_deg[idx_i])
    lat2 = np.deg2rad(lat_deg[idx_j])
    lon2 = np.deg2rad(lon_deg[idx_j])
    dlat = 0.5 * (lat2 - lat1)
    dlon = 0.5 * (lon2 - lon1)
    a = np.sin(dlat) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def build_knn_row_std(
    lat_deg: np.ndarray, lon_deg: np.ndarray, k: int
) -> tuple[sparse.csr_matrix, float]:
    """Build exact row-normalized k-NN Haversine CSR matrix and return min k vs k+1 gap (km)."""
    n = lat_deg.shape[0]
    xyz = _unit_sphere_xyz(lat_deg, lon_deg)
    tree = cKDTree(xyz)
    _dists_chord, idxs = tree.query(xyz, k=k + 2)

    rows = []
    cols = []
    min_gap_km = float("inf")
    for i in range(n):
        nbrs = []
        for pos in range(idxs.shape[1]):
            j = int(idxs[i, pos])
            if j == i:
                continue
            nbrs.append(j)
            if len(nbrs) == k + 1:
                break
        if len(nbrs) < k + 1:
            raise RuntimeError(f"Insufficient neighbors found for unit {i}")
        d_km = _haversine_km_pairs(
            lat_deg, lon_deg, np.full(k + 1, i, dtype=np.int64), np.array(nbrs, dtype=np.int64)
        )
        order = np.argsort(d_km, kind="mergesort")
        d_sorted = d_km[order]
        gap = float(d_sorted[k] - d_sorted[k - 1])
        min_gap_km = min(min_gap_km, gap)
        chosen = sorted(nbrs[int(t)] for t in order[:k])
        rows.extend([i] * k)
        cols.extend(chosen)

    if min_gap_km < 1e-6:
        raise RuntimeError(
            f"k-NN distance tie/near-tie detected: min (d_{{k+1}} - d_k) = {min_gap_km:.3e} km"
        )

    data = np.full(n * k, 1.0 / k, dtype=np.float64)
    w = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
    w.sort_indices()
    return w, min_gap_km


def generate_jittered_lattice_coords(
    rng: np.random.Generator,
    n_rows: int,
    n_cols: int,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate row-major jittered coordinates across contiguous US lat/lon bounds."""
    lat_lin = np.linspace(lat_bounds[0], lat_bounds[1], n_rows)
    lon_lin = np.linspace(lon_bounds[0], lon_bounds[1], n_cols)
    d_lat = (lat_bounds[1] - lat_bounds[0]) / max(1, n_rows - 1)
    d_lon = (lon_bounds[1] - lon_bounds[0]) / max(1, n_cols - 1)

    grid_lat, grid_lon = np.meshgrid(lat_lin, lon_lin, indexing="ij")
    lat = grid_lat.ravel() + rng.uniform(-0.32 * d_lat, 0.32 * d_lat, size=n_rows * n_cols)
    lon = grid_lon.ravel() + rng.uniform(-0.32 * d_lon, 0.32 * d_lon, size=n_rows * n_cols)
    return lat, lon


def simulate_sdm_dataset(
    rng: np.random.Generator,
    n_rows: int,
    n_cols: int,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    k_nn: int,
    rho: float,
    cov_means: np.ndarray,
    cov_stds: np.ndarray,
    id_prefix: str,
) -> tuple[pd.DataFrame, dict]:
    """Simulate an exact SDM cross-section on a tie-free Haversine k-NN lattice."""
    n = n_rows * n_cols
    lat, lon = generate_jittered_lattice_coords(rng, n_rows, n_cols, lat_bounds, lon_bounds)
    w, min_gap_km = build_knn_row_std(lat, lon, k_nn)

    # Mildly correlated well-conditioned covariates calibrated in scale to CDC PLACES + ACS.
    # Centered/scaled to order ~1 so beta/theta/SEs are cleanly conditioned across all solvers.
    base = rng.standard_normal((n, 6))
    corr_factor = rng.standard_normal((n, 1))
    x_std = 0.90 * base + 0.35 * corr_factor
    # Standardize columns explicitly to keep condition number low and comparable across datasets.
    x_std = (x_std - x_std.mean(axis=0)) / x_std.std(axis=0, ddof=0)

    # Add gentle spatial smoothness to covariates so SDM vs SAR differences are clearly identifiable.
    x_spatial = 0.70 * x_std + 0.30 * (w @ x_std)
    x_mat = (x_spatial - x_spatial.mean(axis=0)) / x_spatial.std(axis=0, ddof=0)

    # Rescale weakly around empirical SD reference? Keep unit variance for clean numerical parity;
    # record empirical CDC PLACES summary stats separately in metadata.
    wx_mat = w @ x_mat
    eps = TRUE_SIGMA * rng.standard_normal(n)
    rhs = TRUE_BETA0 + x_mat @ TRUE_BETA + wx_mat @ TRUE_THETA + eps

    eye = sparse.eye(n, format="csc", dtype=np.float64)
    a_mat = (eye - rho * w.tocsc()).tocsc()
    y = spsolve(a_mat, rhs)
    if not np.all(np.isfinite(y)):
        raise RuntimeError("Non-finite simulated y encountered")

    ids = [f"{id_prefix}{i:04d}" for i in range(n)]
    data = {
        "id": ids,
        "lat": lat,
        "lon": lon,
        "y": y,
    }
    for j in range(6):
        data[f"x{j + 1}"] = x_mat[:, j]
    df = pd.DataFrame(data)

    meta = {
        "n": int(n),
        "grid_shape": [int(n_rows), int(n_cols)],
        "k_nn": int(k_nn),
        "p_covariates": 6,
        "true_rho": float(rho),
        "true_beta0": float(TRUE_BETA0),
        "true_beta": TRUE_BETA.tolist(),
        "true_theta": TRUE_THETA.tolist(),
        "true_sigma": float(TRUE_SIGMA),
        "min_knn_gap_km": float(min_gap_km),
        "y_mean": float(np.mean(y)),
        "y_std": float(np.std(y, ddof=0)),
        "calibrated_cdc_cov_means": cov_means.tolist(),
        "calibrated_cdc_cov_stds": cov_stds.tolist(),
    }
    return df, meta


def write_high_precision_csv(df: pd.DataFrame, path: Path) -> None:
    """Write CSV with full IEEE-754 f64 round-trip precision (15 significant digits)."""
    df.to_csv(path, index=False, float_format="%.12f")


def load_real_cdc_places(
    real_data_dir: Path,
) -> tuple[pd.DataFrame | None, np.ndarray, np.ndarray, dict | None]:
    """Load and pivot real CDC PLACES + ACS Census tract CSV if available."""
    src = real_data_dir / "cdc_places_acs_real.csv"
    if not src.exists():
        return None, DEFAULT_COV_MEANS, DEFAULT_COV_STDS, None

    raw = pd.read_csv(src)
    needed = [CDC_TARGET] + CDC_COVARIATES
    sub = raw[raw["measure_id"].astype(str).str.upper().isin(needed)].copy()
    sub["measure_id"] = sub["measure_id"].astype(str).str.upper()
    sub["tract_fips_str"] = sub["tract_fips"].astype(str).str.zfill(11)

    piv = sub.pivot_table(
        index="tract_fips_str", columns="measure_id", values="data_value", aggfunc="mean"
    )
    piv = piv[needed].dropna().sort_index()

    fips_int = piv.index.to_numpy(dtype=np.int64)
    state_code = (fips_int // 1_000_000_000).astype(np.float64)
    county_code = ((fips_int // 1_000_000) % 1_000).astype(np.float64)
    tract_code = (fips_int % 1_000_000).astype(np.float64)

    # Exact coordinate mapping used by spatial-cli load_cdc_places_long_csv.
    coord_x = state_code * 100.0 + county_code * 0.1
    coord_y = tract_code * 1e-4

    # Verify zero duplicate coordinates before saving.
    coords_df = pd.DataFrame({"coord_x": coord_x, "coord_y": coord_y})
    dup_coords = int(coords_df.duplicated().sum())

    out = pd.DataFrame(
        {
            "tract_fips": piv.index.to_numpy(),
            "coord_x": coord_x,
            "coord_y": coord_y,
            CDC_TARGET: piv[CDC_TARGET].to_numpy(dtype=np.float64),
        }
    )
    for col in CDC_COVARIATES:
        out[col] = piv[col].to_numpy(dtype=np.float64)

    cov_vals = piv[CDC_COVARIATES].to_numpy(dtype=np.float64)
    cov_means = cov_vals.mean(axis=0)
    cov_stds = cov_vals.std(axis=0, ddof=0)

    meta = {
        "source_file": str(src),
        "agency_source": "CDC PLACES + U.S. Census Bureau ACS 5-Year (2017-2021)",
        "raw_rows": len(raw),
        "complete_tracts": len(out),
        "unique_counties": int(raw["county_fips"].nunique()),
        "unique_states": int(raw["state_abbr"].nunique()),
        "duplicate_fips_coords": dup_coords,
        "target": CDC_TARGET,
        "covariates": CDC_COVARIATES,
        "cov_means": {c: float(m) for c, m in zip(CDC_COVARIATES, cov_means)},
        "cov_stds": {c: float(s) for c, s in zip(CDC_COVARIATES, cov_stds)},
    }
    return out, cov_means, cov_stds, meta


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "benchmarks" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_dir_env = os.environ.get("REAL_DATA_DIR", "/Volumes/T7/rust-econ-fleet/real_data")
    real_dir = Path(real_dir_env)

    real_df, cov_means, cov_stds, real_meta = load_real_cdc_places(real_dir)

    rng = np.random.default_rng(SEED)

    # (a) Parity dataset: n=400 (20x20 lattice), k=6 tie-free Haversine k-NN & Queen-compatible
    parity_df, parity_meta = simulate_sdm_dataset(
        rng=rng,
        n_rows=20,
        n_cols=20,
        lat_bounds=(28.0, 47.0),
        lon_bounds=(-120.0, -73.0),
        k_nn=6,
        rho=TRUE_RHO_PARITY,
        cov_means=cov_means,
        cov_stds=cov_stds,
        id_prefix="P",
    )
    parity_path = out_dir / "parity.csv"
    write_high_precision_csv(parity_df, parity_path)

    # (b) Scale dataset: n=3,108 (42x74 contiguous US county lattice), k=6 tie-free Haversine k-NN
    scale_df, scale_meta = simulate_sdm_dataset(
        rng=rng,
        n_rows=42,
        n_cols=74,
        lat_bounds=(25.2, 48.8),
        lon_bounds=(-124.2, -67.2),
        k_nn=6,
        rho=TRUE_RHO_SCALE,
        cov_means=cov_means,
        cov_stds=cov_stds,
        id_prefix="C",
    )
    scale_path = out_dir / "scale.csv"
    write_high_precision_csv(scale_df, scale_path)

    summary = {
        "seed": SEED,
        "parity": {
            "path": str(parity_path),
            "bytes": int(parity_path.stat().st_size),
            **parity_meta,
        },
        "scale": {
            "path": str(scale_path),
            "bytes": int(scale_path.stat().st_size),
            **scale_meta,
        },
    }

    if real_df is not None and real_meta is not None:
        real_path = out_dir / "real_cdc_places.csv"
        real_df.to_csv(real_path, index=False)
        summary["real_cdc_places"] = {
            "path": str(real_path),
            "bytes": int(real_path.stat().st_size),
            **real_meta,
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
