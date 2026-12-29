#!/usr/bin/env python3
"""Independent, vectorized Python/SciPy reference oracle and benchmark for spatial-rs.

Uses only NumPy, SciPy (sparse, sparse.linalg, spatial, optimize, stats), and pandas:
  - Row-normalized CSR spatial weights (k-NN Haversine / Euclidean and Queen/Rook lattice)
  - Global Moran's I and Geary's C (exact analytical moments + batched SpMM permutations)
  - Local Moran's I_i (LISA, Anselin 1995 / Sokal et al. 1998 conditional moments)
  - Local Getis-Ord G_i* (Ord & Getis 1995, self-inclusive binary scale-invariant form)
  - OLS (Householder QR), Cliff-Ord (1981) residual Moran's I, Anselin (1988) LM tests
  - SAR, SEM, SDM MLE via sparse LU (splu) / exact eigenvalues + bounded Brent optimization
  - Exact Expected Fisher Information covariance matrices and nested LR/Wald tests
  - LeSage & Pace (2009) direct/indirect/total impacts (exact + Hutchinson power series MC)
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats
from scipy.linalg import eigvalsh, solve_triangular
from scipy.linalg import qr as scipy_qr
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0088


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB across macOS and Linux."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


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


def build_knn_weights(
    c0: np.ndarray, c1: np.ndarray, k: int, metric: str = "haversine"
) -> sparse.csr_matrix:
    """Build row-normalized k-NN CSR weights using cKDTree (monotone embedding for Haversine)."""
    n = c0.shape[0]
    if metric == "haversine":
        pts = _unit_sphere_xyz(c0, c1)
    elif metric == "euclidean":
        pts = np.column_stack([c0, c1])
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    tree = cKDTree(pts)
    # Query extra slots in case of self-matches at index 0..k.
    dists, idxs = tree.query(pts, k=min(n, k + 2))

    # Fast vectorized path when self is always in the returned list and no k vs k+1 ties exist.
    self_mask = idxs == np.arange(n)[:, None]
    if np.all(self_mask.sum(axis=1) == 1) and metric in ("euclidean", "haversine"):
        non_self = idxs[~self_mask].reshape(n, idxs.shape[1] - 1)[:, :k]
        d_ns = dists[~self_mask].reshape(n, idxs.shape[1] - 1)
        scale = np.maximum(1.0, d_ns[:, k - 1])
        has_tie = bool(np.any((d_ns[:, k] - d_ns[:, k - 1]) <= 1e-12 * scale))
        if not has_tie:
            cols = np.sort(non_self, axis=1).ravel()
            rows = np.repeat(np.arange(n, dtype=np.int64), k)
        elif metric == "haversine":
            rows_list: List[int] = []
            cols_list: List[int] = []
            for i in range(n):
                cands = [int(j) for j in idxs[i] if int(j) != i]
                d_km = _haversine_km_pairs(
                    c0, c1, np.full(len(cands), i, dtype=np.int64), np.array(cands, dtype=np.int64)
                )
                # Strict lexicographic tie-breaking by (distance, neighbor_index) matching spatial-core.
                order = np.lexsort((np.array(cands, dtype=np.int64), d_km))[:k]
                chosen = sorted(cands[int(t)] for t in order)
                rows_list.extend([i] * k)
                cols_list.extend(chosen)
            rows = np.array(rows_list, dtype=np.int64)
            cols = np.array(cols_list, dtype=np.int64)
        else:
            # Exact (distance, neighbor_index) deterministic tie-breaking matching spatial-core.
            rows_list = []
            cols_list = []
            for i in range(n):
                if (d_ns[i, k] - d_ns[i, k - 1]) <= 1e-12 * scale[i]:
                    d_all = np.hypot(c0 - c0[i], c1 - c1[i])
                    d_all[i] = np.inf
                    order = np.argsort(d_all, kind="mergesort")[:k]
                    chosen = sorted(int(j) for j in order)
                else:
                    chosen = sorted(int(j) for j in non_self[i])
                rows_list.extend([i] * k)
                cols_list.extend(chosen)
            rows = np.array(rows_list, dtype=np.int64)
            cols = np.array(cols_list, dtype=np.int64)
    else:
        rows_list = []
        cols_list = []
        for i in range(n):
            cands = [int(j) for j in idxs[i] if int(j) != i]
            if len(cands) < k:
                # Rare fallback when exact duplicate coordinates exist.
                if metric == "haversine":
                    all_j = np.arange(n, dtype=np.int64)
                    d_all = _haversine_km_pairs(c0, c1, np.full(n, i, dtype=np.int64), all_j)
                else:
                    d_all = np.hypot(c0 - c0[i], c1 - c1[i])
                d_all[i] = np.inf
                order = np.argsort(d_all, kind="mergesort")[:k]
                chosen = sorted(int(j) for j in order)
            else:
                chosen = sorted(cands[:k])
            rows_list.extend([i] * k)
            cols_list.extend(chosen)
        rows = np.array(rows_list, dtype=np.int64)
        cols = np.array(cols_list, dtype=np.int64)

    data = np.full(n * k, 1.0 / k, dtype=np.float64)
    w = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
    w.sort_indices()
    return w


def build_grid_contiguity(n_rows: int, n_cols: int, contiguity: str = "queen") -> sparse.csr_matrix:
    """Build row-normalized Queen or Rook contiguity CSR matrix on an n_rows x n_cols lattice."""
    n = n_rows * n_cols
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if contiguity == "queen":
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    elif contiguity != "rook":
        raise ValueError(f"Unsupported contiguity: {contiguity}")

    rows_all = []
    cols_all = []
    rr, cc = np.divmod(np.arange(n, dtype=np.int64), n_cols)
    for dr, dc in offsets:
        nr = rr + dr
        nc = cc + dc
        mask = (nr >= 0) & (nr < n_rows) & (nc >= 0) & (nc < n_cols)
        rows_all.append(np.nonzero(mask)[0])
        cols_all.append(nr[mask] * n_cols + nc[mask])

    rows = np.concatenate(rows_all)
    cols = np.concatenate(cols_all)
    data = np.ones(rows.shape[0], dtype=np.float64)
    w_bin = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
    row_sums = np.asarray(w_bin.sum(axis=1)).ravel()
    inv_row = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    w = sparse.diags(inv_row) @ w_bin
    w = w.tocsr()
    w.sort_indices()
    return w


def weight_invariants(w: sparse.csr_matrix) -> Dict[str, Any]:
    """Compute Cliff-Ord (1981) weight invariants S0, S1, S2 and structural summary."""
    n = w.shape[0]
    row_sums = np.asarray(w.sum(axis=1)).ravel()
    col_sums = np.asarray(w.sum(axis=0)).ravel()
    s0 = float(row_sums.sum())
    w_sym = w + w.T
    s1 = float(0.5 * w_sym.multiply(w_sym).sum())
    s2 = float(np.sum((row_sums + col_sums) ** 2))
    degs = np.diff(w.indptr)
    diff_sym = w - w.T
    is_sym = bool(diff_sym.nnz == 0 or np.max(np.abs(diff_sym.data)) <= 1e-12)
    is_row_std = bool(np.all(np.abs(row_sums[degs > 0] - 1.0) <= 1e-12))
    return {
        "n": int(n),
        "nnz": int(w.nnz),
        "s0": s0,
        "s1": s1,
        "s2": s2,
        "min_neighbors": int(degs.min()),
        "max_neighbors": int(degs.max()),
        "mean_neighbors": float(degs.mean()),
        "island_count": int(np.sum(degs == 0)),
        "is_symmetric": is_sym,
        "is_row_standardized": is_row_std,
    }


def compute_spectral_bounds(
    w: sparse.csr_matrix, is_grid_contiguity: bool = False
) -> Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (omega_min, omega_max, real_eigs_if_symmetric, complex_eigs_if_small)."""
    n = w.shape[0]
    summary = weight_invariants(w)
    omega_max = 1.0 if (summary["is_row_standardized"] and summary["island_count"] == 0) else None

    if is_grid_contiguity and summary["island_count"] == 0 and n <= 1200:
        # Row-normalized contiguity is similar to D^{-1/2} A D^{-1/2} where A = binary symmetric.
        w_bin = w.copy()
        w_bin.data = np.ones_like(w_bin.data)
        d = np.diff(w_bin.indptr).astype(np.float64)
        inv_sqrt_d = 1.0 / np.sqrt(d)
        w_sym = (sparse.diags(inv_sqrt_d) @ w_bin @ sparse.diags(inv_sqrt_d)).toarray()
        w_sym = 0.5 * (w_sym + w_sym.T)
        eigs = eigvalsh(w_sym)
        return float(eigs[0]), float(eigs[-1]), eigs, None

    if n <= 600:
        eigs_c = np.linalg.eigvals(w.toarray())
        real_mask = np.abs(eigs_c.imag) <= 1e-10
        real_vals = eigs_c.real[real_mask]
        om_min = float(np.min(real_vals)) if real_vals.size > 0 else -1.0
        om_max = omega_max if omega_max is not None else float(np.max(real_vals))
        return om_min, om_max, None, eigs_c

    # For large row-normalized non-negative W, ||W||_inf = 1 guarantees all |mu| <= 1,
    # so [-1, 1] is always a safe valid spectral enclosure (matches spatial-core large-n domain).
    return -1.0, (omega_max if omega_max is not None else 1.0), None, None


def normal_two_sided_p(z: np.ndarray | float) -> np.ndarray | float:
    return stats.norm.sf(np.abs(z)) * 2.0


def _perm_summary(obs: float, sims: np.ndarray) -> Dict[str, Any]:
    m = sims.shape[0]
    mean = float(np.mean(sims))
    std = float(np.std(sims, ddof=1))
    z = (obs - mean) / std if std > 0.0 else 0.0
    c_ge = int(np.sum(sims >= obs))
    c_le = int(np.sum(sims <= obs))
    p_one = float((min(c_ge, c_le) + 1) / (m + 1))
    p_two = float(min(1.0, 2.0 * p_one))
    return {
        "permutations": int(m),
        "mean": mean,
        "std_dev": std,
        "z_score": float(z),
        "p_value_one_sided": p_one,
        "p_value_two_sided": p_two,
        "count_ge": c_ge,
        "count_le": c_le,
    }


def moran_i(
    y: np.ndarray,
    w: sparse.csr_matrix,
    summary: Dict[str, Any],
    permutations: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    n = y.shape[0]
    n_f = float(n)
    z = y - np.mean(y)
    sum_z2 = float(np.dot(z, z))
    m2 = sum_z2 / n_f
    m4 = float(np.sum((z * z) ** 2)) / n_f
    b2 = m4 / (m2 * m2)

    s0, s1, s2 = summary["s0"], summary["s1"], summary["s2"]
    s0_sq = s0 * s0

    wz = w @ z
    factor = n_f / (s0 * sum_z2)
    stat = float(factor * np.dot(z, wz))
    exp_i = -1.0 / (n_f - 1.0)

    e_i2_n = (n_f * n_f * s1 - n_f * s2 + 3.0 * s0_sq) / ((n_f * n_f - 1.0) * s0_sq)
    var_n = e_i2_n - exp_i * exp_i

    num_r = n_f * ((n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0_sq) - b2 * (
        (n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0_sq
    )
    den_r = (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * s0_sq
    var_r = num_r / den_r - exp_i * exp_i

    z_n = (stat - exp_i) / math.sqrt(var_n)
    z_r = (stat - exp_i) / math.sqrt(var_r)

    res: Dict[str, Any] = {
        "statistic": stat,
        "expected": exp_i,
        "var_normality": float(var_n),
        "var_randomization": float(var_r),
        "z_normality": float(z_n),
        "z_randomization": float(z_r),
        "p_normality": float(normal_two_sided_p(z_n)),
        "p_randomization": float(normal_two_sided_p(z_r)),
        "kurtosis_b2": float(b2),
    }

    if permutations > 0:
        # Batched SpMM permutation testing: idiomatic fast vectorized SciPy.
        sims = np.empty(permutations, dtype=np.float64)
        batch = 500
        for start in range(0, permutations, batch):
            end = min(permutations, start + batch)
            b_sz = end - start
            z_tile = np.broadcast_to(z[:, None], (n, b_sz))
            z_perm = rng.permuted(z_tile, axis=0)
            wz_perm = w @ z_perm
            sims[start:end] = factor * np.einsum("ij,ij->j", z_perm, wz_perm)
        res["permutation"] = _perm_summary(stat, sims)

    return res


def geary_c(
    y: np.ndarray,
    w: sparse.csr_matrix,
    summary: Dict[str, Any],
    permutations: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    n = y.shape[0]
    n_f = float(n)
    z = y - np.mean(y)
    sum_z2 = float(np.dot(z, z))
    m2 = sum_z2 / n_f
    m4 = float(np.sum((z * z) ** 2)) / n_f
    b2 = m4 / (m2 * m2)

    s0, s1, s2 = summary["s0"], summary["s1"], summary["s2"]
    s0_sq = s0 * s0

    # Direct exact difference formula to eliminate cancellation on observed Geary's C.
    coo = w.tocoo()
    diff = z[coo.row] - z[coo.col]
    factor = (n_f - 1.0) / (2.0 * s0 * sum_z2)
    stat = float(factor * np.sum(coo.data * diff * diff))
    exp_c = 1.0

    var_n = ((2.0 * s1 + s2) * (n_f - 1.0) - 4.0 * s0_sq) / (2.0 * (n_f + 1.0) * s0_sq)
    term1 = (n_f - 1.0) * s1 * (n_f * n_f - 3.0 * n_f + 3.0 - (n_f - 1.0) * b2)
    term2 = 0.25 * (n_f - 1.0) * s2 * (n_f * n_f + 3.0 * n_f - 6.0 - (n_f * n_f - n_f + 2.0) * b2)
    term3 = s0_sq * (n_f * n_f - 3.0 - (n_f - 1.0) * (n_f - 1.0) * b2)
    var_r = (term1 - term2 + term3) / (n_f * (n_f - 2.0) * (n_f - 3.0) * s0_sq)

    z_n = (stat - exp_c) / math.sqrt(var_n)
    z_r = (stat - exp_c) / math.sqrt(var_r)

    res: Dict[str, Any] = {
        "statistic": stat,
        "expected": exp_c,
        "var_normality": float(var_n),
        "var_randomization": float(var_r),
        "z_normality": float(z_n),
        "z_randomization": float(z_r),
        "p_normality": float(normal_two_sided_p(z_n)),
        "p_randomization": float(normal_two_sided_p(z_r)),
        "kurtosis_b2": float(b2),
    }

    if permutations > 0:
        # Vectorized Geary's C identity: sum w_ij (z_i - z_j)^2 = (row_sum + col_sum) . z^2 - 2 z^T W z.
        rc_sum = np.asarray(w.sum(axis=1)).ravel() + np.asarray(w.sum(axis=0)).ravel()
        sims = np.empty(permutations, dtype=np.float64)
        batch = 500
        for start in range(0, permutations, batch):
            end = min(permutations, start + batch)
            b_sz = end - start
            z_tile = np.broadcast_to(z[:, None], (n, b_sz))
            z_perm = rng.permuted(z_tile, axis=0)
            wz_perm = w @ z_perm
            diag_part = rc_sum @ (z_perm * z_perm)
            cross_part = 2.0 * np.einsum("ij,ij->j", z_perm, wz_perm)
            sims[start:end] = factor * (diag_part - cross_part)
        res["permutation"] = _perm_summary(stat, sims)

    return res


def _sample_without_replacement_batch(
    n: int, k_max: int, m_perms: int, rng: np.random.Generator
) -> np.ndarray:
    """Fast vectorized k_max distinct draws from 0..n-1 per permutation (shape: m_perms x k_max)."""
    # For small k_max << n (here k_max <= 8, n >= 400), rejection on duplicate rows is rare (~1-4%).
    idx = rng.integers(0, n, size=(m_perms, k_max), dtype=np.int32)
    # Check rows for collisions and resample only colliding rows.
    sorted_idx = np.sort(idx, axis=1)
    bad = np.any(sorted_idx[:, 1:] == sorted_idx[:, :-1], axis=1)
    while np.any(bad):
        bad_pos = np.nonzero(bad)[0]
        new_rows = rng.integers(0, n, size=(bad_pos.size, k_max), dtype=np.int32)
        idx[bad_pos] = new_rows
        s = np.sort(new_rows, axis=1)
        still_bad = np.any(s[:, 1:] == s[:, :-1], axis=1)
        bad[bad_pos] = still_bad
    return idx


def local_moran(
    y: np.ndarray,
    w: sparse.csr_matrix,
    summary: Dict[str, Any],
    permutations: int,
    rng: np.random.Generator,
    include_arrays: bool,
) -> Dict[str, Any]:
    """Local Moran's I_i (population m2 scaling, conditional randomization moments)."""
    n = y.shape[0]
    n_f = float(n)
    z = y - np.mean(y)
    sum_z2 = float(np.dot(z, z))
    m2 = sum_z2 / n_f

    lag = w @ z
    local_i = (z / m2) * lag

    wi_sum = np.asarray(w.sum(axis=1)).ravel()
    wi2_sum = np.asarray(w.multiply(w).sum(axis=1)).ravel()

    zi2 = z * z
    s_minus_i_2 = sum_z2 - zi2
    expected = -(wi_sum * zi2) / ((n_f - 1.0) * m2)
    variance = (
        (zi2 / (m2 * m2))
        * (((n_f - 1.0) * s_minus_i_2 - zi2) / ((n_f - 1.0) * (n_f - 1.0) * (n_f - 2.0)))
        * ((n_f - 1.0) * wi2_sum - wi_sum * wi_sum)
    )
    variance = np.maximum(variance, 0.0)
    z_score = np.divide(
        local_i - expected, np.sqrt(variance), out=np.zeros(n), where=variance > 0.0
    )
    p_anal = np.where(variance > 0.0, normal_two_sided_p(z_score), 1.0)
    global_i_check = float(np.sum(local_i) / summary["s0"])

    out: Dict[str, Any] = {"global_i_check": global_i_check}

    if permutations > 0:
        # Conditional permutation: hold z_i fixed and sample k_i distinct neighbors from z_{-i}.
        degs = np.diff(w.indptr)
        unique_degs = np.unique(degs)
        p_two = np.ones(n, dtype=np.float64)
        # Process homogeneous-degree groups in vectorized batches (exact single k=6 group for k-NN!).
        for k_i in unique_degs:
            if k_i == 0:
                continue
            unit_ids = np.nonzero(degs == k_i)[0]
            # Extract dense weight matrix for this degree group: (g, k_i).
            w_rows = np.empty((unit_ids.size, k_i), dtype=np.float64)
            for pos, u in enumerate(unit_ids):
                w_rows[pos] = w.data[w.indptr[u] : w.indptr[u + 1]]
            uniform_row_w = np.allclose(w_rows, 1.0 / k_i, atol=0.0, rtol=0.0)

            # Reuse a single vectorized batch of neighbor value draws of shape (m_perms, k_i)
            # per chunk of units (conditional permutation holding i fixed via shift or draw from n-1).
            # For true per-unit conditional exclusion of self index i, sample from 0..n-2 and map >= i by +1.
            c_ge = np.zeros(unit_ids.size, dtype=np.int64)
            c_le = np.zeros(unit_ids.size, dtype=np.int64)
            obs_lag = lag[unit_ids]
            z_units = z[unit_ids]
            sign_pos = z_units > 0.0
            sign_neg = z_units < 0.0

            batch = 500
            if uniform_row_w:
                # For uniform weights 1/k_i, all units share the same null sum distribution up to excluding z_i;
                # map raw sample in [0, n-2] to z_{-i} via exact per-unit conditional draw to stay faithful.
                obs_sum = obs_lag * k_i
                for start in range(0, permutations, batch):
                    b_sz = min(permutations, start + batch) - start
                    raw_idx = _sample_without_replacement_batch(n - 1, int(k_i), b_sz, rng)
                    # Draw per-unit shifts? Use exact independent vectorized sampling for unit groups.
                    for pos, u in enumerate(unit_ids):
                        shifted = raw_idx + (raw_idx >= u)
                        sim_sum = z[shifted].sum(axis=1)
                        if sign_pos[pos]:
                            c_ge[pos] += int(np.sum(sim_sum >= obs_sum[pos]))
                            c_le[pos] += int(np.sum(sim_sum <= obs_sum[pos]))
                        elif sign_neg[pos]:
                            c_ge[pos] += int(np.sum(sim_sum <= obs_sum[pos]))
                            c_le[pos] += int(np.sum(sim_sum >= obs_sum[pos]))
                        else:
                            c_ge[pos] += b_sz
                            c_le[pos] += b_sz
            else:
                for start in range(0, permutations, batch):
                    b_sz = min(permutations, start + batch) - start
                    raw_idx = _sample_without_replacement_batch(n - 1, int(k_i), b_sz, rng)
                    for pos, u in enumerate(unit_ids):
                        shifted = raw_idx + (raw_idx >= u)
                        sim_lag = z[shifted] @ w_rows[pos]
                        if sign_pos[pos]:
                            c_ge[pos] += int(np.sum(sim_lag >= obs_lag[pos]))
                            c_le[pos] += int(np.sum(sim_lag <= obs_lag[pos]))
                        elif sign_neg[pos]:
                            c_ge[pos] += int(np.sum(sim_lag <= obs_lag[pos]))
                            c_le[pos] += int(np.sum(sim_lag >= obs_lag[pos]))
                        else:
                            c_ge[pos] += b_sz
                            c_le[pos] += b_sz

            p_one = (np.minimum(c_ge, c_le) + 1.0) / (permutations + 1.0)
            p_two[unit_ids] = np.minimum(1.0, 2.0 * p_one)

        raw_p = p_two
    else:
        p_two = None
        raw_p = p_anal

    sig = (degs := np.diff(w.indptr)) > 0
    sig = sig & (raw_p <= 0.05)
    out["quadrant_counts"] = {
        "HighHigh": int(np.sum(sig & (z > 0.0) & (lag > 0.0))),
        "LowLow": int(np.sum(sig & (z < 0.0) & (lag < 0.0))),
        "HighLow": int(np.sum(sig & (z > 0.0) & (lag < 0.0))),
        "LowHigh": int(np.sum(sig & (z < 0.0) & (lag > 0.0))),
        "NotSignificant": int(np.sum(~sig | (z == 0.0) | (lag == 0.0))),
    }

    if include_arrays:
        out["local_i"] = local_i.tolist()
        out["spatial_lag"] = lag.tolist()
        out["expected"] = expected.tolist()
        out["variance"] = variance.tolist()
        out["z_score"] = z_score.tolist()
        out["p_analytical"] = p_anal.tolist()
        if p_two is not None:
            out["p_permutation_two_sided"] = p_two.tolist()

    return out


def getis_ord_gi_star(
    y: np.ndarray,
    w: sparse.csr_matrix,
    permutations: int,
    rng: np.random.Generator,
    include_arrays: bool,
) -> Dict[str, Any]:
    """Ord & Getis (1995) standardized G_i* (BinarySelfInclude, conditional fix-self perm)."""
    n = y.shape[0]
    n_f = float(n)
    z = y - np.mean(y)
    s_pop = math.sqrt(float(np.dot(z, z)) / n_f)

    # Binary self-inclusive weights: w*_{ij} = 1 for j in N(i) union {i}.
    w_bin = w.copy()
    w_bin.data = np.ones_like(w_bin.data)
    degs = np.diff(w_bin.indptr)
    w_sum = degs.astype(np.float64) + 1.0
    s1_i = w_sum  # binary weights satisfy w^2 == w
    rad = (n_f * s1_i - w_sum * w_sum) / (n_f - 1.0)
    valid = rad > 0.0
    num = z + (w_bin @ z)
    denom = s_pop * np.sqrt(np.maximum(rad, 0.0))
    gi_star = np.divide(num, denom, out=np.zeros(n), where=valid)
    p_anal = np.where(valid, normal_two_sided_p(gi_star), 1.0)

    if permutations > 0:
        p_two = np.ones(n, dtype=np.float64)
        unique_degs = np.unique(degs)
        for k_i in unique_degs:
            unit_ids = np.nonzero((degs == k_i) & valid)[0]
            if unit_ids.size == 0:
                continue
            if k_i == 0:
                p_two[unit_ids] = 1.0
                continue
            c_ge = np.zeros(unit_ids.size, dtype=np.int64)
            c_le = np.zeros(unit_ids.size, dtype=np.int64)
            obs_nbr_sum = num[unit_ids] - z[unit_ids]
            batch = 500
            for start in range(0, permutations, batch):
                b_sz = min(permutations, start + batch) - start
                raw_idx = _sample_without_replacement_batch(n - 1, int(k_i), b_sz, rng)
                for pos, u in enumerate(unit_ids):
                    shifted = raw_idx + (raw_idx >= u)
                    sim_nbr_sum = z[shifted].sum(axis=1)
                    c_ge[pos] += int(np.sum(sim_nbr_sum >= obs_nbr_sum[pos]))
                    c_le[pos] += int(np.sum(sim_nbr_sum <= obs_nbr_sum[pos]))
            p_one = (np.minimum(c_ge, c_le) + 1.0) / (permutations + 1.0)
            p_two[unit_ids] = np.minimum(1.0, 2.0 * p_one)
        raw_p = p_two
    else:
        p_two = None
        raw_p = p_anal

    is_sig = raw_p <= 0.05
    out: Dict[str, Any] = {
        "star": True,
        "hotspots": int(np.sum(is_sig & (gi_star > 0.0))),
        "coldspots": int(np.sum(is_sig & (gi_star < 0.0))),
        "min_z": float(np.min(gi_star)),
        "max_z": float(np.max(gi_star)),
    }
    if include_arrays:
        out["statistics"] = gi_star.tolist()
        out["p_analytical"] = p_anal.tolist()
        if p_two is not None:
            out["p_permutation_two_sided"] = p_two.tolist()
        out["is_significant"] = is_sig.tolist()
    return out


def fit_ols(y: np.ndarray, x: np.ndarray, x_names: List[str]) -> Dict[str, Any]:
    n, k = x.shape
    n_f, k_f = float(n), float(k)
    q, r = scipy_qr(x, mode="economic")
    betas = solve_triangular(r, q.T @ y, lower=False)
    fitted = x @ betas
    resid = y - fitted
    sse = float(np.dot(resid, resid))
    sigma2_ml = sse / n_f
    sigma2_dof = sse / (n_f - k_f)
    log_lik = -0.5 * n_f * (math.log(2.0 * math.pi) + 1.0 + math.log(sigma2_ml))

    y_c = y - np.mean(y)
    tss = float(np.dot(y_c, y_c))
    r2 = 1.0 - sse / tss
    adj_r2 = 1.0 - (sse / (n_f - k_f)) / (tss / (n_f - 1.0))

    p_eff = k_f + 1.0
    aic = -2.0 * log_lik + 2.0 * p_eff
    bic = -2.0 * log_lik + p_eff * math.log(n_f)

    r_inv = solve_triangular(r, np.eye(k), lower=False)
    xtx_inv = r_inv @ r_inv.T
    se = np.sqrt(np.maximum(sigma2_dof * np.diag(xtx_inv), 0.0))

    meat = x.T @ ((resid * resid)[:, None] * x)
    hc1_cov = (n_f / (n_f - k_f)) * (xtx_inv @ meat @ xtx_inv)
    hc1_se = np.sqrt(np.maximum(np.diag(hc1_cov), 0.0))

    t_stats = betas / se
    p_vals = stats.t.sf(np.abs(t_stats), df=n - k) * 2.0

    coeffs = [
        {
            "name": name,
            "estimate": float(betas[j]),
            "std_error": float(se[j]),
            "hc1_std_error": float(hc1_se[j]),
            "t_stat": float(t_stats[j]),
            "p_value": float(p_vals[j]),
        }
        for j, name in enumerate(x_names)
    ]
    return {
        "coefficients": coeffs,
        "sse": sse,
        "sigma2_ml": sigma2_ml,
        "sigma2_dof": sigma2_dof,
        "log_lik": log_lik,
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "aic": float(aic),
        "bic": float(bic),
    }


def moran_i_ols_residuals(
    y: np.ndarray, x: np.ndarray, w: sparse.csr_matrix, summary: Dict[str, Any]
) -> Dict[str, Any]:
    n, k = x.shape
    n_f = float(n)
    s0, s1 = summary["s0"], summary["s1"]
    q, _ = scipy_qr(x, mode="economic")
    e = y - q @ (q.T @ y)
    sse = float(np.dot(e, e))
    we = w @ e
    stat = float((n_f / s0) * (np.dot(e, we) / sse))

    b = 0.5 * (w @ q + w.T @ q)
    c_mat = q.T @ b
    tau1 = float(-np.trace(c_mat))
    norm_b_sq = float(np.sum(b * b))
    norm_c_sq = float(np.sum(c_mat * c_mat))
    tau2 = 0.5 * s1 - 2.0 * norm_b_sq + norm_c_sq

    d_f = float(n - k)
    scale = n_f / s0
    exp_i = scale * (tau1 / d_f)
    var_i = (scale * scale) * (2.0 * (d_f * tau2 - tau1 * tau1)) / (d_f * d_f * (d_f + 2.0))
    z = (stat - exp_i) / math.sqrt(var_i)
    return {
        "statistic": stat,
        "expected": float(exp_i),
        "variance": float(var_i),
        "z_score": float(z),
        "p_value": float(normal_two_sided_p(z)),
    }


def anselin_lm_diagnostics(
    y: np.ndarray, x: np.ndarray, w: sparse.csr_matrix, summary: Dict[str, Any]
) -> Dict[str, Any]:
    n = y.shape[0]
    q, _ = scipy_qr(x, mode="economic")
    y_hat = q @ (q.T @ y)
    e = y - y_hat
    sigma2 = float(np.dot(e, e)) / float(n)
    t_trace = summary["s1"]

    wy = w @ y
    we = w @ e
    wy_hat = w @ y_hat
    m_wy_hat = wy_hat - q @ (q.T @ wy_hat)
    d_denom = float(np.dot(m_wy_hat, m_wy_hat)) / sigma2 + t_trace
    d_y = float(np.dot(e, wy)) / sigma2
    d_e = float(np.dot(e, we)) / sigma2

    lm_err = (d_e * d_e) / t_trace
    lm_lag = (d_y * d_y) / d_denom
    ratio = t_trace / d_denom
    rlm_err = ((d_e - ratio * d_y) ** 2) / (t_trace * (1.0 - ratio))
    rlm_lag = ((d_y - d_e) ** 2) / (d_denom - t_trace)
    lm_sarma = rlm_lag + lm_err

    def _mk(name: str, val: float, df: int) -> Dict[str, Any]:
        return {
            "name": name,
            "statistic": float(val),
            "df": df,
            "p_value": float(stats.chi2.sf(val, df=df)),
        }

    return {
        "lm_error": _mk("LM_error", lm_err, 1),
        "lm_lag": _mk("LM_lag", lm_lag, 1),
        "rlm_error": _mk("RLM_error", rlm_err, 1),
        "rlm_lag": _mk("RLM_lag", rlm_lag, 1),
        "lm_sarma": _mk("LM_sarma", lm_sarma, 2),
    }


def _logdet_splu(eye_csc: sparse.csc_matrix, w_csc: sparse.csc_matrix, psi: float) -> float:
    mat = eye_csc - psi * w_csc
    lu = splu(mat, permc_spec="MMD_AT_PLUS_A")
    diag = lu.U.diagonal()
    if np.any(diag == 0.0):
        raise np.linalg.LinAlgError("Singular spatial matrix")
    # Track exact determinant sign using row/col permutation parity.
    perm_r = lu.perm_r
    perm_c = lu.perm_c

    def _perm_sign(p: np.ndarray) -> int:
        visited = np.zeros(p.shape[0], dtype=bool)
        swaps = 0
        for i in range(p.shape[0]):
            if not visited[i]:
                cyc = 0
                j = i
                while not visited[j]:
                    visited[j] = True
                    j = int(p[j])
                    cyc += 1
                swaps += cyc - 1
        return -1 if (swaps % 2 == 1) else 1

    sgn = _perm_sign(perm_r) * _perm_sign(perm_c) * int(np.prod(np.sign(diag)))
    if sgn <= 0:
        raise ValueError(f"Non-positive determinant at psi={psi}")
    return float(np.sum(np.log(np.abs(diag))))


def _eval_logdet(
    psi: float,
    eye_csc: sparse.csc_matrix,
    w_csc: sparse.csc_matrix,
    real_eigs: Optional[np.ndarray],
) -> float:
    if real_eigs is not None:
        factors = 1.0 - psi * real_eigs
        if np.any(factors <= 0.0):
            raise ValueError(f"Non-positive factor at psi={psi}")
        return float(np.sum(np.log(factors)))
    return _logdet_splu(eye_csc, w_csc, psi)


def _compute_g_traces(
    w: sparse.csr_matrix,
    eye_csc: sparse.csc_matrix,
    w_csc: sparse.csc_matrix,
    psi: float,
    is_symmetric: bool,
    real_eigs: Optional[np.ndarray],
) -> Tuple[Any, float, float, float]:
    """Return (lu_at_psi, tr(G), tr(G^2), tr(G^T G)) exactly for G = W (I - psi W)^{-1}."""
    n = w.shape[0]
    lu = splu(eye_csc - psi * w_csc, permc_spec="MMD_AT_PLUS_A")
    if is_symmetric and real_eigs is not None:
        ratio = real_eigs / (1.0 - psi * real_eigs)
        tr_g = float(np.sum(ratio))
        tr_g2 = float(np.sum(ratio * ratio))
        return lu, tr_g, tr_g2, tr_g2

    # Compute exact G = W A^{-1} column-blocks in vectorized SciPy without exceeding ~12 MB scratch
    # for tr(G^T G) & tr(G); for tr(G^2) use row-blocks of G^T via lu.solve(trans='T').
    if n <= 1000:
        a_inv = lu.solve(np.eye(n, dtype=np.float64))
        g_mat = w @ a_inv
        tr_g = float(np.trace(g_mat))
        tr_gtg = float(np.sum(g_mat * g_mat))
        tr_g2 = float(np.sum(g_mat * g_mat.T))
        return lu, tr_g, tr_g2, tr_gtg

    # Block-wise exact evaluation for n = 3,108: G_cols = W A^{-1}[:, cols], R_cols = A^{-T} W^T[:, cols].
    wt_csc = w.T.tocsc()
    block = 256
    tr_g = 0.0
    tr_gtg = 0.0
    tr_g2 = 0.0
    for start in range(0, n, block):
        end = min(n, start + block)
        b_sz = end - start
        rhs_e = np.zeros((n, b_sz), dtype=np.float64)
        idx_local = np.arange(b_sz)
        idx_global = np.arange(start, end)
        rhs_e[idx_global, idx_local] = 1.0
        z_blk = lu.solve(rhs_e)
        g_blk = w @ z_blk
        # Row-block of G as columns of G^T: A^{-T} (row_j(W)^T) = A^{-T} (W^T e_j)
        wt_blk = wt_csc[:, start:end].toarray()
        r_blk = lu.solve(wt_blk, trans="T")
        tr_g += float(np.sum(g_blk[idx_global, idx_local]))
        tr_gtg += float(np.sum(g_blk * g_blk))
        tr_g2 += float(np.sum(g_blk * r_blk))
    return lu, tr_g, tr_g2, tr_gtg


def _coarse_bracket_minimize(
    fn, lo: float, hi: float, grid_pts: int = 25, tol: float = 1e-11
) -> Tuple[float, float, int, int]:
    xs = np.linspace(lo, hi, grid_pts)
    vals = [fn(float(x)) for x in xs]
    best_i = int(np.argmin(vals))
    sub_lo = float(xs[max(0, best_i - 1)])
    sub_hi = float(xs[min(grid_pts - 1, best_i + 1)])
    res = optimize.minimize_scalar(
        fn, bounds=(sub_lo, sub_hi), method="bounded", options={"xatol": tol, "maxiter": 200}
    )
    x_min = float(res.x)
    f_min = float(res.fun)
    if vals[best_i] < f_min:
        x_min = float(xs[best_i])
        f_min = float(vals[best_i])
    return x_min, f_min, int(res.nit), int(res.nfev + grid_pts)


def _nagelkerke_r2(y: np.ndarray, log_lik: float) -> float:
    n_f = float(y.shape[0])
    z = y - np.mean(y)
    s2_null = float(np.dot(z, z)) / n_f
    ll_null = -0.5 * n_f * (math.log(2.0 * math.pi) + 1.0 + math.log(s2_null))
    return float(1.0 - math.exp(-(2.0 / n_f) * (log_lik - ll_null)))


def _corr_sq(y: np.ndarray, y_hat: np.ndarray) -> float:
    c = float(np.corrcoef(y, y_hat)[0, 1])
    return c * c


def _select_durbin_cols(x: np.ndarray) -> List[int]:
    cols = []
    for j in range(x.shape[1]):
        col = x[:, j]
        lo, hi = float(col.min()), float(col.max())
        scale = 1.0 + max(abs(lo), abs(hi))
        if (hi - lo) > 1e-12 * scale:
            cols.append(j)
    return cols


def _build_coeffs(
    names: List[str], est: np.ndarray, cov: np.ndarray, offset: int
) -> List[Dict[str, Any]]:
    out = []
    for j, name in enumerate(names):
        se = math.sqrt(max(float(cov[offset + j, offset + j]), 0.0))
        z = float(est[j]) / se if se > 0.0 else 0.0
        p = float(normal_two_sided_p(z))
        out.append(
            {
                "name": name,
                "estimate": float(est[j]),
                "std_error": se,
                "z_stat": z,
                "p_value": p,
            }
        )
    return out


def _test_dict(name: str, stat: float, df: int) -> Dict[str, Any]:
    s = max(0.0, float(stat))
    return {"name": name, "statistic": s, "df": df, "p_value": float(stats.chi2.sf(s, df=df))}


def fit_sar_or_sdm(
    kind: str,
    y: np.ndarray,
    x: np.ndarray,
    w: sparse.csr_matrix,
    x_names: List[str],
    summary: Dict[str, Any],
    eye_csc: sparse.csc_matrix,
    w_csc: sparse.csc_matrix,
    lo: float,
    hi: float,
    real_eigs: Optional[np.ndarray],
) -> Tuple[Dict[str, Any], np.ndarray, List[int], Optional[int]]:
    n, k_x = x.shape
    n_f = float(n)
    durbin_cols = _select_durbin_cols(x) if kind == "SDM" else []
    k_wx = len(durbin_cols)
    p_reg = k_x + k_wx

    if k_wx > 0:
        wx_sub = w @ x[:, durbin_cols]
        z_mat = np.hstack([x, wx_sub])
        theta_names = [f"W_{x_names[c]}" for c in durbin_cols]
    else:
        z_mat = x
        theta_names = []

    ols_z = fit_ols(y, z_mat, x_names + theta_names)
    q_z, r_z = scipy_qr(z_mat, mode="economic")
    wy = w @ y

    beta0 = solve_triangular(r_z, q_z.T @ y, lower=False)
    e0 = y - z_mat @ beta0
    beta_l = solve_triangular(r_z, q_z.T @ wy, lower=False)
    e_l = wy - z_mat @ beta_l

    e00 = float(np.dot(e0, e0))
    e0l = float(np.dot(e0, e_l))
    ell = float(np.dot(e_l, e_l))

    const_term = 0.5 * n_f * (math.log(2.0 * math.pi) + 1.0)
    inv_e00 = 1.0 / e00
    ld_evals = 0

    def neg_prof(rho: float) -> float:
        nonlocal ld_evals
        ld = _eval_logdet(rho, eye_csc, w_csc, real_eigs)
        ld_evals += 1
        sse = e00 - 2.0 * rho * e0l + rho * rho * ell
        if sse < 1e-8 * e00 or sse <= 0.0:
            diff = e0 - rho * e_l
            sse = float(np.dot(diff, diff))
        # Center objective at rho = 0 (dropping const_term) to preserve mantissa precision near the minimum.
        return 0.5 * n_f * math.log(sse * inv_e00) - ld

    rho_hat, _, iters, _ = _coarse_bracket_minimize(neg_prof, lo, hi, grid_pts=25, tol=1e-11)

    gamma_hat = beta0 - rho_hat * beta_l
    z_gamma = z_mat @ gamma_hat
    resid = y - rho_hat * wy - z_gamma
    sse = float(np.dot(resid, resid))
    sigma2_ml = sse / n_f
    sigma2_dof = sse / float(n - p_reg)

    ld_final = _eval_logdet(rho_hat, eye_csc, w_csc, real_eigs)
    ld_evals += 1
    log_lik = -const_term - 0.5 * n_f * math.log(sigma2_ml) + ld_final

    lu, tr_g, tr_g2, tr_gtg = _compute_g_traces(
        w, eye_csc, w_csc, rho_hat, summary["is_symmetric"], real_eigs
    )
    fitted = lu.solve(z_gamma)
    y_full = rho_hat * wy + z_gamma
    mu_l = w @ fitted

    inv_s2 = 1.0 / sigma2_ml
    dim = p_reg + 2
    info = np.zeros((dim, dim), dtype=np.float64)
    info[:p_reg, :p_reg] = inv_s2 * (z_mat.T @ z_mat)
    cross = inv_s2 * (z_mat.T @ mu_l)
    info[:p_reg, p_reg] = cross
    info[p_reg, :p_reg] = cross
    info[p_reg, p_reg] = tr_g2 + tr_gtg + inv_s2 * float(np.dot(mu_l, mu_l))
    info[p_reg, p_reg + 1] = inv_s2 * tr_g
    info[p_reg + 1, p_reg] = inv_s2 * tr_g
    info[p_reg + 1, p_reg + 1] = n_f / (2.0 * sigma2_ml * sigma2_ml)
    cov = np.linalg.inv(info)

    betas = _build_coeffs(x_names, gamma_hat[:k_x], cov, 0)
    thetas = _build_coeffs(theta_names, gamma_hat[k_x:], cov, k_x) if k_wx > 0 else []
    rho_se = math.sqrt(float(cov[p_reg, p_reg]))
    rho_z = rho_hat / rho_se
    rho_p = float(normal_two_sided_p(rho_z))

    p_eff = float(p_reg + 2)
    aic = -2.0 * log_lik + 2.0 * p_eff
    bic = -2.0 * log_lik + p_eff * math.log(n_f)

    intercept_col: Optional[int] = None
    for j in range(k_x):
        col = x[:, j]
        if (col.max() - col.min()) <= 1e-12 * (1.0 + max(abs(col.min()), abs(col.max()))):
            intercept_col = j
            break

    res = {
        "kind": kind,
        "n": int(n),
        "k_x": int(k_x),
        "k_wx": int(k_wx),
        "spatial_param_name": "rho",
        "spatial_param": float(rho_hat),
        "spatial_param_se": float(rho_se),
        "spatial_param_z": float(rho_z),
        "spatial_param_p": float(rho_p),
        "betas": betas,
        "thetas": thetas,
        "sigma2_ml": float(sigma2_ml),
        "sigma2_dof": float(sigma2_dof),
        "log_lik": float(log_lik),
        "log_lik_ols": float(ols_z["log_lik"]),
        "aic": float(aic),
        "bic": float(bic),
        "lr_vs_ols": _test_dict("LR_vs_OLS", 2.0 * (log_lik - ols_z["log_lik"]), 1),
        "wald_spatial": _test_dict("Wald_rho", rho_z * rho_z, 1),
        "pseudo_r2_nagelkerke": _nagelkerke_r2(y, log_lik),
        "pseudo_r2_corr": _corr_sq(y, fitted),
        "pseudo_r2_full": _corr_sq(y, y_full),
        "iterations": int(iters),
        "logdet_evals": int(ld_evals),
    }
    return res, cov, durbin_cols, intercept_col


def fit_sem(
    y: np.ndarray,
    x: np.ndarray,
    w: sparse.csr_matrix,
    x_names: List[str],
    summary: Dict[str, Any],
    eye_csc: sparse.csc_matrix,
    w_csc: sparse.csc_matrix,
    lo: float,
    hi: float,
    real_eigs: Optional[np.ndarray],
) -> Dict[str, Any]:
    n, k = x.shape
    n_f = float(n)
    ols = fit_ols(y, x, x_names)
    wy = w @ y
    wx = w @ x
    const_term = 0.5 * n_f * (math.log(2.0 * math.pi) + 1.0)
    inv_ols_sse = 1.0 / ols["sse"]
    ld_evals = 0

    def _sse_sem(lam: float) -> Tuple[float, np.ndarray, np.ndarray]:
        ys = y - lam * wy
        xs = x - lam * wx
        q_s, r_s = scipy_qr(xs, mode="economic")
        beta = solve_triangular(r_s, q_s.T @ ys, lower=False)
        e = ys - xs @ beta
        return float(np.dot(e, e)), beta, xs

    def neg_prof(lam: float) -> float:
        nonlocal ld_evals
        ld = _eval_logdet(lam, eye_csc, w_csc, real_eigs)
        ld_evals += 1
        sse, _, _ = _sse_sem(lam)
        return 0.5 * n_f * math.log(sse * inv_ols_sse) - ld

    lam_hat, _, iters, _ = _coarse_bracket_minimize(neg_prof, lo, hi, grid_pts=25, tol=1e-11)

    sse, beta_hat, x_star = _sse_sem(lam_hat)
    sigma2_ml = sse / n_f
    sigma2_dof = sse / float(n - k)

    ld_final = _eval_logdet(lam_hat, eye_csc, w_csc, real_eigs)
    ld_evals += 1
    log_lik = -const_term - 0.5 * n_f * math.log(sigma2_ml) + ld_final

    _, tr_h, tr_h2, tr_hth = _compute_g_traces(
        w, eye_csc, w_csc, lam_hat, summary["is_symmetric"], real_eigs
    )
    t_sum = tr_h2 + tr_hth
    denom = t_sum - (2.0 / n_f) * tr_h * tr_h

    _, r_star = scipy_qr(x_star, mode="economic")
    r_inv = solve_triangular(r_star, np.eye(k), lower=False)
    xtx_inv = r_inv @ r_inv.T

    cov = np.zeros((k + 2, k + 2), dtype=np.float64)
    cov[:k, :k] = sigma2_ml * xtx_inv
    cov[k, k] = 1.0 / denom
    cov[k + 1, k + 1] = (2.0 * sigma2_ml * sigma2_ml / n_f) * (t_sum / denom)
    c_ls = -(2.0 * sigma2_ml * tr_h) / (n_f * denom)
    cov[k, k + 1] = c_ls
    cov[k + 1, k] = c_ls

    betas = _build_coeffs(x_names, beta_hat, cov, 0)
    lam_se = math.sqrt(float(cov[k, k]))
    lam_z = lam_hat / lam_se
    lam_p = float(normal_two_sided_p(lam_z))

    fitted = x @ beta_hat
    p_eff = float(k + 2)
    aic = -2.0 * log_lik + 2.0 * p_eff
    bic = -2.0 * log_lik + p_eff * math.log(n_f)

    return {
        "kind": "SEM",
        "n": int(n),
        "k_x": int(k),
        "k_wx": 0,
        "spatial_param_name": "lambda",
        "spatial_param": float(lam_hat),
        "spatial_param_se": float(lam_se),
        "spatial_param_z": float(lam_z),
        "spatial_param_p": float(lam_p),
        "betas": betas,
        "thetas": [],
        "sigma2_ml": float(sigma2_ml),
        "sigma2_dof": float(sigma2_dof),
        "log_lik": float(log_lik),
        "log_lik_ols": float(ols["log_lik"]),
        "aic": float(aic),
        "bic": float(bic),
        "lr_vs_ols": _test_dict("LR_vs_OLS", 2.0 * (log_lik - ols["log_lik"]), 1),
        "wald_spatial": _test_dict("Wald_lambda", lam_z * lam_z, 1),
        "pseudo_r2_nagelkerke": _nagelkerke_r2(y, log_lik),
        "pseudo_r2_corr": _corr_sq(y, fitted),
        "iterations": int(iters),
        "logdet_evals": int(ld_evals),
    }


def _precompute_power_traces(
    w: sparse.csr_matrix, order: int, probes: int, rng: np.random.Generator
) -> np.ndarray:
    n = w.shape[0]
    n_f = float(n)
    traces = np.zeros(order + 1, dtype=np.float64)
    traces[0] = 1.0
    if order >= 1:
        traces[1] = 0.0
    if order >= 2:
        traces[2] = float(w.multiply(w.T).sum()) / n_f
    if order >= 3:
        v0 = rng.choice([-1.0, 1.0], size=(n, probes))
        cur = v0.copy()
        cur = w @ cur  # m = 1
        cur = w @ cur  # m = 2
        for m in range(3, order + 1):
            cur = w @ cur
            traces[m] = float(np.sum(v0 * cur)) / (n_f * float(probes))
    return traces


def compute_impacts(
    fit: Dict[str, Any],
    cov: np.ndarray,
    durbin_cols: List[int],
    intercept_col: Optional[int],
    w: sparse.csr_matrix,
    eye_csc: sparse.csc_matrix,
    w_csc: sparse.csc_matrix,
    real_eigs: Optional[np.ndarray],
    complex_eigs: Optional[np.ndarray],
    lo: float,
    hi: float,
    draws: int,
    rng: np.random.Generator,
    use_exact: bool,
) -> Dict[str, Any]:
    """Compute LeSage & Pace (2009) direct/indirect/total impacts and MC summaries."""
    n = w.shape[0]
    n_f = float(n)
    k_x = fit["k_x"]
    k_wx = fit["k_wx"]
    p_reg = k_x + k_wx

    beta_hat = np.array([b["estimate"] for b in fit["betas"]], dtype=np.float64)
    theta_hat = np.array([t["estimate"] for t in fit["thetas"]], dtype=np.float64)
    rho_hat = float(fit["spatial_param"])

    psi_hat = np.concatenate([beta_hat, theta_hat, [rho_hat]])
    sigma_psi = cov[: p_reg + 1, : p_reg + 1]
    chol = np.linalg.cholesky(sigma_psi)

    # Trace evaluation helpers.
    if use_exact and real_eigs is not None:
        def eval_t0_t1(rhos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            inv = 1.0 / (1.0 - rhos[:, None] * real_eigs[None, :])
            t0 = inv.sum(axis=1) / n_f
            t1 = (inv * real_eigs[None, :]).sum(axis=1) / n_f
            return t0, t1
    elif use_exact and complex_eigs is not None:
        re = complex_eigs.real[None, :]
        im = complex_eigs.imag[None, :]
        mod2 = re * re + im * im

        def eval_t0_t1(rhos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            r = rhos[:, None]
            om_ra = 1.0 - r * re
            rb = r * im
            den = om_ra * om_ra + rb * rb
            t0 = (om_ra / den).sum(axis=1) / n_f
            t1 = ((re - r * mod2) / den).sum(axis=1) / n_f
            return t0, t1
    else:
        order = 100
        traces = _precompute_power_traces(w, order=order, probes=200, rng=rng)
        exps = np.arange(order + 1, dtype=np.float64)

        def eval_t0_t1(rhos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            powers = rhos[:, None] ** exps[None, :]
            t0 = powers @ traces
            t1 = powers[:, :-1] @ traces[1:]
            return t0, t1

    # Exact point t0, t1 for exact mode.
    if use_exact:
        t0_pt_arr, t1_pt_arr = eval_t0_t1(np.array([rho_hat]))
        t0_pt, t1_pt = float(t0_pt_arr[0]), float(t1_pt_arr[0])
    else:
        # Power-series point evaluation matches default Rust scale mode.
        t0_pt_arr, t1_pt_arr = eval_t0_t1(np.array([rho_hat]))
        t0_pt, t1_pt = float(t0_pt_arr[0]), float(t1_pt_arr[0])

    u_pt = 1.0 / (1.0 - rho_hat)

    # Draw stationary MC samples.
    accepted = []
    rejected = 0
    while len(accepted) < draws:
        need = draws - len(accepted)
        cand_n = max(need, int(need * 1.1) + 16)
        z = rng.standard_normal((cand_n, p_reg + 1))
        samples = psi_hat[None, :] + z @ chol.T
        ok = (samples[:, p_reg] > lo) & (samples[:, p_reg] < hi)
        good = samples[ok]
        rejected += int(np.sum(~ok))
        if good.shape[0] > 0:
            accepted.append(good[:need])
        if rejected > max(draws * 2, 100):
            raise RuntimeError("Exceeded stationarity rejection limit in impacts MC")
    draws_mat = np.vstack(accepted)[:draws]
    rhos_mc = draws_mat[:, p_reg]
    t0_mc, t1_mc = eval_t0_t1(rhos_mc)
    u_mc = 1.0 / (1.0 - rhos_mc)

    theta_pos_map = {col: pos for pos, col in enumerate(durbin_cols)}

    def _stats(pt: float, arr: np.ndarray) -> Dict[str, Any]:
        mc_mean = float(np.mean(arr))
        mc_se = float(np.std(arr, ddof=1))
        z_stat = pt / mc_se if mc_se > 0.0 else 0.0
        p_norm = float(normal_two_sided_p(z_stat))
        p_emp = float(min(1.0, 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0))))
        ci_lo, ci_hi = np.quantile(arr, [0.025, 0.975])
        return {
            "point": float(pt),
            "mc_mean": mc_mean,
            "mc_std_error": mc_se,
            "z_stat": float(z_stat),
            "p_value_normal": p_norm,
            "p_value_empirical": p_emp,
            "ci_lower": float(ci_lo),
            "ci_upper": float(ci_hi),
        }

    variables = []
    for col_idx in range(k_x):
        if intercept_col is not None and col_idx == intercept_col:
            continue
        b_pt = float(beta_hat[col_idx])
        b_mc = draws_mat[:, col_idx]
        if col_idx in theta_pos_map:
            t_pos = k_x + theta_pos_map[col_idx]
            th_pt = float(theta_hat[theta_pos_map[col_idx]])
            th_mc = draws_mat[:, t_pos]
        else:
            th_pt = 0.0
            th_mc = 0.0

        dir_pt = b_pt * t0_pt + th_pt * t1_pt
        tot_pt = (b_pt + th_pt) * u_pt
        ind_pt = tot_pt - dir_pt

        dir_mc = b_mc * t0_mc + th_mc * t1_mc
        tot_mc = (b_mc + th_mc) * u_mc
        ind_mc = tot_mc - dir_mc

        variables.append(
            {
                "name": fit["betas"][col_idx]["name"],
                "col_index": int(col_idx),
                "direct": _stats(dir_pt, dir_mc),
                "indirect": _stats(ind_pt, ind_mc),
                "total": _stats(tot_pt, tot_mc),
            }
        )

    return {
        "model_kind": fit["kind"],
        "draws_accepted": int(draws),
        "draws_rejected": int(rejected),
        "conf_level": 0.95,
        "variables": variables,
    }


def load_wide_dataset(
    csv_path: Path,
    y_col: Optional[str] = None,
    x_cols: Optional[List[str]] = None,
    coord_cols: Optional[Tuple[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], str, np.ndarray, np.ndarray, str]:
    df = pd.read_csv(csv_path)
    cols_lower = {c.lower(): c for c in df.columns}
    if coord_cols is not None:
        c0_name, c1_name = coord_cols
        metric = "haversine" if ("lat" in c0_name.lower() or "lon" in c1_name.lower()) else "euclidean"
    elif "lat" in cols_lower and "lon" in cols_lower:
        c0_name, c1_name = cols_lower["lat"], cols_lower["lon"]
        metric = "haversine"
    elif "coord_x" in cols_lower and "coord_y" in cols_lower:
        c0_name, c1_name = cols_lower["coord_x"], cols_lower["coord_y"]
        metric = "euclidean"
    else:
        raise ValueError(f"Could not detect coordinate columns in {csv_path}")

    id_skip = {
        "id",
        "unit_id",
        "obs",
        "obs_id",
        "index",
        "fips",
        "county_fips",
        "tract_fips",
        "state_fips",
        "geoid",
        "name",
        "county",
        "county_name",
        "state",
        "state_abbr",
        "state_desc",
        "year",
        "period",
        "acs_period",
    }
    if y_col is None:
        for cand in ["y", "target", "dep", "outcome", "dependent", "pov150", "le_birth_yr"]:
            if cand in cols_lower:
                y_col = cols_lower[cand]
                break
    if y_col is None:
        raise ValueError(f"Could not detect y column in {csv_path}")

    if x_cols is None:
        x_cols = [
            c
            for c in df.columns
            if c not in (y_col, c0_name, c1_name) and c.lower() not in id_skip
        ]

    y = df[y_col].to_numpy(dtype=np.float64)
    x_raw = df[x_cols].to_numpy(dtype=np.float64)
    x = np.column_stack([np.ones(y.shape[0], dtype=np.float64), x_raw])
    x_names = ["intercept"] + list(x_cols)
    c0 = df[c0_name].to_numpy(dtype=np.float64)
    c1 = df[c1_name].to_numpy(dtype=np.float64)
    return y, x, x_names, y_col, c0, c1, metric


def run_suite(
    y: np.ndarray,
    x: np.ndarray,
    x_names: List[str],
    y_name: str,
    c0: np.ndarray,
    c1: np.ndarray,
    metric: str,
    k: int,
    grid_shape: Optional[Tuple[int, int]],
    contiguity: str,
    permutations: int,
    impacts_draws: int,
    seed: int,
    include_local_arrays: bool,
    run_full_parity: bool,
    use_exact_impacts: bool,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_total = time.perf_counter()

    t = time.perf_counter()
    if grid_shape is not None:
        w = build_grid_contiguity(grid_shape[0], grid_shape[1], contiguity=contiguity)
        w_source = f"grid:{grid_shape[0]}x{grid_shape[1]}:{contiguity}"
        is_grid = True
    else:
        w = build_knn_weights(c0, c1, k=k, metric=metric)
        w_source = f"knn:k={k}:{metric}"
        is_grid = False
    summary = weight_invariants(w)
    summary["source"] = w_source
    weights_ms = (time.perf_counter() - t) * 1000.0

    n = y.shape[0]
    eye_csc = sparse.eye(n, format="csc", dtype=np.float64)
    w_csc = w.tocsc()
    om_min, om_max, real_eigs, complex_eigs = compute_spectral_bounds(w, is_grid_contiguity=is_grid)
    margin = 1e-5
    lo = (1.0 / om_min) + margin
    hi = (1.0 / om_max) - margin

    t = time.perf_counter()
    mi = moran_i(y, w, summary, permutations=permutations, rng=rng)
    moran_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    gc = geary_c(y, w, summary, permutations=permutations, rng=rng)
    geary_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    lisa = local_moran(
        y, w, summary, permutations=permutations, rng=rng, include_arrays=include_local_arrays
    )
    lisa_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    gi_star = getis_ord_gi_star(
        y, w, permutations=permutations, rng=rng, include_arrays=include_local_arrays
    )
    getis_ord_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    ols = fit_ols(y, x, x_names)
    ols_moran = moran_i_ols_residuals(y, x, w, summary)
    lm = anselin_lm_diagnostics(y, x, w, summary)
    anselin_lm_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    sar, sar_cov, sar_dcols, sar_icol = fit_sar_or_sdm(
        "SAR", y, x, w, x_names, summary, eye_csc, w_csc, lo, hi, real_eigs
    )
    sar_mle_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    sem = fit_sem(y, x, w, x_names, summary, eye_csc, w_csc, lo, hi, real_eigs)
    sem_mle_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    sdm, sdm_cov, sdm_dcols, sdm_icol = fit_sar_or_sdm(
        "SDM", y, x, w, x_names, summary, eye_csc, w_csc, lo, hi, real_eigs
    )
    sdm_mle_ms = (time.perf_counter() - t) * 1000.0

    # Nested tests.
    k_wx = sdm["k_wx"]
    theta_est = np.array([t_item["estimate"] for t_item in sdm["thetas"]], dtype=np.float64)
    theta_cov = sdm_cov[sdm["k_x"] : sdm["k_x"] + k_wx, sdm["k_x"] : sdm["k_x"] + k_wx]
    wald_d = float(theta_est @ np.linalg.solve(theta_cov, theta_est))
    nested = {
        "lr_sdm_vs_sar": _test_dict("LR_SDM_vs_SAR", 2.0 * (sdm["log_lik"] - sar["log_lik"]), k_wx),
        "lr_common_factor": _test_dict(
            "LR_common_factor", 2.0 * (sdm["log_lik"] - sem["log_lik"]), k_wx
        ),
        "wald_durbin": _test_dict("Wald_durbin", wald_d, k_wx),
    }

    t = time.perf_counter()
    imp_sar = (
        compute_impacts(
            sar,
            sar_cov,
            sar_dcols,
            sar_icol,
            w,
            eye_csc,
            w_csc,
            real_eigs,
            complex_eigs,
            lo,
            hi,
            impacts_draws,
            rng,
            use_exact=use_exact_impacts,
        )
        if run_full_parity
        else None
    )
    imp_sdm = compute_impacts(
        sdm,
        sdm_cov,
        sdm_dcols,
        sdm_icol,
        w,
        eye_csc,
        w_csc,
        real_eigs,
        complex_eigs,
        lo,
        hi,
        impacts_draws,
        rng,
        use_exact=use_exact_impacts,
    )
    impacts_ms = (time.perf_counter() - t) * 1000.0
    total_ms = (time.perf_counter() - t_total) * 1000.0

    out: Dict[str, Any] = {
        "n": int(n),
        "k_x": int(x.shape[1]),
        "y_column": y_name,
        "weights_summary": summary,
        "spectral_bounds": {
            "omega_min": float(om_min),
            "omega_max": float(om_max),
            "rho_min": float(1.0 / om_min),
            "rho_max": float(1.0 / om_max),
            "is_exact": bool(real_eigs is not None or complex_eigs is not None),
        },
        "moran_i": mi,
        "geary_c": gc,
        "lisa": lisa,
        "getis_ord_gi_star": gi_star,
        "ols": ols,
        "ols_residual_moran": ols_moran,
        "anselin_lm": lm,
        "sar": sar,
        "sem": sem,
        "sdm": sdm,
        "nested_tests": nested,
        "impacts_sdm": imp_sdm,
        "timings_ms": {
            "weights_ms": weights_ms,
            "moran_ms": moran_ms,
            "geary_ms": geary_ms,
            "lisa_ms": lisa_ms,
            "getis_ord_ms": getis_ord_ms,
            "anselin_lm_ms": anselin_lm_ms,
            "sar_mle_ms": sar_mle_ms,
            "sem_mle_ms": sem_mle_ms,
            "sdm_mle_ms": sdm_mle_ms,
            "impacts_ms": impacts_ms,
            "total_ms": total_ms,
        },
    }
    if imp_sar is not None:
        out["impacts_sar"] = imp_sar
    return out


def benchmark_scale(
    csv_path: Path, k: int, permutations: int, impacts_draws: int, runs: int, seed: int
) -> Dict[str, Any]:
    t_load = time.perf_counter()
    y, x, x_names, y_name, c0, c1, metric = load_wide_dataset(csv_path)
    csv_load_ms = (time.perf_counter() - t_load) * 1000.0

    run_outputs = []
    for r in range(runs):
        res = run_suite(
            y,
            x,
            x_names,
            y_name,
            c0,
            c1,
            metric,
            k=k,
            grid_shape=None,
            contiguity="queen",
            permutations=permutations,
            impacts_draws=impacts_draws,
            seed=seed,
            include_local_arrays=False,
            run_full_parity=False,
            use_exact_impacts=False,
        )
        run_outputs.append(res)

    totals = [o["timings_ms"]["total_ms"] for o in run_outputs]
    stage_keys = list(run_outputs[0]["timings_ms"].keys())
    stages_median = {
        sk: float(np.median([o["timings_ms"][sk] for o in run_outputs])) for sk in stage_keys
    }
    rep = run_outputs[0]
    rep["runs"] = int(runs)
    rep["permutations"] = int(permutations)
    rep["impacts_draws"] = int(impacts_draws)
    rep["csv_load_ms"] = float(csv_load_ms)
    rep["runs_ms"] = [float(t) for t in totals]
    rep["median_ms"] = float(np.median(totals))
    rep["min_ms"] = float(np.min(totals))
    rep["max_ms"] = float(np.max(totals))
    rep["stages_median_ms"] = stages_median
    rep["peak_rss_mb"] = peak_rss_mb()
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python/SciPy oracle for spatial-rs")
    parser.add_argument(
        "--dataset",
        choices=["parity", "parity_queen", "scale", "real", "all"],
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--parity-permutations", type=int, default=999)
    parser.add_argument("--scale-permutations", type=int, default=9999)
    parser.add_argument("--impacts-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = args.data_dir or (repo_root / "benchmarks" / "data")
    out_path = args.output or (repo_root / "benchmarks" / "python_results.json")

    results: Dict[str, Any] = {
        "engine": "python-scipy",
        "python_version": sys.version.split()[0],
        "seed": args.seed,
    }

    if args.dataset in ("parity", "all"):
        p_path = data_dir / "parity.csv"
        y, x, x_names, y_name, c0, c1, metric = load_wide_dataset(p_path)
        res = run_suite(
            y,
            x,
            x_names,
            y_name,
            c0,
            c1,
            metric,
            k=args.k,
            grid_shape=None,
            contiguity="queen",
            permutations=args.parity_permutations,
            impacts_draws=args.impacts_draws,
            seed=args.seed,
            include_local_arrays=True,
            run_full_parity=True,
            use_exact_impacts=True,
        )
        res["peak_rss_mb"] = peak_rss_mb()
        results["parity"] = res

    if args.dataset in ("parity_queen", "all"):
        p_path = data_dir / "parity.csv"
        y, x, x_names, y_name, c0, c1, metric = load_wide_dataset(p_path)
        res = run_suite(
            y,
            x,
            x_names,
            y_name,
            c0,
            c1,
            metric,
            k=args.k,
            grid_shape=(20, 20),
            contiguity="queen",
            permutations=args.parity_permutations,
            impacts_draws=args.impacts_draws,
            seed=args.seed,
            include_local_arrays=True,
            run_full_parity=True,
            use_exact_impacts=True,
        )
        res["peak_rss_mb"] = peak_rss_mb()
        results["parity_queen"] = res

    if args.dataset in ("scale", "all"):
        s_path = data_dir / "scale.csv"
        scale_res = benchmark_scale(
            s_path,
            k=args.k,
            permutations=args.scale_permutations,
            impacts_draws=args.impacts_draws,
            runs=args.runs,
            seed=args.seed,
        )
        results["scale"] = scale_res
        results["scale_ms_median"] = float(scale_res["median_ms"])

    real_path = data_dir / "real_cdc_places.csv"
    if args.dataset in ("real", "all") and real_path.exists():
        y, x, x_names, y_name, c0, c1, metric = load_wide_dataset(
            real_path,
            y_col="POV150",
            x_cols=["NOHSDP", "HCOST", "CROWD", "SNGPNT", "BROAD", "AGE65"],
            coord_cols=("coord_x", "coord_y"),
        )
        res = run_suite(
            y,
            x,
            x_names,
            y_name,
            c0,
            c1,
            metric,
            k=args.k,
            grid_shape=None,
            contiguity="queen",
            permutations=args.parity_permutations,
            impacts_draws=args.impacts_draws,
            seed=args.seed,
            include_local_arrays=True,
            run_full_parity=True,
            use_exact_impacts=False,
        )
        res["peak_rss_mb"] = peak_rss_mb()
        results["real_cdc_places"] = res

    results["peak_rss_mb"] = peak_rss_mb()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Print concise summary to stdout.
    summary_out: Dict[str, Any] = {"output": str(out_path), "peak_rss_mb": results["peak_rss_mb"]}
    for key in ("parity", "parity_queen", "scale", "real_cdc_places"):
        if key in results:
            blk = results[key]
            summary_out[key] = {
                "n": blk["n"],
                "weights": blk["weights_summary"]["source"],
                "moran_i": blk["moran_i"]["statistic"],
                "geary_c": blk["geary_c"]["statistic"],
                "sar_rho": blk["sar"]["spatial_param"],
                "sem_lambda": blk["sem"]["spatial_param"],
                "sdm_rho": blk["sdm"]["spatial_param"],
                "median_or_total_ms": blk.get("median_ms", blk["timings_ms"]["total_ms"]),
            }
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
