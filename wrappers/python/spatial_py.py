"""Zero-dependency Python wrapper for the pure-Rust ``spatial`` CLI binary.

This module lets Economics and Finance researchers run the compiled Rust
``spatial`` (crate ``spatial-cli``) engine directly from Python with automatic
CSV/JSON marshaling and NumPy array return types.

Only the Python standard library and ``numpy`` are required (``pandas``
DataFrames and ``scipy.sparse`` weight matrices are supported automatically via
duck typing without importing either package).

Quickstart / Doctest
--------------------
>>> import numpy as np
>>> rng = np.random.default_rng(42)
>>> side = 6
>>> n = side * side
>>> coords = np.array([[r, c] for r in range(side) for c in range(side)], dtype=float)
>>> X = rng.standard_normal((n, 2))
>>> y = 1.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + 0.3 * rng.standard_normal(n)
>>> res = estimate(
...     y,
...     X,
...     coords=coords,
...     x_names=["income", "density"],
...     grid=(side, side),
...     contiguity="queen",
...     model="sdm",
...     permutations=99,
...     impacts_draws=50,
...     seed=42,
... )
>>> res.n
36
>>> isinstance(res.sdm.betas, np.ndarray) and res.sdm.betas.shape == (3,)
True
>>> isinstance(res.sdm.thetas, np.ndarray) and res.sdm.thetas.shape == (2,)
True
>>> isinstance(res.impacts_sdm.direct, np.ndarray) and res.impacts_sdm.direct.shape == (2,)
True
>>> bool(np.isfinite(res.sdm.spatial_param) and np.isfinite(res.sdm.log_lik))
True
>>> bool(res.ols.betas.shape == (3,) and res.moran_i["statistic"] == res.moran_i["statistic"])
True
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "AutocorrResult",
    "ImpactsSummary",
    "OlsResult",
    "SpatialCliError",
    "SpatialEstimateResult",
    "SpatialModelResult",
    "WeightsResult",
    "autocorr",
    "demo",
    "estimate",
    "estimate_csv",
    "find_spatial_binary",
    "fit_sar",
    "fit_sdm",
    "fit_sem",
    "impacts",
    "info",
    "weights",
]


class SpatialCliError(RuntimeError):
    """Raised when the underlying Rust ``spatial`` binary exits with an error."""

    def __init__(self, message: str, returncode: int, cmd: Sequence[str], stderr: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.cmd = tuple(cmd)
        self.stderr = stderr


@dataclasses.dataclass(frozen=True)
class OlsResult:
    """OLS baseline estimates and diagnostics with NumPy coefficient arrays."""

    names: tuple[str, ...]
    betas: np.ndarray
    std_errors: np.ndarray
    hc1_std_errors: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    sse: float
    sigma2_ml: float
    sigma2_dof: float
    log_lik: float
    r2: float
    adj_r2: float
    aic: float
    bic: float
    raw: dict[str, Any] = dataclasses.field(repr=False)


@dataclasses.dataclass(frozen=True)
class SpatialModelResult:
    """Maximum-likelihood spatial regression result (SAR, SEM, or SDM)."""

    kind: str
    n: int
    k_x: int
    k_wx: int
    spatial_param_name: str
    spatial_param: float
    spatial_param_se: float
    spatial_param_z: float
    spatial_param_p: float
    beta_names: tuple[str, ...]
    betas: np.ndarray
    beta_se: np.ndarray
    beta_z: np.ndarray
    beta_p: np.ndarray
    theta_names: tuple[str, ...]
    thetas: np.ndarray
    theta_se: np.ndarray
    theta_z: np.ndarray
    theta_p: np.ndarray
    param_names: tuple[str, ...]
    params: np.ndarray
    std_errors: np.ndarray
    sigma2_ml: float
    sigma2_dof: float
    log_lik: float
    log_lik_ols: float
    aic: float
    bic: float
    lr_vs_ols: dict[str, Any]
    wald_spatial: dict[str, Any]
    pseudo_r2_nagelkerke: float
    pseudo_r2_corr: float
    pseudo_r2_full: float | None
    iterations: int
    logdet_evals: int
    raw: dict[str, Any] = dataclasses.field(repr=False)

    def summary(self) -> str:
        """Format a compact publication-style regression summary."""
        lines = [
            (
                f"{self.kind} MLE (n={self.n}, logLik={self.log_lik:.4f}, "
                f"AIC={self.aic:.2f}, BIC={self.bic:.2f}, sigma2_ML={self.sigma2_ml:.6f})"
            ),
            (
                f"  {self.spatial_param_name:<16s} {self.spatial_param:+10.6f} "
                f"(SE={self.spatial_param_se:.6f}, z={self.spatial_param_z:+7.3f}, "
                f"p={self.spatial_param_p:.3e})"
            ),
        ]
        for name, b, se, z, p in zip(
            self.beta_names, self.betas, self.beta_se, self.beta_z, self.beta_p
        ):
            lines.append(f"  {name:<16s} {b:+10.6f} (SE={se:.6f}, z={z:+7.3f}, p={p:.3e})")
        for name, th, se, z, p in zip(
            self.theta_names, self.thetas, self.theta_se, self.theta_z, self.theta_p
        ):
            lines.append(f"  {name:<16s} {th:+10.6f} (SE={se:.6f}, z={z:+7.3f}, p={p:.3e})")
        return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class ImpactsSummary:
    """LeSage & Pace (2009) direct, indirect, and total impact decomposition."""

    model_kind: str
    draws_accepted: int
    draws_rejected: int
    conf_level: float
    names: tuple[str, ...]
    direct: np.ndarray
    direct_se: np.ndarray
    direct_p: np.ndarray
    direct_ci: np.ndarray
    indirect: np.ndarray
    indirect_se: np.ndarray
    indirect_p: np.ndarray
    indirect_ci: np.ndarray
    total: np.ndarray
    total_se: np.ndarray
    total_p: np.ndarray
    total_ci: np.ndarray
    raw: dict[str, Any] = dataclasses.field(repr=False)

    def summary(self) -> str:
        """Format a compact impact decomposition table."""
        lines = [
            (
                f"LeSage-Pace {self.model_kind} Impacts "
                f"(draws={self.draws_accepted}, conf={self.conf_level:.2f})"
            ),
            (
                f"  {'Variable':<16s} {'Direct':>10s} {'(SE)':>9s} "
                f"{'Indirect':>10s} {'(SE)':>9s} {'Total':>10s} {'(SE)':>9s}"
            ),
        ]
        for idx, name in enumerate(self.names):
            lines.append(
                f"  {name:<16s} {self.direct[idx]:+10.5f} ({self.direct_se[idx]:.5f}) "
                f"{self.indirect[idx]:+10.5f} ({self.indirect_se[idx]:.5f}) "
                f"{self.total[idx]:+10.5f} ({self.total_se[idx]:.5f})"
            )
        return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class SpatialEstimateResult:
    """Full output from ``spatial estimate`` with NumPy-backed model results."""

    n: int
    k_x: int
    y_column: str
    threads: int
    elapsed_ms: float
    weights_summary: dict[str, Any]
    moran_i: dict[str, Any]
    geary_c: dict[str, Any]
    ols: OlsResult
    ols_residual_moran: dict[str, Any]
    anselin_lm: dict[str, Any]
    sar: SpatialModelResult | None
    sem: SpatialModelResult | None
    sdm: SpatialModelResult | None
    impacts_sar: ImpactsSummary | None
    impacts_sdm: ImpactsSummary | None
    nested_tests: dict[str, Any]
    raw: dict[str, Any] = dataclasses.field(repr=False)

    def summary(self) -> str:
        """Format an end-to-end summary of diagnostics, fitted models, and impacts."""
        lines = [
            (
                f"spatial-rs estimate (n={self.n}, k_x={self.k_x}, y='{self.y_column}', "
                f"elapsed={self.elapsed_ms:.2f} ms)"
            ),
            (
                f"  Moran's I = {self.moran_i['statistic']:+.6f} "
                f"(p_rand={self.moran_i['p_randomization']:.3e}), "
                f"Geary's C = {self.geary_c['statistic']:+.6f} "
                f"(p_rand={self.geary_c['p_randomization']:.3e})"
            ),
        ]
        for model in (self.sar, self.sem, self.sdm):
            if model is not None:
                lines.append(model.summary())
        if self.impacts_sdm is not None:
            lines.append(self.impacts_sdm.summary())
        elif self.impacts_sar is not None:
            lines.append(self.impacts_sar.summary())
        return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class AutocorrResult:
    """Output from ``spatial autocorr`` (Moran's I, Geary's C, LISA, Getis-Ord Gi*)."""

    n: int
    y_column: str
    elapsed_ms: float
    weights_summary: dict[str, Any]
    moran_i: dict[str, Any]
    geary_c: dict[str, Any]
    lisa: dict[str, Any]
    getis_ord_gi_star: dict[str, Any]
    raw: dict[str, Any] = dataclasses.field(repr=False)


@dataclasses.dataclass(frozen=True)
class WeightsResult:
    """Output from ``spatial weights`` (CSR summary, Cliff-Ord invariants, spectral bounds)."""

    n: int
    elapsed_ms: float
    weights_summary: dict[str, Any]
    spectral_bounds: dict[str, Any]
    coo_edges: np.ndarray | None
    raw: dict[str, Any] = dataclasses.field(repr=False)


def _exe_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("spatial.exe", "spatial-cli.exe", "spatial", "spatial-cli")
    return ("spatial", "spatial-cli")


def find_spatial_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust ``spatial`` binary (from crate ``spatial-cli``).

    Search order:
    1. Explicit ``binary`` argument.
    2. ``SPATIAL_BIN`` or ``SPATIAL_CLI_BIN`` environment variables.
    3. ``CARGO_TARGET_DIR/{release,debug}/{spatial,spatial-cli}``.
    4. Repository-relative ``../../target/{release,debug}/{spatial,spatial-cli}``.
    5. Current working directory ``./target/{release,debug}/{spatial,spatial-cli}``.
    6. ``PATH`` lookup for ``spatial`` or ``spatial-cli``.
    """
    candidates: list[Path] = []
    if binary is not None:
        explicit = Path(binary).expanduser()
        if explicit.is_file() and os.access(explicit, os.X_OK):
            return explicit.resolve()
        raise FileNotFoundError(f"Explicit spatial binary not found or not executable: {explicit}")

    for env_var in ("SPATIAL_BIN", "SPATIAL_CLI_BIN"):
        env_val = os.environ.get(env_var)
        if env_val:
            candidates.append(Path(env_val).expanduser())

    target_dirs: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        target_dirs.append(Path(cargo_target).expanduser())

    repo_root = Path(__file__).resolve().parents[2]
    target_dirs.append(repo_root / "target")
    target_dirs.append(Path.cwd() / "target")

    names = _exe_names()
    for tdir in target_dirs:
        for profile in ("release", "debug"):
            for name in names:
                candidates.append(tdir / profile / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    for name in names:
        on_path = shutil.which(name)
        if on_path:
            return Path(on_path).resolve()

    raise FileNotFoundError(
        "Could not locate compiled Rust `spatial` binary (`spatial-cli`). "
        "Run `cargo build --release` in the spatial-rs repository or set SPATIAL_BIN."
    )


def _run_cli_json(
    subcommand: str,
    args: Sequence[str],
    *,
    binary: str | os.PathLike[str] | None = None,
    use_output_file: bool = True,
) -> dict[str, Any]:
    """Invoke the Rust CLI binary and parse its JSON response."""
    bin_path = find_spatial_binary(binary)
    if use_output_file:
        with tempfile.TemporaryDirectory(prefix="spatial_py_out_") as tmp_dir:
            json_path = Path(tmp_dir) / "result.json"
            cmd = [str(bin_path), subcommand, *args, "--compact", "--output", str(json_path)]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = proc.stderr.strip() or f"exit code {proc.returncode}"
                raise SpatialCliError(
                    f"spatial {subcommand} failed: {detail}",
                    returncode=proc.returncode,
                    cmd=cmd,
                    stderr=proc.stderr,
                )
            with json_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

    cmd = [str(bin_path), subcommand, *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise SpatialCliError(
            f"spatial {subcommand} failed: {detail}",
            returncode=proc.returncode,
            cmd=cmd,
            stderr=proc.stderr,
        )
    return json.loads(proc.stdout)


def _parse_ols(payload: Mapping[str, Any]) -> OlsResult:
    coeffs = payload["coefficients"]
    return OlsResult(
        names=tuple(str(c["name"]) for c in coeffs),
        betas=np.array([float(c["estimate"]) for c in coeffs], dtype=np.float64),
        std_errors=np.array([float(c["std_error"]) for c in coeffs], dtype=np.float64),
        hc1_std_errors=np.array([float(c["hc1_std_error"]) for c in coeffs], dtype=np.float64),
        t_stats=np.array([float(c["t_stat"]) for c in coeffs], dtype=np.float64),
        p_values=np.array([float(c["p_value"]) for c in coeffs], dtype=np.float64),
        sse=float(payload["sse"]),
        sigma2_ml=float(payload["sigma2_ml"]),
        sigma2_dof=float(payload["sigma2_dof"]),
        log_lik=float(payload["log_lik"]),
        r2=float(payload["r2"]),
        adj_r2=float(payload["adj_r2"]),
        aic=float(payload["aic"]),
        bic=float(payload["bic"]),
        raw=dict(payload),
    )


def _parse_mle(payload: Mapping[str, Any]) -> SpatialModelResult:
    betas_list = payload["betas"]
    thetas_list = payload.get("thetas", [])

    beta_names = tuple(str(c["name"]) for c in betas_list)
    betas = np.array([float(c["estimate"]) for c in betas_list], dtype=np.float64)
    beta_se = np.array([float(c["std_error"]) for c in betas_list], dtype=np.float64)
    beta_z = np.array([float(c["z_stat"]) for c in betas_list], dtype=np.float64)
    beta_p = np.array([float(c["p_value"]) for c in betas_list], dtype=np.float64)

    theta_names = tuple(str(c["name"]) for c in thetas_list)
    thetas = np.array([float(c["estimate"]) for c in thetas_list], dtype=np.float64)
    theta_se = np.array([float(c["std_error"]) for c in thetas_list], dtype=np.float64)
    theta_z = np.array([float(c["z_stat"]) for c in thetas_list], dtype=np.float64)
    theta_p = np.array([float(c["p_value"]) for c in thetas_list], dtype=np.float64)

    sp_name = str(payload["spatial_param_name"])
    sp_val = float(payload["spatial_param"])
    sp_se = float(payload["spatial_param_se"])

    param_names = (*beta_names, *theta_names, sp_name)
    params = np.concatenate([betas, thetas, np.array([sp_val], dtype=np.float64)])
    std_errors = np.concatenate([beta_se, theta_se, np.array([sp_se], dtype=np.float64)])

    r2_full = payload.get("pseudo_r2_full")
    return SpatialModelResult(
        kind=str(payload["kind"]),
        n=int(payload["n"]),
        k_x=int(payload["k_x"]),
        k_wx=int(payload["k_wx"]),
        spatial_param_name=sp_name,
        spatial_param=sp_val,
        spatial_param_se=sp_se,
        spatial_param_z=float(payload["spatial_param_z"]),
        spatial_param_p=float(payload["spatial_param_p"]),
        beta_names=beta_names,
        betas=betas,
        beta_se=beta_se,
        beta_z=beta_z,
        beta_p=beta_p,
        theta_names=theta_names,
        thetas=thetas,
        theta_se=theta_se,
        theta_z=theta_z,
        theta_p=theta_p,
        param_names=param_names,
        params=params,
        std_errors=std_errors,
        sigma2_ml=float(payload["sigma2_ml"]),
        sigma2_dof=float(payload["sigma2_dof"]),
        log_lik=float(payload["log_lik"]),
        log_lik_ols=float(payload["log_lik_ols"]),
        aic=float(payload["aic"]),
        bic=float(payload["bic"]),
        lr_vs_ols=dict(payload["lr_vs_ols"]),
        wald_spatial=dict(payload["wald_spatial"]),
        pseudo_r2_nagelkerke=float(payload["pseudo_r2_nagelkerke"]),
        pseudo_r2_corr=float(payload["pseudo_r2_corr"]),
        pseudo_r2_full=None if r2_full is None else float(r2_full),
        iterations=int(payload["iterations"]),
        logdet_evals=int(payload["logdet_evals"]),
        raw=dict(payload),
    )


def _parse_impacts(payload: Mapping[str, Any]) -> ImpactsSummary:
    variables = payload["variables"]
    names = tuple(str(v["name"]) for v in variables)

    def _extract(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts = np.array([float(v[key]["point"]) for v in variables], dtype=np.float64)
        ses = np.array([float(v[key]["mc_std_error"]) for v in variables], dtype=np.float64)
        pvals = np.array([float(v[key]["p_value_normal"]) for v in variables], dtype=np.float64)
        if variables:
            cis = np.array(
                [[float(v[key]["ci_lower"]), float(v[key]["ci_upper"])] for v in variables],
                dtype=np.float64,
            )
        else:
            cis = np.empty((0, 2), dtype=np.float64)
        return pts, ses, pvals, cis

    d_pt, d_se, d_p, d_ci = _extract("direct")
    i_pt, i_se, i_p, i_ci = _extract("indirect")
    t_pt, t_se, t_p, t_ci = _extract("total")

    return ImpactsSummary(
        model_kind=str(payload["model_kind"]),
        draws_accepted=int(payload["draws_accepted"]),
        draws_rejected=int(payload["draws_rejected"]),
        conf_level=float(payload["conf_level"]),
        names=names,
        direct=d_pt,
        direct_se=d_se,
        direct_p=d_p,
        direct_ci=d_ci,
        indirect=i_pt,
        indirect_se=i_se,
        indirect_p=i_p,
        indirect_ci=i_ci,
        total=t_pt,
        total_se=t_se,
        total_p=t_p,
        total_ci=t_ci,
        raw=dict(payload),
    )


def _parse_estimate_payload(payload: Mapping[str, Any]) -> SpatialEstimateResult:
    return SpatialEstimateResult(
        n=int(payload["n"]),
        k_x=int(payload["k_x"]),
        y_column=str(payload["y_column"]),
        threads=int(payload["threads"]),
        elapsed_ms=float(payload["elapsed_ms"]),
        weights_summary=dict(payload["weights_summary"]),
        moran_i=dict(payload["moran_i"]),
        geary_c=dict(payload["geary_c"]),
        ols=_parse_ols(payload["ols"]),
        ols_residual_moran=dict(payload["ols_residual_moran"]),
        anselin_lm=dict(payload["anselin_lm"]),
        sar=_parse_mle(payload["sar"]) if "sar" in payload else None,
        sem=_parse_mle(payload["sem"]) if "sem" in payload else None,
        sdm=_parse_mle(payload["sdm"]) if "sdm" in payload else None,
        impacts_sar=_parse_impacts(payload["impacts_sar"]) if "impacts_sar" in payload else None,
        impacts_sdm=_parse_impacts(payload["impacts_sdm"]) if "impacts_sdm" in payload else None,
        nested_tests=dict(payload.get("nested_tests", {})),
        raw=dict(payload),
    )


def _extract_design_matrix(
    X: Any,
    n: int,
    x_names: Sequence[str] | None,
) -> tuple[np.ndarray, list[str]]:
    """Convert array-like or DataFrame covariates into a finite 2D float64 array and names."""
    inferred_names: list[str] | None = None
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):
        inferred_names = [str(c) for c in X.columns]
        arr = np.asarray(X.to_numpy(), dtype=np.float64)
    elif isinstance(X, Mapping):
        inferred_names = [str(k) for k in X]
        cols = [np.asarray(v, dtype=np.float64).reshape(-1) for v in X.values()]
        arr = np.column_stack(cols) if cols else np.empty((n, 0), dtype=np.float64)
    else:
        arr = np.asarray(X, dtype=np.float64)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"X must be 1D or 2D, got shape {arr.shape}")

    if arr.shape[0] != n:
        raise ValueError(f"X row count ({arr.shape[0]}) does not match y length ({n})")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X contains NaN or infinite values")

    p = arr.shape[1]
    if x_names is not None:
        names = [str(name) for name in x_names]
        if len(names) != p:
            raise ValueError(f"x_names length ({len(names)}) does not match X columns ({p})")
    elif inferred_names is not None:
        names = inferred_names
    else:
        names = [f"x{j + 1}" for j in range(p)]

    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate covariate names in X: {names}")
    return arr, names


def _marshal_weights(
    weights_obj: str | os.PathLike[str] | Any | None,
    n: int,
    tmp_dir: Path,
) -> Path | None:
    """Resolve an external weights path or write an in-memory matrix to a 0-based COO CSV."""
    if weights_obj is None:
        return None
    if isinstance(weights_obj, (str, os.PathLike)):
        w_path = Path(weights_obj).expanduser()
        if not w_path.is_file():
            raise FileNotFoundError(f"Spatial weights file not found: {w_path}")
        return w_path

    coo_path = tmp_dir / "weights_coo.csv"
    if hasattr(weights_obj, "tocoo"):
        coo = weights_obj.tocoo()
        if coo.shape != (n, n):
            raise ValueError(f"Sparse weights shape {coo.shape} does not match n={n}")
        rows = np.asarray(coo.row, dtype=np.int64)
        cols = np.asarray(coo.col, dtype=np.int64)
        vals = np.asarray(coo.data, dtype=np.float64)
    else:
        mat = np.asarray(weights_obj, dtype=np.float64)
        if mat.shape != (n, n):
            raise ValueError(f"Dense weights shape {mat.shape} does not match ({n}, {n})")
        if not np.all(np.isfinite(mat)):
            raise ValueError("Weights matrix contains NaN or infinite values")
        rows, cols = np.nonzero(mat)
        vals = mat[rows, cols]

    if not np.all(np.isfinite(vals)):
        raise ValueError("Weights matrix contains NaN or infinite values")
    if np.any((rows == cols) & (vals != 0.0)):
        raise ValueError("Spatial weights matrix must have zero diagonal (w_ii = 0)")

    with coo_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["row", "col", "weight"])
        for r, c, v in zip(rows.tolist(), cols.tolist(), vals.tolist()):
            if r != c and v != 0.0:
                writer.writerow([r, c, f"{v:.17g}"])
    return coo_path


def _write_temp_dataset_csv(
    csv_path: Path,
    y: np.ndarray,
    X: np.ndarray | None,
    x_names: Sequence[str],
    coords: np.ndarray | None,
    y_name: str | None = None,
) -> tuple[str, list[str], tuple[str, str] | None]:
    """Write ``y``, optional ``X``, and optional ``coords`` to RFC-4180 CSV with safe headers."""
    used = set(x_names)

    def _fresh(base: str) -> str:
        name = base
        suffix = 0
        while name in used:
            suffix += 1
            name = f"{base}_{suffix}"
        used.add(name)
        return name

    preferred_y = y_name.strip() if y_name and y_name.strip() else "y"
    y_col = _fresh(preferred_y)
    coord_cols: tuple[str, str] | None = None
    headers = [y_col, *x_names]
    if coords is not None:
        c0 = _fresh("_spatial_c0")
        c1 = _fresh("_spatial_c1")
        coord_cols = (c0, c1)
        headers.extend([c0, c1])

    n = int(y.shape[0])
    p = 0 if X is None else int(X.shape[1])
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for i in range(n):
            row: list[str] = [f"{float(y[i]):.17g}"]
            if X is not None and p > 0:
                row.extend(f"{float(X[i, j]):.17g}" for j in range(p))
            if coords is not None:
                row.append(f"{float(coords[i, 0]):.17g}")
                row.append(f"{float(coords[i, 1]):.17g}")
            writer.writerow(row)

    return y_col, list(x_names), coord_cols


def _append_weight_flags(
    cli_args: list[str],
    *,
    coord_cols: tuple[str, str] | None,
    weights_path: Path | None,
    grid: tuple[int, int] | str | None,
    contiguity: str | None,
    k: int,
    metric: str | None,
    style: str,
) -> None:
    if coord_cols is not None:
        cli_args.extend(["--coords", f"{coord_cols[0]},{coord_cols[1]}"])
    if weights_path is not None:
        cli_args.extend(["--weights", str(weights_path)])
    if grid is not None:
        if isinstance(grid, str):
            grid_str = grid
        else:
            grid_str = f"{int(grid[0])}x{int(grid[1])}"
        cli_args.extend(["--grid", grid_str])
    if contiguity is not None:
        cli_args.extend(["--contiguity", str(contiguity)])
    if weights_path is None and grid is None:
        cli_args.extend(["--k", str(int(k))])
    if metric is not None:
        cli_args.extend(["--metric", str(metric)])
    cli_args.extend(["--style", str(style)])


def info(*, binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return build metadata and supported estimators from ``spatial info``."""
    return _run_cli_json("info", [], binary=binary, use_output_file=False)


def demo(
    *,
    n: int = 400,
    permutations: int = 999,
    impacts_draws: int = 1000,
    seed: int = 42,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the built-in synthetic Queen-lattice demo and return parsed JSON."""
    cli_args = [
        "--n",
        str(int(n)),
        "--permutations",
        str(int(permutations)),
        "--impacts-draws",
        str(int(impacts_draws)),
        "--seed",
        str(int(seed)),
        "--json",
    ]
    if threads is not None:
        cli_args.extend(["--threads", str(int(threads))])
    return _run_cli_json("demo", cli_args, binary=binary, use_output_file=True)


def estimate_csv(
    csv_path: str | os.PathLike[str],
    *,
    y: str | None = None,
    x: Sequence[str] | None = None,
    coords: tuple[str, str] | None = None,
    weights: str | os.PathLike[str] | None = None,
    grid: tuple[int, int] | str | None = None,
    contiguity: str | None = None,
    k: int = 6,
    metric: str | None = None,
    style: str = "row",
    model: str = "all",
    logdet: str = "auto",
    cov: str = "fisher",
    permutations: int = 999,
    impacts_draws: int = 1000,
    seed: int = 42,
    threads: int | None = None,
    no_intercept: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> SpatialEstimateResult:
    """Estimate spatial models directly on an existing wide or CDC PLACES long CSV file."""
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV file not found: {path}")

    cli_args = [
        "--input",
        str(path),
        "--model",
        str(model),
        "--logdet",
        str(logdet),
        "--cov",
        str(cov),
        "--permutations",
        str(int(permutations)),
        "--impacts-draws",
        str(int(impacts_draws)),
        "--seed",
        str(int(seed)),
    ]
    if y is not None:
        cli_args.extend(["--y", str(y)])
    if x is not None:
        cli_args.extend(["--x", ",".join(str(c) for c in x)])
    if threads is not None:
        cli_args.extend(["--threads", str(int(threads))])
    if no_intercept:
        cli_args.append("--no-intercept")

    w_path: Path | None = None
    if weights is not None:
        w_path = Path(weights).expanduser()
        if not w_path.is_file():
            raise FileNotFoundError(f"Spatial weights file not found: {w_path}")
    _append_weight_flags(
        cli_args,
        coord_cols=coords,
        weights_path=w_path,
        grid=grid,
        contiguity=contiguity,
        k=k,
        metric=metric,
        style=style,
    )
    payload = _run_cli_json("estimate", cli_args, binary=binary, use_output_file=True)
    return _parse_estimate_payload(payload)


def estimate(
    y: Any,
    X: Any,
    coords: Any | None = None,
    *,
    y_name: str | None = None,
    x_names: Sequence[str] | None = None,
    weights: str | os.PathLike[str] | Any | None = None,
    grid: tuple[int, int] | str | None = None,
    contiguity: str | None = None,
    k: int = 6,
    metric: str | None = None,
    style: str = "row",
    model: str = "all",
    logdet: str = "auto",
    cov: str = "fisher",
    permutations: int = 999,
    impacts_draws: int = 1000,
    seed: int = 42,
    threads: int | None = None,
    no_intercept: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> SpatialEstimateResult:
    """Estimate Moran's I, Geary's C, Anselin LM tests, SAR/SEM/SDM MLE, and impacts.

    Parameters
    ----------
    y:
        1D dependent variable array of shape ``(n,)``.
    X:
        2D covariate matrix of shape ``(n, p)``, 1D vector ``(n,)``, dict of columns,
        or pandas DataFrame. An intercept is prepended automatically unless ``X``
        already contains a constant column or ``no_intercept=True``.
    coords:
        Optional ``(n, 2)`` spatial coordinates (``(lat, lon)`` for ``metric='haversine'``
        or ``(x, y)`` for ``metric='euclidean'``).
    weights:
        Optional spatial weights matrix: path to ``.gal``/``.gwt``/COO ``.csv``, dense
        ``(n, n)`` NumPy array, or SciPy sparse matrix.
    grid:
        Optional ``(rows, cols)`` lattice dimensions for Queen/Rook contiguity.
    model:
        One of ``'sar'``, ``'sem'``, ``'sdm'``, or ``'all'``.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(y_arr.shape[0])
    if n < 4:
        raise ValueError(f"At least 4 observations are required, got n={n}")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y contains NaN or infinite values")

    X_arr, resolved_x_names = _extract_design_matrix(X, n, x_names)

    coords_arr: np.ndarray | None = None
    if coords is not None:
        coords_arr = np.asarray(coords, dtype=np.float64)
        if coords_arr.shape != (n, 2):
            raise ValueError(f"coords must have shape ({n}, 2), got {coords_arr.shape}")
        if not np.all(np.isfinite(coords_arr)):
            raise ValueError("coords contains NaN or infinite values")

    resolved_y_name = y_name
    if resolved_y_name is None and hasattr(y, "name") and y.name:
        resolved_y_name = str(y.name)

    with tempfile.TemporaryDirectory(prefix="spatial_py_") as tmp_str:
        tmp_dir = Path(tmp_str)
        csv_path = tmp_dir / "input.csv"
        y_col, x_cols, coord_cols = _write_temp_dataset_csv(
            csv_path, y_arr, X_arr, resolved_x_names, coords_arr, y_name=resolved_y_name
        )
        w_path = _marshal_weights(weights, n, tmp_dir)

        cli_args = [
            "--input",
            str(csv_path),
            "--y",
            y_col,
            "--model",
            str(model),
            "--logdet",
            str(logdet),
            "--cov",
            str(cov),
            "--permutations",
            str(int(permutations)),
            "--impacts-draws",
            str(int(impacts_draws)),
            "--seed",
            str(int(seed)),
        ]
        if x_cols:
            cli_args.extend(["--x", ",".join(x_cols)])
        if threads is not None:
            cli_args.extend(["--threads", str(int(threads))])
        if no_intercept:
            cli_args.append("--no-intercept")

        eff_metric = metric
        if eff_metric is None and coords_arr is not None and w_path is None and grid is None:
            eff_metric = "euclidean"

        _append_weight_flags(
            cli_args,
            coord_cols=coord_cols,
            weights_path=w_path,
            grid=grid,
            contiguity=contiguity,
            k=k,
            metric=eff_metric,
            style=style,
        )
        payload = _run_cli_json("estimate", cli_args, binary=binary, use_output_file=True)
        return _parse_estimate_payload(payload)


def fit_sar(y: Any, X: Any, coords: Any | None = None, **kwargs: Any) -> SpatialModelResult:
    """Fit a Spatial Autoregressive (SAR) MLE model and return its ``SpatialModelResult``."""
    kwargs["model"] = "sar"
    res = estimate(y, X, coords=coords, **kwargs)
    if res.sar is None:
        raise RuntimeError("spatial estimate did not return a SAR result")
    return res.sar


def fit_sem(y: Any, X: Any, coords: Any | None = None, **kwargs: Any) -> SpatialModelResult:
    """Fit a Spatial Error (SEM) MLE model and return its ``SpatialModelResult``."""
    kwargs["model"] = "sem"
    res = estimate(y, X, coords=coords, **kwargs)
    if res.sem is None:
        raise RuntimeError("spatial estimate did not return an SEM result")
    return res.sem


def fit_sdm(y: Any, X: Any, coords: Any | None = None, **kwargs: Any) -> SpatialModelResult:
    """Fit a Spatial Durbin (SDM) MLE model and return its ``SpatialModelResult``."""
    kwargs["model"] = "sdm"
    res = estimate(y, X, coords=coords, **kwargs)
    if res.sdm is None:
        raise RuntimeError("spatial estimate did not return an SDM result")
    return res.sdm


def autocorr(
    y: Any,
    coords: Any | None = None,
    *,
    y_name: str | None = None,
    weights: str | os.PathLike[str] | Any | None = None,
    grid: tuple[int, int] | str | None = None,
    contiguity: str | None = None,
    k: int = 6,
    metric: str | None = None,
    style: str = "row",
    permutations: int = 9999,
    seed: int = 42,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> AutocorrResult:
    """Compute Global Moran's I, Geary's C, LISA, and Getis-Ord Gi* via ``spatial autocorr``."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(y_arr.shape[0])
    if n < 4:
        raise ValueError(f"At least 4 observations are required, got n={n}")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y contains NaN or infinite values")

    coords_arr: np.ndarray | None = None
    if coords is not None:
        coords_arr = np.asarray(coords, dtype=np.float64)
        if coords_arr.shape != (n, 2):
            raise ValueError(f"coords must have shape ({n}, 2), got {coords_arr.shape}")
        if not np.all(np.isfinite(coords_arr)):
            raise ValueError("coords contains NaN or infinite values")

    resolved_y_name = y_name
    if resolved_y_name is None and hasattr(y, "name") and y.name:
        resolved_y_name = str(y.name)

    with tempfile.TemporaryDirectory(prefix="spatial_py_ac_") as tmp_str:
        tmp_dir = Path(tmp_str)
        csv_path = tmp_dir / "input.csv"
        y_col, _, coord_cols = _write_temp_dataset_csv(
            csv_path, y_arr, None, (), coords_arr, y_name=resolved_y_name
        )
        w_path = _marshal_weights(weights, n, tmp_dir)

        cli_args = [
            "--input",
            str(csv_path),
            "--y",
            y_col,
            "--permutations",
            str(int(permutations)),
            "--seed",
            str(int(seed)),
        ]
        if threads is not None:
            cli_args.extend(["--threads", str(int(threads))])
        eff_metric = metric
        if eff_metric is None and coords_arr is not None and w_path is None and grid is None:
            eff_metric = "euclidean"
        _append_weight_flags(
            cli_args,
            coord_cols=coord_cols,
            weights_path=w_path,
            grid=grid,
            contiguity=contiguity,
            k=k,
            metric=eff_metric,
            style=style,
        )
        payload = _run_cli_json("autocorr", cli_args, binary=binary, use_output_file=True)
        return AutocorrResult(
            n=int(payload["n"]),
            y_column=str(payload["y_column"]),
            elapsed_ms=float(payload["elapsed_ms"]),
            weights_summary=dict(payload["weights_summary"]),
            moran_i=dict(payload["moran_i"]),
            geary_c=dict(payload["geary_c"]),
            lisa=dict(payload["lisa"]),
            getis_ord_gi_star=dict(payload["getis_ord_gi_star"]),
            raw=dict(payload),
        )


def weights(
    coords: Any | None = None,
    *,
    n: int | None = None,
    weights_input: str | os.PathLike[str] | Any | None = None,
    grid: tuple[int, int] | str | None = None,
    contiguity: str | None = None,
    k: int = 6,
    metric: str | None = None,
    style: str = "row",
    return_coo: bool = False,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> WeightsResult:
    """Build CSR spatial weights via ``spatial weights``, returning invariants and spectral bounds."""
    coords_arr: np.ndarray | None = None
    if coords is not None:
        coords_arr = np.asarray(coords, dtype=np.float64)
        if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
            raise ValueError(f"coords must have shape (n, 2), got {coords_arr.shape}")
        if not np.all(np.isfinite(coords_arr)):
            raise ValueError("coords contains NaN or infinite values")
        n_eff = int(coords_arr.shape[0])
    elif grid is not None:
        if isinstance(grid, str):
            r_str, c_str = grid.lower().split("x")
            n_eff = int(r_str) * int(c_str)
        else:
            n_eff = int(grid[0]) * int(grid[1])
    elif n is not None:
        n_eff = int(n)
    else:
        raise ValueError("Provide coords, grid, or n when constructing spatial weights")

    dummy_y = np.arange(n_eff, dtype=np.float64)
    with tempfile.TemporaryDirectory(prefix="spatial_py_w_") as tmp_str:
        tmp_dir = Path(tmp_str)
        csv_path = tmp_dir / "input.csv"
        y_col, _, coord_cols = _write_temp_dataset_csv(csv_path, dummy_y, None, (), coords_arr)
        w_path = _marshal_weights(weights_input, n_eff, tmp_dir)

        cli_args = ["--input", str(csv_path), "--y", y_col]
        if threads is not None:
            cli_args.extend(["--threads", str(int(threads))])
        coo_out = tmp_dir / "exported_coo.csv"
        if return_coo:
            cli_args.extend(["--export-coo", str(coo_out)])

        eff_metric = metric
        if eff_metric is None and coords_arr is not None and w_path is None and grid is None:
            eff_metric = "euclidean"
        _append_weight_flags(
            cli_args,
            coord_cols=coord_cols,
            weights_path=w_path,
            grid=grid,
            contiguity=contiguity,
            k=k,
            metric=eff_metric,
            style=style,
        )
        payload = _run_cli_json("weights", cli_args, binary=binary, use_output_file=True)

        coo_edges: np.ndarray | None = None
        if return_coo and coo_out.is_file():
            coo_edges = np.loadtxt(coo_out, delimiter=",", skiprows=1, dtype=np.float64)
            if coo_edges.size == 0:
                coo_edges = np.empty((0, 3), dtype=np.float64)
            elif coo_edges.ndim == 1 and coo_edges.size == 3:
                coo_edges = coo_edges.reshape(1, 3)

        return WeightsResult(
            n=int(payload["n"]),
            elapsed_ms=float(payload["elapsed_ms"]),
            weights_summary=dict(payload["weights_summary"]),
            spectral_bounds=dict(payload["spectral_bounds"]),
            coo_edges=coo_edges,
            raw=dict(payload),
        )


def impacts(
    y: Any,
    X: Any,
    coords: Any | None = None,
    *,
    x_names: Sequence[str] | None = None,
    weights: str | os.PathLike[str] | Any | None = None,
    grid: tuple[int, int] | str | None = None,
    contiguity: str | None = None,
    k: int = 6,
    metric: str | None = None,
    style: str = "row",
    model: str = "sdm",
    logdet: str = "auto",
    cov: str = "fisher",
    impacts_draws: int = 1000,
    seed: int = 42,
    threads: int | None = None,
    no_intercept: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> tuple[SpatialModelResult, ImpactsSummary]:
    """Fit SAR or SDM via ``spatial impacts`` and return ``(model_fit, impacts)``."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(y_arr.shape[0])
    if n < 4:
        raise ValueError(f"At least 4 observations are required, got n={n}")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y contains NaN or infinite values")
    X_arr, resolved_x_names = _extract_design_matrix(X, n, x_names)

    coords_arr: np.ndarray | None = None
    if coords is not None:
        coords_arr = np.asarray(coords, dtype=np.float64)
        if coords_arr.shape != (n, 2):
            raise ValueError(f"coords must have shape ({n}, 2), got {coords_arr.shape}")
        if not np.all(np.isfinite(coords_arr)):
            raise ValueError("coords contains NaN or infinite values")

    with tempfile.TemporaryDirectory(prefix="spatial_py_imp_") as tmp_str:
        tmp_dir = Path(tmp_str)
        csv_path = tmp_dir / "input.csv"
        y_col, x_cols, coord_cols = _write_temp_dataset_csv(
            csv_path, y_arr, X_arr, resolved_x_names, coords_arr
        )
        w_path = _marshal_weights(weights, n, tmp_dir)

        cli_args = [
            "--input",
            str(csv_path),
            "--y",
            y_col,
            "--model",
            str(model),
            "--logdet",
            str(logdet),
            "--cov",
            str(cov),
            "--impacts-draws",
            str(int(impacts_draws)),
            "--seed",
            str(int(seed)),
        ]
        if x_cols:
            cli_args.extend(["--x", ",".join(x_cols)])
        if threads is not None:
            cli_args.extend(["--threads", str(int(threads))])
        if no_intercept:
            cli_args.append("--no-intercept")
        eff_metric = metric
        if eff_metric is None and coords_arr is not None and w_path is None and grid is None:
            eff_metric = "euclidean"
        _append_weight_flags(
            cli_args,
            coord_cols=coord_cols,
            weights_path=w_path,
            grid=grid,
            contiguity=contiguity,
            k=k,
            metric=eff_metric,
            style=style,
        )
        payload = _run_cli_json("impacts", cli_args, binary=binary, use_output_file=True)
        return _parse_mle(payload["model_fit"]), _parse_impacts(payload["impacts"])


def _run_example() -> None:
    """Runnable end-to-end synthetic SDM example (10x10 Queen lattice)."""
    rng = np.random.default_rng(42)
    side = 10
    n = side * side
    coords = np.array([[r, c] for r in range(side) for c in range(side)], dtype=np.float64)

    # Construct row-standardized Queen contiguity weights for DGP generation.
    W = np.zeros((n, n), dtype=np.float64)
    for r in range(side):
        for c in range(side):
            i = r * side + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < side and 0 <= nc < side:
                        W[i, nr * side + nc] = 1.0
    W /= W.sum(axis=1, keepdims=True)

    X = rng.standard_normal((n, 2))
    rhs = (
        1.5
        + 2.0 * X[:, 0]
        - 1.2 * X[:, 1]
        + 0.8 * (W @ X[:, 0])
        - 0.6 * (W @ X[:, 1])
        + 0.4 * rng.standard_normal(n)
    )
    y = np.linalg.solve(np.eye(n) - 0.55 * W, rhs)

    res = estimate(
        y,
        X,
        coords=coords,
        x_names=["income", "density"],
        grid=(side, side),
        contiguity="queen",
        model="all",
        permutations=999,
        impacts_draws=500,
        seed=42,
    )
    print(res.summary())


if __name__ == "__main__":
    import doctest
    import sys

    if "--doctest" in sys.argv:
        failures, attempted = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _run_example()
