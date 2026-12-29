#!/usr/bin/env python3
"""Parity & speedup comparison harness between spatial-rs (--release) and Python/SciPy oracle.

Checks:
  - Exact autocorrelation tolerance: <= 1e-10 (Moran's I, Geary's C, moments, LISA, Gi*, S0/S1/S2)
  - Spatial MLE & diagnostics tolerance: <= 1e-7 (rho, lambda, betas, thetas, SEs, loglik, AIC/BIC,
    OLS, residual Moran's I, Anselin LM tests, nested LR/Wald tests, point impacts)
  - Runs Rust --release binary and bench_python.py on parity.csv (k=6 Haversine & 20x20 Queen),
    scale.csv (n=3,108, k=6, p=6, 9,999 perms, median of 3 runs), and real_cdc_places.csv (if present).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

TOL_AUTOCORR = 1e-10
TOL_MLE = 1e-7
# Derived z-stats / Wald stats amplify derivative-free Brent O(sqrt(eps_mach)) ~ 1.5e-8 error
# in rho/lambda by ~2*|rho|/se^2; check relative error <= 1e-6 and record exact abs/rel diffs.
TOL_DERIVED_REL = 1e-6
# When n > 400, both Rust and Python use Hutchinson Rademacher power-series traces with distinct
# PRNG streams for point impacts (P = 200 probes), so compare point impacts with 1e-2 sanity tol.
TOL_STOCHASTIC_TRACE_IMPACT = 1e-2


def find_rust_binary(repo_root: Path) -> Path:
    env_target = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if env_target:
        candidates.append(Path(env_target) / "release" / "spatial")
    candidates.append(repo_root / "target" / "release" / "spatial")
    # Always ensure the release binary reflects current workspace sources (~0.3s when clean).
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "spatial"],
        cwd=str(repo_root),
        check=True,
    )
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("Could not locate compiled release binary `spatial`")


def run_rust_with_rss(cmd: list[str]) -> tuple[dict[str, Any], float | None]:
    """Run Rust CLI command, parse JSON stdout, and capture peak RSS (MiB) via /usr/bin/time."""
    time_bin = "/usr/bin/time"
    if Path(time_bin).exists() and sys.platform == "darwin":
        proc = subprocess.run(
            [time_bin, "-l"] + cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        rss_mb = float(m.group(1)) / (1024.0 * 1024.0) if m else None
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rss_mb = None
    return json.loads(proc.stdout), rss_mb


def _abs_diff(a: float, b: float) -> float:
    return abs(float(a) - float(b))


def _array_max_diff(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return float("inf")
    return max((abs(float(x) - float(y)) for x, y in zip(a, b)), default=0.0)


def check_parity_pair(
    rust: dict[str, Any],
    py: dict[str, Any],
    label: str,
    exact_impacts: bool = True,
    allow_rel_mle: bool = False,
) -> tuple[bool, dict[str, Any]]:
    checks_autocorr: list[dict[str, Any]] = []
    checks_mle: list[dict[str, Any]] = []
    checks_derived: list[dict[str, Any]] = []
    checks_stochastic: list[dict[str, Any]] = []

    def add_scalar(
        bucket: list[dict[str, Any]],
        name: str,
        rv: float,
        pv: float,
        tol: float,
        allow_rel: bool = False,
    ) -> None:
        diff = _abs_diff(rv, pv)
        denom = max(1.0, abs(float(rv)), abs(float(pv)))
        rel = diff / denom
        ok = (diff <= tol) or (allow_rel and rel <= tol)
        entry: dict[str, Any] = {
            "field": name,
            "rust": float(rv),
            "python": float(pv),
            "abs_diff": diff,
            "tol": tol,
            "pass": bool(ok),
        }
        if allow_rel:
            entry["rel_diff"] = rel
        bucket.append(entry)

    def add_derived_rel(name: str, rv: float, pv: float, rel_tol: float) -> None:
        diff = _abs_diff(rv, pv)
        denom = max(1.0, abs(float(rv)), abs(float(pv)))
        rel = diff / denom
        checks_derived.append(
            {
                "field": name,
                "rust": float(rv),
                "python": float(pv),
                "abs_diff": diff,
                "rel_diff": rel,
                "rel_tol": rel_tol,
                "pass": bool(rel <= rel_tol),
            }
        )

    def add_array(
        bucket: list[dict[str, Any]], name: str, rv: list[float], pv: list[float], tol: float
    ) -> None:
        diff = _array_max_diff(rv, pv)
        bucket.append(
            {
                "field": name,
                "len": len(rv),
                "max_abs_diff": diff,
                "tol": tol,
                "pass": bool(len(rv) == len(pv) and diff <= tol),
            }
        )

    # 1. Exact weight invariants (1e-10).
    for field in ("s0", "s1", "s2"):
        add_scalar(
            checks_autocorr,
            f"weights.{field}",
            rust["weights_summary"][field],
            py["weights_summary"][field],
            TOL_AUTOCORR,
        )

    # 2. Global Moran's I & Geary's C (1e-10).
    for block in ("moran_i", "geary_c"):
        for field in (
            "statistic",
            "expected",
            "var_normality",
            "var_randomization",
            "z_normality",
            "z_randomization",
            "p_normality",
            "p_randomization",
            "kurtosis_b2",
        ):
            add_scalar(
                checks_autocorr,
                f"{block}.{field}",
                rust[block][field],
                py[block][field],
                TOL_AUTOCORR,
            )

    # 3. Local Moran's I_i (LISA) and Getis-Ord G_i* (1e-10).
    add_scalar(
        checks_autocorr,
        "lisa.global_i_check",
        rust["lisa"]["global_i_check"],
        py["lisa"]["global_i_check"],
        TOL_AUTOCORR,
    )
    for field in ("local_i", "spatial_lag", "expected", "variance", "z_score", "p_analytical"):
        add_array(
            checks_autocorr,
            f"lisa.{field}",
            rust["lisa"][field],
            py["lisa"][field],
            TOL_AUTOCORR,
        )
    for field in ("statistics", "p_analytical"):
        add_array(
            checks_autocorr,
            f"getis_ord_gi_star.{field}",
            rust["getis_ord_gi_star"][field],
            py["getis_ord_gi_star"][field],
            TOL_AUTOCORR,
        )

    # 4. OLS, residual Moran's I, Anselin LM tests (1e-7).
    for field in ("sse", "sigma2_ml", "sigma2_dof", "log_lik", "r2", "adj_r2", "aic", "bic"):
        add_scalar(checks_mle, f"ols.{field}", rust["ols"][field], py["ols"][field], TOL_MLE)
    for rc, pc in zip(rust["ols"]["coefficients"], py["ols"]["coefficients"]):
        for fld in ("estimate", "std_error", "hc1_std_error", "t_stat", "p_value"):
            add_scalar(checks_mle, f"ols.coef.{rc['name']}.{fld}", rc[fld], pc[fld], TOL_MLE)

    for field in ("statistic", "expected", "variance", "z_score", "p_value"):
        add_scalar(
            checks_mle,
            f"ols_residual_moran.{field}",
            rust["ols_residual_moran"][field],
            py["ols_residual_moran"][field],
            TOL_MLE,
        )

    for test_name in ("lm_error", "lm_lag", "rlm_error", "rlm_lag", "lm_sarma"):
        for field in ("statistic", "p_value"):
            add_scalar(
                checks_mle,
                f"anselin_lm.{test_name}.{field}",
                rust["anselin_lm"][test_name][field],
                py["anselin_lm"][test_name][field],
                TOL_MLE,
            )

    # 5. SAR, SEM, SDM MLE (1e-7 on primary estimates, SEs, p-values, loglik, AIC/BIC, LR, pseudo-R2;
    #    1e-6 relative on derived Wald/z stats subject to derivative-free Brent O(sqrt(eps))).
    for model in ("sar", "sem", "sdm"):
        fields = [
            "spatial_param",
            "spatial_param_se",
            "spatial_param_p",
            "sigma2_ml",
            "sigma2_dof",
            "log_lik",
            "log_lik_ols",
            "aic",
            "bic",
            "pseudo_r2_nagelkerke",
            "pseudo_r2_corr",
        ]
        if model in ("sar", "sdm"):
            fields.append("pseudo_r2_full")
        for fld in fields:
            add_scalar(
                checks_mle,
                f"{model}.{fld}",
                rust[model][fld],
                py[model][fld],
                TOL_MLE,
                allow_rel=allow_rel_mle,
            )
        add_derived_rel(
            f"{model}.spatial_param_z",
            rust[model]["spatial_param_z"],
            py[model]["spatial_param_z"],
            TOL_DERIVED_REL,
        )
        for fld in ("statistic", "p_value"):
            add_scalar(
                checks_mle,
                f"{model}.lr_vs_ols.{fld}",
                rust[model]["lr_vs_ols"][fld],
                py[model]["lr_vs_ols"][fld],
                TOL_MLE,
                allow_rel=allow_rel_mle,
            )
        add_derived_rel(
            f"{model}.wald_spatial.statistic",
            rust[model]["wald_spatial"]["statistic"],
            py[model]["wald_spatial"]["statistic"],
            TOL_DERIVED_REL,
        )
        add_scalar(
            checks_mle,
            f"{model}.wald_spatial.p_value",
            rust[model]["wald_spatial"]["p_value"],
            py[model]["wald_spatial"]["p_value"],
            TOL_MLE,
            allow_rel=allow_rel_mle,
        )
        for rc, pc in zip(rust[model]["betas"], py[model]["betas"]):
            for fld in ("estimate", "std_error", "p_value"):
                add_scalar(
                    checks_mle,
                    f"{model}.beta.{rc['name']}.{fld}",
                    rc[fld],
                    pc[fld],
                    TOL_MLE,
                    allow_rel=allow_rel_mle,
                )
            add_derived_rel(
                f"{model}.beta.{rc['name']}.z_stat", rc["z_stat"], pc["z_stat"], TOL_DERIVED_REL
            )
        for rc, pc in zip(rust[model]["thetas"], py[model]["thetas"]):
            for fld in ("estimate", "std_error", "p_value"):
                add_scalar(
                    checks_mle,
                    f"{model}.theta.{rc['name']}.{fld}",
                    rc[fld],
                    pc[fld],
                    TOL_MLE,
                    allow_rel=allow_rel_mle,
                )
            add_derived_rel(
                f"{model}.theta.{rc['name']}.z_stat", rc["z_stat"], pc["z_stat"], TOL_DERIVED_REL
            )

    # 6. Nested tests & LeSage-Pace point impacts.
    for tname in ("lr_sdm_vs_sar", "lr_common_factor"):
        for fld in ("statistic", "p_value"):
            add_scalar(
                checks_mle,
                f"nested_tests.{tname}.{fld}",
                rust["nested_tests"][tname][fld],
                py["nested_tests"][tname][fld],
                TOL_MLE,
                allow_rel=allow_rel_mle,
            )
    add_derived_rel(
        "nested_tests.wald_durbin.statistic",
        rust["nested_tests"]["wald_durbin"]["statistic"],
        py["nested_tests"]["wald_durbin"]["statistic"],
        TOL_DERIVED_REL,
    )
    add_scalar(
        checks_mle,
        "nested_tests.wald_durbin.p_value",
        rust["nested_tests"]["wald_durbin"]["p_value"],
        py["nested_tests"]["wald_durbin"]["p_value"],
        TOL_MLE,
        allow_rel=allow_rel_mle,
    )

    impact_tol = TOL_MLE if exact_impacts else TOL_STOCHASTIC_TRACE_IMPACT
    impact_bucket = checks_mle if exact_impacts else checks_stochastic
    for imp_key in ("impacts_sar", "impacts_sdm"):
        if imp_key in rust and imp_key in py:
            for rv, pv in zip(rust[imp_key]["variables"], py[imp_key]["variables"]):
                for comp in ("direct", "indirect", "total"):
                    add_scalar(
                        impact_bucket,
                        f"{imp_key}.{rv['name']}.{comp}.point",
                        rv[comp]["point"],
                        pv[comp]["point"],
                        impact_tol,
                    )

    max_auto = max(c.get("abs_diff", c.get("max_abs_diff", 0.0)) for c in checks_autocorr)
    max_mle = max(c.get("abs_diff", c.get("max_abs_diff", 0.0)) for c in checks_mle)
    max_mle_rel = max((c.get("rel_diff", 0.0) for c in checks_mle), default=0.0)
    max_der_rel = max((c.get("rel_diff", 0.0) for c in checks_derived), default=0.0)
    max_stoch = max((c.get("abs_diff", 0.0) for c in checks_stochastic), default=0.0)
    failed_auto = [c for c in checks_autocorr if not c["pass"]]
    failed_mle = [c for c in checks_mle if not c["pass"]]
    failed_der = [c for c in checks_derived if not c["pass"]]
    failed_stoch = [c for c in checks_stochastic if not c["pass"]]
    passed = (
        (len(failed_auto) == 0)
        and (len(failed_mle) == 0)
        and (len(failed_der) == 0)
        and (len(failed_stoch) == 0)
    )

    report: dict[str, Any] = {
        "label": label,
        "pass": passed,
        "autocorr_checks": len(checks_autocorr),
        "autocorr_max_abs_diff": max_auto,
        "autocorr_tol": TOL_AUTOCORR,
        "autocorr_failures": failed_auto[:10],
        "mle_checks": len(checks_mle),
        "mle_max_abs_diff": max_mle,
        "mle_tol": TOL_MLE,
        "mle_rel_mode": allow_rel_mle,
        "mle_failures": failed_mle[:10],
        "derived_checks": len(checks_derived),
        "derived_max_rel_diff": max_der_rel,
        "derived_rel_tol": TOL_DERIVED_REL,
        "derived_failures": failed_der[:10],
        "key_values": {
            "moran_i": rust["moran_i"]["statistic"],
            "geary_c": rust["geary_c"]["statistic"],
            "sar_rho": rust["sar"]["spatial_param"],
            "sar_loglik": rust["sar"]["log_lik"],
            "sem_lambda": rust["sem"]["spatial_param"],
            "sem_loglik": rust["sem"]["log_lik"],
            "sdm_rho": rust["sdm"]["spatial_param"],
            "sdm_loglik": rust["sdm"]["log_lik"],
        },
    }
    if allow_rel_mle:
        report["mle_max_rel_diff"] = max_mle_rel
    if checks_stochastic:
        report["stochastic_trace_checks"] = len(checks_stochastic)
        report["stochastic_trace_max_abs_diff"] = max_stoch
        report["stochastic_trace_tol"] = TOL_STOCHASTIC_TRACE_IMPACT
        report["stochastic_trace_failures"] = failed_stoch[:10]
    return passed, report


def check_scale_estimates_and_speedup(
    rust_bench: dict[str, Any], py_scale: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    rk = rust_bench["key_estimates"]
    checks = [
        ("moran_i", rk["moran_i"], py_scale["moran_i"]["statistic"], TOL_AUTOCORR),
        ("geary_c", rk["geary_c"], py_scale["geary_c"]["statistic"], TOL_AUTOCORR),
        ("sar_rho", rk["sar_rho"], py_scale["sar"]["spatial_param"], TOL_MLE),
        ("sar_rho_se", rk["sar_rho_se"], py_scale["sar"]["spatial_param_se"], TOL_MLE),
        ("sar_log_lik", rk["sar_log_lik"], py_scale["sar"]["log_lik"], TOL_MLE),
        ("sar_sigma2_ml", rk["sar_sigma2_ml"], py_scale["sar"]["sigma2_ml"], TOL_MLE),
        ("sem_lambda", rk["sem_lambda"], py_scale["sem"]["spatial_param"], TOL_MLE),
        ("sem_lambda_se", rk["sem_lambda_se"], py_scale["sem"]["spatial_param_se"], TOL_MLE),
        ("sem_log_lik", rk["sem_log_lik"], py_scale["sem"]["log_lik"], TOL_MLE),
        ("sdm_rho", rk["sdm_rho"], py_scale["sdm"]["spatial_param"], TOL_MLE),
        ("sdm_rho_se", rk["sdm_rho_se"], py_scale["sdm"]["spatial_param_se"], TOL_MLE),
        ("sdm_log_lik", rk["sdm_log_lik"], py_scale["sdm"]["log_lik"], TOL_MLE),
    ]
    details = []
    for name, rv, pv, tol in checks:
        diff = _abs_diff(rv, pv)
        details.append(
            {
                "field": name,
                "rust": float(rv),
                "python": float(pv),
                "abs_diff": diff,
                "tol": tol,
                "pass": bool(diff <= tol),
            }
        )
    failures = [d for d in details if not d["pass"]]
    rust_ms = float(rust_bench["median_ms"])
    py_ms = float(py_scale["median_ms"])

    stage_speedups = {}
    for sk, r_val in rust_bench["stages_median_ms"].items():
        p_val = py_scale["stages_median_ms"].get(sk)
        if p_val is not None and r_val > 0.0:
            stage_speedups[sk] = {
                "rust_ms": float(r_val),
                "python_ms": float(p_val),
                "speedup_x": float(p_val / r_val),
            }

    return len(failures) == 0, {
        "label": "scale_n3108_k6_9999perm",
        "pass": len(failures) == 0,
        "checks": details,
        "failures": failures,
        "rust_median_ms": rust_ms,
        "rust_cold_ms": float(rust_bench["cold_ms"]),
        "python_median_ms": py_ms,
        "speedup_x": float(py_ms / rust_ms) if rust_ms > 0.0 else float("inf"),
        "python_peak_rss_mb": float(py_scale.get("peak_rss_mb", 0.0)),
        "stage_speedups": stage_speedups,
    }


def check_scale_key_estimates(
    rust_key_estimates: dict[str, Any],
    ref_key_estimates: dict[str, Any],
    ref_label: str,
) -> tuple[bool, dict[str, Any]]:
    fields = [
        ("moran_i", TOL_AUTOCORR),
        ("geary_c", TOL_AUTOCORR),
        ("sar_rho", TOL_MLE),
        ("sar_rho_se", TOL_MLE),
        ("sar_log_lik", TOL_MLE),
        ("sar_sigma2_ml", TOL_MLE),
        ("sem_lambda", TOL_MLE),
        ("sem_lambda_se", TOL_MLE),
        ("sem_log_lik", TOL_MLE),
        ("sdm_rho", TOL_MLE),
        ("sdm_rho_se", TOL_MLE),
        ("sdm_log_lik", TOL_MLE),
    ]
    details = []
    for name, tol in fields:
        rv = float(rust_key_estimates[name])
        sv = float(ref_key_estimates[name])
        diff = _abs_diff(rv, sv)
        details.append(
            {
                "field": name,
                "rust": rv,
                ref_label: sv,
                "abs_diff": diff,
                "tol": tol,
                "pass": bool(diff <= tol),
            }
        )
    failures = [d for d in details if not d["pass"]]
    max_auto = max(
        (d["abs_diff"] for d in details if d["tol"] == TOL_AUTOCORR),
        default=0.0,
    )
    max_mle = max(
        (d["abs_diff"] for d in details if d["tol"] == TOL_MLE),
        default=0.0,
    )
    return len(failures) == 0, {
        "pass": len(failures) == 0,
        "checks": len(details),
        "autocorr_max_abs_diff": max_auto,
        "mle_max_abs_diff": max_mle,
        "failures": failures,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "benchmarks" / "data"
    py_results_path = repo_root / "benchmarks" / "python_results.json"
    bench_py = os.environ.get("BENCH_PY", sys.executable)

    rust_bin = find_rust_binary(repo_root)

    # 1. Run Python independent reference oracle & benchmark on parity + parity_queen + scale (+ real).
    subprocess.run(
        [
            bench_py,
            str(repo_root / "benchmarks" / "bench_python.py"),
            "--dataset",
            "all",
            "--data-dir",
            str(data_dir),
            "--output",
            str(py_results_path),
        ],
        check=True,
    )
    py_results = json.loads(py_results_path.read_text(encoding="utf-8"))

    all_pass = True
    reports: dict[str, Any] = {
        "rust_binary": str(rust_bin),
        "bench_python": bench_py,
    }

    # 2. Rust parity on parity.csv (k=6 Haversine k-NN).
    rust_parity, rust_parity_rss = run_rust_with_rss(
        [
            str(rust_bin),
            "parity",
            "--input",
            str(data_dir / "parity.csv"),
            "--k",
            "6",
            "--metric",
            "haversine",
            "--permutations",
            "999",
            "--impacts-draws",
            "1000",
            "--compact",
        ]
    )
    ok_p, rep_p = check_parity_pair(rust_parity, py_results["parity"], "parity_n400_knn6_haversine")
    rep_p["rust_ms"] = float(rust_parity["elapsed_ms"])
    rep_p["python_ms"] = float(py_results["parity"]["timings_ms"]["total_ms"])
    rep_p["speedup_x"] = rep_p["python_ms"] / rep_p["rust_ms"] if rep_p["rust_ms"] > 0 else None
    rep_p["rust_peak_rss_mb"] = rust_parity_rss
    reports["parity"] = rep_p
    all_pass = all_pass and ok_p

    # 3. Rust parity on parity.csv (20x20 Queen contiguity).
    rust_queen, rust_queen_rss = run_rust_with_rss(
        [
            str(rust_bin),
            "parity",
            "--input",
            str(data_dir / "parity.csv"),
            "--grid",
            "20x20",
            "--contiguity",
            "queen",
            "--permutations",
            "999",
            "--impacts-draws",
            "1000",
            "--compact",
        ]
    )
    ok_q, rep_q = check_parity_pair(
        rust_queen, py_results["parity_queen"], "parity_n400_grid20x20_queen"
    )
    rep_q["rust_ms"] = float(rust_queen["elapsed_ms"])
    rep_q["python_ms"] = float(py_results["parity_queen"]["timings_ms"]["total_ms"])
    rep_q["speedup_x"] = rep_q["python_ms"] / rep_q["rust_ms"] if rep_q["rust_ms"] > 0 else None
    rep_q["rust_peak_rss_mb"] = rust_queen_rss
    reports["parity_queen"] = rep_q
    all_pass = all_pass and ok_q

    # 4. Rust scale bench on scale.csv (n=3,108, k=6 Haversine, p=6, 9,999 perms, median of 3).
    rust_scale, rust_scale_rss = run_rust_with_rss(
        [
            str(rust_bin),
            "bench",
            "--input",
            str(data_dir / "scale.csv"),
            "--k",
            "6",
            "--metric",
            "haversine",
            "--permutations",
            "9999",
            "--impacts-draws",
            "1000",
            "--runs",
            "3",
            "--compact",
        ]
    )
    ok_s, rep_s = check_scale_estimates_and_speedup(rust_scale, py_results["scale"])
    rep_s["rust_peak_rss_mb"] = rust_scale_rss
    reports["scale"] = rep_s
    all_pass = all_pass and ok_s

    # 5. Real empirical CDC PLACES + ACS parity check (when present).
    real_csv = data_dir / "real_cdc_places.csv"
    if "real_cdc_places" in py_results and real_csv.exists():
        rust_real, rust_real_rss = run_rust_with_rss(
            [
                str(rust_bin),
                "parity",
                "--input",
                str(real_csv),
                "--y",
                "POV150",
                "--x",
                "NOHSDP,HCOST,CROWD,SNGPNT,BROAD,AGE65",
                "--coords",
                "coord_x,coord_y",
                "--metric",
                "euclidean",
                "--k",
                "6",
                "--permutations",
                "999",
                "--impacts-draws",
                "1000",
                "--compact",
            ]
        )
        ok_r, rep_r = check_parity_pair(
            rust_real,
            py_results["real_cdc_places"],
            "real_cdc_places_acs_tracts",
            exact_impacts=False,
            allow_rel_mle=True,
        )
        rep_r["rust_ms"] = float(rust_real["elapsed_ms"])
        rep_r["python_ms"] = float(py_results["real_cdc_places"]["timings_ms"]["total_ms"])
        rep_r["rust_peak_rss_mb"] = rust_real_rss
        reports["real_cdc_places"] = rep_r
        # Do not let exact k-NN distance ties on integer-FIPS coords break synthetic parity;
        # still report pass/fail clearly.
        all_pass = all_pass and ok_r

    # 6. Optional StataNow 19.5 SE cross-check when benchmarks/stata_results.json exists.
    stata_results_path = repo_root / "benchmarks" / "stata_results.json"
    if stata_results_path.exists():
        st_results = json.loads(stata_results_path.read_text(encoding="utf-8"))
        ok_st_p, rep_st_p = check_parity_pair(
            rust_parity, st_results["parity_metrics"], "rust_vs_stata_parity_knn6"
        )
        ok_st_q, rep_st_q = check_parity_pair(
            rust_queen, st_results["parity_queen_metrics"], "rust_vs_stata_parity_queen"
        )
        bc = st_results.get("stata_builtin_checks", {})
        builtin_checks = []
        if bc:
            pairs = [
                ("regress.log_lik", rust_parity["ols"]["log_lik"], bc["regress_log_lik"], TOL_MLE),
                ("regress.r2", rust_parity["ols"]["r2"], bc["regress_r2"], TOL_MLE),
                (
                    "regress.b0",
                    rust_parity["ols"]["coefficients"][0]["estimate"],
                    bc["regress_b0"],
                    TOL_MLE,
                ),
                (
                    "regress.b1",
                    rust_parity["ols"]["coefficients"][1]["estimate"],
                    bc["regress_b1"],
                    TOL_MLE,
                ),
                (
                    "regress.hc1_se_x1",
                    rust_parity["ols"]["coefficients"][1]["hc1_std_error"],
                    bc["regress_hc1_se1"],
                    TOL_MLE,
                ),
                ("spregress.sar_rho", rust_parity["sar"]["spatial_param"], bc["spregress_sar_rho"], TOL_MLE),
                ("spregress.sar_log_lik", rust_parity["sar"]["log_lik"], bc["spregress_sar_log_lik"], TOL_MLE),
                (
                    "spregress.sar_direct_x1",
                    rust_parity["impacts_sar"]["variables"][0]["direct"]["point"],
                    bc["spregress_sar_direct_x1"],
                    TOL_MLE,
                ),
                (
                    "spregress.sar_indirect_x1",
                    rust_parity["impacts_sar"]["variables"][0]["indirect"]["point"],
                    bc["spregress_sar_indirect_x1"],
                    TOL_MLE,
                ),
                (
                    "spregress.sar_total_x1",
                    rust_parity["impacts_sar"]["variables"][0]["total"]["point"],
                    bc["spregress_sar_total_x1"],
                    TOL_MLE,
                ),
                ("spregress.sem_lambda", rust_parity["sem"]["spatial_param"], bc["spregress_sem_lambda"], TOL_MLE),
                ("spregress.sem_log_lik", rust_parity["sem"]["log_lik"], bc["spregress_sem_log_lik"], TOL_MLE),
                ("spregress.sdm_rho", rust_parity["sdm"]["spatial_param"], bc["spregress_sdm_rho"], TOL_MLE),
                ("spregress.sdm_log_lik", rust_parity["sdm"]["log_lik"], bc["spregress_sdm_log_lik"], TOL_MLE),
            ]
            for fld, rv, sv, tol in pairs:
                diff = _abs_diff(rv, sv)
                builtin_checks.append(
                    {"field": fld, "rust": float(rv), "stata_builtin": float(sv), "abs_diff": diff, "tol": tol, "pass": bool(diff <= tol)}
                )
        ok_st_bi = all(c["pass"] for c in builtin_checks)
        ok_st_scale = True
        rep_st_scale: dict[str, Any] | None = None
        if "scale_key_estimates" in st_results:
            ok_st_scale, rep_st_scale = check_scale_key_estimates(
                rust_scale["key_estimates"], st_results["scale_key_estimates"], "stata"
            )
        reports["stata_parity"] = {
            "parity_knn6": rep_st_p,
            "parity_queen": rep_st_q,
            "scale_n3108": rep_st_scale,
            "stata_builtin_max_abs_diff": max((c["abs_diff"] for c in builtin_checks), default=0.0),
            "stata_builtin_pass": ok_st_bi,
            "stata_scale_ms_median": st_results.get("scale_ms_median"),
            "rust_vs_stata_scale_speedup_x": (
                float(st_results["scale_ms_median"]) / float(rust_scale["median_ms"])
                if st_results.get("scale_ms_median") and rust_scale["median_ms"] > 0
                else None
            ),
        }
        all_pass = all_pass and ok_st_p and ok_st_q and ok_st_bi and ok_st_scale

    # 7. Optional R cross-check when benchmarks/r_results.json exists.
    r_results_path = repo_root / "benchmarks" / "r_results.json"
    if r_results_path.exists():
        r_results = json.loads(r_results_path.read_text(encoding="utf-8"))
        ok_r_p, rep_r_p = check_parity_pair(
            rust_parity, r_results["parity_metrics"], "rust_vs_r_parity_knn6"
        )
        ok_r_scale = True
        rep_r_scale: dict[str, Any] | None = None
        if "scale_key_estimates" in r_results:
            ok_r_scale, rep_r_scale = check_scale_key_estimates(
                rust_scale["key_estimates"], r_results["scale_key_estimates"], "r"
            )
        reports["r_parity"] = {
            "parity_knn6": rep_r_p,
            "scale_n3108": rep_r_scale,
            "r_scale_ms_median": r_results.get("scale_ms_median"),
            "rust_vs_r_scale_speedup_x": (
                float(r_results["scale_ms_median"]) / float(rust_scale["median_ms"])
                if r_results.get("scale_ms_median") and rust_scale["median_ms"] > 0
                else None
            ),
        }
        all_pass = all_pass and ok_r_p and ok_r_scale

    reports["overall_pass"] = all_pass
    print(json.dumps(reports, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
