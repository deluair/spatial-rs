//! Integration tests for the `spatial` CLI binary (`demo`, `estimate`, `parity`, `bench`,
//! `weights`, `autocorr`, `impacts`, `info`, and invalid-argument error exit codes).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use spatial_core::io::{write_coo_csv, CooEdge};
use spatial_core::rng::Xoshiro256PlusPlus;
use spatial_core::{ContiguityType, SpatialWeights, WeightStyle};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(prefix: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("spatial_cli_test_{prefix}_{pid}_{seq}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_spatial")
}

fn write_synthetic_wide_csv(path: &std::path::Path, side: usize, seed: u64) {
    let w = SpatialWeights::grid_contiguity(side, side, ContiguityType::Queen, WeightStyle::Row)
        .expect("grid");
    let n = w.n();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    for _ in 0..n {
        x1.push(rng.next_standard_normal());
        x2.push(rng.next_standard_normal());
    }
    let wx1 = w.spmv(&x1).expect("wx1");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        // Simple spatial pattern without needing matrix solve.
        y.push(1.0 + 1.8 * x1[i] - 0.9 * x2[i] + 0.6 * wx1[i] + 0.4 * rng.next_standard_normal());
    }

    let mut csv = String::from("unit_id,row,col,y,x1,x2\n");
    for r in 0..side {
        for c in 0..side {
            let i = r * side + c;
            csv.push_str(&format!(
                "u{i},{r},{c},{:.8},{:.8},{:.8}\n",
                y[i], x1[i], x2[i]
            ));
        }
    }
    fs::write(path, csv).expect("write csv");
}

#[test]
fn test_cli_help_version_and_info() {
    let help = Command::new(bin_path())
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("SUBCOMMANDS:"));
    assert!(stdout.contains("estimate"));
    assert!(stdout.contains("parity"));
    assert!(stdout.contains("bench"));
    assert!(stdout.contains("demo"));

    let ver = Command::new(bin_path())
        .arg("--version")
        .output()
        .expect("run --version");
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("spatial "));

    let info = Command::new(bin_path())
        .arg("info")
        .output()
        .expect("run info");
    assert!(info.status.success());
    let info_out = String::from_utf8_lossy(&info.stdout);
    assert!(info_out.contains("\"name\": \"spatial-rs\""));
    assert!(info_out.contains("\"dependencies\": \"std-only (zero external crates)\""));
}

#[test]
fn test_cli_demo_text_and_json_output() {
    let dir = temp_dir("demo");
    let json_path = dir.join("demo.json");

    let text_out = Command::new(bin_path())
        .args([
            "demo",
            "--n",
            "36",
            "--permutations",
            "99",
            "--impacts-draws",
            "50",
        ])
        .output()
        .expect("run demo text");
    assert!(
        text_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(stdout.contains("Pure Base Rust Spatial Econometrics Demo"));
    assert!(stdout.contains("Moran's I"));
    assert!(stdout.contains("Geary's C"));
    assert!(stdout.contains("Anselin (1988)"));
    assert!(stdout.contains("LeSage & Pace (2009)"));

    let json_out = Command::new(bin_path())
        .args([
            "demo",
            "--n",
            "36",
            "--permutations",
            "99",
            "--impacts-draws",
            "50",
            "--json",
            "--output",
        ])
        .arg(&json_path)
        .output()
        .expect("run demo json");
    assert!(json_out.status.success());
    let content = fs::read_to_string(&json_path).expect("read demo json");
    assert!(content.contains("\"command\": \"demo\""));
    assert!(content.contains("\"sar\""));
    assert!(content.contains("\"sem\""));
    assert!(content.contains("\"sdm\""));
    assert!(content.contains("\"impacts_sdm\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_estimate_wide_csv_and_external_coo_weights() {
    let dir = temp_dir("estimate");
    let csv_path = dir.join("panel.csv");
    let out_all = dir.join("out_all.json");
    let out_sar = dir.join("out_sar.json");
    let coo_path = dir.join("weights.csv");

    write_synthetic_wide_csv(&csv_path, 5, 101);
    let w_rook = SpatialWeights::grid_contiguity(5, 5, ContiguityType::Rook, WeightStyle::Row)
        .expect("rook");
    let edges: Vec<CooEdge> = w_rook.to_coo_edges();
    write_coo_csv(&coo_path, &edges).expect("write coo");

    let res_all = Command::new(bin_path())
        .args(["estimate", "--input"])
        .arg(&csv_path)
        .args([
            "--grid",
            "5x5",
            "--contiguity",
            "queen",
            "--model",
            "all",
            "--permutations",
            "99",
            "--impacts-draws",
            "50",
            "--threads",
            "2",
            "--output",
        ])
        .arg(&out_all)
        .output()
        .expect("run estimate all");
    assert!(
        res_all.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&res_all.stderr)
    );
    let json_all = fs::read_to_string(&out_all).expect("read out_all");
    assert!(json_all.contains("\"command\": \"estimate\""));
    assert!(json_all.contains("\"moran_i\""));
    assert!(json_all.contains("\"anselin_lm\""));
    assert!(json_all.contains("\"sar\""));
    assert!(json_all.contains("\"sem\""));
    assert!(json_all.contains("\"sdm\""));
    assert!(json_all.contains("\"nested_tests\""));

    let res_sar = Command::new(bin_path())
        .args(["estimate", "--input"])
        .arg(&csv_path)
        .arg("--weights")
        .arg(&coo_path)
        .args([
            "--model",
            "sar",
            "--y",
            "y",
            "--x",
            "x1,x2",
            "--permutations",
            "49",
            "--impacts-draws",
            "40",
            "--compact",
            "--output",
        ])
        .arg(&out_sar)
        .output()
        .expect("run estimate sar");
    assert!(
        res_sar.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&res_sar.stderr)
    );
    let json_sar = fs::read_to_string(&out_sar).expect("read out_sar");
    assert!(!json_sar.contains('\n') || json_sar.trim_end().lines().count() == 1);
    assert!(json_sar.contains("\"kind\":\"SAR\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_estimate_cdc_places_long_schema() {
    let dir = temp_dir("cdc_long");
    let csv_path = dir.join("cdc_long.csv");
    let out_path = dir.join("cdc_out.json");

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4242);
    let mut csv = String::from("county_fips,tract_fips,measure_id,data_value,total_population\n");
    for i in 0..24 {
        let tract_fips = format!("01001{:06}", 100 + i);
        let nohsdp = 8.0 + 12.0 * rng.next_f64();
        let hcost = 18.0 + 15.0 * rng.next_f64();
        let unemp = 3.0 + 6.0 * rng.next_f64();
        let pov = 4.0 + 0.6 * nohsdp + 0.3 * hcost + 0.4 * unemp + rng.next_standard_normal();
        let pop = 2000 + i * 50;
        for (m, v) in [
            ("POV150", pov),
            ("NOHSDP", nohsdp),
            ("HCOST", hcost),
            ("UNEMP", unemp),
        ] {
            csv.push_str(&format!("01001,{tract_fips},{m},{v:.4},{pop}\n"));
        }
    }
    fs::write(&csv_path, csv).expect("write cdc long");

    let out = Command::new(bin_path())
        .args(["estimate", "--input"])
        .arg(&csv_path)
        .args([
            "--y",
            "POV150",
            "--x",
            "NOHSDP,HCOST,UNEMP",
            "--k",
            "4",
            "--model",
            "sar",
            "--permutations",
            "49",
            "--impacts-draws",
            "40",
            "--output",
        ])
        .arg(&out_path)
        .output()
        .expect("run estimate cdc long");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = fs::read_to_string(&out_path).expect("read cdc out");
    assert!(json.contains("\"source_format\": \"cdc-places-acs-long-pivoted\""));
    assert!(json.contains("\"n\": 24"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_parity_and_bench_subcommands() {
    let dir = temp_dir("parity_bench");
    let csv_path = dir.join("grid_6x6.csv");
    let parity_out = dir.join("parity.json");
    let bench_out = dir.join("bench.json");

    write_synthetic_wide_csv(&csv_path, 6, 707);

    let parity = Command::new(bin_path())
        .args(["parity", "--input"])
        .arg(&csv_path)
        .args([
            "--grid",
            "6x6",
            "--contiguity",
            "queen",
            "--permutations",
            "99",
            "--impacts-draws",
            "50",
            "--output",
        ])
        .arg(&parity_out)
        .output()
        .expect("run parity");
    assert!(
        parity.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&parity.stderr)
    );
    let p_json = fs::read_to_string(&parity_out).expect("read parity");
    assert!(p_json.contains("\"command\": \"parity\""));
    assert!(p_json.contains("\"spectral_bounds\""));
    assert!(p_json.contains("\"lisa\""));
    assert!(p_json.contains("\"getis_ord_gi_star\""));
    assert!(p_json.contains("\"impacts_sar\""));
    assert!(p_json.contains("\"impacts_sdm\""));

    let bench = Command::new(bin_path())
        .args(["bench", "--input"])
        .arg(&csv_path)
        .args([
            "--k",
            "5",
            "--runs",
            "2",
            "--permutations",
            "99",
            "--impacts-draws",
            "50",
            "--threads",
            "2",
            "--output",
        ])
        .arg(&bench_out)
        .output()
        .expect("run bench");
    assert!(
        bench.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let b_json = fs::read_to_string(&bench_out).expect("read bench");
    assert!(b_json.contains("\"command\": \"bench\""));
    assert!(b_json.contains("\"cold_ms\""));
    assert!(b_json.contains("\"warm_runs_ms\""));
    assert!(b_json.contains("\"median_ms\""));
    assert!(b_json.contains("\"stages_median_ms\""));
    assert!(b_json.contains("\"key_estimates\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_weights_autocorr_and_impacts_subcommands() {
    let dir = temp_dir("subcmds");
    let csv_path = dir.join("data.csv");
    let coo_export = dir.join("exported_coo.csv");
    write_synthetic_wide_csv(&csv_path, 5, 808);

    let w_out = Command::new(bin_path())
        .args(["weights", "--input"])
        .arg(&csv_path)
        .args(["--k", "4", "--export-coo"])
        .arg(&coo_export)
        .output()
        .expect("run weights");
    assert!(w_out.status.success());
    assert!(String::from_utf8_lossy(&w_out.stdout).contains("\"command\": \"weights\""));
    assert!(coo_export.exists());

    let ac_out = Command::new(bin_path())
        .args(["autocorr", "--input"])
        .arg(&csv_path)
        .args(["--grid", "5x5", "--permutations", "99"])
        .output()
        .expect("run autocorr");
    assert!(ac_out.status.success());
    let ac_str = String::from_utf8_lossy(&ac_out.stdout);
    assert!(ac_str.contains("\"command\": \"autocorr\""));
    assert!(ac_str.contains("\"moran_i\""));
    assert!(ac_str.contains("\"geary_c\""));

    let imp_out = Command::new(bin_path())
        .args(["impacts", "--input"])
        .arg(&csv_path)
        .args(["--grid", "5x5", "--model", "sdm", "--impacts-draws", "40"])
        .output()
        .expect("run impacts");
    assert!(imp_out.status.success());
    let imp_str = String::from_utf8_lossy(&imp_out.stdout);
    assert!(imp_str.contains("\"command\": \"impacts\""));
    assert!(imp_str.contains("\"impacts\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_invalid_arguments_return_nonzero_exit_codes() {
    let dir = temp_dir("invalid");
    let csv_path = dir.join("valid.csv");
    let bad_csv = dir.join("bad.csv");
    write_synthetic_wide_csv(&csv_path, 5, 909);
    fs::write(&bad_csv, "y,x1\n1.0,2.0\n3.0\n").expect("write bad csv");

    let cases: Vec<Vec<String>> = vec![
        vec!["unknown-cmd".to_string()],
        vec!["estimate".to_string()], // missing --input
        vec!["parity".to_string()],   // missing --input
        vec!["bench".to_string()],    // missing --input
        vec!["weights".to_string()],  // missing --input
        vec!["autocorr".to_string()], // missing --input
        vec!["impacts".to_string()],  // missing --input
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            csv_path.display().to_string(),
            "--bogus-flag".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            csv_path.display().to_string(),
            "--threads".to_string(),
            "0".to_string(),
        ],
        vec![
            "bench".to_string(),
            "--input".to_string(),
            csv_path.display().to_string(),
            "--runs".to_string(),
            "0".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            csv_path.display().to_string(),
            "--model".to_string(),
            "garch".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            csv_path.display().to_string(),
            "--grid".to_string(),
            "badgrid".to_string(),
        ],
        vec![
            "impacts".to_string(),
            "--input".to_string(),
            csv_path.display().to_string(),
            "--model".to_string(),
            "sem".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            dir.join("does_not_exist.csv").display().to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            bad_csv.display().to_string(),
        ],
    ];

    for args in cases {
        let out = Command::new(bin_path())
            .args(&args)
            .output()
            .expect("spawn cli");
        assert!(
            !out.status.success(),
            "expected non-zero exit code for args {:?}, got success",
            args
        );
        assert!(
            !out.stderr.is_empty(),
            "expected diagnostic on stderr for args {:?}",
            args
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
