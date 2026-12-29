//! Zero-dependency production command-line interface for `spatial-rs`.
//!
//! Subcommands:
//! - `estimate` : Estimate spatial autocorrelation, Anselin LM tests, SAR/SEM/SDM MLE, and impacts on CSV data
//! - `parity`   : Run exact-precision parity suite (1e-10 autocorr, 1e-7 MLE) and write machine-readable JSON
//! - `bench`    : Run cold + warm end-to-end timing benchmarks with per-stage breakdowns
//! - `demo`     : Run self-contained synthetic 20x20 Queen spatial econometrics demonstration
//! - `weights`  : Build, summarize, and optionally export CSR spatial weights matrices
//! - `autocorr` : Compute Global Moran's I, Geary's C, LISA, and Getis-Ord Gi*
//! - `fit`      : Estimate a specific spatial model (`sar`, `sem`, `sdm`, or `all`)
//! - `impacts`  : Fit SAR/SDM and compute LeSage-Pace Monte Carlo direct/indirect/total impacts
//! - `info`     : Print build metadata and supported estimators as JSON

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use spatial_core::io::{
    read_coo_csv, read_csv, read_gal, read_gwt, write_coo_csv, CsvStreamReader, CsvTable, JsonValue,
};
use spatial_core::linalg::DenseMatrix;
use spatial_core::rng::Xoshiro256PlusPlus;
use spatial_core::{
    anselin_lm_diagnostics, common_factor_lr_test, compute_impacts, fit_ols, fit_sar_mle,
    fit_sdm_mle, fit_sem_mle, geary_c, getis_ord_g, local_moran, moran_i, moran_i_ols_residuals,
    sdm_vs_sar_lr_test, wald_durbin_test, AnselinLmDiagnostics, CoefficientEstimate,
    ContiguityType, CovarianceMethod, DistanceMetric, FillOrdering, GearyResult, GetisOrdConfig,
    GetisOrdPermMode, GetisOrdResult, GridNodeSpacing, ImpactComponentStats, ImpactTraceMethod,
    ImpactsConfig, ImpactsResult, IslandPolicy, LisaConfig, LisaQuadrant, LocalMoranResult,
    LocalMoranScaling, LocalMoranVarianceMode, LogDetEngine, LogDetMethod, MoranResult,
    MultiplicityAdjustment, OlsFit, OlsResidualMoranResult, PermutationConfig, SelfWeightPolicy,
    SpatialError, SpatialMleConfig, SpatialMleResult, SpatialModelKind, SpatialResult,
    SpatialWeights, TestStatistic, VariableImpact, WeightStyle, WeightSummary,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> SpatialResult<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("spatial {VERSION}");
            Ok(())
        }
        "info" => cmd_info(),
        "demo" => cmd_demo(rest),
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "weights" => cmd_weights(rest),
        "autocorr" => cmd_autocorr(rest),
        "fit" => cmd_estimate(rest),
        "impacts" => cmd_impacts(rest),
        other => Err(SpatialError::InvalidParameter {
            name: "subcommand",
            detail: format!("unknown subcommand '{other}' (run `spatial --help`)"),
        }),
    }
}

fn print_usage() {
    println!(
        "\
spatial {VERSION} — Spatial Econometrics in Pure Base Rust

USAGE:
    spatial <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    estimate    Run spatial diagnostics, SAR/SEM/SDM MLE & LeSage-Pace impacts on CSV data
    parity      Run exact-precision parity suite on parity CSV and emit machine-readable JSON
    bench       Run cold + warm end-to-end timing benchmark on CSV data
    demo        Run self-contained synthetic 20x20 spatial econometrics example
    weights     Build, summarize, and optionally export CSR spatial weights matrices
    autocorr    Run Global Moran's I, Geary's C, LISA, and Getis-Ord Gi*
    fit         Alias for `estimate` (use `--model sar|sem|sdm|all`)
    impacts     Estimate SAR/SDM and compute LeSage-Pace direct/indirect/total impacts
    info        Print build and supported estimator metadata as JSON
    help        Print this usage message
    version     Print version string

COMMON OPTIONS:
    --input <path>              Input CSV file (wide panel or CDC PLACES+ACS long CSV)
    --output <path>             Write JSON output to file (also prints to stdout)
    --threads <N>               Worker thread count (default: available parallelism)
    --model <sar|sem|sdm|all>   Model(s) to estimate (default: all)
    --y <col>                   Dependent variable column name (auto-detected if omitted)
    --x <c1,c2,...>             Comma-separated covariate column names (auto-detected if omitted)
    --coords <c1,c2>            Comma-separated coordinate column names (auto-detected if omitted)
    --weights <path>            External spatial weights file (.gal, .gwt, or COO .csv)
    --grid <R>x<C>              Regular lattice dimensions for Queen/Rook contiguity
    --contiguity <queen|rook>   Lattice contiguity type (default: queen)
    --k <usize>                 Number of nearest neighbors for k-NN weights (default: 6)
    --metric <euclidean|haversine> Distance metric for k-NN (auto-selected from coords)
    --style <row|binary|global|var> Weight standardization style (default: row)
    --logdet <pace-barry|sparse-lu|eigen|mc> Log-determinant backend
    --cov <fisher|hutchinson|fdhess|qmle> Asymptotic covariance method
    --permutations <M>          Permutation count for autocorr inference (default: 999 / 9999)
    --impacts-draws <B>         Monte Carlo draws for LeSage-Pace impacts (default: 1000)
    --runs <R>                  Number of warm timing runs in `bench` (default: 3)
    --seed <u64>                Deterministic RNG seed (default: 42)
    --no-intercept              Do not prepend an automatic intercept column
    --compact                   Emit compact single-line JSON instead of pretty JSON"
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelSelection {
    Sar,
    Sem,
    Sdm,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogDetChoice {
    Auto,
    PaceBarry,
    SparseLu,
    ExactEigen,
    MonteCarlo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CovChoice {
    ExpectedFisherExact,
    ExpectedFisherHutchinson,
    ObservedFdHess,
    QmleSandwich,
}

#[derive(Debug, Clone)]
struct CliOptions {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    export_coo: Option<PathBuf>,
    threads: Option<usize>,
    model: ModelSelection,
    y_col: Option<String>,
    x_cols: Option<Vec<String>>,
    coord_cols: Option<(String, String)>,
    weights_path: Option<PathBuf>,
    grid: Option<(usize, usize)>,
    contiguity: ContiguityType,
    contiguity_explicit: bool,
    k: usize,
    metric: Option<DistanceMetric>,
    style: WeightStyle,
    logdet: LogDetChoice,
    cov: CovChoice,
    permutations: Option<usize>,
    impacts_draws: usize,
    runs: usize,
    seed: u64,
    no_intercept: bool,
    compact_json: bool,
    json_flag: bool,
    demo_n: usize,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            export_coo: None,
            threads: None,
            model: ModelSelection::All,
            y_col: None,
            x_cols: None,
            coord_cols: None,
            weights_path: None,
            grid: None,
            contiguity: ContiguityType::Queen,
            contiguity_explicit: false,
            k: 6,
            metric: None,
            style: WeightStyle::Row,
            logdet: LogDetChoice::Auto,
            cov: CovChoice::ExpectedFisherExact,
            permutations: None,
            impacts_draws: 1_000,
            runs: 3,
            seed: 42,
            no_intercept: false,
            compact_json: false,
            json_flag: false,
            demo_n: 400,
        }
    }
}

fn parse_options(args: &[String]) -> SpatialResult<CliOptions> {
    let mut opts = CliOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline_val) = match raw.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (raw, None),
        };
        let mut take_val = |name: &'static str| -> SpatialResult<String> {
            if let Some(v) = inline_val {
                Ok(v.to_string())
            } else {
                i += 1;
                args.get(i)
                    .cloned()
                    .ok_or_else(|| SpatialError::InvalidParameter {
                        name,
                        detail: format!("missing value for option '{flag}'"),
                    })
            }
        };

        match flag {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "-i" | "--input" => {
                opts.input = Some(PathBuf::from(take_val("input")?));
            }
            "-o" | "--output" => {
                opts.output = Some(PathBuf::from(take_val("output")?));
            }
            "--export-coo" => {
                opts.export_coo = Some(PathBuf::from(take_val("export-coo")?));
            }
            "-t" | "--threads" => {
                let s = take_val("threads")?;
                let t = s
                    .parse::<usize>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "threads",
                        detail: format!("invalid thread count '{s}'"),
                    })?;
                if t == 0 {
                    return Err(SpatialError::InvalidParameter {
                        name: "threads",
                        detail: "threads must be >= 1".to_string(),
                    });
                }
                opts.threads = Some(t);
            }
            "-m" | "--model" => {
                let s = take_val("model")?.to_ascii_lowercase();
                opts.model = match s.as_str() {
                    "sar" | "lag" => ModelSelection::Sar,
                    "sem" | "error" => ModelSelection::Sem,
                    "sdm" | "durbin" => ModelSelection::Sdm,
                    "all" => ModelSelection::All,
                    _ => {
                        return Err(SpatialError::InvalidParameter {
                            name: "model",
                            detail: format!("expected sar|sem|sdm|all, got '{s}'"),
                        });
                    }
                };
            }
            "--y" => {
                opts.y_col = Some(take_val("y")?);
            }
            "--x" => {
                let s = take_val("x")?;
                let cols: Vec<String> = s
                    .split(',')
                    .map(|c| c.trim().to_string())
                    .filter(|c| !c.is_empty())
                    .collect();
                if cols.is_empty() {
                    return Err(SpatialError::InvalidParameter {
                        name: "x",
                        detail: "expected comma-separated covariate column names".to_string(),
                    });
                }
                opts.x_cols = Some(cols);
            }
            "--coords" => {
                let s = take_val("coords")?;
                let parts: Vec<&str> = s.split(',').map(str::trim).collect();
                if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
                    return Err(SpatialError::InvalidParameter {
                        name: "coords",
                        detail: format!("expected two comma-separated column names, got '{s}'"),
                    });
                }
                opts.coord_cols = Some((parts[0].to_string(), parts[1].to_string()));
            }
            "-w" | "--weights" => {
                opts.weights_path = Some(PathBuf::from(take_val("weights")?));
            }
            "--grid" => {
                let s = take_val("grid")?.to_ascii_lowercase();
                let parts: Vec<&str> = s.split('x').collect();
                if parts.len() != 2 {
                    return Err(SpatialError::InvalidParameter {
                        name: "grid",
                        detail: format!("expected <rows>x<cols> (e.g., 20x20), got '{s}'"),
                    });
                }
                let r = parts[0]
                    .parse::<usize>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "grid",
                        detail: format!("invalid grid rows '{}'", parts[0]),
                    })?;
                let c = parts[1]
                    .parse::<usize>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "grid",
                        detail: format!("invalid grid cols '{}'", parts[1]),
                    })?;
                opts.grid = Some((r, c));
            }
            "--contiguity" => {
                let s = take_val("contiguity")?.to_ascii_lowercase();
                opts.contiguity = match s.as_str() {
                    "queen" => ContiguityType::Queen,
                    "rook" => ContiguityType::Rook,
                    _ => {
                        return Err(SpatialError::InvalidParameter {
                            name: "contiguity",
                            detail: format!("expected queen|rook, got '{s}'"),
                        });
                    }
                };
                opts.contiguity_explicit = true;
            }
            "-k" | "--k" => {
                let s = take_val("k")?;
                opts.k = s
                    .parse::<usize>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "k",
                        detail: format!("invalid k-NN neighbor count '{s}'"),
                    })?;
            }
            "--metric" => {
                let s = take_val("metric")?.to_ascii_lowercase();
                opts.metric = Some(match s.as_str() {
                    "euclidean" | "euclid" => DistanceMetric::Euclidean,
                    "haversine" | "haversine-km" | "km" => DistanceMetric::HaversineKm,
                    _ => {
                        return Err(SpatialError::InvalidParameter {
                            name: "metric",
                            detail: format!("expected euclidean|haversine, got '{s}'"),
                        });
                    }
                });
            }
            "--style" => {
                let s = take_val("style")?.to_ascii_lowercase();
                opts.style = match s.as_str() {
                    "row" | "w" => WeightStyle::Row,
                    "binary" | "b" => WeightStyle::Binary,
                    "global" | "c" => WeightStyle::GlobalSum,
                    "var" | "s" => WeightStyle::VarianceStabilizing,
                    "ds" | "doubly-stochastic" => WeightStyle::DoublyStochastic {
                        max_iter: 500,
                        tol: 1e-10,
                    },
                    _ => {
                        return Err(SpatialError::InvalidParameter {
                            name: "style",
                            detail: format!("expected row|binary|global|var|ds, got '{s}'"),
                        });
                    }
                };
            }
            "--logdet" => {
                let s = take_val("logdet")?.to_ascii_lowercase();
                opts.logdet = match s.as_str() {
                    "auto" => LogDetChoice::Auto,
                    "pace-barry" | "pacebarry" | "grid" => LogDetChoice::PaceBarry,
                    "sparse-lu" | "sparselu" | "lu" => LogDetChoice::SparseLu,
                    "eigen" | "exact-eigen" | "ord" => LogDetChoice::ExactEigen,
                    "mc" | "monte-carlo" => LogDetChoice::MonteCarlo,
                    _ => {
                        return Err(SpatialError::InvalidParameter {
                            name: "logdet",
                            detail: format!(
                                "expected auto|pace-barry|sparse-lu|eigen|mc, got '{s}'"
                            ),
                        });
                    }
                };
            }
            "--cov" => {
                let s = take_val("cov")?.to_ascii_lowercase();
                opts.cov = match s.as_str() {
                    "fisher" | "exact" => CovChoice::ExpectedFisherExact,
                    "hutchinson" | "hutch" => CovChoice::ExpectedFisherHutchinson,
                    "fdhess" | "hessian" => CovChoice::ObservedFdHess,
                    "qmle" | "sandwich" => CovChoice::QmleSandwich,
                    _ => {
                        return Err(SpatialError::InvalidParameter {
                            name: "cov",
                            detail: format!("expected fisher|hutchinson|fdhess|qmle, got '{s}'"),
                        });
                    }
                };
            }
            "-p" | "--permutations" => {
                let s = take_val("permutations")?;
                let m = s
                    .parse::<usize>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "permutations",
                        detail: format!("invalid permutation count '{s}'"),
                    })?;
                opts.permutations = Some(m);
            }
            "--impacts-draws" => {
                let s = take_val("impacts-draws")?;
                opts.impacts_draws =
                    s.parse::<usize>()
                        .map_err(|_| SpatialError::InvalidParameter {
                            name: "impacts-draws",
                            detail: format!("invalid impacts draw count '{s}'"),
                        })?;
            }
            "-r" | "--runs" => {
                let s = take_val("runs")?;
                let r = s
                    .parse::<usize>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "runs",
                        detail: format!("invalid runs count '{s}'"),
                    })?;
                if r == 0 {
                    return Err(SpatialError::InvalidParameter {
                        name: "runs",
                        detail: "runs must be >= 1".to_string(),
                    });
                }
                opts.runs = r;
            }
            "-s" | "--seed" => {
                let s = take_val("seed")?;
                opts.seed = s
                    .parse::<u64>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "seed",
                        detail: format!("invalid u64 seed '{s}'"),
                    })?;
            }
            "--n" => {
                let s = take_val("n")?;
                opts.demo_n = s
                    .parse::<usize>()
                    .map_err(|_| SpatialError::InvalidParameter {
                        name: "n",
                        detail: format!("invalid n '{s}'"),
                    })?;
            }
            "--no-intercept" => {
                opts.no_intercept = true;
            }
            "--compact" => {
                opts.compact_json = true;
            }
            "--json" => {
                opts.json_flag = true;
            }
            other => {
                return Err(SpatialError::InvalidParameter {
                    name: "option",
                    detail: format!("unrecognized option '{other}' (run `spatial --help`)"),
                });
            }
        }
        i += 1;
    }
    Ok(opts)
}

struct LoadedDataset {
    n: usize,
    y_name: String,
    y: Vec<f64>,
    x_names: Vec<String>,
    x: DenseMatrix,
    coords: Option<Vec<[f64; 2]>>,
    default_metric: DistanceMetric,
    source_format: String,
}

fn load_dataset(path: &Path, opts: &CliOptions) -> SpatialResult<LoadedDataset> {
    // Peek headers via CsvStreamReader to detect CDC PLACES + ACS long schema without huge overhead.
    let stream = CsvStreamReader::from_path(path)?;
    let headers: Vec<String> = stream.headers().to_vec();
    let has_col = |name: &str| headers.iter().any(|h| h.eq_ignore_ascii_case(name));

    if has_col("county_fips")
        && has_col("tract_fips")
        && has_col("measure_id")
        && has_col("data_value")
    {
        return load_cdc_places_long_csv(path, opts);
    }

    let table = read_csv(path)?;
    load_wide_csv(&table, opts)
}

fn load_cdc_places_long_csv(path: &Path, opts: &CliOptions) -> SpatialResult<LoadedDataset> {
    let mut reader = CsvStreamReader::from_path(path)?;
    let headers = reader.headers().to_vec();
    let col_tract = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case("tract_fips"))
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "missing tract_fips column".to_string(),
        })?;
    let col_measure = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case("measure_id"))
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "missing measure_id column".to_string(),
        })?;
    let col_val = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case("data_value"))
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "missing data_value column".to_string(),
        })?;
    let col_pop = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case("total_population"));

    let y_measure = opts
        .y_col
        .clone()
        .unwrap_or_else(|| "POV150".to_string())
        .to_ascii_uppercase();
    let x_measures: Vec<String> = match &opts.x_cols {
        Some(cols) => cols.iter().map(|s| s.to_ascii_uppercase()).collect(),
        None => vec![
            "NOHSDP".to_string(),
            "HCOST".to_string(),
            "CROWD".to_string(),
            "SNGPNT".to_string(),
            "BROAD".to_string(),
            "AGE65".to_string(),
            "REMNRTY".to_string(),
            "UNEMP".to_string(),
        ]
        .into_iter()
        .filter(|m| m != &y_measure)
        .collect(),
    };

    let mut needed: Vec<String> = Vec::with_capacity(1 + x_measures.len());
    needed.push(y_measure.clone());
    needed.extend(x_measures.iter().cloned());

    let mut tracts: BTreeMap<String, (Vec<Option<f64>>, Option<f64>)> = BTreeMap::new();
    while let Some(row) = reader.next_record()? {
        let m_id = row[col_measure].trim().to_ascii_uppercase();
        let Some(slot) = needed.iter().position(|m| m == &m_id) else {
            continue;
        };
        let Ok(val) = row[col_val].trim().parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let tract_key = row[col_tract].trim().to_string();
        let entry = tracts
            .entry(tract_key)
            .or_insert_with(|| (vec![None; needed.len()], None));
        entry.0[slot] = Some(val);
        if let Some(cp) = col_pop {
            if entry.1.is_none() {
                if let Ok(pop) = row[cp].trim().parse::<f64>() {
                    if pop.is_finite() && pop > 0.0 {
                        entry.1 = Some(pop.ln());
                    }
                }
            }
        }
    }

    let mut y = Vec::new();
    let mut coords = Vec::new();
    let add_intercept = !opts.no_intercept;
    let p_cov = x_measures.len();
    let ncols = p_cov + usize::from(add_intercept);
    let mut x_data = Vec::new();

    for (tract_fips, (vals, _log_pop)) in tracts {
        if vals.iter().any(Option::is_none) {
            continue;
        }
        let Ok(fips_num) = tract_fips.parse::<u64>() else {
            continue;
        };
        // 11-digit tract FIPS: SS (state) + CCC (county) + TTTTTT (tract)
        let state_code = (fips_num / 1_000_000_000) as f64;
        let county_code = ((fips_num / 1_000_000) % 1_000) as f64;
        let tract_code = (fips_num % 1_000_000) as f64;

        let Some(yv) = vals[0] else {
            continue;
        };
        y.push(yv);
        if add_intercept {
            x_data.push(1.0);
        }
        for v_opt in vals.iter().skip(1) {
            if let Some(xv) = *v_opt {
                x_data.push(xv);
            }
        }
        coords.push([state_code * 100.0 + county_code * 0.1, tract_code * 1e-4]);
    }

    let n = y.len();
    if n < ncols + 3 {
        return Err(SpatialError::InsufficientSampleSize {
            required: ncols + 3,
            actual: n,
            context: "cli::load_cdc_places_long_csv",
        });
    }

    let mut x_names = Vec::with_capacity(ncols);
    if add_intercept {
        x_names.push("intercept".to_string());
    }
    x_names.extend(x_measures);

    let x = DenseMatrix::from_vec(n, ncols, x_data)?;
    Ok(LoadedDataset {
        n,
        y_name: y_measure,
        y,
        x_names,
        x,
        coords: Some(coords),
        default_metric: DistanceMetric::Euclidean,
        source_format: "cdc-places-acs-long-pivoted".to_string(),
    })
}

fn is_numeric_column(table: &CsvTable, col_idx: usize) -> bool {
    if table.rows.is_empty() {
        return false;
    }
    for row in &table.rows {
        let Some(raw) = row.get(col_idx) else {
            return false;
        };
        let Ok(v) = raw.trim().parse::<f64>() else {
            return false;
        };
        if !v.is_finite() {
            return false;
        }
    }
    true
}

fn is_identifier_header(name: &str) -> bool {
    let lo = name.trim().to_ascii_lowercase();
    matches!(
        lo.as_str(),
        "id" | "unit_id"
            | "obs"
            | "obs_id"
            | "index"
            | "fips"
            | "county_fips"
            | "tract_fips"
            | "state_fips"
            | "geoid"
            | "name"
            | "county"
            | "county_name"
            | "state"
            | "state_abbr"
            | "state_desc"
            | "year"
            | "period"
            | "acs_period"
    )
}

fn detect_coord_columns(table: &CsvTable) -> Option<(usize, usize, DistanceMetric)> {
    let find_ci = |target: &str| {
        table
            .headers
            .iter()
            .position(|h| h.trim().eq_ignore_ascii_case(target))
    };

    let lat_lon_pairs = [
        ("lat", "lon"),
        ("latitude", "longitude"),
        ("lat_deg", "lon_deg"),
        ("centroid_lat", "centroid_lon"),
    ];
    for (la, lo) in lat_lon_pairs {
        if let (Some(ia), Some(io)) = (find_ci(la), find_ci(lo)) {
            if is_numeric_column(table, ia) && is_numeric_column(table, io) {
                return Some((ia, io, DistanceMetric::HaversineKm));
            }
        }
    }

    let euclid_pairs = [
        ("coord_x", "coord_y"),
        ("x_coord", "y_coord"),
        ("xcoord", "ycoord"),
        ("easting", "northing"),
        ("px", "py"),
        ("grid_row", "grid_col"),
        ("row", "col"),
    ];
    for (a, b) in euclid_pairs {
        if let (Some(ia), Some(ib)) = (find_ci(a), find_ci(b)) {
            if is_numeric_column(table, ia) && is_numeric_column(table, ib) {
                return Some((ia, ib, DistanceMetric::Euclidean));
            }
        }
    }

    None
}

fn load_wide_csv(table: &CsvTable, opts: &CliOptions) -> SpatialResult<LoadedDataset> {
    let n = table.nrows();
    if n < 4 {
        return Err(SpatialError::InsufficientSampleSize {
            required: 4,
            actual: n,
            context: "cli::load_wide_csv",
        });
    }

    // 1. Resolve coordinates.
    let (coord_indices, default_metric) = if let Some((ref c0, ref c1)) = opts.coord_cols {
        let i0 = table
            .column_index(c0)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "coords",
                detail: format!("coordinate column '{c0}' not found"),
            })?;
        let i1 = table
            .column_index(c1)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "coords",
                detail: format!("coordinate column '{c1}' not found"),
            })?;
        let metric =
            if c0.to_ascii_lowercase().contains("lat") || c1.to_ascii_lowercase().contains("lon") {
                DistanceMetric::HaversineKm
            } else {
                DistanceMetric::Euclidean
            };
        (Some((i0, i1)), metric)
    } else if let Some((i0, i1, metric)) = detect_coord_columns(table) {
        (Some((i0, i1)), metric)
    } else {
        (None, DistanceMetric::Euclidean)
    };

    let coords = if let Some((i0, i1)) = coord_indices {
        let c0 = table.extract_f64_column(&table.headers[i0])?;
        let c1 = table.extract_f64_column(&table.headers[i1])?;
        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            pts.push([c0[i], c1[i]]);
        }
        Some(pts)
    } else {
        None
    };

    let is_coord_idx = |idx: usize| coord_indices.is_some_and(|(a, b)| idx == a || idx == b);

    // 2. Resolve dependent variable y.
    let y_idx = if let Some(ref y_name) = opts.y_col {
        table
            .column_index(y_name)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "y",
                detail: format!("dependent column '{y_name}' not found in CSV"),
            })?
    } else {
        let preferred = [
            "y",
            "target",
            "dep",
            "outcome",
            "dependent",
            "pov150",
            "le_birth_yr",
        ];
        let mut found = None;
        for cand in preferred {
            if let Some(idx) = table
                .headers
                .iter()
                .position(|h| h.trim().eq_ignore_ascii_case(cand))
            {
                if !is_coord_idx(idx) && is_numeric_column(table, idx) {
                    found = Some(idx);
                    break;
                }
            }
        }
        match found {
            Some(idx) => idx,
            None => (0..table.ncols())
                .find(|&idx| {
                    !is_coord_idx(idx)
                        && !is_identifier_header(&table.headers[idx])
                        && is_numeric_column(table, idx)
                })
                .ok_or_else(|| SpatialError::InvalidParameter {
                    name: "y",
                    detail: "could not auto-detect numeric dependent variable column; specify --y"
                        .to_string(),
                })?,
        }
    };

    let y_name = table.headers[y_idx].clone();
    let y = table.extract_f64_column(&y_name)?;

    // 3. Resolve covariates X.
    let x_col_names_raw: Vec<String> = if let Some(ref cols) = opts.x_cols {
        cols.clone()
    } else {
        let mut auto = Vec::new();
        for idx in 0..table.ncols() {
            if idx == y_idx || is_coord_idx(idx) || is_identifier_header(&table.headers[idx]) {
                continue;
            }
            if is_numeric_column(table, idx) {
                auto.push(table.headers[idx].clone());
            }
        }
        auto
    };

    if x_col_names_raw.is_empty() && opts.no_intercept {
        return Err(SpatialError::InvalidParameter {
            name: "x",
            detail: "no covariate columns found and --no-intercept was set".to_string(),
        });
    }

    // Check if an explicit constant/intercept column is already present in x_col_names_raw.
    let mut has_constant_col = false;
    for col_name in &x_col_names_raw {
        let vals = table.extract_f64_column(col_name)?;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in &vals {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let scale = 1.0 + min_v.abs().max(max_v.abs());
        if (max_v - min_v) <= 1e-12 * scale {
            has_constant_col = true;
            break;
        }
    }

    let add_intercept = !opts.no_intercept && !has_constant_col;
    let x_refs: Vec<&str> = x_col_names_raw.iter().map(String::as_str).collect();
    let (x, x_names) = table.extract_design_matrix(&x_refs, add_intercept)?;

    Ok(LoadedDataset {
        n,
        y_name,
        y,
        x_names,
        x,
        coords,
        default_metric,
        source_format: "wide-csv".to_string(),
    })
}

fn detect_integer_grid(coords: &[[f64; 2]]) -> Option<(usize, usize)> {
    let n = coords.len();
    if n < 4 {
        return None;
    }
    let mut max_r = 0usize;
    let mut max_c = 0usize;
    for &[r, c] in coords {
        if r < 0.0 || c < 0.0 || (r - r.round()).abs() > 1e-9 || (c - c.round()).abs() > 1e-9 {
            return None;
        }
        max_r = max_r.max(r.round() as usize);
        max_c = max_c.max(c.round() as usize);
    }
    let rows = max_r + 1;
    let cols = max_c + 1;
    if rows.checked_mul(cols) != Some(n) {
        return None;
    }
    // Verify row-major lattice ordering (index == r * cols + c).
    for (idx, &[r, c]) in coords.iter().enumerate() {
        let ri = r.round() as usize;
        let ci = c.round() as usize;
        if ri * cols + ci != idx {
            return None;
        }
    }
    Some((rows, cols))
}

fn build_weights(ds: &LoadedDataset, opts: &CliOptions) -> SpatialResult<(SpatialWeights, String)> {
    if let Some(ref w_path) = opts.weights_path {
        let ext = w_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let (n_w, edges) = match ext.as_str() {
            "gal" => read_gal(w_path)?,
            "gwt" => read_gwt(w_path)?,
            _ => read_coo_csv(w_path)?,
        };
        let n_eff = n_w.max(ds.n);
        if n_eff != ds.n {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("weights n = {} matching CSV", ds.n),
                actual: format!("weights n = {n_eff}"),
            });
        }
        let w = SpatialWeights::from_coo(ds.n, &edges, opts.style, IslandPolicy::ZeroRow)?;
        return Ok((w, format!("file:{}", w_path.display())));
    }

    if let Some((rows, cols)) = opts.grid {
        if rows.checked_mul(cols) != Some(ds.n) {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("grid {rows}x{cols} = {} rows", rows * cols),
                actual: format!("CSV has {} rows", ds.n),
            });
        }
        let w = SpatialWeights::grid_contiguity(rows, cols, opts.contiguity, opts.style)?;
        let label = format!("grid:{rows}x{cols}:{:?}", opts.contiguity).to_ascii_lowercase();
        return Ok((w, label));
    }

    if let Some(ref coords) = ds.coords {
        if opts.contiguity_explicit {
            if let Some((rows, cols)) = detect_integer_grid(coords) {
                let w = SpatialWeights::grid_contiguity(rows, cols, opts.contiguity, opts.style)?;
                let label =
                    format!("grid:{rows}x{cols}:{:?}", opts.contiguity).to_ascii_lowercase();
                return Ok((w, label));
            }
        }
        let metric = opts.metric.unwrap_or(ds.default_metric);
        let k = opts.k.min(ds.n.saturating_sub(1)).max(1);
        let w = SpatialWeights::knn_with_threads(coords, k, metric, opts.style, opts.threads)?;
        let m_str = match metric {
            DistanceMetric::Euclidean => "euclidean",
            DistanceMetric::HaversineKm => "haversine_km",
        };
        return Ok((w, format!("knn:k={k}:{m_str}")));
    }

    // Fallback: if n is a perfect square, use regular Queen lattice.
    let side = (ds.n as f64).sqrt().round() as usize;
    if side >= 2 && side * side == ds.n {
        let w = SpatialWeights::grid_contiguity(side, side, opts.contiguity, opts.style)?;
        let label =
            format!("inferred-grid:{side}x{side}:{:?}", opts.contiguity).to_ascii_lowercase();
        return Ok((w, label));
    }

    Err(SpatialError::InvalidParameter {
        name: "weights",
        detail: "no coordinate columns detected; pass --coords <c1,c2>, --weights <file>, or --grid <R>x<C>".to_string(),
    })
}

fn resolve_logdet_method(
    choice: LogDetChoice,
    w: &SpatialWeights,
    threads: Option<usize>,
    seed: u64,
    exact_parity_mode: bool,
) -> LogDetMethod {
    match choice {
        LogDetChoice::SparseLu => LogDetMethod::SparseLu {
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 0.1,
        },
        LogDetChoice::ExactEigen => LogDetMethod::ExactEigen,
        LogDetChoice::PaceBarry => LogDetMethod::PaceBarryGrid {
            knots: 41,
            spacing: GridNodeSpacing::ChebyshevLobatto,
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 0.1,
            polish_exact: true,
            threads,
        },
        LogDetChoice::MonteCarlo => LogDetMethod::MonteCarloTrace {
            order: 100,
            probes: 200,
            seed,
            threads,
        },
        LogDetChoice::Auto => {
            if exact_parity_mode {
                if w.n() <= 400 && LogDetEngine::prepare(w, LogDetMethod::ExactEigen, 1e-5).is_ok()
                {
                    LogDetMethod::ExactEigen
                } else {
                    LogDetMethod::SparseLu {
                        ordering: FillOrdering::MinimumDegree,
                        pivot_threshold: 0.1,
                    }
                }
            } else {
                LogDetMethod::PaceBarryGrid {
                    knots: 41,
                    spacing: GridNodeSpacing::ChebyshevLobatto,
                    ordering: FillOrdering::MinimumDegree,
                    pivot_threshold: 0.1,
                    polish_exact: true,
                    threads,
                }
            }
        }
    }
}

fn resolve_cov_method(choice: CovChoice, seed: u64) -> CovarianceMethod {
    match choice {
        CovChoice::ExpectedFisherExact => CovarianceMethod::ExpectedFisherExact,
        CovChoice::ExpectedFisherHutchinson => {
            CovarianceMethod::ExpectedFisherHutchinson { probes: 200, seed }
        }
        CovChoice::ObservedFdHess => CovarianceMethod::ObservedFdHess,
        CovChoice::QmleSandwich => CovarianceMethod::QmleSandwich,
    }
}

fn emit_json(value: &JsonValue, output_path: Option<&Path>, compact: bool) -> SpatialResult<()> {
    let serialized = if compact {
        value.to_json_string()
    } else {
        value.to_json_pretty()
    };
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(serialized.as_bytes())?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    println!("{serialized}");
    Ok(())
}

fn cmd_info() -> SpatialResult<()> {
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let info = JsonValue::Object(vec![
        (
            "name".to_string(),
            JsonValue::String("spatial-rs".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "dependencies".to_string(),
            JsonValue::String("std-only (zero external crates)".to_string()),
        ),
        (
            "available_parallelism".to_string(),
            JsonValue::Number(threads as f64),
        ),
        (
            "methods".to_string(),
            JsonValue::Array(vec![
                JsonValue::String(
                    "csr-weights (knn, queen, rook, distance-band, inverse-distance)".to_string(),
                ),
                JsonValue::String("moran-i (9,999-perm parallel)".to_string()),
                JsonValue::String("geary-c (9,999-perm parallel)".to_string()),
                JsonValue::String("lisa-local-moran (9,999-perm parallel)".to_string()),
                JsonValue::String("getis-ord-gi-star (9,999-perm parallel)".to_string()),
                JsonValue::String("anselin-lm-diagnostics".to_string()),
                JsonValue::String("sar-mle (pace-barry + sparse-lu + brent)".to_string()),
                JsonValue::String("sem-mle (pace-barry + sparse-lu + brent)".to_string()),
                JsonValue::String("sdm-mle (pace-barry + sparse-lu + brent)".to_string()),
                JsonValue::String("lesage-pace-impacts (parallel mc)".to_string()),
            ]),
        ),
    ]);
    emit_json(&info, None, false)
}

fn cmd_weights(args: &[String]) -> SpatialResult<()> {
    let opts = parse_options(args)?;
    let input = opts
        .input
        .as_ref()
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "weights requires --input <csv>".to_string(),
        })?;
    let t0 = Instant::now();
    let ds = load_dataset(input, &opts)?;
    let (w, w_source) = build_weights(&ds, &opts)?;
    let summary = w.summary()?;
    let bounds = w.spectral_bounds()?;
    if let Some(ref coo_path) = opts.export_coo {
        write_coo_csv(coo_path, &w.to_coo_edges())?;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let out = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("weights".to_string()),
        ),
        ("n".to_string(), JsonValue::Number(ds.n as f64)),
        (
            "weights_summary".to_string(),
            weights_summary_to_json(&summary, &w_source),
        ),
        (
            "spectral_bounds".to_string(),
            JsonValue::Object(vec![
                ("omega_min".to_string(), JsonValue::Number(bounds.omega_min)),
                ("omega_max".to_string(), JsonValue::Number(bounds.omega_max)),
                ("rho_min".to_string(), JsonValue::Number(bounds.rho_min)),
                ("rho_max".to_string(), JsonValue::Number(bounds.rho_max)),
                ("is_exact".to_string(), JsonValue::Bool(bounds.is_exact)),
            ]),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
    ]);
    emit_json(&out, opts.output.as_deref(), opts.compact_json)
}

fn cmd_autocorr(args: &[String]) -> SpatialResult<()> {
    let opts = parse_options(args)?;
    let input = opts
        .input
        .as_ref()
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "autocorr requires --input <csv>".to_string(),
        })?;
    let t0 = Instant::now();
    let ds = load_dataset(input, &opts)?;
    let (w, w_source) = build_weights(&ds, &opts)?;
    let summary = w.summary()?;
    let m_perms = opts.permutations.unwrap_or(9_999);
    let pcfg = if m_perms > 0 {
        Some(PermutationConfig {
            permutations: m_perms,
            seed: opts.seed,
            threads: opts.threads,
        })
    } else {
        None
    };

    let mi = moran_i(&ds.y, &w, pcfg.as_ref())?;
    let gc = geary_c(&ds.y, &w, pcfg.as_ref())?;
    let lisa = local_moran(
        &ds.y,
        &w,
        &LisaConfig {
            permutation: pcfg,
            ..LisaConfig::default()
        },
    )?;
    let gi_star = getis_ord_g(
        &ds.y,
        &w,
        &GetisOrdConfig {
            permutation: pcfg,
            ..GetisOrdConfig::default()
        },
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let out = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("autocorr".to_string()),
        ),
        ("n".to_string(), JsonValue::Number(ds.n as f64)),
        ("y_column".to_string(), JsonValue::String(ds.y_name)),
        (
            "weights_summary".to_string(),
            weights_summary_to_json(&summary, &w_source),
        ),
        ("moran_i".to_string(), moran_to_json(&mi)),
        ("geary_c".to_string(), geary_to_json(&gc)),
        ("lisa".to_string(), lisa_to_json(&lisa, false)),
        (
            "getis_ord_gi_star".to_string(),
            getis_ord_to_json(&gi_star, false),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
    ]);
    emit_json(&out, opts.output.as_deref(), opts.compact_json)
}

fn cmd_impacts(args: &[String]) -> SpatialResult<()> {
    let mut opts = parse_options(args)?;
    if opts.model == ModelSelection::Sem {
        return Err(SpatialError::InvalidParameter {
            name: "model",
            detail: "LeSage-Pace impacts are defined for SAR or SDM, not SEM".to_string(),
        });
    }
    if opts.model == ModelSelection::All {
        opts.model = ModelSelection::Sdm;
    }
    let input = opts
        .input
        .as_ref()
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "impacts requires --input <csv>".to_string(),
        })?;
    let t0 = Instant::now();
    let ds = load_dataset(input, &opts)?;
    let (w, w_source) = build_weights(&ds, &opts)?;
    let summary = w.summary()?;
    let mle_cfg = SpatialMleConfig {
        logdet_method: resolve_logdet_method(opts.logdet, &w, opts.threads, opts.seed, false),
        covariance: resolve_cov_method(opts.cov, opts.seed),
        threads: opts.threads,
        ..SpatialMleConfig::default()
    };
    let fit = match opts.model {
        ModelSelection::Sar => fit_sar_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?,
        _ => fit_sdm_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?,
    };
    let imp = compute_impacts(
        &fit,
        &w,
        &ImpactsConfig {
            draws: opts.impacts_draws,
            seed: opts.seed,
            trace_method: if ds.n <= 400 {
                ImpactTraceMethod::Exact
            } else {
                ImpactTraceMethod::default()
            },
            threads: opts.threads,
            ..ImpactsConfig::default()
        },
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let out = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("impacts".to_string()),
        ),
        ("n".to_string(), JsonValue::Number(ds.n as f64)),
        (
            "weights_summary".to_string(),
            weights_summary_to_json(&summary, &w_source),
        ),
        ("model_fit".to_string(), mle_to_json(&fit)),
        ("impacts".to_string(), impacts_to_json(&imp)),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
    ]);
    emit_json(&out, opts.output.as_deref(), opts.compact_json)
}

fn cmd_estimate(args: &[String]) -> SpatialResult<()> {
    let opts = parse_options(args)?;
    let input = opts
        .input
        .as_ref()
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "estimate requires --input <csv>".to_string(),
        })?;
    let t0 = Instant::now();
    let ds = load_dataset(input, &opts)?;
    let (w, w_source) = build_weights(&ds, &opts)?;
    let summary = w.summary()?;

    let perms = opts.permutations.unwrap_or(999);
    let pcfg = if perms > 0 {
        Some(PermutationConfig {
            permutations: perms,
            seed: opts.seed,
            threads: opts.threads,
        })
    } else {
        None
    };

    let mi = moran_i(&ds.y, &w, pcfg.as_ref())?;
    let gc = geary_c(&ds.y, &w, pcfg.as_ref())?;
    let ols = fit_ols(&ds.y, &ds.x)?;
    let ols_moran = moran_i_ols_residuals(&ds.y, &ds.x, &w)?;
    let lm = anselin_lm_diagnostics(&ds.y, &ds.x, &w)?;

    let mle_cfg = SpatialMleConfig {
        logdet_method: resolve_logdet_method(opts.logdet, &w, opts.threads, opts.seed, false),
        covariance: resolve_cov_method(opts.cov, opts.seed),
        threads: opts.threads,
        ..SpatialMleConfig::default()
    };

    let trace_method = if ds.n <= 400 {
        ImpactTraceMethod::Exact
    } else {
        ImpactTraceMethod::default()
    };
    let imp_cfg = ImpactsConfig {
        draws: opts.impacts_draws,
        seed: opts.seed,
        trace_method,
        threads: opts.threads,
        ..ImpactsConfig::default()
    };

    let mut entries = vec![
        (
            "command".to_string(),
            JsonValue::String("estimate".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "source_format".to_string(),
            JsonValue::String(ds.source_format.clone()),
        ),
        ("n".to_string(), JsonValue::Number(ds.n as f64)),
        ("k_x".to_string(), JsonValue::Number(ds.x.ncols() as f64)),
        ("y_column".to_string(), JsonValue::String(ds.y_name.clone())),
        (
            "threads".to_string(),
            JsonValue::Number(opts.threads.unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1)
            }) as f64),
        ),
        (
            "weights_summary".to_string(),
            weights_summary_to_json(&summary, &w_source),
        ),
        ("moran_i".to_string(), moran_to_json(&mi)),
        ("geary_c".to_string(), geary_to_json(&gc)),
        ("ols".to_string(), ols_to_json(&ols, &ds.x_names)),
        (
            "ols_residual_moran".to_string(),
            ols_residual_moran_to_json(&ols_moran),
        ),
        ("anselin_lm".to_string(), lm_to_json(&lm)),
    ];

    let mut sar_fit_opt = None;
    let mut sem_fit_opt = None;
    let mut sdm_fit_opt = None;

    if matches!(opts.model, ModelSelection::Sar | ModelSelection::All) {
        let sar = fit_sar_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?;
        let imp = compute_impacts(&sar, &w, &imp_cfg)?;
        entries.push(("sar".to_string(), mle_to_json(&sar)));
        entries.push(("impacts_sar".to_string(), impacts_to_json(&imp)));
        sar_fit_opt = Some(sar);
    }
    if matches!(opts.model, ModelSelection::Sem | ModelSelection::All) {
        let sem = fit_sem_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?;
        entries.push(("sem".to_string(), mle_to_json(&sem)));
        sem_fit_opt = Some(sem);
    }
    if matches!(opts.model, ModelSelection::Sdm | ModelSelection::All) {
        let sdm = fit_sdm_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?;
        let imp = compute_impacts(&sdm, &w, &imp_cfg)?;
        entries.push(("sdm".to_string(), mle_to_json(&sdm)));
        entries.push(("impacts_sdm".to_string(), impacts_to_json(&imp)));
        sdm_fit_opt = Some(sdm);
    }

    if let Some(ref sdm) = sdm_fit_opt {
        let mut nested = Vec::new();
        if let Some(ref sar) = sar_fit_opt {
            nested.push((
                "lr_sdm_vs_sar".to_string(),
                test_stat_to_json(&sdm_vs_sar_lr_test(sdm, sar)?),
            ));
        }
        if let Some(ref sem) = sem_fit_opt {
            nested.push((
                "lr_common_factor".to_string(),
                test_stat_to_json(&common_factor_lr_test(sdm, sem)?),
            ));
        }
        nested.push((
            "wald_durbin".to_string(),
            test_stat_to_json(&wald_durbin_test(sdm)?),
        ));
        entries.push(("nested_tests".to_string(), JsonValue::Object(nested)));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    entries.push(("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)));

    let out = JsonValue::Object(entries);
    emit_json(&out, opts.output.as_deref(), opts.compact_json)
}

fn cmd_parity(args: &[String]) -> SpatialResult<()> {
    let opts = parse_options(args)?;
    let input = opts
        .input
        .as_ref()
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "parity requires --input <csv>".to_string(),
        })?;
    let t0 = Instant::now();
    let ds = load_dataset(input, &opts)?;
    let (w, w_source) = build_weights(&ds, &opts)?;
    let summary = w.summary()?;
    let bounds = w.spectral_bounds()?;

    let perms = opts.permutations.unwrap_or(999);
    let pcfg = if perms > 0 {
        Some(PermutationConfig {
            permutations: perms,
            seed: opts.seed,
            threads: opts.threads,
        })
    } else {
        None
    };

    // Exact global and local autocorrelation suite.
    let mi = moran_i(&ds.y, &w, pcfg.as_ref())?;
    let gc = geary_c(&ds.y, &w, pcfg.as_ref())?;
    let ols = fit_ols(&ds.y, &ds.x)?;
    let ols_moran = moran_i_ols_residuals(&ds.y, &ds.x, &w)?;
    let lm = anselin_lm_diagnostics(&ds.y, &ds.x, &w)?;
    let lisa = local_moran(
        &ds.y,
        &w,
        &LisaConfig {
            scaling: LocalMoranScaling::PopulationN,
            variance_mode: LocalMoranVarianceMode::Conditional,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: pcfg,
        },
    )?;
    let gi_star = getis_ord_g(
        &ds.y,
        &w,
        &GetisOrdConfig {
            star: true,
            self_weight: SelfWeightPolicy::BinarySelfInclude,
            perm_mode: GetisOrdPermMode::ConditionalFixSelf,
            alpha: 0.05,
            adjustment: MultiplicityAdjustment::None,
            permutation: pcfg,
        },
    )?;

    // Exact MLE engine (ExactEigen if similarity-symmetric and n <= 400, else exact SparseLu)
    // and exact Expected Fisher Information covariance.
    let exact_logdet = resolve_logdet_method(opts.logdet, &w, opts.threads, opts.seed, true);
    let mle_cfg = SpatialMleConfig {
        logdet_method: exact_logdet,
        covariance: CovarianceMethod::ExpectedFisherExact,
        threads: opts.threads,
        ..SpatialMleConfig::default()
    };

    let sar = fit_sar_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?;
    let sem = fit_sem_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?;
    let sdm = fit_sdm_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?;

    let lr_sdm_vs_sar = sdm_vs_sar_lr_test(&sdm, &sar)?;
    let lr_common_factor = common_factor_lr_test(&sdm, &sem)?;
    let wald_durbin = wald_durbin_test(&sdm)?;

    let trace_method = if ds.n <= 400 {
        ImpactTraceMethod::Exact
    } else {
        ImpactTraceMethod::default()
    };
    let imp_cfg = ImpactsConfig {
        draws: opts.impacts_draws,
        seed: opts.seed,
        trace_method,
        threads: opts.threads,
        ..ImpactsConfig::default()
    };
    let imp_sar = compute_impacts(&sar, &w, &imp_cfg)?;
    let imp_sdm = compute_impacts(&sdm, &w, &imp_cfg)?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let out = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        ("n".to_string(), JsonValue::Number(ds.n as f64)),
        ("k_x".to_string(), JsonValue::Number(ds.x.ncols() as f64)),
        ("y_column".to_string(), JsonValue::String(ds.y_name)),
        (
            "weights_summary".to_string(),
            weights_summary_to_json(&summary, &w_source),
        ),
        (
            "spectral_bounds".to_string(),
            JsonValue::Object(vec![
                ("omega_min".to_string(), JsonValue::Number(bounds.omega_min)),
                ("omega_max".to_string(), JsonValue::Number(bounds.omega_max)),
                ("rho_min".to_string(), JsonValue::Number(bounds.rho_min)),
                ("rho_max".to_string(), JsonValue::Number(bounds.rho_max)),
                ("is_exact".to_string(), JsonValue::Bool(bounds.is_exact)),
            ]),
        ),
        ("moran_i".to_string(), moran_to_json(&mi)),
        ("geary_c".to_string(), geary_to_json(&gc)),
        ("ols".to_string(), ols_to_json(&ols, &ds.x_names)),
        (
            "ols_residual_moran".to_string(),
            ols_residual_moran_to_json(&ols_moran),
        ),
        ("anselin_lm".to_string(), lm_to_json(&lm)),
        ("lisa".to_string(), lisa_to_json(&lisa, true)),
        (
            "getis_ord_gi_star".to_string(),
            getis_ord_to_json(&gi_star, true),
        ),
        ("sar".to_string(), mle_to_json(&sar)),
        ("sem".to_string(), mle_to_json(&sem)),
        ("sdm".to_string(), mle_to_json(&sdm)),
        (
            "nested_tests".to_string(),
            JsonValue::Object(vec![
                (
                    "lr_sdm_vs_sar".to_string(),
                    test_stat_to_json(&lr_sdm_vs_sar),
                ),
                (
                    "lr_common_factor".to_string(),
                    test_stat_to_json(&lr_common_factor),
                ),
                ("wald_durbin".to_string(), test_stat_to_json(&wald_durbin)),
            ]),
        ),
        ("impacts_sar".to_string(), impacts_to_json(&imp_sar)),
        ("impacts_sdm".to_string(), impacts_to_json(&imp_sdm)),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
    ]);

    emit_json(&out, opts.output.as_deref(), opts.compact_json)
}

#[derive(Debug, Clone)]
struct BenchRunTimings {
    weights_ms: f64,
    moran_ms: f64,
    geary_ms: f64,
    lisa_ms: f64,
    getis_ord_ms: f64,
    anselin_lm_ms: f64,
    sar_mle_ms: f64,
    sem_mle_ms: f64,
    sdm_mle_ms: f64,
    impacts_ms: f64,
    total_ms: f64,
}

struct BenchKeyEstimates {
    weights_summary: WeightSummary,
    weights_source: String,
    moran: MoranResult,
    geary: GearyResult,
    sar: Option<SpatialMleResult>,
    sem: Option<SpatialMleResult>,
    sdm: Option<SpatialMleResult>,
    impacts: Option<ImpactsResult>,
}

fn execute_bench_pass(
    ds: &LoadedDataset,
    opts: &CliOptions,
    perms: usize,
) -> SpatialResult<(BenchRunTimings, BenchKeyEstimates)> {
    let t_total = Instant::now();

    let t = Instant::now();
    let (w, w_source) = build_weights(ds, opts)?;
    let weights_summary = w.summary()?;
    let weights_ms = t.elapsed().as_secs_f64() * 1_000.0;

    let pcfg = if perms > 0 {
        Some(PermutationConfig {
            permutations: perms,
            seed: opts.seed,
            threads: opts.threads,
        })
    } else {
        None
    };

    let t = Instant::now();
    let moran = moran_i(&ds.y, &w, pcfg.as_ref())?;
    let moran_ms = t.elapsed().as_secs_f64() * 1_000.0;

    let t = Instant::now();
    let geary = geary_c(&ds.y, &w, pcfg.as_ref())?;
    let geary_ms = t.elapsed().as_secs_f64() * 1_000.0;

    let t = Instant::now();
    let _lisa = local_moran(
        &ds.y,
        &w,
        &LisaConfig {
            permutation: pcfg,
            ..LisaConfig::default()
        },
    )?;
    let lisa_ms = t.elapsed().as_secs_f64() * 1_000.0;

    let t = Instant::now();
    let _gi = getis_ord_g(
        &ds.y,
        &w,
        &GetisOrdConfig {
            permutation: pcfg,
            ..GetisOrdConfig::default()
        },
    )?;
    let getis_ord_ms = t.elapsed().as_secs_f64() * 1_000.0;

    // Match Python/R/Stata benchmark workload exactly: OLS + Cliff-Ord residual Moran's I + Anselin LM.
    let t = Instant::now();
    let _ols = fit_ols(&ds.y, &ds.x)?;
    let _ols_moran = moran_i_ols_residuals(&ds.y, &ds.x, &w)?;
    let _lm = anselin_lm_diagnostics(&ds.y, &ds.x, &w)?;
    let anselin_lm_ms = t.elapsed().as_secs_f64() * 1_000.0;

    let mle_cfg = SpatialMleConfig {
        logdet_method: resolve_logdet_method(opts.logdet, &w, opts.threads, opts.seed, false),
        covariance: resolve_cov_method(opts.cov, opts.seed),
        threads: opts.threads,
        ..SpatialMleConfig::default()
    };

    let mut sar = None;
    let mut sar_mle_ms = 0.0;
    if matches!(opts.model, ModelSelection::Sar | ModelSelection::All) {
        let t = Instant::now();
        sar = Some(fit_sar_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?);
        sar_mle_ms = t.elapsed().as_secs_f64() * 1_000.0;
    }

    let mut sem = None;
    let mut sem_mle_ms = 0.0;
    if matches!(opts.model, ModelSelection::Sem | ModelSelection::All) {
        let t = Instant::now();
        sem = Some(fit_sem_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?);
        sem_mle_ms = t.elapsed().as_secs_f64() * 1_000.0;
    }

    let mut sdm = None;
    let mut sdm_mle_ms = 0.0;
    if matches!(opts.model, ModelSelection::Sdm | ModelSelection::All) {
        let t = Instant::now();
        sdm = Some(fit_sdm_mle(&ds.y, &ds.x, &w, Some(&ds.x_names), &mle_cfg)?);
        sdm_mle_ms = t.elapsed().as_secs_f64() * 1_000.0;
    }

    // Match Python/R/Stata benchmark workload: compute nested specification tests (SDM vs SAR/SEM, Wald Durbin).
    if let Some(ref sdm_fit) = sdm {
        if let Some(ref sar_fit) = sar {
            let _ = sdm_vs_sar_lr_test(sdm_fit, sar_fit)?;
        }
        if let Some(ref sem_fit) = sem {
            let _ = common_factor_lr_test(sdm_fit, sem_fit)?;
        }
        let _ = wald_durbin_test(sdm_fit)?;
    }

    let mut impacts = None;
    let mut impacts_ms = 0.0;
    if let Some(target_fit) = sdm.as_ref().or(sar.as_ref()) {
        let t = Instant::now();
        impacts = Some(compute_impacts(
            target_fit,
            &w,
            &ImpactsConfig {
                draws: opts.impacts_draws,
                seed: opts.seed,
                trace_method: if ds.n <= 400 {
                    ImpactTraceMethod::Exact
                } else {
                    ImpactTraceMethod::default()
                },
                threads: opts.threads,
                ..ImpactsConfig::default()
            },
        )?);
        impacts_ms = t.elapsed().as_secs_f64() * 1_000.0;
    }

    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    Ok((
        BenchRunTimings {
            weights_ms,
            moran_ms,
            geary_ms,
            lisa_ms,
            getis_ord_ms,
            anselin_lm_ms,
            sar_mle_ms,
            sem_mle_ms,
            sdm_mle_ms,
            impacts_ms,
            total_ms,
        },
        BenchKeyEstimates {
            weights_summary,
            weights_source: w_source,
            moran,
            geary,
            sar,
            sem,
            sdm,
            impacts,
        },
    ))
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn cmd_bench(args: &[String]) -> SpatialResult<()> {
    let opts = parse_options(args)?;
    let input = opts
        .input
        .as_ref()
        .ok_or_else(|| SpatialError::InvalidParameter {
            name: "input",
            detail: "bench requires --input <csv>".to_string(),
        })?;
    let perms = opts.permutations.unwrap_or(9_999);

    let t_load = Instant::now();
    let ds = load_dataset(input, &opts)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    // 1 cold run (first full pass including allocator/cache warmup).
    let (cold, estimates) = execute_bench_pass(&ds, &opts, perms)?;

    // `opts.runs` warm runs.
    let mut warm_runs = Vec::with_capacity(opts.runs);
    for _ in 0..opts.runs {
        let (timings, _) = execute_bench_pass(&ds, &opts, perms)?;
        warm_runs.push(timings);
    }

    let warm_totals: Vec<f64> = warm_runs.iter().map(|r| r.total_ms).collect();
    let median_ms = median_f64(&warm_totals);
    let min_ms = warm_totals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_totals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let stage_med = |f: fn(&BenchRunTimings) -> f64| -> f64 {
        let v: Vec<f64> = warm_runs.iter().map(f).collect();
        median_f64(&v)
    };

    let threads_used = opts.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    });

    // Measure 1-thread baseline for scaling report (reuse already-warmed process & dataset).
    let threads_1_ms = if threads_used > 1 {
        let mut opts_1t = opts.clone();
        opts_1t.threads = Some(1);
        let (t1_timings, _) = execute_bench_pass(&ds, &opts_1t, perms)?;
        t1_timings.total_ms
    } else {
        median_ms
    };
    let scaling_speedup = if median_ms > 0.0 {
        threads_1_ms / median_ms
    } else {
        1.0
    };

    let mut key_est_entries = vec![
        (
            "moran_i".to_string(),
            JsonValue::Number(estimates.moran.statistic),
        ),
        (
            "moran_p_perm_two_sided".to_string(),
            estimates
                .moran
                .permutation
                .map_or(JsonValue::Null, |p| JsonValue::Number(p.p_value_two_sided)),
        ),
        (
            "geary_c".to_string(),
            JsonValue::Number(estimates.geary.statistic),
        ),
    ];
    if let Some(ref sar) = estimates.sar {
        key_est_entries.push(("sar_rho".to_string(), JsonValue::Number(sar.spatial_param)));
        key_est_entries.push((
            "sar_rho_se".to_string(),
            JsonValue::Number(sar.spatial_param_se),
        ));
        key_est_entries.push(("sar_log_lik".to_string(), JsonValue::Number(sar.log_lik)));
        key_est_entries.push((
            "sar_sigma2_ml".to_string(),
            JsonValue::Number(sar.sigma2_ml),
        ));
    }
    if let Some(ref sem) = estimates.sem {
        key_est_entries.push((
            "sem_lambda".to_string(),
            JsonValue::Number(sem.spatial_param),
        ));
        key_est_entries.push((
            "sem_lambda_se".to_string(),
            JsonValue::Number(sem.spatial_param_se),
        ));
        key_est_entries.push(("sem_log_lik".to_string(), JsonValue::Number(sem.log_lik)));
    }
    if let Some(ref sdm) = estimates.sdm {
        key_est_entries.push(("sdm_rho".to_string(), JsonValue::Number(sdm.spatial_param)));
        key_est_entries.push((
            "sdm_rho_se".to_string(),
            JsonValue::Number(sdm.spatial_param_se),
        ));
        key_est_entries.push(("sdm_log_lik".to_string(), JsonValue::Number(sdm.log_lik)));
    }
    if let Some(ref imp) = estimates.impacts {
        key_est_entries.push(("impacts".to_string(), impacts_to_json(imp)));
    }

    let out = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        ("n".to_string(), JsonValue::Number(ds.n as f64)),
        ("k_x".to_string(), JsonValue::Number(ds.x.ncols() as f64)),
        (
            "nnz".to_string(),
            JsonValue::Number(estimates.weights_summary.nnz as f64),
        ),
        (
            "threads".to_string(),
            JsonValue::Number(threads_used as f64),
        ),
        ("runs".to_string(), JsonValue::Number(opts.runs as f64)),
        ("permutations".to_string(), JsonValue::Number(perms as f64)),
        (
            "impacts_draws".to_string(),
            JsonValue::Number(opts.impacts_draws as f64),
        ),
        ("csv_load_ms".to_string(), JsonValue::Number(load_ms)),
        ("cold_ms".to_string(), JsonValue::Number(cold.total_ms)),
        (
            "cold_end_to_end_ms".to_string(),
            JsonValue::Number(load_ms + cold.total_ms),
        ),
        (
            "warm_runs_ms".to_string(),
            JsonValue::Array(warm_totals.into_iter().map(JsonValue::Number).collect()),
        ),
        ("median_ms".to_string(), JsonValue::Number(median_ms)),
        ("scale_ms_median".to_string(), JsonValue::Number(median_ms)),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                (
                    "threads_n".to_string(),
                    JsonValue::Number(threads_used as f64),
                ),
                ("threads_n_ms".to_string(), JsonValue::Number(median_ms)),
                ("speedup_x".to_string(), JsonValue::Number(scaling_speedup)),
            ]),
        ),
        ("min_ms".to_string(), JsonValue::Number(min_ms)),
        ("max_ms".to_string(), JsonValue::Number(max_ms)),
        (
            "stages_median_ms".to_string(),
            JsonValue::Object(vec![
                (
                    "weights_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.weights_ms)),
                ),
                (
                    "moran_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.moran_ms)),
                ),
                (
                    "geary_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.geary_ms)),
                ),
                (
                    "lisa_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.lisa_ms)),
                ),
                (
                    "getis_ord_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.getis_ord_ms)),
                ),
                (
                    "anselin_lm_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.anselin_lm_ms)),
                ),
                (
                    "sar_mle_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.sar_mle_ms)),
                ),
                (
                    "sem_mle_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.sem_mle_ms)),
                ),
                (
                    "sdm_mle_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.sdm_mle_ms)),
                ),
                (
                    "impacts_ms".to_string(),
                    JsonValue::Number(stage_med(|r| r.impacts_ms)),
                ),
            ]),
        ),
        (
            "weights_summary".to_string(),
            weights_summary_to_json(&estimates.weights_summary, &estimates.weights_source),
        ),
        (
            "key_estimates".to_string(),
            JsonValue::Object(key_est_entries),
        ),
    ]);

    emit_json(&out, opts.output.as_deref(), opts.compact_json)
}

fn cmd_demo(args: &[String]) -> SpatialResult<()> {
    let opts = parse_options(args)?;
    let side = (opts.demo_n as f64).sqrt().round().max(6.0) as usize;
    let n = side * side;
    let t0 = Instant::now();

    // Build regular side x side Queen contiguity row-standardized spatial weights.
    let w = SpatialWeights::grid_contiguity(side, side, ContiguityType::Queen, WeightStyle::Row)?;
    let summary = w.summary()?;

    // Generate deterministic synthetic SDM dataset:
    // y = (I - rho W)^{-1} (beta_0 + beta_1 x1 + beta_2 x2 + theta_1 W x1 + theta_2 W x2 + eps)
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(opts.seed);
    let true_rho = 0.55;
    let true_beta = [1.5, 2.0, -1.2];
    let true_theta = [0.8, -0.6];
    let true_sigma = 0.5;

    let mut x_data = Vec::with_capacity(n * 3);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    for _ in 0..n {
        let v1 = rng.next_standard_normal();
        let v2 = rng.next_standard_normal();
        x_data.push(1.0);
        x_data.push(v1);
        x_data.push(v2);
        x1.push(v1);
        x2.push(v2);
    }
    let x = DenseMatrix::from_vec(n, 3, x_data)?;
    let x_names = vec![
        "intercept".to_string(),
        "income_std".to_string(),
        "density_std".to_string(),
    ];

    let wx1 = w.spmv(&x1)?;
    let wx2 = w.spmv(&x2)?;
    let mut rhs = Vec::with_capacity(n);
    for i in 0..n {
        rhs.push(
            true_beta[0]
                + true_beta[1] * x1[i]
                + true_beta[2] * x2[i]
                + true_theta[0] * wx1[i]
                + true_theta[1] * wx2[i]
                + true_sigma * rng.next_standard_normal(),
        );
    }
    let eng = LogDetEngine::prepare(
        &w,
        LogDetMethod::SparseLu {
            ordering: FillOrdering::MinimumDegree,
            pivot_threshold: 0.1,
        },
        1e-5,
    )?;
    let (_, lu_true) = eng.eval_exact_with_factors(true_rho)?;
    let y = lu_true.solve(&rhs)?;

    let perms = opts.permutations.unwrap_or(9_999);
    let pcfg = PermutationConfig {
        permutations: perms,
        seed: opts.seed,
        threads: opts.threads,
    };

    let mi = moran_i(&y, &w, Some(&pcfg))?;
    let gc = geary_c(&y, &w, Some(&pcfg))?;
    let lisa = local_moran(
        &y,
        &w,
        &LisaConfig {
            permutation: Some(pcfg),
            ..LisaConfig::default()
        },
    )?;
    let gi = getis_ord_g(
        &y,
        &w,
        &GetisOrdConfig {
            permutation: Some(pcfg),
            ..GetisOrdConfig::default()
        },
    )?;
    let lm = anselin_lm_diagnostics(&y, &x, &w)?;

    let mle_cfg = SpatialMleConfig {
        logdet_method: resolve_logdet_method(opts.logdet, &w, opts.threads, opts.seed, false),
        covariance: resolve_cov_method(opts.cov, opts.seed),
        threads: opts.threads,
        ..SpatialMleConfig::default()
    };
    let sar = fit_sar_mle(&y, &x, &w, Some(&x_names), &mle_cfg)?;
    let sem = fit_sem_mle(&y, &x, &w, Some(&x_names), &mle_cfg)?;
    let sdm = fit_sdm_mle(&y, &x, &w, Some(&x_names), &mle_cfg)?;
    let lr_sar = sdm_vs_sar_lr_test(&sdm, &sar)?;
    let lr_cf = common_factor_lr_test(&sdm, &sem)?;
    let imp = compute_impacts(
        &sdm,
        &w,
        &ImpactsConfig {
            draws: opts.impacts_draws,
            seed: opts.seed,
            trace_method: if n <= 400 {
                ImpactTraceMethod::Exact
            } else {
                ImpactTraceMethod::default()
            },
            threads: opts.threads,
            ..ImpactsConfig::default()
        },
    )?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    if opts.json_flag || opts.output.is_some() {
        let out = JsonValue::Object(vec![
            ("command".to_string(), JsonValue::String("demo".to_string())),
            ("n".to_string(), JsonValue::Number(n as f64)),
            (
                "grid".to_string(),
                JsonValue::String(format!("{side}x{side} Queen (row-std)")),
            ),
            ("moran_i".to_string(), moran_to_json(&mi)),
            ("geary_c".to_string(), geary_to_json(&gc)),
            ("lisa".to_string(), lisa_to_json(&lisa, false)),
            (
                "getis_ord_gi_star".to_string(),
                getis_ord_to_json(&gi, false),
            ),
            ("anselin_lm".to_string(), lm_to_json(&lm)),
            ("sar".to_string(), mle_to_json(&sar)),
            ("sem".to_string(), mle_to_json(&sem)),
            ("sdm".to_string(), mle_to_json(&sdm)),
            ("impacts_sdm".to_string(), impacts_to_json(&imp)),
            ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ]);
        return emit_json(&out, opts.output.as_deref(), opts.compact_json);
    }

    let mut hh = 0usize;
    let mut ll = 0usize;
    let mut hl = 0usize;
    let mut lh = 0usize;
    for q in &lisa.quadrants {
        match q {
            LisaQuadrant::HighHigh => hh += 1,
            LisaQuadrant::LowLow => ll += 1,
            LisaQuadrant::HighLow => hl += 1,
            LisaQuadrant::LowHigh => lh += 1,
            LisaQuadrant::NotSignificant => {}
        }
    }
    let gi_hot = gi
        .statistics
        .iter()
        .zip(gi.is_significant.iter())
        .filter(|&(&z, &sig)| sig && z > 0.0)
        .count();
    let gi_cold = gi
        .statistics
        .iter()
        .zip(gi.is_significant.iter())
        .filter(|&(&z, &sig)| sig && z < 0.0)
        .count();

    println!("==========================================================================");
    println!(" spatial-rs {VERSION} — Pure Base Rust Spatial Econometrics Demo");
    println!("==========================================================================");
    println!(
        " Lattice     : {side}x{side} Queen contiguity (n = {n}, nnz = {}, mean deg = {:.2})",
        summary.nnz, summary.mean_neighbors
    );
    println!(
        " True SDM DGP: rho = {true_rho:.2}, beta = [{:.2}, {:.2}, {:.2}], theta = [{:.2}, {:.2}], sigma = {true_sigma:.2}",
        true_beta[0], true_beta[1], true_beta[2], true_theta[0], true_theta[1]
    );
    println!("--------------------------------------------------------------------------");
    println!(" 1. Spatial Autocorrelation ({perms} parallel permutations)");
    println!(
        "    Moran's I  : {:+.6}  (E[I] = {:+.6}, z_R = {:+.3}, p_perm = {:.4})",
        mi.statistic,
        mi.expected,
        mi.z_randomization,
        mi.permutation
            .map_or(mi.p_randomization, |p| p.p_value_two_sided)
    );
    println!(
        "    Geary's C  : {:+.6}  (E[C] = {:+.6}, z_R = {:+.3}, p_perm = {:.4})",
        gc.statistic,
        gc.expected,
        gc.z_randomization,
        gc.permutation
            .map_or(gc.p_randomization, |p| p.p_value_two_sided)
    );
    println!("    LISA (p<=.05): HH={hh}, LL={ll}, HL={hl}, LH={lh}");
    println!("    Getis-Ord Gi*: Hotspots={gi_hot}, Coldspots={gi_cold}");
    println!("--------------------------------------------------------------------------");
    println!(" 2. Anselin (1988) OLS Lagrange Multiplier Diagnostics");
    println!(
        "    LM_lag = {:8.3} (p = {:.2e})  |  RLM_lag = {:8.3} (p = {:.2e})",
        lm.lm_lag.statistic, lm.lm_lag.p_value, lm.rlm_lag.statistic, lm.rlm_lag.p_value
    );
    println!(
        "    LM_err = {:8.3} (p = {:.2e})  |  RLM_err = {:8.3} (p = {:.2e})",
        lm.lm_error.statistic, lm.lm_error.p_value, lm.rlm_error.statistic, lm.rlm_error.p_value
    );
    println!(
        "    LM_SARMA (df=2) = {:.3} (p = {:.2e})",
        lm.lm_sarma.statistic, lm.lm_sarma.p_value
    );
    println!("--------------------------------------------------------------------------");
    println!(" 3. Maximum Likelihood Model Comparison (Pace-Barry + Exact Sparse LU Polish)");
    println!("    Model   Spatial Param (SE)       Log-Lik        AIC         BIC");
    println!(
        "    SAR     rho = {:+.5} ({:.5})  {:10.3}  {:10.3}  {:10.3}",
        sar.spatial_param, sar.spatial_param_se, sar.log_lik, sar.aic, sar.bic
    );
    println!(
        "    SEM     lam = {:+.5} ({:.5})  {:10.3}  {:10.3}  {:10.3}",
        sem.spatial_param, sem.spatial_param_se, sem.log_lik, sem.aic, sem.bic
    );
    println!(
        "    SDM     rho = {:+.5} ({:.5})  {:10.3}  {:10.3}  {:10.3}",
        sdm.spatial_param, sdm.spatial_param_se, sdm.log_lik, sdm.aic, sdm.bic
    );
    println!(
        "    Nested LR Tests: SDM vs SAR = {:.3} (p={:.2e}) | Common Factor SDM vs SEM = {:.3} (p={:.2e})",
        lr_sar.statistic, lr_sar.p_value, lr_cf.statistic, lr_cf.p_value
    );
    println!("--------------------------------------------------------------------------");
    println!(" 4. SDM Estimates vs. True DGP");
    for b in &sdm.betas {
        println!(
            "    {:14} {:+.5}  (SE = {:.5}, z = {:+.2}, p = {:.2e})",
            b.name, b.estimate, b.std_error, b.z_stat, b.p_value
        );
    }
    for th in &sdm.thetas {
        println!(
            "    {:14} {:+.5}  (SE = {:.5}, z = {:+.2}, p = {:.2e})",
            th.name, th.estimate, th.std_error, th.z_stat, th.p_value
        );
    }
    println!("--------------------------------------------------------------------------");
    println!(
        " 5. LeSage & Pace (2009) SDM Impact Decomposition (B = {} MC draws)",
        imp.draws_accepted
    );
    println!("    Variable        Direct (SE)         Indirect (SE)       Total (SE)");
    for v in &imp.variables {
        println!(
            "    {:14} {:+.4} ({:.4})    {:+.4} ({:.4})    {:+.4} ({:.4})",
            v.name,
            v.direct.point,
            v.direct.mc_std_error,
            v.indirect.point,
            v.indirect.mc_std_error,
            v.total.point,
            v.total.mc_std_error
        );
    }
    println!("==========================================================================");
    println!(" Completed end-to-end in {elapsed_ms:.2} ms (pure base Rust std, 0 crates)");
    Ok(())
}

// ============================================================================
// Zero-dependency JSON serialization helpers
// ============================================================================

fn weights_summary_to_json(s: &WeightSummary, source: &str) -> JsonValue {
    JsonValue::Object(vec![
        ("source".to_string(), JsonValue::String(source.to_string())),
        ("n".to_string(), JsonValue::Number(s.n as f64)),
        ("nnz".to_string(), JsonValue::Number(s.nnz as f64)),
        ("s0".to_string(), JsonValue::Number(s.s0)),
        ("s1".to_string(), JsonValue::Number(s.s1)),
        ("s2".to_string(), JsonValue::Number(s.s2)),
        (
            "min_neighbors".to_string(),
            JsonValue::Number(s.min_neighbors as f64),
        ),
        (
            "max_neighbors".to_string(),
            JsonValue::Number(s.max_neighbors as f64),
        ),
        (
            "mean_neighbors".to_string(),
            JsonValue::Number(s.mean_neighbors),
        ),
        (
            "island_count".to_string(),
            JsonValue::Number(s.island_count as f64),
        ),
        ("is_symmetric".to_string(), JsonValue::Bool(s.is_symmetric)),
        (
            "is_row_standardized".to_string(),
            JsonValue::Bool(s.is_row_standardized),
        ),
    ])
}

fn moran_to_json(m: &MoranResult) -> JsonValue {
    let mut fields = vec![
        ("statistic".to_string(), JsonValue::Number(m.statistic)),
        ("expected".to_string(), JsonValue::Number(m.expected)),
        (
            "var_normality".to_string(),
            JsonValue::Number(m.var_normality),
        ),
        (
            "var_randomization".to_string(),
            JsonValue::Number(m.var_randomization),
        ),
        ("z_normality".to_string(), JsonValue::Number(m.z_normality)),
        (
            "z_randomization".to_string(),
            JsonValue::Number(m.z_randomization),
        ),
        ("p_normality".to_string(), JsonValue::Number(m.p_normality)),
        (
            "p_randomization".to_string(),
            JsonValue::Number(m.p_randomization),
        ),
        ("kurtosis_b2".to_string(), JsonValue::Number(m.kurtosis_b2)),
    ];
    if let Some(p) = m.permutation {
        fields.push((
            "permutation".to_string(),
            JsonValue::Object(vec![
                (
                    "permutations".to_string(),
                    JsonValue::Number(p.permutations as f64),
                ),
                ("mean".to_string(), JsonValue::Number(p.mean)),
                ("std_dev".to_string(), JsonValue::Number(p.std_dev)),
                ("z_score".to_string(), JsonValue::Number(p.z_score)),
                (
                    "p_value_one_sided".to_string(),
                    JsonValue::Number(p.p_value_one_sided),
                ),
                (
                    "p_value_two_sided".to_string(),
                    JsonValue::Number(p.p_value_two_sided),
                ),
                ("count_ge".to_string(), JsonValue::Number(p.count_ge as f64)),
                ("count_le".to_string(), JsonValue::Number(p.count_le as f64)),
            ]),
        ));
    }
    JsonValue::Object(fields)
}

fn geary_to_json(g: &GearyResult) -> JsonValue {
    let mut fields = vec![
        ("statistic".to_string(), JsonValue::Number(g.statistic)),
        ("expected".to_string(), JsonValue::Number(g.expected)),
        (
            "var_normality".to_string(),
            JsonValue::Number(g.var_normality),
        ),
        (
            "var_randomization".to_string(),
            JsonValue::Number(g.var_randomization),
        ),
        ("z_normality".to_string(), JsonValue::Number(g.z_normality)),
        (
            "z_randomization".to_string(),
            JsonValue::Number(g.z_randomization),
        ),
        ("p_normality".to_string(), JsonValue::Number(g.p_normality)),
        (
            "p_randomization".to_string(),
            JsonValue::Number(g.p_randomization),
        ),
        ("kurtosis_b2".to_string(), JsonValue::Number(g.kurtosis_b2)),
    ];
    if let Some(p) = g.permutation {
        fields.push((
            "permutation".to_string(),
            JsonValue::Object(vec![
                (
                    "permutations".to_string(),
                    JsonValue::Number(p.permutations as f64),
                ),
                ("mean".to_string(), JsonValue::Number(p.mean)),
                ("std_dev".to_string(), JsonValue::Number(p.std_dev)),
                ("z_score".to_string(), JsonValue::Number(p.z_score)),
                (
                    "p_value_one_sided".to_string(),
                    JsonValue::Number(p.p_value_one_sided),
                ),
                (
                    "p_value_two_sided".to_string(),
                    JsonValue::Number(p.p_value_two_sided),
                ),
                ("count_ge".to_string(), JsonValue::Number(p.count_ge as f64)),
                ("count_le".to_string(), JsonValue::Number(p.count_le as f64)),
            ]),
        ));
    }
    JsonValue::Object(fields)
}

fn ols_residual_moran_to_json(r: &OlsResidualMoranResult) -> JsonValue {
    JsonValue::Object(vec![
        ("statistic".to_string(), JsonValue::Number(r.statistic)),
        ("expected".to_string(), JsonValue::Number(r.expected)),
        ("variance".to_string(), JsonValue::Number(r.variance)),
        ("z_score".to_string(), JsonValue::Number(r.z_score)),
        ("p_value".to_string(), JsonValue::Number(r.p_value)),
    ])
}

fn lisa_to_json(lisa: &LocalMoranResult, include_arrays: bool) -> JsonValue {
    let mut hh = 0usize;
    let mut ll = 0usize;
    let mut hl = 0usize;
    let mut lh = 0usize;
    let mut ns = 0usize;
    for q in &lisa.quadrants {
        match q {
            LisaQuadrant::HighHigh => hh += 1,
            LisaQuadrant::LowLow => ll += 1,
            LisaQuadrant::HighLow => hl += 1,
            LisaQuadrant::LowHigh => lh += 1,
            LisaQuadrant::NotSignificant => ns += 1,
        }
    }
    let mut fields = vec![
        (
            "global_i_check".to_string(),
            JsonValue::Number(lisa.global_i_check),
        ),
        (
            "quadrant_counts".to_string(),
            JsonValue::Object(vec![
                ("HighHigh".to_string(), JsonValue::Number(hh as f64)),
                ("LowLow".to_string(), JsonValue::Number(ll as f64)),
                ("HighLow".to_string(), JsonValue::Number(hl as f64)),
                ("LowHigh".to_string(), JsonValue::Number(lh as f64)),
                ("NotSignificant".to_string(), JsonValue::Number(ns as f64)),
            ]),
        ),
    ];
    if include_arrays {
        fields.push((
            "local_i".to_string(),
            JsonValue::Array(
                lisa.local_i
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        fields.push((
            "spatial_lag".to_string(),
            JsonValue::Array(
                lisa.spatial_lag
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        fields.push((
            "expected".to_string(),
            JsonValue::Array(
                lisa.expected
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        fields.push((
            "variance".to_string(),
            JsonValue::Array(
                lisa.variance
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        fields.push((
            "z_score".to_string(),
            JsonValue::Array(
                lisa.z_score
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        fields.push((
            "p_analytical".to_string(),
            JsonValue::Array(
                lisa.p_analytical
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        if let Some(ref p2) = lisa.p_permutation_two_sided {
            fields.push((
                "p_permutation_two_sided".to_string(),
                JsonValue::Array(p2.iter().copied().map(JsonValue::Number).collect()),
            ));
        }
        fields.push((
            "quadrants".to_string(),
            JsonValue::Array(
                lisa.quadrants
                    .iter()
                    .map(|q| {
                        JsonValue::String(
                            match q {
                                LisaQuadrant::HighHigh => "HH",
                                LisaQuadrant::LowHigh => "LH",
                                LisaQuadrant::LowLow => "LL",
                                LisaQuadrant::HighLow => "HL",
                                LisaQuadrant::NotSignificant => "NS",
                            }
                            .to_string(),
                        )
                    })
                    .collect(),
            ),
        ));
    }
    JsonValue::Object(fields)
}

fn getis_ord_to_json(g: &GetisOrdResult, include_arrays: bool) -> JsonValue {
    let hotspots = g
        .statistics
        .iter()
        .zip(g.is_significant.iter())
        .filter(|&(&z, &sig)| sig && z > 0.0)
        .count();
    let coldspots = g
        .statistics
        .iter()
        .zip(g.is_significant.iter())
        .filter(|&(&z, &sig)| sig && z < 0.0)
        .count();
    let min_z = g.statistics.iter().copied().fold(f64::INFINITY, f64::min);
    let max_z = g
        .statistics
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let mut fields = vec![
        ("star".to_string(), JsonValue::Bool(g.star)),
        ("hotspots".to_string(), JsonValue::Number(hotspots as f64)),
        ("coldspots".to_string(), JsonValue::Number(coldspots as f64)),
        ("min_z".to_string(), JsonValue::Number(min_z)),
        ("max_z".to_string(), JsonValue::Number(max_z)),
    ];
    if include_arrays {
        fields.push((
            "statistics".to_string(),
            JsonValue::Array(
                g.statistics
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        fields.push((
            "p_analytical".to_string(),
            JsonValue::Array(
                g.p_analytical
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ));
        if let Some(ref p2) = g.p_permutation_two_sided {
            fields.push((
                "p_permutation_two_sided".to_string(),
                JsonValue::Array(p2.iter().copied().map(JsonValue::Number).collect()),
            ));
        }
        fields.push((
            "is_significant".to_string(),
            JsonValue::Array(
                g.is_significant
                    .iter()
                    .copied()
                    .map(JsonValue::Bool)
                    .collect(),
            ),
        ));
    }
    JsonValue::Object(fields)
}

fn ols_to_json(ols: &OlsFit, x_names: &[String]) -> JsonValue {
    let coeffs: Vec<JsonValue> = x_names
        .iter()
        .enumerate()
        .map(|(j, name)| {
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::String(name.clone())),
                ("estimate".to_string(), JsonValue::Number(ols.betas[j])),
                (
                    "std_error".to_string(),
                    JsonValue::Number(ols.std_errors[j]),
                ),
                (
                    "hc1_std_error".to_string(),
                    JsonValue::Number(ols.hc1_std_errors[j]),
                ),
                ("t_stat".to_string(), JsonValue::Number(ols.t_stats[j])),
                ("p_value".to_string(), JsonValue::Number(ols.p_values[j])),
            ])
        })
        .collect();
    JsonValue::Object(vec![
        ("coefficients".to_string(), JsonValue::Array(coeffs)),
        ("sse".to_string(), JsonValue::Number(ols.sse)),
        ("sigma2_ml".to_string(), JsonValue::Number(ols.sigma2_ml)),
        ("sigma2_dof".to_string(), JsonValue::Number(ols.sigma2_dof)),
        ("log_lik".to_string(), JsonValue::Number(ols.log_lik)),
        ("r2".to_string(), JsonValue::Number(ols.r2)),
        ("adj_r2".to_string(), JsonValue::Number(ols.adj_r2)),
        ("aic".to_string(), JsonValue::Number(ols.aic)),
        ("bic".to_string(), JsonValue::Number(ols.bic)),
    ])
}

fn test_stat_to_json(t: &TestStatistic) -> JsonValue {
    JsonValue::Object(vec![
        ("name".to_string(), JsonValue::String(t.name.to_string())),
        ("statistic".to_string(), JsonValue::Number(t.statistic)),
        ("df".to_string(), JsonValue::Number(t.df as f64)),
        ("p_value".to_string(), JsonValue::Number(t.p_value)),
    ])
}

fn lm_to_json(lm: &AnselinLmDiagnostics) -> JsonValue {
    JsonValue::Object(vec![
        ("lm_error".to_string(), test_stat_to_json(&lm.lm_error)),
        ("lm_lag".to_string(), test_stat_to_json(&lm.lm_lag)),
        ("rlm_error".to_string(), test_stat_to_json(&lm.rlm_error)),
        ("rlm_lag".to_string(), test_stat_to_json(&lm.rlm_lag)),
        ("lm_sarma".to_string(), test_stat_to_json(&lm.lm_sarma)),
    ])
}

fn coeff_to_json(c: &CoefficientEstimate) -> JsonValue {
    JsonValue::Object(vec![
        ("name".to_string(), JsonValue::String(c.name.clone())),
        ("estimate".to_string(), JsonValue::Number(c.estimate)),
        ("std_error".to_string(), JsonValue::Number(c.std_error)),
        ("z_stat".to_string(), JsonValue::Number(c.z_stat)),
        ("p_value".to_string(), JsonValue::Number(c.p_value)),
    ])
}

fn mle_to_json(m: &SpatialMleResult) -> JsonValue {
    let kind_str = match m.kind {
        SpatialModelKind::Sar => "SAR",
        SpatialModelKind::Sem => "SEM",
        SpatialModelKind::Sdm => "SDM",
    };
    let param_name = match m.kind {
        SpatialModelKind::Sem => "lambda",
        SpatialModelKind::Sar | SpatialModelKind::Sdm => "rho",
    };
    let mut fields = vec![
        ("kind".to_string(), JsonValue::String(kind_str.to_string())),
        ("n".to_string(), JsonValue::Number(m.n as f64)),
        ("k_x".to_string(), JsonValue::Number(m.k_x as f64)),
        ("k_wx".to_string(), JsonValue::Number(m.k_wx as f64)),
        (
            "spatial_param_name".to_string(),
            JsonValue::String(param_name.to_string()),
        ),
        (
            "spatial_param".to_string(),
            JsonValue::Number(m.spatial_param),
        ),
        (
            "spatial_param_se".to_string(),
            JsonValue::Number(m.spatial_param_se),
        ),
        (
            "spatial_param_z".to_string(),
            JsonValue::Number(m.spatial_param_z),
        ),
        (
            "spatial_param_p".to_string(),
            JsonValue::Number(m.spatial_param_p),
        ),
        (
            "betas".to_string(),
            JsonValue::Array(m.betas.iter().map(coeff_to_json).collect()),
        ),
        (
            "thetas".to_string(),
            JsonValue::Array(m.thetas.iter().map(coeff_to_json).collect()),
        ),
        ("sigma2_ml".to_string(), JsonValue::Number(m.sigma2_ml)),
        ("sigma2_dof".to_string(), JsonValue::Number(m.sigma2_dof)),
        ("log_lik".to_string(), JsonValue::Number(m.log_lik)),
        ("log_lik_ols".to_string(), JsonValue::Number(m.log_lik_ols)),
        ("aic".to_string(), JsonValue::Number(m.aic)),
        ("bic".to_string(), JsonValue::Number(m.bic)),
        ("lr_vs_ols".to_string(), test_stat_to_json(&m.lr_vs_ols)),
        (
            "wald_spatial".to_string(),
            test_stat_to_json(&m.wald_spatial),
        ),
        (
            "pseudo_r2_nagelkerke".to_string(),
            JsonValue::Number(m.pseudo_r2_nagelkerke),
        ),
        (
            "pseudo_r2_corr".to_string(),
            JsonValue::Number(m.pseudo_r2_corr),
        ),
        (
            "iterations".to_string(),
            JsonValue::Number(m.iterations as f64),
        ),
        (
            "logdet_evals".to_string(),
            JsonValue::Number(m.logdet_evals as f64),
        ),
    ];
    if let Some(r2f) = m.pseudo_r2_full {
        fields.push(("pseudo_r2_full".to_string(), JsonValue::Number(r2f)));
    }
    JsonValue::Object(fields)
}

fn impact_component_to_json(c: &ImpactComponentStats) -> JsonValue {
    JsonValue::Object(vec![
        ("point".to_string(), JsonValue::Number(c.point)),
        ("mc_mean".to_string(), JsonValue::Number(c.mc_mean)),
        (
            "mc_std_error".to_string(),
            JsonValue::Number(c.mc_std_error),
        ),
        ("z_stat".to_string(), JsonValue::Number(c.z_stat)),
        (
            "p_value_normal".to_string(),
            JsonValue::Number(c.p_value_normal),
        ),
        (
            "p_value_empirical".to_string(),
            JsonValue::Number(c.p_value_empirical),
        ),
        ("ci_lower".to_string(), JsonValue::Number(c.ci_lower)),
        ("ci_upper".to_string(), JsonValue::Number(c.ci_upper)),
    ])
}

fn var_impact_to_json(v: &VariableImpact) -> JsonValue {
    JsonValue::Object(vec![
        ("name".to_string(), JsonValue::String(v.name.clone())),
        (
            "col_index".to_string(),
            JsonValue::Number(v.col_index as f64),
        ),
        ("direct".to_string(), impact_component_to_json(&v.direct)),
        (
            "indirect".to_string(),
            impact_component_to_json(&v.indirect),
        ),
        ("total".to_string(), impact_component_to_json(&v.total)),
    ])
}

fn impacts_to_json(imp: &ImpactsResult) -> JsonValue {
    let kind_str = match imp.model_kind {
        SpatialModelKind::Sar => "SAR",
        SpatialModelKind::Sem => "SEM",
        SpatialModelKind::Sdm => "SDM",
    };
    JsonValue::Object(vec![
        (
            "model_kind".to_string(),
            JsonValue::String(kind_str.to_string()),
        ),
        (
            "draws_accepted".to_string(),
            JsonValue::Number(imp.draws_accepted as f64),
        ),
        (
            "draws_rejected".to_string(),
            JsonValue::Number(imp.draws_rejected as f64),
        ),
        ("conf_level".to_string(), JsonValue::Number(imp.conf_level)),
        (
            "variables".to_string(),
            JsonValue::Array(imp.variables.iter().map(var_impact_to_json).collect()),
        ),
    ])
}
