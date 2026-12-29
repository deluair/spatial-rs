# Data Provenance

This document records the empirical public datasets available in `$REAL_DATA_DIR` (`/Volumes/T7/rust-econ-fleet/real_data`) and the deterministic parity/scale benchmark specifications used for `spatial-rs`.

No empirical data files larger than 2 MB are committed to git; `benchmarks/data/*.csv` is gitignored.

## 1. Real Empirical Datasets Verified in `$REAL_DATA_DIR`

### 1.1 CDC PLACES + ACS Social Determinants of Health (`cdc_places_acs_real.csv`)

- **Local fleet path**: `$REAL_DATA_DIR/cdc_places_acs_real.csv`
- **Primary agency source**: Centers for Disease Control and Prevention (CDC) PLACES: Local Data for Better Health, linked with U.S. Census Bureau American Community Survey (ACS) 5-Year Estimates (`2017-2021`).
- **Observed file size**: 2,737,007 bytes (~2.61 MiB; exceeds 2 MB git cap and remains external/gitignored).
- **Observed row count**: 20,000 data rows (20,001 lines including header).
- **Geographic coverage**: 29 U.S. states, 228 counties, 2,693 unique Census tracts.
- **Columns**:
  `acs_period`, `state_abbr`, `state_desc`, `county_name`, `county_fips`, `tract_fips`, `measure_id`, `measure_name`, `short_question_text`, `data_value`, `moe`, `total_population`.
- **Measures present (`measure_id`, row count)**:
  - `CROWD` (Crowding among housing units): 2,366
  - `HCOST` (Housing cost burden): 2,211
  - `SNGPNT` (Single-parent households): 2,210
  - `AGE65` (Persons aged 65 years and older): 2,208
  - `BROAD` (Lack of broadband internet): 2,206
  - `REMNRTY` (Racial/ethnic minority status): 2,206
  - `UNEMP` (Unemployment): 2,200
  - `POV150` (Below 150% poverty level): 2,197
  - `NOHSDP` (No high school diploma): 2,196
- **Empirical validation role**: Pivoting `measure_id` into wide tract-level or county-level cross-sections yields a real multivariate spatial socioeconomic panel (e.g., modeling `POV150` or `UNEMP` as a function of `NOHSDP`, `HCOST`, `CROWD`, `SNGPNT`, `BROAD`, `AGE65`, `REMNRTY`, `log(total_population)`).

### 1.2 CDC NCHS USALEEP Tract Life Expectancy (`cdc_usaleep_real.csv`)

- **Local fleet path**: `$REAL_DATA_DIR/cdc_usaleep_real.csv`
- **Primary agency source**: CDC National Center for Health Statistics (NCHS), U.S. Small-area Life Expectancy Estimates Project (USALEEP), period `2010-2015`, 2010 Census tract vintage.
- **Observed file size**: 1,137,880 bytes (~1.09 MiB).
- **Observed row count**: 20,000 data rows (20,001 lines including header).
- **Columns**:
  `tract_fips_10`, `state_fips`, `county_fips_10`, `tract_code_10`, `le_birth_yr`, `se_le_birth_yr`, `abridged_lt_flag`, `usaleep_period`, `tract_vintage`.
- **Empirical validation role**: Real census-tract outcome (`le_birth_yr`, with standard error `se_le_birth_yr`) for spatial autocorrelation diagnostics (Moran's $I$, Geary's $C$, LISA, Getis-Ord $G_i^*$) and tract-level SAR/SEM/SDM specifications when joined on `tract_fips` / `county_fips`.

## 2. Scale & Reference Parity Benchmarks

1. **Continental U.S. County Scale Benchmark**: $n = 3{,}108$ spatial units (matching the 3,108 contiguous U.S. counties), $k = 6$ nearest-neighbor row-normalized spatial weights matrix $W$, $p = 6$ covariates (plus intercept), and $M = 9{,}999$ parallel Monte Carlo permutations for Moran's $I$, Geary's $C$, LISA, and Getis-Ord $G_i^*$.
2. **Numerical Parity Benchmark**: $n = 400$ spatial units ($20 \times 20$ Queen contiguity and $k = 6$ asymmetric k-NN weights) verified against R (`spdep` / `spatialreg`) and Python PySAL (`esda` / `spreg`) within:
   - $\le 10^{-10}$ absolute error on Global Moran's $I$, Geary's $C$, analytical moments, Local Moran's $I_i$, and Getis-Ord $G_i^*$.
   - $\le 10^{-7}$ absolute error on SAR, SEM, and SDM MLE estimates ($\hat{\rho}$, $\hat{\lambda}$, $\hat{\beta}$, $\hat{\theta}$, $\hat{\sigma}^2$, maximized log-likelihood $\ell$, and asymptotic standard errors).
