# Real Empirical Public-Data Replication & Provenance — `spatial-rs`

**Generated automatically from live compiled pure-Rust `spatial` (`spatial-cli`) outputs**  
**Replication Script:** [`examples/real_data_analysis.py`](../examples/real_data_analysis.py)  
**Run Timestamp (UTC):** `2026-12-29T17:12:20Z`  
**Engine:** `spatial` v`0.1.0` (std-only (zero external crates), `arm64`, `18` threads)  
**Inference Settings:** $M = 9,999$ parallel permutations, $B = 1,000$ LeSage–Pace Monte Carlo draws, deterministic seed `42`

---

## 1. Federal Agency Data Provenance & Sample Accounting

All estimates in this report are computed directly on unmodified U.S. federal micro-geography datasets stored externally in `$REAL_DATA_DIR` (never committed to git; derived analysis slices are written exclusively to gitignored `benchmarks/data/*.csv`).

| Primary Federal Agency | Local File (`$REAL_DATA_DIR`) | Vintage / Period | Size (bytes) | Raw Rows | Raw Geographic Span | SHA-256 (prefix) |
| --- | --- | --- | ---: | ---: | --- | --- |
| CDC PLACES + U.S. Census Bureau ACS | `cdc_places_acs_real.csv` | ACS 5-Year `2017-2021` | 2,737,007 | 20,000 | 29 states / 228 counties / 2,693 tracts | `9cc874311760e74c...` |
| CDC National Center for Health Statistics (NCHS) USALEEP | `cdc_usaleep_real.csv` | Period `2010-2015` (2010 tract vintage) | 1,137,880 | 20,000 | 14 states / 604 counties / 20,000 tracts | `9d7b9f308a92b0de...` |

### Exact Complete-Case & Linkage Accounting

1. **Study I (`cdc_places_acs_real.csv` -> Native `spatial` CLI ingestion):**
   - Raw file contains **20,000 rows** spanning **29 states**, **228 counties**, and **2,693 unique Census tracts** (2,689 tracts with at least one non-missing numeric `data_value`).
   - Requiring complete non-missing observations across all 9 ACS SDOH measures (`POV150`, `NOHSDP`, `HCOST`, `CROWD`, `SNGPNT`, `BROAD`, `AGE65`, `REMNRTY`, `UNEMP`) yields **$n = 2,149$ Census tracts** across **106 counties** and **4 states**: `AL` (1,429), `AZ` (545), `AK` (174), `WV` (1). *(Note: Because the 20,000-row CDC Socrata extract is ordered alphabetically by state/measure, complete 9-measure coverage concentrates in AL, AZ, AK, and 1 WV tract; we report both the raw-file span and the exact estimation-sample span transparently.)*
   - Under `spatial-cli`'s native FIPS-hierarchy Euclidean $k = 6$ nearest-neighbor weights (`[state*100 + county*0.1, tract*1e-4]`), **12,880 / 12,894 (99.89%)** of directed edges connect tracts within the same state and **12,384 / 12,894 (96.04%)** connect tracts within the same county. We also verify robustness against strictly within-county COO weights (`100.00%` same-county links; 12,474 edges across 93 multi-tract counties and 13 single-tract-county islands handled via `IslandPolicy::ZeroRow`).

2. **Study II (`cdc_usaleep_real.csv` $\bowtie$ `cdc_places_acs_real.csv` -> Exact 11-digit `tract_fips` inner join):**
   - Exact 11-digit Census tract FIPS join between CDC NCHS USALEEP (`2010–2015`, 2010 tract vintage) and complete-case CDC PLACES + ACS (`2017–2021`) with positive `total_population` yields **$n = 1,380$ Census tracts** across **99 counties** and **3 states**: `AL` (866), `AZ` (380), `AK` (134).
   - Under $k = 6$ FIPS-hierarchy nearest-neighbor weights, **8,280 / 8,280 (100.00%)** of edges are within-state and **7,710 / 8,280 (93.12%)** are within-county.
   - **Methodological Disclosure:** USALEEP life expectancy covers `2010–2015` (the latest NCHS small-area tract life-table release) while ACS SDOH covariates cover `2017–2021`, and spatial proximity uses Census FIPS tract-numbering hierarchy rather than polygon shapefiles. Estimates therefore represent cross-sectional spatial associations across persistent neighborhood deprivation structures rather than causal treatment effects.

---

## 2. Study I — Spatial Determinants of Census-Tract Poverty (`POV150`, $n = 2,149$)

**Specification:** $\text{POV150}_i$ (% of tract residents below 150% of the federal poverty line) regressed on all 8 observed ACS SDOH covariates (`NOHSDP`, `HCOST`, `CROWD`, `SNGPNT`, `BROAD`, `AGE65`, `REMNRTY`, `UNEMP`). Baseline spatial weights: row-standardized $k = 6$ nearest neighbors ($S_0 = 2149.0$, $S_1 = 645.11$, $S_2 = 8881.22$, $\text{nnz} = 12,894$, 0 islands).

### 2.1 Descriptive Statistics ($n = 2,149$ Tracts)

| Variable | Measure Description | Mean | SD | Min | P25 | Median | P75 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `POV150` | Below 150% Poverty Level (%) | 26.69 | 15.64 | 0.00 | 14.70 | 24.20 | 36.00 | 91.30 |
| `NOHSDP` | No High School Diploma (%) | 13.37 | 9.32 | 0.00 | 5.90 | 11.90 | 18.60 | 54.00 |
| `HCOST` | Housing Cost Burden (%) | 25.10 | 11.81 | 0.00 | 16.50 | 22.90 | 32.00 | 89.30 |
| `CROWD` | Crowding Among Housing Units (%) | 3.28 | 5.01 | 0.00 | 0.00 | 1.60 | 4.20 | 48.10 |
| `SNGPNT` | Single-Parent Households (%) | 7.25 | 5.93 | 0.00 | 3.10 | 6.00 | 9.90 | 44.60 |
| `BROAD` | Lack of Broadband Internet (%) | 18.47 | 13.08 | 0.00 | 8.80 | 15.80 | 25.10 | 94.60 |
| `AGE65` | Persons Aged 65 Years and Older (%) | 17.10 | 10.26 | 0.00 | 11.30 | 16.00 | 20.80 | 90.40 |
| `REMNRTY` | Racial/Ethnic Minority Status (%) | 41.89 | 28.57 | 0.00 | 18.10 | 35.30 | 63.80 | 100.00 |
| `UNEMP` | Unemployment Rate (%) | 6.17 | 5.04 | 0.00 | 2.70 | 4.90 | 8.20 | 38.30 |

### 2.2 Global & Local Spatial Autocorrelation, Anselin LM Battery & Nested Specification Tests

| Diagnostic / Test | Statistic | Scale / df | Analytical $p$-value | Empirical Conclusion |
| --- | ---: | ---: | ---: | --- |
| Global Moran's $I$ ($y$) | 0.403367 | $z_{\text{rand}} = +34.23$ | 9.03e-257 | Perm $p = 0.0002$ ($M=9,999$) |
| Global Geary's $C$ ($y$) | 0.598897 | $z_{\text{rand}} = -30.08$ | 9.78e-199 | Perm $p = 0.0002$ ($M=9,999$) |
| Cliff–Ord OLS Residual Moran's $I$ | 0.189565 | $z = +16.31$ | 8.17e-60 | Unmodeled spatial error/lag in OLS |
| Anselin $LM_{\text{error}}$ ($\chi^2_1$) | 257.2504 | df = 1 | 6.82e-58 | Strong spatial error signal |
| Anselin $LM_{\text{lag}}$ ($\chi^2_1$) | 191.5120 | df = 1 | 1.49e-43 | Strong spatial lag signal |
| Robust $RLM_{\text{error}}$ ($\chi^2_1$) | 100.6041 | df = 1 | 1.12e-23 | Persists conditioning on lag |
| Robust $RLM_{\text{lag}}$ ($\chi^2_1$) | 34.8658 | df = 1 | 3.53e-09 | Persists conditioning on error |
| Portmanteau $LM_{\text{SARMA}}$ ($\chi^2_2$) | 292.1161 | df = 2 | 3.70e-64 | Joint lag + error rejection |
| Nested LR: SDM vs. SAR ($H_0: \theta = 0$, df=8) | 168.0814 | df = 8 | 3.25e-32 | Rejects SAR in favor of SDM |
| Common Factor LR: SDM vs. SEM ($H_0: \theta + \rho\beta^* = 0$, df=8) | 112.2840 | df = 8 | 1.29e-20 | Rejects SEM in favor of SDM |
| Wald Durbin ($H_0: \theta = 0$, df=8) | 179.8622 | df = 8 | 1.10e-34 | Confirms covariate spillovers |

- **Local Moran's $I_i$ (LISA, $\alpha = 0.05$, $M = 9,999$ conditional permutations):** **192 High-High** concentrated poverty clusters, **359 Low-Low** affluent clusters, **33 High-Low** and **37 Low-High** spatial outliers, and **1,528 Not Significant** tracts. Exact proportionality check $\sum I_i / S_0 = 0.403367$ matches Global Moran's $I = 0.403367$.
- **Getis–Ord $G_i^*$ ($\alpha = 0.05$, $M = 9,999$ conditional permutations):** **229 poverty hot spots** and **392 cold spots**, with $G_i^*$ $z$-scores spanning `[-3.52, 6.64]`.

### 2.3 Main Spatial Regression Results: OLS vs. SAR, SEM & SDM MLE

*Standard errors in parentheses: White HC1 for OLS; exact Expected Fisher Information for SAR, SEM, and SDM; Lee (2004) QMLE sandwich SEs shown alongside SDM to guard against non-Gaussian tract residuals (outcome kurtosis $b_2 = 3.51$). Significance: `***` $p < 0.001$, `**` $p < 0.01$, `*` $p < 0.05$.*

| Term | OLS (HC1 SE) | SAR MLE (Fisher) | SEM MLE (Fisher) | SDM MLE (Fisher) | SDM QMLE SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `intercept` | -3.1394*** (0.5753) | -6.4968*** (0.6689) | -2.1315** (0.7626) | -4.0657*** (0.8882) | (0.8884) |
| `NOHSDP` | +0.3425*** (0.0293) | +0.3031*** (0.0244) | +0.3370*** (0.0276) | +0.3304*** (0.0287) | (0.0287) |
| `HCOST` | +0.4873*** (0.0278) | +0.4716*** (0.0177) | +0.4684*** (0.0189) | +0.4781*** (0.0191) | (0.0191) |
| `CROWD` | +0.0099 (0.0498) | +0.0575 (0.0415) | +0.1874*** (0.0482) | +0.3190*** (0.0506) | (0.0506) |
| `SNGPNT` | +0.4092*** (0.0496) | +0.3979*** (0.0369) | +0.3582*** (0.0363) | +0.3513*** (0.0358) | (0.0358) |
| `BROAD` | +0.4599*** (0.0190) | +0.3895*** (0.0173) | +0.3687*** (0.0198) | +0.3106*** (0.0213) | (0.0213) |
| `AGE65` | -0.0581** (0.0211) | -0.0493* (0.0194) | -0.0533* (0.0230) | -0.0548* (0.0244) | (0.0244) |
| `REMNRTY` | -0.0070 (0.0109) | -0.0260** (0.0092) | +0.0205 (0.0109) | +0.0407*** (0.0123) | (0.0123) |
| `UNEMP` | +0.4559*** (0.0477) | +0.4416*** (0.0396) | +0.4316*** (0.0390) | +0.4008*** (0.0386) | (0.0386) |
| `W_NOHSDP` | — | — | — | -0.1150** (0.0424) | (0.0424) |
| `W_HCOST` | — | — | — | -0.1030** (0.0357) | (0.0357) |
| `W_CROWD` | — | — | — | -0.4477*** (0.0711) | (0.0711) |
| `W_SNGPNT` | — | — | — | +0.0382 (0.0812) | (0.0812) |
| `W_BROAD` | — | — | — | +0.0605 (0.0334) | (0.0334) |
| `W_AGE65` | — | — | — | +0.0144 (0.0335) | (0.0335) |
| `W_REMNRTY` | — | — | — | -0.0767*** (0.0171) | (0.0171) |
| `W_UNEMP` | — | — | — | -0.1508 (0.0812) | (0.0812) |
| Spatial $\hat{\rho}$ / $\hat{\lambda}$ | — | +0.2382*** (0.0186) | +0.4634*** (0.0249) | +0.3747*** (0.0279) | (0.0279) |
| $\hat{\sigma}^2_{\text{ML}}$ | 72.2642 | 66.5991 | 63.0219 | 60.6982 | 60.6982 |
| Log-Likelihood $\ell$ | -7648.51 | -7569.99 | -7542.10 | -7485.95 | -7485.95 |
| AIC | 15317.02 | 15161.99 | 15106.19 | 15009.91 | 15009.91 |
| BIC | 15373.75 | 15224.39 | 15168.59 | 15117.69 | 15117.69 |
| Nagelkerke / OLS $R^2$ | 0.7044 | 0.7252 | 0.7323 | 0.7459 | 0.7459 |

### 2.4 LeSage & Pace (2009) SDM Impact Decomposition ($B = 1,000$ MC Draws)

| Covariate | Direct | SE | 95% CI | Indirect (Spillover) | SE | 95% CI | Total | SE | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NOHSDP` | +0.3310*** | (0.0279) | [+0.2794, +0.3862] | +0.0135 | (0.0543) | [-0.0942, +0.1172] | +0.3445*** | (0.0535) | [+0.2366, +0.4476] |
| `HCOST` | +0.4835*** | (0.0185) | [+0.4476, +0.5208] | +0.1165* | (0.0454) | [+0.0291, +0.2075] | +0.6000*** | (0.0474) | [+0.5123, +0.6932] |
| `CROWD` | +0.2960*** | (0.0489) | [+0.2005, +0.3896] | -0.5019*** | (0.0932) | [-0.6846, -0.3244] | -0.2059* | (0.0899) | [-0.3928, -0.0385] |
| `SNGPNT` | +0.3632*** | (0.0372) | [+0.2928, +0.4393] | +0.2597* | (0.1192) | [+0.0304, +0.5007] | +0.6229*** | (0.1302) | [+0.3710, +0.8842] |
| `BROAD` | +0.3230*** | (0.0217) | [+0.2776, +0.3639] | +0.2705*** | (0.0413) | [+0.1905, +0.3512] | +0.5935*** | (0.0383) | [+0.5146, +0.6725] |
| `AGE65` | -0.0552* | (0.0239) | [-0.1011, -0.0060] | -0.0094 | (0.0454) | [-0.1057, +0.0765] | -0.0646 | (0.0421) | [-0.1470, +0.0210] |
| `REMNRTY` | +0.0364** | (0.0120) | [+0.0131, +0.0590] | -0.0940*** | (0.0218) | [-0.1365, -0.0508] | -0.0576** | (0.0205) | [-0.0984, -0.0155] |
| `UNEMP` | +0.4008*** | (0.0410) | [+0.3241, +0.4781] | -0.0009 | (0.1262) | [-0.2475, +0.2302] | +0.3999** | (0.1397) | [+0.1210, +0.6539] |

**Key Empirical Takeaways (Study I):**
- **Spatial model selection is unambiguous:** OLS explains $R^2 = 0.7044$ of tract poverty variance, yet leaves massive residual spatial autocorrelation ($I_{\text{resid}} = 0.1896$, $z = 16.31$, $p = 8.17e-60$). Both robust LM tests reject strongly ($RLM_{\text{err}} = 100.60$, $RLM_{\text{lag}} = 34.87$), and nested likelihood-ratio tests decisively select **SDM** ($\hat{\rho} = 0.3747$, $\text{AIC} = 15009.91$) over both SAR ($\text{LR} = 168.08$, $p = 3.25e-32$) and SEM (Common Factor $\text{LR} = 112.28$, $p = 1.29e-20$).
- **Significant neighborhood spillovers:** Under the SDM LeSage–Pace decomposition, a 1 percentage-point increase in **lack of broadband internet (`BROAD`)** raises poverty by `+0.3230` pp locally plus `+0.2705` pp in neighboring tracts (total `+0.5935` pp, $p = 2.89e-54$); **housing cost burden (`HCOST`)** adds `+0.4835` pp direct and `+0.1165` pp indirect spillover (total `+0.6000` pp); **single-parent households (`SNGPNT`)** add `+0.3632` pp direct and `+0.2597` pp indirect (total `+0.6229` pp).
- **Robustness to Lee (2004) QMLE SEs:** Under Lee (2004) quasi-maximum-likelihood sandwich covariance, SDM standard errors agree closely with exact Expected Fisher Information SEs (within `2.36e-05` on $\hat{\rho}$ and `1.41e-04` across $\hat{\beta}$), confirming that non-Gaussian kurtosis does not distort inference on $\hat{\rho}$ or primary SDOH determinants.

### 2.5 Spatial Weights ($W$) Matrix Sensitivity (Study I)

| Spatial Weights Specification | Edges (`nnz`) | Moran's $I$ | SAR $\hat{\rho}$ (SE) | SEM $\hat{\lambda}$ (SE) | SDM $\hat{\rho}$ (SE) | SDM $\ell$ | SDM AIC | Rust ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIPS k-NN ($k=4$, row-std) | 8,596 | 0.4478 | +0.2105 (0.0173) | +0.3777 (0.0236) | +0.3099 (0.0252) | -7492.70 | 15023.41 | 66.0 |
| FIPS k-NN ($k=6$, row-std) | 12,894 | 0.4034 | +0.2382 (0.0186) | +0.4634 (0.0249) | +0.3747 (0.0279) | -7485.95 | 15009.91 | 87.0 |
| FIPS k-NN ($k=8$, row-std) | 17,192 | 0.3718 | +0.2513 (0.0196) | +0.5136 (0.0259) | +0.3987 (0.0306) | -7484.49 | 15006.97 | 88.2 |
| FIPS k-NN ($k=10$, row-std) | 21,490 | 0.3532 | +0.2538 (0.0202) | +0.5522 (0.0268) | +0.4184 (0.0330) | -7479.92 | 14997.84 | 102.3 |
| Within-county COO ($k \le 6$, 100% same-county, 13 islands) | 12,474 | 0.4079 | +0.2274 (0.0181) | +0.4456 (0.0246) | +0.3570 (0.0273) | -7480.37 | 14998.74 | 80.4 |

---

## 3. Study II — Cross-Agency Linked Tract Life Expectancy (`le_birth_yr`, $n = 1,380$)

**Specification:** Observed CDC NCHS USALEEP tract-level **life expectancy at birth (`le_birth_yr`, years)** regressed on all 9 ACS SDOH indicators plus `LOG_POP` ($\ln(\text{total\_population})$). Baseline spatial weights: row-standardized $k = 6$ nearest neighbors ($S_0 = 1380.0$, $S_1 = 413.39$, $S_2 = 5714.83$, $\text{nnz} = 8,280$, 0 islands).

### 3.1 Descriptive Statistics ($n = 1,380$ Exact-Matched Tracts)

| Variable | Measure Description | Mean | SD | Min | P25 | Median | P75 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `le_birth_yr` | Life Expectancy at Birth (years) | 75.75 | 3.81 | 63.60 | 73.20 | 75.80 | 78.30 | 89.30 |
| `POV150` | Below 150% Poverty Level (%) | 28.07 | 14.96 | 1.50 | 16.70 | 26.30 | 37.70 | 85.60 |
| `NOHSDP` | No High School Diploma (%) | 14.26 | 9.28 | 0.00 | 7.00 | 13.40 | 19.00 | 54.00 |
| `HCOST` | Housing Cost Burden (%) | 25.79 | 11.14 | 3.80 | 17.30 | 23.85 | 32.92 | 69.00 |
| `CROWD` | Crowding Among Housing Units (%) | 3.68 | 5.31 | 0.00 | 0.50 | 1.90 | 4.50 | 48.10 |
| `SNGPNT` | Single-Parent Households (%) | 7.61 | 5.70 | 0.00 | 3.70 | 6.50 | 10.20 | 44.60 |
| `BROAD` | Lack of Broadband Internet (%) | 19.91 | 13.20 | 0.30 | 10.30 | 17.20 | 26.80 | 94.60 |
| `AGE65` | Persons Aged 65 Years and Older (%) | 16.95 | 7.60 | 1.00 | 12.00 | 16.30 | 20.90 | 84.70 |
| `REMNRTY` | Racial/Ethnic Minority Status (%) | 45.85 | 28.97 | 0.70 | 21.37 | 39.65 | 70.30 | 100.00 |
| `UNEMP` | Unemployment Rate (%) | 6.58 | 4.94 | 0.00 | 3.30 | 5.30 | 8.60 | 38.30 |
| `LOG_POP` | Log Total Tract Population (ln) | 8.15 | 0.47 | 6.08 | 7.87 | 8.23 | 8.48 | 9.29 |

### 3.2 Global & Local Spatial Autocorrelation, Anselin LM Battery & Nested Specification Tests

| Diagnostic / Test | Statistic | Scale / df | Analytical $p$-value | Empirical Conclusion |
| --- | ---: | ---: | ---: | --- |
| Global Moran's $I$ ($y$) | 0.426980 | $z_{\text{rand}} = +29.11$ | 2.98e-186 | Perm $p = 0.0002$ ($M=9,999$) |
| Global Geary's $C$ ($y$) | 0.560468 | $z_{\text{rand}} = -26.78$ | 5.09e-158 | Perm $p = 0.0002$ ($M=9,999$) |
| Cliff–Ord OLS Residual Moran's $I$ | 0.178366 | $z = +12.45$ | 1.36e-35 | Unmodeled spatial error/lag in OLS |
| Anselin $LM_{\text{error}}$ ($\chi^2_1$) | 146.5620 | df = 1 | 9.78e-34 | Strong spatial error signal |
| Anselin $LM_{\text{lag}}$ ($\chi^2_1$) | 205.2600 | df = 1 | 1.49e-46 | Strong spatial lag signal |
| Robust $RLM_{\text{error}}$ ($\chi^2_1$) | 4.6383 | df = 1 | 0.0313 | Persists conditioning on lag |
| Robust $RLM_{\text{lag}}$ ($\chi^2_1$) | 63.3363 | df = 1 | 1.74e-15 | Persists conditioning on error |
| Portmanteau $LM_{\text{SARMA}}$ ($\chi^2_2$) | 209.8983 | df = 2 | 2.64e-46 | Joint lag + error rejection |
| Nested LR: SDM vs. SAR ($H_0: \theta = 0$, df=10) | 63.0952 | df = 10 | 9.36e-10 | Rejects SAR in favor of SDM |
| Common Factor LR: SDM vs. SEM ($H_0: \theta + \rho\beta^* = 0$, df=10) | 89.2540 | df = 10 | 7.53e-15 | Rejects SEM in favor of SDM |
| Wald Durbin ($H_0: \theta = 0$, df=10) | 64.3470 | df = 10 | 5.40e-10 | Confirms covariate spillovers |

- **Local Moran's $I_i$ (LISA, $\alpha = 0.05$, $M = 9,999$ conditional permutations):** **188 High-High** longevity clusters, **156 Low-Low** shortened-longevity clusters, **24 High-Low** and **29 Low-High** spatial outliers, and **983 Not Significant** tracts. Exact proportionality check $\sum I_i / S_0 = 0.426980$ matches Global Moran's $I = 0.426980$.
- **Getis–Ord $G_i^*$ ($\alpha = 0.05$, $M = 9,999$ conditional permutations):** **217 high-longevity hot spots** and **180 low-longevity cold spots**, with $G_i^*$ $z$-scores spanning `[-4.32, 4.48]`.

### 3.3 Main Spatial Regression Results: OLS vs. SAR, SEM & SDM MLE

| Term | OLS (HC1 SE) | SAR MLE (Fisher) | SEM MLE (Fisher) | SDM MLE (Fisher) | SDM QMLE SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `intercept` | +72.6958*** (1.7117) | +44.4096*** (2.5759) | +72.8253*** (1.5968) | +47.5868*** (4.1023) | (4.1030) |
| `POV150` | -0.0924*** (0.0105) | -0.0677*** (0.0094) | -0.0662*** (0.0098) | -0.0514*** (0.0098) | (0.0098) |
| `NOHSDP` | -0.0909*** (0.0122) | -0.0726*** (0.0107) | -0.0815*** (0.0126) | -0.0775*** (0.0132) | (0.0132) |
| `HCOST` | -0.0085 (0.0103) | -0.0208* (0.0087) | -0.0127 (0.0095) | -0.0197* (0.0097) | (0.0097) |
| `CROWD` | +0.2185*** (0.0223) | +0.1393*** (0.0171) | +0.1215*** (0.0204) | +0.0592** (0.0218) | (0.0218) |
| `SNGPNT` | -0.0140 (0.0186) | -0.0037 (0.0166) | -0.0036 (0.0164) | -0.0009 (0.0163) | (0.0163) |
| `BROAD` | -0.0388*** (0.0093) | -0.0279*** (0.0081) | -0.0352*** (0.0093) | -0.0288** (0.0097) | (0.0097) |
| `AGE65` | +0.0358** (0.0135) | +0.0293** (0.0112) | +0.0247* (0.0123) | +0.0280* (0.0123) | (0.0123) |
| `REMNRTY` | -0.0036 (0.0043) | -0.0025 (0.0038) | -0.0122** (0.0046) | -0.0195*** (0.0050) | (0.0050) |
| `UNEMP` | -0.0050 (0.0196) | -0.0024 (0.0172) | +0.0092 (0.0175) | +0.0064 (0.0172) | (0.0172) |
| `LOG_POP` | +0.8381*** (0.1977) | +0.7381*** (0.1771) | +0.8153*** (0.1836) | +0.7891*** (0.1808) | (0.1808) |
| `W_POV150` | — | — | — | -0.0338 (0.0196) | (0.0196) |
| `W_NOHSDP` | — | — | — | +0.0137 (0.0191) | (0.0191) |
| `W_HCOST` | — | — | — | +0.0079 (0.0171) | (0.0171) |
| `W_CROWD` | — | — | — | +0.1399*** (0.0319) | (0.0319) |
| `W_SNGPNT` | — | — | — | -0.0284 (0.0419) | (0.0419) |
| `W_BROAD` | — | — | — | +0.0097 (0.0161) | (0.0161) |
| `W_AGE65` | — | — | — | +0.0151 (0.0199) | (0.0199) |
| `W_REMNRTY` | — | — | — | +0.0274*** (0.0071) | (0.0071) |
| `W_UNEMP` | — | — | — | -0.0561 (0.0350) | (0.0350) |
| `W_LOG_POP` | — | — | — | -0.4374 (0.3587) | (0.3587) |
| Spatial $\hat{\rho}$ / $\hat{\lambda}$ | — | +0.3758*** (0.0274) | +0.4772*** (0.0303) | +0.3694*** (0.0349) | (0.0349) |
| $\hat{\sigma}^2_{\text{ML}}$ | 8.0207 | 6.9824 | 6.9940 | 6.6762 | 6.6762 |
| Log-Likelihood $\ell$ | -3394.74 | -3315.11 | -3328.19 | -3283.56 | -3283.56 |
| AIC | 6813.47 | 6656.22 | 6682.38 | 6613.12 | 6613.12 |
| BIC | 6876.23 | 6724.21 | 6750.36 | 6733.41 | 6733.41 |
| Nagelkerke / OLS $R^2$ | 0.4471 | 0.5074 | 0.4980 | 0.5294 | 0.5294 |

### 3.4 LeSage & Pace (2009) SDM Impact Decomposition ($B = 1,000$ MC Draws)

| Covariate | Direct | SE | 95% CI | Indirect (Spillover) | SE | 95% CI | Total | SE | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `POV150` | -0.0550*** | (0.0099) | [-0.0732, -0.0357] | -0.0801** | (0.0275) | [-0.1312, -0.0274] | -0.1350*** | (0.0304) | [-0.1962, -0.0757] |
| `NOHSDP` | -0.0785*** | (0.0126) | [-0.1026, -0.0542] | -0.0227 | (0.0249) | [-0.0699, +0.0258] | -0.1012*** | (0.0249) | [-0.1479, -0.0478] |
| `HCOST` | -0.0197* | (0.0097) | [-0.0387, -0.0015] | +0.0009 | (0.0249) | [-0.0500, +0.0497] | -0.0187 | (0.0267) | [-0.0736, +0.0317] |
| `CROWD` | +0.0703** | (0.0218) | [+0.0284, +0.1129] | +0.2454*** | (0.0407) | [+0.1655, +0.3245] | +0.3157*** | (0.0394) | [+0.2320, +0.3888] |
| `SNGPNT` | -0.0029 | (0.0180) | [-0.0389, +0.0321] | -0.0437 | (0.0639) | [-0.1651, +0.0852] | -0.0466 | (0.0727) | [-0.1822, +0.0973] |
| `BROAD` | -0.0289** | (0.0098) | [-0.0489, -0.0093] | -0.0014 | (0.0223) | [-0.0455, +0.0421] | -0.0303 | (0.0230) | [-0.0774, +0.0154] |
| `AGE65` | +0.0297* | (0.0120) | [+0.0057, +0.0522] | +0.0386 | (0.0286) | [-0.0185, +0.0914] | +0.0684* | (0.0304) | [+0.0085, +0.1262] |
| `REMNRTY` | -0.0181*** | (0.0050) | [-0.0280, -0.0080] | +0.0307*** | (0.0092) | [+0.0135, +0.0482] | +0.0126 | (0.0090) | [-0.0046, +0.0306] |
| `UNEMP` | +0.0027 | (0.0171) | [-0.0309, +0.0360] | -0.0815 | (0.0527) | [-0.1871, +0.0219] | -0.0789 | (0.0580) | [-0.1977, +0.0314] |
| `LOG_POP` | +0.7791*** | (0.1804) | [+0.4229, +1.1250] | -0.2213 | (0.5285) | [-1.1819, +0.8360] | +0.5578 | (0.5678) | [-0.4331, +1.7048] |

**Key Empirical Takeaways (Study II):**
- **Strong geographic clustering of longevity:** Tract-level life expectancy exhibits high spatial autocorrelation ($I = 0.4270$, $z = 29.11$, $p = 2.98e-186$), and OLS residuals retain strong spatial dependence ($I_{\text{resid}} = 0.1784$, $p = 1.36e-35$) even after controlling for all 9 SDOH measures and population size ($R^2 = 0.4471$).
- **SDM dominates SAR and SEM:** Both nested specification tests decisively reject restricting the SDM ($\hat{\rho} = 0.3694$, $\ell = -3283.56$, $\text{AIC} = 6613.12$) to either SAR ($\text{LR} = 63.10$, $p = 9.36e-10$) or SEM (Common Factor $\text{LR} = 89.25$, $p = 7.53e-15$).
- **Social determinants of longevity:** Under SDM LeSage–Pace impacts, a 1 percentage-point increase in **below-150% poverty (`POV150`)** is associated with `-0.0550` years direct and `-0.0801` years indirect spillover, totaling **`-0.1350` years** ($p = 8.82e-06$ — i.e., +10 pp poverty corresponds to ~1.35 fewer years of life expectancy); **no high school diploma (`NOHSDP`)** lowers longevity by `-0.0785` years direct (`-0.1012` years total, $p = 4.84e-05$); and **lack of broadband (`BROAD`)** has a statistically significant local direct association of `-0.0289` years ($p = 0.0033$), while its indirect spillover is statistically indistinguishable from zero (`-0.0014` years). Holding poverty and education constant, **housing crowding (`CROWD`)** exhibits a positive conditional association (`+0.0703` direct, `+0.2454` indirect), reflecting multi-generational urban/Hispanic demographic structure in Arizona and Alabama tracts rather than a causal crowding benefit.

### 3.5 Spatial Weights ($W$) Matrix Sensitivity (Study II)

| Spatial Weights Specification | Edges (`nnz`) | Moran's $I$ | SAR $\hat{\rho}$ (SE) | SEM $\hat{\lambda}$ (SE) | SDM $\hat{\rho}$ (SE) | SDM $\ell$ | SDM AIC | Rust ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIPS k-NN ($k=4$, row-std) | 5,520 | 0.4512 | +0.3256 (0.0254) | +0.3796 (0.0291) | +0.3132 (0.0312) | -3289.59 | 6625.18 | 36.5 |
| FIPS k-NN ($k=6$, row-std) | 8,280 | 0.4270 | +0.3758 (0.0274) | +0.4772 (0.0303) | +0.3694 (0.0349) | -3283.56 | 6613.12 | 52.5 |
| FIPS k-NN ($k=8$, row-std) | 11,040 | 0.4014 | +0.3969 (0.0288) | +0.5259 (0.0316) | +0.3922 (0.0383) | -3282.16 | 6610.31 | 48.3 |
| FIPS k-NN ($k=10$, row-std) | 13,800 | 0.3815 | +0.4174 (0.0299) | +0.5638 (0.0325) | +0.3777 (0.0430) | -3278.83 | 6603.66 | 59.3 |

---

## 4. Pure-Rust End-to-End Runtime Profile

Every specification above was executed by the compiled pure-Rust `spatial` release binary (`--release`, zero external crate dependencies, `#![forbid(unsafe_code)]`):

| Execution Stage | Units ($n$) | Wall Time (ms) |
| --- | ---: | ---: |
| Study I — `spatial autocorr` (Moran's $I$, Geary's $C$, LISA, $G_i^*$, $M=9{,}999$) | 2,149 | 108.77 |
| Study I — `spatial estimate` (OLS + LM + SAR/SEM/SDM MLE + Fisher SE + Impacts) | 2,149 | 87.02 |
| Study I — `spatial estimate --cov qmle` (Lee 2004 QMLE sandwich SEs) | 2,149 | 73.83 |
| Study I — `spatial estimate --weights` (Within-county COO, 100% same-county) | 2,149 | 80.38 |
| Study II — `spatial autocorr` (Moran's $I$, Geary's $C$, LISA, $G_i^*$, $M=9{,}999$) | 1,380 | 69.94 |
| Study II — `spatial estimate` (OLS + LM + SAR/SEM/SDM MLE + Fisher SE + Impacts) | 1,380 | 52.53 |
| Study II — `spatial estimate --cov qmle` (Lee 2004 QMLE sandwich SEs) | 1,380 | 42.61 |

---

## 5. Reproducibility Command

```bash
export REAL_DATA_DIR=/Volumes/T7/rust-econ-fleet/real_data
cargo build --release --bin spatial
python3 examples/real_data_analysis.py
```

Derived CSV files (`benchmarks/data/real_cdc_places_within_county_w.csv` and `benchmarks/data/real_cdc_usaleep_places_joined.csv`) remain inside `benchmarks/data/` and are gitignored via `.gitignore`.
