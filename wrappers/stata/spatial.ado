*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the pure-Rust `spatial` CLI binary (`spatial-cli`)
*!
*! Syntax:
*!   spatial depvar [indepvars] [if] [in] [,
*!       Model(sar|sem|sdm|all|autocorr)
*!       COOrds(varlist min=2 max=2)
*!       Weights(string) Grid(string) CONTiguity(queen|rook)
*!       K(#) METric(euclidean|haversine) STYle(row|binary|global|var|ds)
*!       LOGdet(auto|pace-barry|sparse-lu|eigen|mc)
*!       COV(fisher|hutchinson|fdhess|qmle)
*!       PERMutations(#) IMpactsdraws(#) SEED(#) THReads(#)
*!       NOCONStant BINary(string) SAving(string) QUIetly]
*!
*! Marshals active Stata observations to a full-precision temporary CSV, calls
*! the compiled Rust `spatial` binary via `shell`, parses JSON natively in Mata
*! (zero SSC dependencies), and posts results to `e()` and `r()`.

program define spatial, eclass
    version 16.0

    syntax varlist(numeric min=1) [if] [in] [, ///
        Model(string) ///
        COOrds(varlist numeric min=2 max=2) ///
        Weights(string) ///
        Grid(string) ///
        CONTiguity(string) ///
        K(integer 6) ///
        METric(string) ///
        STYle(string) ///
        LOGdet(string) ///
        COV(string) ///
        PERMutations(integer 999) ///
        IMpactsdraws(integer 1000) ///
        SEED(integer 42) ///
        THReads(integer 0) ///
        NOCONStant ///
        BINary(string) ///
        SAving(string) ///
        QUIetly ///
    ]

    local cmdline `"spatial `0'"'

    * Parse dependent and independent variables
    gettoken depvar indepvars : varlist
    local indepvars = strtrim("`indepvars'")

    * Default model
    if `"`model'"' == "" {
        local model "sdm"
    }
    local model = strlower(strtrim(`"`model'"'))
    if !inlist("`model'", "sar", "sem", "sdm", "all", "autocorr") {
        display as error "option model() must be one of: sar, sem, sdm, all, autocorr"
        exit 198
    }

    if `"`style'"' == "" {
        local style "row"
    }
    if `"`logdet'"' == "" {
        local logdet "auto"
    }
    if `"`cov'"' == "" {
        local cov "fisher"
    }

    * Mark estimation sample
    marksample touse
    if "`coords'" != "" {
        markout `touse' `coords'
    }
    quietly count if `touse'
    local N_obs = r(N)
    if `N_obs' < 4 {
        display as error "insufficient observations (n = `N_obs'; at least 4 required)"
        exit 2001
    }

    * Locate compiled Rust `spatial` binary
    _spatial_find_bin, binary(`"`binary'"')
    local bin `"`r(bin)'"'

    * Build deduplicated variable list for CSV export
    local export_vars "`depvar'"
    foreach v of local indepvars {
        local dup = 0
        foreach e of local export_vars {
            if "`v'" == "`e'" local dup = 1
        }
        if !`dup' local export_vars "`export_vars' `v'"
    }
    if "`coords'" != "" {
        foreach v of local coords {
            local dup = 0
            foreach e of local export_vars {
                if "`v'" == "`e'" local dup = 1
            }
            if !`dup' local export_vars "`export_vars' `v'"
        }
    }

    * Export full-precision temporary CSV
    tempfile csv_in json_out log_err
    preserve
        quietly keep if `touse'
        quietly keep `export_vars'
        quietly format `export_vars' %21.15g
        quietly export delimited `export_vars' using "`csv_in'", replace
    restore

    * Construct CLI subcommand and arguments
    local subcmd "estimate"
    if "`model'" == "autocorr" {
        local subcmd "autocorr"
    }

    local cli_args `"--input "`csv_in'" --output "`json_out'" --y `depvar'"'
    if "`subcmd'" == "estimate" {
        if "`indepvars'" != "" {
            local x_csv : subinstr local indepvars " " ",", all
            local cli_args `"`cli_args' --x `x_csv'"'
        }
        local cli_args `"`cli_args' --model `model' --logdet `logdet' --cov `cov'"'
        local cli_args `"`cli_args' --impacts-draws `impactsdraws'"'
        if "`noconstant'" != "" {
            local cli_args `"`cli_args' --no-intercept"'
        }
    }

    if "`coords'" != "" {
        local c0 : word 1 of `coords'
        local c1 : word 2 of `coords'
        local cli_args `"`cli_args' --coords `c0',`c1'"'
    }
    if `"`weights'"' != "" {
        local cli_args `"`cli_args' --weights "`weights'""'
    }
    if `"`grid'"' != "" {
        local cli_args `"`cli_args' --grid `grid'"'
    }
    if `"`contiguity'"' != "" {
        local cli_args `"`cli_args' --contiguity `contiguity'"'
    }
    if `"`weights'"' == "" & `"`grid'"' == "" {
        local cli_args `"`cli_args' --k `k'"'
    }
    if `"`metric'"' != "" {
        local cli_args `"`cli_args' --metric `metric'"'
    }
    local cli_args `"`cli_args' --style `style' --permutations `permutations' --seed `seed'"'
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }
    local cli_args `"`cli_args' --compact"'

    * Execute compiled Rust binary via shell
    if `"`c(os)'"' == "Windows" {
        quietly shell "`bin'" `subcmd' `cli_args' > nul 2> "`log_err'"
    }
    else {
        quietly shell "`bin'" `subcmd' `cli_args' > /dev/null 2> "`log_err'"
    }

    * Verify JSON output was produced
    capture confirm file "`json_out'"
    local rc_file = _rc
    local json_ok = 0
    if `rc_file' == 0 {
        mata: st_local("json_ok", strofreal(_spatial_file_nonempty(st_local("json_out"))))
    }
    if `rc_file' != 0 | `json_ok' == 0 {
        display as error "spatial CLI (`subcmd') failed:"
        capture confirm file "`log_err'"
        if _rc == 0 {
            type "`log_err'"
        }
        exit 198
    }

    if `"`saving'"' != "" {
        quietly copy "`json_out'" `"`saving'"', replace
    }

    * Parse JSON in native Mata and transfer matrices/scalars into temporary names
    tempname b V se tbl imp_mat lm_mat
    local primary_model ""
    if "`model'" == "all" | "`model'" == "sdm" {
        local primary_model "sdm"
    }
    else if "`model'" == "sar" {
        local primary_model "sar"
    }
    else if "`model'" == "sem" {
        local primary_model "sem"
    }

    * Clear prior estimation results before posting new results
    ereturn clear

    if "`subcmd'" == "estimate" {
        mata: _spatial_parse_and_load(st_local("json_out"), "estimate", st_local("primary_model"), ///
            st_local("b"), st_local("V"), st_local("se"), st_local("tbl"), ///
            st_local("imp_mat"), st_local("lm_mat"))

        ereturn post `b' `V', esample(`touse') obs(`sp_n') depname(`depvar')
        ereturn matrix se = `se'
        ereturn matrix table = `tbl'
        if "`sp_has_impacts'" == "1" {
            ereturn matrix impacts = `imp_mat'
        }
        if "`sp_has_lm'" == "1" {
            ereturn matrix lm = `lm_mat'
        }

        * Core estimation scalars
        ereturn scalar N = `sp_n'
        ereturn scalar k_x = `sp_k_x'
        ereturn scalar elapsed_ms = `sp_elapsed_ms'
        ereturn scalar spatial_param = `sp_param'
        ereturn scalar spatial_param_se = `sp_param_se'
        ereturn scalar spatial_param_z = `sp_param_z'
        ereturn scalar spatial_param_p = `sp_param_p'
        if "`sp_param_name'" == "lambda" {
            ereturn scalar lambda = `sp_param'
            ereturn scalar lambda_se = `sp_param_se'
        }
        else {
            ereturn scalar rho = `sp_param'
            ereturn scalar rho_se = `sp_param_se'
        }
        ereturn scalar ll = `sp_ll'
        ereturn scalar ll_ols = `sp_ll_ols'
        ereturn scalar aic = `sp_aic'
        ereturn scalar bic = `sp_bic'
        ereturn scalar sigma2_ml = `sp_sigma2_ml'
        ereturn scalar sigma2_dof = `sp_sigma2_dof'
        ereturn scalar r2_nagelkerke = `sp_r2_nag'
        ereturn scalar r2_corr = `sp_r2_corr'
        ereturn scalar lr_vs_ols = `sp_lr_ols'
        ereturn scalar lr_vs_ols_p = `sp_lr_ols_p'
        ereturn scalar wald_spatial = `sp_wald_sp'
        ereturn scalar wald_spatial_p = `sp_wald_sp_p'

        * Global autocorrelation & OLS / Anselin LM scalars
        ereturn scalar moran_i = `sp_moran_i'
        ereturn scalar moran_z = `sp_moran_z'
        ereturn scalar moran_p = `sp_moran_p'
        if "`sp_moran_p_perm'" != "" ereturn scalar moran_p_perm = `sp_moran_p_perm'
        ereturn scalar geary_c = `sp_geary_c'
        ereturn scalar geary_z = `sp_geary_z'
        ereturn scalar geary_p = `sp_geary_p'
        if "`sp_geary_p_perm'" != "" ereturn scalar geary_p_perm = `sp_geary_p_perm'
        ereturn scalar ols_r2 = `sp_ols_r2'
        ereturn scalar ols_moran_i = `sp_ols_moran_i'
        ereturn scalar ols_moran_p = `sp_ols_moran_p'
        ereturn scalar lm_error = `sp_lm_err'
        ereturn scalar lm_error_p = `sp_lm_err_p'
        ereturn scalar lm_lag = `sp_lm_lag'
        ereturn scalar lm_lag_p = `sp_lm_lag_p'
        ereturn scalar rlm_error = `sp_rlm_err'
        ereturn scalar rlm_error_p = `sp_rlm_err_p'
        ereturn scalar rlm_lag = `sp_rlm_lag'
        ereturn scalar rlm_lag_p = `sp_rlm_lag_p'
        ereturn scalar lm_sarma = `sp_lm_sarma'
        ereturn scalar lm_sarma_p = `sp_lm_sarma_p'

        * Per-model comparison scalars when available
        if "`sp_sar_rho'" != "" {
            ereturn scalar sar_rho = `sp_sar_rho'
            ereturn scalar sar_rho_se = `sp_sar_rho_se'
            ereturn scalar sar_ll = `sp_sar_ll'
            ereturn scalar sar_aic = `sp_sar_aic'
        }
        if "`sp_sem_lam'" != "" {
            ereturn scalar sem_lambda = `sp_sem_lam'
            ereturn scalar sem_lambda_se = `sp_sem_lam_se'
            ereturn scalar sem_ll = `sp_sem_ll'
            ereturn scalar sem_aic = `sp_sem_aic'
        }
        if "`sp_sdm_rho'" != "" {
            ereturn scalar sdm_rho = `sp_sdm_rho'
            ereturn scalar sdm_rho_se = `sp_sdm_rho_se'
            ereturn scalar sdm_ll = `sp_sdm_ll'
            ereturn scalar sdm_aic = `sp_sdm_aic'
        }
        if "`sp_lr_sdm_sar'" != "" {
            ereturn scalar lr_sdm_vs_sar = `sp_lr_sdm_sar'
            ereturn scalar lr_sdm_vs_sar_p = `sp_lr_sdm_sar_p'
        }
        if "`sp_lr_cf'" != "" {
            ereturn scalar lr_common_factor = `sp_lr_cf'
            ereturn scalar lr_common_factor_p = `sp_lr_cf_p'
        }
        if "`sp_wald_durbin'" != "" {
            ereturn scalar wald_durbin = `sp_wald_durbin'
            ereturn scalar wald_durbin_p = `sp_wald_durbin_p'
        }

        * Macros
        ereturn local cmd "spatial"
        ereturn local model "`sp_kind'"
        ereturn local requested_model "`model'"
        ereturn local depvar "`depvar'"
        ereturn local indepvars "`indepvars'"
        ereturn local spatial_param_name "`sp_param_name'"
        ereturn local weights_source `"`sp_w_source'"'
        ereturn local vce_note "diagonal marginal variances from spatial-cli SEs"
        ereturn local cmdline `"`cmdline'"'

        if "`quietly'" == "" {
            _spatial_display_estimate
        }

        * Populate r() scalars after display so ereturn display does not overwrite r()
        _spatial_store_r, ///
            n(`sp_n') elapsed(`sp_elapsed_ms') ///
            moran_i(`sp_moran_i') moran_z(`sp_moran_z') moran_p(`sp_moran_p') ///
            geary_c(`sp_geary_c') geary_z(`sp_geary_z') geary_p(`sp_geary_p') ///
            sp_param(`sp_param') sp_se(`sp_param_se') ll(`sp_ll') aic(`sp_aic') bic(`sp_bic') ///
            lm_lag(`sp_lm_lag') lm_err(`sp_lm_err') rlm_lag(`sp_rlm_lag') ///
            rlm_err(`sp_rlm_err') lm_sarma(`sp_lm_sarma')
    }
    else {
        * model(autocorr): compute Moran's I, Geary's C, LISA, Getis-Ord Gi*
        mata: _spatial_parse_and_load(st_local("json_out"), "autocorr", "", ///
            st_local("b"), st_local("V"), st_local("se"), st_local("tbl"), ///
            st_local("imp_mat"), st_local("lm_mat"))

        ereturn scalar N = `sp_n'
        ereturn scalar elapsed_ms = `sp_elapsed_ms'
        ereturn scalar moran_i = `sp_moran_i'
        ereturn scalar moran_z = `sp_moran_z'
        ereturn scalar moran_p = `sp_moran_p'
        if "`sp_moran_p_perm'" != "" ereturn scalar moran_p_perm = `sp_moran_p_perm'
        ereturn scalar geary_c = `sp_geary_c'
        ereturn scalar geary_z = `sp_geary_z'
        ereturn scalar geary_p = `sp_geary_p'
        if "`sp_geary_p_perm'" != "" ereturn scalar geary_p_perm = `sp_geary_p_perm'
        ereturn scalar lisa_hh = `sp_lisa_hh'
        ereturn scalar lisa_ll = `sp_lisa_ll'
        ereturn scalar lisa_hl = `sp_lisa_hl'
        ereturn scalar lisa_lh = `sp_lisa_lh'
        ereturn scalar gi_hotspots = `sp_gi_hot'
        ereturn scalar gi_coldspots = `sp_gi_cold'
        ereturn local cmd "spatial"
        ereturn local model "AUTOCORR"
        ereturn local depvar "`depvar'"
        ereturn local weights_source `"`sp_w_source'"'

        _spatial_store_r, ///
            n(`sp_n') elapsed(`sp_elapsed_ms') ///
            moran_i(`sp_moran_i') moran_z(`sp_moran_z') moran_p(`sp_moran_p') ///
            geary_c(`sp_geary_c') geary_z(`sp_geary_z') geary_p(`sp_geary_p') ///
            lisa_hh(`sp_lisa_hh') lisa_ll(`sp_lisa_ll') ///
            gi_hot(`sp_gi_hot') gi_cold(`sp_gi_cold')

        if "`quietly'" == "" {
            display as text ""
            display as text "spatial-rs autocorrelation (`depvar', n = " as result `sp_n' ///
                as text ", weights = `sp_w_source', " as result %6.2f `sp_elapsed_ms' as text " ms)"
            display as text "{hline 72}"
            display as text "  Moran's I  = " as result %9.6f `sp_moran_i' ///
                as text "  (z_rand = " as result %7.3f `sp_moran_z' ///
                as text ", p_rand = " as result %9.2e `sp_moran_p' as text ")"
            display as text "  Geary's C  = " as result %9.6f `sp_geary_c' ///
                as text "  (z_rand = " as result %7.3f `sp_geary_z' ///
                as text ", p_rand = " as result %9.2e `sp_geary_p' as text ")"
            display as text "  LISA (5%)  : HH=" as result `sp_lisa_hh' ///
                as text "  LL=" as result `sp_lisa_ll' ///
                as text "  HL=" as result `sp_lisa_hl' ///
                as text "  LH=" as result `sp_lisa_lh'
            display as text "  Gi* (5%)   : Hotspots=" as result `sp_gi_hot' ///
                as text "  Coldspots=" as result `sp_gi_cold'
            display as text "{hline 72}"
        }
    }
end

* ------------------------------------------------------------------------------
* Helper: store diagnostic and summary scalars into r()
* ------------------------------------------------------------------------------
program define _spatial_store_r, rclass
    syntax , n(real) elapsed(real) ///
        moran_i(real) moran_z(real) moran_p(real) ///
        geary_c(real) geary_z(real) geary_p(real) ///
        [sp_param(string) sp_se(string) ll(string) aic(string) bic(string) ///
         lm_lag(string) lm_err(string) rlm_lag(string) rlm_err(string) lm_sarma(string) ///
         lisa_hh(string) lisa_ll(string) gi_hot(string) gi_cold(string)]

    return scalar N = `n'
    return scalar elapsed_ms = `elapsed'
    return scalar moran_i = `moran_i'
    return scalar moran_z = `moran_z'
    return scalar moran_p = `moran_p'
    return scalar geary_c = `geary_c'
    return scalar geary_z = `geary_z'
    return scalar geary_p = `geary_p'

    if "`sp_param'" != "" return scalar spatial_param = real("`sp_param'")
    if "`sp_se'" != ""    return scalar spatial_param_se = real("`sp_se'")
    if "`ll'" != ""       return scalar ll = real("`ll'")
    if "`aic'" != ""      return scalar aic = real("`aic'")
    if "`bic'" != ""      return scalar bic = real("`bic'")
    if "`lm_lag'" != ""   return scalar lm_lag = real("`lm_lag'")
    if "`lm_err'" != ""   return scalar lm_error = real("`lm_err'")
    if "`rlm_lag'" != ""  return scalar rlm_lag = real("`rlm_lag'")
    if "`rlm_err'" != ""  return scalar rlm_error = real("`rlm_err'")
    if "`lm_sarma'" != "" return scalar lm_sarma = real("`lm_sarma'")
    if "`lisa_hh'" != ""  return scalar lisa_hh = real("`lisa_hh'")
    if "`lisa_ll'" != ""  return scalar lisa_ll = real("`lisa_ll'")
    if "`gi_hot'" != ""   return scalar gi_hotspots = real("`gi_hot'")
    if "`gi_cold'" != ""  return scalar gi_coldspots = real("`gi_cold'")
end

* ------------------------------------------------------------------------------
* Helper: formatted display of estimation table & impacts
* ------------------------------------------------------------------------------
program define _spatial_display_estimate
    display as text ""
    display as text "spatial-rs " as result "`e(model)'" as text " Maximum Likelihood" ///
        _col(45) "Number of obs  = " as result %10.0fc e(N)
    display as text "Weights: `e(weights_source)'" ///
        _col(45) "Log likelihood = " as result %10.4f e(ll)
    display as text "Rust CLI elapsed: " as result %6.2f e(elapsed_ms) as text " ms" ///
        _col(45) "AIC / BIC      = " as result %7.2f e(aic) as text " / " as result %7.2f e(bic)
    ereturn display

    display as text "Moran's I = " as result %7.4f e(moran_i) ///
        as text " (p=" as result %8.2e e(moran_p) as text ")" ///
        as text " | LM_lag = " as result %7.2f e(lm_lag) ///
        as text " | LM_err = " as result %7.2f e(lm_error)

    capture confirm matrix e(impacts)
    if _rc == 0 {
        tempname M
        matrix `M' = e(impacts)
        local rnames : rownames `M'
        local nrows = rowsof(`M')
        display as text "{hline 78}"
        display as text "LeSage & Pace (2009) Impacts (Direct / Indirect / Total):"
        display as text %14s "Variable" %11s "Direct" %9s "(SE)" ///
            %11s "Indirect" %9s "(SE)" %11s "Total" %9s "(SE)"
        forvalues i = 1/`nrows' {
            local rnm : word `i' of `rnames'
            display as text %14s abbrev("`rnm'", 13) ///
                as result %11.5f `M'[`i', 1] as text " (" as result %6.4f `M'[`i', 2] as text ")" ///
                as result %11.5f `M'[`i', 3] as text " (" as result %6.4f `M'[`i', 4] as text ")" ///
                as result %11.5f `M'[`i', 5] as text " (" as result %6.4f `M'[`i', 6] as text ")"
        }
    }
    display as text "{hline 78}"
end

* ------------------------------------------------------------------------------
* Helper: discover compiled Rust `spatial` binary
* ------------------------------------------------------------------------------
program define _spatial_find_bin, rclass
    syntax [, binary(string)]

    local ext ""
    if `"`c(os)'"' == "Windows" {
        local ext ".exe"
    }

    if `"`binary'"' != "" {
        capture confirm file `"`binary'"'
        if _rc == 0 {
            return local bin `"`binary'"'
            exit
        }
        display as error `"explicit spatial binary not found: `binary'"'
        exit 601
    }

    * Check environment variables SPATIAL_BIN and SPATIAL_CLI_BIN
    foreach ev in SPATIAL_BIN SPATIAL_CLI_BIN {
        local val : environment `ev'
        if `"`val'"' != "" {
            capture confirm file `"`val'"'
            if _rc == 0 {
                return local bin `"`val'"'
                exit
            }
        }
    }

    * Check global macro $SPATIAL_BIN
    if `"$SPATIAL_BIN"' != "" {
        capture confirm file `"$SPATIAL_BIN"'
        if _rc == 0 {
            return local bin `"$SPATIAL_BIN"'
            exit
        }
    }

    * Check CARGO_TARGET_DIR, repo-relative ../../target, and ./target
    local target_dirs ""
    local cargo_td : environment CARGO_TARGET_DIR
    if `"`cargo_td'"' != "" {
        local target_dirs `"`target_dirs' "`cargo_td'""'
    }

    capture findfile spatial.ado
    if _rc == 0 {
        local ado_path `"`r(fn)'"'
        mata: st_local("repo_target", _spatial_dirname(_spatial_dirname(_spatial_dirname(st_local("ado_path")))) + "/target")
        local target_dirs `"`target_dirs' "`repo_target'""'
    }
    local target_dirs `"`target_dirs' "`c(pwd)'/target""'

    foreach td of local target_dirs {
        foreach prof in release debug {
            foreach nm in spatial spatial-cli {
                local cand `"`td'/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin `"`cand'"'
                    exit
                }
            }
        }
    }

    * Check PATH via which / where
    tempfile which_out
    foreach nm in spatial spatial-cli {
        if `"`c(os)'"' == "Windows" {
            quietly shell where `nm' > "`which_out'" 2> nul
        }
        else {
            quietly shell command -v `nm' > "`which_out'" 2> /dev/null
        }
        capture confirm file "`which_out'"
        if _rc == 0 {
            mata: st_local("found_path", _spatial_first_line(st_local("which_out")))
            if `"`found_path'"' != "" {
                capture confirm file `"`found_path'"'
                if _rc == 0 {
                    return local bin `"`found_path'"'
                    exit
                }
            }
        }
    }

    display as error "Could not locate compiled Rust `spatial` binary (`spatial-cli`)."
    display as error "Build with `cargo build --release` or pass binary(/path/to/spatial) / set SPATIAL_BIN."
    exit 601
end

* ==============================================================================
* Native Mata Zero-Dependency JSON Parser & Stata Result Loader
* ==============================================================================
version 16.0
mata:
mata set matastrict on

struct _SpJsonArena {
    real scalar count
    real colvector ntype      // 1=obj, 2=arr, 3=str, 4=num, 5=bool, 6=null
    real colvector parent
    string colvector key
    string colvector sval
    real colvector nval
}

real scalar _spatial_file_nonempty(string scalar path)
{
    real scalar fh
    string scalar chunk
    fh = _fopen(path, "r")
    if (fh < 0) return(0)
    chunk = fread(fh, 64)
    fclose(fh)
    if (rows(chunk) == 0) return(0)
    return(strlen(chunk) > 0)
}

string scalar _spatial_first_line(string scalar path)
{
    real scalar fh
    string scalar line
    fh = _fopen(path, "r")
    if (fh < 0) return("")
    line = fget(fh)
    fclose(fh)
    if (rows(line) == 0) return("")
    return(strtrim(line))
}

string scalar _spatial_dirname(string scalar path)
{
    string scalar p
    real scalar pos, i, L
    p = subinstr(path, char(92), "/", .)
    L = strlen(p)
    pos = 0
    for (i = L; i >= 1; i--) {
        if (substr(p, i, 1) == "/") {
            pos = i
            break
        }
    }
    if (pos <= 1) return(".")
    return(substr(p, 1, pos - 1))
}

string scalar _spatial_read_all(string scalar path)
{
    real scalar fh
    string scalar buf, chunk
    fh = _fopen(path, "r")
    if (fh < 0) _error(601, "cannot open JSON file: " + path)
    buf = ""
    while (1) {
        chunk = fread(fh, 65536)
        if (rows(chunk) == 0) break
        if (strlen(chunk) == 0) break
        buf = buf + chunk
    }
    fclose(fh)
    return(buf)
}

void _sp_arena_grow(struct _SpJsonArena scalar A, real scalar need)
{
    real scalar cap, newcap
    cap = rows(A.ntype)
    if (need <= cap) return
    newcap = max((cap * 2, need + 256))
    A.ntype  = A.ntype  \ J(newcap - cap, 1, 0)
    A.parent = A.parent \ J(newcap - cap, 1, 0)
    A.key    = A.key    \ J(newcap - cap, 1, "")
    A.sval   = A.sval   \ J(newcap - cap, 1, "")
    A.nval   = A.nval   \ J(newcap - cap, 1, .)
}

real scalar _sp_arena_add(struct _SpJsonArena scalar A, real scalar t, real scalar par, string scalar k, string scalar sv, real scalar nv)
{
    real scalar id
    id = A.count + 1
    _sp_arena_grow(A, id)
    A.count = id
    A.ntype[id]  = t
    A.parent[id] = par
    A.key[id]    = k
    A.sval[id]   = sv
    A.nval[id]   = nv
    return(id)
}

void _sp_skip_ws(string scalar s, real scalar L, real scalar pos)
{
    string scalar ch
    while (pos <= L) {
        ch = substr(s, pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            pos = pos + 1
        }
        else {
            break
        }
    }
}

string scalar _sp_parse_string(string scalar s, real scalar L, real scalar pos)
{
    string scalar out, ch, nxt, qch, bsch
    real scalar start
    qch = char(34)
    bsch = char(92)
    pos = pos + 1
    out = ""
    start = pos
    while (pos <= L) {
        ch = substr(s, pos, 1)
        if (ch == qch) {
            out = out + substr(s, start, pos - start)
            pos = pos + 1
            return(out)
        }
        if (ch == bsch) {
            out = out + substr(s, start, pos - start)
            pos = pos + 1
            if (pos > L) break
            nxt = substr(s, pos, 1)
            if      (nxt == qch)  out = out + qch
            else if (nxt == bsch) out = out + bsch
            else if (nxt == "/")  out = out + "/"
            else if (nxt == "n")  out = out + char(10)
            else if (nxt == "r")  out = out + char(13)
            else if (nxt == "t")  out = out + char(9)
            else if (nxt == "u")  pos = pos + 4
            else                  out = out + nxt
            pos = pos + 1
            start = pos
        }
        else {
            pos = pos + 1
        }
    }
    return(out)
}

struct _SpJsonArena scalar _sp_parse_json(string scalar text)
{
    struct _SpJsonArena scalar A
    real scalar L, pos, top, par, id, numstart
    real colvector stack_id, stack_kind
    string scalar ch, k, sv, nstr, qch

    qch = char(34)
    A.count  = 0
    A.ntype  = J(512, 1, 0)
    A.parent = J(512, 1, 0)
    A.key    = J(512, 1, "")
    A.sval   = J(512, 1, "")
    A.nval   = J(512, 1, .)

    stack_id   = J(64, 1, 0)
    stack_kind = J(64, 1, 0)
    top = 0

    L = strlen(text)
    pos = 1
    k = ""

    while (pos <= L) {
        _sp_skip_ws(text, L, pos)
        if (pos > L) break
        ch = substr(text, pos, 1)

        if (ch == "," | ch == ":") {
            pos = pos + 1
            continue
        }
        if (ch == "}" | ch == "]") {
            if (top > 0) top = top - 1
            pos = pos + 1
            k = ""
            continue
        }

        par = (top > 0 ? stack_id[top] : 0)

        if (top > 0) {
            if (stack_kind[top] == 1 & k == "" & ch == qch) {
                k = _sp_parse_string(text, L, pos)
                _sp_skip_ws(text, L, pos)
                if (pos <= L) {
                    if (substr(text, pos, 1) == ":") pos = pos + 1
                }
                continue
            }
        }

        if (ch == "{") {
            id = _sp_arena_add(A, 1, par, k, "", .)
            k = ""
            top = top + 1
            if (top > rows(stack_id)) {
                stack_id   = stack_id   \ J(64, 1, 0)
                stack_kind = stack_kind \ J(64, 1, 0)
            }
            stack_id[top]   = id
            stack_kind[top] = 1
            pos = pos + 1
        }
        else if (ch == "[") {
            id = _sp_arena_add(A, 2, par, k, "", .)
            k = ""
            top = top + 1
            if (top > rows(stack_id)) {
                stack_id   = stack_id   \ J(64, 1, 0)
                stack_kind = stack_kind \ J(64, 1, 0)
            }
            stack_id[top]   = id
            stack_kind[top] = 2
            pos = pos + 1
        }
        else if (ch == qch) {
            sv = _sp_parse_string(text, L, pos)
            (void) _sp_arena_add(A, 3, par, k, sv, .)
            k = ""
        }
        else if (ch == "t") {
            (void) _sp_arena_add(A, 5, par, k, "true", 1)
            k = ""
            pos = pos + 4
        }
        else if (ch == "f") {
            (void) _sp_arena_add(A, 5, par, k, "false", 0)
            k = ""
            pos = pos + 5
        }
        else if (ch == "n") {
            (void) _sp_arena_add(A, 6, par, k, "null", .)
            k = ""
            pos = pos + 4
        }
        else {
            numstart = pos
            while (pos <= L) {
                ch = substr(text, pos, 1)
                if (strpos("0123456789+-.eE", ch) > 0) {
                    pos = pos + 1
                }
                else {
                    break
                }
            }
            nstr = substr(text, numstart, pos - numstart)
            (void) _sp_arena_add(A, 4, par, k, nstr, strtoreal(nstr))
            k = ""
        }
    }
    return(A)
}

real scalar _sp_child(struct _SpJsonArena scalar A, real scalar par, string scalar key)
{
    real scalar i
    if (par <= 0) return(0)
    for (i = par + 1; i <= A.count; i++) {
        if (A.parent[i] == par & A.key[i] == key) return(i)
    }
    return(0)
}

real colvector _sp_children(struct _SpJsonArena scalar A, real scalar par)
{
    real colvector ids
    real scalar i
    if (par <= 0) return(J(0, 1, 0))
    ids = J(0, 1, 0)
    for (i = par + 1; i <= A.count; i++) {
        if (A.parent[i] == par) {
            ids = ids \ i
        }
    }
    return(ids)
}

real scalar _sp_num(struct _SpJsonArena scalar A, real scalar par, string scalar key)
{
    real scalar id
    id = _sp_child(A, par, key)
    if (id <= 0) return(.)
    return(A.nval[id])
}

string scalar _sp_str(struct _SpJsonArena scalar A, real scalar par, string scalar key)
{
    real scalar id
    id = _sp_child(A, par, key)
    if (id <= 0) return("")
    return(A.sval[id])
}

void _sp_set_local_num(string scalar name, real scalar val)
{
    if (val == .) {
        st_local(name, "")
    }
    else {
        st_local(name, strtrim(strofreal(val, "%21.15g")))
    }
}

string scalar _sp_clean_colname(string scalar raw)
{
    string scalar s
    s = strtrim(raw)
    if (s == "intercept") return("_cons")
    s = subinstr(s, " ", "_", .)
    s = subinstr(s, "-", "_", .)
    s = subinstr(s, ".", "_", .)
    s = subinstr(s, ":", "_", .)
    if (strlen(s) > 32) s = substr(s, 1, 32)
    return(s)
}

void _spatial_parse_and_load(string scalar json_path, string scalar mode, string scalar primary_model, string scalar b_name, string scalar v_name, string scalar se_name, string scalar tbl_name, string scalar imp_name, string scalar lm_name)
{
    string scalar text, mkey, imp_key, pname
    struct _SpJsonArena scalar A
    real scalar root, ws_id, mi_id, mi_perm, gc_id, gc_perm
    real scalar ols_id, olsm_id, lm_id, mod_id, imp_id, nt_id
    real scalar betas_id, thetas_id, n_b, n_th, n_tot, i, cid
    real colvector b_ids, th_ids, v_ids
    real rowvector b_vec, se_vec
    real matrix V_mat, tbl_mat, imp_mat, lm_mat
    string matrix cstripe, rstripe, lm_rstripe, imp_cstripe, tbl_cstripe
    real scalar sar_id, sem_id, sdm_id, t_id, d_id, in_id, to_id
    real scalar lisa_id, q_id, gi_id

    text = _spatial_read_all(json_path)
    A = _sp_parse_json(text)
    root = 1

    _sp_set_local_num("sp_n", _sp_num(A, root, "n"))
    _sp_set_local_num("sp_k_x", _sp_num(A, root, "k_x"))
    _sp_set_local_num("sp_elapsed_ms", _sp_num(A, root, "elapsed_ms"))

    ws_id = _sp_child(A, root, "weights_summary")
    st_local("sp_w_source", _sp_str(A, ws_id, "source"))

    mi_id = _sp_child(A, root, "moran_i")
    _sp_set_local_num("sp_moran_i", _sp_num(A, mi_id, "statistic"))
    _sp_set_local_num("sp_moran_z", _sp_num(A, mi_id, "z_randomization"))
    _sp_set_local_num("sp_moran_p", _sp_num(A, mi_id, "p_randomization"))
    mi_perm = _sp_child(A, mi_id, "permutation")
    _sp_set_local_num("sp_moran_p_perm", _sp_num(A, mi_perm, "p_value_two_sided"))

    gc_id = _sp_child(A, root, "geary_c")
    _sp_set_local_num("sp_geary_c", _sp_num(A, gc_id, "statistic"))
    _sp_set_local_num("sp_geary_z", _sp_num(A, gc_id, "z_randomization"))
    _sp_set_local_num("sp_geary_p", _sp_num(A, gc_id, "p_randomization"))
    gc_perm = _sp_child(A, gc_id, "permutation")
    _sp_set_local_num("sp_geary_p_perm", _sp_num(A, gc_perm, "p_value_two_sided"))

    if (mode == "autocorr") {
        lisa_id = _sp_child(A, root, "lisa")
        q_id = _sp_child(A, lisa_id, "quadrant_counts")
        _sp_set_local_num("sp_lisa_hh", _sp_num(A, q_id, "HighHigh"))
        _sp_set_local_num("sp_lisa_ll", _sp_num(A, q_id, "LowLow"))
        _sp_set_local_num("sp_lisa_hl", _sp_num(A, q_id, "HighLow"))
        _sp_set_local_num("sp_lisa_lh", _sp_num(A, q_id, "LowHigh"))
        gi_id = _sp_child(A, root, "getis_ord_gi_star")
        _sp_set_local_num("sp_gi_hot",  _sp_num(A, gi_id, "hotspots"))
        _sp_set_local_num("sp_gi_cold", _sp_num(A, gi_id, "coldspots"))
        return
    }

    // OLS & Anselin LM diagnostics
    ols_id = _sp_child(A, root, "ols")
    _sp_set_local_num("sp_ols_r2", _sp_num(A, ols_id, "r2"))
    olsm_id = _sp_child(A, root, "ols_residual_moran")
    _sp_set_local_num("sp_ols_moran_i", _sp_num(A, olsm_id, "statistic"))
    _sp_set_local_num("sp_ols_moran_p", _sp_num(A, olsm_id, "p_value"))

    lm_id = _sp_child(A, root, "anselin_lm")
    if (lm_id > 0) {
        lm_mat = J(5, 3, .)
        t_id = _sp_child(A, lm_id, "lm_error")
        lm_mat[1, .] = (_sp_num(A, t_id, "statistic"), _sp_num(A, t_id, "df"), _sp_num(A, t_id, "p_value"))
        _sp_set_local_num("sp_lm_err", lm_mat[1, 1])
        _sp_set_local_num("sp_lm_err_p", lm_mat[1, 3])

        t_id = _sp_child(A, lm_id, "lm_lag")
        lm_mat[2, .] = (_sp_num(A, t_id, "statistic"), _sp_num(A, t_id, "df"), _sp_num(A, t_id, "p_value"))
        _sp_set_local_num("sp_lm_lag", lm_mat[2, 1])
        _sp_set_local_num("sp_lm_lag_p", lm_mat[2, 3])

        t_id = _sp_child(A, lm_id, "rlm_error")
        lm_mat[3, .] = (_sp_num(A, t_id, "statistic"), _sp_num(A, t_id, "df"), _sp_num(A, t_id, "p_value"))
        _sp_set_local_num("sp_rlm_err", lm_mat[3, 1])
        _sp_set_local_num("sp_rlm_err_p", lm_mat[3, 3])

        t_id = _sp_child(A, lm_id, "rlm_lag")
        lm_mat[4, .] = (_sp_num(A, t_id, "statistic"), _sp_num(A, t_id, "df"), _sp_num(A, t_id, "p_value"))
        _sp_set_local_num("sp_rlm_lag", lm_mat[4, 1])
        _sp_set_local_num("sp_rlm_lag_p", lm_mat[4, 3])

        t_id = _sp_child(A, lm_id, "lm_sarma")
        lm_mat[5, .] = (_sp_num(A, t_id, "statistic"), _sp_num(A, t_id, "df"), _sp_num(A, t_id, "p_value"))
        _sp_set_local_num("sp_lm_sarma", lm_mat[5, 1])
        _sp_set_local_num("sp_lm_sarma_p", lm_mat[5, 3])

        st_matrix(lm_name, lm_mat)
        lm_rstripe = ("" , "LM_error" \ "" , "LM_lag" \ "" , "RLM_error" \ "" , "RLM_lag" \ "" , "LM_sarma")
        st_matrixrowstripe(lm_name, lm_rstripe)
        st_matrixcolstripe(lm_name, ("" , "stat" \ "" , "df" \ "" , "p_value"))
        st_local("sp_has_lm", "1")
    }
    else {
        st_local("sp_has_lm", "0")
    }

    // Per-model comparison scalars
    sar_id = _sp_child(A, root, "sar")
    if (sar_id > 0) {
        _sp_set_local_num("sp_sar_rho", _sp_num(A, sar_id, "spatial_param"))
        _sp_set_local_num("sp_sar_rho_se", _sp_num(A, sar_id, "spatial_param_se"))
        _sp_set_local_num("sp_sar_ll", _sp_num(A, sar_id, "log_lik"))
        _sp_set_local_num("sp_sar_aic", _sp_num(A, sar_id, "aic"))
    }
    sem_id = _sp_child(A, root, "sem")
    if (sem_id > 0) {
        _sp_set_local_num("sp_sem_lam", _sp_num(A, sem_id, "spatial_param"))
        _sp_set_local_num("sp_sem_lam_se", _sp_num(A, sem_id, "spatial_param_se"))
        _sp_set_local_num("sp_sem_ll", _sp_num(A, sem_id, "log_lik"))
        _sp_set_local_num("sp_sem_aic", _sp_num(A, sem_id, "aic"))
    }
    sdm_id = _sp_child(A, root, "sdm")
    if (sdm_id > 0) {
        _sp_set_local_num("sp_sdm_rho", _sp_num(A, sdm_id, "spatial_param"))
        _sp_set_local_num("sp_sdm_rho_se", _sp_num(A, sdm_id, "spatial_param_se"))
        _sp_set_local_num("sp_sdm_ll", _sp_num(A, sdm_id, "log_lik"))
        _sp_set_local_num("sp_sdm_aic", _sp_num(A, sdm_id, "aic"))
    }

    // Nested specification tests
    nt_id = _sp_child(A, root, "nested_tests")
    if (nt_id > 0) {
        t_id = _sp_child(A, nt_id, "lr_sdm_vs_sar")
        if (t_id > 0) {
            _sp_set_local_num("sp_lr_sdm_sar", _sp_num(A, t_id, "statistic"))
            _sp_set_local_num("sp_lr_sdm_sar_p", _sp_num(A, t_id, "p_value"))
        }
        t_id = _sp_child(A, nt_id, "lr_common_factor")
        if (t_id > 0) {
            _sp_set_local_num("sp_lr_cf", _sp_num(A, t_id, "statistic"))
            _sp_set_local_num("sp_lr_cf_p", _sp_num(A, t_id, "p_value"))
        }
        t_id = _sp_child(A, nt_id, "wald_durbin")
        if (t_id > 0) {
            _sp_set_local_num("sp_wald_durbin", _sp_num(A, t_id, "statistic"))
            _sp_set_local_num("sp_wald_durbin_p", _sp_num(A, t_id, "p_value"))
        }
    }

    // Primary model coefficients, variance matrix, and table
    mkey = primary_model
    mod_id = _sp_child(A, root, mkey)
    if (mod_id <= 0) {
        if (sdm_id > 0) {
            mod_id = sdm_id
            mkey = "sdm"
        }
        else if (sar_id > 0) {
            mod_id = sar_id
            mkey = "sar"
        }
        else {
            mod_id = sem_id
            mkey = "sem"
        }
    }

    st_local("sp_kind", _sp_str(A, mod_id, "kind"))
    pname = _sp_str(A, mod_id, "spatial_param_name")
    st_local("sp_param_name", pname)
    _sp_set_local_num("sp_param", _sp_num(A, mod_id, "spatial_param"))
    _sp_set_local_num("sp_param_se", _sp_num(A, mod_id, "spatial_param_se"))
    _sp_set_local_num("sp_param_z", _sp_num(A, mod_id, "spatial_param_z"))
    _sp_set_local_num("sp_param_p", _sp_num(A, mod_id, "spatial_param_p"))
    _sp_set_local_num("sp_ll", _sp_num(A, mod_id, "log_lik"))
    _sp_set_local_num("sp_ll_ols", _sp_num(A, mod_id, "log_lik_ols"))
    _sp_set_local_num("sp_aic", _sp_num(A, mod_id, "aic"))
    _sp_set_local_num("sp_bic", _sp_num(A, mod_id, "bic"))
    _sp_set_local_num("sp_sigma2_ml", _sp_num(A, mod_id, "sigma2_ml"))
    _sp_set_local_num("sp_sigma2_dof", _sp_num(A, mod_id, "sigma2_dof"))
    _sp_set_local_num("sp_r2_nag", _sp_num(A, mod_id, "pseudo_r2_nagelkerke"))
    _sp_set_local_num("sp_r2_corr", _sp_num(A, mod_id, "pseudo_r2_corr"))

    t_id = _sp_child(A, mod_id, "lr_vs_ols")
    _sp_set_local_num("sp_lr_ols", _sp_num(A, t_id, "statistic"))
    _sp_set_local_num("sp_lr_ols_p", _sp_num(A, t_id, "p_value"))
    t_id = _sp_child(A, mod_id, "wald_spatial")
    _sp_set_local_num("sp_wald_sp", _sp_num(A, t_id, "statistic"))
    _sp_set_local_num("sp_wald_sp_p", _sp_num(A, t_id, "p_value"))

    betas_id  = _sp_child(A, mod_id, "betas")
    thetas_id = _sp_child(A, mod_id, "thetas")
    b_ids  = _sp_children(A, betas_id)
    th_ids = _sp_children(A, thetas_id)
    n_b  = rows(b_ids)
    n_th = rows(th_ids)
    n_tot = n_b + n_th + 1

    b_vec   = J(1, n_tot, .)
    se_vec  = J(1, n_tot, .)
    tbl_mat = J(n_tot, 4, .)
    cstripe = J(n_tot, 2, "")

    for (i = 1; i <= n_b; i++) {
        cid = b_ids[i]
        b_vec[i]      = _sp_num(A, cid, "estimate")
        se_vec[i]     = _sp_num(A, cid, "std_error")
        tbl_mat[i, .] = (b_vec[i], se_vec[i], _sp_num(A, cid, "z_stat"), _sp_num(A, cid, "p_value"))
        cstripe[i, 1] = "main"
        cstripe[i, 2] = _sp_clean_colname(_sp_str(A, cid, "name"))
    }
    for (i = 1; i <= n_th; i++) {
        cid = th_ids[i]
        b_vec[n_b + i]      = _sp_num(A, cid, "estimate")
        se_vec[n_b + i]     = _sp_num(A, cid, "std_error")
        tbl_mat[n_b + i, .] = (b_vec[n_b + i], se_vec[n_b + i], _sp_num(A, cid, "z_stat"), _sp_num(A, cid, "p_value"))
        cstripe[n_b + i, 1] = "W_x"
        cstripe[n_b + i, 2] = _sp_clean_colname(_sp_str(A, cid, "name"))
    }
    b_vec[n_tot]      = _sp_num(A, mod_id, "spatial_param")
    se_vec[n_tot]     = _sp_num(A, mod_id, "spatial_param_se")
    tbl_mat[n_tot, .] = (b_vec[n_tot], se_vec[n_tot], _sp_num(A, mod_id, "spatial_param_z"), _sp_num(A, mod_id, "spatial_param_p"))
    cstripe[n_tot, 1] = "spatial"
    cstripe[n_tot, 2] = _sp_clean_colname(pname)

    V_mat = diag(se_vec :^ 2)

    st_matrix(b_name, b_vec)
    st_matrixcolstripe(b_name, cstripe)
    st_matrix(v_name, V_mat)
    st_matrixrowstripe(v_name, cstripe)
    st_matrixcolstripe(v_name, cstripe)
    st_matrix(se_name, se_vec)
    st_matrixcolstripe(se_name, cstripe)

    st_matrix(tbl_name, tbl_mat)
    st_matrixrowstripe(tbl_name, cstripe)
    tbl_cstripe = ("" , "coef" \ "" , "se" \ "" , "z" \ "" , "p_value")
    st_matrixcolstripe(tbl_name, tbl_cstripe)

    // LeSage-Pace impacts matrix (if SAR or SDM)
    imp_key = (mkey == "sdm" ? "impacts_sdm" : (mkey == "sar" ? "impacts_sar" : ""))
    imp_id = (imp_key != "" ? _sp_child(A, root, imp_key) : 0)
    if (imp_id > 0) {
        v_ids = _sp_children(A, _sp_child(A, imp_id, "variables"))
        if (rows(v_ids) > 0) {
            imp_mat = J(rows(v_ids), 6, .)
            rstripe = J(rows(v_ids), 2, "")
            for (i = 1; i <= rows(v_ids); i++) {
                cid = v_ids[i]
                d_id  = _sp_child(A, cid, "direct")
                in_id = _sp_child(A, cid, "indirect")
                to_id = _sp_child(A, cid, "total")
                imp_mat[i, .] = (_sp_num(A, d_id, "point"), _sp_num(A, d_id, "mc_std_error"), _sp_num(A, in_id, "point"), _sp_num(A, in_id, "mc_std_error"), _sp_num(A, to_id, "point"), _sp_num(A, to_id, "mc_std_error"))
                rstripe[i, 1] = ""
                rstripe[i, 2] = _sp_clean_colname(_sp_str(A, cid, "name"))
            }
            imp_cstripe = ("", "direct" \ "", "direct_se" \ "", "indirect" \ "", "indirect_se" \ "", "total" \ "", "total_se")
            st_matrix(imp_name, imp_mat)
            st_matrixrowstripe(imp_name, rstripe)
            st_matrixcolstripe(imp_name, imp_cstripe)
            st_local("sp_has_impacts", "1")
        }
        else {
            st_local("sp_has_impacts", "0")
        }
    }
    else {
        st_local("sp_has_impacts", "0")
    }
}

end
