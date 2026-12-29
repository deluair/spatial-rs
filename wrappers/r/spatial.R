#!/usr/bin/env Rscript
# Zero-dependency R wrapper for the pure-Rust `spatial` CLI binary (`spatial-cli`).
#
# Marshals R data.frames / matrices to temporary RFC-4180 CSV via `data.table::fwrite`
# (falling back to `utils::write.csv` only if `data.table` is absent), calls the
# compiled Rust `spatial` binary, and returns a tidy R list/data.frame object of
# S3 class `"spatial_fit"`.
#
# Zero CRAN installation required for JSON parsing: uses `jsonlite::fromJSON` when
# available and falls back automatically to a self-contained base-R JSON parser.
#
# Quickstart:
#   source("wrappers/r/spatial.R")
#   fit <- spatial_estimate(df, y ~ income + density, coords = c("lat", "lon"),
#                           k = 6, metric = "haversine", model = "all")
#   print(fit)
#   fit$coefficients
#   fit$impacts

.spatial_detect_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)))
  }
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
    if (!is.null(ofile) && nzchar(ofile)) {
      return(dirname(normalizePath(ofile, mustWork = FALSE)))
    }
  }
  getwd()
}

.SPATIAL_WRAPPER_DIR <- .spatial_detect_script_dir()

# ------------------------------------------------------------------------------
# Binary discovery
# ------------------------------------------------------------------------------

spatial_find_binary <- function(binary = NULL) {
  exe_names <- if (.Platform$OS.type == "windows") {
    c("spatial.exe", "spatial-cli.exe", "spatial", "spatial-cli")
  } else {
    c("spatial", "spatial-cli")
  }

  is_executable <- function(p) {
    if (is.null(p) || !nzchar(p)) return(FALSE)
    if (!file.exists(p) || dir.exists(p)) return(FALSE)
    if (.Platform$OS.type == "windows") return(TRUE)
    file.access(p, mode = 1L) == 0L
  }

  if (!is.null(binary)) {
    p <- path.expand(as.character(binary)[1L])
    if (is_executable(p)) return(normalizePath(p, mustWork = TRUE))
    stop(sprintf("Explicit spatial binary not found or not executable: %s", p), call. = FALSE)
  }

  candidates <- character(0L)
  for (ev in c("SPATIAL_BIN", "SPATIAL_CLI_BIN")) {
    val <- Sys.getenv(ev, unset = "")
    if (nzchar(val)) candidates <- c(candidates, path.expand(val))
  }

  target_dirs <- character(0L)
  cargo_td <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_td)) target_dirs <- c(target_dirs, path.expand(cargo_td))

  repo_root <- normalizePath(file.path(.SPATIAL_WRAPPER_DIR, "..", ".."), mustWork = FALSE)
  target_dirs <- c(target_dirs, file.path(repo_root, "target"), file.path(getwd(), "target"))

  for (td in unique(target_dirs)) {
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(td, prof, nm))
      }
    }
  }

  for (cand in unique(candidates)) {
    if (is_executable(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  for (nm in exe_names) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate compiled Rust `spatial` binary (`spatial-cli`). ",
      "Run `cargo build --release` in spatial-rs or set Sys.setenv(SPATIAL_BIN = '/path/to/spatial')."
    ),
    call. = FALSE
  )
}

# ------------------------------------------------------------------------------
# Zero-dependency JSON parser fallback (used when `jsonlite` is not installed)
# ------------------------------------------------------------------------------

.spatial_unescape_json_string <- function(raw_tok) {
  s <- substr(raw_tok, 2L, nchar(raw_tok) - 1L)
  if (!grepl("\\", s, fixed = TRUE)) return(s)
  chars <- strsplit(s, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      nxt <- chars[i + 1L]
      k <- k + 1L
      if (nxt == "\"") {
        out[k] <- "\""
        i <- i + 2L
      } else if (nxt == "\\") {
        out[k] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[k] <- "/"
        i <- i + 2L
      } else if (nxt == "b") {
        out[k] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[k] <- "\f"
        i <- i + 2L
      } else if (nxt == "n") {
        out[k] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[k] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[k] <- "\t"
        i <- i + 2L
      } else if (nxt == "u" && i + 5L <= n) {
        hex <- paste(chars[(i + 2L):(i + 5L)], collapse = "")
        out[k] <- intToUtf8(strtoi(hex, base = 16L))
        i <- i + 6L
      } else {
        out[k] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[k] <- ch
      i <- i + 1L
    }
  }
  paste(out[seq_len(k)], collapse = "")
}

.spatial_parse_json_text <- function(text) {
  tok_pat <- paste0(
    '"(?:[^"\\\\]|\\\\.)*"|',
    '-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|',
    'true|false|null|[\\{\\}\\[\\]:,]'
  )
  m <- gregexpr(tok_pat, text, perl = TRUE)
  tokens <- regmatches(text, m)[[1L]]
  ntok <- length(tokens)
  if (ntok == 0L) stop("Empty JSON response from spatial CLI", call. = FALSE)

  pos <- 1L

  parse_value <- function() {
    if (pos > ntok) stop("Unexpected end of JSON input", call. = FALSE)
    tok <- tokens[pos]
    if (tok == "{") {
      pos <<- pos + 1L
      obj <- list()
      if (pos <= ntok && tokens[pos] == "}") {
        pos <<- pos + 1L
        return(obj)
      }
      repeat {
        if (pos > ntok || substr(tokens[pos], 1L, 1L) != "\"") {
          stop(sprintf("Expected JSON object key at token %d", pos), call. = FALSE)
        }
        key <- .spatial_unescape_json_string(tokens[pos])
        pos <<- pos + 1L
        if (pos > ntok || tokens[pos] != ":") {
          stop(sprintf("Expected ':' after JSON key '%s'", key), call. = FALSE)
        }
        pos <<- pos + 1L
        val <- parse_value()
        obj[[key]] <- val
        if (pos <= ntok && tokens[pos] == ",") {
          pos <<- pos + 1L
        } else if (pos <= ntok && tokens[pos] == "}") {
          pos <<- pos + 1L
          break
        } else {
          stop(sprintf("Expected ',' or '}' in JSON object at token %d", pos), call. = FALSE)
        }
      }
      return(obj)
    }
    if (tok == "[") {
      pos <<- pos + 1L
      arr <- list()
      if (pos <= ntok && tokens[pos] == "]") {
        pos <<- pos + 1L
        return(arr)
      }
      idx <- 0L
      repeat {
        idx <- idx + 1L
        arr[[idx]] <- parse_value()
        if (pos <= ntok && tokens[pos] == ",") {
          pos <<- pos + 1L
        } else if (pos <= ntok && tokens[pos] == "]") {
          pos <<- pos + 1L
          break
        } else {
          stop(sprintf("Expected ',' or ']' in JSON array at token %d", pos), call. = FALSE)
        }
      }
      return(arr)
    }
    pos <<- pos + 1L
    first <- substr(tok, 1L, 1L)
    if (first == "\"") return(.spatial_unescape_json_string(tok))
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    val <- suppressWarnings(as.numeric(tok))
    if (is.na(val)) stop(sprintf("Invalid JSON token '%s'", tok), call. = FALSE)
    val
  }

  parse_value()
}

.spatial_read_json <- function(json_path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(json_path, simplifyVector = FALSE))
  }
  text <- paste(readLines(json_path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .spatial_parse_json_text(text)
}

# ------------------------------------------------------------------------------
# CSV & weights marshaling (uses data.table::fwrite)
# ------------------------------------------------------------------------------

.spatial_write_csv <- function(df, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = path)
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, quote = TRUE)
  }
}

.spatial_marshal_weights <- function(weights, n, tmp_dir) {
  if (is.null(weights)) return(NULL)
  if (is.character(weights) && length(weights) == 1L) {
    wp <- path.expand(weights)
    if (!file.exists(wp)) stop(sprintf("Spatial weights file not found: %s", wp), call. = FALSE)
    return(normalizePath(wp, mustWork = TRUE))
  }

  coo_path <- file.path(tmp_dir, "weights_coo.csv")
  if (inherits(weights, "Matrix")) {
    if (!identical(as.integer(dim(weights)), c(as.integer(n), as.integer(n)))) {
      stop(sprintf("Sparse weights dimensions (%dx%d) do not match n=%d", nrow(weights), ncol(weights), n), call. = FALSE)
    }
    trip <- methods::as(weights, "TsparseMatrix")
    rows <- as.integer(trip@i)
    cols <- as.integer(trip@j)
    vals <- as.numeric(trip@x)
  } else if (is.matrix(weights)) {
    if (!identical(as.integer(dim(weights)), c(as.integer(n), as.integer(n)))) {
      stop(sprintf("Dense weights dimensions (%dx%d) do not match n=%d", nrow(weights), ncol(weights), n), call. = FALSE)
    }
    nz <- which(weights != 0, arr.ind = TRUE)
    rows <- as.integer(nz[, 1L] - 1L)
    cols <- as.integer(nz[, 2L] - 1L)
    vals <- as.numeric(weights[nz])
  } else {
    stop("`weights` must be a file path (.gal/.gwt/.csv), a dense matrix, or a Matrix sparse matrix", call. = FALSE)
  }

  if (any(!is.finite(vals))) stop("Weights matrix contains non-finite values", call. = FALSE)
  if (any(rows == cols & vals != 0)) {
    stop("Spatial weights matrix must have zero diagonal (w_ii = 0)", call. = FALSE)
  }
  keep <- (rows != cols) & (vals != 0)
  coo_df <- data.frame(row = rows[keep], col = cols[keep], weight = vals[keep])
  .spatial_write_csv(coo_df, coo_path)
  coo_path
}

.spatial_run_cli <- function(subcommand, args, binary = NULL, use_output_file = TRUE) {
  bin <- spatial_find_binary(binary)
  tmp_dir <- tempfile("spatial_r_out_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  err_path <- file.path(tmp_dir, "stderr.log")
  if (use_output_file) {
    json_path <- file.path(tmp_dir, "result.json")
    full_args <- c(subcommand, args, "--compact", "--output", json_path)
    status <- suppressWarnings(system2(bin, args = full_args, stdout = FALSE, stderr = err_path))
    if (!identical(as.integer(status), 0L) || !file.exists(json_path)) {
      err_txt <- if (file.exists(err_path)) paste(readLines(err_path, warn = FALSE), collapse = "\n") else ""
      stop(sprintf("spatial %s failed (exit %s): %s", subcommand, status, err_txt), call. = FALSE)
    }
    return(.spatial_read_json(json_path))
  }

  out_path <- file.path(tmp_dir, "stdout.json")
  status <- suppressWarnings(system2(bin, args = c(subcommand, args), stdout = out_path, stderr = err_path))
  if (!identical(as.integer(status), 0L) || !file.exists(out_path)) {
    err_txt <- if (file.exists(err_path)) paste(readLines(err_path, warn = FALSE), collapse = "\n") else ""
    stop(sprintf("spatial %s failed (exit %s): %s", subcommand, status, err_txt), call. = FALSE)
  }
  .spatial_read_json(out_path)
}

# ------------------------------------------------------------------------------
# Tidy data.frame converters
# ------------------------------------------------------------------------------

.spatial_null_num <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.spatial_tidy_mle_coeffs <- function(m, model_label) {
  if (is.null(m)) return(NULL)
  rows <- list()
  idx <- 0L

  idx <- idx + 1L
  rows[[idx]] <- data.frame(
    model = model_label,
    term_type = "spatial",
    term = as.character(m$spatial_param_name),
    estimate = as.numeric(m$spatial_param),
    std_error = as.numeric(m$spatial_param_se),
    z_stat = as.numeric(m$spatial_param_z),
    p_value = as.numeric(m$spatial_param_p),
    stringsAsFactors = FALSE
  )

  for (b in m$betas) {
    idx <- idx + 1L
    rows[[idx]] <- data.frame(
      model = model_label,
      term_type = "beta",
      term = as.character(b$name),
      estimate = as.numeric(b$estimate),
      std_error = as.numeric(b$std_error),
      z_stat = as.numeric(b$z_stat),
      p_value = as.numeric(b$p_value),
      stringsAsFactors = FALSE
    )
  }

  for (th in m$thetas) {
    idx <- idx + 1L
    rows[[idx]] <- data.frame(
      model = model_label,
      term_type = "theta",
      term = as.character(th$name),
      estimate = as.numeric(th$estimate),
      std_error = as.numeric(th$std_error),
      z_stat = as.numeric(th$z_stat),
      p_value = as.numeric(th$p_value),
      stringsAsFactors = FALSE
    )
  }

  df <- do.call(rbind, rows)
  rownames(df) <- NULL
  df
}

.spatial_tidy_ols_coeffs <- function(ols) {
  if (is.null(ols)) return(NULL)
  rows <- lapply(ols$coefficients, function(c) {
    data.frame(
      term = as.character(c$name),
      estimate = as.numeric(c$estimate),
      std_error = as.numeric(c$std_error),
      hc1_std_error = as.numeric(c$hc1_std_error),
      t_stat = as.numeric(c$t_stat),
      p_value = as.numeric(c$p_value),
      stringsAsFactors = FALSE
    )
  })
  df <- do.call(rbind, rows)
  rownames(df) <- NULL
  df
}

.spatial_tidy_impacts <- function(imp) {
  if (is.null(imp) || length(imp$variables) == 0L) return(NULL)
  rows <- list()
  idx <- 0L
  for (v in imp$variables) {
    for (eff in c("direct", "indirect", "total")) {
      comp <- v[[eff]]
      idx <- idx + 1L
      rows[[idx]] <- data.frame(
        model = as.character(imp$model_kind),
        variable = as.character(v$name),
        effect = eff,
        point = as.numeric(comp$point),
        mc_mean = as.numeric(comp$mc_mean),
        mc_std_error = as.numeric(comp$mc_std_error),
        z_stat = as.numeric(comp$z_stat),
        p_value_normal = as.numeric(comp$p_value_normal),
        p_value_empirical = as.numeric(comp$p_value_empirical),
        ci_lower = as.numeric(comp$ci_lower),
        ci_upper = as.numeric(comp$ci_upper),
        stringsAsFactors = FALSE
      )
    }
  }
  df <- do.call(rbind, rows)
  rownames(df) <- NULL
  df
}

.spatial_tidy_tests <- function(test_list) {
  if (is.null(test_list) || length(test_list) == 0L) return(NULL)
  rows <- lapply(test_list, function(t) {
    data.frame(
      test = as.character(t$name),
      statistic = as.numeric(t$statistic),
      df = as.integer(t$df),
      p_value = as.numeric(t$p_value),
      stringsAsFactors = FALSE
    )
  })
  df <- do.call(rbind, rows)
  rownames(df) <- NULL
  df
}

.spatial_wrap_mle_obj <- function(m) {
  if (is.null(m)) return(NULL)
  list(
    kind = as.character(m$kind),
    n = as.integer(m$n),
    k_x = as.integer(m$k_x),
    k_wx = as.integer(m$k_wx),
    spatial_param_name = as.character(m$spatial_param_name),
    spatial_param = as.numeric(m$spatial_param),
    spatial_param_se = as.numeric(m$spatial_param_se),
    spatial_param_z = as.numeric(m$spatial_param_z),
    spatial_param_p = as.numeric(m$spatial_param_p),
    coefficients = .spatial_tidy_mle_coeffs(m, as.character(m$kind)),
    sigma2_ml = as.numeric(m$sigma2_ml),
    sigma2_dof = as.numeric(m$sigma2_dof),
    log_lik = as.numeric(m$log_lik),
    log_lik_ols = as.numeric(m$log_lik_ols),
    aic = as.numeric(m$aic),
    bic = as.numeric(m$bic),
    lr_vs_ols = m$lr_vs_ols,
    wald_spatial = m$wald_spatial,
    pseudo_r2_nagelkerke = as.numeric(m$pseudo_r2_nagelkerke),
    pseudo_r2_corr = as.numeric(m$pseudo_r2_corr),
    pseudo_r2_full = .spatial_null_num(m$pseudo_r2_full),
    iterations = as.integer(m$iterations),
    logdet_evals = as.integer(m$logdet_evals)
  )
}

.spatial_build_fit <- function(payload) {
  sar <- .spatial_wrap_mle_obj(payload$sar)
  sem <- .spatial_wrap_mle_obj(payload$sem)
  sdm <- .spatial_wrap_mle_obj(payload$sdm)

  ols <- if (!is.null(payload$ols)) {
    list(
      coefficients = .spatial_tidy_ols_coeffs(payload$ols),
      sse = as.numeric(payload$ols$sse),
      sigma2_ml = as.numeric(payload$ols$sigma2_ml),
      sigma2_dof = as.numeric(payload$ols$sigma2_dof),
      log_lik = as.numeric(payload$ols$log_lik),
      r2 = as.numeric(payload$ols$r2),
      adj_r2 = as.numeric(payload$ols$adj_r2),
      aic = as.numeric(payload$ols$aic),
      bic = as.numeric(payload$ols$bic)
    )
  } else {
    NULL
  }

  fitted_models <- Filter(Negate(is.null), list(sar, sem, sdm))
  coefficients <- if (length(fitted_models) > 0L) {
    df <- do.call(rbind, lapply(fitted_models, function(m) m$coefficients))
    rownames(df) <- NULL
    df
  } else {
    NULL
  }

  model_summary <- if (length(fitted_models) > 0L) {
    df <- do.call(rbind, lapply(fitted_models, function(m) {
      data.frame(
        model = m$kind,
        spatial_param_name = m$spatial_param_name,
        spatial_param = m$spatial_param,
        spatial_param_se = m$spatial_param_se,
        spatial_param_z = m$spatial_param_z,
        spatial_param_p = m$spatial_param_p,
        sigma2_ml = m$sigma2_ml,
        sigma2_dof = m$sigma2_dof,
        log_lik = m$log_lik,
        aic = m$aic,
        bic = m$bic,
        pseudo_r2_nagelkerke = m$pseudo_r2_nagelkerke,
        n = m$n,
        stringsAsFactors = FALSE
      )
    }))
    rownames(df) <- NULL
    df
  } else {
    NULL
  }

  imp_sar <- .spatial_tidy_impacts(payload$impacts_sar)
  imp_sdm <- .spatial_tidy_impacts(payload$impacts_sdm)
  imp_list <- Filter(Negate(is.null), list(imp_sar, imp_sdm))
  impacts <- if (length(imp_list) > 0L) {
    df <- do.call(rbind, imp_list)
    rownames(df) <- NULL
    df
  } else {
    NULL
  }

  structure(
    list(
      n = as.integer(payload$n),
      k_x = as.integer(payload$k_x),
      y_column = as.character(payload$y_column),
      threads = as.integer(payload$threads),
      elapsed_ms = as.numeric(payload$elapsed_ms),
      weights_summary = payload$weights_summary,
      moran_i = payload$moran_i,
      geary_c = payload$geary_c,
      ols_residual_moran = payload$ols_residual_moran,
      anselin_lm = .spatial_tidy_tests(payload$anselin_lm),
      nested_tests = .spatial_tidy_tests(payload$nested_tests),
      ols = ols,
      sar = sar,
      sem = sem,
      sdm = sdm,
      coefficients = coefficients,
      model_summary = model_summary,
      impacts = impacts,
      impacts_sar = imp_sar,
      impacts_sdm = imp_sdm,
      raw = payload
    ),
    class = "spatial_fit"
  )
}

# ------------------------------------------------------------------------------
# Input resolution helpers
# ------------------------------------------------------------------------------

.spatial_prepare_dataset <- function(data, y, x, coords, no_intercept) {
  y_col <- NULL
  x_cols <- character(0L)
  coord_cols <- NULL
  eff_no_intercept <- isTRUE(no_intercept)

  if (inherits(y, "formula")) {
    if (is.null(data) || !is.data.frame(data)) {
      stop("When passing a formula `y ~ x1 + x2`, `data` must be a data.frame", call. = FALSE)
    }
    tt <- stats::terms(y, data = data)
    if (attr(tt, "intercept") == 0L) eff_no_intercept <- TRUE
    mf <- stats::model.frame(tt, data = data, na.action = stats::na.fail)
    y_vec <- as.numeric(stats::model.response(mf))
    y_col <- as.character(y[[2L]])
    mm <- stats::model.matrix(tt, data = mf)
    if ("(Intercept)" %in% colnames(mm)) {
      mm <- mm[, colnames(mm) != "(Intercept)", drop = FALSE]
    }
    export_df <- data.frame(stats::setNames(list(y_vec), y_col), check.names = FALSE)
    if (ncol(mm) > 0L) {
      x_cols <- colnames(mm)
      for (nm in x_cols) export_df[[nm]] <- as.numeric(mm[, nm])
    }
  } else if (is.data.frame(data) && is.character(y) && length(y) == 1L) {
    if (!y %in% names(data)) stop(sprintf("Dependent column '%s' not found in data", y), call. = FALSE)
    y_col <- y
    if (is.null(x)) {
      exclude <- c(y_col, if (is.character(coords)) coords else character(0L))
      cand <- setdiff(names(data), exclude)
      x_cols <- cand[vapply(data[cand], is.numeric, logical(1L))]
    } else {
      x_cols <- as.character(x)
      missing_x <- setdiff(x_cols, names(data))
      if (length(missing_x) > 0L) {
        stop(sprintf("Covariate column(s) not found in data: %s", paste(missing_x, collapse = ", ")), call. = FALSE)
      }
    }
    export_df <- data.frame(stats::setNames(list(as.numeric(data[[y_col]])), y_col), check.names = FALSE)
    for (nm in x_cols) export_df[[nm]] <- as.numeric(data[[nm]])
  } else {
    y_vec <- as.numeric(y)
    n <- length(y_vec)
    y_col <- "y"
    export_df <- data.frame(y = y_vec, check.names = FALSE)
    if (!is.null(x) && length(x) > 0L) {
      x_mat <- as.matrix(x)
      if (nrow(x_mat) != n) {
        stop(sprintf("nrow(x) (%d) does not match length(y) (%d)", nrow(x_mat), n), call. = FALSE)
      }
      x_cols <- colnames(x_mat)
      if (is.null(x_cols) || any(!nzchar(x_cols))) {
        x_cols <- paste0("x", seq_len(ncol(x_mat)))
      }
      for (j in seq_len(ncol(x_mat))) export_df[[x_cols[j]]] <- as.numeric(x_mat[, j])
    }
  }

  n <- nrow(export_df)
  if (n < 4L) stop(sprintf("At least 4 observations are required, got n=%d", n), call. = FALSE)

  if (!is.null(coords)) {
    if (is.character(coords) && length(coords) == 2L) {
      if (is.null(data) || !is.data.frame(data)) {
        stop("Character `coords = c('c1', 'c2')` requires `data` to be a data.frame", call. = FALSE)
      }
      missing_c <- setdiff(coords, names(data))
      if (length(missing_c) > 0L) {
        stop(sprintf("Coordinate column(s) not found in data: %s", paste(missing_c, collapse = ", ")), call. = FALSE)
      }
      c0 <- coords[1L]
      c1 <- coords[2L]
      export_df[[c0]] <- as.numeric(data[[c0]])
      export_df[[c1]] <- as.numeric(data[[c1]])
      coord_cols <- c(c0, c1)
    } else {
      c_mat <- as.matrix(coords)
      if (!identical(as.integer(dim(c_mat)), c(as.integer(n), 2L))) {
        stop(sprintf("Numeric `coords` must have dimensions (%d x 2)", n), call. = FALSE)
      }
      c0 <- "_spatial_c0"
      c1 <- "_spatial_c1"
      export_df[[c0]] <- as.numeric(c_mat[, 1L])
      export_df[[c1]] <- as.numeric(c_mat[, 2L])
      coord_cols <- c(c0, c1)
    }
  }

  for (col_nm in names(export_df)) {
    if (any(!is.finite(export_df[[col_nm]]))) {
      stop(sprintf("Column '%s' contains NA/NaN/Inf values", col_nm), call. = FALSE)
    }
  }

  list(
    df = export_df,
    n = n,
    y_col = y_col,
    x_cols = x_cols,
    coord_cols = coord_cols,
    no_intercept = eff_no_intercept
  )
}

.spatial_append_weight_flags <- function(cli_args, coord_cols, weights_path, grid, contiguity, k, metric, style) {
  if (!is.null(coord_cols)) {
    cli_args <- c(cli_args, "--coords", paste(coord_cols, collapse = ","))
  }
  if (!is.null(weights_path)) {
    cli_args <- c(cli_args, "--weights", weights_path)
  }
  if (!is.null(grid)) {
    grid_str <- if (is.character(grid)) grid[1L] else sprintf("%dx%d", as.integer(grid[1L]), as.integer(grid[2L]))
    cli_args <- c(cli_args, "--grid", grid_str)
  }
  if (!is.null(contiguity)) {
    cli_args <- c(cli_args, "--contiguity", as.character(contiguity)[1L])
  }
  if (is.null(weights_path) && is.null(grid)) {
    cli_args <- c(cli_args, "--k", as.character(as.integer(k)))
  }
  if (!is.null(metric)) {
    cli_args <- c(cli_args, "--metric", as.character(metric)[1L])
  }
  c(cli_args, "--style", as.character(style)[1L])
}

# ------------------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------------------

spatial_info <- function(binary = NULL) {
  .spatial_run_cli("info", character(0L), binary = binary, use_output_file = FALSE)
}

spatial_estimate <- function(
  data = NULL,
  y = NULL,
  x = NULL,
  coords = NULL,
  weights = NULL,
  grid = NULL,
  contiguity = NULL,
  k = 6L,
  metric = NULL,
  style = "row",
  model = "all",
  logdet = "auto",
  cov = "fisher",
  permutations = 999L,
  impacts_draws = 1000L,
  seed = 42L,
  threads = NULL,
  no_intercept = FALSE,
  binary = NULL
) {
  # Support spatial_estimate(df, y ~ x1 + x2), spatial_estimate(y ~ x1 + x2, df),
  # and positional matrix calls spatial_estimate(y_vec, X_mat, ...).
  if (inherits(data, "formula") && is.data.frame(y)) {
    tmp_f <- data
    data <- y
    y <- tmp_f
  } else if (inherits(data, "formula") && is.null(y)) {
    stop("Provide `data` (e.g., spatial_estimate(y ~ x1 + x2, data = df))", call. = FALSE)
  } else if (is.numeric(data) && !is.data.frame(data) && is.null(x)) {
    x <- y
    y <- data
    data <- NULL
  }

  prep <- .spatial_prepare_dataset(data, y, x, coords, no_intercept)
  tmp_dir <- tempfile("spatial_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "input.csv")
  .spatial_write_csv(prep$df, csv_path)
  w_path <- .spatial_marshal_weights(weights, prep$n, tmp_dir)

  cli_args <- c(
    "--input", csv_path,
    "--y", prep$y_col,
    "--model", as.character(model)[1L],
    "--logdet", as.character(logdet)[1L],
    "--cov", as.character(cov)[1L],
    "--permutations", as.character(as.integer(permutations)),
    "--impacts-draws", as.character(as.integer(impacts_draws)),
    "--seed", as.character(as.integer(seed))
  )
  if (length(prep$x_cols) > 0L) {
    cli_args <- c(cli_args, "--x", paste(prep$x_cols, collapse = ","))
  }
  if (!is.null(threads)) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }
  if (prep$no_intercept) {
    cli_args <- c(cli_args, "--no-intercept")
  }

  eff_metric <- metric
  if (is.null(eff_metric) && !is.null(prep$coord_cols) && is.null(w_path) && is.null(grid)) {
    c_lo <- tolower(paste(prep$coord_cols, collapse = ","))
    eff_metric <- if (grepl("lat", c_lo, fixed = TRUE) || grepl("lon", c_lo, fixed = TRUE)) {
      "haversine"
    } else {
      "euclidean"
    }
  }

  cli_args <- .spatial_append_weight_flags(
    cli_args, prep$coord_cols, w_path, grid, contiguity, k, eff_metric, style
  )

  payload <- .spatial_run_cli("estimate", cli_args, binary = binary, use_output_file = TRUE)
  .spatial_build_fit(payload)
}

spatial_sar <- function(data = NULL, y = NULL, x = NULL, ...) {
  spatial_estimate(data = data, y = y, x = x, model = "sar", ...)
}

spatial_sem <- function(data = NULL, y = NULL, x = NULL, ...) {
  spatial_estimate(data = data, y = y, x = x, model = "sem", ...)
}

spatial_sdm <- function(data = NULL, y = NULL, x = NULL, ...) {
  spatial_estimate(data = data, y = y, x = x, model = "sdm", ...)
}

spatial_autocorr <- function(
  data = NULL,
  y = NULL,
  coords = NULL,
  weights = NULL,
  grid = NULL,
  contiguity = NULL,
  k = 6L,
  metric = NULL,
  style = "row",
  permutations = 9999L,
  seed = 42L,
  threads = NULL,
  binary = NULL
) {
  if (is.numeric(data) && !is.data.frame(data) && is.null(y)) {
    y <- data
    data <- NULL
  }
  prep <- .spatial_prepare_dataset(data, y, x = character(0L), coords = coords, no_intercept = FALSE)
  tmp_dir <- tempfile("spatial_r_ac_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "input.csv")
  .spatial_write_csv(prep$df, csv_path)
  w_path <- .spatial_marshal_weights(weights, prep$n, tmp_dir)

  cli_args <- c(
    "--input", csv_path,
    "--y", prep$y_col,
    "--permutations", as.character(as.integer(permutations)),
    "--seed", as.character(as.integer(seed))
  )
  if (!is.null(threads)) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }
  cli_args <- .spatial_append_weight_flags(
    cli_args, prep$coord_cols, w_path, grid, contiguity, k, metric, style
  )
  payload <- .spatial_run_cli("autocorr", cli_args, binary = binary, use_output_file = TRUE)

  mi <- payload$moran_i
  gc <- payload$geary_c
  summary_df <- data.frame(
    statistic = c("Moran's I", "Geary's C"),
    value = c(as.numeric(mi$statistic), as.numeric(gc$statistic)),
    expected = c(as.numeric(mi$expected), as.numeric(gc$expected)),
    z_randomization = c(as.numeric(mi$z_randomization), as.numeric(gc$z_randomization)),
    p_randomization = c(as.numeric(mi$p_randomization), as.numeric(gc$p_randomization)),
    p_perm_two_sided = c(
      if (!is.null(mi$permutation)) as.numeric(mi$permutation$p_value_two_sided) else NA_real_,
      if (!is.null(gc$permutation)) as.numeric(gc$permutation$p_value_two_sided) else NA_real_
    ),
    stringsAsFactors = FALSE
  )

  list(
    n = as.integer(payload$n),
    y_column = as.character(payload$y_column),
    summary = summary_df,
    moran_i = mi,
    geary_c = gc,
    lisa = payload$lisa,
    getis_ord_gi_star = payload$getis_ord_gi_star,
    weights_summary = payload$weights_summary,
    elapsed_ms = as.numeric(payload$elapsed_ms),
    raw = payload
  )
}

spatial_impacts <- function(
  data = NULL,
  y = NULL,
  x = NULL,
  coords = NULL,
  weights = NULL,
  grid = NULL,
  contiguity = NULL,
  k = 6L,
  metric = NULL,
  style = "row",
  model = "sdm",
  logdet = "auto",
  cov = "fisher",
  impacts_draws = 1000L,
  seed = 42L,
  threads = NULL,
  no_intercept = FALSE,
  binary = NULL
) {
  if (inherits(data, "formula") && is.data.frame(y)) {
    tmp_f <- data
    data <- y
    y <- tmp_f
  } else if (inherits(data, "formula") && is.null(y)) {
    stop("Provide `data` (e.g., spatial_impacts(y ~ x1 + x2, data = df))", call. = FALSE)
  } else if (is.numeric(data) && !is.data.frame(data) && is.null(x)) {
    x <- y
    y <- data
    data <- NULL
  }
  prep <- .spatial_prepare_dataset(data, y, x, coords, no_intercept)
  tmp_dir <- tempfile("spatial_r_imp_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "input.csv")
  .spatial_write_csv(prep$df, csv_path)
  w_path <- .spatial_marshal_weights(weights, prep$n, tmp_dir)

  cli_args <- c(
    "--input", csv_path,
    "--y", prep$y_col,
    "--model", as.character(model)[1L],
    "--logdet", as.character(logdet)[1L],
    "--cov", as.character(cov)[1L],
    "--impacts-draws", as.character(as.integer(impacts_draws)),
    "--seed", as.character(as.integer(seed))
  )
  if (length(prep$x_cols) > 0L) {
    cli_args <- c(cli_args, "--x", paste(prep$x_cols, collapse = ","))
  }
  if (!is.null(threads)) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }
  if (prep$no_intercept) {
    cli_args <- c(cli_args, "--no-intercept")
  }
  cli_args <- .spatial_append_weight_flags(
    cli_args, prep$coord_cols, w_path, grid, contiguity, k, metric, style
  )

  payload <- .spatial_run_cli("impacts", cli_args, binary = binary, use_output_file = TRUE)
  list(
    n = as.integer(payload$n),
    model_fit = .spatial_wrap_mle_obj(payload$model_fit),
    impacts = .spatial_tidy_impacts(payload$impacts),
    weights_summary = payload$weights_summary,
    elapsed_ms = as.numeric(payload$elapsed_ms),
    raw = payload
  )
}

# ------------------------------------------------------------------------------
# S3 methods for "spatial_fit"
# ------------------------------------------------------------------------------

print.spatial_fit <- function(x, digits = 4L, ...) {
  cat(sprintf(
    "spatial-rs fit (n = %d, k_x = %d, y = '%s', elapsed = %.2f ms)\n",
    x$n, x$k_x, x$y_column, x$elapsed_ms
  ))
  cat(sprintf(
    "  Moran's I = %+.5f (p_rand = %.3e) | Geary's C = %+.5f (p_rand = %.3e)\n",
    as.numeric(x$moran_i$statistic), as.numeric(x$moran_i$p_randomization),
    as.numeric(x$geary_c$statistic), as.numeric(x$geary_c$p_randomization)
  ))
  if (!is.null(x$model_summary)) {
    cat("\nModel comparison:\n")
    print(x$model_summary[, c("model", "spatial_param_name", "spatial_param", "spatial_param_se", "log_lik", "aic", "bic")],
          row.names = FALSE, digits = digits)
  }
  if (!is.null(x$impacts)) {
    cat("\nLeSage-Pace Impacts:\n")
    print(x$impacts[, c("model", "variable", "effect", "point", "mc_std_error", "p_value_normal")],
          row.names = FALSE, digits = digits)
  }
  invisible(x)
}

summary.spatial_fit <- function(object, digits = 4L, ...) {
  print.spatial_fit(object, digits = digits, ...)
  if (!is.null(object$coefficients)) {
    cat("\nCoefficients:\n")
    print(object$coefficients, row.names = FALSE, digits = digits)
  }
  if (!is.null(object$anselin_lm)) {
    cat("\nAnselin LM Diagnostics:\n")
    print(object$anselin_lm, row.names = FALSE, digits = digits)
  }
  if (!is.null(object$nested_tests)) {
    cat("\nNested Specification Tests:\n")
    print(object$nested_tests, row.names = FALSE, digits = digits)
  }
  invisible(object)
}

coef.spatial_fit <- function(object, model = NULL, ...) {
  target <- if (!is.null(model)) {
    object[[tolower(model)]]
  } else if (!is.null(object$sdm)) {
    object$sdm
  } else if (!is.null(object$sar)) {
    object$sar
  } else {
    object$sem
  }
  if (is.null(target)) return(numeric(0L))
  stats::setNames(target$coefficients$estimate, target$coefficients$term)
}

# ------------------------------------------------------------------------------
# Standalone runnable self-test when executed directly via `Rscript`
# ------------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  set.seed(42L)
  side <- 8L
  n <- side * side
  grid_coords <- expand.grid(col = seq_len(side) - 1L, row = seq_len(side) - 1L)
  df <- data.frame(
    row = grid_coords$row,
    col = grid_coords$col,
    income = stats::rnorm(n),
    density = stats::rnorm(n)
  )

  # Build Queen row-standardized matrix for DGP generation.
  W <- matrix(0, nrow = n, ncol = n)
  for (r in seq_len(side) - 1L) {
    for (c in seq_len(side) - 1L) {
      i <- r * side + c + 1L
      for (dr in -1L:1L) {
        for (dc in -1L:1L) {
          if (dr == 0L && dc == 0L) next
          nr <- r + dr
          nc <- c + dc
          if (nr >= 0L && nr < side && nc >= 0L && nc < side) {
            W[i, nr * side + nc + 1L] <- 1
          }
        }
      }
    }
  }
  W <- W / rowSums(W)
  rhs <- 1.5 + 2.0 * df$income - 1.2 * df$density +
    0.8 * as.numeric(W %*% df$income) - 0.6 * as.numeric(W %*% df$density) +
    0.4 * stats::rnorm(n)
  df$y <- as.numeric(solve(diag(n) - 0.55 * W, rhs))

  fit_formula <- spatial_estimate(
    df, y ~ income + density,
    grid = c(side, side), contiguity = "queen",
    model = "all", permutations = 99L, impacts_draws = 200L, seed = 42L
  )
  fit_matrix <- spatial_estimate(
    df, y = "y", x = c("income", "density"),
    weights = W, model = "sdm", permutations = 99L, impacts_draws = 200L, seed = 42L
  )
  stopifnot(
    inherits(fit_formula, "spatial_fit"),
    is.data.frame(fit_formula$coefficients),
    is.data.frame(fit_formula$impacts),
    is.data.frame(fit_formula$anselin_lm),
    max(abs(fit_formula$sdm$coefficients$estimate - fit_matrix$sdm$coefficients$estimate)) < 1e-12
  )
  print(fit_formula)
}
