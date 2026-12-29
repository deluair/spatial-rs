#!/usr/bin/env Rscript
# Independent R reference oracle and benchmark for spatial-rs.
#
# Uses ONLY preinstalled base/recommended + fleet packages:
#   base, stats, utils, methods, Matrix, data.table
# Zero install.packages() calls and zero jsonlite dependency.
#
# Implements the exact specification in docs/MATH_SPEC.md and benchmarks/bench_python.py:
#   - Row-normalized k-NN Haversine / Euclidean sparse spatial weights (dgCMatrix)
#   - Global Moran's I & Geary's C (exact analytical moments + batched sparse permutations)
#   - Local Moran's I_i (LISA, Anselin 1995 / Sokal et al. 1998 conditional moments)
#   - Local Getis-Ord G_i* (Ord & Getis 1995, BinarySelfInclude scale-invariant form)
#   - OLS (LAPACK Householder QR), Cliff-Ord (1981) residual Moran's I, Anselin (1988) LM tests
#   - SAR, SEM, SDM MLE via Matrix::determinant sparse LU + bounded Brent optimize()
#   - Exact Expected Fisher Information covariance matrices & nested LR/Wald tests
#   - LeSage & Pace (2009) direct/indirect/total impacts (exact eigen + Hutchinson power series)
#
# Writes valid JSON to benchmarks/r_results.json with top-level keys:
#   engine, r_version, seed, parity_metrics, parity_ms, scale_ms_median, scale_runs_ms, scale_n

suppressPackageStartupMessages({
  library(methods)
  library(Matrix)
  library(data.table)
})

EARTH_RADIUS_KM <- 6371.0088

# ------------------------------------------------------------------------------
# Minimal zero-dependency JSON serializer (base R only, IEEE-754 round-trip)
# ------------------------------------------------------------------------------

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_scalar_num <- function(x) {
  if (is.na(x) || !is.finite(x)) {
    return("null")
  }
  if (is.integer(x)) {
    return(sprintf("%d", x))
  }
  if (x == 0.0) {
    x <- 0.0
  }
  sprintf("%.17g", x)
}

to_json <- function(x, indent = 0L) {
  force_array <- inherits(x, "AsIs")
  if (force_array) {
    rem_cls <- setdiff(attr(x, "class"), "AsIs")
    attr(x, "class") <- if (length(rem_cls) > 0L) rem_cls else NULL
  }

  if (is.null(x)) {
    return("null")
  }

  if (is.list(x)) {
    nms <- names(x)
    n <- length(x)
    if (n == 0L) {
      return(if (!is.null(nms)) "{}" else "[]")
    }
    pad_in <- strrep(" ", indent + 2L)
    pad_out <- strrep(" ", indent)
    if (!is.null(nms)) {
      parts <- character(n)
      for (i in seq_len(n)) {
        key_str <- json_escape_string(nms[i])
        val_str <- to_json(x[[i]], indent + 2L)
        parts[i] <- paste0(pad_in, key_str, ": ", val_str)
      }
      return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad_out, "}"))
    } else {
      parts <- vapply(x, function(el) paste0(pad_in, to_json(el, indent + 2L)), character(1L))
      return(paste0("[\n", paste(parts, collapse = ",\n"), "\n", pad_out, "]"))
    }
  }

  n <- length(x)
  if (n == 0L) {
    return("[]")
  }

  if (is.logical(x)) {
    vals <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
    if (n == 1L && !force_array) return(vals[1L])
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }

  if (is.integer(x)) {
    vals <- ifelse(is.na(x), "null", sprintf("%d", x))
    if (n == 1L && !force_array) return(vals[1L])
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }

  if (is.numeric(x)) {
    vals <- vapply(x, json_scalar_num, character(1L))
    if (n == 1L && !force_array) return(vals[1L])
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }

  if (is.character(x)) {
    vals <- ifelse(is.na(x), "null", vapply(x, json_escape_string, character(1L)))
    if (n == 1L && !force_array) return(vals[1L])
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }

  stop(sprintf("Unsupported type for JSON serialization: %s", paste(class(x), collapse = ",")))
}

# ------------------------------------------------------------------------------
# Statistical helpers
# ------------------------------------------------------------------------------

normal_two_sided_p <- function(z) {
  2.0 * stats::pnorm(abs(z), lower.tail = FALSE)
}

test_dict <- function(name, stat, df) {
  s <- max(0.0, as.numeric(stat))
  df_i <- as.integer(df)
  list(
    name = name,
    statistic = s,
    df = df_i,
    p_value = as.numeric(stats::pchisq(s, df = df_i, lower.tail = FALSE))
  )
}

perm_summary <- function(obs, sims) {
  m <- length(sims)
  mu <- mean(sims)
  sd_val <- stats::sd(sims)
  z <- if (is.finite(sd_val) && sd_val > 0.0) (obs - mu) / sd_val else 0.0
  c_ge <- as.integer(sum(sims >= obs))
  c_le <- as.integer(sum(sims <= obs))
  p_one <- (min(c_ge, c_le) + 1.0) / (m + 1.0)
  p_two <- min(1.0, 2.0 * p_one)
  list(
    permutations = as.integer(m),
    mean = as.numeric(mu),
    std_dev = as.numeric(sd_val),
    z_score = as.numeric(z),
    p_value_one_sided = as.numeric(p_one),
    p_value_two_sided = as.numeric(p_two),
    count_ge = c_ge,
    count_le = c_le
  )
}

# ------------------------------------------------------------------------------
# Spatial weights (k-NN Haversine / Euclidean) and Cliff-Ord invariants
# ------------------------------------------------------------------------------

unit_sphere_xyz <- function(lat_deg, lon_deg) {
  lat <- lat_deg * (pi / 180.0)
  lon <- lon_deg * (pi / 180.0)
  clat <- cos(lat)
  cbind(clat * cos(lon), clat * sin(lon), sin(lat))
}

haversine_km_one_to_all <- function(lat1_rad, lon1_rad, lat_rad, lon_rad) {
  dlat <- 0.5 * (lat_rad - lat1_rad)
  dlon <- 0.5 * (lon_rad - lon1_rad)
  a <- sin(dlat)^2 + cos(lat1_rad) * cos(lat_rad) * sin(dlon)^2
  2.0 * EARTH_RADIUS_KM * asin(pmin(1.0, sqrt(a)))
}

build_knn_weights <- function(c0, c1, k, metric = "haversine") {
  n <- length(c0)
  if (metric == "haversine") {
    pts <- unit_sphere_xyz(c0, c1)
    lat_rad <- c0 * (pi / 180.0)
    lon_rad <- c1 * (pi / 180.0)
  } else if (metric == "euclidean") {
    pts <- cbind(c0, c1)
    lat_rad <- NULL
    lon_rad <- NULL
  } else {
    stop(sprintf("Unsupported metric: %s", metric))
  }

  p_dim <- ncol(pts)
  idx_all <- seq_len(n)
  cols <- integer(n * k)
  rows <- rep(idx_all, each = k)

  # Chunked vectorized squared-distance computation (chordal distance is strictly
  # monotone with Haversine distance; verify exact Haversine on any near-ties).
  chunk_sz <- 256L
  pos <- 1L
  for (start in seq.int(1L, n, by = chunk_sz)) {
    end <- min(n, start + chunk_sz - 1L)
    b_sz <- end - start + 1L
    # Matrix d2 of shape (b_sz, n) without forming n x n.
    d2 <- matrix(0.0, nrow = b_sz, ncol = n)
    for (dim_j in seq_len(p_dim)) {
      diff_j <- outer(pts[start:end, dim_j], pts[, dim_j], "-")
      d2 <- d2 + diff_j * diff_j
    }
    for (r_loc in seq_len(b_sz)) {
      i <- start + r_loc - 1L
      row_d2 <- d2[r_loc, ]
      row_d2[i] <- Inf
      ord <- order(row_d2, idx_all)
      d_k <- row_d2[ord[k]]
      d_kp1 <- row_d2[ord[k + 1L]]
      scale_d <- max(1e-12, d_k)
      if ((d_kp1 - d_k) <= 1e-12 * scale_d) {
        if (metric == "haversine") {
          d_exact <- haversine_km_one_to_all(lat_rad[i], lon_rad[i], lat_rad, lon_rad)
        } else {
          d_exact <- sqrt((c0 - c0[i])^2 + (c1 - c1[i])^2)
        }
        d_exact[i] <- Inf
        ord <- order(d_exact, idx_all)
      }
      chosen <- sort(ord[seq_len(k)])
      cols[pos:(pos + k - 1L)] <- chosen
      pos <- pos + k
    }
  }

  W <- Matrix::sparseMatrix(
    i = rows,
    j = cols,
    x = rep(1.0 / k, n * k),
    dims = c(n, n)
  )
  W
}

weight_invariants <- function(W, source_label) {
  n <- nrow(W)
  rs <- as.numeric(Matrix::rowSums(W))
  cs <- as.numeric(Matrix::colSums(W))
  s0 <- sum(rs)
  W_sym <- W + Matrix::t(W)
  s1 <- 0.5 * sum(W_sym@x * W_sym@x)
  s2 <- sum((rs + cs)^2)
  degs <- tabulate(W@i + 1L, nbins = n)
  diff_sym <- Matrix::drop0(W - Matrix::t(W), tol = 0.0)
  is_sym <- (length(diff_sym@x) == 0L) || (max(abs(diff_sym@x)) <= 1e-12)
  is_row_std <- all(abs(rs[degs > 0L] - 1.0) <= 1e-12)
  list(
    n = as.integer(n),
    nnz = as.integer(length(W@x)),
    s0 = as.numeric(s0),
    s1 = as.numeric(s1),
    s2 = as.numeric(s2),
    min_neighbors = as.integer(min(degs)),
    max_neighbors = as.integer(max(degs)),
    mean_neighbors = as.numeric(mean(degs)),
    island_count = as.integer(sum(degs == 0L)),
    is_symmetric = isTRUE(is_sym),
    is_row_standardized = isTRUE(is_row_std),
    source = source_label
  )
}

compute_spectral_bounds <- function(W, summary) {
  n <- nrow(W)
  omega_max <- if (summary$is_row_standardized && summary$island_count == 0L) 1.0 else NULL
  if (n <= 600L) {
    eigs_c <- eigen(as.matrix(W), only.values = TRUE)$values
    real_mask <- abs(Im(eigs_c)) <= 1e-10
    real_vals <- Re(eigs_c[real_mask])
    om_min <- if (length(real_vals) > 0L) min(real_vals) else -1.0
    om_max <- if (!is.null(omega_max)) omega_max else max(real_vals)
    return(list(
      omega_min = as.numeric(om_min),
      omega_max = as.numeric(om_max),
      complex_eigs = eigs_c,
      is_exact = TRUE
    ))
  }
  # Large row-normalized non-negative W satisfies ||W||_inf = 1 => |mu| <= 1.
  list(
    omega_min = -1.0,
    omega_max = if (!is.null(omega_max)) omega_max else 1.0,
    complex_eigs = NULL,
    is_exact = FALSE
  )
}

# ------------------------------------------------------------------------------
# Global spatial autocorrelation: Moran's I & Geary's C
# ------------------------------------------------------------------------------

moran_i <- function(y, W, summary, permutations = 0L) {
  n <- length(y)
  n_f <- as.numeric(n)
  z <- y - mean(y)
  sum_z2 <- sum(z * z)
  m2 <- sum_z2 / n_f
  m4 <- sum((z * z)^2) / n_f
  b2 <- m4 / (m2 * m2)

  s0 <- summary$s0
  s1 <- summary$s1
  s2 <- summary$s2
  s0_sq <- s0 * s0

  wz <- as.numeric(W %*% z)
  factor_i <- n_f / (s0 * sum_z2)
  stat <- factor_i * sum(z * wz)
  exp_i <- -1.0 / (n_f - 1.0)

  e_i2_n <- (n_f * n_f * s1 - n_f * s2 + 3.0 * s0_sq) / ((n_f * n_f - 1.0) * s0_sq)
  var_n <- e_i2_n - exp_i * exp_i

  num_r <- n_f * ((n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0_sq) -
    b2 * ((n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0_sq)
  den_r <- (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * s0_sq
  var_r <- num_r / den_r - exp_i * exp_i

  z_n <- (stat - exp_i) / sqrt(var_n)
  z_r <- (stat - exp_i) / sqrt(var_r)

  res <- list(
    statistic = as.numeric(stat),
    expected = as.numeric(exp_i),
    var_normality = as.numeric(var_n),
    var_randomization = as.numeric(var_r),
    z_normality = as.numeric(z_n),
    z_randomization = as.numeric(z_r),
    p_normality = as.numeric(normal_two_sided_p(z_n)),
    p_randomization = as.numeric(normal_two_sided_p(z_r)),
    kurtosis_b2 = as.numeric(b2)
  )

  if (permutations > 0L) {
    sims <- numeric(permutations)
    batch <- 500L
    for (start in seq.int(1L, permutations, by = batch)) {
      end <- min(permutations, start + batch - 1L)
      b_sz <- end - start + 1L
      z_perm <- matrix(0.0, nrow = n, ncol = b_sz)
      for (col_b in seq_len(b_sz)) {
        z_perm[, col_b] <- z[sample.int(n, n, replace = FALSE)]
      }
      wz_perm <- as.matrix(W %*% z_perm)
      sims[start:end] <- factor_i * colSums(z_perm * wz_perm)
    }
    res$permutation <- perm_summary(stat, sims)
  }

  res
}

geary_c <- function(y, W, summary, permutations = 0L) {
  n <- length(y)
  n_f <- as.numeric(n)
  z <- y - mean(y)
  sum_z2 <- sum(z * z)
  m2 <- sum_z2 / n_f
  m4 <- sum((z * z)^2) / n_f
  b2 <- m4 / (m2 * m2)

  s0 <- summary$s0
  s1 <- summary$s1
  s2 <- summary$s2
  s0_sq <- s0 * s0

  # Exact direct difference formula eliminates cancellation on observed Geary's C.
  row_idx <- W@i + 1L
  col_idx <- rep.int(seq_len(n), diff(W@p))
  diff_z <- z[row_idx] - z[col_idx]
  factor_c <- (n_f - 1.0) / (2.0 * s0 * sum_z2)
  stat <- factor_c * sum(W@x * diff_z * diff_z)
  exp_c <- 1.0

  var_n <- ((2.0 * s1 + s2) * (n_f - 1.0) - 4.0 * s0_sq) / (2.0 * (n_f + 1.0) * s0_sq)
  term1 <- (n_f - 1.0) * s1 * (n_f * n_f - 3.0 * n_f + 3.0 - (n_f - 1.0) * b2)
  term2 <- 0.25 * (n_f - 1.0) * s2 * (n_f * n_f + 3.0 * n_f - 6.0 - (n_f * n_f - n_f + 2.0) * b2)
  term3 <- s0_sq * (n_f * n_f - 3.0 - (n_f - 1.0) * (n_f - 1.0) * b2)
  var_r <- (term1 - term2 + term3) / (n_f * (n_f - 2.0) * (n_f - 3.0) * s0_sq)

  z_n <- (stat - exp_c) / sqrt(var_n)
  z_r <- (stat - exp_c) / sqrt(var_r)

  res <- list(
    statistic = as.numeric(stat),
    expected = as.numeric(exp_c),
    var_normality = as.numeric(var_n),
    var_randomization = as.numeric(var_r),
    z_normality = as.numeric(z_n),
    z_randomization = as.numeric(z_r),
    p_normality = as.numeric(normal_two_sided_p(z_n)),
    p_randomization = as.numeric(normal_two_sided_p(z_r)),
    kurtosis_b2 = as.numeric(b2)
  )

  if (permutations > 0L) {
    rc_sum <- as.numeric(Matrix::rowSums(W)) + as.numeric(Matrix::colSums(W))
    sims <- numeric(permutations)
    batch <- 500L
    for (start in seq.int(1L, permutations, by = batch)) {
      end <- min(permutations, start + batch - 1L)
      b_sz <- end - start + 1L
      z_perm <- matrix(0.0, nrow = n, ncol = b_sz)
      for (col_b in seq_len(b_sz)) {
        z_perm[, col_b] <- z[sample.int(n, n, replace = FALSE)]
      }
      wz_perm <- as.matrix(W %*% z_perm)
      diag_part <- as.numeric(crossprod(rc_sum, z_perm * z_perm))
      cross_part <- 2.0 * colSums(z_perm * wz_perm)
      sims[start:end] <- factor_c * (diag_part - cross_part)
    }
    res$permutation <- perm_summary(stat, sims)
  }

  res
}

# ------------------------------------------------------------------------------
# Local spatial autocorrelation: LISA & Getis-Ord Gi*
# ------------------------------------------------------------------------------

sample_without_replacement_mat <- function(n_pool, k_draw, m_perms) {
  # For k_draw << n_pool (k=6, n>=400), collision resampling is rare (~1-4%).
  idx <- matrix(sample.int(n_pool, m_perms * k_draw, replace = TRUE), nrow = m_perms, ncol = k_draw)
  bad <- logical(m_perms)
  for (r in seq_len(m_perms)) {
    if (anyDuplicated(idx[r, ]) > 0L) {
      bad[r] <- TRUE
    }
  }
  while (any(bad)) {
    bad_pos <- which(bad)
    for (pos in bad_pos) {
      idx[pos, ] <- sample.int(n_pool, k_draw, replace = FALSE)
      bad[pos] <- FALSE
    }
  }
  idx
}

local_moran <- function(y, W, summary, permutations = 0L, include_arrays = FALSE) {
  n <- length(y)
  n_f <- as.numeric(n)
  z <- y - mean(y)
  sum_z2 <- sum(z * z)
  m2 <- sum_z2 / n_f

  lag <- as.numeric(W %*% z)
  local_i <- (z / m2) * lag

  wi_sum <- as.numeric(Matrix::rowSums(W))
  wi2_sum <- as.numeric(Matrix::rowSums(W * W))
  zi2 <- z * z
  s_minus_i_2 <- sum_z2 - zi2

  expected <- -(wi_sum * zi2) / ((n_f - 1.0) * m2)
  variance <- (zi2 / (m2 * m2)) *
    (((n_f - 1.0) * s_minus_i_2 - zi2) / ((n_f - 1.0) * (n_f - 1.0) * (n_f - 2.0))) *
    ((n_f - 1.0) * wi2_sum - wi_sum * wi_sum)
  variance <- pmax(variance, 0.0)
  z_score <- ifelse(variance > 0.0, (local_i - expected) / sqrt(variance), 0.0)
  p_anal <- ifelse(variance > 0.0, normal_two_sided_p(z_score), 1.0)
  global_i_check <- sum(local_i) / summary$s0

  degs <- tabulate(W@i + 1L, nbins = n)
  p_two <- NULL

  if (permutations > 0L) {
    p_two <- rep(1.0, n)
    unique_degs <- sort(unique(degs))
    # Extract row weights cleanly for non-uniform fallback.
    row_idx <- W@i + 1L
    col_idx <- rep.int(seq_len(n), diff(W@p))
    for (k_i in unique_degs) {
      if (k_i == 0L) next
      unit_ids <- which(degs == k_i)
      n_u <- length(unit_ids)
      uniform_w <- if (n_u == n) {
        all(abs(W@x - (1.0 / k_i)) <= 1e-15)
      } else {
        all(abs(W@x[row_idx %in% unit_ids] - (1.0 / k_i)) <= 1e-15)
      }
      c_ge <- numeric(n_u)
      c_le <- numeric(n_u)
      obs_lag <- lag[unit_ids]
      z_u <- z[unit_ids]
      sign_pos <- z_u > 0.0
      sign_neg <- z_u < 0.0

      batch <- if (permutations <= 1000L) permutations else 1000L
      if (uniform_w) {
        obs_sum <- obs_lag * k_i
        for (start in seq.int(1L, permutations, by = batch)) {
          b_sz <- min(permutations, start + batch - 1L) - start + 1L
          raw_idx <- sample_without_replacement_mat(n - 1L, k_i, b_sz)
          for (pos in seq_len(n_u)) {
            u <- unit_ids[pos]
            shifted <- raw_idx + (raw_idx >= u)
            sim_sum <- .rowSums(z[shifted], m = b_sz, n = k_i)
            if (sign_pos[pos]) {
              c_ge[pos] <- c_ge[pos] + sum(sim_sum >= obs_sum[pos])
              c_le[pos] <- c_le[pos] + sum(sim_sum <= obs_sum[pos])
            } else if (sign_neg[pos]) {
              c_ge[pos] <- c_ge[pos] + sum(sim_sum <= obs_sum[pos])
              c_le[pos] <- c_le[pos] + sum(sim_sum >= obs_sum[pos])
            } else {
              c_ge[pos] <- c_ge[pos] + b_sz
              c_le[pos] <- c_le[pos] + b_sz
            }
          }
        }
      } else {
        # Build per-unit weight rows in ascending col order.
        w_rows <- matrix(0.0, nrow = n_u, ncol = k_i)
        for (pos in seq_len(n_u)) {
          u <- unit_ids[pos]
          sel <- which(row_idx == u)
          ord_c <- order(col_idx[sel])
          w_rows[pos, ] <- W@x[sel[ord_c]]
        }
        for (start in seq.int(1L, permutations, by = batch)) {
          b_sz <- min(permutations, start + batch - 1L) - start + 1L
          raw_idx <- sample_without_replacement_mat(n - 1L, k_i, b_sz)
          for (pos in seq_len(n_u)) {
            u <- unit_ids[pos]
            shifted <- raw_idx + (raw_idx >= u)
            z_mat <- matrix(z[shifted], nrow = b_sz, ncol = k_i)
            sim_lag <- as.numeric(z_mat %*% w_rows[pos, ])
            if (sign_pos[pos]) {
              c_ge[pos] <- c_ge[pos] + sum(sim_lag >= obs_lag[pos])
              c_le[pos] <- c_le[pos] + sum(sim_lag <= obs_lag[pos])
            } else if (sign_neg[pos]) {
              c_ge[pos] <- c_ge[pos] + sum(sim_lag <= obs_lag[pos])
              c_le[pos] <- c_le[pos] + sum(sim_lag >= obs_lag[pos])
            } else {
              c_ge[pos] <- c_ge[pos] + b_sz
              c_le[pos] <- c_le[pos] + b_sz
            }
          }
        }
      }

      p_one <- (pmin(c_ge, c_le) + 1.0) / (permutations + 1.0)
      p_two[unit_ids] <- pmin(1.0, 2.0 * p_one)
    }
    raw_p <- p_two
  } else {
    raw_p <- p_anal
  }

  sig <- (degs > 0L) & (raw_p <= 0.05)
  out <- list(
    global_i_check = as.numeric(global_i_check),
    quadrant_counts = list(
      HighHigh = as.integer(sum(sig & (z > 0.0) & (lag > 0.0))),
      LowLow = as.integer(sum(sig & (z < 0.0) & (lag < 0.0))),
      HighLow = as.integer(sum(sig & (z > 0.0) & (lag < 0.0))),
      LowHigh = as.integer(sum(sig & (z < 0.0) & (lag > 0.0))),
      NotSignificant = as.integer(sum(!sig | (z == 0.0) | (lag == 0.0)))
    )
  )

  if (include_arrays) {
    out$local_i <- as.numeric(local_i)
    out$spatial_lag <- as.numeric(lag)
    out$expected <- as.numeric(expected)
    out$variance <- as.numeric(variance)
    out$z_score <- as.numeric(z_score)
    out$p_analytical <- as.numeric(p_anal)
    if (!is.null(p_two)) {
      out$p_permutation_two_sided <- as.numeric(p_two)
    }
  }

  out
}

getis_ord_gi_star <- function(y, W, permutations = 0L, include_arrays = FALSE) {
  n <- length(y)
  n_f <- as.numeric(n)
  z <- y - mean(y)
  s_pop <- sqrt(sum(z * z) / n_f)

  # Binary self-inclusive weights: w*_{ij} = 1 for j in N(i) union {i}.
  W_bin <- W
  W_bin@x[] <- 1.0
  degs <- tabulate(W_bin@i + 1L, nbins = n)
  w_sum <- as.numeric(degs) + 1.0
  s1_i <- w_sum
  rad <- (n_f * s1_i - w_sum * w_sum) / (n_f - 1.0)
  valid <- rad > 0.0
  num <- z + as.numeric(W_bin %*% z)
  denom <- s_pop * sqrt(pmax(rad, 0.0))
  gi_star <- ifelse(valid, num / denom, 0.0)
  p_anal <- ifelse(valid, normal_two_sided_p(gi_star), 1.0)

  p_two <- NULL
  if (permutations > 0L) {
    p_two <- rep(1.0, n)
    unique_degs <- sort(unique(degs))
    for (k_i in unique_degs) {
      unit_ids <- which((degs == k_i) & valid)
      n_u <- length(unit_ids)
      if (n_u == 0L) next
      if (k_i == 0L) {
        p_two[unit_ids] <- 1.0
        next
      }
      c_ge <- numeric(n_u)
      c_le <- numeric(n_u)
      obs_nbr_sum <- num[unit_ids] - z[unit_ids]
      batch <- if (permutations <= 1000L) permutations else 1000L
      for (start in seq.int(1L, permutations, by = batch)) {
        b_sz <- min(permutations, start + batch - 1L) - start + 1L
        raw_idx <- sample_without_replacement_mat(n - 1L, k_i, b_sz)
        for (pos in seq_len(n_u)) {
          u <- unit_ids[pos]
          shifted <- raw_idx + (raw_idx >= u)
          sim_nbr_sum <- .rowSums(z[shifted], m = b_sz, n = k_i)
          c_ge[pos] <- c_ge[pos] + sum(sim_nbr_sum >= obs_nbr_sum[pos])
          c_le[pos] <- c_le[pos] + sum(sim_nbr_sum <= obs_nbr_sum[pos])
        }
      }
      p_one <- (pmin(c_ge, c_le) + 1.0) / (permutations + 1.0)
      p_two[unit_ids] <- pmin(1.0, 2.0 * p_one)
    }
    raw_p <- p_two
  } else {
    raw_p <- p_anal
  }

  is_sig <- raw_p <= 0.05
  out <- list(
    star = TRUE,
    hotspots = as.integer(sum(is_sig & (gi_star > 0.0))),
    coldspots = as.integer(sum(is_sig & (gi_star < 0.0))),
    min_z = as.numeric(min(gi_star)),
    max_z = as.numeric(max(gi_star))
  )

  if (include_arrays) {
    out$statistics <- as.numeric(gi_star)
    out$p_analytical <- as.numeric(p_anal)
    if (!is.null(p_two)) {
      out$p_permutation_two_sided <- as.numeric(p_two)
    }
    out$is_significant <- as.logical(is_sig)
  }

  out
}

# ------------------------------------------------------------------------------
# OLS, Cliff-Ord residual Moran's I, and Anselin LM diagnostics
# ------------------------------------------------------------------------------

xtx_inv_from_qr <- function(qr_x, k) {
  r_mat <- qr.R(qr_x)
  r_inv <- backsolve(r_mat, diag(k))
  piv <- qr_x$pivot
  inv_piv <- integer(length(piv))
  inv_piv[piv] <- seq_along(piv)
  m <- tcrossprod(r_inv)
  m[inv_piv, inv_piv, drop = FALSE]
}

fit_ols <- function(y, X, x_names) {
  n <- nrow(X)
  k <- ncol(X)
  n_f <- as.numeric(n)
  k_f <- as.numeric(k)

  qr_x <- qr(X, LAPACK = TRUE)
  betas <- as.numeric(qr.coef(qr_x, y))
  fitted <- as.numeric(X %*% betas)
  resid <- y - fitted
  sse <- sum(resid * resid)
  sigma2_ml <- sse / n_f
  sigma2_dof <- sse / (n_f - k_f)
  log_lik <- -0.5 * n_f * (log(2.0 * pi) + 1.0 + log(sigma2_ml))

  y_c <- y - mean(y)
  tss <- sum(y_c * y_c)
  r2 <- 1.0 - sse / tss
  adj_r2 <- 1.0 - (sse / (n_f - k_f)) / (tss / (n_f - 1.0))

  p_eff <- k_f + 1.0
  aic <- -2.0 * log_lik + 2.0 * p_eff
  bic <- -2.0 * log_lik + p_eff * log(n_f)

  xtx_inv <- xtx_inv_from_qr(qr_x, k)
  se <- sqrt(pmax(sigma2_dof * diag(xtx_inv), 0.0))

  meat <- crossprod(X, X * (resid * resid))
  hc1_cov <- (n_f / (n_f - k_f)) * (xtx_inv %*% meat %*% xtx_inv)
  hc1_se <- sqrt(pmax(diag(hc1_cov), 0.0))

  t_stats <- betas / se
  p_vals <- 2.0 * stats::pt(abs(t_stats), df = n - k, lower.tail = FALSE)

  coeffs <- lapply(seq_len(k), function(j) {
    list(
      name = x_names[j],
      estimate = as.numeric(betas[j]),
      std_error = as.numeric(se[j]),
      hc1_std_error = as.numeric(hc1_se[j]),
      t_stat = as.numeric(t_stats[j]),
      p_value = as.numeric(p_vals[j])
    )
  })

  list(
    coefficients = coeffs,
    sse = as.numeric(sse),
    sigma2_ml = as.numeric(sigma2_ml),
    sigma2_dof = as.numeric(sigma2_dof),
    log_lik = as.numeric(log_lik),
    r2 = as.numeric(r2),
    adj_r2 = as.numeric(adj_r2),
    aic = as.numeric(aic),
    bic = as.numeric(bic)
  )
}

moran_i_ols_residuals <- function(y, X, W, Wt, summary) {
  n <- nrow(X)
  k <- ncol(X)
  n_f <- as.numeric(n)
  s0 <- summary$s0
  s1 <- summary$s1

  qr_x <- qr(X, LAPACK = TRUE)
  Q <- qr.Q(qr_x)
  y_hat <- as.numeric(Q %*% crossprod(Q, y))
  e <- y - y_hat
  sse <- sum(e * e)
  we <- as.numeric(W %*% e)
  stat <- (n_f / s0) * (sum(e * we) / sse)

  B <- 0.5 * (as.matrix(W %*% Q) + as.matrix(Wt %*% Q))
  C_mat <- crossprod(Q, B)
  tau1 <- -sum(diag(C_mat))
  norm_b_sq <- sum(B * B)
  norm_c_sq <- sum(C_mat * C_mat)
  tau2 <- 0.5 * s1 - 2.0 * norm_b_sq + norm_c_sq

  d_f <- n_f - as.numeric(k)
  scale_f <- n_f / s0
  exp_i <- scale_f * (tau1 / d_f)
  var_i <- (scale_f * scale_f) * (2.0 * (d_f * tau2 - tau1 * tau1)) / (d_f * d_f * (d_f + 2.0))
  z <- (stat - exp_i) / sqrt(var_i)

  list(
    statistic = as.numeric(stat),
    expected = as.numeric(exp_i),
    variance = as.numeric(var_i),
    z_score = as.numeric(z),
    p_value = as.numeric(normal_two_sided_p(z))
  )
}

anselin_lm_diagnostics <- function(y, X, W, summary) {
  n <- nrow(X)
  qr_x <- qr(X, LAPACK = TRUE)
  Q <- qr.Q(qr_x)
  y_hat <- as.numeric(Q %*% crossprod(Q, y))
  e <- y - y_hat
  sigma2 <- sum(e * e) / as.numeric(n)
  t_trace <- summary$s1

  wy <- as.numeric(W %*% y)
  we <- as.numeric(W %*% e)
  wy_hat <- as.numeric(W %*% y_hat)
  m_wy_hat <- wy_hat - as.numeric(Q %*% crossprod(Q, wy_hat))

  d_denom <- sum(m_wy_hat * m_wy_hat) / sigma2 + t_trace
  d_y <- sum(e * wy) / sigma2
  d_e <- sum(e * we) / sigma2

  lm_err <- (d_e * d_e) / t_trace
  lm_lag <- (d_y * d_y) / d_denom
  ratio <- t_trace / d_denom
  rlm_err <- ((d_e - ratio * d_y)^2) / (t_trace * (1.0 - ratio))
  rlm_lag <- ((d_y - d_e)^2) / (d_denom - t_trace)
  lm_sarma <- rlm_lag + lm_err

  list(
    lm_error = test_dict("LM_error", lm_err, 1L),
    lm_lag = test_dict("LM_lag", lm_lag, 1L),
    rlm_error = test_dict("RLM_error", rlm_err, 1L),
    rlm_lag = test_dict("RLM_lag", rlm_lag, 1L),
    lm_sarma = test_dict("LM_sarma", lm_sarma, 2L)
  )
}

# ------------------------------------------------------------------------------
# Sparse log-determinant, self-verified sparse LU solver, and exact G traces
# ------------------------------------------------------------------------------

eval_logdet <- function(psi, eye_c, W) {
  mat <- eye_c - psi * W
  det_info <- tryCatch(
    Matrix::determinant(mat, logarithm = TRUE),
    error = function(e) NULL
  )
  if (is.null(det_info)) {
    return(NA_real_)
  }
  val <- as.numeric(det_info$modulus)
  sgn <- as.integer(det_info$sign)
  if (!is.finite(val) || is.na(sgn) || sgn <= 0L) {
    return(NA_real_)
  }
  val
}

inv_perm <- function(p) {
  inv <- integer(length(p))
  inv[p] <- seq_along(p)
  inv
}

make_sparse_solver <- function(A) {
  n <- nrow(A)
  fac <- tryCatch(Matrix::lu(A), error = function(e) NULL)
  if (!is.null(fac) && all(c("L", "U", "p", "q") %in% methods::slotNames(fac))) {
    L <- fac@L
    U <- fac@U
    Lt <- Matrix::t(L)
    Ut <- Matrix::t(U)
    p1 <- as.integer(fac@p) + 1L
    q1 <- as.integer(fac@q) + 1L
    p_inv <- inv_perm(p1)
    q_inv <- inv_perm(q1)

    # Self-verify exact permutation orientation of Matrix::lu() using a full dense
    # distinct test vector (checking BOTH A x = b and A^T x_t = b).
    At <- Matrix::t(A)
    b_test <- sin(seq_len(n) * 1.234567)

    p_cands <- list(p1, p_inv)
    q_cands <- list(q1, q_inv)
    chosen <- NULL
    for (pc in p_cands) {
      for (qc in q_cands) {
        res_t <- tryCatch({
          w_t <- as.matrix(Matrix::solve(L, matrix(b_test[pc], ncol = 1L)))
          y_t <- as.matrix(Matrix::solve(U, w_t))
          x_t <- numeric(n)
          x_t[qc] <- as.numeric(y_t)
          err_fwd <- max(abs(as.numeric(A %*% x_t) - b_test))

          wt_t <- as.matrix(Matrix::solve(Ut, matrix(b_test[qc], ncol = 1L)))
          yt_t <- as.matrix(Matrix::solve(Lt, wt_t))
          xt_t <- numeric(n)
          xt_t[pc] <- as.numeric(yt_t)
          err_tr <- max(abs(as.numeric(At %*% xt_t) - b_test))
          max(err_fwd, err_tr)
        }, error = function(e) Inf)
        if (is.finite(res_t) && res_t <= 1e-8) {
          chosen <- list(p_use = pc, q_use = qc)
          break
        }
      }
      if (!is.null(chosen)) break
    }

    if (!is.null(chosen)) {
      p_use <- chosen$p_use
      q_use <- chosen$q_use
      solve_fn <- function(b) {
        b_mat <- if (is.matrix(b)) b else matrix(as.numeric(b), ncol = 1L)
        w <- Matrix::solve(L, b_mat[p_use, , drop = FALSE])
        y <- as.matrix(Matrix::solve(U, w))
        out <- matrix(0.0, nrow = n, ncol = ncol(b_mat))
        out[q_use, ] <- y
        if (is.matrix(b)) out else as.numeric(out)
      }
      solve_t_fn <- function(b) {
        b_mat <- if (is.matrix(b)) b else matrix(as.numeric(b), ncol = 1L)
        w <- Matrix::solve(Ut, b_mat[q_use, , drop = FALSE])
        y <- as.matrix(Matrix::solve(Lt, w))
        out <- matrix(0.0, nrow = n, ncol = ncol(b_mat))
        out[p_use, ] <- y
        if (is.matrix(b)) out else as.numeric(out)
      }
      return(list(solve = solve_fn, solve_t = solve_t_fn))
    }
  }

  # Guaranteed fallback via Matrix::solve on dgCMatrix.
  At <- Matrix::t(A)
  list(
    solve = function(b) {
      res <- as.matrix(Matrix::solve(A, b))
      if (is.matrix(b)) res else as.numeric(res)
    },
    solve_t = function(b) {
      res <- as.matrix(Matrix::solve(At, b))
      if (is.matrix(b)) res else as.numeric(res)
    }
  )
}

compute_g_traces <- function(W, Wt, eye_c, psi) {
  n <- nrow(W)
  A <- eye_c - psi * W
  solver <- make_sparse_solver(A)

  if (n <= 1000L) {
    a_inv <- solver$solve(diag(n))
    g_mat <- as.matrix(W %*% a_inv)
    tr_g <- sum(diag(g_mat))
    tr_gtg <- sum(g_mat * g_mat)
    tr_g2 <- sum(g_mat * t(g_mat))
    return(list(solver = solver, tr_g = tr_g, tr_g2 = tr_g2, tr_gtg = tr_gtg))
  }

  # Block-wise exact evaluation for n = 3,108 keeping peak memory small.
  block <- 256L
  tr_g <- 0.0
  tr_gtg <- 0.0
  tr_g2 <- 0.0
  for (start in seq.int(1L, n, by = block)) {
    end <- min(n, start + block - 1L)
    b_sz <- end - start + 1L
    rhs_e <- matrix(0.0, nrow = n, ncol = b_sz)
    idx_global <- seq.int(start, end)
    idx_local <- seq_len(b_sz)
    rhs_e[cbind(idx_global, idx_local)] <- 1.0
    z_blk <- solver$solve(rhs_e)
    g_blk <- as.matrix(W %*% z_blk)
    wt_blk <- as.matrix(Wt[, idx_global, drop = FALSE])
    r_blk <- solver$solve_t(wt_blk)
    tr_g <- tr_g + sum(g_blk[cbind(idx_global, idx_local)])
    tr_gtg <- tr_gtg + sum(g_blk * g_blk)
    tr_g2 <- tr_g2 + sum(g_blk * r_blk)
  }
  list(solver = solver, tr_g = tr_g, tr_g2 = tr_g2, tr_gtg = tr_gtg)
}

brent_minimize <- function(fn, a_in, b_in, tol = 1e-11, max_iter = 200L) {
  a <- as.numeric(a_in)
  b <- as.numeric(b_in)
  cgold <- 0.3819660112501051
  zeps <- 1e-16

  x <- a + cgold * (b - a)
  w <- x
  v <- x
  d <- 0.0
  e <- 0.0
  fx <- as.numeric(fn(x))
  fw <- fx
  fv <- fx

  for (iter in seq_len(max_iter)) {
    xm <- 0.5 * (a + b)
    tol1 <- tol * abs(x) + zeps
    tol2 <- 2.0 * tol1
    if (abs(x - xm) <= (tol2 - 0.5 * (b - a))) {
      return(list(minimum = x, objective = fx))
    }
    if (abs(e) > tol1) {
      r <- (x - w) * (fx - fv)
      q <- (x - v) * (fx - fw)
      p <- (x - v) * q - (x - w) * r
      q <- 2.0 * (q - r)
      if (q > 0.0) {
        p <- -p
      } else {
        q <- -q
      }
      etemp <- e
      e <- d
      if (abs(p) >= abs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x)) {
        e <- if (x >= xm) a - x else b - x
        d <- cgold * e
      } else {
        d <- p / q
        u <- x + d
        if ((u - a) < tol2 || (b - u) < tol2) {
          d <- if (xm >= x) tol1 else -tol1
        }
      }
    } else {
      e <- if (x >= xm) a - x else b - x
      d <- cgold * e
    }
    u <- if (abs(d) >= tol1) x + d else x + (if (d >= 0.0) tol1 else -tol1)
    fu <- as.numeric(fn(u))
    if (fu <= fx) {
      if (u >= x) a <- x else b <- x
      v <- w; fv <- fw
      w <- x; fw <- fx
      x <- u; fx <- fu
    } else {
      if (u < x) a <- u else b <- u
      if (fu <= fw || w == x) {
        v <- w; fv <- fw
        w <- u; fw <- fu
      } else if (fu <= fv || v == x || v == w) {
        v <- u; fv <- fu
      }
    }
  }
  list(minimum = x, objective = fx)
}

coarse_bracket_minimize <- function(fn, lo, hi, grid_pts = 25L, tol = 1e-11) {
  xs <- seq(lo, hi, length.out = grid_pts)
  vals <- vapply(xs, fn, numeric(1L))
  best_i <- which.min(vals)
  sub_lo <- xs[max(1L, best_i - 1L)]
  sub_hi <- xs[min(grid_pts, best_i + 1L)]
  opt <- brent_minimize(fn, sub_lo, sub_hi, tol = tol, max_iter = 200L)
  x_min <- as.numeric(opt$minimum)
  f_min <- as.numeric(opt$objective)
  if (vals[best_i] < f_min) {
    x_min <- as.numeric(xs[best_i])
    f_min <- as.numeric(vals[best_i])
  }
  list(x = x_min, f = f_min)
}

nagelkerke_r2 <- function(y, log_lik) {
  n_f <- as.numeric(length(y))
  z <- y - mean(y)
  s2_null <- sum(z * z) / n_f
  ll_null <- -0.5 * n_f * (log(2.0 * pi) + 1.0 + log(s2_null))
  as.numeric(1.0 - exp(-(2.0 / n_f) * (log_lik - ll_null)))
}

corr_sq <- function(y, y_hat) {
  c_val <- stats::cor(y, y_hat)
  as.numeric(c_val * c_val)
}

select_durbin_cols <- function(X) {
  cols <- integer(0L)
  for (j in seq_len(ncol(X))) {
    col <- X[, j]
    lo <- min(col)
    hi <- max(col)
    scale_c <- 1.0 + max(abs(lo), abs(hi))
    if ((hi - lo) > 1e-12 * scale_c) {
      cols <- c(cols, j)
    }
  }
  cols
}

build_coeffs <- function(names_vec, est, cov_mat, offset) {
  lapply(seq_along(names_vec), function(j) {
    se <- sqrt(max(as.numeric(cov_mat[offset + j, offset + j]), 0.0))
    z <- if (se > 0.0) as.numeric(est[j]) / se else 0.0
    p <- as.numeric(normal_two_sided_p(z))
    list(
      name = names_vec[j],
      estimate = as.numeric(est[j]),
      std_error = as.numeric(se),
      z_stat = as.numeric(z),
      p_value = as.numeric(p)
    )
  })
}

# ------------------------------------------------------------------------------
# SAR, SDM, and SEM Maximum Likelihood Estimation
# ------------------------------------------------------------------------------

fit_sar_or_sdm <- function(kind, y, X, W, Wt, x_names, eye_c, lo, hi) {
  n <- nrow(X)
  k_x <- ncol(X)
  n_f <- as.numeric(n)

  durbin_cols <- if (kind == "SDM") select_durbin_cols(X) else integer(0L)
  k_wx <- length(durbin_cols)
  p_reg <- k_x + k_wx

  if (k_wx > 0L) {
    wx_sub <- as.matrix(W %*% X[, durbin_cols, drop = FALSE])
    Z <- cbind(X, wx_sub)
    theta_names <- paste0("W_", x_names[durbin_cols])
  } else {
    Z <- X
    theta_names <- character(0L)
  }

  ols_z <- fit_ols(y, Z, c(x_names, theta_names))
  qr_z <- qr(Z, LAPACK = TRUE)
  wy <- as.numeric(W %*% y)

  beta0 <- as.numeric(qr.coef(qr_z, y))
  e0 <- y - as.numeric(Z %*% beta0)
  beta_l <- as.numeric(qr.coef(qr_z, wy))
  e_l <- wy - as.numeric(Z %*% beta_l)

  e00 <- sum(e0 * e0)
  e0l <- sum(e0 * e_l)
  ell <- sum(e_l * e_l)

  const_term <- 0.5 * n_f * (log(2.0 * pi) + 1.0)
  inv_e00 <- 1.0 / e00
  ld_evals <- 0L

  neg_prof <- function(rho) {
    ld <- eval_logdet(rho, eye_c, W)
    ld_evals <<- ld_evals + 1L
    if (is.na(ld)) return(1e300)
    sse <- e00 - 2.0 * rho * e0l + rho * rho * ell
    if (sse < 1e-8 * e00 || sse <= 0.0) {
      diff_e <- e0 - rho * e_l
      sse <- sum(diff_e * diff_e)
    }
    0.5 * n_f * log(sse * inv_e00) - ld
  }

  opt <- coarse_bracket_minimize(neg_prof, lo, hi, grid_pts = 25L, tol = 1e-11)
  rho_hat <- opt$x

  gamma_hat <- beta0 - rho_hat * beta_l
  z_gamma <- as.numeric(Z %*% gamma_hat)
  resid <- y - rho_hat * wy - z_gamma
  sse <- sum(resid * resid)
  sigma2_ml <- sse / n_f
  sigma2_dof <- sse / as.numeric(n - p_reg)

  ld_final <- eval_logdet(rho_hat, eye_c, W)
  ld_evals <- ld_evals + 1L
  log_lik <- -const_term - 0.5 * n_f * log(sigma2_ml) + ld_final

  gt <- compute_g_traces(W, Wt, eye_c, rho_hat)
  fitted <- gt$solver$solve(z_gamma)
  y_full <- rho_hat * wy + z_gamma
  mu_l <- as.numeric(W %*% fitted)

  inv_s2 <- 1.0 / sigma2_ml
  dim_i <- p_reg + 2L
  info <- matrix(0.0, nrow = dim_i, ncol = dim_i)
  info[seq_len(p_reg), seq_len(p_reg)] <- inv_s2 * crossprod(Z)
  cross_v <- inv_s2 * as.numeric(crossprod(Z, mu_l))
  info[seq_len(p_reg), p_reg + 1L] <- cross_v
  info[p_reg + 1L, seq_len(p_reg)] <- cross_v
  info[p_reg + 1L, p_reg + 1L] <- gt$tr_g2 + gt$tr_gtg + inv_s2 * sum(mu_l * mu_l)
  info[p_reg + 1L, p_reg + 2L] <- inv_s2 * gt$tr_g
  info[p_reg + 2L, p_reg + 1L] <- inv_s2 * gt$tr_g
  info[p_reg + 2L, p_reg + 2L] <- n_f / (2.0 * sigma2_ml * sigma2_ml)
  cov_mat <- solve(info)

  betas <- build_coeffs(x_names, gamma_hat[seq_len(k_x)], cov_mat, 0L)
  thetas <- if (k_wx > 0L) {
    build_coeffs(theta_names, gamma_hat[(k_x + 1L):p_reg], cov_mat, k_x)
  } else {
    list()
  }

  rho_se <- sqrt(as.numeric(cov_mat[p_reg + 1L, p_reg + 1L]))
  rho_z <- rho_hat / rho_se
  rho_p <- as.numeric(normal_two_sided_p(rho_z))

  p_eff <- as.numeric(p_reg + 2L)
  aic <- -2.0 * log_lik + 2.0 * p_eff
  bic <- -2.0 * log_lik + p_eff * log(n_f)

  intercept_col <- NA_integer_
  for (j in seq_len(k_x)) {
    col <- X[, j]
    lo_c <- min(col)
    hi_c <- max(col)
    if ((hi_c - lo_c) <= 1e-12 * (1.0 + max(abs(lo_c), abs(hi_c)))) {
      intercept_col <- j
      break
    }
  }

  res <- list(
    kind = kind,
    n = as.integer(n),
    k_x = as.integer(k_x),
    k_wx = as.integer(k_wx),
    spatial_param_name = "rho",
    spatial_param = as.numeric(rho_hat),
    spatial_param_se = as.numeric(rho_se),
    spatial_param_z = as.numeric(rho_z),
    spatial_param_p = as.numeric(rho_p),
    betas = betas,
    thetas = thetas,
    sigma2_ml = as.numeric(sigma2_ml),
    sigma2_dof = as.numeric(sigma2_dof),
    log_lik = as.numeric(log_lik),
    log_lik_ols = as.numeric(ols_z$log_lik),
    aic = as.numeric(aic),
    bic = as.numeric(bic),
    lr_vs_ols = test_dict("LR_vs_OLS", 2.0 * (log_lik - ols_z$log_lik), 1L),
    wald_spatial = test_dict("Wald_rho", rho_z * rho_z, 1L),
    pseudo_r2_nagelkerke = nagelkerke_r2(y, log_lik),
    pseudo_r2_corr = corr_sq(y, fitted),
    pseudo_r2_full = corr_sq(y, y_full),
    iterations = as.integer(max(0L, ld_evals - 26L)),
    logdet_evals = as.integer(ld_evals)
  )

  list(fit = res, cov = cov_mat, durbin_cols = durbin_cols, intercept_col = intercept_col)
}

fit_sem <- function(y, X, W, Wt, x_names, eye_c, lo, hi) {
  n <- nrow(X)
  k <- ncol(X)
  n_f <- as.numeric(n)

  ols <- fit_ols(y, X, x_names)
  wy <- as.numeric(W %*% y)
  wx <- as.matrix(W %*% X)
  const_term <- 0.5 * n_f * (log(2.0 * pi) + 1.0)
  inv_ols_sse <- 1.0 / ols$sse
  ld_evals <- 0L

  sse_sem <- function(lam) {
    ys <- y - lam * wy
    xs <- X - lam * wx
    qr_s <- qr(xs, LAPACK = TRUE)
    beta <- as.numeric(qr.coef(qr_s, ys))
    e <- ys - as.numeric(xs %*% beta)
    list(sse = sum(e * e), beta = beta, xs = xs, qr_s = qr_s)
  }

  neg_prof <- function(lam) {
    ld <- eval_logdet(lam, eye_c, W)
    ld_evals <<- ld_evals + 1L
    if (is.na(ld)) return(1e300)
    st <- sse_sem(lam)
    0.5 * n_f * log(st$sse * inv_ols_sse) - ld
  }

  opt <- coarse_bracket_minimize(neg_prof, lo, hi, grid_pts = 25L, tol = 1e-11)
  lam_hat <- opt$x

  st <- sse_sem(lam_hat)
  sigma2_ml <- st$sse / n_f
  sigma2_dof <- st$sse / as.numeric(n - k)

  ld_final <- eval_logdet(lam_hat, eye_c, W)
  ld_evals <- ld_evals + 1L
  log_lik <- -const_term - 0.5 * n_f * log(sigma2_ml) + ld_final

  gt <- compute_g_traces(W, Wt, eye_c, lam_hat)
  t_sum <- gt$tr_g2 + gt$tr_gtg
  denom <- t_sum - (2.0 / n_f) * gt$tr_g * gt$tr_g

  xtx_inv <- xtx_inv_from_qr(st$qr_s, k)
  cov_mat <- matrix(0.0, nrow = k + 2L, ncol = k + 2L)
  cov_mat[seq_len(k), seq_len(k)] <- sigma2_ml * xtx_inv
  cov_mat[k + 1L, k + 1L] <- 1.0 / denom
  cov_mat[k + 2L, k + 2L] <- (2.0 * sigma2_ml * sigma2_ml / n_f) * (t_sum / denom)
  c_ls <- -(2.0 * sigma2_ml * gt$tr_g) / (n_f * denom)
  cov_mat[k + 1L, k + 2L] <- c_ls
  cov_mat[k + 2L, k + 1L] <- c_ls

  betas <- build_coeffs(x_names, st$beta, cov_mat, 0L)
  lam_se <- sqrt(as.numeric(cov_mat[k + 1L, k + 1L]))
  lam_z <- lam_hat / lam_se
  lam_p <- as.numeric(normal_two_sided_p(lam_z))

  fitted <- as.numeric(X %*% st$beta)
  p_eff <- as.numeric(k + 2L)
  aic <- -2.0 * log_lik + 2.0 * p_eff
  bic <- -2.0 * log_lik + p_eff * log(n_f)

  list(
    kind = "SEM",
    n = as.integer(n),
    k_x = as.integer(k),
    k_wx = 0L,
    spatial_param_name = "lambda",
    spatial_param = as.numeric(lam_hat),
    spatial_param_se = as.numeric(lam_se),
    spatial_param_z = as.numeric(lam_z),
    spatial_param_p = as.numeric(lam_p),
    betas = betas,
    thetas = list(),
    sigma2_ml = as.numeric(sigma2_ml),
    sigma2_dof = as.numeric(sigma2_dof),
    log_lik = as.numeric(log_lik),
    log_lik_ols = as.numeric(ols$log_lik),
    aic = as.numeric(aic),
    bic = as.numeric(bic),
    lr_vs_ols = test_dict("LR_vs_OLS", 2.0 * (log_lik - ols$log_lik), 1L),
    wald_spatial = test_dict("Wald_lambda", lam_z * lam_z, 1L),
    pseudo_r2_nagelkerke = nagelkerke_r2(y, log_lik),
    pseudo_r2_corr = corr_sq(y, fitted),
    iterations = as.integer(max(0L, ld_evals - 26L)),
    logdet_evals = as.integer(ld_evals)
  )
}

# ------------------------------------------------------------------------------
# LeSage & Pace (2009) direct, indirect, and total impact decomposition
# ------------------------------------------------------------------------------

precompute_power_traces <- function(W, Wt, order = 100L, probes = 200L) {
  n <- nrow(W)
  n_f <- as.numeric(n)
  traces <- numeric(order + 1L)
  traces[1L] <- 1.0 # m = 0
  if (order >= 1L) traces[2L] <- 0.0 # m = 1
  if (order >= 2L) traces[3L] <- sum(W * Wt) / n_f # m = 2 exact
  if (order >= 3L) {
    v0 <- matrix(sample(c(-1.0, 1.0), n * probes, replace = TRUE), nrow = n, ncol = probes)
    cur <- as.matrix(W %*% v0) # m = 1
    cur <- as.matrix(W %*% cur) # m = 2
    denom <- n_f * as.numeric(probes)
    for (m in seq.int(3L, order)) {
      cur <- as.matrix(W %*% cur)
      traces[m + 1L] <- sum(v0 * cur) / denom
    }
  }
  traces
}

compute_impacts <- function(fit, cov_mat, durbin_cols, intercept_col, W, Wt,
                            complex_eigs, lo, hi, draws = 1000L, use_exact = TRUE) {
  n <- nrow(W)
  n_f <- as.numeric(n)
  k_x <- fit$k_x
  k_wx <- fit$k_wx
  p_reg <- k_x + k_wx

  beta_hat <- vapply(fit$betas, function(b) b$estimate, numeric(1L))
  theta_hat <- if (k_wx > 0L) vapply(fit$thetas, function(t_item) t_item$estimate, numeric(1L)) else numeric(0L)
  rho_hat <- fit$spatial_param

  psi_hat <- c(beta_hat, theta_hat, rho_hat)
  sigma_psi <- cov_mat[seq_len(p_reg + 1L), seq_len(p_reg + 1L), drop = FALSE]
  chol_u <- chol(sigma_psi) # upper triangular: t(chol_u) %*% chol_u == sigma_psi

  if (use_exact && !is.null(complex_eigs)) {
    re <- Re(complex_eigs)
    im <- Im(complex_eigs)
    mod2 <- re * re + im * im
    eval_t0_t1 <- function(rhos) {
      b_len <- length(rhos)
      om_ra <- 1.0 - outer(rhos, re)
      rb <- outer(rhos, im)
      den <- om_ra * om_ra + rb * rb
      t0 <- rowSums(om_ra / den) / n_f
      num_t1 <- rep(re, each = b_len) - outer(rhos, mod2)
      t1 <- rowSums(num_t1 / den) / n_f
      list(t0 = t0, t1 = t1)
    }
  } else {
    order <- 100L
    traces <- precompute_power_traces(W, Wt, order = order, probes = 200L)
    exps <- seq.int(0L, order)
    eval_t0_t1 <- function(rhos) {
      powers <- outer(rhos, exps, "^")
      t0 <- as.numeric(powers %*% traces)
      t1 <- as.numeric(powers[, -(order + 1L), drop = FALSE] %*% traces[-1L])
      list(t0 = t0, t1 = t1)
    }
  }

  pt_tr <- eval_t0_t1(rho_hat)
  t0_pt <- pt_tr$t0[1L]
  t1_pt <- pt_tr$t1[1L]
  u_pt <- 1.0 / (1.0 - rho_hat)

  # Stationary multivariate normal draws via rejection sampling.
  draws_mat <- matrix(0.0, nrow = draws, ncol = p_reg + 1L)
  n_acc <- 0L
  rejected <- 0L
  while (n_acc < draws) {
    need <- draws - n_acc
    cand_n <- max(need, as.integer(ceiling(need * 1.1)) + 16L)
    z_m <- matrix(stats::rnorm(cand_n * (p_reg + 1L)), nrow = cand_n, ncol = p_reg + 1L)
    samples <- sweep(z_m %*% chol_u, 2L, psi_hat, "+")
    ok <- (samples[, p_reg + 1L] > lo) & (samples[, p_reg + 1L] < hi)
    n_ok <- sum(ok)
    rejected <- rejected + as.integer(cand_n - n_ok)
    if (n_ok > 0L) {
      take <- min(need, n_ok)
      good <- samples[ok, , drop = FALSE]
      draws_mat[(n_acc + 1L):(n_acc + take), ] <- good[seq_len(take), , drop = FALSE]
      n_acc <- n_acc + take
    }
    if (rejected > max(draws * 2L, 100L)) {
      stop("Exceeded stationarity rejection limit in impacts MC")
    }
  }

  rhos_mc <- draws_mat[, p_reg + 1L]
  mc_tr <- eval_t0_t1(rhos_mc)
  u_mc <- 1.0 / (1.0 - rhos_mc)

  summ_stats <- function(pt, arr) {
    mc_mean <- mean(arr)
    mc_se <- stats::sd(arr)
    z_stat <- if (mc_se > 0.0) pt / mc_se else 0.0
    p_norm <- as.numeric(normal_two_sided_p(z_stat))
    p_emp <- min(1.0, 2.0 * min(mean(arr <= 0.0), mean(arr >= 0.0)))
    qs <- as.numeric(stats::quantile(arr, probs = c(0.025, 0.975), names = FALSE))
    list(
      point = as.numeric(pt),
      mc_mean = as.numeric(mc_mean),
      mc_std_error = as.numeric(mc_se),
      z_stat = as.numeric(z_stat),
      p_value_normal = as.numeric(p_norm),
      p_value_empirical = as.numeric(p_emp),
      ci_lower = as.numeric(qs[1L]),
      ci_upper = as.numeric(qs[2L])
    )
  }

  variables <- list()
  for (col_idx in seq_len(k_x)) {
    if (!is.na(intercept_col) && col_idx == intercept_col) next
    b_pt <- beta_hat[col_idx]
    b_mc <- draws_mat[, col_idx]
    d_pos <- match(col_idx, durbin_cols)
    if (!is.na(d_pos)) {
      th_pt <- theta_hat[d_pos]
      th_mc <- draws_mat[, k_x + d_pos]
    } else {
      th_pt <- 0.0
      th_mc <- 0.0
    }

    dir_pt <- b_pt * t0_pt + th_pt * t1_pt
    tot_pt <- (b_pt + th_pt) * u_pt
    ind_pt <- tot_pt - dir_pt

    dir_mc <- b_mc * mc_tr$t0 + th_mc * mc_tr$t1
    tot_mc <- (b_mc + th_mc) * u_mc
    ind_mc <- tot_mc - dir_mc

    variables[[length(variables) + 1L]] <- list(
      name = fit$betas[[col_idx]]$name,
      col_index = as.integer(col_idx - 1L), # 0-based to match Python & Rust
      direct = summ_stats(dir_pt, dir_mc),
      indirect = summ_stats(ind_pt, ind_mc),
      total = summ_stats(tot_pt, tot_mc)
    )
  }

  list(
    model_kind = fit$kind,
    draws_accepted = as.integer(draws),
    draws_rejected = as.integer(rejected),
    conf_level = 0.95,
    variables = variables
  )
}

# ------------------------------------------------------------------------------
# Dataset loader and full benchmark suite
# ------------------------------------------------------------------------------

load_wide_dataset <- function(csv_path) {
  df <- data.table::fread(csv_path, data.table = FALSE)
  cols <- names(df)
  cols_lower <- tolower(cols)

  if ("lat" %in% cols_lower && "lon" %in% cols_lower) {
    c0_name <- cols[match("lat", cols_lower)]
    c1_name <- cols[match("lon", cols_lower)]
    metric <- "haversine"
  } else if ("coord_x" %in% cols_lower && "coord_y" %in% cols_lower) {
    c0_name <- cols[match("coord_x", cols_lower)]
    c1_name <- cols[match("coord_y", cols_lower)]
    metric <- "euclidean"
  } else {
    stop(sprintf("Could not detect coordinate columns in %s", csv_path))
  }

  id_skip <- c(
    "id", "unit_id", "obs", "obs_id", "index", "fips", "county_fips",
    "tract_fips", "state_fips", "geoid", "name", "county", "county_name",
    "state", "state_abbr", "state_desc", "year", "period", "acs_period"
  )

  y_candidates <- c("y", "target", "dep", "outcome", "dependent", "pov150", "le_birth_yr")
  y_col <- NULL
  for (cand in y_candidates) {
    m <- match(cand, cols_lower)
    if (!is.na(m)) {
      y_col <- cols[m]
      break
    }
  }
  if (is.null(y_col)) {
    stop(sprintf("Could not detect y column in %s", csv_path))
  }

  x_cols <- cols[!(cols %in% c(y_col, c0_name, c1_name)) & !(cols_lower %in% id_skip)]
  y <- as.numeric(df[[y_col]])
  x_raw <- as.matrix(df[, x_cols, drop = FALSE])
  storage.mode(x_raw) <- "double"
  X <- cbind(intercept = rep(1.0, length(y)), x_raw)
  x_names <- c("intercept", x_cols)
  c0 <- as.numeric(df[[c0_name]])
  c1 <- as.numeric(df[[c1_name]])

  list(y = y, X = X, x_names = x_names, y_name = y_col, c0 = c0, c1 = c1, metric = metric)
}

run_suite <- function(ds, k = 6L, permutations = 999L, impacts_draws = 1000L,
                      seed = 42L, include_local_arrays = TRUE,
                      run_full_parity = TRUE, use_exact_impacts = TRUE) {
  set.seed(seed)
  t_total <- proc.time()[["elapsed"]]
  n <- length(ds$y)

  t0 <- proc.time()[["elapsed"]]
  W <- build_knn_weights(ds$c0, ds$c1, k = k, metric = ds$metric)
  Wt <- Matrix::t(W)
  w_source <- sprintf("knn:k=%d:%s", k, ds$metric)
  summary <- weight_invariants(W, w_source)
  weights_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  eye_c <- Matrix::sparseMatrix(i = seq_len(n), j = seq_len(n), x = 1.0, dims = c(n, n))
  spec <- compute_spectral_bounds(W, summary)
  margin <- 1e-5
  lo <- (1.0 / spec$omega_min) + margin
  hi <- (1.0 / spec$omega_max) - margin

  t0 <- proc.time()[["elapsed"]]
  mi <- moran_i(ds$y, W, summary, permutations = permutations)
  moran_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  gc <- geary_c(ds$y, W, summary, permutations = permutations)
  geary_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  lisa <- local_moran(ds$y, W, summary, permutations = permutations, include_arrays = include_local_arrays)
  lisa_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  gi_star <- getis_ord_gi_star(ds$y, W, permutations = permutations, include_arrays = include_local_arrays)
  getis_ord_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  ols <- fit_ols(ds$y, ds$X, ds$x_names)
  ols_moran <- moran_i_ols_residuals(ds$y, ds$X, W, Wt, summary)
  lm_diag <- anselin_lm_diagnostics(ds$y, ds$X, W, summary)
  anselin_lm_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  sar_out <- fit_sar_or_sdm("SAR", ds$y, ds$X, W, Wt, ds$x_names, eye_c, lo, hi)
  sar_mle_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  sem <- fit_sem(ds$y, ds$X, W, Wt, ds$x_names, eye_c, lo, hi)
  sem_mle_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  sdm_out <- fit_sar_or_sdm("SDM", ds$y, ds$X, W, Wt, ds$x_names, eye_c, lo, hi)
  sdm_mle_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  sar <- sar_out$fit
  sdm <- sdm_out$fit
  k_wx <- sdm$k_wx
  theta_est <- vapply(sdm$thetas, function(t_item) t_item$estimate, numeric(1L))
  t_slice <- (sdm$k_x + 1L):(sdm$k_x + k_wx)
  theta_cov <- sdm_out$cov[t_slice, t_slice, drop = FALSE]
  wald_d <- as.numeric(crossprod(theta_est, solve(theta_cov, theta_est)))
  nested <- list(
    lr_sdm_vs_sar = test_dict("LR_SDM_vs_SAR", 2.0 * (sdm$log_lik - sar$log_lik), k_wx),
    lr_common_factor = test_dict("LR_common_factor", 2.0 * (sdm$log_lik - sem$log_lik), k_wx),
    wald_durbin = test_dict("Wald_durbin", wald_d, k_wx)
  )

  t0 <- proc.time()[["elapsed"]]
  imp_sar <- if (run_full_parity) {
    compute_impacts(
      sar, sar_out$cov, sar_out$durbin_cols, sar_out$intercept_col,
      W, Wt, spec$complex_eigs, lo, hi,
      draws = impacts_draws, use_exact = use_exact_impacts
    )
  } else {
    NULL
  }
  imp_sdm <- compute_impacts(
    sdm, sdm_out$cov, sdm_out$durbin_cols, sdm_out$intercept_col,
    W, Wt, spec$complex_eigs, lo, hi,
    draws = impacts_draws, use_exact = use_exact_impacts
  )
  impacts_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  total_ms <- (proc.time()[["elapsed"]] - t_total) * 1000.0

  out <- list(
    n = as.integer(n),
    k_x = as.integer(ncol(ds$X)),
    y_column = ds$y_name,
    weights_summary = summary,
    spectral_bounds = list(
      omega_min = as.numeric(spec$omega_min),
      omega_max = as.numeric(spec$omega_max),
      rho_min = as.numeric(1.0 / spec$omega_min),
      rho_max = as.numeric(1.0 / spec$omega_max),
      is_exact = isTRUE(spec$is_exact)
    ),
    moran_i = mi,
    geary_c = gc,
    lisa = lisa,
    getis_ord_gi_star = gi_star,
    ols = ols,
    ols_residual_moran = ols_moran,
    anselin_lm = lm_diag,
    sar = sar,
    sem = sem,
    sdm = sdm,
    nested_tests = nested,
    impacts_sdm = imp_sdm,
    timings_ms = list(
      weights_ms = as.numeric(weights_ms),
      moran_ms = as.numeric(moran_ms),
      geary_ms = as.numeric(geary_ms),
      lisa_ms = as.numeric(lisa_ms),
      getis_ord_ms = as.numeric(getis_ord_ms),
      anselin_lm_ms = as.numeric(anselin_lm_ms),
      sar_mle_ms = as.numeric(sar_mle_ms),
      sem_mle_ms = as.numeric(sem_mle_ms),
      sdm_mle_ms = as.numeric(sdm_mle_ms),
      impacts_ms = as.numeric(impacts_ms),
      total_ms = as.numeric(total_ms)
    )
  )
  if (!is.null(imp_sar)) {
    out$impacts_sar <- imp_sar
  }
  out
}

# ------------------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------------------

resolve_repo_root <- function() {
  args_all <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args_all, value = TRUE)
  if (length(file_arg) > 0L) {
    raw_path <- gsub("~+~", " ", sub("^--file=", "", file_arg[1L]), fixed = TRUE)
    if (nzchar(raw_path) && raw_path != "-") {
      script_dir <- dirname(normalizePath(raw_path, mustWork = FALSE))
      cand <- normalizePath(file.path(script_dir, ".."), mustWork = FALSE)
      if (file.exists(file.path(cand, "benchmarks", "data", "parity.csv"))) {
        return(cand)
      }
    }
  }
  wd <- normalizePath(getwd(), mustWork = FALSE)
  if (file.exists(file.path(wd, "benchmarks", "data", "parity.csv"))) {
    return(wd)
  }
  parent <- normalizePath(file.path(wd, ".."), mustWork = FALSE)
  if (file.exists(file.path(parent, "benchmarks", "data", "parity.csv"))) {
    return(parent)
  }
  wd
}

main <- function() {
  repo_root <- resolve_repo_root()

  parity_path <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  scale_path <- file.path(repo_root, "benchmarks", "data", "scale.csv")
  out_path <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_path)) {
    stop(sprintf("Missing parity dataset: %s", parity_path))
  }
  if (!file.exists(scale_path)) {
    stop(sprintf("Missing scale dataset: %s", scale_path))
  }

  seed <- 42L
  k_nn <- 6L

  # 1. Parity run on parity.csv (n=400, k=6 Haversine, 999 perms, exact impacts)
  ds_parity <- load_wide_dataset(parity_path)
  t0_p <- proc.time()[["elapsed"]]
  parity_metrics <- run_suite(
    ds_parity,
    k = k_nn,
    permutations = 999L,
    impacts_draws = 1000L,
    seed = seed,
    include_local_arrays = TRUE,
    run_full_parity = TRUE,
    use_exact_impacts = TRUE
  )
  parity_ms <- (proc.time()[["elapsed"]] - t0_p) * 1000.0

  # 2. Scale runs on scale.csv (n=3,108, k=6 Haversine, 9,999 perms, max 3 runs, <60s cap)
  ds_scale <- load_wide_dataset(scale_path)
  scale_runs_ms <- numeric(0L)
  scale_rep <- NULL
  max_scale_runs <- 3L
  total_scale_budget_ms <- 48000.0

  for (r in seq_len(max_scale_runs)) {
    t0_s <- proc.time()[["elapsed"]]
    res_s <- run_suite(
      ds_scale,
      k = k_nn,
      permutations = 9999L,
      impacts_draws = 1000L,
      seed = seed,
      include_local_arrays = FALSE,
      run_full_parity = FALSE,
      use_exact_impacts = FALSE
    )
    elapsed_s_ms <- (proc.time()[["elapsed"]] - t0_s) * 1000.0
    scale_runs_ms <- c(scale_runs_ms, elapsed_s_ms)
    if (is.null(scale_rep)) {
      scale_rep <- res_s
    }
    if (elapsed_s_ms > 15000.0) {
      break
    }
    if ((sum(scale_runs_ms) + elapsed_s_ms) > total_scale_budget_ms) {
      break
    }
  }
  scale_ms_median <- as.numeric(stats::median(scale_runs_ms))

  results <- list(
    engine = "R",
    r_version = R.version.string,
    seed = seed,
    parity_metrics = parity_metrics,
    parity_ms = as.numeric(parity_ms),
    scale_ms_median = scale_ms_median,
    scale_runs_ms = I(as.numeric(scale_runs_ms)),
    scale_n = as.integer(length(ds_scale$y)),
    scale_key_estimates = list(
      moran_i = scale_rep$moran_i$statistic,
      geary_c = scale_rep$geary_c$statistic,
      sar_rho = scale_rep$sar$spatial_param,
      sar_rho_se = scale_rep$sar$spatial_param_se,
      sar_log_lik = scale_rep$sar$log_lik,
      sar_sigma2_ml = scale_rep$sar$sigma2_ml,
      sem_lambda = scale_rep$sem$spatial_param,
      sem_lambda_se = scale_rep$sem$spatial_param_se,
      sem_log_lik = scale_rep$sem$log_lik,
      sdm_rho = scale_rep$sdm$spatial_param,
      sdm_rho_se = scale_rep$sdm$spatial_param_se,
      sdm_log_lik = scale_rep$sdm$log_lik
    )
  )

  json_text <- to_json(results)
  writeLines(json_text, con = out_path, useBytes = TRUE)

  cat(sprintf(
    "Wrote %s\nR version: %s\nParity (n=%d): %.1f ms | Moran I=%.10f | Geary C=%.10f | SAR rho=%.8f | SEM lam=%.8f | SDM rho=%.8f\nScale (n=%d, %d run(s)): median=%.1f ms (runs: %s)\n",
    out_path,
    R.version.string,
    parity_metrics$n,
    parity_ms,
    parity_metrics$moran_i$statistic,
    parity_metrics$geary_c$statistic,
    parity_metrics$sar$spatial_param,
    parity_metrics$sem$spatial_param,
    parity_metrics$sdm$spatial_param,
    length(ds_scale$y),
    length(scale_runs_ms),
    scale_ms_median,
    paste(sprintf("%.1f", scale_runs_ms), collapse = ", ")
  ))
}

main()
