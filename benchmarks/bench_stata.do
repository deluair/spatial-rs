* Independent StataNow 19.5 SE reference oracle & benchmark for spatial-rs (Stage 5b).
*
* Uses ONLY standard built-in Stata commands (`import delimited`, `regress`, `spset`,
* `spmatrix`, `spregress`, `estat impact`, `timer`, `file`) + compiled Mata (zero SSC).
*
* Implements the exact specification in docs/MATH_SPEC.md and benchmarks/bench_python.py:
*   1. Row-normalized spatial weights (k-NN Haversine/Euclidean with deterministic (d, j)
*      tie-breaking, and 20x20 Queen lattice contiguity) + Cliff-Ord S0, S1, S2 invariants
*   2. Spectral bounds: exact symmetric eigenvalues (Queen), complex eigenvalues (n<=600),
*      and safe [-1, 1] enclosure (n>600)
*   3. Global Moran's I and Geary's C (analytical N/R moments + batched permutations)
*   4. Local Moran's I_i (LISA, population m2, conditional moments & permutations)
*   5. Local Getis-Ord G_i* (Ord & Getis 1995, binary self-include, conditional perms)
*   6. OLS (Householder QR, HC1 SEs), Cliff-Ord residual Moran's I, Anselin (1988) LM tests
*   7. SAR, SEM, SDM MLE via exact LU (n=400), exact symmetric eigenvalues (Queen), and
*      Pace-Barry (1997) cubic spline + exact RCM banded-LU Brent polish (n=3,108),
*      with exact Expected Fisher Information covariances and nested LR/Wald tests
*   8. LeSage & Pace (2009) Monte Carlo direct/indirect/total impact decomposition
*   9. Built-in Stata `regress` and `spregress, ml` + `estat impact` parity cross-checks
*
* Writes clean valid JSON to benchmarks/stata_results.json via Stata `file open` / `file write`.

clear all
set more off
set seed 42
timer clear

// ---------------------------------------------------------------------------
// Compiled Mata Reference Engine
// ---------------------------------------------------------------------------
mata:
mata clear
mata set matastrict on

struct WeightsObj {
    real scalar n
    real scalar nnz
    real scalar k_nn
    real scalar s0
    real scalar s1
    real scalar s2
    real scalar min_deg
    real scalar max_deg
    real scalar mean_deg
    real scalar islands
    real scalar is_sym
    real scalar is_row_std
    real scalar is_uniform_knn
    string scalar source
    real matrix W
    real matrix nbr
    real colvector degs
    real colvector edge_i
    real colvector edge_j
    real colvector edge_w
    real colvector rcm_perm
    real scalar rcm_bw
    real matrix Wp
    real matrix nbr_p
}

struct SplineObj {
    real colvector knots
    real colvector a
    real colvector b
    real colvector c
    real colvector d
}

struct SpectralObj {
    real scalar omega_min
    real scalar omega_max
    real scalar rho_min
    real scalar rho_max
    real scalar is_exact
    real colvector real_eigs
    complex colvector complex_eigs
}

struct PermSummary {
    real scalar permutations
    real scalar mean
    real scalar std_dev
    real scalar z_score
    real scalar p_one
    real scalar p_two
    real scalar count_ge
    real scalar count_le
}

struct GlobalStatRes {
    real scalar statistic
    real scalar expected
    real scalar var_n
    real scalar var_r
    real scalar z_n
    real scalar z_r
    real scalar p_n
    real scalar p_r
    real scalar b2
    struct PermSummary scalar perm
}

struct LisaRes {
    real scalar global_i_check
    real scalar hh
    real scalar ll
    real scalar hl
    real scalar lh
    real scalar ns
    real colvector local_i
    real colvector spatial_lag
    real colvector expected
    real colvector variance
    real colvector z_score
    real colvector p_anal
    real colvector p_perm_two
}

struct GetisOrdRes {
    real scalar star
    real scalar hotspots
    real scalar coldspots
    real scalar min_z
    real scalar max_z
    real colvector statistics
    real colvector p_anal
    real colvector p_perm_two
    real colvector is_sig
}

struct OlsRes {
    real matrix coef_mat
    real scalar sse
    real scalar sigma2_ml
    real scalar sigma2_dof
    real scalar log_lik
    real scalar r2
    real scalar adj_r2
    real scalar aic
    real scalar bic
}

struct ResidMoranRes {
    real scalar statistic
    real scalar expected
    real scalar variance
    real scalar z_score
    real scalar p_value
}

struct LmRes {
    real rowvector stat
    real rowvector df
    real rowvector pval
}

struct SpatialMleRes {
    string scalar kind
    real scalar n
    real scalar k_x
    real scalar k_wx
    string scalar param_name
    real scalar param
    real scalar param_se
    real scalar param_z
    real scalar param_p
    real matrix betas
    real matrix thetas
    real scalar sigma2_ml
    real scalar sigma2_dof
    real scalar log_lik
    real scalar log_lik_ols
    real scalar aic
    real scalar bic
    real scalar lr_stat
    real scalar lr_p
    real scalar wald_stat
    real scalar wald_p
    real scalar r2_nag
    real scalar r2_corr
    real scalar r2_full
    real scalar iterations
    real scalar logdet_evals
    real matrix cov
    real colvector durbin_cols
    real scalar intercept_col
}

struct NestedRes {
    real scalar lr_sdm_sar_stat
    real scalar lr_sdm_sar_p
    real scalar lr_cf_stat
    real scalar lr_cf_p
    real scalar wald_d_stat
    real scalar wald_d_p
    real scalar df
}

struct ImpactsRes {
    string scalar kind
    real scalar draws_accepted
    real scalar draws_rejected
    real scalar conf_level
    string colvector names
    real colvector col_idx
    real matrix direct
    real matrix indirect
    real matrix total
}

struct SuiteRes {
    real scalar n
    real scalar k_x
    string scalar y_name
    string colvector x_names
    struct WeightsObj scalar w
    struct SpectralObj scalar spec
    struct GlobalStatRes scalar mi
    struct GlobalStatRes scalar gc
    struct LisaRes scalar lisa
    struct GetisOrdRes scalar gi
    struct OlsRes scalar ols
    struct ResidMoranRes scalar res_moran
    struct LmRes scalar lm
    struct SpatialMleRes scalar sar
    struct SpatialMleRes scalar sem
    struct SpatialMleRes scalar sdm
    struct NestedRes scalar nested
    struct ImpactsRes scalar imp_sar
    struct ImpactsRes scalar imp_sdm
    real scalar has_imp_sar
    real colvector timings_ms
}

// --- JSON formatting helpers ---

string scalar jnum(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    return(strtrim(strofreal(x, "%24.16e")))
}

string scalar jint(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%24.0f")))
}

string scalar jbool(real scalar x)
{
    return(x != 0 ? "true" : "false")
}

string scalar jstr(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

string scalar jnum_vec_inline(real rowvector v)
{
    string scalar out
    real scalar i, n
    n = cols(v)
    out = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) {
            out = out + ", "
        }
        out = out + jnum(v[i])
    }
    return(out + "]")
}

void sp_prep_vec(string scalar mname, real scalar is_bool)
{
    real colvector v
    real scalar n, csize, nchunks, c, s_idx, e_idx, i
    string scalar chunk
    pointer(real colvector) scalar p
    p = findexternal(mname)
    v = *p
    n = rows(v)
    csize = 20
    nchunks = ceil(n / csize)
    st_numscalar("_sp_v_chunks", nchunks)
    for (c = 1; c <= nchunks; c++) {
        s_idx = (c - 1) * csize + 1
        e_idx = min((n, c * csize))
        chunk = ""
        for (i = s_idx; i <= e_idx; i++) {
            if (i > 1) {
                chunk = chunk + ", "
            }
            if (is_bool) {
                chunk = chunk + jbool(v[i])
            }
            else {
                chunk = chunk + jnum(v[i])
            }
        }
        st_global("_sp_vc_" + strofreal(c), chunk)
    }
}

// --- Quantile (Hyndman & Fan Type-7, matching numpy.quantile) ---

real scalar quantile_type7(real colvector x, real scalar q)
{
    real colvector xs
    real scalar n, pos, lo, hi, frac
    n = rows(x)
    if (n == 0) {
        return(.)
    }
    if (n == 1) {
        return(x[1])
    }
    xs = sort(x, 1)
    pos = 1.0 + q * (n - 1.0)
    lo = floor(pos)
    hi = ceil(pos)
    frac = pos - lo
    return((1.0 - frac) * xs[lo] + frac * xs[hi])
}

real scalar median_row(real rowvector v)
{
    if (cols(v) == 0) {
        return(.)
    }
    return(quantile_type7(v', 0.5))
}

// --- Weights Construction & RCM Ordering ---

void finalize_weights(struct WeightsObj scalar w, real scalar build_rcm)
{
    real scalar n, i, r_len, pos, min_i, qh, u, pidx, s, d1, max_bw
    real colvector rsum, csum, adj_deg, visited, perm, q, unv, nb, cols_i
    real matrix W_sym, adj

    n = rows(w.W)
    w.n = n
    rsum = rowsum(w.W)
    csum = colsum(w.W)'
    w.s0 = quadsum(rsum)
    W_sym = w.W + w.W'
    w.s1 = 0.5 * quadsum(W_sym :* W_sym)
    w.s2 = quadsum((rsum :+ csum):^2)

    w.degs = rowsum(w.W :!= 0)
    w.nnz = sum(w.degs)
    w.min_deg = min(w.degs)
    w.max_deg = max(w.degs)
    w.mean_deg = w.nnz / n
    w.islands = sum(w.degs :== 0)
    w.is_sym = (max(abs(w.W - w.W')) <= 1e-12)
    w.is_row_std = (sum(abs(select(rsum, w.degs :> 0) :- 1.0) :> 1e-12) == 0)

    w.edge_i = J(w.nnz, 1, 0)
    w.edge_j = J(w.nnz, 1, 0)
    w.edge_w = J(w.nnz, 1, 0)
    pos = 1
    for (i = 1; i <= n; i++) {
        cols_i = selectindex(w.W[i, .]')
        r_len = rows(cols_i)
        if (r_len > 0) {
            w.edge_i[pos::(pos + r_len - 1)] = J(r_len, 1, i)
            w.edge_j[pos::(pos + r_len - 1)] = cols_i
            w.edge_w[pos::(pos + r_len - 1)] = w.W[i, cols_i]'
            pos = pos + r_len
        }
    }

    if (build_rcm) {
        adj = (w.W :!= 0) :| (w.W' :!= 0)
        adj_deg = rowsum(adj)
        visited = J(n, 1, 0)
        perm = J(n, 1, 0)
        pidx = 0
        for (s = 1; s <= n; s++) {
            if (visited[s]) {
                continue
            }
            unv = selectindex(visited :== 0)
            min_i = unv[order(adj_deg[unv], 1)[1]]
            q = min_i
            visited[min_i] = 1
            qh = 1
            while (qh <= rows(q)) {
                u = q[qh]
                qh = qh + 1
                pidx = pidx + 1
                perm[pidx] = u
                nb = selectindex(adj[u, .]')
                if (rows(nb) > 0) {
                    nb = select(nb, visited[nb] :== 0)
                    if (rows(nb) > 0) {
                        nb = nb[order(adj_deg[nb], 1)]
                        visited[nb] = J(rows(nb), 1, 1)
                        q = q \ nb
                    }
                }
            }
        }
        w.rcm_perm = perm[n::1]
        w.Wp = w.W[w.rcm_perm, w.rcm_perm]
        max_bw = 0
        if (w.is_uniform_knn) {
            w.nbr_p = J(n, w.k_nn, 0)
        }
        for (i = 1; i <= n; i++) {
            cols_i = selectindex(w.Wp[i, .]')
            if (w.is_uniform_knn) {
                w.nbr_p[i, .] = cols_i'
            }
            if (rows(cols_i) > 0) {
                d1 = max(abs(cols_i :- i))
                if (d1 > max_bw) {
                    max_bw = d1
                }
            }
        }
        w.rcm_bw = max_bw
    }
}

struct WeightsObj scalar build_knn_weights(
    real colvector c0,
    real colvector c1,
    real scalar k,
    string scalar metric,
    real scalar build_rcm
)
{
    struct WeightsObj scalar w
    real scalar n, i, R_e, d2r
    real colvector latr, lonr, dlat, dlon, a, d, idx, ids
    real rowvector wrow

    n = rows(c0)
    w.W = J(n, n, 0)
    w.nbr = J(n, k, 0)
    w.k_nn = k
    w.is_uniform_knn = 1
    w.source = "knn:k=" + strofreal(k) + ":" + metric
    wrow = J(1, k, 1.0 / k)
    ids = (1::n)

    if (metric == "haversine") {
        R_e = 6371.0088
        d2r = pi() / 180.0
        latr = c0 * d2r
        lonr = c1 * d2r
        for (i = 1; i <= n; i++) {
            dlat = 0.5 * (latr :- latr[i])
            dlon = 0.5 * (lonr :- lonr[i])
            a = sin(dlat):^2 :+ cos(latr[i]) :* cos(latr) :* sin(dlon):^2
            d = 2.0 * R_e * asin(rowmin((J(n, 1, 1.0), sqrt(a))))
            d[i] = .
            idx = sort(order((d, ids), (1, 2))[1::k], 1)
            w.nbr[i, .] = idx'
            w.W[i, idx] = wrow
        }
    }
    else {
        for (i = 1; i <= n; i++) {
            d = sqrt((c0 :- c0[i]):^2 :+ (c1 :- c1[i]):^2)
            d[i] = .
            idx = sort(order((d, ids), (1, 2))[1::k], 1)
            w.nbr[i, .] = idx'
            w.W[i, idx] = wrow
        }
    }
    finalize_weights(w, build_rcm)
    return(w)
}

struct WeightsObj scalar build_grid_weights(real scalar nr, real scalar nc, string scalar contiguity)
{
    struct WeightsObj scalar w
    real scalar n, i, r, c, dr, dc, rr, cc, j, deg
    real matrix off

    n = nr * nc
    w.W = J(n, n, 0)
    w.nbr = J(0, 0, 0)
    w.k_nn = 0
    w.is_uniform_knn = 0
    w.source = "grid:" + strofreal(nr) + "x" + strofreal(nc) + ":" + contiguity

    if (contiguity == "queen") {
        off = (-1, 0 \ 1, 0 \ 0, -1 \ 0, 1 \ -1, -1 \ -1, 1 \ 1, -1 \ 1, 1)
    }
    else {
        off = (-1, 0 \ 1, 0 \ 0, -1 \ 0, 1)
    }

    for (i = 1; i <= n; i++) {
        r = floor((i - 1) / nc)
        c = mod(i - 1, nc)
        deg = 0
        for (dr = 1; dr <= rows(off); dr++) {
            rr = r + off[dr, 1]
            cc = c + off[dr, 2]
            if (rr >= 0 & rr < nr & cc >= 0 & cc < nc) {
                j = rr * nc + cc + 1
                w.W[i, j] = 1.0
                deg = deg + 1
            }
        }
        if (deg > 0) {
            w.W[i, .] = w.W[i, .] / deg
        }
    }
    finalize_weights(w, 0)
    return(w)
}

struct SpectralObj scalar compute_spectral_bounds(struct WeightsObj scalar w, real scalar is_grid)
{
    struct SpectralObj scalar s
    real scalar n
    real colvector inv_sqrt_d, real_vals
    real matrix W_bin, W_sym
    complex rowvector ev

    n = w.n
    s.real_eigs = J(0, 1, 0)
    s.complex_eigs = J(0, 1, 0i)

    if (is_grid & w.islands == 0 & n <= 1200) {
        W_bin = (w.W :!= 0)
        inv_sqrt_d = 1.0 :/ sqrt(w.degs)
        W_sym = (inv_sqrt_d :* W_bin) :* inv_sqrt_d'
        W_sym = 0.5 * (W_sym + W_sym')
        s.real_eigs = sort(symeigenvalues(W_sym)', 1)
        s.omega_min = s.real_eigs[1]
        s.omega_max = s.real_eigs[rows(s.real_eigs)]
        s.rho_min = 1.0 / s.omega_min
        s.rho_max = 1.0 / s.omega_max
        s.is_exact = 1
        return(s)
    }

    if (n <= 600) {
        ev = eigenvalues(w.W)
        s.complex_eigs = transposeonly(ev)
        real_vals = select(Re(s.complex_eigs), abs(Im(s.complex_eigs)) :<= 1e-10)
        s.omega_min = rows(real_vals) > 0 ? min(real_vals) : -1.0
        s.omega_max = (w.is_row_std & w.islands == 0) ? 1.0 : max(real_vals)
        s.rho_min = 1.0 / s.omega_min
        s.rho_max = 1.0 / s.omega_max
        s.is_exact = 1
        return(s)
    }

    s.omega_min = -1.0
    s.omega_max = (w.is_row_std & w.islands == 0) ? 1.0 : 1.0
    s.rho_min = 1.0 / s.omega_min
    s.rho_max = 1.0 / s.omega_max
    s.is_exact = 0
    return(s)
}

// --- Permutations & Autocorrelation ---

struct PermSummary scalar make_perm_summary(real scalar obs, real colvector sims)
{
    struct PermSummary scalar ps
    real scalar m, mean_v, std_v, c_ge, c_le, p_one
    m = rows(sims)
    mean_v = mean(sims)
    std_v = sqrt(quadvariance(sims))
    c_ge = sum(sims :>= obs)
    c_le = sum(sims :<= obs)
    p_one = (min((c_ge, c_le)) + 1.0) / (m + 1.0)
    ps.permutations = m
    ps.mean = mean_v
    ps.std_dev = std_v
    ps.z_score = std_v > 0.0 ? (obs - mean_v) / std_v : 0.0
    ps.p_one = p_one
    ps.p_two = min((1.0, 2.0 * p_one))
    ps.count_ge = c_ge
    ps.count_le = c_le
    return(ps)
}

real matrix spmm_w(struct WeightsObj scalar w, real matrix Z)
{
    real matrix out
    real scalar j
    if (w.is_uniform_knn) {
        out = J(w.n, cols(Z), 0)
        for (j = 1; j <= w.k_nn; j++) {
            out = out + Z[w.nbr[., j], .]
        }
        return(out * (1.0 / w.k_nn))
    }
    return(w.W * Z)
}

struct GlobalStatRes scalar compute_moran_i(
    real colvector y,
    struct WeightsObj scalar w,
    real scalar permutations
)
{
    struct GlobalStatRes scalar res
    real scalar n, sum_z2, m2, m4, b2, s0, s1, s2, s0_sq, factor, e_i2_n, num_r, den_r
    real scalar batch, n_batches, b, bs, be, bsz, m
    real colvector z, wz, sims
    real matrix Zperm, WZ

    n = rows(y)
    z = y :- mean(y)
    sum_z2 = quadcross(z, z)
    m2 = sum_z2 / n
    m4 = quadsum((z :* z):^2) / n
    b2 = m4 / (m2 * m2)
    s0 = w.s0; s1 = w.s1; s2 = w.s2
    s0_sq = s0 * s0

    wz = spmm_w(w, z)
    factor = n / (s0 * sum_z2)
    res.statistic = factor * quadcross(z, wz)
    res.expected = -1.0 / (n - 1.0)

    e_i2_n = (n * n * s1 - n * s2 + 3.0 * s0_sq) / ((n * n - 1.0) * s0_sq)
    res.var_n = e_i2_n - res.expected * res.expected

    num_r = n * ((n * n - 3.0 * n + 3.0) * s1 - n * s2 + 3.0 * s0_sq) -
            b2 * ((n * n - n) * s1 - 2.0 * n * s2 + 6.0 * s0_sq)
    den_r = (n - 1.0) * (n - 2.0) * (n - 3.0) * s0_sq
    res.var_r = num_r / den_r - res.expected * res.expected

    res.z_n = (res.statistic - res.expected) / sqrt(res.var_n)
    res.z_r = (res.statistic - res.expected) / sqrt(res.var_r)
    res.p_n = 2.0 * normal(-abs(res.z_n))
    res.p_r = 2.0 * normal(-abs(res.z_r))
    res.b2 = b2

    if (permutations > 0) {
        sims = J(permutations, 1, 0)
        batch = 500
        n_batches = ceil(permutations / batch)
        for (b = 1; b <= n_batches; b++) {
            bs = (b - 1) * batch + 1
            be = min((permutations, b * batch))
            bsz = be - bs + 1
            Zperm = J(n, bsz, 0)
            for (m = 1; m <= bsz; m++) {
                Zperm[., m] = jumble(z)
            }
            WZ = spmm_w(w, Zperm)
            sims[bs::be] = factor * colsum(Zperm :* WZ)'
        }
        res.perm = make_perm_summary(res.statistic, sims)
    }
    return(res)
}

struct GlobalStatRes scalar compute_geary_c(
    real colvector y,
    struct WeightsObj scalar w,
    real scalar permutations
)
{
    struct GlobalStatRes scalar res
    real scalar n, sum_z2, m2, m4, b2, s0, s1, s2, s0_sq, factor, term1, term2, term3
    real scalar batch, n_batches, b, bs, be, bsz, m
    real colvector z, diff, rc_sum, sims, diag_part, cross_part
    real matrix Zperm, WZ

    n = rows(y)
    z = y :- mean(y)
    sum_z2 = quadcross(z, z)
    m2 = sum_z2 / n
    m4 = quadsum((z :* z):^2) / n
    b2 = m4 / (m2 * m2)
    s0 = w.s0; s1 = w.s1; s2 = w.s2
    s0_sq = s0 * s0

    diff = z[w.edge_i] - z[w.edge_j]
    factor = (n - 1.0) / (2.0 * s0 * sum_z2)
    res.statistic = factor * quadsum(w.edge_w :* diff :* diff)
    res.expected = 1.0

    res.var_n = ((2.0 * s1 + s2) * (n - 1.0) - 4.0 * s0_sq) / (2.0 * (n + 1.0) * s0_sq)
    term1 = (n - 1.0) * s1 * (n * n - 3.0 * n + 3.0 - (n - 1.0) * b2)
    term2 = 0.25 * (n - 1.0) * s2 * (n * n + 3.0 * n - 6.0 - (n * n - n + 2.0) * b2)
    term3 = s0_sq * (n * n - 3.0 - (n - 1.0) * (n - 1.0) * b2)
    res.var_r = (term1 - term2 + term3) / (n * (n - 2.0) * (n - 3.0) * s0_sq)

    res.z_n = (res.statistic - res.expected) / sqrt(res.var_n)
    res.z_r = (res.statistic - res.expected) / sqrt(res.var_r)
    res.p_n = 2.0 * normal(-abs(res.z_n))
    res.p_r = 2.0 * normal(-abs(res.z_r))
    res.b2 = b2

    if (permutations > 0) {
        rc_sum = rowsum(w.W) + colsum(w.W)'
        sims = J(permutations, 1, 0)
        batch = 500
        n_batches = ceil(permutations / batch)
        for (b = 1; b <= n_batches; b++) {
            bs = (b - 1) * batch + 1
            be = min((permutations, b * batch))
            bsz = be - bs + 1
            Zperm = J(n, bsz, 0)
            for (m = 1; m <= bsz; m++) {
                Zperm[., m] = jumble(z)
            }
            WZ = spmm_w(w, Zperm)
            diag_part = colsum(rc_sum :* (Zperm :* Zperm))'
            cross_part = 2.0 * colsum(Zperm :* WZ)'
            sims[bs::be] = factor * (diag_part - cross_part)
        }
        res.perm = make_perm_summary(res.statistic, sims)
    }
    return(res)
}

real matrix sample_wo_replacement_batch(real scalar n_pool, real scalar k_i, real scalar m_perms)
{
    real matrix raw
    real scalar m, j, has_dup
    real rowvector s, r

    raw = ceil(runiform(m_perms, k_i) :* n_pool)
    if (k_i <= 1) {
        return(raw)
    }
    for (m = 1; m <= m_perms; m++) {
        s = sort(raw[m, .]', 1)'
        has_dup = 0
        for (j = 2; j <= k_i; j++) {
            if (s[j] == s[j - 1]) {
                has_dup = 1
                break
            }
        }
        while (has_dup) {
            r = ceil(runiform(1, k_i) :* n_pool)
            raw[m, .] = r
            s = sort(r', 1)'
            has_dup = 0
            for (j = 2; j <= k_i; j++) {
                if (s[j] == s[j - 1]) {
                    has_dup = 1
                    break
                }
            }
        }
    }
    return(raw)
}

struct LisaRes scalar compute_lisa(
    real colvector y,
    struct WeightsObj scalar w,
    real scalar permutations
)
{
    struct LisaRes scalar res
    real scalar n, sum_z2, m2, g, pos, u, k_i, c_ge, c_le, p_one, j, zu, obs_l, obs_s
    real colvector z, lag, local_i, wi_sum, wi2_sum, zi2, s_minus_i_2, udegs, unit_ids
    real colvector raw_p, sig, sums, w_u, sim_lag, rj
    real matrix raw, zmat

    n = w.n
    z = y :- mean(y)
    sum_z2 = quadcross(z, z)
    m2 = sum_z2 / n
    lag = spmm_w(w, z)
    local_i = (z / m2) :* lag

    wi_sum = rowsum(w.W)
    wi2_sum = rowsum(w.W :* w.W)
    zi2 = z :* z
    s_minus_i_2 = sum_z2 :- zi2

    res.local_i = local_i
    res.spatial_lag = lag
    res.expected = -(wi_sum :* zi2) :/ ((n - 1.0) * m2)
    res.variance = (zi2 / (m2 * m2)) :* (((n - 1.0) * s_minus_i_2 :- zi2) / ((n - 1.0) * (n - 1.0) * (n - 2.0))) :* ((n - 1.0) * wi2_sum :- wi_sum :* wi_sum)
    res.variance = rowmax((res.variance, J(n, 1, 0)))
    res.z_score = J(n, 1, 0)
    res.p_anal = J(n, 1, 1.0)
    for (u = 1; u <= n; u++) {
        if (res.variance[u] > 0.0) {
            res.z_score[u] = (local_i[u] - res.expected[u]) / sqrt(res.variance[u])
            res.p_anal[u] = 2.0 * normal(-abs(res.z_score[u]))
        }
    }
    res.global_i_check = quadsum(local_i) / w.s0

    if (permutations > 0) {
        res.p_perm_two = J(n, 1, 1.0)
        udegs = uniqrows(w.degs)
        for (g = 1; g <= rows(udegs); g++) {
            k_i = udegs[g]
            if (k_i == 0) {
                continue
            }
            unit_ids = selectindex(w.degs :== k_i)
            raw = sample_wo_replacement_batch(n - 1, k_i, permutations)
            for (pos = 1; pos <= rows(unit_ids); pos++) {
                u = unit_ids[pos]
                zu = z[u]
                if (zu == 0.0) {
                    res.p_perm_two[u] = 1.0
                    continue
                }
                if (w.is_uniform_knn) {
                    sums = J(permutations, 1, 0)
                    for (j = 1; j <= k_i; j++) {
                        rj = raw[., j]
                        sums = sums + z[rj :+ (rj :>= u)]
                    }
                    obs_s = lag[u] * k_i
                    if (zu > 0.0) {
                        c_ge = sum(sums :>= obs_s)
                        c_le = sum(sums :<= obs_s)
                    }
                    else {
                        c_ge = sum(sums :<= obs_s)
                        c_le = sum(sums :>= obs_s)
                    }
                }
                else {
                    w_u = select(w.W[u, .], w.W[u, .] :!= 0)'
                    zmat = J(permutations, k_i, 0)
                    for (j = 1; j <= k_i; j++) {
                        rj = raw[., j]
                        zmat[., j] = z[rj :+ (rj :>= u)]
                    }
                    sim_lag = zmat * w_u
                    obs_l = lag[u]
                    if (zu > 0.0) {
                        c_ge = sum(sim_lag :>= obs_l)
                        c_le = sum(sim_lag :<= obs_l)
                    }
                    else {
                        c_ge = sum(sim_lag :<= obs_l)
                        c_le = sum(sim_lag :>= obs_l)
                    }
                }
                p_one = (min((c_ge, c_le)) + 1.0) / (permutations + 1.0)
                res.p_perm_two[u] = min((1.0, 2.0 * p_one))
            }
        }
        raw_p = res.p_perm_two
    }
    else {
        res.p_perm_two = J(0, 1, 0)
        raw_p = res.p_anal
    }

    sig = (w.degs :> 0) :& (raw_p :<= 0.05)
    res.hh = sum(sig :& (z :> 0.0) :& (lag :> 0.0))
    res.ll = sum(sig :& (z :< 0.0) :& (lag :< 0.0))
    res.hl = sum(sig :& (z :> 0.0) :& (lag :< 0.0))
    res.lh = sum(sig :& (z :< 0.0) :& (lag :> 0.0))
    res.ns = sum((!sig) :| (z :== 0.0) :| (lag :== 0.0))
    return(res)
}

struct GetisOrdRes scalar compute_getis_ord_gi_star(
    real colvector y,
    struct WeightsObj scalar w,
    real scalar permutations
)
{
    struct GetisOrdRes scalar res
    real scalar n, s_pop, g, k_i, pos, u, j, obs_nbr_sum, c_ge, c_le, p_one
    real colvector z, w_sum, s1_i, rad, valid, wz_bin, num, denom, gi_star, p_anal, udegs, unit_ids, sums, rj, raw_p
    real matrix W_bin, raw

    n = w.n
    z = y :- mean(y)
    s_pop = sqrt(quadcross(z, z) / n)
    w_sum = w.degs :+ 1.0
    s1_i = w_sum
    rad = (n * s1_i :- w_sum :* w_sum) :/ (n - 1.0)
    valid = rad :> 0.0

    if (w.is_uniform_knn) {
        wz_bin = J(n, 1, 0)
        for (j = 1; j <= w.k_nn; j++) {
            wz_bin = wz_bin + z[w.nbr[., j]]
        }
    }
    else {
        W_bin = (w.W :!= 0)
        wz_bin = W_bin * z
    }
    num = z :+ wz_bin
    denom = s_pop :* sqrt(rowmax((rad, J(n, 1, 0))))
    gi_star = J(n, 1, 0)
    p_anal = J(n, 1, 1.0)
    for (u = 1; u <= n; u++) {
        if (valid[u]) {
            gi_star[u] = num[u] / denom[u]
            p_anal[u] = 2.0 * normal(-abs(gi_star[u]))
        }
    }

    if (permutations > 0) {
        res.p_perm_two = J(n, 1, 1.0)
        udegs = uniqrows(w.degs)
        for (g = 1; g <= rows(udegs); g++) {
            k_i = udegs[g]
            if (k_i == 0) {
                continue
            }
            unit_ids = selectindex((w.degs :== k_i) :& valid)
            if (rows(unit_ids) == 0) {
                continue
            }
            raw = sample_wo_replacement_batch(n - 1, k_i, permutations)
            for (pos = 1; pos <= rows(unit_ids); pos++) {
                u = unit_ids[pos]
                obs_nbr_sum = num[u] - z[u]
                sums = J(permutations, 1, 0)
                for (j = 1; j <= k_i; j++) {
                    rj = raw[., j]
                    sums = sums + z[rj :+ (rj :>= u)]
                }
                c_ge = sum(sums :>= obs_nbr_sum)
                c_le = sum(sums :<= obs_nbr_sum)
                p_one = (min((c_ge, c_le)) + 1.0) / (permutations + 1.0)
                res.p_perm_two[u] = min((1.0, 2.0 * p_one))
            }
        }
        raw_p = res.p_perm_two
    }
    else {
        res.p_perm_two = J(0, 1, 0)
        raw_p = p_anal
    }

    res.star = 1
    res.statistics = gi_star
    res.p_anal = p_anal
    res.is_sig = raw_p :<= 0.05
    res.hotspots = sum(res.is_sig :& (gi_star :> 0.0))
    res.coldspots = sum(res.is_sig :& (gi_star :< 0.0))
    res.min_z = min(gi_star)
    res.max_z = max(gi_star)
    return(res)
}

// --- OLS, Residual Moran's I & Anselin LM Diagnostics ---

struct OlsRes scalar fit_ols(real colvector y, real matrix X)
{
    struct OlsRes scalar res
    real scalar n, k, sse, s2_ml, s2_dof, ll, y_mean, tss, p_eff, j
    real colvector betas, fitted, resid, yc, se, hc1_se, t_stat, p_val
    real matrix Q, R, R_inv, xtx_inv, meat, hc1_cov

    n = rows(X)
    k = cols(X)
    Q = .; R = .
    qrd(X, Q, R)
    Q = Q[., 1::k]
    R = R[1::k, .]
    R_inv = luinv(R)
    betas = R_inv * (Q' * y)
    fitted = X * betas
    resid = y - fitted
    sse = quadcross(resid, resid)
    s2_ml = sse / n
    s2_dof = sse / (n - k)
    ll = -0.5 * n * (ln(2.0 * pi()) + 1.0 + ln(s2_ml))

    yc = y :- mean(y)
    tss = quadcross(yc, yc)
    res.r2 = 1.0 - sse / tss
    res.adj_r2 = 1.0 - (sse / (n - k)) / (tss / (n - 1.0))

    p_eff = k + 1.0
    res.sse = sse
    res.sigma2_ml = s2_ml
    res.sigma2_dof = s2_dof
    res.log_lik = ll
    res.aic = -2.0 * ll + 2.0 * p_eff
    res.bic = -2.0 * ll + p_eff * ln(n)

    xtx_inv = R_inv * R_inv'
    se = sqrt(rowmax((s2_dof * diagonal(xtx_inv), J(k, 1, 0))))
    meat = X' * ((resid :* resid) :* X)
    hc1_cov = (n / (n - k)) * (xtx_inv * meat * xtx_inv)
    hc1_se = sqrt(rowmax((diagonal(hc1_cov), J(k, 1, 0))))
    t_stat = betas :/ se
    p_val = 2.0 * ttail(n - k, abs(t_stat))

    res.coef_mat = J(k, 5, 0)
    for (j = 1; j <= k; j++) {
        res.coef_mat[j, 1] = betas[j]
        res.coef_mat[j, 2] = se[j]
        res.coef_mat[j, 3] = hc1_se[j]
        res.coef_mat[j, 4] = t_stat[j]
        res.coef_mat[j, 5] = p_val[j]
    }
    return(res)
}

struct ResidMoranRes scalar compute_ols_resid_moran(
    real colvector y,
    real matrix X,
    struct WeightsObj scalar w
)
{
    struct ResidMoranRes scalar res
    real scalar n, k, s0, s1, sse, stat, tau1, tau2, d_f, scale
    real colvector e, we
    real matrix Q, R, B, C_mat

    n = rows(X)
    k = cols(X)
    s0 = w.s0; s1 = w.s1
    Q = .; R = .
    qrd(X, Q, R)
    Q = Q[., 1::k]
    e = y - Q * (Q' * y)
    sse = quadcross(e, e)
    we = spmm_w(w, e)
    stat = (n / s0) * (quadcross(e, we) / sse)

    B = 0.5 * (spmm_w(w, Q) + w.W' * Q)
    C_mat = Q' * B
    tau1 = -trace(C_mat)
    tau2 = 0.5 * s1 - 2.0 * sum(B :* B) + sum(C_mat :* C_mat)

    d_f = n - k
    scale = n / s0
    res.statistic = stat
    res.expected = scale * (tau1 / d_f)
    res.variance = (scale * scale) * (2.0 * (d_f * tau2 - tau1 * tau1)) / (d_f * d_f * (d_f + 2.0))
    res.z_score = (stat - res.expected) / sqrt(res.variance)
    res.p_value = 2.0 * normal(-abs(res.z_score))
    return(res)
}

struct LmRes scalar compute_anselin_lm(
    real colvector y,
    real matrix X,
    struct WeightsObj scalar w
)
{
    struct LmRes scalar res
    real scalar n, k, sigma2, t_trace, d_denom, d_y, d_e, ratio
    real scalar lm_err, lm_lag, rlm_err, rlm_lag, lm_sarma
    real colvector y_hat, e, wy, we, wy_hat, m_wy_hat
    real matrix Q, R

    n = rows(X)
    k = cols(X)
    Q = .; R = .
    qrd(X, Q, R)
    Q = Q[., 1::k]
    y_hat = Q * (Q' * y)
    e = y - y_hat
    sigma2 = quadcross(e, e) / n
    t_trace = w.s1

    wy = spmm_w(w, y)
    we = spmm_w(w, e)
    wy_hat = spmm_w(w, y_hat)
    m_wy_hat = wy_hat - Q * (Q' * wy_hat)
    d_denom = quadcross(m_wy_hat, m_wy_hat) / sigma2 + t_trace
    d_y = quadcross(e, wy) / sigma2
    d_e = quadcross(e, we) / sigma2

    lm_err = (d_e * d_e) / t_trace
    lm_lag = (d_y * d_y) / d_denom
    ratio = t_trace / d_denom
    rlm_err = ((d_e - ratio * d_y)^2) / (t_trace * (1.0 - ratio))
    rlm_lag = ((d_y - d_e)^2) / (d_denom - t_trace)
    lm_sarma = rlm_lag + lm_err

    res.stat = (lm_err, lm_lag, rlm_err, rlm_lag, lm_sarma)
    res.df = (1, 1, 1, 1, 2)
    res.pval = (chi2tail(1, lm_err), chi2tail(1, lm_lag), chi2tail(1, rlm_err), chi2tail(1, rlm_lag), chi2tail(2, lm_sarma))
    return(res)
}

// --- Sparse / Banded / Eigen Log-Determinant Engine & Cubic Spline ---

real scalar logdet_dense_lu(real matrix I_n, real matrix W, real scalar psi)
{
    real matrix A, L, U
    real colvector p, diagU, visited
    real scalar n, i, j, cyc, swaps, neg_cnt

    n = rows(W)
    A = I_n - psi * W
    L = .; U = .; p = .
    lud(A, L, U, p)
    diagU = diagonal(U)
    if (min(abs(diagU)) <= 1e-14) {
        return(.)
    }
    visited = J(n, 1, 0)
    swaps = 0
    for (i = 1; i <= n; i++) {
        if (!visited[i]) {
            cyc = 0
            j = i
            while (!visited[j]) {
                visited[j] = 1
                j = p[j]
                cyc = cyc + 1
            }
            swaps = swaps + cyc - 1
        }
    }
    neg_cnt = sum(diagU :< 0.0)
    if (mod(swaps + neg_cnt, 2) == 1) {
        return(.)
    }
    return(quadsum(ln(abs(diagU))))
}

real scalar logdet_banded_lu(
    real matrix I_n,
    real matrix Wp,
    real scalar bw,
    real scalar psi
)
{
    real matrix A
    real rowvector tmp
    real colvector col
    real scalar n, ubw, j, rmax, cmax, piv_rel, piv, swaps, neg_cnt, p_val, ld

    n = rows(Wp)
    A = I_n - psi * Wp
    ubw = min((n - 1, 2 * bw))
    swaps = 0
    neg_cnt = 0
    ld = 0.0

    for (j = 1; j <= n; j++) {
        rmax = min((n, j + bw))
        cmax = min((n, j + ubw))
        col = abs(A[j::rmax, j])
        piv_rel = order(col, -1)[1]
        piv = j + piv_rel - 1
        if (piv != j) {
            tmp = A[j, j::cmax]
            A[j, j::cmax] = A[piv, j::cmax]
            A[piv, j::cmax] = tmp
            swaps = swaps + 1
        }
        p_val = A[j, j]
        if (abs(p_val) <= 1e-14) {
            return(.)
        }
        if (p_val < 0.0) {
            neg_cnt = neg_cnt + 1
        }
        ld = ld + ln(abs(p_val))
        if (j < rmax) {
            A[(j + 1)::rmax, j] = A[(j + 1)::rmax, j] / p_val
            if (j < cmax) {
                A[(j + 1)::rmax, (j + 1)::cmax] = A[(j + 1)::rmax, (j + 1)::cmax] -
                    A[(j + 1)::rmax, j] * A[j, (j + 1)::cmax]
            }
        }
    }
    if (mod(swaps + neg_cnt, 2) == 1) {
        return(.)
    }
    return(ld)
}

struct SplineObj scalar fit_natural_cubic_spline(real colvector knots, real colvector vals)
{
    struct SplineObj scalar sp
    real scalar q, m, i, inner, r, factor
    real colvector h, diag, sub, sup, rhs, c, b, d

    q = rows(knots)
    m = q - 1
    h = knots[2::q] - knots[1::m]
    c = J(q, 1, 0)
    if (q >= 3) {
        inner = q - 2
        diag = J(inner, 1, 0)
        sub = J(inner, 1, 0)
        sup = J(inner, 1, 0)
        rhs = J(inner, 1, 0)
        for (i = 2; i <= m; i++) {
            r = i - 1
            sub[r] = h[i - 1]
            diag[r] = 2.0 * (h[i - 1] + h[i])
            sup[r] = h[i]
            rhs[r] = 3.0 * ((vals[i + 1] - vals[i]) / h[i] - (vals[i] - vals[i - 1]) / h[i - 1])
        }
        for (r = 2; r <= inner; r++) {
            factor = sub[r] / diag[r - 1]
            diag[r] = diag[r] - factor * sup[r - 1]
            rhs[r] = rhs[r] - factor * rhs[r - 1]
        }
        c[inner + 1] = rhs[inner] / diag[inner]
        for (r = inner - 1; r >= 1; r--) {
            c[r + 1] = (rhs[r] - sup[r] * c[r + 2]) / diag[r]
        }
    }
    b = J(m, 1, 0)
    d = J(m, 1, 0)
    for (i = 1; i <= m; i++) {
        b[i] = (vals[i + 1] - vals[i]) / h[i] - h[i] * (2.0 * c[i] + c[i + 1]) / 3.0
        d[i] = (c[i + 1] - c[i]) / (3.0 * h[i])
    }
    sp.knots = knots
    sp.a = vals
    sp.b = b
    sp.c = c
    sp.d = d
    return(sp)
}

real scalar eval_cubic_spline(struct SplineObj scalar sp, real scalar x)
{
    real scalar q, seg, dx, lo, hi
    q = rows(sp.knots)
    lo = 1
    hi = q - 1
    while (lo < hi) {
        seg = floor((lo + hi + 1) / 2)
        if (sp.knots[seg] <= x) {
            lo = seg
        }
        else {
            hi = seg - 1
        }
    }
    seg = lo
    dx = x - sp.knots[seg]
    return(sp.a[seg] + dx * (sp.b[seg] + dx * (sp.c[seg] + dx * sp.d[seg])))
}

struct SplineObj scalar build_pace_barry_spline(
    struct WeightsObj scalar w,
    real matrix I_n,
    real scalar lo,
    real scalar hi,
    real scalar n_knots
)
{
    real colvector knots, vals
    real scalar i, theta
    knots = J(n_knots, 1, 0)
    vals = J(n_knots, 1, 0)
    for (i = 1; i <= n_knots; i++) {
        theta = pi() * (n_knots - i) / (n_knots - 1.0)
        knots[i] = 0.5 * (lo + hi) + 0.5 * (hi - lo) * cos(theta)
        vals[i] = logdet_banded_lu(I_n, w.Wp, w.rcm_bw, knots[i])
    }
    knots[1] = lo
    knots[n_knots] = hi
    return(fit_natural_cubic_spline(knots, vals))
}

real scalar eval_logdet(
    real scalar psi,
    struct WeightsObj scalar w,
    struct SpectralObj scalar spec,
    real matrix I_n
)
{
    real colvector factors
    if (rows(spec.real_eigs) > 0) {
        factors = 1.0 :- psi :* spec.real_eigs
        if (min(factors) <= 0.0) {
            return(.)
        }
        return(quadsum(ln(factors)))
    }
    if (w.n <= 600) {
        return(logdet_dense_lu(I_n, w.W, psi))
    }
    return(logdet_banded_lu(I_n, w.Wp, w.rcm_bw, psi))
}

// Compute exact tr(G), tr(G^2), tr(G^T G) for G = W (I - psi W)^{-1}
// Also returns A^{-1} z_gamma in out_fitted (in original ordering) when do_fitted == 1.
void compute_g_traces(
    struct WeightsObj scalar w,
    struct SpectralObj scalar spec,
    real matrix I_n,
    real scalar psi,
    real colvector z_gamma,
    real scalar do_fitted,
    real scalar tr_g,
    real scalar tr_g2,
    real scalar tr_gtg,
    real colvector out_fitted
)
{
    real scalar n, ubw, j, rmax, rmin, piv_rel, piv, p_val
    real matrix A, Ainv, G, Xinv
    real colvector piv_vec, ratio, z_p
    real rowvector tmp

    n = w.n
    if (n <= 1000) {
        Ainv = luinv(I_n - psi * w.W)
        G = w.W * Ainv
        if (rows(spec.real_eigs) > 0) {
            ratio = spec.real_eigs :/ (1.0 :- psi :* spec.real_eigs)
            tr_g = quadsum(ratio)
            tr_g2 = quadsum(ratio :* ratio)
        }
        else {
            tr_g = trace(G)
            tr_g2 = sum(G :* G')
        }
        tr_gtg = sum(G :* G)
        if (do_fitted) {
            out_fitted = Ainv * z_gamma
        }
        return
    }

    // Large-n exact banded RCM LU + forward/back inversion + 6-gather G
    A = I_n - psi * w.Wp
    ubw = min((n - 1, 2 * w.rcm_bw))
    piv_vec = (1::n)
    for (j = 1; j <= n; j++) {
        rmax = min((n, j + w.rcm_bw))
        piv_rel = order(abs(A[j::rmax, j]), -1)[1]
        piv = j + piv_rel - 1
        piv_vec[j] = piv
        if (piv != j) {
            tmp = A[j, j::min((n, j + ubw))]
            A[j, j::min((n, j + ubw))] = A[piv, j::min((n, j + ubw))]
            A[piv, j::min((n, j + ubw))] = tmp
        }
        p_val = A[j, j]
        if (j < rmax) {
            A[(j + 1)::rmax, j] = A[(j + 1)::rmax, j] / p_val
            if (j < min((n, j + ubw))) {
                A[(j + 1)::rmax, (j + 1)::min((n, j + ubw))] =
                    A[(j + 1)::rmax, (j + 1)::min((n, j + ubw))] -
                    A[(j + 1)::rmax, j] * A[j, (j + 1)::min((n, j + ubw))]
            }
        }
    }

    Xinv = I_n
    for (j = 1; j <= n; j++) {
        piv = piv_vec[j]
        if (piv != j) {
            tmp = Xinv[j, .]
            Xinv[j, .] = Xinv[piv, .]
            Xinv[piv, .] = tmp
        }
        rmax = min((n, j + w.rcm_bw))
        if (j < rmax) {
            Xinv[(j + 1)::rmax, .] = Xinv[(j + 1)::rmax, .] - A[(j + 1)::rmax, j] * Xinv[j, .]
        }
    }
    for (j = n; j >= 1; j--) {
        Xinv[j, .] = Xinv[j, .] / A[j, j]
        if (j > 1) {
            rmin = max((1, j - ubw))
            Xinv[rmin::(j - 1), .] = Xinv[rmin::(j - 1), .] - A[rmin::(j - 1), j] * Xinv[j, .]
        }
    }

    if (w.is_uniform_knn) {
        G = J(n, n, 0)
        for (j = 1; j <= w.k_nn; j++) {
            G = G + Xinv[w.nbr_p[., j], .]
        }
        G = G * (1.0 / w.k_nn)
    }
    else {
        G = w.Wp * Xinv
    }
    tr_g = trace(G)
    tr_gtg = sum(G :* G)
    tr_g2 = sum(G :* G')
    if (do_fitted) {
        z_p = z_gamma[w.rcm_perm]
        out_fitted = J(n, 1, 0)
        out_fitted[w.rcm_perm] = Xinv * z_p
    }
}

// --- 1D Bounded Brent Minimization ---

real scalar brent_minimize(
    pointer(real scalar function) scalar fn,
    real scalar a_in,
    real scalar b_in,
    real scalar tol,
    real scalar max_iter,
    real scalar out_fmin,
    real scalar out_iters,
    real scalar out_nfev
)
{
    real scalar a, b, cgold, zeps, x, w, v, fx, fw, fv, d, e, xm, tol1, tol2
    real scalar r, q, p, etemp, u, fu, iter

    a = a_in
    b = b_in
    cgold = 0.3819660112501051
    zeps = 1e-16

    x = a + cgold * (b - a)
    w = x
    v = x
    d = 0.0
    e = 0.0
    fx = (*fn)(x)
    fw = fx
    fv = fx
    out_nfev = 1
    out_iters = 0

    for (iter = 1; iter <= max_iter; iter++) {
        out_iters = iter
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + zeps
        tol2 = 2.0 * tol1
        if (abs(x - xm) <= (tol2 - 0.5 * (b - a))) {
            out_fmin = fx
            return(x)
        }
        p = 0.0; q = 0.0; r = 0.0
        if (abs(e) > tol1) {
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if (q > 0.0) {
                p = -p
            }
            else {
                q = -q
            }
            etemp = e
            e = d
            if (abs(p) >= abs(0.5 * q * etemp) | p <= q * (a - x) | p >= q * (b - x)) {
                e = (x >= xm ? a - x : b - x)
                d = cgold * e
            }
            else {
                d = p / q
                u = x + d
                if ((u - a) < tol2 | (b - u) < tol2) {
                    d = (xm >= x ? tol1 : -tol1)
                }
            }
        }
        else {
            e = (x >= xm ? a - x : b - x)
            d = cgold * e
        }
        u = (abs(d) >= tol1 ? x + d : x + (d >= 0.0 ? tol1 : -tol1))
        fu = (*fn)(u)
        out_nfev = out_nfev + 1
        if (fu <= fx) {
            if (u >= x) {
                a = x
            }
            else {
                b = x
            }
            v = w; fv = fw
            w = x; fw = fx
            x = u; fx = fu
        }
        else {
            if (u < x) {
                a = u
            }
            else {
                b = u
            }
            if (fu <= fw | w == x) {
                v = w; fv = fw
                w = u; fw = fu
            }
            else if (fu <= fv | v == x | v == w) {
                v = u; fv = fu
            }
        }
    }
    out_fmin = fx
    return(x)
}

// --- Profile Objective Context (shared by Brent callback) ---

struct ProfCtx {
    real scalar mode // 1 = SAR/SDM exact, 2 = SAR/SDM spline, 3 = SEM exact, 4 = SEM spline
    real scalar n
    real scalar const_term
    real scalar e00
    real scalar e0l
    real scalar ell
    real colvector e0
    real colvector e_l
    real colvector y
    real colvector wy
    real matrix X
    real matrix wx
    real scalar ld_evals
    pointer(struct WeightsObj) scalar w
    pointer(struct SpectralObj) scalar spec
    pointer(struct SplineObj) scalar sp
    pointer(real matrix) scalar I_n
}

// Global profile context handle for Brent function pointer
struct ProfCtx scalar make_prof_ctx()
{
    struct ProfCtx scalar p
    p.mode = 1
    p.n = 0
    p.const_term = 0
    p.e00 = 0
    p.e0l = 0
    p.ell = 0
    p.ld_evals = 0
    return(p)
}

real scalar eval_profile_obj(real scalar psi)
{
    external struct ProfCtx scalar G_PROF
    real scalar ld, sse
    real colvector diff, ys, beta, e
    real matrix xs

    if (G_PROF.mode == 2 | G_PROF.mode == 4) {
        ld = eval_cubic_spline(*G_PROF.sp, psi)
    }
    else {
        ld = eval_logdet(psi, *G_PROF.w, *G_PROF.spec, *G_PROF.I_n)
        G_PROF.ld_evals = G_PROF.ld_evals + 1
    }
    if (missing(ld)) {
        return(1e300)
    }

    if (G_PROF.mode == 1 | G_PROF.mode == 2) {
        sse = G_PROF.e00 - 2.0 * psi * G_PROF.e0l + psi * psi * G_PROF.ell
        if (sse < 1e-8 * G_PROF.e00 | sse <= 0.0) {
            diff = G_PROF.e0 - psi * G_PROF.e_l
            sse = quadcross(diff, diff)
        }
        return(G_PROF.const_term + 0.5 * G_PROF.n * ln(sse / G_PROF.n) - ld)
    }

    ys = G_PROF.y - psi * G_PROF.wy
    xs = G_PROF.X - psi * G_PROF.wx
    beta = qrsolve(xs, ys)
    e = ys - xs * beta
    sse = quadcross(e, e)
    return(G_PROF.const_term + 0.5 * G_PROF.n * ln(sse / G_PROF.n) - ld)
}

real matrix build_coef_table(real colvector est, real matrix cov, real scalar offset)
{
    real scalar p, j, se, z
    real matrix out
    p = rows(est)
    out = J(p, 4, 0)
    for (j = 1; j <= p; j++) {
        se = sqrt(max((cov[offset + j, offset + j], 0.0)))
        z = se > 0.0 ? est[j] / se : 0.0
        out[j, 1] = est[j]
        out[j, 2] = se
        out[j, 3] = z
        out[j, 4] = 2.0 * normal(-abs(z))
    }
    return(out)
}

real scalar nagelkerke_r2(real colvector y, real scalar ll)
{
    real scalar n, s2_null, ll_null
    real colvector z
    n = rows(y)
    z = y :- mean(y)
    s2_null = quadcross(z, z) / n
    ll_null = -0.5 * n * (ln(2.0 * pi()) + 1.0 + ln(s2_null))
    return(1.0 - exp(-(2.0 / n) * (ll - ll_null)))
}

real scalar corr_sq(real colvector y, real colvector yhat)
{
    real matrix R
    R = correlation((y, yhat))
    return(R[1, 2] * R[1, 2])
}

struct SpatialMleRes scalar fit_sar_or_sdm(
    string scalar kind,
    real colvector y,
    real matrix X,
    struct WeightsObj scalar w,
    struct SpectralObj scalar spec,
    real matrix I_n,
    real scalar lo,
    real scalar hi,
    real scalar use_spline,
    struct SplineObj scalar sp
)
{
    struct SpatialMleRes scalar res
    external struct ProfCtx scalar G_PROF
    struct OlsRes scalar ols_z
    real scalar n, k_x, k_wx, p_reg, j, lo_val, hi_val, scale, grid_pts, best_i
    real scalar sub_lo, sub_hi, fmin, iters, nfev, rho_hat, sse, s2_ml, s2_dof, ld_final, ll
    real scalar tr_g, tr_g2, tr_gtg, inv_s2, dim, p_eff, rho_se, rho_z
    real colvector dcols, wy, beta0, e0, beta_l, e_l, xs_grid, f_grid, gamma_hat, z_gamma
    real colvector resid, fitted, y_full, mu_l, cross_v
    real matrix Z, Q_z, R_z, R_z_inv, info, cov

    n = rows(X)
    k_x = cols(X)
    dcols = J(0, 1, 0)
    res.intercept_col = .
    for (j = 1; j <= k_x; j++) {
        lo_val = min(X[., j])
        hi_val = max(X[., j])
        scale = 1.0 + max((abs(lo_val), abs(hi_val)))
        if ((hi_val - lo_val) > 1e-12 * scale) {
            dcols = dcols \ j
        }
        else if (missing(res.intercept_col)) {
            res.intercept_col = j
        }
    }
    if (kind == "SAR") {
        dcols = J(0, 1, 0)
    }
    k_wx = rows(dcols)
    p_reg = k_x + k_wx

    if (k_wx > 0) {
        Z = X, spmm_w(w, X[., dcols'])
    }
    else {
        Z = X
    }

    ols_z = fit_ols(y, Z)
    Q_z = .; R_z = .
    qrd(Z, Q_z, R_z)
    Q_z = Q_z[., 1::p_reg]
    R_z = R_z[1::p_reg, .]
    R_z_inv = luinv(R_z)
    wy = spmm_w(w, y)

    beta0 = R_z_inv * (Q_z' * y)
    e0 = y - Z * beta0
    beta_l = R_z_inv * (Q_z' * wy)
    e_l = wy - Z * beta_l

    G_PROF.n = n
    G_PROF.const_term = 0.5 * n * (ln(2.0 * pi()) + 1.0)
    G_PROF.e00 = quadcross(e0, e0)
    G_PROF.e0l = quadcross(e0, e_l)
    G_PROF.ell = quadcross(e_l, e_l)
    G_PROF.e0 = e0
    G_PROF.e_l = e_l
    G_PROF.ld_evals = 0
    G_PROF.w = &w
    G_PROF.spec = &spec
    G_PROF.sp = &sp
    G_PROF.I_n = &I_n

    fmin = .; iters = .; nfev = .
    if (use_spline) {
        G_PROF.mode = 2
        grid_pts = 41
        xs_grid = rangen(lo, hi, grid_pts)
        f_grid = J(grid_pts, 1, 0)
        for (j = 1; j <= grid_pts; j++) {
            f_grid[j] = eval_profile_obj(xs_grid[j])
        }
        best_i = order(f_grid, 1)[1]
        sub_lo = xs_grid[max((1, best_i - 1))]
        sub_hi = xs_grid[min((grid_pts, best_i + 1))]
        rho_hat = brent_minimize(&eval_profile_obj(), sub_lo, sub_hi, 1e-11, 200, fmin, iters, nfev)

        // Exact LU Brent polish in narrow bracket around spline optimum
        G_PROF.mode = 1
        sub_lo = max((lo, rho_hat - 0.01))
        sub_hi = min((hi, rho_hat + 0.01))
        rho_hat = brent_minimize(&eval_profile_obj(), sub_lo, sub_hi, 1e-11, 200, fmin, iters, nfev)
    }
    else {
        G_PROF.mode = 1
        grid_pts = 25
        xs_grid = rangen(lo, hi, grid_pts)
        f_grid = J(grid_pts, 1, 0)
        for (j = 1; j <= grid_pts; j++) {
            f_grid[j] = eval_profile_obj(xs_grid[j])
        }
        best_i = order(f_grid, 1)[1]
        sub_lo = xs_grid[max((1, best_i - 1))]
        sub_hi = xs_grid[min((grid_pts, best_i + 1))]
        rho_hat = brent_minimize(&eval_profile_obj(), sub_lo, sub_hi, 1e-11, 200, fmin, iters, nfev)
        if (f_grid[best_i] < fmin) {
            rho_hat = xs_grid[best_i]
        }
    }

    gamma_hat = beta0 - rho_hat * beta_l
    z_gamma = Z * gamma_hat
    resid = y - rho_hat * wy - z_gamma
    sse = quadcross(resid, resid)
    s2_ml = sse / n
    s2_dof = sse / (n - p_reg)

    ld_final = eval_logdet(rho_hat, w, spec, I_n)
    G_PROF.ld_evals = G_PROF.ld_evals + 1
    ll = -G_PROF.const_term - 0.5 * n * ln(s2_ml) + ld_final

    tr_g = .; tr_g2 = .; tr_gtg = .; fitted = .
    compute_g_traces(w, spec, I_n, rho_hat, z_gamma, 1, tr_g, tr_g2, tr_gtg, fitted)
    y_full = rho_hat * wy + z_gamma
    mu_l = spmm_w(w, fitted)

    inv_s2 = 1.0 / s2_ml
    dim = p_reg + 2
    info = J(dim, dim, 0)
    info[1::p_reg, 1::p_reg] = inv_s2 * (Z' * Z)
    cross_v = inv_s2 * (Z' * mu_l)
    info[1::p_reg, p_reg + 1] = cross_v
    info[p_reg + 1, 1::p_reg] = cross_v'
    info[p_reg + 1, p_reg + 1] = tr_g2 + tr_gtg + inv_s2 * quadcross(mu_l, mu_l)
    info[p_reg + 1, dim] = inv_s2 * tr_g
    info[dim, p_reg + 1] = inv_s2 * tr_g
    info[dim, dim] = n / (2.0 * s2_ml * s2_ml)
    cov = luinv(info)

    rho_se = sqrt(max((cov[p_reg + 1, p_reg + 1], 0.0)))
    rho_z = rho_hat / rho_se
    p_eff = p_reg + 2.0

    res.kind = kind
    res.n = n
    res.k_x = k_x
    res.k_wx = k_wx
    res.param_name = "rho"
    res.param = rho_hat
    res.param_se = rho_se
    res.param_z = rho_z
    res.param_p = 2.0 * normal(-abs(rho_z))
    res.betas = build_coef_table(gamma_hat[1::k_x], cov, 0)
    res.thetas = k_wx > 0 ? build_coef_table(gamma_hat[(k_x + 1)::p_reg], cov, k_x) : J(0, 4, 0)
    res.sigma2_ml = s2_ml
    res.sigma2_dof = s2_dof
    res.log_lik = ll
    res.log_lik_ols = ols_z.log_lik
    res.aic = -2.0 * ll + 2.0 * p_eff
    res.bic = -2.0 * ll + p_eff * ln(n)
    res.lr_stat = max((0.0, 2.0 * (ll - ols_z.log_lik)))
    res.lr_p = chi2tail(1, res.lr_stat)
    res.wald_stat = max((0.0, rho_z * rho_z))
    res.wald_p = chi2tail(1, res.wald_stat)
    res.r2_nag = nagelkerke_r2(y, ll)
    res.r2_corr = corr_sq(y, fitted)
    res.r2_full = corr_sq(y, y_full)
    res.iterations = iters
    res.logdet_evals = G_PROF.ld_evals
    res.cov = cov
    res.durbin_cols = dcols
    return(res)
}

struct SpatialMleRes scalar fit_sem(
    real colvector y,
    real matrix X,
    struct WeightsObj scalar w,
    struct SpectralObj scalar spec,
    real matrix I_n,
    real scalar lo,
    real scalar hi,
    real scalar use_spline,
    struct SplineObj scalar sp
)
{
    struct SpatialMleRes scalar res
    external struct ProfCtx scalar G_PROF
    struct OlsRes scalar ols
    real scalar n, k, j, grid_pts, best_i, sub_lo, sub_hi, fmin, iters, nfev, lam_hat
    real scalar sse, s2_ml, s2_dof, ld_final, ll, tr_h, tr_h2, tr_hth, t_sum, denom, c_ls
    real scalar lam_se, lam_z, p_eff
    real colvector wy, xs_grid, f_grid, ys, beta_hat, e, fitted, dummy_fit
    real matrix wx, x_star, xtx_inv, cov

    n = rows(X)
    k = cols(X)
    ols = fit_ols(y, X)
    wy = spmm_w(w, y)
    wx = spmm_w(w, X)

    G_PROF.n = n
    G_PROF.const_term = 0.5 * n * (ln(2.0 * pi()) + 1.0)
    G_PROF.y = y
    G_PROF.wy = wy
    G_PROF.X = X
    G_PROF.wx = wx
    G_PROF.ld_evals = 0
    G_PROF.w = &w
    G_PROF.spec = &spec
    G_PROF.sp = &sp
    G_PROF.I_n = &I_n

    fmin = .; iters = .; nfev = .
    if (use_spline) {
        G_PROF.mode = 4
        grid_pts = 41
        xs_grid = rangen(lo, hi, grid_pts)
        f_grid = J(grid_pts, 1, 0)
        for (j = 1; j <= grid_pts; j++) {
            f_grid[j] = eval_profile_obj(xs_grid[j])
        }
        best_i = order(f_grid, 1)[1]
        sub_lo = xs_grid[max((1, best_i - 1))]
        sub_hi = xs_grid[min((grid_pts, best_i + 1))]
        lam_hat = brent_minimize(&eval_profile_obj(), sub_lo, sub_hi, 1e-11, 200, fmin, iters, nfev)

        G_PROF.mode = 3
        sub_lo = max((lo, lam_hat - 0.01))
        sub_hi = min((hi, lam_hat + 0.01))
        lam_hat = brent_minimize(&eval_profile_obj(), sub_lo, sub_hi, 1e-11, 200, fmin, iters, nfev)
    }
    else {
        G_PROF.mode = 3
        grid_pts = 25
        xs_grid = rangen(lo, hi, grid_pts)
        f_grid = J(grid_pts, 1, 0)
        for (j = 1; j <= grid_pts; j++) {
            f_grid[j] = eval_profile_obj(xs_grid[j])
        }
        best_i = order(f_grid, 1)[1]
        sub_lo = xs_grid[max((1, best_i - 1))]
        sub_hi = xs_grid[min((grid_pts, best_i + 1))]
        lam_hat = brent_minimize(&eval_profile_obj(), sub_lo, sub_hi, 1e-11, 200, fmin, iters, nfev)
        if (f_grid[best_i] < fmin) {
            lam_hat = xs_grid[best_i]
        }
    }

    ys = y - lam_hat * wy
    x_star = X - lam_hat * wx
    beta_hat = qrsolve(x_star, ys)
    e = ys - x_star * beta_hat
    sse = quadcross(e, e)
    s2_ml = sse / n
    s2_dof = sse / (n - k)

    ld_final = eval_logdet(lam_hat, w, spec, I_n)
    G_PROF.ld_evals = G_PROF.ld_evals + 1
    ll = -G_PROF.const_term - 0.5 * n * ln(s2_ml) + ld_final

    tr_h = .; tr_h2 = .; tr_hth = .; dummy_fit = .
    compute_g_traces(w, spec, I_n, lam_hat, J(0, 1, 0), 0, tr_h, tr_h2, tr_hth, dummy_fit)
    t_sum = tr_h2 + tr_hth
    denom = t_sum - (2.0 / n) * tr_h * tr_h

    xtx_inv = invsym(x_star' * x_star)
    cov = J(k + 2, k + 2, 0)
    cov[1::k, 1::k] = s2_ml * xtx_inv
    cov[k + 1, k + 1] = 1.0 / denom
    cov[k + 2, k + 2] = (2.0 * s2_ml * s2_ml / n) * (t_sum / denom)
    c_ls = -(2.0 * s2_ml * tr_h) / (n * denom)
    cov[k + 1, k + 2] = c_ls
    cov[k + 2, k + 1] = c_ls

    lam_se = sqrt(max((cov[k + 1, k + 1], 0.0)))
    lam_z = lam_hat / lam_se
    fitted = X * beta_hat
    p_eff = k + 2.0

    res.kind = "SEM"
    res.n = n
    res.k_x = k
    res.k_wx = 0
    res.param_name = "lambda"
    res.param = lam_hat
    res.param_se = lam_se
    res.param_z = lam_z
    res.param_p = 2.0 * normal(-abs(lam_z))
    res.betas = build_coef_table(beta_hat, cov, 0)
    res.thetas = J(0, 4, 0)
    res.sigma2_ml = s2_ml
    res.sigma2_dof = s2_dof
    res.log_lik = ll
    res.log_lik_ols = ols.log_lik
    res.aic = -2.0 * ll + 2.0 * p_eff
    res.bic = -2.0 * ll + p_eff * ln(n)
    res.lr_stat = max((0.0, 2.0 * (ll - ols.log_lik)))
    res.lr_p = chi2tail(1, res.lr_stat)
    res.wald_stat = max((0.0, lam_z * lam_z))
    res.wald_p = chi2tail(1, res.wald_stat)
    res.r2_nag = nagelkerke_r2(y, ll)
    res.r2_corr = corr_sq(y, fitted)
    res.r2_full = .
    res.iterations = iters
    res.logdet_evals = G_PROF.ld_evals
    res.cov = cov
    res.durbin_cols = J(0, 1, 0)
    res.intercept_col = .
    return(res)
}

// --- LeSage & Pace (2009) Monte Carlo Impact Decomposition ---

real rowvector summarize_impact_component(real scalar pt, real colvector arr)
{
    real scalar mc_mean, mc_se, z_stat, p_norm, p_emp, ci_lo, ci_hi
    mc_mean = mean(arr)
    mc_se = sqrt(quadvariance(arr))
    z_stat = mc_se > 0.0 ? pt / mc_se : 0.0
    p_norm = 2.0 * normal(-abs(z_stat))
    p_emp = min((1.0, 2.0 * min((mean(arr :<= 0.0), mean(arr :>= 0.0)))))
    ci_lo = quantile_type7(arr, 0.025)
    ci_hi = quantile_type7(arr, 0.975)
    return((pt, mc_mean, mc_se, z_stat, p_norm, p_emp, ci_lo, ci_hi))
}

void eval_t0_t1(
    real colvector rhos,
    real scalar n,
    struct SpectralObj scalar spec,
    real colvector traces,
    real colvector out_t0,
    real colvector out_t1
)
{
    real scalar order, m, b_sz, j
    real colvector re, im, mod2
    real matrix inv, om_ra, rb, den, powers

    b_sz = rows(rhos)
    if (rows(spec.real_eigs) > 0) {
        inv = 1.0 :/ (1.0 :- rhos * spec.real_eigs')
        out_t0 = rowsum(inv) / n
        out_t1 = rowsum(inv :* spec.real_eigs') / n
        return
    }
    if (rows(spec.complex_eigs) > 0) {
        re = Re(spec.complex_eigs)'
        im = Im(spec.complex_eigs)'
        mod2 = re :* re :+ im :* im
        om_ra = 1.0 :- rhos * re
        rb = rhos * im
        den = om_ra :* om_ra :+ rb :* rb
        out_t0 = rowsum(om_ra :/ den) / n
        out_t1 = rowsum((re :- rhos * mod2) :/ den) / n
        return
    }

    order = rows(traces) - 1
    powers = J(b_sz, order + 1, 1.0)
    for (m = 1; m <= order; m++) {
        powers[., m + 1] = powers[., m] :* rhos
    }
    out_t0 = powers * traces
    out_t1 = powers[., 1::order] * traces[2::(order + 1)]
}

struct ImpactsRes scalar compute_impacts(
    struct SpatialMleRes scalar fit,
    string colvector x_names,
    struct WeightsObj scalar w,
    struct SpectralObj scalar spec,
    real scalar lo,
    real scalar hi,
    real scalar draws,
    real scalar use_exact
)
{
    struct ImpactsRes scalar res
    real scalar n, k_x, k_wx, p_reg, order, probes, m, rejected, need, cand_n, n_ok
    real scalar t0_pt, t1_pt, u_pt, v_idx, col_idx, b_pt, th_pt, j, t_pos
    real colvector beta_hat, theta_hat, psi_hat, traces, rhos_pt, t0_pt_v, t1_pt_v
    real colvector ok, rhos_mc, t0_mc, t1_mc, u_mc, b_mc, th_mc, dir_mc, tot_mc, ind_mc
    real matrix sigma_psi, chol, draws_mat, z_norm, samples, good, v0, cur

    n = w.n
    k_x = fit.k_x
    k_wx = fit.k_wx
    p_reg = k_x + k_wx

    beta_hat = fit.betas[., 1]
    theta_hat = k_wx > 0 ? fit.thetas[., 1] : J(0, 1, 0)
    psi_hat = beta_hat \ theta_hat \ fit.param
    sigma_psi = fit.cov[1::(p_reg + 1), 1::(p_reg + 1)]
    sigma_psi = 0.5 * (sigma_psi + sigma_psi')
    chol = cholesky(sigma_psi)

    traces = J(0, 1, 0)
    if (!(use_exact & (rows(spec.real_eigs) > 0 | rows(spec.complex_eigs) > 0))) {
        order = 100
        probes = 200
        traces = J(order + 1, 1, 0)
        traces[1] = 1.0
        traces[2] = 0.0
        traces[3] = sum(w.W :* w.W') / n
        v0 = (runiform(n, probes) :< 0.5) :* 2.0 :- 1.0
        cur = spmm_w(w, spmm_w(w, v0))
        for (m = 3; m <= order; m++) {
            cur = spmm_w(w, cur)
            traces[m + 1] = sum(v0 :* cur) / (n * probes)
        }
    }

    rhos_pt = (fit.param)
    t0_pt_v = .; t1_pt_v = .
    eval_t0_t1(rhos_pt, n, spec, traces, t0_pt_v, t1_pt_v)
    t0_pt = t0_pt_v[1]
    t1_pt = t1_pt_v[1]
    u_pt = 1.0 / (1.0 - fit.param)

    draws_mat = J(0, p_reg + 1, 0)
    rejected = 0
    while (rows(draws_mat) < draws) {
        need = draws - rows(draws_mat)
        cand_n = max((need, ceil(need * 1.1) + 16))
        z_norm = rnormal(cand_n, p_reg + 1, 0, 1)
        samples = J(cand_n, 1, 1) * psi_hat' + z_norm * chol'
        ok = (samples[., p_reg + 1] :> lo) :& (samples[., p_reg + 1] :< hi)
        n_ok = sum(ok)
        rejected = rejected + (cand_n - n_ok)
        if (n_ok > 0) {
            good = select(samples, ok)
            if (rows(good) > need) {
                good = good[1::need, .]
            }
            draws_mat = draws_mat \ good
        }
        if (rejected > max((draws * 5, 500))) {
            errprintf("Exceeded stationarity rejection limit in compute_impacts\n")
            exit(error(430))
        }
    }

    rhos_mc = draws_mat[., p_reg + 1]
    t0_mc = .; t1_mc = .
    eval_t0_t1(rhos_mc, n, spec, traces, t0_mc, t1_mc)
    u_mc = 1.0 :/ (1.0 :- rhos_mc)

    res.kind = fit.kind
    res.draws_accepted = draws
    res.draws_rejected = rejected
    res.conf_level = 0.95

    v_idx = 0
    for (col_idx = 1; col_idx <= k_x; col_idx++) {
        if (!missing(fit.intercept_col) & col_idx == fit.intercept_col) {
            continue
        }
        v_idx = v_idx + 1
    }
    res.names = J(v_idx, 1, "")
    res.col_idx = J(v_idx, 1, 0)
    res.direct = J(v_idx, 8, 0)
    res.indirect = J(v_idx, 8, 0)
    res.total = J(v_idx, 8, 0)

    v_idx = 0
    for (col_idx = 1; col_idx <= k_x; col_idx++) {
        if (!missing(fit.intercept_col) & col_idx == fit.intercept_col) {
            continue
        }
        v_idx = v_idx + 1
        res.names[v_idx] = x_names[col_idx]
        res.col_idx[v_idx] = col_idx - 1 // 0-indexed to match Python/Rust JSON

        b_pt = beta_hat[col_idx]
        b_mc = draws_mat[., col_idx]
        th_pt = 0.0
        th_mc = J(draws, 1, 0.0)
        for (j = 1; j <= k_wx; j++) {
            if (fit.durbin_cols[j] == col_idx) {
                t_pos = k_x + j
                th_pt = theta_hat[j]
                th_mc = draws_mat[., t_pos]
                break
            }
        }

        res.direct[v_idx, .] = summarize_impact_component(b_pt * t0_pt + th_pt * t1_pt, b_mc :* t0_mc + th_mc :* t1_mc)
        res.total[v_idx, .] = summarize_impact_component((b_pt + th_pt) * u_pt, (b_mc + th_mc) :* u_mc)
        res.indirect[v_idx, .] = summarize_impact_component((b_pt + th_pt) * u_pt - (b_pt * t0_pt + th_pt * t1_pt), (b_mc + th_mc) :* u_mc - (b_mc :* t0_mc + th_mc :* t1_mc))
    }
    return(res)
}

// --- Full Suite Runner ---

struct SuiteRes scalar run_spatial_suite(
    real colvector y,
    real matrix X,
    string colvector x_names,
    string scalar y_name,
    real colvector c0,
    real colvector c1,
    string scalar metric,
    real scalar k,
    real scalar grid_r,
    real scalar grid_c,
    string scalar contiguity,
    real scalar permutations,
    real scalar impacts_draws,
    real scalar run_impacts_sar,
    real scalar use_exact_impacts,
    real scalar use_spline_logdet
)
{
    struct SuiteRes scalar s
    real matrix I_n, theta_cov
    real colvector theta_est
    real scalar lo, hi, margin, k_wx
    struct SplineObj scalar sp_shared

    timer_clear(10)
    timer_on(10)

    s.n = rows(y)
    s.k_x = cols(X)
    s.y_name = y_name
    s.x_names = x_names
    s.timings_ms = J(11, 1, 0)
    I_n = I(s.n)

    timer_clear(11); timer_on(11)
    if (grid_r > 0) {
        s.w = build_grid_weights(grid_r, grid_c, contiguity)
    }
    else {
        s.w = build_knn_weights(c0, c1, k, metric, use_spline_logdet | s.n > 600)
    }
    s.spec = compute_spectral_bounds(s.w, grid_r > 0)
    margin = 1e-5
    lo = s.spec.rho_min + margin
    hi = s.spec.rho_max - margin
    if (use_spline_logdet) {
        sp_shared = build_pace_barry_spline(s.w, I_n, lo, hi, 31)
    }
    timer_off(11)
    s.timings_ms[1] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.mi = compute_moran_i(y, s.w, permutations)
    timer_off(11)
    s.timings_ms[2] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.gc = compute_geary_c(y, s.w, permutations)
    timer_off(11)
    s.timings_ms[3] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.lisa = compute_lisa(y, s.w, permutations)
    timer_off(11)
    s.timings_ms[4] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.gi = compute_getis_ord_gi_star(y, s.w, permutations)
    timer_off(11)
    s.timings_ms[5] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.ols = fit_ols(y, X)
    s.res_moran = compute_ols_resid_moran(y, X, s.w)
    s.lm = compute_anselin_lm(y, X, s.w)
    timer_off(11)
    s.timings_ms[6] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.sar = fit_sar_or_sdm("SAR", y, X, s.w, s.spec, I_n, lo, hi, use_spline_logdet, sp_shared)
    timer_off(11)
    s.timings_ms[7] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.sem = fit_sem(y, X, s.w, s.spec, I_n, lo, hi, use_spline_logdet, sp_shared)
    timer_off(11)
    s.timings_ms[8] = timer_value(11)[1] * 1000.0

    timer_clear(11); timer_on(11)
    s.sdm = fit_sar_or_sdm("SDM", y, X, s.w, s.spec, I_n, lo, hi, use_spline_logdet, sp_shared)
    timer_off(11)
    s.timings_ms[9] = timer_value(11)[1] * 1000.0

    k_wx = s.sdm.k_wx
    theta_est = s.sdm.thetas[., 1]
    theta_cov = s.sdm.cov[(s.sdm.k_x + 1)::(s.sdm.k_x + k_wx), (s.sdm.k_x + 1)::(s.sdm.k_x + k_wx)]
    s.nested.lr_sdm_sar_stat = max((0.0, 2.0 * (s.sdm.log_lik - s.sar.log_lik)))
    s.nested.lr_sdm_sar_p = chi2tail(k_wx, s.nested.lr_sdm_sar_stat)
    s.nested.lr_cf_stat = max((0.0, 2.0 * (s.sdm.log_lik - s.sem.log_lik)))
    s.nested.lr_cf_p = chi2tail(k_wx, s.nested.lr_cf_stat)
    s.nested.wald_d_stat = max((0.0, quadcross(theta_est, lusolve(theta_cov, theta_est))))
    s.nested.wald_d_p = chi2tail(k_wx, s.nested.wald_d_stat)
    s.nested.df = k_wx

    timer_clear(11); timer_on(11)
    s.has_imp_sar = run_impacts_sar
    if (run_impacts_sar) {
        s.imp_sar = compute_impacts(s.sar, x_names, s.w, s.spec, lo, hi, impacts_draws, use_exact_impacts)
    }
    s.imp_sdm = compute_impacts(s.sdm, x_names, s.w, s.spec, lo, hi, impacts_draws, use_exact_impacts)
    timer_off(11)
    s.timings_ms[10] = timer_value(11)[1] * 1000.0

    timer_off(10)
    s.timings_ms[11] = timer_value(10)[1] * 1000.0
    return(s)
}

// --- Stata Global Export Helpers for JSON Serialization ---

void export_global_stat(string scalar pfx, struct GlobalStatRes scalar gs)
{
    st_global(pfx + "_stat", jnum(gs.statistic))
    st_global(pfx + "_exp", jnum(gs.expected))
    st_global(pfx + "_vn", jnum(gs.var_n))
    st_global(pfx + "_vr", jnum(gs.var_r))
    st_global(pfx + "_zn", jnum(gs.z_n))
    st_global(pfx + "_zr", jnum(gs.z_r))
    st_global(pfx + "_pn", jnum(gs.p_n))
    st_global(pfx + "_pr", jnum(gs.p_r))
    st_global(pfx + "_b2", jnum(gs.b2))
    st_global(pfx + "_pm", jint(gs.perm.permutations))
    st_global(pfx + "_pmean", jnum(gs.perm.mean))
    st_global(pfx + "_psd", jnum(gs.perm.std_dev))
    st_global(pfx + "_pz", jnum(gs.perm.z_score))
    st_global(pfx + "_pp1", jnum(gs.perm.p_one))
    st_global(pfx + "_pp2", jnum(gs.perm.p_two))
    st_global(pfx + "_pcge", jint(gs.perm.count_ge))
    st_global(pfx + "_pcle", jint(gs.perm.count_le))
}

void export_mle_block(string scalar pfx, struct SpatialMleRes scalar m, string colvector x_names, real colvector dcols)
{
    real scalar j
    st_global(pfx + "_kind", jstr(m.kind))
    st_global(pfx + "_n", jint(m.n))
    st_global(pfx + "_kx", jint(m.k_x))
    st_global(pfx + "_kwx", jint(m.k_wx))
    st_global(pfx + "_pname", jstr(m.param_name))
    st_global(pfx + "_p", jnum(m.param))
    st_global(pfx + "_pse", jnum(m.param_se))
    st_global(pfx + "_pz", jnum(m.param_z))
    st_global(pfx + "_pp", jnum(m.param_p))
    st_global(pfx + "_s2ml", jnum(m.sigma2_ml))
    st_global(pfx + "_s2dof", jnum(m.sigma2_dof))
    st_global(pfx + "_ll", jnum(m.log_lik))
    st_global(pfx + "_llols", jnum(m.log_lik_ols))
    st_global(pfx + "_aic", jnum(m.aic))
    st_global(pfx + "_bic", jnum(m.bic))
    st_global(pfx + "_lrs", jnum(m.lr_stat))
    st_global(pfx + "_lrp", jnum(m.lr_p))
    st_global(pfx + "_ws", jnum(m.wald_stat))
    st_global(pfx + "_wp", jnum(m.wald_p))
    st_global(pfx + "_wname", jstr("Wald_" + m.param_name))
    st_global(pfx + "_r2nag", jnum(m.r2_nag))
    st_global(pfx + "_r2corr", jnum(m.r2_corr))
    st_global(pfx + "_r2full", jnum(m.r2_full))
    st_global(pfx + "_iters", jint(m.iterations))
    st_global(pfx + "_ldevals", jint(m.logdet_evals))

    for (j = 1; j <= m.k_x; j++) {
        st_global(pfx + "_b_" + strofreal(j) + "_name", jstr(x_names[j]))
        st_global(pfx + "_b_" + strofreal(j) + "_est", jnum(m.betas[j, 1]))
        st_global(pfx + "_b_" + strofreal(j) + "_se", jnum(m.betas[j, 2]))
        st_global(pfx + "_b_" + strofreal(j) + "_z", jnum(m.betas[j, 3]))
        st_global(pfx + "_b_" + strofreal(j) + "_p", jnum(m.betas[j, 4]))
    }
    for (j = 1; j <= m.k_wx; j++) {
        st_global(pfx + "_t_" + strofreal(j) + "_name", jstr("W_" + x_names[dcols[j]]))
        st_global(pfx + "_t_" + strofreal(j) + "_est", jnum(m.thetas[j, 1]))
        st_global(pfx + "_t_" + strofreal(j) + "_se", jnum(m.thetas[j, 2]))
        st_global(pfx + "_t_" + strofreal(j) + "_z", jnum(m.thetas[j, 3]))
        st_global(pfx + "_t_" + strofreal(j) + "_p", jnum(m.thetas[j, 4]))
    }
}

void export_impacts_block(string scalar pfx, struct ImpactsRes scalar imp)
{
    real scalar v, k
    st_global(pfx + "_kind", jstr(imp.kind))
    st_global(pfx + "_acc", jint(imp.draws_accepted))
    st_global(pfx + "_rej", jint(imp.draws_rejected))
    st_global(pfx + "_cl", jnum(imp.conf_level))
    k = rows(imp.names)
    st_global(pfx + "_nv", jint(k))
    for (v = 1; v <= k; v++) {
        st_global(pfx + "_v" + strofreal(v) + "_name", jstr(imp.names[v]))
        st_global(pfx + "_v" + strofreal(v) + "_col", jint(imp.col_idx[v]))
        st_global(pfx + "_v" + strofreal(v) + "_dir", jnum_vec_inline(imp.direct[v, .]))
        st_global(pfx + "_v" + strofreal(v) + "_ind", jnum_vec_inline(imp.indirect[v, .]))
        st_global(pfx + "_v" + strofreal(v) + "_tot", jnum_vec_inline(imp.total[v, .]))
    }
}

void export_suite_globals(string scalar pfx, struct SuiteRes scalar s, real scalar include_arrays, real scalar is_queen)
{
    external real colvector G_LISA_LOCAL, G_LISA_LAG, G_LISA_EXP, G_LISA_VAR, G_LISA_Z, G_LISA_PA, G_LISA_PP
    external real colvector G_GI_STAT, G_GI_PA, G_GI_PP, G_GI_SIG
    external real colvector G_Q_LISA_LOCAL, G_Q_LISA_LAG, G_Q_LISA_EXP, G_Q_LISA_VAR, G_Q_LISA_Z, G_Q_LISA_PA, G_Q_LISA_PP
    external real colvector G_Q_GI_STAT, G_Q_GI_PA, G_Q_GI_PP, G_Q_GI_SIG
    real scalar j
    st_global(pfx + "_n", jint(s.n))
    st_global(pfx + "_kx", jint(s.k_x))
    st_global(pfx + "_ycol", jstr(s.y_name))

    st_global(pfx + "_wn", jint(s.w.n))
    st_global(pfx + "_wnnz", jint(s.w.nnz))
    st_global(pfx + "_ws0", jnum(s.w.s0))
    st_global(pfx + "_ws1", jnum(s.w.s1))
    st_global(pfx + "_ws2", jnum(s.w.s2))
    st_global(pfx + "_wmin", jint(s.w.min_deg))
    st_global(pfx + "_wmax", jint(s.w.max_deg))
    st_global(pfx + "_wmean", jnum(s.w.mean_deg))
    st_global(pfx + "_wisl", jint(s.w.islands))
    st_global(pfx + "_wsym", jbool(s.w.is_sym))
    st_global(pfx + "_wrstd", jbool(s.w.is_row_std))
    st_global(pfx + "_wsrc", jstr(s.w.source))

    st_global(pfx + "_somin", jnum(s.spec.omega_min))
    st_global(pfx + "_somax", jnum(s.spec.omega_max))
    st_global(pfx + "_srmin", jnum(s.spec.rho_min))
    st_global(pfx + "_srmax", jnum(s.spec.rho_max))
    st_global(pfx + "_sexact", jbool(s.spec.is_exact))

    export_global_stat(pfx + "_mi", s.mi)
    export_global_stat(pfx + "_gc", s.gc)

    st_global(pfx + "_lisa_g", jnum(s.lisa.global_i_check))
    st_global(pfx + "_lisa_hh", jint(s.lisa.hh))
    st_global(pfx + "_lisa_ll", jint(s.lisa.ll))
    st_global(pfx + "_lisa_hl", jint(s.lisa.hl))
    st_global(pfx + "_lisa_lh", jint(s.lisa.lh))
    st_global(pfx + "_lisa_ns", jint(s.lisa.ns))

    st_global(pfx + "_gi_star", jbool(s.gi.star))
    st_global(pfx + "_gi_hot", jint(s.gi.hotspots))
    st_global(pfx + "_gi_cold", jint(s.gi.coldspots))
    st_global(pfx + "_gi_minz", jnum(s.gi.min_z))
    st_global(pfx + "_gi_maxz", jnum(s.gi.max_z))

    if (include_arrays) {
        if (!is_queen) {
            G_LISA_LOCAL = s.lisa.local_i
            G_LISA_LAG = s.lisa.spatial_lag
            G_LISA_EXP = s.lisa.expected
            G_LISA_VAR = s.lisa.variance
            G_LISA_Z = s.lisa.z_score
            G_LISA_PA = s.lisa.p_anal
            G_LISA_PP = s.lisa.p_perm_two
            G_GI_STAT = s.gi.statistics
            G_GI_PA = s.gi.p_anal
            G_GI_PP = s.gi.p_perm_two
            G_GI_SIG = s.gi.is_sig
        }
        else {
            G_Q_LISA_LOCAL = s.lisa.local_i
            G_Q_LISA_LAG = s.lisa.spatial_lag
            G_Q_LISA_EXP = s.lisa.expected
            G_Q_LISA_VAR = s.lisa.variance
            G_Q_LISA_Z = s.lisa.z_score
            G_Q_LISA_PA = s.lisa.p_anal
            G_Q_LISA_PP = s.lisa.p_perm_two
            G_Q_GI_STAT = s.gi.statistics
            G_Q_GI_PA = s.gi.p_anal
            G_Q_GI_PP = s.gi.p_perm_two
            G_Q_GI_SIG = s.gi.is_sig
        }
    }

    st_global(pfx + "_ols_sse", jnum(s.ols.sse))
    st_global(pfx + "_ols_s2ml", jnum(s.ols.sigma2_ml))
    st_global(pfx + "_ols_s2dof", jnum(s.ols.sigma2_dof))
    st_global(pfx + "_ols_ll", jnum(s.ols.log_lik))
    st_global(pfx + "_ols_r2", jnum(s.ols.r2))
    st_global(pfx + "_ols_ar2", jnum(s.ols.adj_r2))
    st_global(pfx + "_ols_aic", jnum(s.ols.aic))
    st_global(pfx + "_ols_bic", jnum(s.ols.bic))
    for (j = 1; j <= s.k_x; j++) {
        st_global(pfx + "_ols_c" + strofreal(j) + "_name", jstr(s.x_names[j]))
        st_global(pfx + "_ols_c" + strofreal(j) + "_est", jnum(s.ols.coef_mat[j, 1]))
        st_global(pfx + "_ols_c" + strofreal(j) + "_se", jnum(s.ols.coef_mat[j, 2]))
        st_global(pfx + "_ols_c" + strofreal(j) + "_hc1", jnum(s.ols.coef_mat[j, 3]))
        st_global(pfx + "_ols_c" + strofreal(j) + "_t", jnum(s.ols.coef_mat[j, 4]))
        st_global(pfx + "_ols_c" + strofreal(j) + "_p", jnum(s.ols.coef_mat[j, 5]))
    }

    st_global(pfx + "_rm_stat", jnum(s.res_moran.statistic))
    st_global(pfx + "_rm_exp", jnum(s.res_moran.expected))
    st_global(pfx + "_rm_var", jnum(s.res_moran.variance))
    st_global(pfx + "_rm_z", jnum(s.res_moran.z_score))
    st_global(pfx + "_rm_p", jnum(s.res_moran.p_value))

    for (j = 1; j <= 5; j++) {
        st_global(pfx + "_lm" + strofreal(j) + "_s", jnum(s.lm.stat[j]))
        st_global(pfx + "_lm" + strofreal(j) + "_df", jint(s.lm.df[j]))
        st_global(pfx + "_lm" + strofreal(j) + "_p", jnum(s.lm.pval[j]))
    }

    export_mle_block(pfx + "_sar", s.sar, s.x_names, s.sar.durbin_cols)
    export_mle_block(pfx + "_sem", s.sem, s.x_names, s.sem.durbin_cols)
    export_mle_block(pfx + "_sdm", s.sdm, s.x_names, s.sdm.durbin_cols)

    st_global(pfx + "_nt_df", jint(s.nested.df))
    st_global(pfx + "_nt_lrs_s", jnum(s.nested.lr_sdm_sar_stat))
    st_global(pfx + "_nt_lrs_p", jnum(s.nested.lr_sdm_sar_p))
    st_global(pfx + "_nt_lrc_s", jnum(s.nested.lr_cf_stat))
    st_global(pfx + "_nt_lrc_p", jnum(s.nested.lr_cf_p))
    st_global(pfx + "_nt_wd_s", jnum(s.nested.wald_d_stat))
    st_global(pfx + "_nt_wd_p", jnum(s.nested.wald_d_p))

    if (s.has_imp_sar) {
        export_impacts_block(pfx + "_isar", s.imp_sar)
    }
    export_impacts_block(pfx + "_isdm", s.imp_sdm)

    for (j = 1; j <= 11; j++) {
        st_global(pfx + "_tm" + strofreal(j), jnum(s.timings_ms[j]))
    }
}
void sp_split_imp_vec(string scalar s)
{
    real rowvector v
    real scalar j
    v = strtoreal(tokens(subinstr(subinstr(subinstr(s, "[", "", .), "]", "", .), ",", " ", .)))
    for (j = 1; j <= 8; j++) {
        st_global("_ic_" + strofreal(j), jnum(v[j]))
    }
}

G_PROF = make_prof_ctx()
G_LISA_LOCAL = J(0, 1, 0); G_LISA_LAG = J(0, 1, 0); G_LISA_EXP = J(0, 1, 0)
G_LISA_VAR = J(0, 1, 0); G_LISA_Z = J(0, 1, 0); G_LISA_PA = J(0, 1, 0); G_LISA_PP = J(0, 1, 0)
G_GI_STAT = J(0, 1, 0); G_GI_PA = J(0, 1, 0); G_GI_PP = J(0, 1, 0); G_GI_SIG = J(0, 1, 0)
G_Q_LISA_LOCAL = J(0, 1, 0); G_Q_LISA_LAG = J(0, 1, 0); G_Q_LISA_EXP = J(0, 1, 0)
G_Q_LISA_VAR = J(0, 1, 0); G_Q_LISA_Z = J(0, 1, 0); G_Q_LISA_PA = J(0, 1, 0); G_Q_LISA_PP = J(0, 1, 0)
G_Q_GI_STAT = J(0, 1, 0); G_Q_GI_PA = J(0, 1, 0); G_Q_GI_PP = J(0, 1, 0); G_Q_GI_SIG = J(0, 1, 0)

end

// ---------------------------------------------------------------------------
// Stata JSON Serialization Subroutines
// ---------------------------------------------------------------------------

program define write_vec_chunks
    args fh indent key mname is_bool comma
    file write `fh' `"`indent'"`key'": ["'
    mata: sp_prep_vec("`mname'", `is_bool')
    local nc = scalar(_sp_v_chunks)
    forvalues c = 1/`nc' {
        local ch `"${_sp_vc_`c'}"'
        file write `fh' `"`ch'"'
    }
    file write `fh' `"]`comma'"' _n
end

program define write_imp_comp
    args fh indent cname vec_global comma
    mata: sp_split_imp_vec("${`vec_global'}")
    file write `fh' `"`indent'"`cname'": {"' _n
    file write `fh' `"`indent'  "point": ${_ic_1},"' _n
    file write `fh' `"`indent'  "mc_mean": ${_ic_2},"' _n
    file write `fh' `"`indent'  "mc_std_error": ${_ic_3},"' _n
    file write `fh' `"`indent'  "z_stat": ${_ic_4},"' _n
    file write `fh' `"`indent'  "p_value_normal": ${_ic_5},"' _n
    file write `fh' `"`indent'  "p_value_empirical": ${_ic_6},"' _n
    file write `fh' `"`indent'  "ci_lower": ${_ic_7},"' _n
    file write `fh' `"`indent'  "ci_upper": ${_ic_8}"' _n
    file write `fh' `"`indent'}`comma'"' _n
end

program define write_impacts_json
    args fh indent json_key pfx comma
    file write `fh' `"`indent'"`json_key'": {"' _n
    file write `fh' `"`indent'  "model_kind": ${`pfx'_kind},"' _n
    file write `fh' `"`indent'  "draws_accepted": ${`pfx'_acc},"' _n
    file write `fh' `"`indent'  "draws_rejected": ${`pfx'_rej},"' _n
    file write `fh' `"`indent'  "conf_level": ${`pfx'_cl},"' _n
    file write `fh' `"`indent'  "variables": ["' _n
    local nv = ${`pfx'_nv}
    forvalues v = 1/`nv' {
        local vcomma ","
        if `v' == `nv' {
            local vcomma ""
        }
        file write `fh' `"`indent'    {"' _n
        file write `fh' `"`indent'      "name": ${`pfx'_v`v'_name},"' _n
        file write `fh' `"`indent'      "col_index": ${`pfx'_v`v'_col},"' _n
        write_imp_comp `fh' "`indent'      " "direct" "`pfx'_v`v'_dir" ","
        write_imp_comp `fh' "`indent'      " "indirect" "`pfx'_v`v'_ind" ","
        write_imp_comp `fh' "`indent'      " "total" "`pfx'_v`v'_tot" ""
        file write `fh' `"`indent'    }`vcomma'"' _n
    }
    file write `fh' `"`indent'  ]"' _n
    file write `fh' `"`indent'}`comma'"' _n
end

program define write_mle_json
    args fh indent json_key pfx has_full comma
    file write `fh' `"`indent'"`json_key'": {"' _n
    file write `fh' `"`indent'  "kind": ${`pfx'_kind},"' _n
    file write `fh' `"`indent'  "n": ${`pfx'_n},"' _n
    file write `fh' `"`indent'  "k_x": ${`pfx'_kx},"' _n
    file write `fh' `"`indent'  "k_wx": ${`pfx'_kwx},"' _n
    file write `fh' `"`indent'  "spatial_param_name": ${`pfx'_pname},"' _n
    file write `fh' `"`indent'  "spatial_param": ${`pfx'_p},"' _n
    file write `fh' `"`indent'  "spatial_param_se": ${`pfx'_pse},"' _n
    file write `fh' `"`indent'  "spatial_param_z": ${`pfx'_pz},"' _n
    file write `fh' `"`indent'  "spatial_param_p": ${`pfx'_pp},"' _n
    file write `fh' `"`indent'  "betas": ["' _n
    local kx = ${`pfx'_kx}
    forvalues j = 1/`kx' {
        local bcomma ","
        if `j' == `kx' {
            local bcomma ""
        }
        file write `fh' `"`indent'    {"name": ${`pfx'_b_`j'_name}, "estimate": ${`pfx'_b_`j'_est}, "std_error": ${`pfx'_b_`j'_se}, "z_stat": ${`pfx'_b_`j'_z}, "p_value": ${`pfx'_b_`j'_p}}`bcomma'"' _n
    }
    file write `fh' `"`indent'  ],"' _n
    local kwx = ${`pfx'_kwx}
    if `kwx' == 0 {
        file write `fh' `"`indent'  "thetas": [],"' _n
    }
    else {
        file write `fh' `"`indent'  "thetas": ["' _n
        forvalues j = 1/`kwx' {
            local tcomma ","
            if `j' == `kwx' {
                local tcomma ""
            }
            file write `fh' `"`indent'    {"name": ${`pfx'_t_`j'_name}, "estimate": ${`pfx'_t_`j'_est}, "std_error": ${`pfx'_t_`j'_se}, "z_stat": ${`pfx'_t_`j'_z}, "p_value": ${`pfx'_t_`j'_p}}`tcomma'"' _n
        }
        file write `fh' `"`indent'  ],"' _n
    }
    file write `fh' `"`indent'  "sigma2_ml": ${`pfx'_s2ml},"' _n
    file write `fh' `"`indent'  "sigma2_dof": ${`pfx'_s2dof},"' _n
    file write `fh' `"`indent'  "log_lik": ${`pfx'_ll},"' _n
    file write `fh' `"`indent'  "log_lik_ols": ${`pfx'_llols},"' _n
    file write `fh' `"`indent'  "aic": ${`pfx'_aic},"' _n
    file write `fh' `"`indent'  "bic": ${`pfx'_bic},"' _n
    file write `fh' `"`indent'  "lr_vs_ols": {"name": "LR_vs_OLS", "statistic": ${`pfx'_lrs}, "df": 1, "p_value": ${`pfx'_lrp}},"' _n
    file write `fh' `"`indent'  "wald_spatial": {"name": ${`pfx'_wname}, "statistic": ${`pfx'_ws}, "df": 1, "p_value": ${`pfx'_wp}},"' _n
    file write `fh' `"`indent'  "pseudo_r2_nagelkerke": ${`pfx'_r2nag},"' _n
    if `has_full' {
        file write `fh' `"`indent'  "pseudo_r2_corr": ${`pfx'_r2corr},"' _n
        file write `fh' `"`indent'  "pseudo_r2_full": ${`pfx'_r2full},"' _n
    }
    else {
        file write `fh' `"`indent'  "pseudo_r2_corr": ${`pfx'_r2corr},"' _n
    }
    file write `fh' `"`indent'  "iterations": ${`pfx'_iters},"' _n
    file write `fh' `"`indent'  "logdet_evals": ${`pfx'_ldevals}"' _n
    file write `fh' `"`indent'}`comma'"' _n
end

program define write_suite_block
    args fh indent block_key pfx include_arrays is_queen comma
    file write `fh' `"`indent'"`block_key'": {"' _n
    file write `fh' `"`indent'  "n": ${`pfx'_n},"' _n
    file write `fh' `"`indent'  "k_x": ${`pfx'_kx},"' _n
    file write `fh' `"`indent'  "y_column": ${`pfx'_ycol},"' _n
    file write `fh' `"`indent'  "weights_summary": {"' _n
    file write `fh' `"`indent'    "n": ${`pfx'_wn},"' _n
    file write `fh' `"`indent'    "nnz": ${`pfx'_wnnz},"' _n
    file write `fh' `"`indent'    "s0": ${`pfx'_ws0},"' _n
    file write `fh' `"`indent'    "s1": ${`pfx'_ws1},"' _n
    file write `fh' `"`indent'    "s2": ${`pfx'_ws2},"' _n
    file write `fh' `"`indent'    "min_neighbors": ${`pfx'_wmin},"' _n
    file write `fh' `"`indent'    "max_neighbors": ${`pfx'_wmax},"' _n
    file write `fh' `"`indent'    "mean_neighbors": ${`pfx'_wmean},"' _n
    file write `fh' `"`indent'    "island_count": ${`pfx'_wisl},"' _n
    file write `fh' `"`indent'    "is_symmetric": ${`pfx'_wsym},"' _n
    file write `fh' `"`indent'    "is_row_standardized": ${`pfx'_wrstd},"' _n
    file write `fh' `"`indent'    "source": ${`pfx'_wsrc}"' _n
    file write `fh' `"`indent'  },"' _n
    file write `fh' `"`indent'  "spectral_bounds": {"' _n
    file write `fh' `"`indent'    "omega_min": ${`pfx'_somin},"' _n
    file write `fh' `"`indent'    "omega_max": ${`pfx'_somax},"' _n
    file write `fh' `"`indent'    "rho_min": ${`pfx'_srmin},"' _n
    file write `fh' `"`indent'    "rho_max": ${`pfx'_srmax},"' _n
    file write `fh' `"`indent'    "is_exact": ${`pfx'_sexact}"' _n
    file write `fh' `"`indent'  },"' _n
    foreach gkey in moran_i geary_c {
        local gp "`pfx'_mi"
        if "`gkey'" == "geary_c" {
            local gp "`pfx'_gc"
        }
        file write `fh' `"`indent'  "`gkey'": {"' _n
        file write `fh' `"`indent'    "statistic": ${`gp'_stat},"' _n
        file write `fh' `"`indent'    "expected": ${`gp'_exp},"' _n
        file write `fh' `"`indent'    "var_normality": ${`gp'_vn},"' _n
        file write `fh' `"`indent'    "var_randomization": ${`gp'_vr},"' _n
        file write `fh' `"`indent'    "z_normality": ${`gp'_zn},"' _n
        file write `fh' `"`indent'    "z_randomization": ${`gp'_zr},"' _n
        file write `fh' `"`indent'    "p_normality": ${`gp'_pn},"' _n
        file write `fh' `"`indent'    "p_randomization": ${`gp'_pr},"' _n
        file write `fh' `"`indent'    "kurtosis_b2": ${`gp'_b2},"' _n
        file write `fh' `"`indent'    "permutation": {"' _n
        file write `fh' `"`indent'      "permutations": ${`gp'_pm},"' _n
        file write `fh' `"`indent'      "mean": ${`gp'_pmean},"' _n
        file write `fh' `"`indent'      "std_dev": ${`gp'_psd},"' _n
        file write `fh' `"`indent'      "z_score": ${`gp'_pz},"' _n
        file write `fh' `"`indent'      "p_value_one_sided": ${`gp'_pp1},"' _n
        file write `fh' `"`indent'      "p_value_two_sided": ${`gp'_pp2},"' _n
        file write `fh' `"`indent'      "count_ge": ${`gp'_pcge},"' _n
        file write `fh' `"`indent'      "count_le": ${`gp'_pcle}"' _n
        file write `fh' `"`indent'    }"' _n
        file write `fh' `"`indent'  },"' _n
    }

    file write `fh' `"`indent'  "lisa": {"' _n
    file write `fh' `"`indent'    "global_i_check": ${`pfx'_lisa_g},"' _n
    local lcomma ""
    if `include_arrays' {
        local lcomma ","
    }
    file write `fh' `"`indent'    "quadrant_counts": {"HighHigh": ${`pfx'_lisa_hh}, "LowLow": ${`pfx'_lisa_ll}, "HighLow": ${`pfx'_lisa_hl}, "LowHigh": ${`pfx'_lisa_lh}, "NotSignificant": ${`pfx'_lisa_ns}}`lcomma'"' _n
    if `include_arrays' {
        if `is_queen' {
            write_vec_chunks `fh' "`indent'    " "local_i" "G_Q_LISA_LOCAL" 0 ","
            write_vec_chunks `fh' "`indent'    " "spatial_lag" "G_Q_LISA_LAG" 0 ","
            write_vec_chunks `fh' "`indent'    " "expected" "G_Q_LISA_EXP" 0 ","
            write_vec_chunks `fh' "`indent'    " "variance" "G_Q_LISA_VAR" 0 ","
            write_vec_chunks `fh' "`indent'    " "z_score" "G_Q_LISA_Z" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_analytical" "G_Q_LISA_PA" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_permutation_two_sided" "G_Q_LISA_PP" 0 ""
        }
        else {
            write_vec_chunks `fh' "`indent'    " "local_i" "G_LISA_LOCAL" 0 ","
            write_vec_chunks `fh' "`indent'    " "spatial_lag" "G_LISA_LAG" 0 ","
            write_vec_chunks `fh' "`indent'    " "expected" "G_LISA_EXP" 0 ","
            write_vec_chunks `fh' "`indent'    " "variance" "G_LISA_VAR" 0 ","
            write_vec_chunks `fh' "`indent'    " "z_score" "G_LISA_Z" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_analytical" "G_LISA_PA" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_permutation_two_sided" "G_LISA_PP" 0 ""
        }
    }
    file write `fh' `"`indent'  },"' _n

    file write `fh' `"`indent'  "getis_ord_gi_star": {"' _n
    file write `fh' `"`indent'    "star": ${`pfx'_gi_star},"' _n
    file write `fh' `"`indent'    "hotspots": ${`pfx'_gi_hot},"' _n
    file write `fh' `"`indent'    "coldspots": ${`pfx'_gi_cold},"' _n
    file write `fh' `"`indent'    "min_z": ${`pfx'_gi_minz},"' _n
    file write `fh' `"`indent'    "max_z": ${`pfx'_gi_maxz}`lcomma'"' _n
    if `include_arrays' {
        if `is_queen' {
            write_vec_chunks `fh' "`indent'    " "statistics" "G_Q_GI_STAT" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_analytical" "G_Q_GI_PA" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_permutation_two_sided" "G_Q_GI_PP" 0 ","
            write_vec_chunks `fh' "`indent'    " "is_significant" "G_Q_GI_SIG" 1 ""
        }
        else {
            write_vec_chunks `fh' "`indent'    " "statistics" "G_GI_STAT" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_analytical" "G_GI_PA" 0 ","
            write_vec_chunks `fh' "`indent'    " "p_permutation_two_sided" "G_GI_PP" 0 ","
            write_vec_chunks `fh' "`indent'    " "is_significant" "G_GI_SIG" 1 ""
        }
    }
    file write `fh' `"`indent'  },"' _n

    file write `fh' `"`indent'  "ols": {"' _n
    file write `fh' `"`indent'    "coefficients": ["' _n
    local kx = ${`pfx'_kx}
    forvalues j = 1/`kx' {
        local ccomma ","
        if `j' == `kx' {
            local ccomma ""
        }
        file write `fh' `"`indent'      {"name": ${`pfx'_ols_c`j'_name}, "estimate": ${`pfx'_ols_c`j'_est}, "std_error": ${`pfx'_ols_c`j'_se}, "hc1_std_error": ${`pfx'_ols_c`j'_hc1}, "t_stat": ${`pfx'_ols_c`j'_t}, "p_value": ${`pfx'_ols_c`j'_p}}`ccomma'"' _n
    }
    file write `fh' `"`indent'    ],"' _n
    file write `fh' `"`indent'    "sse": ${`pfx'_ols_sse},"' _n
    file write `fh' `"`indent'    "sigma2_ml": ${`pfx'_ols_s2ml},"' _n
    file write `fh' `"`indent'    "sigma2_dof": ${`pfx'_ols_s2dof},"' _n
    file write `fh' `"`indent'    "log_lik": ${`pfx'_ols_ll},"' _n
    file write `fh' `"`indent'    "r2": ${`pfx'_ols_r2},"' _n
    file write `fh' `"`indent'    "adj_r2": ${`pfx'_ols_ar2},"' _n
    file write `fh' `"`indent'    "aic": ${`pfx'_ols_aic},"' _n
    file write `fh' `"`indent'    "bic": ${`pfx'_ols_bic}"' _n
    file write `fh' `"`indent'  },"' _n

    file write `fh' `"`indent'  "ols_residual_moran": {"statistic": ${`pfx'_rm_stat}, "expected": ${`pfx'_rm_exp}, "variance": ${`pfx'_rm_var}, "z_score": ${`pfx'_rm_z}, "p_value": ${`pfx'_rm_p}},"' _n

    file write `fh' `"`indent'  "anselin_lm": {"' _n
    file write `fh' `"`indent'    "lm_error": {"name": "LM_error", "statistic": ${`pfx'_lm1_s}, "df": ${`pfx'_lm1_df}, "p_value": ${`pfx'_lm1_p}},"' _n
    file write `fh' `"`indent'    "lm_lag": {"name": "LM_lag", "statistic": ${`pfx'_lm2_s}, "df": ${`pfx'_lm2_df}, "p_value": ${`pfx'_lm2_p}},"' _n
    file write `fh' `"`indent'    "rlm_error": {"name": "RLM_error", "statistic": ${`pfx'_lm3_s}, "df": ${`pfx'_lm3_df}, "p_value": ${`pfx'_lm3_p}},"' _n
    file write `fh' `"`indent'    "rlm_lag": {"name": "RLM_lag", "statistic": ${`pfx'_lm4_s}, "df": ${`pfx'_lm4_df}, "p_value": ${`pfx'_lm4_p}},"' _n
    file write `fh' `"`indent'    "lm_sarma": {"name": "LM_sarma", "statistic": ${`pfx'_lm5_s}, "df": ${`pfx'_lm5_df}, "p_value": ${`pfx'_lm5_p}}"' _n
    file write `fh' `"`indent'  },"' _n

    write_mle_json `fh' "`indent'  " "sar" "`pfx'_sar" 1 ","
    write_mle_json `fh' "`indent'  " "sem" "`pfx'_sem" 0 ","
    write_mle_json `fh' "`indent'  " "sdm" "`pfx'_sdm" 1 ","

    file write `fh' `"`indent'  "nested_tests": {"' _n
    file write `fh' `"`indent'    "lr_sdm_vs_sar": {"name": "LR_SDM_vs_SAR", "statistic": ${`pfx'_nt_lrs_s}, "df": ${`pfx'_nt_df}, "p_value": ${`pfx'_nt_lrs_p}},"' _n
    file write `fh' `"`indent'    "lr_common_factor": {"name": "LR_common_factor", "statistic": ${`pfx'_nt_lrc_s}, "df": ${`pfx'_nt_df}, "p_value": ${`pfx'_nt_lrc_p}},"' _n
    file write `fh' `"`indent'    "wald_durbin": {"name": "Wald_durbin", "statistic": ${`pfx'_nt_wd_s}, "df": ${`pfx'_nt_df}, "p_value": ${`pfx'_nt_wd_p}}"' _n
    file write `fh' `"`indent'  },"' _n

    if `include_arrays' {
        write_impacts_json `fh' "`indent'  " "impacts_sar" "`pfx'_isar" ","
    }
    write_impacts_json `fh' "`indent'  " "impacts_sdm" "`pfx'_isdm" ","

    file write `fh' `"`indent'  "timings_ms": {"' _n
    file write `fh' `"`indent'    "weights_ms": ${`pfx'_tm1},"' _n
    file write `fh' `"`indent'    "moran_ms": ${`pfx'_tm2},"' _n
    file write `fh' `"`indent'    "geary_ms": ${`pfx'_tm3},"' _n
    file write `fh' `"`indent'    "lisa_ms": ${`pfx'_tm4},"' _n
    file write `fh' `"`indent'    "getis_ord_ms": ${`pfx'_tm5},"' _n
    file write `fh' `"`indent'    "anselin_lm_ms": ${`pfx'_tm6},"' _n
    file write `fh' `"`indent'    "sar_mle_ms": ${`pfx'_tm7},"' _n
    file write `fh' `"`indent'    "sem_mle_ms": ${`pfx'_tm8},"' _n
    file write `fh' `"`indent'    "sdm_mle_ms": ${`pfx'_tm9},"' _n
    file write `fh' `"`indent'    "impacts_ms": ${`pfx'_tm10},"' _n
    file write `fh' `"`indent'    "total_ms": ${`pfx'_tm11}"' _n
    file write `fh' `"`indent'  }"' _n
    file write `fh' `"`indent'}`comma'"' _n
end

// ---------------------------------------------------------------------------
// 1. Parity Suite on benchmarks/data/parity.csv (n=400, k=6 Haversine & 20x20 Queen)
// ---------------------------------------------------------------------------
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        cd ".."
    }
}

timer on 1
import delimited using "benchmarks/data/parity.csv", clear asdouble varnames(1) case(preserve)
mata:
_p_y = st_data(., "y")
_p_X = J(rows(_p_y), 1, 1.0), st_data(., ("x1", "x2", "x3", "x4", "x5", "x6"))
_p_xnames = ("intercept" \ "x1" \ "x2" \ "x3" \ "x4" \ "x5" \ "x6")
_p_lat = st_data(., "lat")
_p_lon = st_data(., "lon")
_p_res = run_spatial_suite(_p_y, _p_X, _p_xnames, "y", _p_lat, _p_lon, "haversine", 6, 0, 0, "queen", 999, 1000, 1, 1, 0)
export_suite_globals("SP_P", _p_res, 1, 0)
end
timer off 1
quietly timer list 1
mata: st_global("SP_PARITY_MS", jnum(st_numscalar("r(t1)") * 1000.0))

// Parity Queen 20x20
timer clear 4
timer on 4
mata:
_q_res = run_spatial_suite(_p_y, _p_X, _p_xnames, "y", _p_lat, _p_lon, "haversine", 6, 20, 20, "queen", 999, 1000, 1, 1, 0)
export_suite_globals("SP_Q", _q_res, 1, 1)
end
timer off 4
quietly timer list 4
mata: st_global("SP_QUEEN_MS", jnum(st_numscalar("r(t4)") * 1000.0))

// Built-in Stata cross-checks on parity.csv (regress + spmatrix + spregress, ml + estat impact)
quietly regress y x1 x2 x3 x4 x5 x6
mata: st_global("SP_CHK_OLS_LL", jnum(st_numscalar("e(ll)")))
mata: st_global("SP_CHK_OLS_R2", jnum(st_numscalar("e(r2)")))
scalar _sp_tmp = _b[x1]
mata: st_global("SP_CHK_OLS_B1", jnum(st_numscalar("_sp_tmp")))
scalar _sp_tmp = _b[_cons]
mata: st_global("SP_CHK_OLS_B0", jnum(st_numscalar("_sp_tmp")))

quietly regress y x1 x2 x3 x4 x5 x6, vce(robust)
scalar _sp_tmp = _se[x1]
mata: st_global("SP_CHK_OLS_HC1", jnum(st_numscalar("_sp_tmp")))

gen long _sp_id = _n
quietly spset _sp_id
mata: _sp_id_vec = st_data(., "_ID")
mata: _sp_W_mat = _p_res.w.W
spmatrix spfrommata W_sp_parity = _sp_W_mat _sp_id_vec, replace

quietly spregress y x1 x2 x3 x4 x5 x6, ml dvarlag(W_sp_parity)
mata: st_global("SP_CHK_SAR_LL", jnum(st_numscalar("e(ll)")))
scalar _sp_tmp = _b[W_sp_parity:y]
mata: st_global("SP_CHK_SAR_RHO", jnum(st_numscalar("_sp_tmp")))
quietly estat impact
mata: st_global("SP_CHK_SAR_DIR1", jnum(st_matrix("r(b_direct)")[1, 1]))
mata: st_global("SP_CHK_SAR_IND1", jnum(st_matrix("r(b_indirect)")[1, 1]))
mata: st_global("SP_CHK_SAR_TOT1", jnum(st_matrix("r(b_total)")[1, 1]))

quietly spregress y x1 x2 x3 x4 x5 x6, ml errorlag(W_sp_parity)
mata: st_global("SP_CHK_SEM_LL", jnum(st_numscalar("e(ll)")))
scalar _sp_tmp = _b[W_sp_parity:e.y]
mata: st_global("SP_CHK_SEM_LAM", jnum(st_numscalar("_sp_tmp")))

quietly spregress y x1 x2 x3 x4 x5 x6, ml dvarlag(W_sp_parity) ivarlag(W_sp_parity: x1 x2 x3 x4 x5 x6)
mata: st_global("SP_CHK_SDM_LL", jnum(st_numscalar("e(ll)")))
scalar _sp_tmp = _b[W_sp_parity:y]
mata: st_global("SP_CHK_SDM_RHO", jnum(st_numscalar("_sp_tmp")))

// ---------------------------------------------------------------------------
// 2. Scale Benchmark on benchmarks/data/scale.csv (n=3,108, k=6, p=6, 9,999 perms)
// ---------------------------------------------------------------------------
timer clear 3
timer on 3
import delimited using "benchmarks/data/scale.csv", clear asdouble varnames(1) case(preserve)
timer off 3
quietly timer list 3
mata: _s_io_ms = st_numscalar("r(t3)") * 1000.0
mata: st_global("SP_SCALE_IO_MS", jnum(_s_io_ms))

mata:
_s_y = st_data(., "y")
_s_X = J(rows(_s_y), 1, 1.0), st_data(., ("x1", "x2", "x3", "x4", "x5", "x6"))
_s_xnames = ("intercept" \ "x1" \ "x2" \ "x3" \ "x4" \ "x5" \ "x6")
_s_lat = st_data(., "lat")
_s_lon = st_data(., "lon")
_s_runs_ms = J(1, 0, 0)
_s_comp_ms = J(1, 0, 0)
_s_stages = J(11, 0, 0)
_s_total_ms = 0.0
st_global("SP_SCALE_NOTE", "")
end

forvalues r = 1/3 {
    timer clear 2
    timer on 2
    mata: _s_res = run_spatial_suite(_s_y, _s_X, _s_xnames, "y", _s_lat, _s_lon, "haversine", 6, 0, 0, "queen", 9999, 1000, 0, 0, 1)
    timer off 2
    quietly timer list 2
    mata: _r_ms = st_numscalar("r(t2)") * 1000.0
    mata: _s_runs_ms = (_s_runs_ms, _r_ms)
    mata: _s_comp_ms = (_s_comp_ms, _s_res.timings_ms[11])
    mata: _s_stages = (_s_stages, _s_res.timings_ms)
    mata: _s_total_ms = _s_total_ms + _r_ms
    mata: st_numscalar("_sp_stop_scale", (`r' == 1 & _r_ms > 22000.0) | (`r' < 3 & (_s_total_ms + _r_ms) > 52000.0))
    if scalar(_sp_stop_scale) == 1 {
        if `r' == 1 {
            global SP_SCALE_NOTE "Capped to 1 of 3 iterations on full scale.csv (n=3,108, k=6, p=6, 9,999 perms) because single pass exceeded 22s (keeping total Stata runtime <60s)"
        }
        else {
            global SP_SCALE_NOTE "Capped to `r' of 3 iterations on full scale.csv (n=3,108, k=6, p=6, 9,999 perms) to stay under 60s timeout"
        }
        continue, break
    }
}

mata:
export_suite_globals("SP_S", _s_res, 0, 0)
st_global("SP_SCALE_MS_MEDIAN", jnum(median_row(_s_runs_ms)))
st_global("SP_SCALE_COMP_MEDIAN", jnum(median_row(_s_comp_ms)))
st_global("SP_SCALE_COLD_MS", jnum(_s_io_ms + _s_runs_ms[1]))
st_global("SP_SCALE_RUNS_JSON", jnum_vec_inline(_s_runs_ms))
st_global("SP_SCALE_N", jint(_s_res.n))
st_global("SP_SCALE_P", jint(6))
for (_j = 1; _j <= 11; _j++) {
    st_global("SP_S_STG" + strofreal(_j), jnum(median_row(_s_stages[_j, .])))
}
st_global("SP_SK_MI", jnum(_s_res.mi.statistic))
st_global("SP_SK_GC", jnum(_s_res.gc.statistic))
st_global("SP_SK_SAR_RHO", jnum(_s_res.sar.param))
st_global("SP_SK_SAR_SE", jnum(_s_res.sar.param_se))
st_global("SP_SK_SAR_LL", jnum(_s_res.sar.log_lik))
st_global("SP_SK_SAR_S2", jnum(_s_res.sar.sigma2_ml))
st_global("SP_SK_SEM_LAM", jnum(_s_res.sem.param))
st_global("SP_SK_SEM_SE", jnum(_s_res.sem.param_se))
st_global("SP_SK_SEM_LL", jnum(_s_res.sem.log_lik))
st_global("SP_SK_SDM_RHO", jnum(_s_res.sdm.param))
st_global("SP_SK_SDM_SE", jnum(_s_res.sdm.param_se))
st_global("SP_SK_SDM_LL", jnum(_s_res.sdm.log_lik))
end

// ---------------------------------------------------------------------------
// 3. Write Valid JSON via Stata `file open` / `file write`
// ---------------------------------------------------------------------------
local stata_ver "`c(stata_version)'"
local scale_note `"$SP_SCALE_NOTE"'

quietly {
file open fh using "benchmarks/stata_results.json", write replace
file write fh "{" _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": "`stata_ver'","' _n
file write fh `"  "seed": 42,"' _n
write_suite_block fh "  " "parity_metrics" "SP_P" 1 0 ","
write_suite_block fh "  " "parity_queen_metrics" "SP_Q" 1 1 ","
file write fh `"  "parity_ms": $SP_PARITY_MS,"' _n
file write fh `"  "parity_compute_ms": $SP_P_tm11,"' _n
file write fh `"  "parity_queen_ms": $SP_QUEEN_MS,"' _n
file write fh `"  "parity_n": 400,"' _n
file write fh `"  "parity_p": 6,"' _n
file write fh `"  "scale_ms_median": $SP_SCALE_MS_MEDIAN,"' _n
file write fh `"  "scale_runs_ms": $SP_SCALE_RUNS_JSON,"' _n
file write fh `"  "scale_io_load_ms": $SP_SCALE_IO_MS,"' _n
file write fh `"  "scale_cold_end_to_end_ms": $SP_SCALE_COLD_MS,"' _n
file write fh `"  "scale_compute_ms_median": $SP_SCALE_COMP_MEDIAN,"' _n
file write fh `"  "scale_n": $SP_SCALE_N,"' _n
file write fh `"  "scale_p": $SP_SCALE_P,"' _n
if `"`scale_note'"' != "" {
    file write fh `"  "scale_note": "`scale_note'","' _n
}
file write fh `"  "scale_stage_median_ms": {"' _n
file write fh `"    "weights_ms": $SP_S_STG1,"' _n
file write fh `"    "moran_ms": $SP_S_STG2,"' _n
file write fh `"    "geary_ms": $SP_S_STG3,"' _n
file write fh `"    "lisa_ms": $SP_S_STG4,"' _n
file write fh `"    "getis_ord_ms": $SP_S_STG5,"' _n
file write fh `"    "anselin_lm_ms": $SP_S_STG6,"' _n
file write fh `"    "sar_mle_ms": $SP_S_STG7,"' _n
file write fh `"    "sem_mle_ms": $SP_S_STG8,"' _n
file write fh `"    "sdm_mle_ms": $SP_S_STG9,"' _n
file write fh `"    "impacts_ms": $SP_S_STG10,"' _n
file write fh `"    "total_ms": $SP_S_STG11"' _n
file write fh "  }," _n
file write fh `"  "scale_key_estimates": {"' _n
file write fh `"    "moran_i": $SP_SK_MI,"' _n
file write fh `"    "geary_c": $SP_SK_GC,"' _n
file write fh `"    "sar_rho": $SP_SK_SAR_RHO,"' _n
file write fh `"    "sar_rho_se": $SP_SK_SAR_SE,"' _n
file write fh `"    "sar_log_lik": $SP_SK_SAR_LL,"' _n
file write fh `"    "sar_sigma2_ml": $SP_SK_SAR_S2,"' _n
file write fh `"    "sem_lambda": $SP_SK_SEM_LAM,"' _n
file write fh `"    "sem_lambda_se": $SP_SK_SEM_SE,"' _n
file write fh `"    "sem_log_lik": $SP_SK_SEM_LL,"' _n
file write fh `"    "sdm_rho": $SP_SK_SDM_RHO,"' _n
file write fh `"    "sdm_rho_se": $SP_SK_SDM_SE,"' _n
file write fh `"    "sdm_log_lik": $SP_SK_SDM_LL"' _n
file write fh "  }," _n
file write fh `"  "stata_builtin_checks": {"' _n
file write fh `"    "regress_log_lik": $SP_CHK_OLS_LL,"' _n
file write fh `"    "regress_r2": $SP_CHK_OLS_R2,"' _n
file write fh `"    "regress_b0": $SP_CHK_OLS_B0,"' _n
file write fh `"    "regress_b1": $SP_CHK_OLS_B1,"' _n
file write fh `"    "regress_hc1_se1": $SP_CHK_OLS_HC1,"' _n
file write fh `"    "spregress_sar_rho": $SP_CHK_SAR_RHO,"' _n
file write fh `"    "spregress_sar_log_lik": $SP_CHK_SAR_LL,"' _n
file write fh `"    "spregress_sar_direct_x1": $SP_CHK_SAR_DIR1,"' _n
file write fh `"    "spregress_sar_indirect_x1": $SP_CHK_SAR_IND1,"' _n
file write fh `"    "spregress_sar_total_x1": $SP_CHK_SAR_TOT1,"' _n
file write fh `"    "spregress_sem_lambda": $SP_CHK_SEM_LAM,"' _n
file write fh `"    "spregress_sem_log_lik": $SP_CHK_SEM_LL,"' _n
file write fh `"    "spregress_sdm_rho": $SP_CHK_SDM_RHO,"' _n
file write fh `"    "spregress_sdm_log_lik": $SP_CHK_SDM_LL"' _n
file write fh "  }" _n
file write fh "}" _n
file close fh
}

display "STATA_DONE parity_ms=$SP_PARITY_MS parity_queen_ms=$SP_QUEEN_MS scale_ms_median=$SP_SCALE_MS_MEDIAN"
macro drop SP_* _sp_* _ic_*
exit, clear
