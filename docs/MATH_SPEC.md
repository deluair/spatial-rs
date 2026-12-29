# Mathematical Specification — `spatial-rs`

This document specifies the exact mathematical formulations, numerical algorithms, degrees-of-freedom conventions, edge-case rules, computational complexities, and parity targets implemented in `spatial-core`. Every estimator is designed for strict IEEE-754 `f64` accuracy using zero external crates (`std` only) and deterministic multi-core parallelism via `std::thread::scope`.

---

## 1. Notation, Dimensions, and Global Conventions

Let $n \in \mathbb{Z}_{\ge 1}$ denote the number of spatial units (counties, Census tracts, or lattice cells).

| Symbol | Dimension | Definition |
|---|---|---|
| $y$ | $\mathbb{R}^{n}$ | Dependent variable (response vector) |
| $X$ | $\mathbb{R}^{n \times k}$ | Design matrix of $k < n$ linearly independent regressors (typically with column 0 equal to $\mathbf{1}_n$) |
| $X^*$ | $\mathbb{R}^{n \times k^*}$ | Submatrix of $k^* \le k$ non-constant covariates of $X$ used for spatially lagged regressors $W X^*$ in SDM |
| $W$ | $\mathbb{R}^{n \times n}$ | Sparse spatial weights matrix in Compressed Sparse Row (CSR) format, with zero diagonal ($w_{ii} = 0$) |
| $\mathrm{nnz}$ | $\mathbb{Z}_{\ge 0}$ | Number of structurally stored nonzero entries of $W$ |
| $\mathbf{1}_n$ | $\mathbb{R}^{n}$ | Column vector of ones |
| $I_n$ | $\mathbb{R}^{n \times n}$ | $n \times n$ identity matrix |
| $A(\rho)$ | $\mathbb{R}^{n \times n}$ | Spatial autoregressive filter $I_n - \rho W$ |
| $B(\lambda)$ | $\mathbb{R}^{n \times n}$ | Spatial error filter $I_n - \lambda W$ |
| $\omega_{\min}, \omega_{\max}$ | $\mathbb{R}$ | Most negative and most positive real eigenvalues of $W$ |
| $z$ | $\mathbb{R}^{n}$ | Mean-centered vector $z_i = y_i - \bar{y}$, where $\bar{y} = \frac{1}{n}\sum_{i=1}^n y_i$ |
| $m_2, m_4, b_2$ | $\mathbb{R}$ | Population central moments $m_2 = \frac{1}{n}\sum_i z_i^2$, $m_4 = \frac{1}{n}\sum_i z_i^4$, kurtosis $b_2 = m_4 / m_2^2$ |

All inputs are validated for finiteness (`!val.is_finite()` triggers `SpatialError::NonFiniteInput`). All summations of moments and inner products use compensated Kahan/Neumaier summation or Welford's one-pass algorithm to prevent catastrophic cancellation.

---

## 2. CSR Sparse Spatial Weights Matrix $W$

### 2.1 Storage Layout and Canonical Invariants

$W \in \mathbb{R}^{n \times n}$ is stored in Compressed Sparse Row (CSR) format:
- `row_ptr`: length $n + 1$ with `row_ptr[0] == 0`, `row_ptr[n] == nnz`, monotone non-decreasing.
- `col_idx`: length $\mathrm{nnz}$, strictly ascending within each row slice `row_ptr[i]..row_ptr[i+1]`.
- `values`: length $\mathrm{nnz}$, finite `f64` weights (non-negative for standard spatial weights).
- **Zero diagonal**: $w_{ii} = 0$ for all $i \in \{0, \dots, n-1\}$ (self-inclusive weights for Getis-Ord $G_i^*$ are formed logically via $W^*$ without mutating $W$).

Row sums and column sums are defined by:
$$w_{i\cdot} = \sum_{j=1}^n w_{ij}, \qquad w_{\cdot i} = \sum_{j=1}^n w_{ji}$$

The three Cliff-Ord (1981) global weight invariants are computed in $O(\mathrm{nnz} \log d_{\max})$ using binary search on CSR rows (or $O(\mathrm{nnz})$ via CSR+CSC transpose):
$$S_0 = \sum_{i=1}^n \sum_{j=1}^n w_{ij}$$
$$S_1 = \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n (w_{ij} + w_{ji})^2 = \sum_{i=1}^n \sum_{j=1}^n w_{ij}^2 + \sum_{i=1}^n \sum_{j=1}^n w_{ij} w_{ji} = \operatorname{tr}(W^\top W + W^2)$$
$$S_2 = \sum_{i=1}^n (w_{i\cdot} + w_{\cdot i})^2$$

Notice the exact identity $S_1 \equiv \operatorname{tr}(W^\top W + W^2) = T$, which holds for both symmetric and asymmetric $W$.

### 2.2 Graph Construction Rules

#### 2.2.1 $k$-Nearest Neighbors ($k$-NN)
Given coordinates $\{c_i\}_{i=0}^{n-1}$ with $1 \le k < n$:
- **Euclidean metric** ($c_i \in \mathbb{R}^d$, $d \ge 1$):
  $$d_E(i, j) = \sqrt{\sum_{r=1}^d (c_{ir} - c_{jr})^2}$$
- **Great-circle Haversine metric** (WGS-84 mean Earth radius $R_\oplus = 6371.0088\text{ km}$, coordinates $(\phi_i, \lambda_i)$ in decimal degrees converted to radians):
  $$d_H(i, j) = 2 R_\oplus \arcsin\!\left(\min\!\left(1, \sqrt{\sin^2\!\left(\frac{\phi_j - \phi_i}{2}\right) + \cos\phi_i \cos\phi_j \sin^2\!\left(\frac{\lambda_j - \lambda_i}{2}\right)}\right)\right)$$
- **Deterministic tie-breaking**: Neighbors $j \neq i$ are ordered lexicographically by `(d(i, j), j)` using IEEE-754 total order (`f64::total_cmp`), selecting the first $k$ indices.
- **Asymmetry property**: $j \in N_k(i)$ does **not** imply $i \in N_k(j)$; consequently, $k$-NN weight matrices are generally asymmetric ($W \neq W^\top$) and cannot be similarity-transformed to symmetric matrices. Exact Sparse LU log-determinants (Section 5.1) are therefore mandatory for $k$-NN MLE.

#### 2.2.2 Queen and Rook Contiguity
Given either:
1. **Regular $R \times C$ lattice** ($n = R C$, row-major index $i = r C + c$):
   - **Rook**: neighbors $(r \pm 1, c)$ and $(r, c \pm 1)$ within bounds ($\le 4$ neighbors).
   - **Queen**: Rook neighbors plus diagonals $(r \pm 1, c \pm 1)$ within bounds ($\le 8$ neighbors).
2. **General polygon geometry** (each unit $i$ represented by one or more closed rings of 2D vertices $\{(x_{i,m}, y_{i,m})\}$ with snap tolerance $\tau \ge 0$):
   - **Queen contiguity**: $\tilde{w}_{ij} = 1$ ($i \neq j$) iff polygons $i$ and $j$ share at least one boundary vertex within tolerance $\tau$ (spatial hash grid quantization at scale $\tau$ or exact vertex matching when $\tau = 0$), or have intersecting boundary segments.
   - **Rook contiguity**: $\tilde{w}_{ij} = 1$ ($i \neq j$) iff polygons $i$ and $j$ share at least one boundary edge segment of length $> \tau$ (an unordered undirected edge pair $\{u, v\}$ or collinear overlapping segment of positive length).
   - Contiguity graphs are inherently symmetric ($\tilde{W} = \tilde{W}^\top$). After row-normalization, $W = D^{-1}\tilde{W}$ is similarity-equivalent to the symmetric matrix $D^{-1/2} \tilde{W} D^{-1/2}$, where $D = \operatorname{diag}(r_1, \dots, r_n)$ and $r_i = \sum_j \tilde{w}_{ij} > 0$.

#### 2.2.3 Distance-Band and Inverse-Distance Weights
- **Fixed distance band** $(d_{\min}, d_{\max}]$: $\tilde{w}_{ij} = 1$ iff $i \neq j$ and $d_{\min} < d(i,j) \le d_{\max}$.
- **Inverse-distance decay**: $\tilde{w}_{ij} = d(i, j)^{-\alpha}$ ($\alpha > 0$) for $0 < d(i,j) \le d_{\max}$ (with explicit error `ZeroDistance` if $d(i, j) = 0$ for $i \neq j$).

### 2.3 Weight Standardization Schemes

Given raw non-negative weights $\tilde{W}$ with row sums $r_i = \sum_j \tilde{w}_{ij}$:

| Style | Formula | Properties |
|---|---|---|
| **Row (`W`, default)** | $w_{ij} = \tilde{w}_{ij} / r_i$ (if $r_i > 0$) | $w_{i\cdot} = 1$ for non-islands; $S_0 = n_{\text{active}}$; $\omega_{\max} = 1$ (no islands) |
| **Binary (`B`)** | $w_{ij} = \mathbb{I}(\tilde{w}_{ij} > 0)$ | Preserves symmetry of contiguity graphs |
| **GlobalSum (`C`)** | $w_{ij} = \frac{n}{\tilde{S}_0} \tilde{w}_{ij}$ | $S_0 = n$; preserves symmetry |
| **VarianceStabilizing (`S`)** | $q_i = \sqrt{\sum_j \tilde{w}_{ij}^2}$, $v_{ij} = \tilde{w}_{ij} / q_i$, $w_{ij} = \frac{n}{\sum_{a,b} v_{ab}} v_{ij}$ | Tiefelsdorf, Griffith & Boots (1999); $S_0 = n$ |
| **DoublyStochastic (`DS`)** | Iterative Sinkhorn-Knopp scaling $D_r \tilde{W} D_c$ until $\max_i |w_{i\cdot} - 1| + \max_j |w_{\cdot j} - 1| \le 10^{-12}$ | $w_{i\cdot} = w_{\cdot i} = 1$, $S_0 = n$ (requires total support) |

**Island Policy**: Units with $r_i = 0$ (zero neighbors) are handled strictly via `IslandPolicy`:
- `IslandPolicy::Reject` (default): returns `SpatialError::IslandDetected { indices }`.
- `IslandPolicy::ZeroRow`: retains row $i$ as all zeros ($w_{i\cdot} = 0$); $S_0$, local statistics, and spectral bounds adjust accordingly (noting that $W \mathbf{1}_n \neq \mathbf{1}_n$ when islands exist, so Section 7 uses the general two-solve total-impact formula).

### 2.4 Spectral Domain Bounds $[\omega_{\min}, \omega_{\max}]$

For $A(\rho) = I_n - \rho W$ to remain nonsingular and continuously connected to $I_n$ ($\det A(0) = 1 > 0$), $\rho$ must lie strictly inside the open interval between the reciprocals of the extreme **real** eigenvalues of $W$:
$$\rho \in \left(\frac{1}{\omega_{\min}}, \; \frac{1}{\omega_{\max}}\right)$$
where $\omega_{\min} < 0 < \omega_{\max}$ (since $\operatorname{tr}(W) = \sum_{i=1}^n \mu_i = 0$ and $W \neq 0$, $W$ has both positive and negative real parts, and for non-negative irreducible $W$ Perron-Frobenius guarantees a positive real dominant eigenvalue $\omega_{\max} = \rho_{\text{spec}}(W) > 0$).

**Why complex eigenvalues of asymmetric $W$ do not shrink the real domain**: Since $W \in \mathbb{R}^{n \times n}$ is real, any non-real eigenvalue $\mu = a + b\mathrm{i}$ ($b \neq 0$) appears with its complex conjugate $\bar{\mu} = a - b\mathrm{i}$, contributing the strictly positive real factor
$$(1 - \rho \mu)(1 - \rho \bar{\mu}) = (1 - \rho a)^2 + (\rho b)^2 > 0 \qquad \forall \rho \in \mathbb{R}.$$
Hence $\det(I_n - \rho W) = 0$ for real $\rho$ occurs if and only if $\rho = \omega^{-1}$ for a real eigenvalue $\omega \neq 0$ (LeSage & Pace 2009, §4.3; Kelejian & Prucha 2010).

- When $W$ is row-normalized without islands, $\omega_{\max} = 1$ exactly (Perron-Frobenius with eigenvector $\mathbf{1}_n$).
- Lower bound $\omega_{\min}$:
  - For symmetric-equivalent $W = D^{-1}\tilde{W}$ ($\tilde{W} = \tilde{W}^\top$), exact eigenvalues of $D^{-1/2}\tilde{W} D^{-1/2}$ (small $n$) or Lanczos extremal Ritz values (large $n$) give exact $\omega_{\min} \ge -1$.
  - For general asymmetric $W$ (e.g., $k$-NN), $\omega_{\max}$ is computed via power iteration (or known $= 1$ if row-normalized), and $\omega_{\min}$ is bounded below by the Gershgorin lower bound $-\max_i \sum_j |w_{ij}| = -1$ (for row-normalized non-negative $W$) and refined by shifted power iteration / Arnoldi or sparse LU sign-bracketing on $[-1/\text{bound}, 0)$. Specifically, for row-normalized non-negative $W$, all eigenvalues satisfy $|\mu| \le \|W\|_\infty = 1$, so $\omega_{\min} \in [-1, 0)$ and $(-1, 1) \subseteq (\omega_{\min}^{-1}, \omega_{\max}^{-1})$ is ALWAYS a valid nonsingular subinterval, while the exact real $\omega_{\min}$ extends the lower boundary to $\omega_{\min}^{-1} \le -1$.

---

## 3. Global Spatial Autocorrelation

### 3.1 Global Moran's $I$ (Moran 1950; Cliff & Ord 1981)

Given $y \in \mathbb{R}^n$ with mean $\bar{y}$, centered vector $z_i = y_i - \bar{y}$, $m_2 = \frac{1}{n}\sum_i z_i^2 > 0$, $m_4 = \frac{1}{n}\sum_i z_i^4$, and $b_2 = m_4 / m_2^2$:

$$I = \frac{n}{S_0} \frac{z^\top W z}{z^\top z} = \frac{n}{S_0} \frac{\sum_{i=1}^n \sum_{j=1}^n w_{ij} z_i z_j}{\sum_{i=1}^n z_i^2}$$

#### Exact Analytical Moments

Under both the normality ($N$: $y_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$) and randomization ($R$: all $n!$ permutations equally likely) null hypotheses:
$$E[I] = -\frac{1}{n - 1}$$

- **Variance under Normality ($N$, requires $n \ge 3$)** (Cliff & Ord 1981, eq. 2.21):
  $$E_N[I^2] = \frac{n^2 S_1 - n S_2 + 3 S_0^2}{(n^2 - 1) S_0^2}, \qquad \operatorname{Var}_N(I) = E_N[I^2] - E[I]^2$$
- **Variance under Randomization ($R$, requires $n \ge 4$)** (Cliff & Ord 1981, eq. 2.22):
  $$E_R[I^2] = \frac{n\left[(n^2 - 3n + 3) S_1 - n S_2 + 3 S_0^2\right] - b_2\left[(n^2 - n) S_1 - 2n S_2 + 6 S_0^2\right]}{(n - 1)(n - 2)(n - 3) S_0^2}$$
  $$\operatorname{Var}_R(I) = E_R[I^2] - E[I]^2$$

Analytical standardized test statistics and two-sided normal $p$-values:
$$Z_N = \frac{I - E[I]}{\sqrt{\operatorname{Var}_N(I)}}, \qquad Z_R = \frac{I - E[I]}{\sqrt{\operatorname{Var}_R(I)}}, \qquad p = \operatorname{erfc}\!\left(\frac{|Z|}{\sqrt{2}}\right)$$

(Notice that on the complete equal-weight graph $w_{ij} = \frac{1}{n-1}$, $S_0 = n$, $S_1 = \frac{2n}{n-1}$, $S_2 = 4n$, both $\operatorname{Var}_N(I) = 0$ and $\operatorname{Var}_R(I) = 0$ identically; if $\operatorname{Var} \le 0$ due to degeneracy or floating-point rounding near zero, return `SpatialError::DegenerateVariance`.)

### 3.2 Global Geary's $C$ (Geary 1954; Cliff & Ord 1981)

Computed from centered $z_i = y_i - \bar{y}$ (avoiding cancellation when $|\bar{y}| \gg \operatorname{sd}(y)$):
$$C = \frac{n - 1}{2 S_0} \frac{\sum_{i=1}^n \sum_{j=1}^n w_{ij} (z_i - z_j)^2}{\sum_{i=1}^n z_i^2}$$

#### Exact Analytical Moments

Under both normality ($N$) and randomization ($R$):
$$E[C] = 1$$

- **Variance under Normality ($N$, requires $n \ge 3$)** (Cliff & Ord 1981, p. 21):
  $$\operatorname{Var}_N(C) = \frac{(2 S_1 + S_2)(n - 1) - 4 S_0^2}{2 (n + 1) S_0^2}$$
- **Variance under Randomization ($R$, requires $n \ge 4$)** (Cliff & Ord 1981, eq. 2.24):
  $$\operatorname{Var}_R(C) = \frac{(n - 1) S_1 \left[n^2 - 3n + 3 - (n - 1) b_2\right] - \frac{1}{4}(n - 1) S_2 \left[n^2 + 3n - 6 - (n^2 - n + 2) b_2\right] + S_0^2 \left[n^2 - 3 - (n - 1)^2 b_2\right]}{n (n - 2)(n - 3) S_0^2}$$

Note the identity check: substituting the finite-sample Gaussian expectation $E_N[b_2] = \frac{3(n-1)}{n+1}$ into $\operatorname{Var}_R(C)$ reduces identically to $\operatorname{Var}_N(C)$.

Standardized statistics:
$$Z_N = \frac{C - 1}{\sqrt{\operatorname{Var}_N(C)}}, \qquad Z_R = \frac{C - 1}{\sqrt{\operatorname{Var}_R(C)}}$$
(Under this sign convention, $C < 1 \iff Z < 0$ indicates positive spatial autocorrelation; $C > 1 \iff Z > 0$ indicates negative spatial autocorrelation.)

### 3.3 Parallel Global Permutation Inference ($M = 9{,}999$)

Given $M$ permutations (default $M = 9{,}999$) and a master `u64` seed:
1. Partition permutations $\{0, \dots, M-1\}$ across $T$ worker threads using `std::thread::scope`.
2. For each permutation index $m$, derive an independent deterministic RNG state via `SplitMix64(master_seed ^ m)` (or per-chunk stream seeded strictly by permutation index $m$ so output is **bit-for-bit identical** regardless of thread count $T$).
3. Apply Fisher-Yates shuffle $\pi_m$ to $z$ (reusing a thread-local buffer of length $n$ with zero inner-loop heap allocations).
4. Notice that $\sum_i z_{\pi_m(i)}^2 = z^\top z$ is invariant under permutation! Thus:
   - Global Moran's $I^{(m)} = \frac{n}{S_0 (z^\top z)} \sum_{i,j} w_{ij} z_{\pi_m(i)} z_{\pi_m(j)}$ requires only one CSR SpMV + dot product ($O(\mathrm{nnz})$).
   - Global Geary's $C^{(m)} = \frac{n - 1}{2 S_0 (z^\top z)} \sum_{i,j} w_{ij} (z_{\pi_m(i)} - z_{\pi_m(j)})^2$ requires $O(\mathrm{nnz})$.
5. Accumulate counts $c_{\ge} = \#\{m : T^{(m)} \ge T_{\text{obs}}\}$ and $c_{\le} = \#\{m : T^{(m)} \le T_{\text{obs}}\}$, plus Welford mean $\bar{T}_{\text{perm}}$ and sample variance $s_{\text{perm}}^2 = \frac{1}{M-1}\sum_{m=1}^M (T^{(m)} - \bar{T}_{\text{perm}})^2$.
6. Report Phipson-Smyth (2010) pseudo-$p$-values (exact floor $1/(M+1) = 10^{-4}$ for $M = 9{,}999$):
   $$p_{\text{sim}}^{\text{1-sided}} = \frac{\min(c_{\ge}, c_{\le}) + 1}{M + 1}, \qquad p_{\text{sim}}^{\text{2-sided}} = \min\!\left(1, \; 2 \cdot \frac{\min(c_{\ge}, c_{\le}) + 1}{M + 1}\right)$$
   along with permutation $z$-score $Z_{\text{perm}} = (T_{\text{obs}} - \bar{T}_{\text{perm}}) / s_{\text{perm}}$.

---

## 4. Local Spatial Autocorrelation: LISA and Getis-Ord $G_i / G_i^*$

### 4.1 Local Moran's $I_i$ (LISA, Anselin 1995)

Let $z_i = y_i - \bar{y}$ and $(Wz)_i = \sum_{j \neq i} w_{ij} z_j$. Two variance-scaling conventions exist in the literature and reference implementations, controlled explicitly by `LocalMoranScaling`:

1. **Population scaling (`PopulationN`, Anselin 1995 eq. 12; `spdep::localmoran(..., mlvar = TRUE)`)**:
   $$m_2 = \frac{1}{n} \sum_{k=1}^n z_k^2, \qquad I_i = \frac{z_i}{m_2} \sum_{j=1}^n w_{ij} z_j$$
   Satisfies the exact LISA proportionality property:
   $$\frac{1}{S_0} \sum_{i=1}^n I_i = I$$
   (For row-normalized $W$ without islands, $\frac{1}{n}\sum_{i=1}^n I_i = I$.)
2. **Sample scaling (`SampleNMinus1`, PySAL `esda.Moran_Local`; `spdep::localmoran(..., mlvar = FALSE)`)**:
   $$s^2 = \frac{1}{n - 1} \sum_{k=1}^n z_k^2, \qquad I_i^{(n-1)} = \frac{z_i}{s^2} \sum_{j=1}^n w_{ij} z_j = \frac{n - 1}{n} I_i$$

Let $w_{i\cdot} = \sum_{j \neq i} w_{ij}$ and $w_{i(2)} = \sum_{j \neq i} w_{ij}^2$, and define scaling factor $\kappa = 1$ for `PopulationN` or $\kappa = \frac{n-1}{n}$ for `SampleNMinus1`.

#### Analytical Moments (Population scaling $\kappa = 1$; scale expectation by $\kappa$ and variance by $\kappa^2$ for `SampleNMinus1`)

- **Exact Conditional Randomization Moments** (holding $z_i$ fixed and permuting $z_{-i}$ across the other $n-1$ sites; Sokal, Oden & Thomson 1998; `spdep::localmoran(..., conditional = TRUE)`):
  Let $S_{-i}^{(2)} = \sum_{k \neq i} z_k^2 = n m_2 - z_i^2$. Since $\sum_{k \neq i} z_k = -z_i$:
  $$E[I_i \mid z_i] = -\frac{w_{i\cdot} z_i^2}{(n - 1) m_2}$$
  $$\operatorname{Var}(I_i \mid z_i) = \frac{z_i^2}{m_2^2} \cdot \frac{(n - 1) S_{-i}^{(2)} - z_i^2}{(n - 1)^2 (n - 2)} \left[ (n - 1) w_{i(2)} - w_{i\cdot}^2 \right]$$
  (Requires $n \ge 3$.)
- **Unconditional Randomization Moments** (Anselin 1995, eqs. 14–15; `spdep::localmoran(..., conditional = FALSE)`):
  $$E[I_i] = -\frac{w_{i\cdot}}{n - 1}$$
  $$\operatorname{Var}_{\text{uncond}}(I_i) = \frac{w_{i(2)} (n - b_2)}{n - 1} + \frac{(w_{i\cdot}^2 - w_{i(2)})(2 b_2 - n)}{(n - 1)(n - 2)} - \frac{w_{i\cdot}^2}{(n - 1)^2}$$

#### Moran Scatterplot Quadrant Classification

Given significance level $\alpha \in (0, 1)$ (after optional multiplicity correction):
- **HH (High-High, Q1)**: $z_i > 0$ and $(Wz)_i > 0$ (hot-spot cluster)
- **LH (Low-High, Q2)**: $z_i < 0$ and $(Wz)_i > 0$ (low spatial outlier surrounded by highs)
- **LL (Low-Low, Q3)**: $z_i < 0$ and $(Wz)_i < 0$ (cold-spot cluster)
- **HL (High-Low, Q4)**: $z_i > 0$ and $(Wz)_i < 0$ (high spatial outlier surrounded by lows)
- **NS (Not Significant)**: $p_i^{\text{adj}} > \alpha$ or $w_{i\cdot} = 0$

#### Fast Conditional Permutation Engine ($O(M \cdot \mathrm{nnz})$)

For each location $i$ with degree $k_i = |\{j \neq i : w_{ij} \neq 0\}|$:
1. Hold $z_i$ fixed at location $i$.
2. For each permutation $m \in \{0, \dots, M-1\}$, draw $k_i$ distinct indices $\{j_1, \dots, j_{k_i}\}$ uniformly without replacement from $\{0, \dots, n-1\} \setminus \{i\}$ using partial Fisher-Yates / sparse swap-map in $O(k_i)$ time (avoiding $O(n)$ full shuffles!).
3. Evaluate $I_i^{(m)} = \frac{\kappa z_i}{m_2} \sum_{r=1}^{k_i} w_{i, r} z_{j_r}$.
4. Parallelize across location blocks $i \in \{0, \dots, n-1\}$ via `std::thread::scope`, seeding each location $i$ deterministically with `SplitMix64(master_seed ^ (i as u64).wrapping_mul(0x9E3779B97F4A7C15))` so results are independent of thread count.
5. Total work for $n = 3{,}108$, $k = 6$, $M = 9{,}999$: $3{,}108 \times 6 \times 9{,}999 \approx 1.86 \times 10^8$ scalar ops ($\sim 0.05\text{ s}$ across 8 cores in release Rust).

### 4.2 Local Getis-Ord $G_i$ and $G_i^*$ (Getis & Ord 1992; Ord & Getis 1995)

#### Standardized $G_i^*$ (Self-Inclusive)
Construct self-inclusive weights $W^*$ from $W$ by assigning self-weight $w_{ii}^* > 0$ according to `SelfWeightPolicy`:
- `BinarySelfInclude`: $w_{ij}^* = 1$ for $j \in N(i) \cup \{i\}$ (equivalently $w_{ij}^* = 1/(k_i + 1)$ after row-normalization—identical $G_i^*$ by scale invariance below).
- `PreserveNeighborWeights { self_weight }`: retains CSR neighbor weights $w_{ij}$ for $j \neq i$ and sets $w_{ii}^* = \text{self\_weight}$ (e.g., $w_{ii}^* = \frac{1}{k_i + 1}$ with $w_{ij}^* = \frac{k_i}{k_i + 1} w_{ij}$ for row-normalized $W$).

Define $W_{i\cdot}^* = \sum_{j=1}^n w_{ij}^*$, $S_{1i}^* = \sum_{j=1}^n (w_{ij}^*)^2$, centered values $z_j = y_j - \bar{y}$, and population standard deviation $S = \sqrt{\frac{1}{n}\sum_{j=1}^n z_j^2} > 0$. Then Ord & Getis (1995, eq. 6):
$$G_i^* = \frac{\sum_{j=1}^n w_{ij}^* y_j - \bar{y} W_{i\cdot}^*}{S \sqrt{\frac{n S_{1i}^* - (W_{i\cdot}^*)^2}{n - 1}}} = \frac{\sum_{j=1}^n w_{ij}^* z_j}{S \sqrt{\frac{n S_{1i}^* - (W_{i\cdot}^*)^2}{n - 1}}}$$

**Numerical & Algebraic Invariances**:
1. **Shift invariance**: Computing the numerator as $\sum_j w_{ij}^* z_j$ is algebraically identical to $\sum_j w_{ij}^* y_j - \bar{y} W_{i\cdot}^*$ while eliminating catastrophic cancellation for large $|\bar{y}|$.
2. **Row-scale invariance**: Multiplying row $i$ of $W^*$ by any $c_i > 0$ multiplies both numerator and denominator by $c_i$, leaving $G_i^*$ strictly invariant.

#### Standardized $G_i$ (Self-Exclusive, $w_{ii} = 0$)
Let $\bar{y}_{(i)} = \frac{1}{n-1}\sum_{j \neq i} y_j = \bar{y} - \frac{z_i}{n - 1}$, $S_{(i)} = \sqrt{\frac{1}{n-1}\sum_{j \neq i} (y_j - \bar{y}_{(i)})^2} = \sqrt{\frac{n S^2 - \frac{n}{n-1} z_i^2}{n - 1}}$, $W_{i\cdot} = \sum_{j \neq i} w_{ij}$, $S_{1i} = \sum_{j \neq i} w_{ij}^2$. Then Ord & Getis (1995, eq. 2):
$$G_i = \frac{\sum_{j \neq i} w_{ij} (y_j - \bar{y}_{(i)})}{S_{(i)} \sqrt{\frac{(n - 1) S_{1i} - W_{i\cdot}^2}{n - 2}}}$$
(Requires $n \ge 3$ and $(n - 1) S_{1i} > W_{i\cdot}^2$.)

#### Conditional & Unconditional Permutation Inference for $G_i^*$
Two modes are supported via `GetisOrdPermMode`:
- `ConditionalFixSelf` (PySAL `esda.G_Local(star=True)` default): hold $y_i$ fixed at $i$ (weighted by $w_{ii}^*$) and draw $k_i$ distinct neighbor values without replacement from $y_{-i}$ for $m = 1, \dots, M$.
- `UnconditionalAll`: draw $k_i + 1$ distinct values without replacement from all $n$ observations $\{y_0, \dots, y_{n-1}\}$.

### 4.3 Multiplicity Adjustments for Local Inference

Given raw local $p$-values $\{p_0, \dots, p_{n-1}\}$:
- **None**: $p_i^{\text{adj}} = p_i$.
- **Bonferroni**: $p_i^{\text{Bonf}} = \min(1, n \, p_i)$.
- **Benjamini-Hochberg FDR** (Benjamini & Hochberg 1995): Sort $p_{(1)} \le p_{(2)} \le \dots \le p_{(n)}$; compute step-up adjusted $q$-values backwards from $r = n$ down to $1$:
  $$q_{(n)} = \min(1, p_{(n)}), \qquad q_{(r)} = \min\!\left(q_{(r+1)}, \; \frac{n}{r} p_{(r)}\right)$$
- **Anselin Local Effective-Degree Bound**: $p_i^{\text{loc}} = \min(1, (k_i + 1) p_i)$.

---

## 5. Sparse Log-Determinant Engine: $\ln \det(I_n - \rho W)$

Evaluating $\ln \det(A(\rho)) = \ln \det(I_n - \rho W)$ accurately and rapidly is the computational core of spatial MLE. `spatial-core` provides four methods sharing a unified `LogDetEngine` interface.

### 5.1 Exact Sparse LU Factorization (`LogDetMethod::SparseLu`)

Following Pace & Barry (1997) and Bivand, Hauke & Kossowski (2013):
1. **Symbolic Fill-Reducing Ordering (Computed Once per $W$)**:
   Form the undirected sparsity pattern $G_s = \operatorname{pattern}(W + W^\top)$ and compute a symmetric permutation $Q$ via **Reverse Cuthill-McKee (RCM)** (or **Minimum Degree** ordering) to minimize bandwidth and fill-in. Because $\det(Q A(\rho) Q^\top) = (\det Q)^2 \det A(\rho) = \det A(\rho)$, the determinant is preserved identically.
2. **Numeric Sparse LU with Partial Pivoting**:
   Form $M(\rho) = Q (I_n - \rho W) Q^\top$ in CSC format and factor
   $$P M(\rho) = L U$$
   using the **Gilbert-Peierls (1988) left-looking sparse LU algorithm**:
   - Column-by-column ($j = 0, \dots, n-1$): compute the reachability set $\mathcal{X}_j = \operatorname{Reach}_L(\operatorname{pattern}(M_{:, j}))$ via depth-first search in the directed graph of $L$ in topological post-order.
   - Perform sparse triangular solve $L_{0:j, 0:j} x = M_{:, j}$ touching **only** nonzero entries in $\mathcal{X}_j$.
   - Select pivot $p = \arg\max_{r \ge j} |x_r|$ (standard partial pivoting with threshold option $\tau_{\text{piv}} \in (0, 1]$, default $\tau_{\text{piv}} = 1.0$ for maximum numerical stability, or $\tau_{\text{piv}} = 0.1$ preferring diagonal pivot $x_j$ when $|x_j| \ge \tau_{\text{piv}} \max_{r \ge j} |x_r|$ to preserve symmetry/low fill-in!).
   - If $|x_p| \le \epsilon_{\text{sing}}$ (with $\epsilon_{\text{sing}} = 10^{-14} \|M(\rho)\|_\infty$), the matrix is singular $\implies$ return `SpatialError::NonInvertibleSpatialMatrix`.
   - Record row swap count $s_P$ ($\det P = (-1)^{s_P}$), store $U_{0:j, j} = x_{0:j}$, $u_{jj} = x_p$, and $L_{r, j} = x_r / u_{jj}$ for $r > j$.
3. **Sign-Verified Log-Determinant**:
   $$\operatorname{sgn}\det(A(\rho)) = (-1)^{s_P} \prod_{j=0}^{n-1} \operatorname{sgn}(u_{jj})$$
   If $\operatorname{sgn}\det(A(\rho)) \le 0$, then $\rho$ lies outside the connected component $(\omega_{\min}^{-1}, \omega_{\max}^{-1})$ and the log-determinant is undefined ($\implies$ `SpatialError::NonInvertibleSpatialMatrix`). Otherwise:
   $$\ln \det(I_n - \rho W) = \sum_{j=0}^{n-1} \ln |u_{jj}|$$
   summed via Kahan compensated summation.
4. **Reuse of $L, U$ Factors**: At the converged MLE $\hat{\rho}$, the exact sparse $L, U$ factors are retained for $O(\mathrm{nnz}(L + U))$ triangular solves $A(\hat{\rho})^{-1} v$ needed for Fisher Information (Section 6) and LeSage-Pace impacts (Section 7).

### 5.2 Pace & Barry (1997) Grid Interpolation + Exact LU Polish (`LogDetMethod::PaceBarryGrid`)

For repeated evaluations during profile likelihood maximization (especially on $n = 3{,}108$ counties or larger):
1. Choose $q$ knots $\rho_0 < \rho_1 < \dots < \rho_{q-1}$ spanning $[\rho_{\min}, \rho_{\max}] \subset (\omega_{\min}^{-1}, \omega_{\max}^{-1})$ (default $q = 41$ Chebyshev-Lobatto nodes mapped to $[\rho_{\min}, \rho_{\max}]$, clustering knots near the steeper boundary asymptotes $\omega_{\min}^{-1}, \omega_{\max}^{-1}$ where $\ln \det(I_n - \rho W)$ curves sharply; or uniform Pace-Barry grid).
2. Evaluate $f_m = \ln \det(I_n - \rho_m W)$ at all $q$ knots in parallel across CPU cores via `std::thread::scope` using exact Sparse LU (Section 5.1).
3. Fit a natural cubic spline $S(\rho)$ (solving a $q \times q$ tridiagonal system via Thomas algorithm in $O(q)$) through $\{(\rho_m, f_m)\}_{m=0}^{q-1}$.
4. Maximize the profile likelihood using $S(\rho)$ in $O(1)$ per evaluation to obtain $\hat{\rho}_{\text{grid}}$.
5. **Exact Polish Pass**: Run bounded Brent's method with **exact Sparse LU** (Section 5.1) over a tight bracket $[\hat{\rho}_{\text{grid}} - \Delta, \hat{\rho}_{\text{grid}} + \Delta]$ (typically 4–7 exact LU calls) to guarantee full machine-precision convergence ($\le 10^{-10}$ on $\hat{\rho}$ and $\ell$).

### 5.3 Exact Symmetric Eigenvalue Method (`LogDetMethod::ExactEigen`, Ord 1975)

Applicable when $W = D^{-1} \tilde{W}$ with $\tilde{W} = \tilde{W}^\top$ and $D = \operatorname{diag}(r_1, \dots, r_n)$ positive definite (e.g., row-normalized Queen/Rook contiguity without islands, $n \le 1{,}000$):
1. Form symmetric matrix $\tilde{W}_s = D^{-1/2} \tilde{W} D^{-1/2}$ (similar to $W$: $W = D^{-1/2} \tilde{W}_s D^{1/2}$).
2. Compute all $n$ real eigenvalues $\{\omega_1, \dots, \omega_n\}$ via Householder tridiagonalization + implicit symmetric QR with Wilkinson shift (pure `std` `linalg.rs`).
3. Evaluate $\ln \det(I_n - \rho W)$ and its exact first and second derivatives in $O(n)$:
   $$\ln \det(I_n - \rho W) = \sum_{i=1}^n \ln(1 - \rho \omega_i), \qquad \frac{d}{d\rho}\ln\det = -\sum_{i=1}^n \frac{\omega_i}{1 - \rho\omega_i}, \qquad \frac{d^2}{d\rho^2}\ln\det = -\sum_{i=1}^n \frac{\omega_i^2}{(1 - \rho\omega_i)^2}$$

### 5.4 Barry & Pace (1999) Monte Carlo Trace Approximation (`LogDetMethod::MonteCarloTrace`)

For ultra-large sparse graphs where exact LU fill-in is prohibitive and $|\rho| < 1/\rho_{\text{spec}}(W)$:
$$\ln \det(I_n - \rho W) = -\sum_{m=1}^\infty \frac{\rho^m}{m} \operatorname{tr}(W^m) \approx -\frac{\rho^2}{2}\operatorname{tr}(W^2) - \sum_{m=3}^{Q} \frac{\rho^m}{m} \hat{T}_m$$
where $\operatorname{tr}(W) = 0$, $\operatorname{tr}(W^2) = \sum_{i,j} w_{ij} w_{ji}$ is computed **exactly**, and for $m = 3, \dots, Q$, $\hat{T}_m = \frac{1}{P} \sum_{p=1}^P (v^{(p)})^\top W^m v^{(p)}$ is estimated in parallel using $P$ deterministic Rademacher vectors $v^{(p)} \in \{-1, +1\}^n$ (variance-minimal Hutchinson estimator; LeSage & Pace 2009, §4.4).

---

## 6. Spatial Econometric Maximum Likelihood Models (SAR, SEM, SDM)

### 6.1 Spatial Autoregressive / Spatial Lag Model (SAR)

#### Model Equation (Anselin 1988, Ch. 6; LeSage & Pace 2009, Ch. 3)
$$y = \rho W y + X \beta + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$$
Reduced form (for $\rho \in (\omega_{\min}^{-1}, \omega_{\max}^{-1})$):
$$y = A(\rho)^{-1} X \beta + A(\rho)^{-1} \varepsilon, \qquad A(\rho) = I_n - \rho W$$

#### Full Log-Likelihood
$$\ell(\rho, \beta, \sigma^2) = -\frac{n}{2} \ln(2\pi) - \frac{n}{2} \ln(\sigma^2) + \ln \det(I_n - \rho W) - \frac{1}{2\sigma^2} (A(\rho) y - X\beta)^\top (A(\rho) y - X\beta)$$

#### Concentrated (Profile) Log-Likelihood
Factor $X = Q_X R_X$ **once** via Householder QR with column-norm/diagonal singularity check ($O(n k^2)$). Solve two auxiliary least-squares problems:
$$\hat{\beta}_0 = R_X^{-1} Q_X^\top y, \qquad e_0 = y - X \hat{\beta}_0$$
$$\hat{\beta}_L = R_X^{-1} Q_X^\top (W y), \qquad e_L = W y - X \hat{\beta}_L$$
Precompute $e_{00} = e_0^\top e_0$, $e_{0L} = e_0^\top e_L$, and $e_{LL} = e_L^\top e_L$. For any $\rho$:
$$\hat{\beta}(\rho) = \hat{\beta}_0 - \rho \hat{\beta}_L$$
$$\operatorname{SSE}(\rho) = (e_0 - \rho e_L)^\top (e_0 - \rho e_L) = e_{00} - 2 \rho e_{0L} + \rho^2 e_{LL}$$
(For near-perfect fit where cancellation could affect the quadratic form, evaluate $\|e_0 - \rho e_L\|_2^2$ directly whenever $\operatorname{SSE}(\rho) < 10^{-8} e_{00}$.)
$$\hat{\sigma}^2_{\text{ML}}(\rho) = \frac{\operatorname{SSE}(\rho)}{n}$$
$$\ell_c(\rho) = -\frac{n}{2}\left(\ln(2\pi) + 1\right) - \frac{n}{2} \ln\!\left(\hat{\sigma}^2_{\text{ML}}(\rho)\right) + \ln \det(I_n - \rho W)$$

#### Analytical Gradient (Score Vector)
With $\varepsilon = A(\rho) y - X\beta$ and $G(\rho) = W A(\rho)^{-1}$:
$$\frac{\partial \ell}{\partial \beta} = \frac{1}{\sigma^2} X^\top \varepsilon, \qquad \frac{\partial \ell}{\partial \rho} = -\operatorname{tr}(G) + \frac{1}{\sigma^2} (W y)^\top \varepsilon, \qquad \frac{\partial \ell}{\partial \sigma^2} = -\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4} \varepsilon^\top \varepsilon$$
Profile score:
$$\frac{d \ell_c}{d\rho} = -\operatorname{tr}(G(\rho)) + n \frac{e_{0L} - \rho e_{LL}}{\operatorname{SSE}(\rho)}$$

#### Exact Expected Fisher Information & Asymptotic Covariance
Let $\theta = [\beta^\top, \rho, \sigma^2]^\top \in \mathbb{R}^{k + 2}$, $A = I_n - \hat{\rho} W$, $G = W A^{-1}$, and $\hat{\mu}_L = G X \hat{\beta} = W A^{-1} (X \hat{\beta})$ (computed via one sparse LU solve + one SpMV). Taking $E[-\nabla^2 \ell(\theta)]$ under $W y = G X \beta + G \varepsilon$ yields the exact $(k + 2) \times (k + 2)$ symmetric positive-definite expected Fisher Information matrix (Anselin 1988, p. 64; LeSage & Pace 2009, §3.2):
$$\mathcal{I}_{\text{SAR}}(\beta, \rho, \sigma^2) = \begin{pmatrix}
\frac{1}{\sigma^2} X^\top X & \frac{1}{\sigma^2} X^\top \hat{\mu}_L & \mathbf{0}_{k \times 1} \\
\frac{1}{\sigma^2} \hat{\mu}_L^\top X & \operatorname{tr}(G^2 + G^\top G) + \frac{1}{\sigma^2} \hat{\mu}_L^\top \hat{\mu}_L & \frac{1}{\sigma^2} \operatorname{tr}(G) \\
\mathbf{0}_{1 \times k} & \frac{1}{\sigma^2} \operatorname{tr}(G) & \frac{n}{2\sigma^4}
\end{pmatrix}$$
Asymptotic covariance matrix:
$$\widehat{\Sigma}_{\text{SAR}} = \mathcal{I}_{\text{SAR}}(\hat{\beta}, \hat{\rho}, \hat{\sigma}^2_{\text{ML}})^{-1}$$
computed via Cholesky (or LU with partial pivoting if nearly ill-conditioned) on the $(k+2)\times(k+2)$ matrix.

**Computing $\operatorname{tr}(G)$, $\operatorname{tr}(G^2)$, and $\operatorname{tr}(G^\top G)$**:
- **Exact (`TraceMode::Exact`)**: Given sparse factors $P Q A Q^\top = L U$:
  - Solve $A z_j = e_j$ (parallel across columns $j = 0, \dots, n-1$ in `std::thread::scope`) and compute $g_j = W z_j$:
    - $\operatorname{tr}(G) = \sum_{j=0}^{n-1} g_{jj}$
    - $\operatorname{tr}(G^\top G) = \sum_{j=0}^{n-1} \|g_j\|_2^2$
    - $\operatorname{tr}(G^2) = \sum_{j=0}^{n-1} g_j^\top (G^\top e_j)$ (or exact $\sum_{i,j} g_{ij} g_{ji}$ when $G$ is stored or via solving $A^\top u_j = W^\top e_j$ so $g_{\text{row}, j} = u_j$, giving $\operatorname{tr}(G^2) = \sum_j g_j^\top u_j$ in $O(n)$ memory without storing dense $G$!).
  - When `ExactEigen` is available ($W$ similarity-symmetric), $\operatorname{tr}(G) = \sum_i \frac{\omega_i}{1 - \hat{\rho}\omega_i}$ and $\operatorname{tr}(G^2) = \sum_i \frac{\omega_i^2}{(1 - \hat{\rho}\omega_i)^2}$ are exact in $O(n)$; for symmetric $W$, $\operatorname{tr}(G^\top G) = \operatorname{tr}(G^2)$, while for $W = D^{-1}\tilde{W}$ we still compute exact $\operatorname{tr}(G^\top G)$ via solves or $D$-weighted eigenbasis so asymmetric $G^\top G \neq G^2$ is handled strictly without approximation.
- **Large-$n$ Stochastic / Numerical Hessian Option (`TraceMode::Hutchinson` / `CovarianceMethod::ObservedFdHess`)**:
  - Rademacher Hutchinson estimator: $\widehat{\operatorname{tr}}(G) = \frac{1}{P}\sum_p v^{(p)\top} W A^{-1} v^{(p)}$, $\widehat{\operatorname{tr}}(G^\top G) = \frac{1}{P}\sum_p \|W A^{-1} v^{(p)}\|_2^2$, $\widehat{\operatorname{tr}}(G^2) = \frac{1}{P}\sum_p v^{(p)\top} (W A^{-1})^2 v^{(p)}$ requiring only $2P$ sparse triangular solves.
  - Observed finite-difference Hessian (Bivand et al. 2013 `fdHess`): central second differences of $\ell(\beta, \rho, \sigma^2)$ with optimal second-difference step $h_j = \epsilon_{\text{mach}}^{1/4} \max(1, |\hat{\theta}_j|)$, available as a diagnostic cross-check and fallback.

---

### 6.2 Spatial Durbin Model (SDM)

#### Model Equation (LeSage & Pace 2009, Ch. 2 & 3)
$$y = \rho W y + X \beta + W X^* \theta + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$$
where $X^* \in \mathbb{R}^{n \times k^*}$ excludes any constant (zero-variance) columns of $X$ (in particular, the intercept $\mathbf{1}_n$ is **never** spatially lagged when $W$ is row-normalized, since $W \mathbf{1}_n = \mathbf{1}_n$ induces exact rank deficiency!). Explicit column selection `DurbinSpec::AllNonConstant` (default) or `DurbinSpec::Columns(Vec<usize>)` is supported.

#### Reduction to SAR Estimation
Define the augmented design matrix and parameter vector:
$$Z = \begin{bmatrix} X & W X^* \end{bmatrix} \in \mathbb{R}^{n \times (k + k^*)}, \qquad \gamma = \begin{bmatrix} \beta \\ \theta \end{bmatrix} \in \mathbb{R}^{k + k^*}$$
Then $y = \rho W y + Z \gamma + \varepsilon$. Concentrated log-likelihood, Brent profile optimization, and $(k + k^* + 2) \times (k + k^* + 2)$ expected Fisher Information $\mathcal{I}_{\text{SDM}}(\gamma, \rho, \sigma^2)$ follow identically from Section 6.1 with $Z$ replacing $X$.

#### Nested Specification Tests
1. **Common Factor Test (SDM vs. SEM, $H_0: \theta + \rho \beta^* = 0$)**:
   $$LR_{\text{CF}} = 2 \left(\ell_{\text{SDM}} - \ell_{\text{SEM}}\right) \xrightarrow{d} \chi^2_{k^*}$$
2. **Spatial Lag Restriction Test (SDM vs. SAR, $H_0: \theta = 0$)**:
   $$LR_{\theta} = 2 \left(\ell_{\text{SDM}} - \ell_{\text{SAR}}\right) \xrightarrow{d} \chi^2_{k^*}$$
   and Wald test $W_\theta = \hat{\theta}^\top \widehat{\Sigma}_{\theta\theta}^{-1} \hat{\theta} \xrightarrow{d} \chi^2_{k^*}$.

---

### 6.3 Spatial Error Model (SEM)

#### Model Equation (Anselin 1988, Ch. 6 & 8; LeSage & Pace 2009, §3.1.2)
$$y = X \beta + u, \qquad u = \lambda W u + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$$
Equivalently, with $B(\lambda) = I_n - \lambda W$:
$$B(\lambda) y = B(\lambda) X \beta + \varepsilon$$

#### Full Log-Likelihood
$$\ell(\lambda, \beta, \sigma^2) = -\frac{n}{2} \ln(2\pi) - \frac{n}{2} \ln(\sigma^2) + \ln \det(I_n - \lambda W) - \frac{1}{2\sigma^2} (y - X\beta)^\top B(\lambda)^\top B(\lambda) (y - X\beta)$$

#### Concentrated (Profile) Log-Likelihood via Filtered QR
Precompute **once**: $y_L = W y \in \mathbb{R}^n$ and $X_L = W X \in \mathbb{R}^{n \times k}$. For any candidate $\lambda \in (\omega_{\min}^{-1}, \omega_{\max}^{-1})$:
$$y^*(\lambda) = y - \lambda y_L, \qquad X^*(\lambda) = X - \lambda X_L$$
Compute $\hat{\beta}(\lambda) = \arg\min_\beta \|y^*(\lambda) - X^*(\lambda) \beta\|_2^2$ via Householder QR of $X^*(\lambda)$ ($O(n k^2)$, conditioning $\kappa(X^*)$ rather than $\kappa(X^*)^2$):
$$e(\lambda) = y^*(\lambda) - X^*(\lambda) \hat{\beta}(\lambda), \qquad \operatorname{SSE}(\lambda) = e(\lambda)^\top e(\lambda), \qquad \hat{\sigma}^2_{\text{ML}}(\lambda) = \frac{\operatorname{SSE}(\lambda)}{n}$$
$$\ell_c(\lambda) = -\frac{n}{2}\left(\ln(2\pi) + 1\right) - \frac{n}{2} \ln\!\left(\hat{\sigma}^2_{\text{ML}}(\lambda)\right) + \ln \det(I_n - \lambda W)$$

#### Analytical Gradient (Score Vector)
With $u = y - X\beta$, $\varepsilon = B(\lambda) u$, and $H_W(\lambda) = W B(\lambda)^{-1}$:
$$\frac{\partial \ell}{\partial \beta} = \frac{1}{\sigma^2} (B X)^\top \varepsilon, \qquad \frac{\partial \ell}{\partial \lambda} = -\operatorname{tr}(H_W) + \frac{1}{\sigma^2} (W u)^\top \varepsilon, \qquad \frac{\partial \ell}{\partial \sigma^2} = -\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4} \varepsilon^\top \varepsilon$$

#### Exact Expected Fisher Information & Asymptotic Covariance
Because $E[(W X)^\top \varepsilon] = 0$ and $E[(B X)^\top W u] = 0$, $\beta$ is block-orthogonal to $(\lambda, \sigma^2)$ in the expected Fisher Information (Anselin 1988, p. 110):
$$\mathcal{I}_{\text{SEM}}(\beta, \lambda, \sigma^2) = \begin{pmatrix}
\frac{1}{\sigma^2} (X^*)^\top X^* & \mathbf{0}_{k \times 1} & \mathbf{0}_{k \times 1} \\
\mathbf{0}_{1 \times k} & \operatorname{tr}(H_W^2 + H_W^\top H_W) & \frac{1}{\sigma^2} \operatorname{tr}(H_W) \\
\mathbf{0}_{1 \times k} & \frac{1}{\sigma^2} \operatorname{tr}(H_W) & \frac{n}{2\sigma^4}
\end{pmatrix}$$
Inverting the two diagonal blocks analytically gives:
$$\widehat{\operatorname{Var}}(\hat{\beta}) = \hat{\sigma}^2_{\text{ML}} \left((X^*)^\top X^*\right)^{-1}$$
$$\widehat{\operatorname{Var}}(\hat{\lambda}) = \left[\operatorname{tr}(H_W^2 + H_W^\top H_W) - \frac{2}{n}\left(\operatorname{tr}(H_W)\right)^2\right]^{-1}$$
$$\widehat{\operatorname{Var}}(\hat{\sigma}^2_{\text{ML}}) = \frac{2 \hat{\sigma}^4_{\text{ML}}}{n} \cdot \frac{\operatorname{tr}(H_W^2 + H_W^\top H_W)}{\operatorname{tr}(H_W^2 + H_W^\top H_W) - \frac{2}{n}\left(\operatorname{tr}(H_W)\right)^2}, \qquad \widehat{\operatorname{Cov}}(\hat{\lambda}, \hat{\sigma}^2_{\text{ML}}) = -\frac{2 \hat{\sigma}^2_{\text{ML}} \operatorname{tr}(H_W)}{n \left[\operatorname{tr}(H_W^2 + H_W^\top H_W) - \frac{2}{n}\left(\operatorname{tr}(H_W)\right)^2\right]}$$

---

### 6.4 1D Bounded Brent's Profile Optimization (Brent 1973)

To maximize $\ell_c(\psi)$ ($\psi \in \{\rho, \lambda\}$) over the safeguarded compact interval $[a, b] = [\omega_{\min}^{-1} + \delta, \omega_{\max}^{-1} - \delta]$ (default $\delta = 10^{-5}$):
1. **Coarse Global Bracket Scan**: Evaluate $-\ell_c(\psi)$ on $q$ grid points across $[a, b]$ (shared with the Pace-Barry knots when `PaceBarryGrid` is active!) to identify the global minimizing grid index $m^*$ and safeguard against boundary non-concavity or local extrema.
2. **Brent's Minimization** on bracket $[\psi_{\max(0, m^*-1)}, \psi_{\min(q-1, m^*+1)}]$ (or full $[a, b]$):
   - Combines inverse parabolic interpolation (superlinear convergence $\sim 1.324$) with safeguarded golden-section steps ($\varphi = \frac{3 - \sqrt{5}}{2} \approx 0.3819660112501051$) whenever the parabolic step leaves the current bracket, moves by less than half the penultimate step, or approaches an endpoint within tolerance.
   - Convergence criterion:
     $$|x - m| \le 2\,\mathrm{tol}_x - \frac{b - a}{2}, \qquad \mathrm{tol}_x = \tau_{\text{rel}} |x| + \tau_{\text{abs}}$$
     with defaults $\tau_{\text{rel}} = 10^{-11}$, $\tau_{\text{abs}} = 10^{-11}$, `max_iter = 200` (yielding $\hat{\rho}, \hat{\lambda}$ accurate to $\sim 10^{-10}$, three orders of magnitude tighter than the $10^{-7}$ parity target).

---

### 6.5 Degrees-of-Freedom Conventions, Information Criteria, Fit Metrics, and LM Tests

#### Variance Divisors and Parameter Counts
- **MLE disturbance variance** (used in $\ell$, Fisher Information, and `spatialreg` / `spreg` parity):
  $$\hat{\sigma}^2_{\text{ML}} = \frac{\operatorname{SSE}}{n}$$
- **DOF-adjusted diagnostic variance** (reported separately as `sigma2_dof`):
  $$\tilde{\sigma}^2 = \frac{\operatorname{SSE}}{n - p_{\text{reg}}}$$
  where $p_{\text{reg}} = k$ for SAR/SEM and $p_{\text{reg}} = k + k^*$ for SDM.
- **Total free parameters $p_{\text{eff}}$** (matching `spatialreg` AIC/BIC):
  - OLS: $p_{\text{eff}} = k + 1$ ($\beta, \sigma^2$)
  - SAR / SEM: $p_{\text{eff}} = k + 2$ ($\beta, \rho\text{ or }\lambda, \sigma^2$)
  - SDM: $p_{\text{eff}} = k + k^* + 2$ ($\beta, \theta, \rho, \sigma^2$)
- **Information criteria**:
  $$\mathrm{AIC} = -2 \ell(\hat{\theta}) + 2 p_{\text{eff}}, \qquad \mathrm{BIC} = -2 \ell(\hat{\theta}) + p_{\text{eff}} \ln(n)$$

#### Goodness-of-Fit & Test Statistics
- **Likelihood Ratio Test vs. OLS** ($\chi^2_1$):
  $$LR = 2 \left(\ell_{\text{spatial}} - \ell_{\text{OLS}}\right), \qquad \ell_{\text{OLS}} = -\frac{n}{2}\left(\ln(2\pi) + 1 + \ln\!\left(\frac{\operatorname{SSE}_{\text{OLS}}}{n}\right)\right)$$
- **Wald Test on Spatial Parameter** ($\chi^2_1$):
  $$W_{\text{spatial}} = \frac{\hat{\psi}^2}{\widehat{\operatorname{Var}}(\hat{\psi})}, \qquad z_{\psi} = \frac{\hat{\psi}}{\operatorname{SE}(\hat{\psi})}$$
- **Nagelkerke Pseudo-$R^2$** (`spatialreg` convention):
  $$R^2_{\text{Nagelkerke}} = 1 - \exp\!\left(-\frac{2}{n}(\ell_{\text{spatial}} - \ell_{\text{null}})\right)$$
  where $\ell_{\text{null}}$ is the intercept-only Gaussian log-likelihood $-\frac{n}{2}(\ln(2\pi) + 1 + \ln(\frac{1}{n}\sum_i (y_i - \bar{y})^2))$.
- **Squared-Correlation Pseudo-$R^2$** (PySAL `spreg` convention):
  - Reduced-form predictor $\hat{y}_{\text{RF}} = A(\hat{\rho})^{-1} Z \hat{\gamma}$ (for SAR/SDM) or $\hat{y}_{\text{RF}} = X \hat{\beta}$ (for SEM): $R^2_{\text{pr}} = \operatorname{Corr}(y, \hat{y}_{\text{RF}})^2$.
  - Full/in-sample predictor $\hat{y}_{\text{full}} = \hat{\rho} W y + Z \hat{\gamma}$ (SAR/SDM): $R^2_{\text{full}} = \operatorname{Corr}(y, \hat{y}_{\text{full}})^2$.

#### Anselin (1988) & Anselin et al. (1996) OLS Lagrange Multiplier Diagnostics
From OLS residuals $\hat{e} = y - X\hat{\beta}_{\text{OLS}}$, fitted values $\hat{y} = X \hat{\beta}_{\text{OLS}}$, $\hat{\sigma}^2_{\text{OLS}} = \frac{\hat{e}^\top \hat{e}}{n}$, $M = I_n - X(X^\top X)^{-1} X^\top$, $T = \operatorname{tr}(W^2 + W^\top W) = S_1$:
$$D = \frac{\|M (W \hat{y})\|_2^2}{\hat{\sigma}^2_{\text{OLS}}} + T, \qquad d_y = \frac{\hat{e}^\top W y}{\hat{\sigma}^2_{\text{OLS}}}, \qquad d_e = \frac{\hat{e}^\top W \hat{e}}{\hat{\sigma}^2_{\text{OLS}}}$$
$$LM_{\text{err}} = \frac{d_e^2}{T} \sim \chi^2_1, \qquad LM_{\text{lag}} = \frac{d_y^2}{D} \sim \chi^2_1$$
$$RLM_{\text{err}} = \frac{\left(d_e - \frac{T}{D} d_y\right)^2}{T \left(1 - \frac{T}{D}\right)} \sim \chi^2_1, \qquad RLM_{\text{lag}} = \frac{(d_y - d_e)^2}{D - T} \sim \chi^2_1$$
$$LM_{\text{sarma}} = RLM_{\text{lag}} + LM_{\text{err}} = RLM_{\text{err}} + LM_{\text{lag}} \sim \chi^2_2$$

---

## 7. LeSage & Pace (2009) Direct, Indirect, and Total Impact Decomposition

In SAR and SDM, the regression slope $\beta_r$ does **not** equal the marginal effect $\partial E[y_i]/\partial x_{ir}$ because of spatial feedback loops $(I_n - \rho W)^{-1} = I_n + \rho W + \rho^2 W^2 + \dots$.

### 7.1 Partial Derivative Matrix $S_r(W)$

For each non-intercept covariate $r \in \{1, \dots, p\}$:
- **SAR**:
  $$S_r(W) = \frac{\partial E[y]}{\partial x_r^\top} = A(\rho)^{-1} (\beta_r I_n)$$
- **SDM** (with $\theta_r = 0$ if covariate $r$ is not included in $W X^*$):
  $$S_r(W) = \frac{\partial E[y]}{\partial x_r^\top} = A(\rho)^{-1} \left(\beta_r I_n + \theta_r W\right)$$

### 7.2 Scalar Summary Impact Measures (LeSage & Pace 2009, §2.7, eqs. 2.46–2.49)

- **Average Direct Impact**:
  $$\bar{M}_{\text{direct}}(r) = \frac{1}{n} \operatorname{tr}\!\left(S_r(W)\right) = \beta_r \, t_0(\rho) + \theta_r \, t_1(\rho)$$
  where:
  $$t_0(\rho) = \frac{1}{n} \operatorname{tr}\!\left(A(\rho)^{-1}\right), \qquad t_1(\rho) = \frac{1}{n} \operatorname{tr}\!\left(A(\rho)^{-1} W\right)$$
- **Average Total Impact** (identical whether averaged over rows — "total impact to an observation" — or columns — "total impact from an observation"):
  $$\bar{M}_{\text{total}}(r) = \frac{1}{n} \mathbf{1}_n^\top S_r(W) \mathbf{1}_n$$
  - **Row-normalized $W$ without islands ($W \mathbf{1}_n = \mathbf{1}_n$)**: Since $A(\rho)^{-1} \mathbf{1}_n = (1 - \rho)^{-1} \mathbf{1}_n$:
    $$\bar{M}_{\text{total}}(r) = \frac{\beta_r + \theta_r}{1 - \rho}$$
  - **General $W$ (non-row-normalized or with islands)**: Solve two sparse linear systems $A(\rho) u = \mathbf{1}_n$ and $A(\rho) v = W \mathbf{1}_n$:
    $$\bar{M}_{\text{total}}(r) = \frac{1}{n} \left(\beta_r (\mathbf{1}_n^\top u) + \theta_r (\mathbf{1}_n^\top v)\right)$$
- **Average Indirect (Spillover) Impact**:
  $$\bar{M}_{\text{indirect}}(r) = \bar{M}_{\text{total}}(r) - \bar{M}_{\text{direct}}(r)$$

### 7.3 Fast & Exact Trace Evaluation ($t_0(\rho), t_1(\rho)$)

Two complementary methods are provided via `ImpactTraceMethod`:
1. **Exact Sparse LU Trace (`ImpactTraceMethod::Exact`)**:
   Solve $A(\rho) z_j = e_j$ in parallel across $j = 0, \dots, n-1$ using the sparse $L, U$ factors to obtain $t_0(\rho) = \frac{1}{n}\sum_j z_{jj}$ and $t_1(\rho) = \frac{1}{n}\sum_j (W z_j)_j$ (note also the algebraic identity $t_1(\rho) = \frac{t_0(\rho) - 1}{\rho}$ for $|\rho| > 10^{-6}$, while direct $(W z_j)_j$ avoids cancellation as $\rho \to 0$).
2. **LeSage & Pace (2009, §4.6.2) Power-Series Trace Expansion (`ImpactTraceMethod::PowerSeries { order, probes }`)**:
   Precompute $T_m = \frac{1}{n}\operatorname{tr}(W^m)$ for $m = 0, 1, \dots, Q$ **once** ($Q = 100$ default):
   - $T_0 = 1$, $T_1 = 0$, $T_2 = \frac{1}{n}\sum_{i,j} w_{ij} w_{ji}$ (exact!).
   - For $m = 3, \dots, Q$: either exact sparse traces (when $n \le 500$) or Hutchinson Rademacher trace estimation $\hat{T}_m = \frac{1}{n P} \sum_{p=1}^P v^{(p)\top} W^m v^{(p)}$ ($P = 200$ probes by default, parallelized via `std::thread::scope`).
   - For **any** Monte Carlo draw $\rho^{(b)}$ with $|\rho^{(b)}| < 1$:
     $$t_0(\rho^{(b)}) = \sum_{m=0}^{Q} (\rho^{(b)})^m T_m, \qquad t_1(\rho^{(b)}) = \sum_{m=0}^{Q-1} (\rho^{(b)})^m T_{m+1}$$
   - Truncation error bound for row-normalized $W$ ($\|W\|_\infty = 1$, $|T_m| \le 1$):
     $$|R_Q(\rho)| \le \frac{|\rho|^{Q+1}}{1 - |\rho|}$$
     (For $|\rho| \le 0.85$ and $Q = 100$, $|R_{100}| \le 5.8 \times 10^{-7}$; if $|\rho| > 0.85$, automatically increase $Q$ or switch to `Exact`!)

### 7.4 Parallel Monte Carlo Inference (LeSage & Pace 2009, §2.7)

Because $\bar{M}_{\text{direct}}(r), \bar{M}_{\text{indirect}}(r), \bar{M}_{\text{total}}(r)$ are nonlinear functions of $(\rho, \beta, \theta)$, standard errors and $p$-values are computed via parametric Monte Carlo simulation ($B$ draws, default $B = 1{,}000$ or $2{,}000$):
1. Extract parameter subvector $\hat{\psi} = [\hat{\beta}^\top, (\hat{\theta}^\top), \hat{\rho}]^\top$ and its asymptotic covariance submatrix $\hat{\Sigma}_{\psi}$ from Section 6.
2. Compute lower-triangular Cholesky factor $L_\Sigma$ such that $\hat{\Sigma}_\psi = L_\Sigma L_\Sigma^\top$ (returning `SpatialError::NotPositiveDefinite` if factorization fails).
3. In parallel via `std::thread::scope` with deterministic per-draw seeding:
   - Draw $z^{(b)} \sim \mathcal{N}(0, I)$ (Box-Muller / Marsaglia polar transform from `Xoshiro256PlusPlus`).
   - Form $\psi^{(b)} = \hat{\psi} + L_\Sigma z^{(b)}$.
   - **Stationarity rejection**: require $\rho^{(b)} \in (\omega_{\min}^{-1} + \delta, \omega_{\max}^{-1} - \delta)$. Reject and redraw if violated (abort with `SpatialError::StationarityRejectionExceeded` if rejection rate exceeds 50% after max attempts).
   - Evaluate $(\bar{M}_{\text{direct}}^{(b)}(r), \bar{M}_{\text{indirect}}^{(b)}(r), \bar{M}_{\text{total}}^{(b)}(r))$ for each non-intercept covariate $r$.
4. Across the $B$ accepted draws, compute for each impact component:
   - Point estimate evaluated at $\hat{\psi}$
   - Simulated mean $\bar{\mu}_{\text{MC}}$ and sample SD $s_{\text{MC}}$ (divisor $B - 1$) via Welford's algorithm
   - Simulated $z$-statistic $z = \hat{M} / s_{\text{MC}}$ (and $z_{\text{mean}} = \bar{\mu}_{\text{MC}} / s_{\text{MC}}$)
   - Two-sided normal $p$-value $\operatorname{erfc}(|z| / \sqrt{2})$ and empirical two-sided $p$-value $2 \min(\hat{P}(M^{(b)} \le 0), \hat{P}(M^{(b)} \ge 0))$
   - Percentile confidence intervals $(q_{\alpha/2}, q_{1 - \alpha/2})$ (default 95%: 2.5% and 97.5% linear-interpolated order statistics).

---

## 8. Numerical Stability, Parallel Determinism, and Edge Cases

### 8.1 Numerical Stability Protocols
1. **No `unwrap()` / `expect()`** anywhere in `spatial-core`. Every fallible operation returns `Result<T, SpatialError>`.
2. **Householder QR** for all OLS / GLS / auxiliary regressions: column-rank tolerance $|R_{jj}| > \epsilon_{\text{mach}} \cdot \max(n, k) \cdot \max_i |R_{ii}|$ detects rank-deficient $X$ or collinear $W X^*$ and returns `SpatialError::RankDeficientDesign`.
3. **Kahan / Neumaier summation & Welford's algorithm**: used for all means, variances, fourth moments $m_4$, log-determinant sums $\sum \ln|u_{ii}|$, and Monte Carlo summary statistics.
4. **Centered quadratic forms**: Moran's $I$, Geary's $C$, LISA, and Getis-Ord $G_i / G_i^*$ always center $z_i = y_i - \bar{y}$ before squaring or differencing.
5. **Complementary error function / Normal & Chi-squared CDF**: High-precision rational/series approximations in pure `f64` (`erfc` to $\le 10^{-15}$ relative error; regularized upper incomplete gamma $Q(a, x)$ for $\chi^2_\nu$ $p$-values via Lentz continued fraction and series expansion to $\le 10^{-14}$).

### 8.2 Deterministic Parallel PRNG (`Xoshiro256PlusPlus` + `SplitMix64`)
- Master `u64` seed expands into 4-word `Xoshiro256PlusPlus` states via `SplitMix64`.
- Parallel tasks (`std::thread::scope`) seed each logical work item (permutation index $m$, spatial unit $i$, or Monte Carlo draw $b$) deterministically from `(master_seed, item_id)` rather than from thread ID or dynamic work-stealing order.
- Guarantee: Running on 1 core vs. 16 cores produces **identical** floating-point results (up to deterministic reduction order enforced by fixed-index collection).

### 8.3 Edge-Case Behavior Matrix

| Condition | Handling |
|---|---|
| NaN or $\pm\infty$ in $y, X, W$, or coordinates | `Err(SpatialError::NonFiniteInput)` |
| Dimension mismatch ($y, X, W$) | `Err(SpatialError::DimensionMismatch)` |
| Zero-neighbor unit (island) | `Err(SpatialError::IslandDetected)` under `Reject`; zero row under `ZeroRow` |
| Constant $y$ ($\sum z_i^2 = 0$) | `Err(SpatialError::ConstantVariable)` |
| $n < 3$ (normality) or $n < 4$ (randomization) | `Err(SpatialError::InsufficientSampleSize)` |
| Rank-deficient $X$ or collinear $W X^*$ | `Err(SpatialError::RankDeficientDesign)` |
| Intercept column in $X$ for SDM | Automatically excluded from $W X^*$ under `AllNonConstant` |
| $\rho$ or $\lambda$ outside $(\omega_{\min}^{-1}, \omega_{\max}^{-1})$ | `Err(SpatialError::NonInvertibleSpatialMatrix)` / rejected in Brent |
| Zero distance between distinct units (inverse-distance $W$) | `Err(SpatialError::ZeroDistance)` |
| Non-positive-definite Fisher Information or covariance | `Err(SpatialError::NotPositiveDefinite)` |

---

## 9. Computational Complexity Summary

Let $n$ = spatial units, $\mathrm{nnz}$ = nonzeros in $W$ ($\approx k_{\text{nn}} n$), $p$ = covariates, $M$ = permutations, $B$ = MC impact draws, $q$ = Pace-Barry grid knots, $T$ = CPU threads, $\mathrm{nnz}(L+U)$ = sparse LU fill-in ($\approx O(n^{3/2})$ for 2D planar graphs after RCM/AMD ordering).

| Component | Time Complexity | Peak Space Complexity |
|---|---|---|
| $k$-NN weights construction | $O(n^2 \log k / T)$ (or spatial grid $O(n k)$) | $O(n k)$ |
| Queen/Rook polygon contiguity | $O(V \log V)$ ($V$ = total vertices) | $O(V + \mathrm{nnz})$ |
| Global Moran's $I$ / Geary's $C$ (analytical) | $O(\mathrm{nnz})$ | $O(n)$ |
| Global permutation test ($M$ perms) | $O(M \cdot \mathrm{nnz} / T)$ | $O(T n)$ |
| Local LISA / $G_i^*$ ($M$ conditional perms) | $O(M \cdot \mathrm{nnz} / T)$ | $O(n + T k_{\max})$ |
| Exact Sparse LU $\ln\det(I - \rho W)$ | $O(\mathrm{nnz}(L + U) \cdot d_{\text{fill}})$ | $O(\mathrm{nnz}(L + U))$ |
| Pace-Barry grid ($q$ knots + exact polish) | $O((q / T + 6) \cdot C_{\text{LU}})$ | $O(T \cdot \mathrm{nnz}(L + U))$ |
| SAR / SDM profile evaluation (given $\ln\det$) | $O(1)$ per Brent step ($O(n p^2)$ once) | $O(n p)$ |
| SEM profile evaluation (given $\ln\det$) | $O(n p^2)$ per Brent step | $O(n p)$ |
| Exact Fisher Information traces | $O(n \cdot \mathrm{nnz}(L + U) / T)$ | $O(\mathrm{nnz}(L + U) + T n)$ |
| LeSage-Pace MC impacts (power-series traces) | $O((P Q \, \mathrm{nnz} + B p Q) / T)$ | $O(B p + T n)$ |

---

## 10. Parity Verification Targets

Against R (`spdep`, `spatialreg`) and Python PySAL (`esda`, `spreg`) on the $n = 400$ reference datasets ($20 \times 20$ Queen contiguity and $k = 6$ asymmetric $k$-NN) and empirical CDC PLACES + ACS cross-sections:

| Estimator / Quantity | Parity Tolerance (Absolute Error) |
|---|---|
| Global Moran's $I$, $E[I]$, $\operatorname{Var}_N(I)$, $\operatorname{Var}_R(I)$, $Z_N, Z_R$ | $\le 10^{-10}$ |
| Global Geary's $C$, $\operatorname{Var}_N(C)$, $\operatorname{Var}_R(C)$, $Z_N, Z_R$ | $\le 10^{-10}$ |
| Local Moran's $I_i$, $E[I_i \mid z_i]$, $\operatorname{Var}(I_i \mid z_i)$ | $\le 10^{-10}$ |
| Local Getis-Ord $G_i$, $G_i^*$ | $\le 10^{-10}$ |
| Exact $\ln \det(I_n - \rho W)$ (Sparse LU & ExactEigen) | $\le 10^{-10}$ |
| SAR, SEM, SDM MLE ($\hat{\rho}$, $\hat{\lambda}$, $\hat{\beta}$, $\hat{\theta}$, $\hat{\sigma}^2_{\text{ML}}$, $\ell$) | $\le 10^{-7}$ |
| SAR, SEM, SDM asymptotic SEs & Anselin LM statistics | $\le 10^{-7}$ |
| LeSage-Pace Direct / Indirect / Total point impacts | $\le 10^{-7}$ |

---

## 11. Academic References

1. **Anselin, L. (1988).** *Spatial Econometrics: Methods and Models*. Kluwer Academic Publishers, Dordrecht.
2. **Anselin, L. (1995).** Local Indicators of Spatial Association—LISA. *Geographical Analysis*, 27(2), 93–115.
3. **Anselin, L., Bera, A. K., Florax, R., & Yoon, M. J. (1996).** Simple diagnostic tests for spatial dependence. *Regional Science and Urban Economics*, 26(1), 77–104.
4. **Barry, R. P., & Pace, R. K. (1999).** Monte Carlo estimates of the log determinant of large sparse matrices. *Linear Algebra and its Applications*, 289(1–3), 41–54.
5. **Benjamini, Y., & Hochberg, Y. (1995).** Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
6. **Bivand, R., Hauke, J., & Kossowski, T. (2013).** Computing the Jacobian in Gaussian spatial autoregressive models: An illustrated comparison of available methods. *Geographical Analysis*, 45(2), 150–179.
7. **Brent, R. P. (1973).** *Algorithms for Minimization without Derivatives*. Prentice-Hall, Englewood Cliffs, NJ.
8. **Cliff, A. D., & Ord, J. K. (1981).** *Spatial Processes: Models & Applications*. Pion, London.
9. **Geary, R. C. (1954).** The contiguity ratio and statistical mapping. *The Incorporated Statistician*, 5(3), 115–146.
10. **Getis, A., & Ord, J. K. (1992).** The analysis of spatial association by use of distance statistics. *Geographical Analysis*, 24(3), 189–206.
11. **Gilbert, J. R., & Peierls, T. (1988).** Sparse partial pivoting in time proportional to arithmetic operations. *SIAM Journal on Scientific and Statistical Computing*, 9(5), 862–874.
12. **Kelejian, H. H., & Prucha, I. R. (2010).** Specification and estimation of spatial autoregressive models with autoregressive and heteroskedastic disturbances. *Journal of Econometrics*, 157(1), 53–67.
13. **LeSage, J., & Pace, R. K. (2009).** *Introduction to Spatial Econometrics*. CRC Press / Chapman & Hall, Boca Raton, FL.
14. **Moran, P. A. P. (1950).** Notes on continuous stochastic phenomena. *Biometrika*, 37(1/2), 17–23.
15. **Ord, J. K. (1975).** Estimation methods for models of spatial interaction. *Journal of the American Statistical Association*, 70(349), 120–126.
16. **Ord, J. K., & Getis, A. (1995).** Local spatial autocorrelation statistics: Distributional issues and an application. *Geographical Analysis*, 27(4), 286–306.
17. **Pace, R. K., & Barry, R. (1997).** Quick computation of spatial autoregressive estimators. *Geographical Analysis*, 29(3), 232–247.
18. **Phipson, B., & Smyth, G. K. (2010).** Permutation P-values should never be zero: Calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39.
19. **Smirnov, O., & Anselin, L. (2001).** Fast maximum likelihood estimation of very large spatial autoregressive models: A characteristic polynomial approach. *Computational Statistics & Data Analysis*, 35(3), 301–319.
20. **Sokal, R. R., Oden, N. L., & Thomson, B. A. (1998).** Local spatial autocorrelation in a biological model. *Geographical Analysis*, 30(4), 331–354.
21. **Tiefelsdorf, M., Griffith, D. A., & Boots, B. (1999).** A variance-stabilizing coding scheme for spatial link matrices. *Environment and Planning A*, 31(1), 165–180.
