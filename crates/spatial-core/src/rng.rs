//! Zero-dependency deterministic pseudorandom number generation and parallel stream splitting.
//!
//! Uses `SplitMix64` for seed expansion and `Xoshiro256PlusPlus` / `Xoshiro256StarStar` for
//! high-throughput, statistically robust sampling across Monte Carlo impact draws and
//! 9,999-permutation inference.

use std::collections::HashMap;

use crate::error::{SpatialError, SpatialResult};

/// 64-bit SplitMix generator used to initialize and split `Xoshiro256` streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new `SplitMix64` generator from an arbitrary 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next mixed 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Deterministic `xoshiro256**` PRNG with 256-bit state and period `2^256 - 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Xoshiro256StarStar {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Initializes the 256-bit state from a single 64-bit seed via `SplitMix64`.
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let s0 = sm.next_u64();
        let s1 = sm.next_u64();
        let s2 = sm.next_u64();
        let s3 = sm.next_u64();
        let state = if (s0 | s1 | s2 | s3) == 0 {
            [1, 0, 0, 0]
        } else {
            [s0, s1, s2, s3]
        };
        Self {
            state,
            spare_normal: None,
        }
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform integer in `[0, upper)` using Lemire's unbiased nearly-divisionless method.
    #[inline]
    pub fn next_usize_bounded(&mut self, upper: usize) -> SpatialResult<usize> {
        if upper == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "upper",
                detail: "upper bound must be strictly positive".to_string(),
            });
        }
        let bound = upper as u64;
        let mut x = self.next_u64();
        let mut m = (x as u128) * (bound as u128);
        let mut l = m as u64;
        if l < bound {
            let threshold = bound.wrapping_neg() % bound;
            while l < threshold {
                x = self.next_u64();
                m = (x as u128) * (bound as u128);
                l = m as u64;
            }
        }
        Ok((m >> 64) as usize)
    }

    /// Generates an exact Rademacher sign (`-1.0` or `+1.0`) with equal probability.
    pub fn next_rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Generates a standard normal `N(0, 1)` variate via the Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// Generates a pair of independent `N(0, 1)` variates via the trigonometric Box-Muller transform.
    pub fn next_box_muller_pair(&mut self) -> (f64, f64) {
        let mut u1 = self.next_f64();
        while u1 <= 0.0 {
            u1 = self.next_f64();
        }
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }

    /// Generates a `Gamma(shape, scale)` variate via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> SpatialResult<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "shape",
                detail: format!("Gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "scale",
                detail: format!("Gamma scale must be finite and > 0, got {scale}"),
            });
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.next_standard_normal();
            let v_root = 1.0 + c * z;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            let z2 = z * z;
            if u < 1.0 - 0.0331 * z2 * z2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Generates a `Beta(alpha, beta)` variate via independent Gamma draws.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> SpatialResult<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let denom = x + y;
        if denom <= 0.0 || !denom.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "Xoshiro256StarStar::next_beta",
            });
        }
        Ok(x / denom)
    }

    /// Generates a `ChiSquared(df)` variate.
    pub fn next_chi2(&mut self, df: f64) -> SpatialResult<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "df",
                detail: format!("chi-squared df must be finite and > 0, got {df}"),
            });
        }
        self.next_gamma(0.5 * df, 2.0)
    }

    /// Generates a `Student-t(df)` variate.
    pub fn next_student_t(&mut self, df: f64) -> SpatialResult<f64> {
        let z = self.next_standard_normal();
        let chi2 = self.next_chi2(df)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a `Dirichlet(alphas)` simplex vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> SpatialResult<Vec<f64>> {
        if alphas.is_empty() {
            return Err(SpatialError::InvalidParameter {
                name: "alphas",
                detail: "Dirichlet concentration vector must be non-empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "Xoshiro256StarStar::next_dirichlet",
            });
        }
        for v in &mut draws {
            *v /= total;
        }
        Ok(draws)
    }

    /// Performs an in-place unbiased Fisher-Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> SpatialResult<()> {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize_bounded(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }
}

/// Deterministic `xoshiro256++` PRNG with 256-bit state and period `2^256 - 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Xoshiro256PlusPlus {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Initializes the 256-bit state from a single 64-bit seed via `SplitMix64`.
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let s0 = sm.next_u64();
        let s1 = sm.next_u64();
        let s2 = sm.next_u64();
        let s3 = sm.next_u64();
        let state = if (s0 | s1 | s2 | s3) == 0 {
            [1, 0, 0, 0]
        } else {
            [s0, s1, s2, s3]
        };
        Self {
            state,
            spare_normal: None,
        }
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform integer in `[0, upper)` using Lemire's unbiased nearly-divisionless method.
    #[inline]
    pub fn next_usize_bounded(&mut self, upper: usize) -> SpatialResult<usize> {
        if upper == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "upper",
                detail: "upper bound must be strictly positive".to_string(),
            });
        }
        let bound = upper as u64;
        let mut x = self.next_u64();
        let mut m = (x as u128) * (bound as u128);
        let mut l = m as u64;
        if l < bound {
            let threshold = bound.wrapping_neg() % bound;
            while l < threshold {
                x = self.next_u64();
                m = (x as u128) * (bound as u128);
                l = m as u64;
            }
        }
        Ok((m >> 64) as usize)
    }

    /// Generates an exact Rademacher sign (`-1.0` or `+1.0`) with equal probability.
    pub fn next_rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Generates a standard normal `N(0, 1)` variate via the Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// Generates a `Gamma(shape, scale)` variate via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> SpatialResult<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "shape",
                detail: format!("Gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "scale",
                detail: format!("Gamma scale must be finite and > 0, got {scale}"),
            });
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.next_standard_normal();
            let v_root = 1.0 + c * z;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            let z2 = z * z;
            if u < 1.0 - 0.0331 * z2 * z2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Generates a `Beta(alpha, beta)` variate via independent Gamma draws.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> SpatialResult<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let denom = x + y;
        if denom <= 0.0 || !denom.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "Xoshiro256PlusPlus::next_beta",
            });
        }
        Ok(x / denom)
    }

    /// Generates a `ChiSquared(df)` variate.
    pub fn next_chi2(&mut self, df: f64) -> SpatialResult<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(SpatialError::InvalidParameter {
                name: "df",
                detail: format!("chi-squared df must be finite and > 0, got {df}"),
            });
        }
        self.next_gamma(0.5 * df, 2.0)
    }

    /// Generates a `Student-t(df)` variate.
    pub fn next_student_t(&mut self, df: f64) -> SpatialResult<f64> {
        let z = self.next_standard_normal();
        let chi2 = self.next_chi2(df)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a `Dirichlet(alphas)` simplex vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> SpatialResult<Vec<f64>> {
        if alphas.is_empty() {
            return Err(SpatialError::InvalidParameter {
                name: "alphas",
                detail: "Dirichlet concentration vector must be non-empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "Xoshiro256PlusPlus::next_dirichlet",
            });
        }
        for v in &mut draws {
            *v /= total;
        }
        Ok(draws)
    }

    /// Performs an in-place unbiased Fisher-Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> SpatialResult<()> {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize_bounded(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }

    /// Draws `k` distinct ordered indices uniformly without replacement from `{0, ..., n - 1}`.
    ///
    /// Runs in `O(k)` time and `O(k)` space using sparse partial Fisher-Yates.
    pub fn sample_indices(
        &mut self,
        n: usize,
        k: usize,
        out: &mut Vec<usize>,
    ) -> SpatialResult<()> {
        if k > n {
            return Err(SpatialError::InvalidParameter {
                name: "k",
                detail: format!("cannot sample {k} distinct indices from population of size {n}"),
            });
        }
        out.clear();
        if k == 0 {
            return Ok(());
        }
        out.reserve(k);
        if k <= 32 {
            let mut overrides = [(0usize, 0usize); 32];
            let mut ov_len = 0usize;
            for r in 0..k {
                let u = r + self.next_usize_bounded(n - r)?;
                let val_u = small_override_get(&overrides[..ov_len], u).unwrap_or(u);
                if u != r {
                    let val_r = small_override_get(&overrides[..ov_len], r).unwrap_or(r);
                    small_override_set(&mut overrides, &mut ov_len, u, val_r);
                }
                out.push(val_u);
            }
        } else {
            let mut overrides: HashMap<usize, usize> = HashMap::with_capacity(k);
            for r in 0..k {
                let u = r + self.next_usize_bounded(n - r)?;
                let val_u = overrides.get(&u).copied().unwrap_or(u);
                if u != r {
                    let val_r = overrides.get(&r).copied().unwrap_or(r);
                    overrides.insert(u, val_r);
                }
                out.push(val_u);
            }
        }
        Ok(())
    }

    /// Draws `k` distinct ordered indices uniformly without replacement from `{0, ..., n - 1} \ {exclude}`.
    ///
    /// Runs in `O(k)` time and `O(k)` space for conditional permutation inference in LISA and Getis-Ord `Gi*`.
    pub fn sample_indices_excluding(
        &mut self,
        n: usize,
        k: usize,
        exclude: usize,
        out: &mut Vec<usize>,
    ) -> SpatialResult<()> {
        if n == 0 || exclude >= n {
            return Err(SpatialError::InvalidParameter {
                name: "exclude",
                detail: format!("exclude index {exclude} out of bounds for n = {n}"),
            });
        }
        let m = n - 1;
        if k > m {
            return Err(SpatialError::InvalidParameter {
                name: "k",
                detail: format!(
                    "cannot sample {k} distinct indices from population of size {m} (excluding {exclude})"
                ),
            });
        }
        out.clear();
        if k == 0 {
            return Ok(());
        }
        out.reserve(k);
        if k <= 32 {
            let mut overrides = [(0usize, 0usize); 32];
            let mut ov_len = 0usize;
            for r in 0..k {
                let u = r + self.next_usize_bounded(m - r)?;
                let val_u = small_override_get(&overrides[..ov_len], u).unwrap_or(u);
                if u != r {
                    let val_r = small_override_get(&overrides[..ov_len], r).unwrap_or(r);
                    small_override_set(&mut overrides, &mut ov_len, u, val_r);
                }
                let mapped = if val_u >= exclude { val_u + 1 } else { val_u };
                out.push(mapped);
            }
        } else {
            let mut overrides: HashMap<usize, usize> = HashMap::with_capacity(k);
            for r in 0..k {
                let u = r + self.next_usize_bounded(m - r)?;
                let val_u = overrides.get(&u).copied().unwrap_or(u);
                if u != r {
                    let val_r = overrides.get(&r).copied().unwrap_or(r);
                    overrides.insert(u, val_r);
                }
                let mapped = if val_u >= exclude { val_u + 1 } else { val_u };
                out.push(mapped);
            }
        }
        Ok(())
    }
}

#[inline]
fn small_override_get(entries: &[(usize, usize)], key: usize) -> Option<usize> {
    for &(k, v) in entries {
        if k == key {
            return Some(v);
        }
    }
    None
}

#[inline]
fn small_override_set(entries: &mut [(usize, usize); 32], len: &mut usize, key: usize, val: usize) {
    for entry in entries.iter_mut().take(*len) {
        if entry.0 == key {
            entry.1 = val;
            return;
        }
    }
    if *len < entries.len() {
        entries[*len] = (key, val);
        *len += 1;
    }
}

/// Derives an independent deterministic RNG stream for logical work item `task_id`.
///
/// Seeding by `(master_seed, task_id)` guarantees identical Monte Carlo and permutation
/// results regardless of thread count in `std::thread::scope`.
#[must_use]
pub fn derive_task_rng(master_seed: u64, task_id: u64) -> Xoshiro256PlusPlus {
    let mixed =
        SplitMix64::new(master_seed ^ task_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)).next_u64();
    Xoshiro256PlusPlus::seed_from_u64(mixed)
}

/// Precomputed `(bound, threshold)` pairs for zero-division-setup unbiased index sampling in hot permutation loops.
#[derive(Debug, Clone)]
pub(crate) struct BoundedSamplerTable {
    entries: Vec<(u64, u64)>,
}

impl BoundedSamplerTable {
    /// Precomputes unbiased rejection thresholds for population size `pop_size` and draw count up to `max_k`.
    #[must_use]
    pub(crate) fn new(pop_size: usize, max_k: usize) -> Self {
        let cap = max_k.min(pop_size);
        let mut entries = Vec::with_capacity(cap);
        for r in 0..cap {
            let bound = (pop_size - r) as u64;
            let threshold = bound.wrapping_neg() % bound;
            entries.push((bound, threshold));
        }
        Self { entries }
    }

    #[inline]
    fn draw_offset(&self, rng: &mut Xoshiro256PlusPlus, r: usize) -> usize {
        let (bound, threshold) = self.entries[r];
        let mut x = rng.next_u64();
        let mut m = (x as u128) * (bound as u128);
        let mut l = m as u64;
        if l < bound {
            while l < threshold {
                x = rng.next_u64();
                m = (x as u128) * (bound as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }
}

impl Xoshiro256PlusPlus {
    /// Zero-allocation fast partial Fisher-Yates draw of `out.len()` distinct indices from `{0, ..., n - 1}`.
    ///
    /// Produces the exact same index sequence as [`Self::sample_indices`] without inner `Vec` mutations or threshold divisions.
    #[inline]
    pub(crate) fn sample_indices_into_fast(
        &mut self,
        table: &BoundedSamplerTable,
        out: &mut [usize],
        scratch_map: &mut HashMap<usize, usize>,
    ) {
        let k = out.len();
        if k == 0 {
            return;
        }
        if k <= 8 {
            let mut overrides = [(0usize, 0usize); 8];
            let mut ov_len = 0usize;
            for (r, slot) in out.iter_mut().enumerate() {
                let u = r + table.draw_offset(self, r);
                if r == 0 {
                    if u != 0 && k > 1 {
                        overrides[0] = (u, 0);
                        ov_len = 1;
                    }
                    *slot = u;
                    continue;
                }
                let val_u = small_override_get(&overrides[..ov_len], u).unwrap_or(u);
                if u != r && r + 1 < k {
                    let val_r = small_override_get(&overrides[..ov_len], r).unwrap_or(r);
                    small_override_set8(&mut overrides, &mut ov_len, u, val_r);
                }
                *slot = val_u;
            }
        } else if k <= 32 {
            let mut overrides = [(0usize, 0usize); 32];
            let mut ov_len = 0usize;
            for (r, slot) in out.iter_mut().enumerate() {
                let u = r + table.draw_offset(self, r);
                let val_u = small_override_get(&overrides[..ov_len], u).unwrap_or(u);
                if u != r {
                    let val_r = small_override_get(&overrides[..ov_len], r).unwrap_or(r);
                    small_override_set(&mut overrides, &mut ov_len, u, val_r);
                }
                *slot = val_u;
            }
        } else {
            scratch_map.clear();
            for (r, slot) in out.iter_mut().enumerate() {
                let u = r + table.draw_offset(self, r);
                let val_u = scratch_map.get(&u).copied().unwrap_or(u);
                if u != r {
                    let val_r = scratch_map.get(&r).copied().unwrap_or(r);
                    scratch_map.insert(u, val_r);
                }
                *slot = val_u;
            }
        }
    }

    /// Zero-allocation fast partial Fisher-Yates draw of `out.len()` distinct indices from `{0, ..., n - 1} \ {exclude}`.
    ///
    /// `table` must be initialized with `pop_size = n - 1`. Produces the exact same index sequence as [`Self::sample_indices_excluding`].
    #[inline]
    pub(crate) fn sample_indices_excluding_into_fast(
        &mut self,
        table: &BoundedSamplerTable,
        exclude: usize,
        out: &mut [usize],
        scratch_map: &mut HashMap<usize, usize>,
    ) {
        let k = out.len();
        if k == 0 {
            return;
        }
        if k <= 8 {
            let mut overrides = [(0usize, 0usize); 8];
            let mut ov_len = 0usize;
            for (r, slot) in out.iter_mut().enumerate() {
                let u = r + table.draw_offset(self, r);
                if r == 0 {
                    if u != 0 && k > 1 {
                        overrides[0] = (u, 0);
                        ov_len = 1;
                    }
                    *slot = if u >= exclude { u + 1 } else { u };
                    continue;
                }
                let val_u = small_override_get(&overrides[..ov_len], u).unwrap_or(u);
                if u != r && r + 1 < k {
                    let val_r = small_override_get(&overrides[..ov_len], r).unwrap_or(r);
                    small_override_set8(&mut overrides, &mut ov_len, u, val_r);
                }
                *slot = if val_u >= exclude { val_u + 1 } else { val_u };
            }
        } else if k <= 32 {
            let mut overrides = [(0usize, 0usize); 32];
            let mut ov_len = 0usize;
            for (r, slot) in out.iter_mut().enumerate() {
                let u = r + table.draw_offset(self, r);
                let val_u = small_override_get(&overrides[..ov_len], u).unwrap_or(u);
                if u != r {
                    let val_r = small_override_get(&overrides[..ov_len], r).unwrap_or(r);
                    small_override_set(&mut overrides, &mut ov_len, u, val_r);
                }
                *slot = if val_u >= exclude { val_u + 1 } else { val_u };
            }
        } else {
            scratch_map.clear();
            for (r, slot) in out.iter_mut().enumerate() {
                let u = r + table.draw_offset(self, r);
                let val_u = scratch_map.get(&u).copied().unwrap_or(u);
                if u != r {
                    let val_r = scratch_map.get(&r).copied().unwrap_or(r);
                    scratch_map.insert(u, val_r);
                }
                *slot = if val_u >= exclude { val_u + 1 } else { val_u };
            }
        }
    }
}

#[inline]
fn small_override_set8(entries: &mut [(usize, usize); 8], len: &mut usize, key: usize, val: usize) {
    for entry in entries.iter_mut().take(*len) {
        if entry.0 == key {
            entry.1 = val;
            return;
        }
    }
    if *len < entries.len() {
        entries[*len] = (key, val);
        *len += 1;
    }
}
