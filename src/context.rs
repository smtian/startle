//! Start context: a position-specific model of the bases around a start
//! codon, learned per genome.
//!
//! The window is [`UP`] bases upstream of the start codon (`[-35, -1]`) and
//! the [`DOWN`] bases after it (`[+3, +18)`).
//!
//! **Upstream model (M1-v2 Dual-Seed + BIC):** the upstream `[-35, -1]`
//! window is split into two non-overlapping regions:
//! - Distal shifted region `D = [-35, -4]` (32 bp, slots `0..32`).
//! - Proximal fixed region `P = [-3, -1]` (3 bp, slots `32..35`).
//!
//! Three latent classes share this structure (with a BIC guard allowing a
//! clean 2-class fallback when the third class is unsupported):
//! - Class 0: shifted 6-mer motif over `S0 = [-20, -9]` (`12` offsets) +
//!   spacer prior `tau0` + proximal PWM `phi0`.
//! - Class 1: shifted 6-mer motif over `S1 = [-34, -11]` (`24` offsets) +
//!   spacer prior `tau1` + proximal PWM `phi1`.
//! - Class 2: distal background `B_D` + proximal PWM `phi2`.
//!
//! Initialization is 100% deterministic (zero RNG, zero hardcoded motifs):
//! 1. Stage 1 fits a 2-class EM (Class 0 seeded from the top information-gain
//!    6-mer in `D0 = [-20, -4]` with `0.70/0.10`, plus background Class bg).
//! 2. Stage 2 builds two candidate Class 1 seeds on the Stage-1 residual
//!    weights `w_res = 1 - r(0)`:
//!    - Seed A (degenerate localized): max 6-bp residual positional KL window
//!      over `S1`, initialized directly from `P_res` and Laplace-decay `tau1`.
//!    - Seed B (sharp shifted): max residual information-gain 6-mer in
//!      `[-34, -6]` with shifted min Hamming distance `>= 3` from `m0*`,
//!      `0.70/0.10` PWM and 1-mismatch empirical `tau1`.
//! 3. Stage 3 fits 3-class EM from both seeds and picks the higher log-
//!    likelihood `L3`. If `2 * N_eff * (L3 - L2) <= 51 * ln(N_eff)`, the
//!    cleaner Stage-1 2-class model is kept.
//!
//! **Balanced alternatives:** `Q_D` and `Q_P` are the mean of two
//! distributions, one from the candidates *upstream* of the chosen start in
//! its ORF and one from those *downstream* of it,
//! `Q = ½ P(b | upstream other) + ½ P(b | downstream other)`. This avoids
//! rewarding intergenic/too-long upstream starts in GC-rich genomes.
//!
//! The downstream part `[+3, +18)` (`UP..LEN`) stays the original single
//! position-specific log-ratio model unchanged.
//!
//! The weights are **centred** when requested: the mean weight of the
//! training genes' starts is subtracted, so a typical real start scores zero.
//!
//! Bases off the contig, or not A/C/G/T, add nothing; 5'-partial genes have
//! weight zero.

use crate::orfs::Orf;

/// Bases upstream of the start codon in the window (`[-35, -1]`).
pub const UP: usize = 35;

/// Bases after the start codon in the window (`[+3, +18)`).
pub const DOWN: usize = 15;

/// Total slots in the context window (`UP + DOWN`).
pub const LEN: usize = UP + DOWN;

/// Legacy 2-class count used by `startle-model v1` serialization.
pub const UPSTREAM_CLASSES: usize = 2;

/// Distal shifted region `D = [-35, -4]` (slots `0..32`).
const DISTAL_LEN: usize = 32;

/// Proximal fixed region `P = [-3, -1]` (slots `32..35`).
const PROX_LEN: usize = 3;

/// Width of both shifted motifs.
const MOTIF_W: usize = 6;

/// `S0 = [-20, -9]` -> window indices `15..=26` (`12` offsets; motif reaches `-4`).
const S0_START: usize = 15;
const S0_LEN: usize = 12;

/// `S1 = [-34, -11]` -> window indices `1..=24` (`24` offsets; motif reaches `-6`).
const S1_START: usize = 1;
const S1_LEN: usize = 24;

/// Residual positional KL scan region `[-34, -6]` -> indices `1..30` (`29` bp).
const RES_START: usize = 1;
const RES_LEN: usize = 29;

/// Number of 6-mers (`4^6`).
const N_KMERS: usize = 4096;

/// Dirichlet pseudocount used across M1-v2.
const ALPHA: f64 = 1.0;

/// Minimum effective positive gene count (`N_eff`) required to fit M1-v2;
/// smaller inputs fall back to the legacy 2-class fixed-position PWM.
const MIN_M1_EFF: f64 = 200.0;

/// Maximum EM iterations for the legacy 2-class fixed-position PWM fallback.
const MIXTURE_ITERATIONS: usize = 30;

/// Stage-1 (2-class) EM iteration limit.
const STAGE1_MAX_ITER: usize = 20;

/// Stage-3 dual-seed race iteration limit.
const STAGE3_RACE_ITER: usize = 15;

/// Extra iterations for the winning Stage-3 seed after the race.
const STAGE3_FINISH_ITER: usize = 20;

/// Warm-start EM iteration limit for subsequent outer-loop rounds.
const WARM_MAX_ITER: usize = 15;

/// Log-likelihood convergence threshold for Stage-1 EM.
const STAGE1_TOL: f64 = 1e-5;

/// Log-likelihood convergence threshold for Stage-3 race/finish and warm-start EM.
const EM_FAST_TOL: f64 = 1e-4;

/// Extra free parameters when adding Class 1 (`1 + 23 + 18 + 9 = 51`).
const BIC_DELTA_K: f64 = 51.0;

/// Minimum allowed probability in validated serialized M1-v2 parameters.
/// Guarantees every ratio and likelihood stays strictly finite and non-zero.
const MIN_M1_PROB: f64 = 1e-30;

/// A start's window as base indices, [`NONE`] where there is no base.
pub type Window = [u8; LEN];

/// No base at a window slot: off the sequence, or not A/C/G/T (the same
/// code as in an encoded sequence).
const NONE: u8 = crate::code::NO_BASE;

/// Which M1-v2 variant was selected by the dual-seed + BIC procedure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum M1Variant {
    SeedA,
    SeedB,
    TwoClassBic,
}

impl M1Variant {
    pub fn as_str(self) -> &'static str {
        match self {
            M1Variant::SeedA => "SeedA",
            M1Variant::SeedB => "SeedB",
            M1Variant::TwoClassBic => "2-Class BIC",
        }
    }
}

/// Non-serialized Round-2 metadata carried across in-memory warm-start rounds
/// so diagnostic logs keep the locked seed and BIC fields instead of placeholders.
#[derive(Clone, Copy, Debug)]
pub struct M1WarmMeta {
    pub l2: f64,
    pub l3_a: f64,
    pub l3_b: f64,
    pub bic_gain: f64,
    pub bic_thresh: f64,
    pub seed_m0: usize,
    pub seed_m1_b: usize,
    pub s1_star_idx: usize,
    pub i1_star: f64,
    pub iters_s1: usize,
}

/// Raw fitted M1-v2 parameters (for exact round-trip serialization).
#[derive(Clone, Debug, PartialEq)]
pub struct M1Params {
    pub has_c1: bool,
    pub variant: M1Variant,
    pub pi3: [f64; 3],
    pub theta0: [[f64; 4]; MOTIF_W],
    pub tau0: [f64; S0_LEN],
    pub theta1: [[f64; 4]; MOTIF_W],
    pub tau1: [f64; S1_LEN],
    pub phi: [[[f64; 4]; PROX_LEN]; 3],
    pub bd: [[f64; 4]; DISTAL_LEN],
    pub qd: [[f64; 4]; DISTAL_LEN],
    pub qp: [[f64; 4]; PROX_LEN],
}

impl M1Params {
    /// Total number of `f64` entries serialized on the `m1v2` line.
    pub const N_FLOATS: usize =
        3 + MOTIF_W * 4 + S0_LEN + MOTIF_W * 4 + S1_LEN + 3 * PROX_LEN * 4 + DISTAL_LEN * 4 + DISTAL_LEN * 4 + PROX_LEN * 4;

    pub fn to_floats(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(Self::N_FLOATS);
        out.extend_from_slice(&self.pi3);
        for row in &self.theta0 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.tau0);
        for row in &self.theta1 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.tau1);
        for cls in &self.phi {
            for row in cls {
                out.extend_from_slice(row);
            }
        }
        for row in &self.bd {
            out.extend_from_slice(row);
        }
        for row in &self.qd {
            out.extend_from_slice(row);
        }
        for row in &self.qp {
            out.extend_from_slice(row);
        }
        debug_assert_eq!(out.len(), Self::N_FLOATS);
        out
    }

    pub fn from_raw(has_c1: bool, variant: u8, f: &[f64]) -> Option<Self> {
        if f.len() != Self::N_FLOATS {
            return None;
        }
        let variant = match variant {
            0 => M1Variant::SeedA,
            1 => M1Variant::SeedB,
            2 => M1Variant::TwoClassBic,
            _ => return None,
        };
        for (idx, &v) in f.iter().enumerate() {
            if !v.is_finite() || v > 1.0 {
                return None;
            }
            let allow_zero = !has_c1 && idx == 1; // pi3[1] is stored as 0.0 for 2-class BIC.
            if allow_zero {
                if v < 0.0 {
                    return None;
                }
            } else if v < MIN_M1_PROB {
                return None;
            }
        }
        let mut i = 0usize;
        let pi3 = [f[i], f[i + 1], f[i + 2]];
        i += 3;
        let mut theta0 = [[0.0; 4]; MOTIF_W];
        for row in &mut theta0 {
            row.copy_from_slice(&f[i..i + 4]);
            i += 4;
        }
        let mut tau0 = [0.0; S0_LEN];
        tau0.copy_from_slice(&f[i..i + S0_LEN]);
        i += S0_LEN;
        let mut theta1 = [[0.0; 4]; MOTIF_W];
        for row in &mut theta1 {
            row.copy_from_slice(&f[i..i + 4]);
            i += 4;
        }
        let mut tau1 = [0.0; S1_LEN];
        tau1.copy_from_slice(&f[i..i + S1_LEN]);
        i += S1_LEN;
        let mut phi = [[[0.0; 4]; PROX_LEN]; 3];
        for cls in &mut phi {
            for row in cls {
                row.copy_from_slice(&f[i..i + 4]);
                i += 4;
            }
        }
        let mut bd = [[0.0; 4]; DISTAL_LEN];
        for row in &mut bd {
            row.copy_from_slice(&f[i..i + 4]);
            i += 4;
        }
        let mut qd = [[0.0; 4]; DISTAL_LEN];
        for row in &mut qd {
            row.copy_from_slice(&f[i..i + 4]);
            i += 4;
        }
        let mut qp = [[0.0; 4]; PROX_LEN];
        for row in &mut qp {
            row.copy_from_slice(&f[i..i + 4]);
            i += 4;
        }
        debug_assert_eq!(i, Self::N_FLOATS);
        Some(Self { has_c1, variant, pi3, theta0, tau0, theta1, tau1, phi, bd, qd, qp })
    }

    pub fn variant_code(self_var: M1Variant) -> u8 {
        match self_var {
            M1Variant::SeedA => 0,
            M1Variant::SeedB => 1,
            M1Variant::TwoClassBic => 2,
        }
    }
}

/// Read-only diagnostic summary of a fitted M1-v2 upstream model.
#[derive(Clone, Debug, PartialEq)]
pub struct M1Summary {
    pub variant: M1Variant,
    pub n_eff: f64,
    pub l2: f64,
    pub l3_a: f64,
    pub l3_b: f64,
    pub l3_best: f64,
    pub bic_gain: f64,
    pub bic_thresh: f64,
    pub seed_m0: String,
    pub seed_m1_b: String,
    pub s1_star_offset: isize,
    pub i1_star: f64,
    pub iters_s1: usize,
    pub iters_s3_a: usize,
    pub iters_s3_b: usize,
    pub pi: Vec<f64>,
    pub m0_consensus: String,
    pub m0_max_probs: [f64; MOTIF_W],
    pub tau0_peak_offset: isize,
    pub tau0_peak_prob: f64,
    pub m1_consensus: Option<String>,
    pub m1_max_probs: Option<[f64; MOTIF_W]>,
    pub tau1_peak_offset: Option<isize>,
    pub tau1_peak_prob: Option<f64>,
    pub prox_dom: Vec<String>,
}

/// The position of window slot `k` for a start codon at `pos` (strand
/// coordinates), if it is on the sequence (of length `n`).
fn slot(pos: usize, k: usize, n: usize) -> Option<usize> {
    let p = if k < UP { (pos + k).checked_sub(UP)? } else { pos + 3 + (k - UP) };
    (p < n).then_some(p)
}

fn base(b: u8) -> Option<usize> {
    match b {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' => Some(3),
        _ => None,
    }
}

fn base_char(b: usize) -> char {
    match b {
        0 => 'A',
        1 => 'C',
        2 => 'G',
        3 => 'T',
        _ => 'N',
    }
}

fn kmer_to_string(code: usize) -> String {
    let mut s = String::with_capacity(MOTIF_W);
    for j in 0..MOTIF_W {
        let shift = 2 * (MOTIF_W - 1 - j);
        s.push(base_char((code >> shift) & 3));
    }
    s
}

fn kmer_to_bases(code: usize) -> [u8; MOTIF_W] {
    std::array::from_fn(|j| ((code >> (2 * (MOTIF_W - 1 - j))) & 3) as u8)
}

fn encode_kmer(slice: &[u8]) -> Option<usize> {
    let mut code = 0usize;
    for &b in slice {
        if b >= 4 {
            return None;
        }
        code = (code << 2) | (b as usize);
    }
    Some(code)
}

fn pwm_consensus(theta: &[[f64; 4]; MOTIF_W]) -> (String, [f64; MOTIF_W]) {
    let mut s = String::with_capacity(MOTIF_W);
    let mut maxp = [0.0f64; MOTIF_W];
    for j in 0..MOTIF_W {
        let mut bi = 0usize;
        let mut bp = theta[j][0];
        for b in 1..4 {
            if theta[j][b] > bp {
                bp = theta[j][b];
                bi = b;
            }
        }
        s.push(base_char(bi));
        maxp[j] = bp;
    }
    (s, maxp)
}

fn argmax_prob<const N: usize>(p: &[f64; N]) -> (usize, f64) {
    let mut bi = 0usize;
    let mut bp = p[0];
    for i in 1..N {
        if p[i] > bp {
            bp = p[i];
            bi = i;
        }
    }
    (bi, bp)
}

/// Min full-length shifted Hamming distance over `delta in -2..=2`
/// (shifted-out positions count as mismatches).
fn shifted_min_hamming(m0: &[u8; MOTIF_W], cand_code: usize) -> usize {
    let c = kmer_to_bases(cand_code);
    let mut best = MOTIF_W;
    for delta in -2isize..=2 {
        let j_start = 0isize.max(-delta) as usize;
        let j_end = (MOTIF_W as isize).min(MOTIF_W as isize - delta) as usize;
        let overlap = j_end - j_start;
        let mut mism = 0usize;
        for j in j_start..j_end {
            let cj = (j as isize + delta) as usize;
            if c[cj] != m0[j] {
                mism += 1;
            }
        }
        let dist = (MOTIF_W - overlap) + mism;
        if dist < best {
            best = dist;
        }
    }
    best
}

/// The base indices of the window around a start at `pos` on `seq`.
fn window(seq: &[u8], pos: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..LEN).filter_map(move |k| slot(pos, k, seq.len()).and_then(|p| base(seq[p])).map(|b| (k, b)))
}

/// The window around a start at `pos` on `seq`, as an array.
fn window_array(seq: &[u8], pos: usize) -> Window {
    let mut w = [NONE; LEN];
    for (k, b) in window(seq, pos) {
        w[k] = b as u8;
    }
    w
}

/// The window around a start at `pos`, from an encoded sequence's bases
/// ([`crate::code::Encoded::bases`]): as [`window_array`] on the sequence.
pub fn window_encoded(bases: &[u8], pos: usize) -> Window {
    if pos >= UP && pos + 3 + DOWN <= bases.len() {
        let mut w = [NONE; LEN];
        w[..UP].copy_from_slice(&bases[pos - UP..pos]);
        w[UP..].copy_from_slice(&bases[pos + 3..pos + 3 + DOWN]);
        w
    } else {
        std::array::from_fn(|k| slot(pos, k, bases.len()).map_or(NONE, |p| bases[p]))
    }
}

/// The sum of per-slot log probabilities `lp` over `slots` of window `x`.
fn log_probs(counts: &[[f64; 4]]) -> Vec<[f64; 4]> {
    counts
        .iter()
        .map(|c| {
            let t: f64 = c.iter().sum();
            std::array::from_fn(|b| (c[b] / t).ln())
        })
        .collect()
}

fn log_lik(lp: &[[f64; 4]], x: &Window, slots: std::ops::Range<usize>) -> f64 {
    slots.filter(|&k| x[k] != NONE).map(|k| lp[k][x[k] as usize]).sum()
}

/// Pre-built branchless 2-base pair lookup tables for a 2-class upstream
/// mixture model (legacy `ContextStats::model()` path).
#[derive(Clone, Debug, PartialEq)]
struct TwoClassTables {
    up_pairs: [[[f64; 2]; 25]; UP / 2],
    up_last: [[f64; 2]; 5],
    down_pairs: [[f64; 25]; DOWN / 2],
    down_last: [f64; 5],
}

impl TwoClassTables {
    fn new(lp0: &[[f64; 4]], lp1: &[[f64; 4]], other: &[[f64; 4]], w: &[[f64; 4]]) -> Box<Self> {
        let mut t = Box::new(TwoClassTables {
            up_pairs: [[[0.0; 2]; 25]; UP / 2],
            up_last: [[0.0; 2]; 5],
            down_pairs: [[0.0; 25]; DOWN / 2],
            down_last: [0.0; 5],
        });
        for (p, pairs) in t.up_pairs.iter_mut().enumerate() {
            let k0 = 2 * p;
            let k1 = k0 + 1;
            let mut s0 = [[0.0f64; 2]; 5];
            let mut s1 = [[0.0f64; 2]; 5];
            for b in 0..4 {
                s0[b] = [lp0[k0][b] - other[k0][b], lp1[k0][b] - other[k0][b]];
                s1[b] = [lp0[k1][b] - other[k1][b], lp1[k1][b] - other[k1][b]];
            }
            for (b0, v0) in s0.iter().enumerate() {
                for (b1, v1) in s1.iter().enumerate() {
                    pairs[b0 * 5 + b1] = [v0[0] + v1[0], v0[1] + v1[1]];
                }
            }
        }
        if UP % 2 == 1 {
            let k = UP - 1;
            for b in 0..4 {
                t.up_last[b] = [lp0[k][b] - other[k][b], lp1[k][b] - other[k][b]];
            }
        }
        for (p, pairs) in t.down_pairs.iter_mut().enumerate() {
            let k0 = UP + 2 * p;
            let k1 = k0 + 1;
            let mut s0 = [0.0f64; 5];
            let mut s1 = [0.0f64; 5];
            s0[..4].copy_from_slice(&w[k0]);
            s1[..4].copy_from_slice(&w[k1]);
            for (b0, &v0) in s0.iter().enumerate() {
                for (b1, &v1) in s1.iter().enumerate() {
                    pairs[b0 * 5 + b1] = v0 + v1;
                }
            }
        }
        if DOWN % 2 == 1 {
            t.down_last[..4].copy_from_slice(&w[LEN - 1]);
        }
        t
    }

    #[inline]
    fn score_one(&self, lw0: f64, lw1: f64, x: &Window) -> f64 {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        for (p, row) in self.up_pairs.iter().enumerate() {
            let idx = (x[2 * p].min(NONE) as usize) * 5 + (x[2 * p + 1].min(NONE) as usize);
            let v = row[idx];
            s0 += v[0];
            s1 += v[1];
        }
        if UP % 2 == 1 {
            let v = self.up_last[x[UP - 1].min(NONE) as usize];
            s0 += v[0];
            s1 += v[1];
        }
        let mut d = 0.0;
        for (p, row) in self.down_pairs.iter().enumerate() {
            let idx = (x[UP + 2 * p].min(NONE) as usize) * 5 + (x[UP + 2 * p + 1].min(NONE) as usize);
            d += row[idx];
        }
        if DOWN % 2 == 1 {
            d += self.down_last[x[LEN - 1].min(NONE) as usize];
        }
        crate::coding::log_sum_exp2(lw0 + s0, lw1 + s1) + d
    }

    #[inline]
    fn score_batch4(&self, lw0: f64, lw1: f64, offset: f64, xs: &[Window; BATCH], out: &mut Vec<f64>) {
        let mut acc = [[0.0f64; 2]; BATCH];
        for (p, row) in self.up_pairs.iter().enumerate() {
            let k0 = 2 * p;
            let k1 = k0 + 1;
            for j in 0..BATCH {
                let x = &xs[j];
                let idx = (x[k0].min(NONE) as usize) * 5 + (x[k1].min(NONE) as usize);
                let v = row[idx];
                acc[j][0] += v[0];
                acc[j][1] += v[1];
            }
        }
        if UP % 2 == 1 {
            for j in 0..BATCH {
                let v = self.up_last[xs[j][UP - 1].min(NONE) as usize];
                acc[j][0] += v[0];
                acc[j][1] += v[1];
            }
        }
        let mut down = [0.0f64; BATCH];
        for (p, row) in self.down_pairs.iter().enumerate() {
            let k0 = UP + 2 * p;
            let k1 = k0 + 1;
            for j in 0..BATCH {
                let x = &xs[j];
                let idx = (x[k0].min(NONE) as usize) * 5 + (x[k1].min(NONE) as usize);
                down[j] += row[idx];
            }
        }
        if DOWN % 2 == 1 {
            for j in 0..BATCH {
                down[j] += self.down_last[xs[j][LEN - 1].min(NONE) as usize];
            }
        }
        for j in 0..BATCH {
            let up = crate::coding::log_sum_exp2(lw0 + acc[j][0], lw1 + acc[j][1]);
            out.push((up + down[j]) - offset);
        }
    }
}

/// Build a 2-base pair lookup table for `lp1[k][b] - lp0[k][b]` over `0..UP`
/// (used in legacy 2-class MAP-EM).
fn delta_pair_table(lp0: &[[f64; 4]], lp1: &[[f64; 4]]) -> ([[f64; 25]; UP / 2], [f64; 5]) {
    let mut pairs = [[0.0f64; 25]; UP / 2];
    for (p, row) in pairs.iter_mut().enumerate() {
        let k0 = 2 * p;
        let k1 = k0 + 1;
        let mut d0 = [0.0f64; 5];
        let mut d1 = [0.0f64; 5];
        for b in 0..4 {
            d0[b] = lp1[k0][b] - lp0[k0][b];
            d1[b] = lp1[k1][b] - lp0[k1][b];
        }
        for (b0, &v0) in d0.iter().enumerate() {
            for (b1, &v1) in d1.iter().enumerate() {
                row[b0 * 5 + b1] = v0 + v1;
            }
        }
    }
    let mut last = [0.0f64; 5];
    if UP % 2 == 1 {
        let k = UP - 1;
        for b in 0..4 {
            last[b] = lp1[k][b] - lp0[k][b];
        }
    }
    (pairs, last)
}

/// Windows scored together in batches.
const BATCH: usize = 4;

/// Per-slot `Q`, the probabilities of the bases at the other candidate
/// starts: balanced mean of upstream and downstream rivals (pseudocount 1).
fn other_probs(upstream: &[[u64; 4]], downstream: &[[u64; 4]]) -> Vec<[f64; 4]> {
    upstream
        .iter()
        .zip(downstream)
        .map(|(u, d)| {
            let tu = u.iter().sum::<u64>() as f64 + 4.0;
            let td = d.iter().sum::<u64>() as f64 + 4.0;
            std::array::from_fn(|b| 0.5 * (u[b] as f64 + 1.0) / tu + 0.5 * (d[b] as f64 + 1.0) / td)
        })
        .collect()
}

fn other_probs5(upstream: &[[u64; 5]], downstream: &[[u64; 5]]) -> Vec<[f64; 4]> {
    upstream
        .iter()
        .zip(downstream)
        .map(|(u, d)| {
            let tu = (u[0] + u[1] + u[2] + u[3]) as f64 + 4.0;
            let td = (d[0] + d[1] + d[2] + d[3]) as f64 + 4.0;
            std::array::from_fn(|b| 0.5 * (u[b] as f64 + 1.0) / tu + 0.5 * (d[b] as f64 + 1.0) / td)
        })
        .collect()
}

/// Balanced distal background distribution `Q_D(b)` over `D = [-35, -4]`.
// (Replaced by position-dependent `other_probs5(&upstream[..DISTAL_LEN], &downstream[..DISTAL_LEN])`.)

/// Build per-offset 2-base linear likelihood-ratio pair tables (`theta[j][b] / bd[off+j][b]`,
/// 5th base = `NONE` with value `1.0`) for a shifted 6-bp motif against position-dependent `bd`.
#[inline]
fn fill_motif_ratio_pair_tables<const S: usize>(
    out: &mut [[[f64; 25]; MOTIF_W / 2]; S],
    theta: &[[f64; 4]; MOTIF_W],
    bd: &[[f64; 4]; DISTAL_LEN],
    s_start: usize,
) {
    let mut r = [[1.0f64; 5]; MOTIF_W];
    for s in 0..S {
        let off = s_start + s;
        for j in 0..MOTIF_W {
            let bdj = &bd[off + j];
            let thj = &theta[j];
            for b in 0..4 {
                r[j][b] = thj[b] / bdj[b];
            }
        }
        for p in 0..(MOTIF_W / 2) {
            let a = &r[2 * p];
            let b = &r[2 * p + 1];
            let dst = &mut out[s][p];
            for b0 in 0..5 {
                let av = a[b0];
                let base_idx = b0 * 5;
                for b1 in 0..5 {
                    dst[base_idx + b1] = av * b[b1];
                }
            }
        }
    }
}

/// Precomputed M1-v2 model tables for branchless, allocation-free, exp-free scoring.
#[derive(Clone, Debug, PartialEq)]
struct M1v2Model {
    has_c1: bool,
    tau0: [f64; S0_LEN],
    tau1: [f64; S1_LEN],
    /// Per-offset 2-base pair tables of `theta0[j][b] / bd[S0_START+s+j][b]`, `NONE` = 1.0.
    m0_rpair: [[[f64; 25]; MOTIF_W / 2]; S0_LEN],
    /// Per-offset 2-base pair tables of `theta1[j][b] / bd[S1_START+s+j][b]`, `NONE` = 1.0.
    m1_rpair: [[[f64; 25]; MOTIF_W / 2]; S1_LEN],
    /// `phi[c][p][b] / qp[p][b]` with `pi[c]` folded into `p == 0`, `NONE` = 1.0 (or `pi[c]`).
    prox_ratio: [[[f64; 5]; PROX_LEN]; 3],
    /// Per-pair 2-base tables of `ln(bd[p][b]) - ln(qd[p][b])` over `D = 0..32`.
    distal_pairs: [[f64; 25]; DISTAL_LEN / 2],
    /// 2-base pair table of downstream weights `w[UP..LEN]`.
    down_pairs: [[f64; 25]; DOWN / 2],
    down_last: [f64; 5],
    /// Stored raw parameters for diagnostics.
    pi: Vec<f64>,
    theta0: [[f64; 4]; MOTIF_W],
    theta1: [[f64; 4]; MOTIF_W],
    phi: [[[f64; 4]; PROX_LEN]; 3],
    bd: [[f64; 4]; DISTAL_LEN],
    qd: [[f64; 4]; DISTAL_LEN],
    qp: [[f64; 4]; PROX_LEN],
    variant: M1Variant,
    n_eff: f64,
    l2: f64,
    l3_a: f64,
    l3_b: f64,
    l3_best: f64,
    bic_gain: f64,
    bic_thresh: f64,
    seed_m0: usize,
    seed_m1_b: usize,
    s1_star_idx: usize,
    i1_star: f64,
    iters_s1: usize,
    iters_s3_a: usize,
    iters_s3_b: usize,
}

impl M1v2Model {
    #[allow(clippy::too_many_arguments)]
    fn build(
        has_c1: bool,
        pi3: [f64; 3],
        theta0: [[f64; 4]; MOTIF_W],
        tau0: [f64; S0_LEN],
        theta1: [[f64; 4]; MOTIF_W],
        tau1: [f64; S1_LEN],
        phi: [[[f64; 4]; PROX_LEN]; 3],
        bd: [[f64; 4]; DISTAL_LEN],
        qd: [[f64; 4]; DISTAL_LEN],
        qp: [[f64; 4]; PROX_LEN],
        w_full: &[[f64; 4]],
        meta: M1Meta,
    ) -> Box<Self> {
        let mut distal_pairs = [[0.0f64; 25]; DISTAL_LEN / 2];
        for p in 0..(DISTAL_LEN / 2) {
            let k0 = 2 * p;
            let k1 = k0 + 1;
            let mut s0 = [0.0f64; 5];
            let mut s1 = [0.0f64; 5];
            for b in 0..4 {
                s0[b] = bd[k0][b].ln() - qd[k0][b].ln();
                s1[b] = bd[k1][b].ln() - qd[k1][b].ln();
            }
            for b0 in 0..5 {
                for b1 in 0..5 {
                    distal_pairs[p][b0 * 5 + b1] = s0[b0] + s1[b1];
                }
            }
        }

        let mut down_pairs = [[0.0f64; 25]; DOWN / 2];
        for (p, pairs) in down_pairs.iter_mut().enumerate() {
            let k0 = UP + 2 * p;
            let k1 = k0 + 1;
            let mut s0 = [0.0f64; 5];
            let mut s1 = [0.0f64; 5];
            s0[..4].copy_from_slice(&w_full[k0]);
            s1[..4].copy_from_slice(&w_full[k1]);
            for (b0, &v0) in s0.iter().enumerate() {
                for (b1, &v1) in s1.iter().enumerate() {
                    pairs[b0 * 5 + b1] = v0 + v1;
                }
            }
        }
        let mut down_last = [0.0f64; 5];
        if DOWN % 2 == 1 {
            down_last[..4].copy_from_slice(&w_full[LEN - 1]);
        }

        let mut m0_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S0_LEN];
        fill_motif_ratio_pair_tables(&mut m0_rpair, &theta0, &bd, S0_START);
        let mut m1_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S1_LEN];
        if has_c1 {
            fill_motif_ratio_pair_tables(&mut m1_rpair, &theta1, &bd, S1_START);
        }

        let pi_eff = if has_c1 { pi3 } else { [pi3[0], 0.0, pi3[2]] };
        let mut prox_ratio = [[[1.0f64; 5]; PROX_LEN]; 3];
        for c in 0..3 {
            prox_ratio[c][0][4] = pi_eff[c];
            for p in 0..PROX_LEN {
                let scale = if p == 0 { pi_eff[c] } else { 1.0 };
                for b in 0..4 {
                    prox_ratio[c][p][b] = scale * (phi[c][p][b] / qp[p][b]);
                }
            }
        }

        let pi = if has_c1 { vec![pi3[0], pi3[1], pi3[2]] } else { vec![pi3[0], pi3[2]] };

        Box::new(M1v2Model {
            has_c1,
            tau0,
            tau1,
            m0_rpair,
            m1_rpair,
            prox_ratio,
            distal_pairs,
            down_pairs,
            down_last,
            pi,
            theta0,
            theta1,
            phi,
            bd,
            qd,
            qp,
            variant: meta.variant,
            n_eff: meta.n_eff,
            l2: meta.l2,
            l3_a: meta.l3_a,
            l3_b: meta.l3_b,
            l3_best: meta.l3_best,
            bic_gain: meta.bic_gain,
            bic_thresh: meta.bic_thresh,
            seed_m0: meta.seed_m0,
            seed_m1_b: meta.seed_m1_b,
            s1_star_idx: meta.s1_star_idx,
            i1_star: meta.i1_star,
            iters_s1: meta.iters_s1,
            iters_s3_a: meta.iters_s3_a,
            iters_s3_b: meta.iters_s3_b,
        })
    }

    #[inline]
    fn score_one(&self, x: &Window) -> f64 {
        let mut xb = [0u8; UP];
        for (dst, &b) in xb.iter_mut().zip(&x[..UP]) {
            *dst = b.min(NONE);
        }
        let mut pairs = [0u8; DISTAL_LEN - 1];
        for k in 0..(DISTAL_LEN - 1) {
            pairs[k] = xb[k] * 5 + xb[k + 1];
        }
        let mut distal_bg = 0.0f64;
        for (p, row) in self.distal_pairs.iter().enumerate() {
            distal_bg += row[pairs[2 * p] as usize];
        }
        let mut down = 0.0f64;
        for (p, row) in self.down_pairs.iter().enumerate() {
            let idx = (x[UP + 2 * p].min(NONE) as usize) * 5 + (x[UP + 2 * p + 1].min(NONE) as usize);
            down += row[idx];
        }
        if DOWN % 2 == 1 {
            down += self.down_last[x[LEN - 1].min(NONE) as usize];
        }

        let b32 = xb[DISTAL_LEN] as usize;
        let b33 = xb[DISTAL_LEN + 1] as usize;
        let b34 = xb[DISTAL_LEN + 2] as usize;
        let p0 = self.prox_ratio[0][0][b32] * self.prox_ratio[0][1][b33] * self.prox_ratio[0][2][b34];
        let p2 = self.prox_ratio[2][0][b32] * self.prox_ratio[2][1][b33] * self.prox_ratio[2][2][b34];

        let mut sum0 = 0.0f64;
        for s in 0..S0_LEN {
            let off = S0_START + s;
            let rp = &self.m0_rpair[s];
            sum0 += self.tau0[s]
                * rp[0][pairs[off] as usize]
                * rp[1][pairs[off + 2] as usize]
                * rp[2][pairs[off + 4] as usize];
        }
        let mut z = p0 * sum0 + p2;

        if self.has_c1 {
            let p1 = self.prox_ratio[1][0][b32] * self.prox_ratio[1][1][b33] * self.prox_ratio[1][2][b34];
            let mut sum1 = 0.0f64;
            for s in 0..S1_LEN {
                let off = S1_START + s;
                let rp = &self.m1_rpair[s];
                sum1 += self.tau1[s]
                    * rp[0][pairs[off] as usize]
                    * rp[1][pairs[off + 2] as usize]
                    * rp[2][pairs[off + 4] as usize];
            }
            z += p1 * sum1;
        }
        distal_bg + z.ln() + down
    }

    #[inline]
    fn upstream_score_one(&self, x: &Window) -> f64 {
        let mut xb = [0u8; UP];
        for (dst, &b) in xb.iter_mut().zip(&x[..UP]) {
            *dst = b.min(NONE);
        }
        let mut pairs = [0u8; DISTAL_LEN - 1];
        for k in 0..(DISTAL_LEN - 1) {
            pairs[k] = xb[k] * 5 + xb[k + 1];
        }
        let mut distal_bg = 0.0f64;
        for (p, row) in self.distal_pairs.iter().enumerate() {
            distal_bg += row[pairs[2 * p] as usize];
        }
        let b32 = xb[DISTAL_LEN] as usize;
        let b33 = xb[DISTAL_LEN + 1] as usize;
        let b34 = xb[DISTAL_LEN + 2] as usize;
        let p0 = self.prox_ratio[0][0][b32] * self.prox_ratio[0][1][b33] * self.prox_ratio[0][2][b34];
        let p2 = self.prox_ratio[2][0][b32] * self.prox_ratio[2][1][b33] * self.prox_ratio[2][2][b34];
        let mut sum0 = 0.0f64;
        for s in 0..S0_LEN {
            let off = S0_START + s;
            let rp = &self.m0_rpair[s];
            sum0 += self.tau0[s]
                * rp[0][pairs[off] as usize]
                * rp[1][pairs[off + 2] as usize]
                * rp[2][pairs[off + 4] as usize];
        }
        let mut z = p0 * sum0 + p2;
        if self.has_c1 {
            let p1 = self.prox_ratio[1][0][b32] * self.prox_ratio[1][1][b33] * self.prox_ratio[1][2][b34];
            let mut sum1 = 0.0f64;
            for s in 0..S1_LEN {
                let off = S1_START + s;
                let rp = &self.m1_rpair[s];
                sum1 += self.tau1[s]
                    * rp[0][pairs[off] as usize]
                    * rp[1][pairs[off + 2] as usize]
                    * rp[2][pairs[off + 4] as usize];
            }
            z += p1 * sum1;
        }
        distal_bg + z.ln()
    }

    fn params(&self) -> M1Params {
        let pi3 = if self.has_c1 {
            [self.pi[0], self.pi[1], self.pi[2]]
        } else {
            [self.pi[0], 0.0, self.pi[1]]
        };
        M1Params {
            has_c1: self.has_c1,
            variant: self.variant,
            pi3,
            theta0: self.theta0,
            tau0: self.tau0,
            theta1: self.theta1,
            tau1: self.tau1,
            phi: self.phi,
            bd: self.bd,
            qd: self.qd,
            qp: self.qp,
        }
    }

    fn warm_meta(&self) -> M1WarmMeta {
        M1WarmMeta {
            l2: self.l2,
            l3_a: self.l3_a,
            l3_b: self.l3_b,
            bic_gain: self.bic_gain,
            bic_thresh: self.bic_thresh,
            seed_m0: self.seed_m0,
            seed_m1_b: self.seed_m1_b,
            s1_star_idx: self.s1_star_idx,
            i1_star: self.i1_star,
            iters_s1: self.iters_s1,
        }
    }

    fn summary(&self) -> M1Summary {
        let (m0_cons, m0_max) = pwm_consensus(&self.theta0);
        let (t0_idx, t0_prob) = argmax_prob(&self.tau0);
        let (m1_cons, m1_max, t1_off, t1_prob) = if self.has_c1 {
            let (c, mp) = pwm_consensus(&self.theta1);
            let (ti, tp) = argmax_prob(&self.tau1);
            (Some(c), Some(mp), Some((S1_START + ti) as isize - UP as isize), Some(tp))
        } else {
            (None, None, None, None)
        };
        let n_cls = if self.has_c1 { 3 } else { 2 };
        let prox_dom = (0..n_cls)
            .map(|c_idx| {
                let ci = if !self.has_c1 && c_idx == 1 { 2 } else { c_idx };
                (0..PROX_LEN)
                    .map(|p| {
                        let (bi, _) = argmax_prob(&self.phi[ci][p]);
                        base_char(bi)
                    })
                    .collect()
            })
            .collect();
        M1Summary {
            variant: self.variant,
            n_eff: self.n_eff,
            l2: self.l2,
            l3_a: self.l3_a,
            l3_b: self.l3_b,
            l3_best: self.l3_best,
            bic_gain: self.bic_gain,
            bic_thresh: self.bic_thresh,
            seed_m0: kmer_to_string(self.seed_m0),
            seed_m1_b: kmer_to_string(self.seed_m1_b),
            s1_star_offset: (RES_START + self.s1_star_idx) as isize - UP as isize,
            i1_star: self.i1_star,
            iters_s1: self.iters_s1,
            iters_s3_a: self.iters_s3_a,
            iters_s3_b: self.iters_s3_b,
            pi: self.pi.clone(),
            m0_consensus: m0_cons,
            m0_max_probs: m0_max,
            tau0_peak_offset: (S0_START + t0_idx) as isize - UP as isize,
            tau0_peak_prob: t0_prob,
            m1_consensus: m1_cons,
            m1_max_probs: m1_max,
            tau1_peak_offset: t1_off,
            tau1_peak_prob: t1_prob,
            prox_dom,
        }
    }
}

impl M1Summary {
    fn to_meta(&self) -> M1Meta {
        let decode_kmer = |s: &str| -> usize {
            let mut code = 0usize;
            for b in s.bytes() {
                let v = match b {
                    b'A' => 0,
                    b'C' => 1,
                    b'G' => 2,
                    b'T' => 3,
                    _ => 0,
                };
                code = (code << 2) | v;
            }
            code
        };
        let s1_idx = (self.s1_star_offset + UP as isize - RES_START as isize)
            .clamp(0, (S1_LEN - 1) as isize) as usize;
        M1Meta {
            variant: self.variant,
            n_eff: self.n_eff,
            l2: self.l2,
            l3_a: self.l3_a,
            l3_b: self.l3_b,
            l3_best: self.l3_best,
            bic_gain: self.bic_gain,
            bic_thresh: self.bic_thresh,
            seed_m0: decode_kmer(&self.seed_m0),
            seed_m1_b: decode_kmer(&self.seed_m1_b),
            s1_star_idx: s1_idx,
            i1_star: self.i1_star,
            iters_s1: self.iters_s1,
            iters_s3_a: self.iters_s3_a,
            iters_s3_b: self.iters_s3_b,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct M1Meta {
    variant: M1Variant,
    n_eff: f64,
    l2: f64,
    l3_a: f64,
    l3_b: f64,
    l3_best: f64,
    bic_gain: f64,
    bic_thresh: f64,
    seed_m0: usize,
    seed_m1_b: usize,
    s1_star_idx: usize,
    i1_star: f64,
    iters_s1: usize,
    iters_s3_a: usize,
    iters_s3_b: usize,
}

#[derive(Clone, Debug)]
struct Stage1State {
    pi: [f64; 2],
    theta0: [[f64; 4]; MOTIF_W],
    tau0: [f64; S0_LEN],
    phi0: [[f64; 4]; PROX_LEN],
    phi_bg: [[f64; 4]; PROX_LEN],
    bd: [[f64; 4]; DISTAL_LEN],
    r0: Vec<f64>,
    avg_ll: f64,
    iters: usize,
}

#[derive(Clone, Debug)]
struct Stage3State {
    pi: [f64; 3],
    theta0: [[f64; 4]; MOTIF_W],
    tau0: [f64; S0_LEN],
    theta1: [[f64; 4]; MOTIF_W],
    tau1: [f64; S1_LEN],
    phi: [[[f64; 4]; PROX_LEN]; 3],
    bd: [[f64; 4]; DISTAL_LEN],
    r0: Vec<f64>,
    avg_ll: f64,
    iters: usize,
    converged: bool,
}

/// Pre-packed upstream base and 2-base pair indices for cache-friendly EM.
struct PackedUp {
    bases: [u8; UP],
    pairs: [u8; DISTAL_LEN - 1],
}

impl PackedUp {
    #[inline]
    fn from_window(x: &Window) -> Self {
        let mut bases = [0u8; UP];
        for (dst, &b) in bases.iter_mut().zip(&x[..UP]) {
            *dst = b.min(NONE);
        }
        let mut pairs = [0u8; DISTAL_LEN - 1];
        for k in 0..(DISTAL_LEN - 1) {
            pairs[k] = bases[k] * 5 + bases[k + 1];
        }
        Self { bases, pairs }
    }
}

#[inline]
fn normalize4(c: &[f64; 4]) -> [f64; 4] {
    let s = c[0] + c[1] + c[2] + c[3];
    if s > 0.0 {
        [c[0] / s, c[1] / s, c[2] / s, c[3] / s]
    } else {
        [0.25; 4]
    }
}

/// Run Stage-1 2-class fused E+M (Class 0 shifted SD + Class bg) with
/// position-dependent distal background `B_D(p, b)`.
#[allow(clippy::too_many_arguments)]
fn run_stage1_em(
    packed: &[PackedUp],
    total_d_obs: &[[f64; 4]; DISTAL_LEN],
    init_pi: [f64; 2],
    init_theta0: [[f64; 4]; MOTIF_W],
    init_tau0: [f64; S0_LEN],
    init_phi0: [[f64; 4]; PROX_LEN],
    init_phi_bg: [[f64; 4]; PROX_LEN],
    init_bd: [[f64; 4]; DISTAL_LEN],
    max_iter: usize,
    tol: f64,
) -> Stage1State {
    let n = packed.len();
    let n_f = n as f64;
    let mut pi = init_pi;
    let mut theta0 = init_theta0;
    let mut tau0 = init_tau0;
    let mut phi0 = init_phi0;
    let mut phi_bg = init_phi_bg;
    let mut bd = init_bd;
    let mut r0_buf = vec![0.0f64; n];

    let mut prev_ll = f64::NEG_INFINITY;
    let mut iters = 0usize;
    let mut final_ll = f64::NEG_INFINITY;
    let mut converged = false;
    let mut terms0 = [0.0f64; S0_LEN];
    let mut m0_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S0_LEN];

    for it in 0..max_iter {
        iters = it + 1;
        let mut sum_ll_d_bg = 0.0f64;
        for p in 0..DISTAL_LEN {
            for b in 0..4 {
                sum_ll_d_bg += total_d_obs[p][b] * bd[p][b].ln();
            }
        }
        fill_motif_ratio_pair_tables(&mut m0_rpair, &theta0, &bd, S0_START);
        let mut p0_tbl = [[1.0f64; 5]; PROX_LEN];
        let mut p1_tbl = [[1.0f64; 5]; PROX_LEN];
        p0_tbl[0][4] = pi[0];
        p1_tbl[0][4] = pi[1];
        for p in 0..PROX_LEN {
            let s0 = if p == 0 { pi[0] } else { 1.0 };
            let s1 = if p == 0 { pi[1] } else { 1.0 };
            for b in 0..4 {
                p0_tbl[p][b] = s0 * phi0[p][b];
                p1_tbl[p][b] = s1 * phi_bg[p][b];
            }
        }

        let mut sum_lm = 0.0f64;
        let mut sum_r0 = 0.0f64;
        let mut tau0_cnt = [ALPHA; S0_LEN];
        let mut s_cov0 = [[[0.0f64; 5]; MOTIF_W]; S0_LEN];
        let mut p0_cnt = [[0.0f64; 5]; PROX_LEN];
        let mut p1_cnt = [[0.0f64; 5]; PROX_LEN];

        for (i, pk) in packed.iter().enumerate() {
            let xb = &pk.bases;
            let pr = &pk.pairs;
            let b32 = xb[DISTAL_LEN] as usize;
            let b33 = xb[DISTAL_LEN + 1] as usize;
            let b34 = xb[DISTAL_LEN + 2] as usize;
            let p0 = p0_tbl[0][b32] * p0_tbl[1][b33] * p0_tbl[2][b34];
            let p1 = p1_tbl[0][b32] * p1_tbl[1][b33] * p1_tbl[2][b34];

            let mut sum0 = 0.0f64;
            for s in 0..S0_LEN {
                let off = S0_START + s;
                let rp = &m0_rpair[s];
                let t = tau0[s]
                    * rp[0][pr[off] as usize]
                    * rp[1][pr[off + 2] as usize]
                    * rp[2][pr[off + 4] as usize];
                terms0[s] = t;
                sum0 += t;
            }
            let u0 = p0 * sum0;
            let z = u0 + p1;
            let r0 = u0 / z;
            let r1 = 1.0 - r0;
            r0_buf[i] = r0;
            sum_lm += z.ln();
            sum_r0 += r0;

            if sum0 > 0.0 && r0 > 1e-6 {
                let scale0 = r0 / sum0;
                for s in 0..S0_LEN {
                    let g = scale0 * terms0[s];
                    if g > 1e-5 {
                        tau0_cnt[s] += g;
                        let off = S0_START + s;
                        let sc = &mut s_cov0[s];
                        sc[0][xb[off] as usize] += g;
                        sc[1][xb[off + 1] as usize] += g;
                        sc[2][xb[off + 2] as usize] += g;
                        sc[3][xb[off + 3] as usize] += g;
                        sc[4][xb[off + 4] as usize] += g;
                        sc[5][xb[off + 5] as usize] += g;
                    }
                }
            }
            p0_cnt[0][b32] += r0;
            p0_cnt[1][b33] += r0;
            p0_cnt[2][b34] += r0;
            p1_cnt[0][b32] += r1;
            p1_cnt[1][b33] += r1;
            p1_cnt[2][b34] += r1;
        }

        let avg_ll = (sum_ll_d_bg + sum_lm) / n_f;
        final_ll = avg_ll;
        if it > 0 && (avg_ll - prev_ll).abs() < tol {
            converged = true;
            break;
        }
        prev_ll = avg_ll;

        let sum_r1 = (n_f - sum_r0).max(0.0);
        pi[0] = (ALPHA + sum_r0) / (2.0 * ALPHA + n_f);
        pi[1] = (ALPHA + sum_r1) / (2.0 * ALPHA + n_f);

        let tau_sum: f64 = tau0_cnt.iter().sum();
        for s in 0..S0_LEN {
            tau0[s] = tau0_cnt[s] / tau_sum;
        }

        let mut th0_cnt = [[0.0f64; 4]; MOTIF_W];
        let mut pos_cov = [[0.0f64; 4]; DISTAL_LEN];
        for s in 0..S0_LEN {
            let off = S0_START + s;
            for j in 0..MOTIF_W {
                for b in 0..4 {
                    let v = s_cov0[s][j][b];
                    th0_cnt[j][b] += v;
                    pos_cov[off + j][b] += v;
                }
            }
        }
        for j in 0..MOTIF_W {
            let row: [f64; 4] = std::array::from_fn(|b| th0_cnt[j][b] + ALPHA);
            theta0[j] = normalize4(&row);
        }

        for p in 0..PROX_LEN {
            let r0_row: [f64; 4] = std::array::from_fn(|b| p0_cnt[p][b] + ALPHA);
            let r1_row: [f64; 4] = std::array::from_fn(|b| p1_cnt[p][b] + ALPHA);
            phi0[p] = normalize4(&r0_row);
            phi_bg[p] = normalize4(&r1_row);
        }

        for p in 0..DISTAL_LEN {
            let bd_row: [f64; 4] = std::array::from_fn(|b| ALPHA + (total_d_obs[p][b] - pos_cov[p][b]).max(0.0));
            bd[p] = normalize4(&bd_row);
        }
    }

    if !converged && n > 0 {
        final_ll = eval_stage1_ll(packed, total_d_obs, &pi, &theta0, &tau0, &phi0, &phi_bg, &bd);
    }

    Stage1State { pi, theta0, tau0, phi0, phi_bg, bd, r0: r0_buf, avg_ll: final_ll, iters }
}

#[allow(clippy::too_many_arguments)]
fn eval_stage1_ll(
    packed: &[PackedUp],
    total_d_obs: &[[f64; 4]; DISTAL_LEN],
    pi: &[f64; 2],
    theta0: &[[f64; 4]; MOTIF_W],
    tau0: &[f64; S0_LEN],
    phi0: &[[f64; 4]; PROX_LEN],
    phi_bg: &[[f64; 4]; PROX_LEN],
    bd: &[[f64; 4]; DISTAL_LEN],
) -> f64 {
    let mut sum_ll_d_bg = 0.0f64;
    for p in 0..DISTAL_LEN {
        for b in 0..4 {
            sum_ll_d_bg += total_d_obs[p][b] * bd[p][b].ln();
        }
    }
    let mut m0_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S0_LEN];
    fill_motif_ratio_pair_tables(&mut m0_rpair, theta0, bd, S0_START);
    let mut p0_tbl = [[1.0f64; 5]; PROX_LEN];
    let mut p1_tbl = [[1.0f64; 5]; PROX_LEN];
    p0_tbl[0][4] = pi[0];
    p1_tbl[0][4] = pi[1];
    for p in 0..PROX_LEN {
        let s0 = if p == 0 { pi[0] } else { 1.0 };
        let s1 = if p == 0 { pi[1] } else { 1.0 };
        for b in 0..4 {
            p0_tbl[p][b] = s0 * phi0[p][b];
            p1_tbl[p][b] = s1 * phi_bg[p][b];
        }
    }
    let mut sum_lm = 0.0f64;
    for pk in packed {
        let xb = &pk.bases;
        let pr = &pk.pairs;
        let b32 = xb[DISTAL_LEN] as usize;
        let b33 = xb[DISTAL_LEN + 1] as usize;
        let b34 = xb[DISTAL_LEN + 2] as usize;
        let p0 = p0_tbl[0][b32] * p0_tbl[1][b33] * p0_tbl[2][b34];
        let p1 = p1_tbl[0][b32] * p1_tbl[1][b33] * p1_tbl[2][b34];
        let mut sum0 = 0.0f64;
        for (s, rp) in m0_rpair.iter().enumerate() {
            let off = S0_START + s;
            sum0 += tau0[s]
                * rp[0][pr[off] as usize]
                * rp[1][pr[off + 2] as usize]
                * rp[2][pr[off + 4] as usize];
        }
        sum_lm += (p0 * sum0 + p1).ln();
    }
    (sum_ll_d_bg + sum_lm) / packed.len() as f64
}

fn eval_stage3_ll(
    packed: &[PackedUp],
    total_d_obs: &[[f64; 4]; DISTAL_LEN],
    state: &Stage3State,
) -> f64 {
    let mut sum_ll_d_bg = 0.0f64;
    for p in 0..DISTAL_LEN {
        for b in 0..4 {
            sum_ll_d_bg += total_d_obs[p][b] * state.bd[p][b].ln();
        }
    }
    let mut m0_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S0_LEN];
    let mut m1_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S1_LEN];
    fill_motif_ratio_pair_tables(&mut m0_rpair, &state.theta0, &state.bd, S0_START);
    fill_motif_ratio_pair_tables(&mut m1_rpair, &state.theta1, &state.bd, S1_START);
    let mut p_tbl = [[[1.0f64; 5]; PROX_LEN]; 3];
    for c in 0..3 {
        p_tbl[c][0][4] = state.pi[c];
        for p in 0..PROX_LEN {
            let sc = if p == 0 { state.pi[c] } else { 1.0 };
            for b in 0..4 {
                p_tbl[c][p][b] = sc * state.phi[c][p][b];
            }
        }
    }
    let mut sum_lm = 0.0f64;
    for pk in packed {
        let xb = &pk.bases;
        let pr = &pk.pairs;
        let b32 = xb[DISTAL_LEN] as usize;
        let b33 = xb[DISTAL_LEN + 1] as usize;
        let b34 = xb[DISTAL_LEN + 2] as usize;
        let p0 = p_tbl[0][0][b32] * p_tbl[0][1][b33] * p_tbl[0][2][b34];
        let p1 = p_tbl[1][0][b32] * p_tbl[1][1][b33] * p_tbl[1][2][b34];
        let p2 = p_tbl[2][0][b32] * p_tbl[2][1][b33] * p_tbl[2][2][b34];
        let mut sum0 = 0.0f64;
        for (s, rp) in m0_rpair.iter().enumerate() {
            let off = S0_START + s;
            sum0 += state.tau0[s]
                * rp[0][pr[off] as usize]
                * rp[1][pr[off + 2] as usize]
                * rp[2][pr[off + 4] as usize];
        }
        let mut sum1 = 0.0f64;
        for (s, rp) in m1_rpair.iter().enumerate() {
            let off = S1_START + s;
            sum1 += state.tau1[s]
                * rp[0][pr[off] as usize]
                * rp[1][pr[off + 2] as usize]
                * rp[2][pr[off + 4] as usize];
        }
        sum_lm += (p0 * sum0 + p1 * sum1 + p2).ln();
    }
    (sum_ll_d_bg + sum_lm) / packed.len() as f64
}

/// Run Stage-3 3-class M1 fused E+M (no pi_2 floor clamp) with position-dependent
/// distal background `B_D(p, b)`. Resumable from an existing `Stage3State`.
fn run_stage3_em(
    packed: &[PackedUp],
    total_d_obs: &[[f64; 4]; DISTAL_LEN],
    mut state: Stage3State,
    max_iter: usize,
    tol: f64,
    prev_ll_init: f64,
) -> Stage3State {
    let n = packed.len();
    let n_f = n as f64;
    let mut prev_ll = prev_ll_init;
    let mut final_ll = state.avg_ll;
    let mut converged = false;
    let mut terms0 = [0.0f64; S0_LEN];
    let mut terms1 = [0.0f64; S1_LEN];
    let mut m0_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S0_LEN];
    let mut m1_rpair = [[[1.0f64; 25]; MOTIF_W / 2]; S1_LEN];

    let had_prev = prev_ll_init.is_finite();
    for it in 0..max_iter {
        state.iters += 1;
        let mut sum_ll_d_bg = 0.0f64;
        for p in 0..DISTAL_LEN {
            for b in 0..4 {
                sum_ll_d_bg += total_d_obs[p][b] * state.bd[p][b].ln();
            }
        }
        fill_motif_ratio_pair_tables(&mut m0_rpair, &state.theta0, &state.bd, S0_START);
        fill_motif_ratio_pair_tables(&mut m1_rpair, &state.theta1, &state.bd, S1_START);
        let mut p_tbl = [[[1.0f64; 5]; PROX_LEN]; 3];
        for c in 0..3 {
            p_tbl[c][0][4] = state.pi[c];
            for p in 0..PROX_LEN {
                let sc = if p == 0 { state.pi[c] } else { 1.0 };
                for b in 0..4 {
                    p_tbl[c][p][b] = sc * state.phi[c][p][b];
                }
            }
        }

        let mut sum_lm = 0.0f64;
        let mut sum_r = [0.0f64; 3];
        let mut tau0_cnt = [ALPHA; S0_LEN];
        let mut tau1_cnt = [ALPHA; S1_LEN];
        let mut s_cov0 = [[[0.0f64; 5]; MOTIF_W]; S0_LEN];
        let mut s_cov1 = [[[0.0f64; 5]; MOTIF_W]; S1_LEN];
        let mut phi_cnt = [[[0.0f64; 5]; PROX_LEN]; 3];

        for (i, pk) in packed.iter().enumerate() {
            let xb = &pk.bases;
            let pr = &pk.pairs;
            let b32 = xb[DISTAL_LEN] as usize;
            let b33 = xb[DISTAL_LEN + 1] as usize;
            let b34 = xb[DISTAL_LEN + 2] as usize;
            let p0 = p_tbl[0][0][b32] * p_tbl[0][1][b33] * p_tbl[0][2][b34];
            let p1 = p_tbl[1][0][b32] * p_tbl[1][1][b33] * p_tbl[1][2][b34];
            let p2 = p_tbl[2][0][b32] * p_tbl[2][1][b33] * p_tbl[2][2][b34];

            let mut sum0 = 0.0f64;
            for s in 0..S0_LEN {
                let off = S0_START + s;
                let rp = &m0_rpair[s];
                let t = state.tau0[s]
                    * rp[0][pr[off] as usize]
                    * rp[1][pr[off + 2] as usize]
                    * rp[2][pr[off + 4] as usize];
                terms0[s] = t;
                sum0 += t;
            }
            let mut sum1 = 0.0f64;
            for s in 0..S1_LEN {
                let off = S1_START + s;
                let rp = &m1_rpair[s];
                let t = state.tau1[s]
                    * rp[0][pr[off] as usize]
                    * rp[1][pr[off + 2] as usize]
                    * rp[2][pr[off + 4] as usize];
                terms1[s] = t;
                sum1 += t;
            }

            let u0 = p0 * sum0;
            let u1 = p1 * sum1;
            let z = u0 + u1 + p2;
            let inv_z = 1.0 / z;
            let r0 = u0 * inv_z;
            let r1 = u1 * inv_z;
            let r2 = (1.0 - r0 - r1).max(0.0);
            state.r0[i] = r0;
            sum_lm += z.ln();
            sum_r[0] += r0;
            sum_r[1] += r1;
            sum_r[2] += r2;

            if sum0 > 0.0 && r0 > 1e-6 {
                let scale0 = r0 / sum0;
                for s in 0..S0_LEN {
                    let g = scale0 * terms0[s];
                    if g > 1e-5 {
                        tau0_cnt[s] += g;
                        let off = S0_START + s;
                        let sc = &mut s_cov0[s];
                        sc[0][xb[off] as usize] += g;
                        sc[1][xb[off + 1] as usize] += g;
                        sc[2][xb[off + 2] as usize] += g;
                        sc[3][xb[off + 3] as usize] += g;
                        sc[4][xb[off + 4] as usize] += g;
                        sc[5][xb[off + 5] as usize] += g;
                    }
                }
            }

            if sum1 > 0.0 && r1 > 1e-6 {
                let scale1 = r1 / sum1;
                for s in 0..S1_LEN {
                    let g = scale1 * terms1[s];
                    if g > 1e-5 {
                        tau1_cnt[s] += g;
                        let off = S1_START + s;
                        let sc = &mut s_cov1[s];
                        sc[0][xb[off] as usize] += g;
                        sc[1][xb[off + 1] as usize] += g;
                        sc[2][xb[off + 2] as usize] += g;
                        sc[3][xb[off + 3] as usize] += g;
                        sc[4][xb[off + 4] as usize] += g;
                        sc[5][xb[off + 5] as usize] += g;
                    }
                }
            }

            phi_cnt[0][0][b32] += r0;
            phi_cnt[0][1][b33] += r0;
            phi_cnt[0][2][b34] += r0;
            phi_cnt[1][0][b32] += r1;
            phi_cnt[1][1][b33] += r1;
            phi_cnt[1][2][b34] += r1;
            phi_cnt[2][0][b32] += r2;
            phi_cnt[2][1][b33] += r2;
            phi_cnt[2][2][b34] += r2;
        }

        let avg_ll = (sum_ll_d_bg + sum_lm) / n_f;
        final_ll = avg_ll;
        if (had_prev || it > 0) && (avg_ll - prev_ll).abs() < tol {
            converged = true;
            break;
        }
        prev_ll = avg_ll;

        let denom = 3.0 * ALPHA + n_f;
        for c in 0..3 {
            state.pi[c] = (ALPHA + sum_r[c]) / denom;
        }
        let t0s: f64 = tau0_cnt.iter().sum();
        for s in 0..S0_LEN {
            state.tau0[s] = tau0_cnt[s] / t0s;
        }
        let t1s: f64 = tau1_cnt.iter().sum();
        for s in 0..S1_LEN {
            state.tau1[s] = tau1_cnt[s] / t1s;
        }

        let mut th0_cnt = [[0.0f64; 4]; MOTIF_W];
        let mut th1_cnt = [[0.0f64; 4]; MOTIF_W];
        let mut pos_cov = [[0.0f64; 4]; DISTAL_LEN];
        for s in 0..S0_LEN {
            let off = S0_START + s;
            for j in 0..MOTIF_W {
                for b in 0..4 {
                    let v = s_cov0[s][j][b];
                    th0_cnt[j][b] += v;
                    pos_cov[off + j][b] += v;
                }
            }
        }
        for s in 0..S1_LEN {
            let off = S1_START + s;
            for j in 0..MOTIF_W {
                for b in 0..4 {
                    let v = s_cov1[s][j][b];
                    th1_cnt[j][b] += v;
                    pos_cov[off + j][b] += v;
                }
            }
        }
        for j in 0..MOTIF_W {
            let r0: [f64; 4] = std::array::from_fn(|b| th0_cnt[j][b] + ALPHA);
            let r1: [f64; 4] = std::array::from_fn(|b| th1_cnt[j][b] + ALPHA);
            state.theta0[j] = normalize4(&r0);
            state.theta1[j] = normalize4(&r1);
        }

        for c in 0..3 {
            for p in 0..PROX_LEN {
                let row: [f64; 4] = std::array::from_fn(|b| phi_cnt[c][p][b] + ALPHA);
                state.phi[c][p] = normalize4(&row);
            }
        }

        for p in 0..DISTAL_LEN {
            let bd_row: [f64; 4] = std::array::from_fn(|b| ALPHA + (total_d_obs[p][b] - pos_cov[p][b]).max(0.0));
            state.bd[p] = normalize4(&bd_row);
        }
    }

    if !converged && n > 0 {
        final_ll = eval_stage3_ll(packed, total_d_obs, &state);
    }

    state.avg_ll = final_ll;
    state.converged = converged;
    state
}

fn init_stage3_state(
    n: usize,
    s1: &Stage1State,
    init_theta1: [[f64; 4]; MOTIF_W],
    init_tau1: [f64; S1_LEN],
) -> Stage3State {
    let mut pi = [
        s1.pi[0].max(0.05),
        (0.5 * s1.pi[1]).max(0.05),
        (0.5 * s1.pi[1]).max(0.05),
    ];
    let ps = pi[0] + pi[1] + pi[2];
    pi[0] /= ps;
    pi[1] /= ps;
    pi[2] /= ps;
    Stage3State {
        pi,
        theta0: s1.theta0,
        tau0: s1.tau0,
        theta1: init_theta1,
        tau1: init_tau1,
        phi: [s1.phi0, s1.phi_bg, s1.phi_bg],
        bd: s1.bd,
        r0: vec![0.0f64; n],
        avg_ll: f64::NEG_INFINITY,
        iters: 0,
        converged: false,
    }
}

/// Balanced rival 6-mer counts over `S0` and `S1` (only allocated when rivals are added).
#[derive(Clone, Debug)]
struct RivalKmerCounts {
    s0_up: [u64; N_KMERS],
    s0_dn: [u64; N_KMERS],
    s1_up: [u64; N_KMERS],
    s1_dn: [u64; N_KMERS],
}

impl RivalKmerCounts {
    fn new() -> Box<Self> {
        Box::new(Self {
            s0_up: [0; N_KMERS],
            s0_dn: [0; N_KMERS],
            s1_up: [0; N_KMERS],
            s1_dn: [0; N_KMERS],
        })
    }

    #[inline]
    fn add_window(&mut self, x: &Window, upstream: bool) {
        let (k0, k1) = if upstream {
            (&mut self.s0_up, &mut self.s1_up)
        } else {
            (&mut self.s0_dn, &mut self.s1_dn)
        };
        // Rolling 6-mer over RES (`1..30`, 24 offsets for S1; offsets 14..26 overlap S0).
        let mut code = 0usize;
        let mut n_run = 0usize;
        let end = S1_START + S1_LEN + MOTIF_W - 1; // 30
        for p in S1_START..end {
            let b = x[p];
            if b < 4 {
                code = ((code << 2) | (b as usize)) & (N_KMERS - 1);
                n_run += 1;
                if n_run >= MOTIF_W {
                    let s = p + 1 - MOTIF_W;
                    k1[code] += 1;
                    if s >= S0_START && s < S0_START + S0_LEN {
                        k0[code] += 1;
                    }
                }
            } else {
                n_run = 0;
            }
        }
        // Remaining S0 offsets ending past index 29 (`s = 25, 26` -> end at `30, 31`).
        for s in (end + 1 - MOTIF_W)..(S0_START + S0_LEN) {
            if let Some(c) = encode_kmer(&x[s..s + MOTIF_W]) {
                k0[c] += 1;
            }
        }
    }
}

/// Per-class upstream mixture sufficient statistics: `(share, slot_counts)`.
pub type ClassStats = (f64, Vec<[f64; 4]>);

/// Additive sufficient statistics of a fitted [`ContextModel`] (without raw
/// windows), suitable for serialization, cluster pooling, and prior
/// adaptation.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextStats {
    pub chosen: Vec<[u64; 4]>,
    pub upstream: Vec<[u64; 4]>,
    pub downstream: Vec<[u64; 4]>,
    pub n_chosen: u64,
    /// Per upstream mixture class (empty for a single-class model):
    /// `(share, slot_counts)` where `slot_counts` has length [`UP`] and holds
    /// raw fractional counts (before the +1 pseudocount).
    pub classes: Vec<ClassStats>,
    /// Centring offset subtracted from uncentred weights (`0.0` in generative mode).
    pub offset: f64,
    /// Exact M1-v2 parameters for lossless round-trip serialization.
    pub m1: Option<Box<M1Params>>,
    /// In-memory diagnostic summary of the fitted M1-v2 model (not serialized).
    pub m1_diag: Option<Box<M1Summary>>,
    /// True when loaded from a legacy `v1` 30-bp context block (`CTX_LEN = 45`).
    /// Preserves exact wire format and bank CRC32 on round-trip export.
    pub legacy_v1: bool,
}

impl ContextStats {
    /// Reconstruct the [`ContextModel`] from these sufficient statistics.
    pub fn model(&self) -> ContextModel {
        assert_eq!(self.chosen.len(), LEN);
        assert_eq!(self.upstream.len(), LEN);
        assert_eq!(self.downstream.len(), LEN);
        let w: Vec<[f64; 4]> = self
            .chosen
            .iter()
            .zip(other_probs(&self.upstream, &self.downstream))
            .map(|(c, q)| {
                let tc = c.iter().sum::<u64>() as f64 + 4.0;
                std::array::from_fn(|b| ((c[b] as f64 + 1.0) / tc).ln() - q[b].ln())
            })
            .collect();
        if let Some(p) = &self.m1 {
            let meta = self.m1_diag.as_deref().map_or_else(
                || M1Meta {
                    variant: p.variant,
                    n_eff: self.n_chosen as f64,
                    l2: 0.0,
                    l3_a: 0.0,
                    l3_b: 0.0,
                    l3_best: 0.0,
                    bic_gain: 0.0,
                    bic_thresh: 0.0,
                    seed_m0: 0,
                    seed_m1_b: 0,
                    s1_star_idx: 0,
                    i1_star: 0.0,
                    iters_s1: 0,
                    iters_s3_a: 0,
                    iters_s3_b: 0,
                },
                M1Summary::to_meta,
            );
            let m1_box = M1v2Model::build(p.has_c1, p.pi3, p.theta0, p.tau0, p.theta1, p.tau1, p.phi, p.bd, p.qd, p.qp, &w, meta);
            return ContextModel { w, mixture: Some(Mixture::M1v2(m1_box)), offset: self.offset };
        }
        if self.classes.is_empty() {
            return ContextModel { w, mixture: None, offset: self.offset };
        }
        let other: Vec<[f64; 4]> = other_probs(&self.upstream[..UP], &self.downstream[..UP]).into_iter().map(|q| q.map(f64::ln)).collect();
        let k = self.classes.len();
        let total_share: f64 = self.classes.iter().map(|(s, _)| *s).sum();
        let comps: Vec<(f64, Vec<[f64; 4]>)> = self
            .classes
            .iter()
            .map(|(share, raw)| {
                let lp: Vec<[f64; 4]> = raw
                    .iter()
                    .map(|c| {
                        let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                        std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                    })
                    .collect();
                (((share + 1.0) / (total_share + k as f64)).ln(), lp)
            })
            .collect();
        let two_class = (k == 2).then(|| TwoClassTables::new(&comps[0].1, &comps[1].1, &other, &w));
        ContextModel { w, mixture: Some(Mixture::Legacy { classes: comps, other, two_class }), offset: self.offset }
    }

    /// Add `other`'s counts into `self`, aligning mixture classes by expected
    /// log-likelihood so matching motifs pool together.
    ///
    /// **M1-v2 fallback contract**: this intentionally does not attempt
    /// heuristic merging of shifted M1-v2 motifs. It clears `self.m1` and
    /// `self.m1_diag` to `None`, falling back to the pooled fixed-position
    /// 2-class mixture counts (`classes`).
    pub fn merge(&mut self, other: &Self) {
        for (a, b) in self.chosen.iter_mut().zip(&other.chosen) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in self.upstream.iter_mut().zip(&other.upstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in self.downstream.iter_mut().zip(&other.downstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        let n_old = self.n_chosen as f64;
        let n_add = other.n_chosen as f64;
        if n_old + n_add > 0.0 {
            self.offset = (self.offset * n_old + other.offset * n_add) / (n_old + n_add);
        }
        self.n_chosen += other.n_chosen;
        self.m1 = None;
        self.m1_diag = None;
        self.legacy_v1 = self.legacy_v1 && other.legacy_v1;
        if self.classes.is_empty() || other.classes.is_empty() {
            if self.classes.is_empty() {
                self.classes = other.classes.clone();
            }
            return;
        }
        assert_eq!(self.classes.len(), other.classes.len(), "mismatched context class counts");
        let lp = |raw: &[[f64; 4]]| -> Vec<[f64; 4]> {
            raw.iter()
                .map(|c| {
                    let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                    std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                })
                .collect()
        };
        let xll = |a_lp: &[[f64; 4]], b_raw: &[[f64; 4]]| -> f64 {
            a_lp.iter().zip(b_raw).map(|(p, c)| (0..4).map(|b| p[b] * c[b]).sum::<f64>()).sum()
        };
        let swap = if self.classes.len() == 2 {
            let lp0 = lp(&self.classes[0].1);
            let lp1 = lp(&self.classes[1].1);
            let id = xll(&lp0, &other.classes[0].1) + xll(&lp1, &other.classes[1].1);
            let sw = xll(&lp0, &other.classes[1].1) + xll(&lp1, &other.classes[0].1);
            sw > id
        } else {
            false
        };
        for (idx, (sh_a, slots_a)) in self.classes.iter_mut().enumerate() {
            let src = if swap { 1 - idx } else { idx };
            let (sh_b, slots_b) = &other.classes[src];
            *sh_a += *sh_b;
            for (ra, rb) in slots_a.iter_mut().zip(slots_b) {
                for b in 0..4 {
                    ra[b] += rb[b];
                }
            }
        }
    }

    /// Scale all counts by `factor` (for MAP prior scaling).
    pub fn scaled(&self, factor: f64) -> Self {
        let sc = |x: u64| (x as f64 * factor).round() as u64;
        ContextStats {
            chosen: self.chosen.iter().map(|r| r.map(sc)).collect(),
            upstream: self.upstream.iter().map(|r| r.map(sc)).collect(),
            downstream: self.downstream.iter().map(|r| r.map(sc)).collect(),
            n_chosen: sc(self.n_chosen),
            classes: self
                .classes
                .iter()
                .map(|(sh, slots)| (*sh * factor, slots.iter().map(|r| r.map(|v| v * factor)).collect()))
                .collect(),
            offset: self.offset,
            m1: self.m1.clone(),
            m1_diag: self.m1_diag.clone(),
            legacy_v1: self.legacy_v1,
        }
    }

    /// Update a copy of these prior stats with new observations from `obs`
    /// (`ContextCounts`) by running MAP-EM to convergence.
    ///
    /// **M1-v2 fallback contract**: this clears `m1` and `m1_diag` to `None`
    /// on the returned copy and adapts the fixed-position 2-class mixture
    /// counts (`classes`) in place, preserving `self.legacy_v1`.
    pub fn adapt_with(&self, obs: &ContextCounts) -> Self {
        let mut out = self.clone();
        out.m1 = None;
        out.m1_diag = None;
        for (a, b) in out.chosen.iter_mut().zip(&obs.chosen) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in out.upstream.iter_mut().zip(&obs.upstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        for (a, b) in out.downstream.iter_mut().zip(&obs.downstream) {
            for i in 0..4 {
                a[i] += b[i];
            }
        }
        out.n_chosen += obs.n_chosen;
        if out.classes.is_empty() || obs.windows.is_empty() {
            return out;
        }
        let k = self.classes.len();
        if k == 2 {
            let mut cur = self.classes.clone();
            let mut obs_up = [[0.0f64; 4]; UP];
            for x in &obs.windows {
                for (slot, &b) in obs_up.iter_mut().zip(&x[..UP]) {
                    if b != NONE {
                        slot[b as usize & 3] += 1.0;
                    }
                }
            }
            let obs_n = obs.windows.len() as f64;
            for _ in 0..15 {
                let total_share = cur[0].0 + cur[1].0;
                let lw0 = ((cur[0].0 + 1.0) / (total_share + 2.0)).ln();
                let lw1 = ((cur[1].0 + 1.0) / (total_share + 2.0)).ln();
                let lp0: Vec<[f64; 4]> = cur[0]
                    .1
                    .iter()
                    .map(|c| {
                        let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                        std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                    })
                    .collect();
                let lp1: Vec<[f64; 4]> = cur[1]
                    .1
                    .iter()
                    .map(|c| {
                        let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                        std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                    })
                    .collect();
                let (dp, dlast) = delta_pair_table(&lp0, &lp1);
                let lw_diff = lw1 - lw0;
                let mut sh0 = 0.0;
                let mut c0 = [[0.0f64; 5]; UP];
                for x in &obs.windows {
                    let mut s = lw_diff;
                    for (p, row) in dp.iter().enumerate() {
                        s += row[(x[2 * p].min(NONE) as usize) * 5 + (x[2 * p + 1].min(NONE) as usize)];
                    }
                    if UP % 2 == 1 {
                        s += dlast[x[UP - 1].min(NONE) as usize];
                    }
                    let r0 = crate::coding::sigmoid_fast(-s);
                    sh0 += r0;
                    for (slot, &b) in c0.iter_mut().zip(&x[..UP]) {
                        slot[b.min(NONE) as usize] += r0;
                    }
                }
                let sh1 = obs_n - sh0;
                let mut next = self.classes.clone();
                next[0].0 += sh0;
                next[1].0 += sh1;
                for pos in 0..UP {
                    for b in 0..4 {
                        next[0].1[pos][b] += c0[pos][b];
                        next[1].1[pos][b] += obs_up[pos][b] - c0[pos][b];
                    }
                }
                let max_diff = (cur[0].0 - next[0].0).abs().max((cur[1].0 - next[1].0).abs());
                cur = next;
                if max_diff < 1e-3 {
                    break;
                }
            }
            out.classes = cur;
            return out;
        }
        let mut l = vec![0.0f64; k];
        let mut cur = self.classes.clone();
        for _ in 0..15 {
            let total_share: f64 = cur.iter().map(|(s, _)| *s).sum();
            let comps: Vec<(f64, Vec<[f64; 4]>)> = cur
                .iter()
                .map(|(share, raw)| {
                    let lp: Vec<[f64; 4]> = raw
                        .iter()
                        .map(|c| {
                            let t: f64 = c.iter().map(|&v| v + 1.0).sum();
                            std::array::from_fn(|b| ((c[b] + 1.0) / t).ln())
                        })
                        .collect();
                    (((share + 1.0) / (total_share + k as f64)).ln(), lp)
                })
                .collect();
            let mut next = self.classes.clone();
            for x in &obs.windows {
                for (lv, (lw, lp)) in l.iter_mut().zip(&comps) {
                    *lv = lw + log_lik(lp, x, 0..UP);
                }
                let z = log_sum_exp(l.iter().copied());
                for (c, &lv) in l.iter().enumerate() {
                    let r = (lv - z).exp();
                    next[c].0 += r;
                    let slots = &mut next[c].1;
                    for (slot, &b) in slots.iter_mut().zip(&x[..UP]) {
                        if b != NONE {
                            slot[b as usize & 3] += r;
                        }
                    }
                }
            }
            let max_diff = cur
                .iter()
                .zip(&next)
                .map(|((a, _), (b, _))| (a - b).abs())
                .fold(0.0f64, f64::max);
            cur = next;
            if max_diff < 1e-3 {
                break;
            }
        }
        out.classes = cur;
        out
    }
}

/// Counts for training a [`ContextModel`].
#[derive(Clone, Debug)]
pub struct ContextCounts {
    /// Per-slot base counts `[A, C, G, T, NONE]` (5th lane absorbs `NONE` branchlessly).
    chosen: [[u64; 5]; LEN],
    /// At the other candidate starts upstream of the chosen ones.
    upstream: [[u64; 5]; LEN],
    /// At the other candidate starts downstream of the chosen ones.
    downstream: [[u64; 5]; LEN],
    n_chosen: u64,
    /// The chosen starts' windows, for the mixture.
    windows: Vec<Window>,
    /// Balanced rival 6-mer counts for M1-v2 deterministic enrichment seeding.
    rival_kmers: Option<Box<RivalKmerCounts>>,
}

impl Default for ContextCounts {
    fn default() -> Self {
        Self {
            chosen: [[0; 5]; LEN],
            upstream: [[0; 5]; LEN],
            downstream: [[0; 5]; LEN],
            n_chosen: 0,
            windows: Vec::new(),
            rival_kmers: None,
        }
    }
}

impl ContextCounts {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn chosen_counts(&self) -> Vec<[u64; 4]> {
        self.chosen.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect()
    }

    #[inline]
    fn add_rival(&mut self, w: &Window, upstream: bool) {
        let other = if upstream { &mut self.upstream } else { &mut self.downstream };
        for (c, &b) in other.iter_mut().zip(w) {
            c[b.min(NONE) as usize] += 1;
        }
        self.rival_kmers.get_or_insert_with(RivalKmerCounts::new).add_window(w, upstream);
    }

    /// Count one training gene on `seq` (its strand's sequence).
    pub fn add(&mut self, seq: &[u8], orf: &Orf, chosen: Option<usize>, min_len: usize) {
        self.add_encoded(&crate::code::Encoded::new(seq).bases, orf, chosen, min_len);
    }

    /// As [`Self::add`], given the bases of the encoded sequence.
    pub fn add_encoded(&mut self, bases: &[u8], orf: &Orf, chosen: Option<usize>, min_len: usize) {
        let Some(chosen) = chosen else { return };
        self.add_chosen(window_encoded(bases, chosen));
        for s in orf.starts.iter().filter(|s| s.pos != chosen && orf.end - s.pos >= min_len) {
            let w = window_encoded(bases, s.pos);
            self.add_rival(&w, s.pos < chosen);
        }
    }

    /// As [`Self::add`], given the windows of the ORF's starts that give a
    /// gene at least `min_len` bp long (in order) and the index among them of
    /// the chosen one.
    pub fn add_windows(&mut self, windows: &[Window], chosen: usize) {
        self.add_chosen(windows[chosen]);
        for x in &windows[..chosen] {
            self.add_rival(x, true);
        }
        for x in &windows[chosen + 1..] {
            self.add_rival(x, false);
        }
    }

    /// Count only the chosen start, given its window.
    pub fn add_chosen(&mut self, w: Window) {
        self.n_chosen += 1;
        for (c, &b) in self.chosen.iter_mut().zip(&w) {
            c[b.min(NONE) as usize] += 1;
        }
        self.windows.push(w);
    }

    /// The plain single-class model, centred on the chosen starts.
    pub fn model(&self) -> ContextModel {
        self.model_centred_on(self)
    }

    /// The plain single-class model, centred on `centre`.
    pub fn model_centred_on(&self, centre: &ContextCounts) -> ContextModel {
        let w = self.log_ratios();
        let total: f64 = centre.chosen.iter().zip(&w).map(|(c, w)| (0..4).map(|b| c[b] as f64 * w[b]).sum::<f64>()).sum();
        let offset = if centre.n_chosen == 0 { 0.0 } else { total / centre.n_chosen as f64 };
        ContextModel { w, mixture: None, offset }
    }

    /// The upstream mixture model (M1-v2 Dual-Seed + BIC when `classes >= 2`).
    pub fn mixture_centred_on(&self, centre: &ContextCounts, classes: usize) -> ContextModel {
        self.mixture_with_centre(Some(centre), classes)
    }

    /// As [`Self::mixture_centred_on`], without centring.
    pub fn mixture_uncentred(&self, classes: usize) -> ContextModel {
        self.mixture_with_centre(None, classes)
    }

    /// Fit a context model and return both the model and its exportable [`ContextStats`].
    pub fn fit_stats(&self, centre: Option<&ContextCounts>, classes: usize) -> (ContextModel, ContextStats) {
        self.fit_stats_warm(centre, classes, None, None)
    }

    /// Fit a context model, optionally warm-starting from the previous outer-loop
    /// round's [`M1Params`] (skipping Stage 1/2 and the dual-seed race).
    pub fn fit_stats_warm(
        &self,
        centre: Option<&ContextCounts>,
        classes: usize,
        warm: Option<&M1Params>,
        warm_meta: Option<M1WarmMeta>,
    ) -> (ContextModel, ContextStats) {
        let (model, class_stats) = self.mixture_with_centre_and_stats(centre, classes, warm, warm_meta);
        let stats = ContextStats {
            chosen: self.chosen.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            upstream: self.upstream.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            downstream: self.downstream.iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            n_chosen: self.n_chosen,
            classes: class_stats,
            offset: model.offset,
            m1: model.m1_params().map(Box::new),
            m1_diag: model.m1_summary().map(Box::new),
            legacy_v1: false,
        };
        (model, stats)
    }

    fn mixture_with_centre(&self, centre: Option<&ContextCounts>, classes: usize) -> ContextModel {
        self.mixture_with_centre_and_stats(centre, classes, None, None).0
    }

    fn mixture_with_centre_and_stats(
        &self,
        centre: Option<&ContextCounts>,
        classes: usize,
        warm: Option<&M1Params>,
        warm_meta: Option<M1WarmMeta>,
    ) -> (ContextModel, Vec<ClassStats>) {
        assert!(classes >= 1, "at least one class is needed");
        if classes == 1 || self.windows.is_empty() {
            let mut m = match centre {
                Some(c) => self.model_centred_on(c),
                None => ContextModel { w: self.log_ratios(), mixture: None, offset: 0.0 },
            };
            if centre.is_none() {
                m.offset = 0.0;
            }
            return (m, Vec::new());
        }

        let w = self.log_ratios();
        let n = self.windows.len();
        let n_f = n as f64;
        if classes == 2 && n_f < MIN_M1_EFF {
            return self.fit_legacy_2class(w, centre);
        }

        // 0-order pooled distal null Q_D(b) (eliminates 3-bp coding periodicity
        // from 0.5 * P_down), broadcast across D = [0..32]; keep B_D(p, b) and Q_P(p, b).
        let mut qu = [ALPHA; 4];
        let mut qd_d = [ALPHA; 4];
        for p in 0..DISTAL_LEN {
            for b in 0..4 {
                qu[b] += self.upstream[p][b] as f64;
                qd_d[b] += self.downstream[p][b] as f64;
            }
        }
        let su: f64 = qu.iter().sum();
        let sd: f64 = qd_d.iter().sum();
        let qd0: [f64; 4] = std::array::from_fn(|b| 0.5 * qu[b] / su + 0.5 * qd_d[b] / sd);
        let qd: [[f64; 4]; DISTAL_LEN] = [qd0; DISTAL_LEN];
        let qp_vec = other_probs5(&self.upstream[DISTAL_LEN..UP], &self.downstream[DISTAL_LEN..UP]);
        let qp: [[f64; 4]; PROX_LEN] = [qp_vec[0], qp_vec[1], qp_vec[2]];

        // Position-dependent distal chosen totals.
        let total_d_obs: [[f64; 4]; DISTAL_LEN] =
            std::array::from_fn(|k| std::array::from_fn(|b| self.chosen[k][b] as f64));
        let packed: Vec<PackedUp> = self.windows.iter().map(PackedUp::from_window).collect();

        let (m1_box, r0_for_stats) = if let Some(prev) = warm {
            // Warm-start: reuse previous outer-loop round's parameters and 2-vs-3 structure.
            if prev.has_c1 {
                let init = Stage3State {
                    pi: prev.pi3,
                    theta0: prev.theta0,
                    tau0: prev.tau0,
                    theta1: prev.theta1,
                    tau1: prev.tau1,
                    phi: prev.phi,
                    bd: prev.bd,
                    r0: vec![0.0f64; n],
                    avg_ll: f64::NEG_INFINITY,
                    iters: 0,
                    converged: false,
                };
                let refined = run_stage3_em(&packed, &total_d_obs, init, WARM_MAX_ITER, EM_FAST_TOL, f64::NEG_INFINITY);
                let meta = M1Meta {
                    variant: prev.variant,
                    n_eff: n_f,
                    l2: warm_meta.map_or(0.0, |m| m.l2),
                    l3_a: if prev.variant == M1Variant::SeedA {
                        refined.avg_ll
                    } else {
                        warm_meta.map_or(0.0, |m| m.l3_a)
                    },
                    l3_b: if prev.variant == M1Variant::SeedB {
                        refined.avg_ll
                    } else {
                        warm_meta.map_or(0.0, |m| m.l3_b)
                    },
                    l3_best: refined.avg_ll,
                    bic_gain: warm_meta.map_or(0.0, |m| m.bic_gain),
                    bic_thresh: warm_meta.map_or(0.0, |m| m.bic_thresh),
                    seed_m0: warm_meta.map_or(0, |m| m.seed_m0),
                    seed_m1_b: warm_meta.map_or(0, |m| m.seed_m1_b),
                    s1_star_idx: warm_meta.map_or(0, |m| m.s1_star_idx),
                    i1_star: warm_meta.map_or(0.0, |m| m.i1_star),
                    iters_s1: warm_meta.map_or(0, |m| m.iters_s1),
                    iters_s3_a: if prev.variant == M1Variant::SeedA { refined.iters } else { 0 },
                    iters_s3_b: if prev.variant == M1Variant::SeedB { refined.iters } else { 0 },
                };
                (
                    M1v2Model::build(
                        true,
                        refined.pi,
                        refined.theta0,
                        refined.tau0,
                        refined.theta1,
                        refined.tau1,
                        refined.phi,
                        refined.bd,
                        qd,
                        qp,
                        &w,
                        meta,
                    ),
                    refined.r0,
                )
            } else {
                let s1 = run_stage1_em(
                    &packed,
                    &total_d_obs,
                    [prev.pi3[0], prev.pi3[2]],
                    prev.theta0,
                    prev.tau0,
                    prev.phi[0],
                    prev.phi[2],
                    prev.bd,
                    WARM_MAX_ITER,
                    EM_FAST_TOL,
                );
                let meta = M1Meta {
                    variant: M1Variant::TwoClassBic,
                    n_eff: n_f,
                    l2: s1.avg_ll,
                    l3_a: warm_meta.map_or(0.0, |m| m.l3_a),
                    l3_b: warm_meta.map_or(0.0, |m| m.l3_b),
                    l3_best: s1.avg_ll,
                    bic_gain: warm_meta.map_or(0.0, |m| m.bic_gain),
                    bic_thresh: warm_meta.map_or(0.0, |m| m.bic_thresh),
                    seed_m0: warm_meta.map_or(0, |m| m.seed_m0),
                    seed_m1_b: warm_meta.map_or(0, |m| m.seed_m1_b),
                    s1_star_idx: warm_meta.map_or(0, |m| m.s1_star_idx),
                    i1_star: warm_meta.map_or(0.0, |m| m.i1_star),
                    iters_s1: s1.iters,
                    iters_s3_a: 0,
                    iters_s3_b: 0,
                };
                (
                    M1v2Model::build(
                        false,
                        [s1.pi[0], 0.0, s1.pi[1]],
                        s1.theta0,
                        s1.tau0,
                        [[0.25; 4]; MOTIF_W],
                        [1.0 / S1_LEN as f64; S1_LEN],
                        [s1.phi0, s1.phi_bg, s1.phi_bg],
                        s1.bd,
                        qd,
                        qp,
                        &w,
                        meta,
                    ),
                    s1.r0,
                )
            }
        } else {
            let init_bd: [[f64; 4]; DISTAL_LEN] =
                std::array::from_fn(|p| normalize4(&std::array::from_fn(|b| total_d_obs[p][b] + ALPHA)));
            let init_phi: [[f64; 4]; PROX_LEN] = std::array::from_fn(|p| {
                normalize4(&std::array::from_fn(|b| self.chosen[DISTAL_LEN + p][b] as f64 + ALPHA))
            });

            // Precompute rival 6-mer probability tables (balanced upstream/downstream).
            let (pn_s0, pn_s1): ([f64; N_KMERS], [f64; N_KMERS]) = match &self.rival_kmers {
                Some(rk) => {
                    let su0 = rk.s0_up.iter().sum::<u64>() as f64 + N_KMERS as f64;
                    let sd0 = rk.s0_dn.iter().sum::<u64>() as f64 + N_KMERS as f64;
                    let su1 = rk.s1_up.iter().sum::<u64>() as f64 + N_KMERS as f64;
                    let sd1 = rk.s1_dn.iter().sum::<u64>() as f64 + N_KMERS as f64;
                    let p0 = std::array::from_fn(|m| {
                        0.5 * (rk.s0_up[m] as f64 + 1.0) / su0 + 0.5 * (rk.s0_dn[m] as f64 + 1.0) / sd0
                    });
                    let p1 = std::array::from_fn(|m| {
                        0.5 * (rk.s1_up[m] as f64 + 1.0) / su1 + 0.5 * (rk.s1_dn[m] as f64 + 1.0) / sd1
                    });
                    (p0, p1)
                }
                None => ([1.0 / N_KMERS as f64; N_KMERS], [1.0 / N_KMERS as f64; N_KMERS]),
            };

            // ---- Stage 1: Class 0 6-mer enrichment seed in D0 = [-20, -4] ----
            let mut cp0 = [0.0f64; N_KMERS];
            let mut cp0_sum = 0.0f64;
            for x in &self.windows {
                for s in 0..S0_LEN {
                    let off = S0_START + s;
                    if let Some(c) = encode_kmer(&x[off..off + MOTIF_W]) {
                        cp0[c] += 1.0;
                        cp0_sum += 1.0;
                    }
                }
            }
            let pp0_den = N_KMERS as f64 + cp0_sum;
            let mut m0_code = 0usize;
            let mut best_e0 = f64::NEG_INFINITY;
            for m in 0..N_KMERS {
                let pp = (1.0 + cp0[m]) / pp0_den;
                let e = cp0[m] * (pp / pn_s0[m]).ln();
                if e > best_e0 {
                    best_e0 = e;
                    m0_code = m;
                }
            }
            let m0_bases = kmer_to_bases(m0_code);
            let mut init_theta0 = [[0.10f64; 4]; MOTIF_W];
            for j in 0..MOTIF_W {
                init_theta0[j][m0_bases[j] as usize] = 0.70;
            }
            let mut tau0_cnt = [1.0f64; S0_LEN];
            for x in &self.windows {
                for s in 0..S0_LEN {
                    let off = S0_START + s;
                    let mut mism = 0usize;
                    for j in 0..MOTIF_W {
                        if x[off + j] != m0_bases[j] {
                            mism += 1;
                        }
                    }
                    if mism <= 1 {
                        tau0_cnt[s] += 1.0;
                    }
                }
            }
            let t0s: f64 = tau0_cnt.iter().sum();
            let init_tau0: [f64; S0_LEN] = std::array::from_fn(|s| tau0_cnt[s] / t0s);

            let s1 = run_stage1_em(
                &packed,
                &total_d_obs,
                [0.65, 0.35],
                init_theta0,
                init_tau0,
                init_phi,
                init_phi,
                init_bd,
                STAGE1_MAX_ITER,
                STAGE1_TOL,
            );
            let l2 = s1.avg_ll;

            // ---- Stage 2: Residual weights w_res = 1 - r0 ----
            let w_res: Vec<f64> = s1.r0.iter().map(|&r0| (1.0 - r0).max(0.0)).collect();

            // Seed A: localized degenerate 6-bp residual positional KL window over S1
            // against position-dependent null Q_D(p, b).
            let mut p_res_cnt = [[ALPHA; 4]; RES_LEN];
            for (x, &wr) in self.windows.iter().zip(&w_res) {
                for idx in 0..RES_LEN {
                    let b = x[RES_START + idx];
                    if b < 4 {
                        p_res_cnt[idx][b as usize] += wr;
                    }
                }
            }
            let p_res: [[f64; 4]; RES_LEN] = std::array::from_fn(|idx| normalize4(&p_res_cnt[idx]));
            let mut kl_pos = [0.0f64; RES_LEN];
            for idx in 0..RES_LEN {
                let q_pos = &qd[RES_START + idx];
                let mut kl = 0.0;
                for b in 0..4 {
                    kl += p_res[idx][b] * (p_res[idx][b] / q_pos[b]).ln();
                }
                kl_pos[idx] = kl;
            }
            let mut s1_star_idx = 0usize;
            let mut i1_star = f64::NEG_INFINITY;
            for idx in 0..S1_LEN {
                let sum_kl: f64 = kl_pos[idx..idx + MOTIF_W].iter().sum();
                if sum_kl > i1_star {
                    i1_star = sum_kl;
                    s1_star_idx = idx;
                }
            }
            let theta1_a: [[f64; 4]; MOTIF_W] = std::array::from_fn(|j| p_res[s1_star_idx + j]);
            let mut tau1_a_raw = [0.0f64; S1_LEN];
            let mut tau1_a_sum = 0.0f64;
            for s in 0..S1_LEN {
                let v = (-((s as f64 - s1_star_idx as f64).abs()) / 2.0).exp();
                tau1_a_raw[s] = v;
                tau1_a_sum += v;
            }
            let tau1_a: [f64; S1_LEN] = std::array::from_fn(|s| tau1_a_raw[s] / tau1_a_sum);

            // Seed B: sharp shifted 6-mer enrichment on w_res over [-34, -6], non-redundant with m0*.
            let mut cp1 = [0.0f64; N_KMERS];
            let mut cp1_sum = 0.0f64;
            for (x, &wr) in self.windows.iter().zip(&w_res) {
                for s in 0..S1_LEN {
                    let off = S1_START + s;
                    if let Some(c) = encode_kmer(&x[off..off + MOTIF_W]) {
                        cp1[c] += wr;
                        cp1_sum += wr;
                    }
                }
            }
            let pp1_den = N_KMERS as f64 + cp1_sum;
            let mut m1_b_code = 0usize;
            let mut best_e1 = f64::NEG_INFINITY;
            for m in 0..N_KMERS {
                if shifted_min_hamming(&m0_bases, m) < 3 {
                    continue;
                }
                let pp = (1.0 + cp1[m]) / pp1_den;
                let e = cp1[m] * (pp / pn_s1[m]).ln();
                if e > best_e1 {
                    best_e1 = e;
                    m1_b_code = m;
                }
            }
            let m1_b_bases = kmer_to_bases(m1_b_code);
            let mut theta1_b = [[0.10f64; 4]; MOTIF_W];
            for j in 0..MOTIF_W {
                theta1_b[j][m1_b_bases[j] as usize] = 0.70;
            }
            let mut tau1_b_cnt = [1.0f64; S1_LEN];
            for (x, &wr) in self.windows.iter().zip(&w_res) {
                for s in 0..S1_LEN {
                    let off = S1_START + s;
                    let mut mism = 0usize;
                    for j in 0..MOTIF_W {
                        if x[off + j] != m1_b_bases[j] {
                            mism += 1;
                        }
                    }
                    if mism <= 1 {
                        tau1_b_cnt[s] += wr;
                    }
                }
            }
            let t1bs: f64 = tau1_b_cnt.iter().sum();
            let tau1_b: [f64; S1_LEN] = std::array::from_fn(|s| tau1_b_cnt[s] / t1bs);

            // ---- Stage 3: 15-round seed race, then finish winner (up to 20 extra rounds) ----
            let s3_a = run_stage3_em(
                &packed,
                &total_d_obs,
                init_stage3_state(n, &s1, theta1_a, tau1_a),
                STAGE3_RACE_ITER,
                EM_FAST_TOL,
                f64::NEG_INFINITY,
            );
            let s3_b = run_stage3_em(
                &packed,
                &total_d_obs,
                init_stage3_state(n, &s1, theta1_b, tau1_b),
                STAGE3_RACE_ITER,
                EM_FAST_TOL,
                f64::NEG_INFINITY,
            );

            let l3_a_race = s3_a.avg_ll;
            let l3_b_race = s3_b.avg_ll;
            let (best_is_a, winner_race, iters_a, iters_b) = if l3_a_race >= l3_b_race {
                (true, s3_a, 0usize, s3_b.iters)
            } else {
                (false, s3_b, s3_a.iters, 0usize)
            };
            let best_s3 = if winner_race.converged {
                winner_race
            } else {
                // Pass NEG_INFINITY because `winner_race.avg_ll` was recomputed
                // on the post-M-step parameters; passing it as `prev_ll` would
                // trivially satisfy `|avg_ll - prev_ll| < tol` on iteration 0.
                run_stage3_em(&packed, &total_d_obs, winner_race, STAGE3_FINISH_ITER, EM_FAST_TOL, f64::NEG_INFINITY)
            };
            let (final_iters_a, final_iters_b, final_l3_a, final_l3_b) = if best_is_a {
                (best_s3.iters, iters_b, best_s3.avg_ll, l3_b_race)
            } else {
                (iters_a, best_s3.iters, l3_a_race, best_s3.avg_ll)
            };

            let l3_best = best_s3.avg_ll;
            let bic_gain = 2.0 * n_f * (l3_best - l2);
            let bic_thresh = if n >= 2 { BIC_DELTA_K * n_f.ln() } else { f64::INFINITY };
            let use_3class = n >= 2 && bic_gain > bic_thresh;

            let variant = if !use_3class {
                M1Variant::TwoClassBic
            } else if best_is_a {
                M1Variant::SeedA
            } else {
                M1Variant::SeedB
            };

            let meta = M1Meta {
                variant,
                n_eff: n_f,
                l2,
                l3_a: final_l3_a,
                l3_b: final_l3_b,
                l3_best,
                bic_gain,
                bic_thresh,
                seed_m0: m0_code,
                seed_m1_b: m1_b_code,
                s1_star_idx,
                i1_star,
                iters_s1: s1.iters,
                iters_s3_a: final_iters_a,
                iters_s3_b: final_iters_b,
            };

            if use_3class {
                (
                    M1v2Model::build(
                        true,
                        best_s3.pi,
                        best_s3.theta0,
                        best_s3.tau0,
                        best_s3.theta1,
                        best_s3.tau1,
                        best_s3.phi,
                        best_s3.bd,
                        qd,
                        qp,
                        &w,
                        meta,
                    ),
                    best_s3.r0,
                )
            } else {
                (
                    M1v2Model::build(
                        false,
                        [s1.pi[0], 0.0, s1.pi[1]],
                        s1.theta0,
                        s1.tau0,
                        [[0.25; 4]; MOTIF_W],
                        [1.0 / S1_LEN as f64; S1_LEN],
                        [s1.phi0, s1.phi_bg, s1.phi_bg],
                        s1.bd,
                        qd,
                        qp,
                        &w,
                        meta,
                    ),
                    s1.r0,
                )
            }
        };

        let mut model = ContextModel { w, mixture: Some(Mixture::M1v2(m1_box)), offset: 0.0 };
        if let Some(centre) = centre
            && !centre.windows.is_empty()
        {
            model.offset = centre.windows.iter().map(|x| model.window_weight(x)).sum::<f64>() / centre.windows.len() as f64;
        }

        // Collapse posteriors to 2-class raw slot counts so `context` summary stats stay compatible.
        let mut sh0 = 0.0f64;
        let mut c0 = vec![[0.0f64; 4]; UP];
        let mut c1 = vec![[0.0f64; 4]; UP];
        for (x, &r0) in self.windows.iter().zip(&r0_for_stats) {
            let r1 = (1.0 - r0).max(0.0);
            sh0 += r0;
            for k in 0..UP {
                let b = x[k];
                if b < 4 {
                    c0[k][b as usize] += r0;
                    c1[k][b as usize] += r1;
                }
            }
        }
        let sh1 = (n_f - sh0).max(0.0);
        let class_stats = vec![(sh0, c0), (sh1, c1)];
        (model, class_stats)
    }

    /// Legacy 2-class fixed-position PWM EM (used when `N_eff < MIN_M1_EFF`).
    fn fit_legacy_2class(&self, w: Vec<[f64; 4]>, centre: Option<&ContextCounts>) -> (ContextModel, Vec<ClassStats>) {
        let other: Vec<[f64; 4]> = other_probs5(&self.upstream[..UP], &self.downstream[..UP])
            .into_iter()
            .map(|q| q.map(f64::ln))
            .collect();
        let n = self.windows.len();
        let up: Vec<f64> = self.windows.iter().map(|x| log_lik(&w, x, 0..UP)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| up[a].total_cmp(&up[b]).then(a.cmp(&b)));
        let mut resp0 = vec![0.0f64; n];
        for (rank, &i) in order.iter().enumerate() {
            if rank * 2 < n {
                resp0[i] = 1.0;
            }
        }
        let total_up: [[f64; 4]; UP] = std::array::from_fn(|k| std::array::from_fn(|b| self.chosen[k][b] as f64));
        let mut c0 = [[0.0f64; 5]; UP];
        let mut counts0 = vec![[0.0f64; 4]; UP];
        let mut counts1 = vec![[0.0f64; 4]; UP];
        let mut sh0 = 0.0;
        let mut sh1 = 0.0;
        let mut lw0 = 0.0;
        let mut lw1 = 0.0;
        let mut lp0 = Vec::new();
        let mut lp1 = Vec::new();
        let n_f = n as f64;
        let denom = (n + 2) as f64;
        for iteration in 0..=MIXTURE_ITERATIONS {
            sh0 = 0.0;
            c0.fill([1.0; 5]);
            for (x, &r0) in self.windows.iter().zip(&resp0) {
                sh0 += r0;
                for (slot, &b) in c0.iter_mut().zip(&x[..UP]) {
                    slot[b.min(NONE) as usize] += r0;
                }
            }
            sh1 = (n_f - sh0).max(0.0);
            for k in 0..UP {
                for b in 0..4 {
                    counts0[k][b] = c0[k][b];
                    counts1[k][b] = (total_up[k][b] + 2.0 - c0[k][b]).max(1.0);
                }
            }
            lw0 = ((sh0 + 1.0) / denom).ln();
            lw1 = ((sh1 + 1.0) / denom).ln();
            lp0 = log_probs(&counts0);
            lp1 = log_probs(&counts1);
            if iteration == MIXTURE_ITERATIONS {
                break;
            }
            let (dp_pairs, dp_last) = delta_pair_table(&lp0, &lp1);
            let lw_diff = lw1 - lw0;
            let mut max_diff = 0.0f64;
            for (x, r) in self.windows.iter().zip(resp0.iter_mut()) {
                let mut s = lw_diff;
                for (p, row) in dp_pairs.iter().enumerate() {
                    s += row[(x[2 * p].min(NONE) as usize) * 5 + (x[2 * p + 1].min(NONE) as usize)];
                }
                if UP % 2 == 1 {
                    s += dp_last[x[UP - 1].min(NONE) as usize];
                }
                let nr = crate::coding::sigmoid_fast(-s);
                max_diff = max_diff.max((nr - *r).abs());
                *r = nr;
            }
            if max_diff < 1e-6 {
                break;
            }
        }
        let two_class = Some(TwoClassTables::new(&lp0, &lp1, &other, &w));
        let comps = vec![(lw0, lp0), (lw1, lp1)];
        let mut model = ContextModel {
            w,
            mixture: Some(Mixture::Legacy { classes: comps, other, two_class }),
            offset: 0.0,
        };
        if let Some(centre) = centre
            && !centre.windows.is_empty()
        {
            model.offset = centre.windows.iter().map(|x| model.window_weight(x)).sum::<f64>() / centre.windows.len() as f64;
        }
        let class_stats = vec![
            (sh0, counts0.into_iter().map(|row| row.map(|v| (v - 1.0).max(0.0))).collect()),
            (sh1, counts1.into_iter().map(|row| row.map(|v| (v - 1.0).max(0.0))).collect()),
        ];
        (model, class_stats)
    }

    /// Per-slot log ratios, chosen starts against the others (balanced),
    /// with a pseudocount of one per base.
    fn log_ratios(&self) -> Vec<[f64; 4]> {
        self.chosen
            .iter()
            .zip(other_probs5(&self.upstream, &self.downstream))
            .map(|(c, q)| {
                let tc = (c[0] + c[1] + c[2] + c[3]) as f64 + 4.0;
                std::array::from_fn(|b| ((c[b] as f64 + 1.0) / tc).ln() - q[b].ln())
            })
            .collect()
    }
}

fn log_sum_exp(xs: impl Iterator<Item = f64> + Clone) -> f64 {
    let m = xs.clone().fold(f64::NEG_INFINITY, f64::max);
    m + xs.map(|x| exp_or_one(x - m)).sum::<f64>().ln()
}

/// `d.exp()`, without calling it for `d == 0`.
#[inline]
fn exp_or_one(d: f64) -> f64 {
    if d == 0.0 { 1.0 } else { d.exp() }
}

/// The upstream part of a mixture model.
#[derive(Clone, Debug, PartialEq)]
enum Mixture {
    /// M1-v2 Dual-Seed shifted-motif + proximal fixed-PWM upstream model.
    M1v2(Box<M1v2Model>),
    /// Legacy fixed-position PWM mixture (used when reconstructing `ContextStats`).
    Legacy {
        classes: Vec<(f64, Vec<[f64; 4]>)>,
        other: Vec<[f64; 4]>,
        two_class: Option<Box<TwoClassTables>>,
    },
}

/// Per-offset base weights (log ratios), or a mixture for the upstream part,
/// and the offset that centres them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContextModel {
    /// Empty for the flat model.
    w: Vec<[f64; 4]>,
    /// If set, it scores the upstream slots instead of `w`.
    mixture: Option<Mixture>,
    offset: f64,
}

impl ContextModel {
    /// No weights: every start scores zero.
    pub fn flat() -> Self {
        Self::default()
    }

    /// The weight of a start codon at `pos` (strand coordinates) on `seq`.
    pub fn weight(&self, seq: &[u8], pos: usize) -> f64 {
        if self.w.is_empty() {
            return 0.0;
        }
        self.weight_of(&window_array(seq, pos))
    }

    /// As [`Self::weight`], given the bases of the encoded sequence.
    #[inline]
    pub fn weight_encoded(&self, bases: &[u8], pos: usize) -> f64 {
        if self.w.is_empty() {
            return 0.0;
        }
        self.weight_of(&window_encoded(bases, pos))
    }

    /// Uncentred upstream-only score `[-35, -1]` for diagnostics (excludes downstream `[+3, +18)`).
    pub fn upstream_weight_encoded(&self, bases: &[u8], pos: usize) -> f64 {
        if self.w.is_empty() {
            return 0.0;
        }
        let x = window_encoded(bases, pos);
        match &self.mixture {
            None => log_lik(&self.w, &x, 0..UP),
            Some(Mixture::M1v2(m)) => m.upstream_score_one(&x),
            Some(Mixture::Legacy { classes, other, .. }) => {
                let l: Vec<f64> = classes.iter().map(|(lw, lp)| lw + log_lik(lp, &x, 0..UP)).collect();
                log_sum_exp(l.iter().copied()) - log_lik(other, &x, 0..UP)
            }
        }
    }

    /// Append the weight of each window in `windows` to `out`.
    pub fn window_weights(&self, windows: &[Window], out: &mut Vec<f64>) {
        if self.w.is_empty() {
            out.extend(std::iter::repeat_n(0.0, windows.len()));
            return;
        }
        match &self.mixture {
            None => out.extend(windows.iter().map(|x| self.weight_of(x))),
            Some(Mixture::M1v2(m)) => {
                let off = self.offset;
                out.reserve(windows.len());
                for x in windows {
                    out.push(m.score_one(x) - off);
                }
            }
            Some(Mixture::Legacy { classes, two_class, .. }) => {
                if let (Some(t), [(lw0, _), (lw1, _)]) = (two_class, &classes[..]) {
                    let (chunks, rem) = windows.as_chunks::<BATCH>();
                    for xs in chunks {
                        t.score_batch4(*lw0, *lw1, self.offset, xs, out);
                    }
                    for x in rem {
                        out.push(t.score_one(*lw0, *lw1, x) - self.offset);
                    }
                } else {
                    out.extend(windows.iter().map(|x| self.weight_of(x)));
                }
            }
        }
    }

    /// The (centred) weight of a window.
    fn weight_of(&self, x: &Window) -> f64 {
        if self.mixture.is_some() {
            return self.window_weight(x) - self.offset;
        }
        log_lik(&self.w, x, 0..LEN) - self.offset
    }

    #[cfg(test)]
    fn weight_direct(&self, seq: &[u8], pos: usize) -> f64 {
        if self.w.is_empty() {
            return 0.0;
        }
        if self.mixture.is_some() {
            return self.window_weight(&window_array(seq, pos)) - self.offset;
        }
        window(seq, pos).map(|(k, b)| self.w[k][b]).sum::<f64>() - self.offset
    }

    /// The shares of the mixture's upstream classes (empty without one).
    pub fn class_shares(&self) -> Vec<f64> {
        match &self.mixture {
            None => Vec::new(),
            Some(Mixture::M1v2(m)) => m.pi.clone(),
            Some(Mixture::Legacy { classes, .. }) => classes.iter().map(|(lw, _)| lw.exp()).collect(),
        }
    }

    /// Diagnostic summary if this model is an M1-v2 upstream mixture.
    pub fn m1_summary(&self) -> Option<M1Summary> {
        match &self.mixture {
            Some(Mixture::M1v2(m)) => Some(m.summary()),
            _ => None,
        }
    }

    /// Raw M1-v2 parameters if this model is an M1-v2 upstream mixture.
    pub fn m1_params(&self) -> Option<M1Params> {
        match &self.mixture {
            Some(Mixture::M1v2(m)) => Some(m.params()),
            _ => None,
        }
    }

    /// Non-serialized diagnostic metadata for in-memory warm-start preservation.
    pub fn m1_warm_meta(&self) -> Option<M1WarmMeta> {
        match &self.mixture {
            Some(Mixture::M1v2(m)) => Some(m.warm_meta()),
            _ => None,
        }
    }

    /// The uncentred weight of a window, for a mixture model.
    fn window_weight(&self, x: &Window) -> f64 {
        match self.mixture.as_ref().expect("a mixture model") {
            Mixture::M1v2(m) => m.score_one(x),
            Mixture::Legacy { classes, other, two_class } => {
                if let (Some(t), [(lw0, _), (lw1, _)]) = (two_class, &classes[..]) {
                    return t.score_one(*lw0, *lw1, x);
                }
                let l: Vec<f64> = classes.iter().map(|(lw, lp)| lw + log_lik(lp, x, 0..UP)).collect();
                let up = log_sum_exp(l.iter().copied()) - log_lik(other, x, 0..UP);
                up + log_lik(&self.w, x, UP..LEN)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::StartCodon::Atg;
    use crate::orfs::{Start, Strand};

    #[test]
    fn window_slots() {
        assert_eq!(slot(100, 0, 1000), Some(100 - UP));
        assert_eq!(slot(100, UP - 1, 1000), Some(99));
        assert_eq!(slot(100, UP, 1000), Some(103));
        assert_eq!(slot(100, LEN - 1, 1000), Some(103 + DOWN - 1));
        assert_eq!(slot(UP - 1, 0, 1000), None);
        assert_eq!(slot(UP - 1, 1, 1000), Some(0));
        assert_eq!(slot(100, LEN - 1, 103 + DOWN - 1), None);
    }

    #[test]
    fn learns_and_centres() {
        let mut seq = b"TAA".to_vec();
        seq.extend(std::iter::repeat_n(b'A', UP));
        let a = seq.len();
        seq.extend_from_slice(b"ATG");
        seq.extend(std::iter::repeat_n(b'C', UP));
        let c = seq.len();
        seq.extend_from_slice(b"ATG");
        seq.extend(std::iter::repeat_n(b'G', DOWN + UP + 3));
        seq.extend_from_slice(b"TAA");
        let orf = Orf {
            strand: Strand::Forward,
            begin: 3,
            end: seq.len(),
            open_5p: false,
            open_3p: false,
            starts: vec![Start { pos: a, codon: Atg }, Start { pos: c, codon: Atg }],
        };
        let mut counts = ContextCounts::new();
        counts.add(&seq, &orf, Some(a), 0);
        counts.add(&seq, &orf, None, 0);
        let m = counts.model();
        let expect = |pos: usize| {
            let mut total = 0.0;
            for k in 0..LEN {
                let b = base(seq[slot(pos, k, seq.len()).unwrap()]).unwrap();
                let chosen = base(seq[slot(a, k, seq.len()).unwrap()]).unwrap();
                let other = base(seq[slot(c, k, seq.len()).unwrap()]).unwrap();
                let q = 0.5 * 0.25 + 0.5 * (u64::from(b == other) as f64 + 1.0) / 5.0;
                total += ((u64::from(b == chosen) as f64 + 1.0) / 5.0).ln() - q.ln();
            }
            total
        };
        let offset = expect(a);
        assert!((m.weight(&seq, a) - (expect(a) - offset)).abs() < 1e-9);
        assert!((m.weight(&seq, c) - (expect(c) - offset)).abs() < 1e-9);
        assert!(m.weight(&seq, a).abs() < 1e-9 && m.weight(&seq, c) < 0.0);
        let mut other = ContextCounts::new();
        other.add(&seq, &orf, Some(c), 0);
        let mc = counts.model_centred_on(&other);
        assert!(mc.weight(&seq, c).abs() < 1e-9);
        assert!((mc.weight(&seq, a) - (m.weight(&seq, a) - m.weight(&seq, c))).abs() < 1e-9);
        assert_eq!(ContextModel::flat().weight(&seq, a), 0.0);
        assert_eq!(ContextCounts::new().model().weight(&seq, a), 0.0);
        assert_eq!(counts.mixture_centred_on(&other, 1), mc);
        assert!(mc.class_shares().is_empty());
    }

    #[test]
    fn upstream_and_downstream_rivals_weigh_the_same() {
        let up = [[1, 0, 0, 0]];
        let down = [[0, 9, 0, 0]];
        let q = other_probs(&up, &down)[0];
        assert!((q[0] - (0.5 * 2.0 / 5.0 + 0.5 * 1.0 / 13.0)).abs() < 1e-12);
        assert!((q[1] - (0.5 * 1.0 / 5.0 + 0.5 * 10.0 / 13.0)).abs() < 1e-12);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(other_probs(&[[0; 4]], &[[0; 4]])[0], [0.25; 4]);
    }

    fn two_classes_jittered(motifs: [&[u8]; 2], at: [usize; 2], jitter: usize) -> (Vec<u8>, ContextCounts) {
        let mut state = 11u64;
        let mut next_u = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut seq = Vec::new();
        let mut counts = ContextCounts::new();
        for i in 0..400 {
            let begin = seq.len();
            for _ in 0..UP {
                seq.push(b"ACGT"[next_u() % 4]);
            }
            let cls = i % 2;
            let j = if jitter == 0 { 0 } else { next_u() % (jitter + 1) };
            let (m, a) = (motifs[cls], at[cls] + j);
            let chosen = seq.len();
            seq[chosen - a..chosen - a + m.len()].copy_from_slice(m);
            seq.extend_from_slice(b"ATG");
            for _ in 0..(DOWN + UP) {
                seq.push(b"ACGT"[next_u() % 4]);
            }
            let second = seq.len();
            seq.extend_from_slice(b"ATG");
            for _ in 0..DOWN {
                seq.push(b"ACGT"[next_u() % 4]);
            }
            let orf = Orf {
                strand: Strand::Forward,
                begin,
                end: seq.len(),
                open_5p: false,
                open_3p: false,
                starts: vec![Start { pos: chosen, codon: Atg }, Start { pos: second, codon: Atg }],
            };
            counts.add(&seq, &orf, Some(chosen), 0);
        }
        (seq, counts)
    }

    #[test]
    fn mixture_finds_two_shifted_classes() {
        let (_, counts) = two_classes_jittered([b"AGGAGG", b"TTTATA"], [13, 29], 2);
        let plain = counts.model();
        let mix = counts.mixture_centred_on(&counts, 2);
        let summary = mix.m1_summary().expect("m1 summary");
        assert_ne!(summary.variant, M1Variant::TwoClassBic, "expected 3-class for SD + TATA: {summary:?}");
        assert!(summary.tau0_peak_offset >= -17 && summary.tau0_peak_offset <= -11, "{summary:?}");
        let t1 = summary.tau1_peak_offset.unwrap();
        assert!(t1 >= -33 && t1 <= -27, "{summary:?}");

        let probe = |motif: Option<(&[u8], usize)>| {
            let mut s = vec![b'C'; UP];
            if let Some((m, a)) = motif {
                s[UP - a..UP - a + m.len()].copy_from_slice(m);
            }
            s.extend_from_slice(b"ATG");
            s.extend(std::iter::repeat_n(b'C', DOWN));
            s
        };
        let sd = probe(Some((b"AGGAGG", 14)));
        let box_ = probe(Some((b"TTTATA", 30)));
        let none = probe(None);
        for s in [&sd, &box_] {
            let gain_plain = plain.weight(s, UP) - plain.weight(&none, UP);
            let gain_mix = mix.weight(s, UP) - mix.weight(&none, UP);
            assert!(gain_plain > 0.0 && gain_mix > gain_plain + 1.0, "{gain_plain} {gain_mix}");
        }
        let mean = counts.windows.iter().map(|x| mix.window_weight(x)).sum::<f64>() / counts.windows.len() as f64;
        assert!((mean - mix.offset).abs() < 1e-9);
    }

    #[test]
    fn bic_keeps_two_class_on_pure_sd() {
        let mut state = 7u64;
        let mut rnd_base = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            b"ACGT"[((state >> 33) % 4) as usize]
        };
        let mut seq = Vec::new();
        let mut counts = ContextCounts::new();
        for _ in 0..300 {
            let begin = seq.len();
            seq.extend((0..UP).map(|_| rnd_base()));
            let chosen = seq.len();
            seq[chosen - 14..chosen - 8].copy_from_slice(b"AGGAGG");
            seq.extend_from_slice(b"ATG");
            seq.extend((0..DOWN + UP).map(|_| rnd_base()));
            let second = seq.len();
            seq.extend_from_slice(b"ATG");
            seq.extend((0..DOWN).map(|_| rnd_base()));
            let orf = Orf {
                strand: Strand::Forward,
                begin,
                end: seq.len(),
                open_5p: false,
                open_3p: false,
                starts: vec![Start { pos: chosen, codon: Atg }, Start { pos: second, codon: Atg }],
            };
            counts.add(&seq, &orf, Some(chosen), 0);
        }
        let mix = counts.mixture_centred_on(&counts, 2);
        let summary = mix.m1_summary().expect("m1 summary");
        assert_eq!(summary.variant, M1Variant::TwoClassBic, "expected BIC fallback on pure SD: {summary:?}");
        assert_eq!(mix.class_shares().len(), 2);
    }

    #[test]
    fn shifted_hamming_checks_all_offsets() {
        let m0 = kmer_to_bases(encode_kmer(&[0, 2, 2, 0, 2, 2]).unwrap()); // AGGAGG
        // Same motif shifted by +1 with random tail -> distance should be 1 (< 3).
        let shifted = encode_kmer(&[2, 2, 0, 2, 2, 1]).unwrap(); // GGAGGC
        assert!(shifted_min_hamming(&m0, shifted) < 3);
        // Unrelated motif -> distance >= 3.
        let other = encode_kmer(&[3, 0, 3, 0, 3, 3]).unwrap(); // TATATT
        assert!(shifted_min_hamming(&m0, other) >= 3);
    }

    #[test]
    fn exp_of_zero_is_one() {
        assert_eq!(0.0f64.exp().to_bits(), 1.0f64.to_bits());
        assert_eq!((-0.0f64).exp().to_bits(), 1.0f64.to_bits());
        for d in [0.0, -0.0, -1e-300, -0.5, -40.0, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(exp_or_one(d).to_bits(), d.exp().to_bits(), "{d}");
        }
    }

    #[test]
    fn encoded_paths_match_direct_ones() {
        let mut state = 11u64;
        let mut seq: Vec<u8> = (0..3000)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGTACGTACGTACGTN"[((state >> 33) % 17) as usize]
            })
            .collect();
        seq[1500..1510].fill(b'N');
        let code = crate::code::GeneticCode::new(11).unwrap();
        let enc = crate::code::Encoded::new(&seq);
        let (mut direct, mut encoded) = (ContextCounts::new(), ContextCounts::new());
        for o in crate::orfs::orfs_on_strand(&seq, crate::orfs::Strand::Forward, &code, 0) {
            for s in o.starts.iter().step_by(3) {
                direct.add(&seq, &o, Some(s.pos), 0);
                encoded.add_encoded(&enc.bases, &o, Some(s.pos), 0);
            }
        }
        assert!(direct.n_chosen > 50);
        assert_eq!((&direct.chosen, &direct.upstream, &direct.downstream), (&encoded.chosen, &encoded.upstream, &encoded.downstream));
        assert_eq!(direct.windows, encoded.windows);
        let mut from_windows = ContextCounts::new();
        for o in crate::orfs::orfs_on_strand(&seq, crate::orfs::Strand::Forward, &code, 0) {
            let windows: Vec<Window> = o.starts.iter().map(|s| window_encoded(&enc.bases, s.pos)).collect();
            for j in (0..o.starts.len()).step_by(3) {
                from_windows.add_windows(&windows, j);
            }
        }
        assert_eq!((&direct.chosen, &direct.upstream, &direct.downstream), (&from_windows.chosen, &from_windows.upstream, &from_windows.downstream));
        assert_eq!(direct.windows, from_windows.windows);
        let all: Vec<Window> = (0..seq.len() - 2).map(|pos| window_encoded(&enc.bases, pos)).collect();
        let (m_v2, stats) = direct.fit_stats(Some(&direct), 2);
        let m_legacy = stats.model();
        for model in [ContextModel::flat(), direct.model(), m_v2, m_legacy] {
            let mut batched = Vec::new();
            model.window_weights(&all, &mut batched);
            assert_eq!(batched.len(), all.len());
            for (pos, b) in batched.iter().enumerate() {
                assert_eq!(b.to_bits(), model.weight_direct(&seq, pos).to_bits(), "{pos}");
                let w = model.weight_direct(&seq, pos);
                assert_eq!(model.weight(&seq, pos).to_bits(), w.to_bits(), "{pos}");
                assert_eq!(model.weight_encoded(&enc.bases, pos).to_bits(), w.to_bits(), "{pos}");
            }
        }
        // Verify M1-v2 is strictly deterministic across repeated fits.
        let m_v2_again = direct.mixture_centred_on(&direct, 2);
        assert_eq!(m_v2_again, direct.mixture_centred_on(&direct, 2));
    }

    #[test]
    fn adapt_with_map_em_shifts_class_shares() {
        let mut s0 = vec![[1.0; 4]; UP];
        let mut s1 = vec![[1.0; 4]; UP];
        for p in 18..25 {
            s0[p] = [16.0, 1.0, 1.0, 1.0];
            s1[p] = [1.0, 1.0, 16.0, 1.0];
        }
        let prior = ContextStats {
            chosen: vec![[5; 4]; LEN],
            upstream: vec![[5; 4]; LEN],
            downstream: vec![[5; 4]; LEN],
            n_chosen: 20,
            classes: vec![(16.0, s0), (4.0, s1)],
            offset: 0.0,
            m1: None,
            m1_diag: None,
            legacy_v1: false,
        };
        let mut obs = ContextCounts::new();
        let mut win = [1u8; LEN];
        win[18..25].fill(2);
        for _ in 0..120 {
            obs.add_windows(&[win], 0);
        }
        let adapted = prior.adapt_with(&obs);
        let (sh0, sh1) = (adapted.classes[0].0, adapted.classes[1].0);
        assert!(sh1 > sh0 * 5.0, "expected class 1 to dominate after MAP-EM: {sh0} vs {sh1}");
        assert!(((sh0 + sh1) - 140.0).abs() < 1e-6, "total weight conserved: {}", sh0 + sh1);
    }

    #[test]
    fn m1_params_from_raw_rejects_invalid_probs() {
        let mut vals = vec![0.25f64; M1Params::N_FLOATS];
        assert!(M1Params::from_raw(true, 0, &vals).is_some());
        for bad in [0.0, -0.1, 1.01, 1e-35, f64::NAN, f64::INFINITY] {
            let mut v = vals.clone();
            v[10] = bad;
            assert!(M1Params::from_raw(true, 0, &v).is_none(), "expected reject for {bad}");
        }
        vals[1] = 0.0;
        assert!(M1Params::from_raw(true, 0, &vals).is_none());
        assert!(M1Params::from_raw(false, 2, &vals).is_some());
    }

    #[test]
    fn warm_start_preserves_locked_metadata() {
        let mut counts = ContextCounts::new();
        for i in 0..240usize {
            let mut win = [0u8; LEN];
            for (k, slot) in win.iter_mut().enumerate() {
                *slot = ((i + k * 3 + 1) % 4) as u8;
            }
            // Seed a clear SD motif in [-15, -10] (indices 20..26) for half and a TATA-like motif for half.
            if i < 120 {
                let sd = [0u8, 0, 2, 2, 0, 2]; // AAGGAG
                win[22..28].copy_from_slice(&sd);
            } else {
                let tata = [3u8, 3, 0, 3, 0, 3]; // TTATAT
                win[5..11].copy_from_slice(&tata);
            }
            let mut rival = [1u8; LEN];
            for (k, slot) in rival.iter_mut().enumerate() {
                *slot = ((i + k) % 4) as u8;
            }
            counts.add_windows(&[win, rival], 0);
        }
        let (cold_m, cold_st) = counts.fit_stats(None, 2);
        let cold_diag = cold_st.m1_diag.expect("cold M1 diag");
        let prev_p = cold_m.m1_params().expect("cold M1 params");
        let prev_wm = cold_m.m1_warm_meta().expect("cold M1 warm meta");

        let (_warm_m, warm_st) = counts.fit_stats_warm(None, 2, Some(&prev_p), Some(prev_wm));
        let warm_diag = warm_st.m1_diag.expect("warm M1 diag");
        assert_eq!(warm_diag.seed_m0, cold_diag.seed_m0);
        assert_eq!(warm_diag.seed_m1_b, cold_diag.seed_m1_b);
        assert_eq!(warm_diag.s1_star_offset, cold_diag.s1_star_offset);
        assert_eq!(warm_diag.bic_gain, cold_diag.bic_gain);
        assert_eq!(warm_diag.bic_thresh, cold_diag.bic_thresh);
        assert_ne!(warm_diag.seed_m0, "AAAAAA");
    }

    #[test]
    fn em_max_iter_likelihood_matches_final_params() {
        let mut packed = Vec::with_capacity(64);
        for i in 0..64usize {
            let mut win = [0u8; LEN];
            for (p, slot) in win[..UP].iter_mut().enumerate() {
                *slot = ((i + p * 3) % 4) as u8;
            }
            if i < 32 {
                win[22..28].copy_from_slice(&[0, 0, 2, 2, 0, 2]);
            } else {
                win[6..12].copy_from_slice(&[3, 3, 0, 3, 0, 3]);
            }
            packed.push(PackedUp::from_window(&win));
        }
        let mut total_d_obs = [[0.0f64; 4]; DISTAL_LEN];
        for pk in &packed {
            for p in 0..DISTAL_LEN {
                total_d_obs[p][pk.bases[p] as usize] += 1.0;
            }
        }
        let uni4 = [0.25f64; 4];
        let mut theta0 = [[0.10f64; 4]; MOTIF_W];
        let mut theta1 = [[0.10f64; 4]; MOTIF_W];
        for j in 0..MOTIF_W {
            theta0[j][[0, 0, 2, 2, 0, 2][j]] = 0.70;
            theta1[j][[3, 3, 0, 3, 0, 3][j]] = 0.70;
        }
        let tau0 = [1.0 / S0_LEN as f64; S0_LEN];
        let tau1 = [1.0 / S1_LEN as f64; S1_LEN];
        let s1 = run_stage1_em(
            &packed,
            &total_d_obs,
            [0.6, 0.4],
            theta0,
            tau0,
            [uni4; PROX_LEN],
            [uni4; PROX_LEN],
            [uni4; DISTAL_LEN],
            1,
            1e-12,
        );
        let exact_s1 = eval_stage1_ll(&packed, &total_d_obs, &s1.pi, &s1.theta0, &s1.tau0, &s1.phi0, &s1.phi_bg, &s1.bd);
        assert!((s1.avg_ll - exact_s1).abs() < 1e-12, "stage1: {} vs {}", s1.avg_ll, exact_s1);

        let s3 = run_stage3_em(&packed, &total_d_obs, init_stage3_state(packed.len(), &s1, theta1, tau1), 1, 1e-12, f64::NEG_INFINITY);
        assert!(!s3.converged);
        let exact_s3 = eval_stage3_ll(&packed, &total_d_obs, &s3);
        assert!((s3.avg_ll - exact_s3).abs() < 1e-12, "stage3: {} vs {}", s3.avg_ll, exact_s3);
    }

    #[test]
    fn merge_and_adapt_clear_m1_contract() {
        let mut counts = ContextCounts::new();
        for i in 0..240usize {
            let mut win = [0u8; LEN];
            for (k, slot) in win.iter_mut().enumerate() {
                *slot = ((i + k * 3 + 1) % 4) as u8;
            }
            if i < 120 {
                win[22..28].copy_from_slice(&[0, 0, 2, 2, 0, 2]);
            } else {
                win[5..11].copy_from_slice(&[3, 3, 0, 3, 0, 3]);
            }
            let rival = [1u8; LEN];
            counts.add_windows(&[win, rival], 0);
        }
        let (_m, mut st) = counts.fit_stats(None, 2);
        assert!(st.m1.is_some(), "expected M1 params on 240-gene synthetic fixture");
        let adapted = st.adapt_with(&counts);
        assert!(adapted.m1.is_none());
        assert!(adapted.m1_diag.is_none());
        assert_eq!(adapted.legacy_v1, st.legacy_v1);

        let other = st.clone();
        st.merge(&other);
        assert!(st.m1.is_none());
        assert!(st.m1_diag.is_none());
    }
}
