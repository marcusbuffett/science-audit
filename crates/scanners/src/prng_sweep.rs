use crate::prng_ziggurat::{FI_DOUBLE, KI_DOUBLE, WI_DOUBLE, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"PRNGCORP";
const WIN_LEN: usize = 14;
const WIN_LEN_SHORT: usize = 10;
const CANON_FLIP_MASK: u64 = 0x00DD_DDDD_DDDD_DDDD;
const CANON_FLIP_MASK_SHORT: u64 = 0x0000_0099_9999_9999;
const BLOOM_BITS_LOG2: u32 = 30; // 2^30 bits = 128 MiB
const BLOOM_MASK: u64 = (1u64 << BLOOM_BITS_LOG2) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Generator {
    MatlabNormal,
    MatlabUniform,
    MatlabAbsNormal,
    MatlabExp,
    NumpyMtNormal,
    NumpyMtUniform,
    NumpyMtAbsNormal,
    NumpyMtExp,
    NumpyPcg64Normal,
    NumpyPcg64Uniform,
    NumpyPcg64AbsNormal,
    RNormal,
    RUniform,
    RAbsNormal,
    PythonGauss,
    PythonAbsGauss,
    PythonNormalvariate,
    PythonUniform,
    CppMt19937,
    MsvcrtRand,
    GlibcRand,
}

impl Generator {
    pub fn name(self) -> &'static str {
        match self {
            Self::MatlabNormal => "matlab_normal",
            Self::MatlabUniform => "matlab_uniform",
            Self::MatlabAbsNormal => "matlab_abs_normal",
            Self::MatlabExp => "matlab_exp",
            Self::NumpyMtNormal => "numpy_mt_normal",
            Self::NumpyMtUniform => "numpy_mt_uniform",
            Self::NumpyMtAbsNormal => "numpy_mt_abs_normal",
            Self::NumpyMtExp => "numpy_mt_exp",
            Self::NumpyPcg64Normal => "numpy_pcg64_normal",
            Self::NumpyPcg64Uniform => "numpy_pcg64_uniform",
            Self::NumpyPcg64AbsNormal => "numpy_pcg64_abs_normal",
            Self::RNormal => "r_normal",
            Self::RUniform => "r_uniform",
            Self::RAbsNormal => "r_abs_normal",
            Self::PythonGauss => "python_gauss",
            Self::PythonAbsGauss => "python_abs_gauss",
            Self::PythonNormalvariate => "python_normalvariate",
            Self::PythonUniform => "python_uniform",
            Self::CppMt19937 => "cpp_mt19937",
            Self::MsvcrtRand => "msvcrt_rand",
            Self::GlibcRand => "glibc_rand",
        }
    }

    pub fn all_scientific() -> &'static [Self] {
        &[
            Self::MatlabNormal,
            Self::MatlabUniform,
            Self::MatlabAbsNormal,
            Self::MatlabExp,
            Self::NumpyMtNormal,
            Self::NumpyMtUniform,
            Self::NumpyMtAbsNormal,
            Self::NumpyMtExp,
            Self::NumpyPcg64Normal,
            Self::NumpyPcg64Uniform,
            Self::NumpyPcg64AbsNormal,
            Self::RNormal,
            Self::RUniform,
            Self::RAbsNormal,
            Self::PythonGauss,
            Self::PythonAbsGauss,
            Self::PythonNormalvariate,
            Self::PythonUniform,
            Self::CppMt19937,
        ]
    }

    pub fn timestamp_generators() -> &'static [Self] {
        &[
            Self::MsvcrtRand,
            Self::GlibcRand,
            Self::CppMt19937,
            Self::NumpyMtNormal,
            Self::NumpyMtUniform,
            Self::NumpyPcg64Normal,
            Self::RNormal,
            Self::PythonGauss,
            Self::PythonUniform,
            Self::MatlabNormal,
        ]
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "matlab_normal" => Some(Self::MatlabNormal),
            "matlab_uniform" => Some(Self::MatlabUniform),
            "matlab_abs_normal" => Some(Self::MatlabAbsNormal),
            "matlab_exp" => Some(Self::MatlabExp),
            "numpy_mt_normal" => Some(Self::NumpyMtNormal),
            "numpy_mt_uniform" => Some(Self::NumpyMtUniform),
            "numpy_mt_abs_normal" => Some(Self::NumpyMtAbsNormal),
            "numpy_mt_exp" => Some(Self::NumpyMtExp),
            "numpy_pcg64_normal" => Some(Self::NumpyPcg64Normal),
            "numpy_pcg64_uniform" => Some(Self::NumpyPcg64Uniform),
            "numpy_pcg64_abs_normal" => Some(Self::NumpyPcg64AbsNormal),
            "r_normal" => Some(Self::RNormal),
            "r_uniform" => Some(Self::RUniform),
            "r_abs_normal" => Some(Self::RAbsNormal),
            "python_gauss" => Some(Self::PythonGauss),
            "python_abs_gauss" => Some(Self::PythonAbsGauss),
            "python_normalvariate" => Some(Self::PythonNormalvariate),
            "python_uniform" => Some(Self::PythonUniform),
            "cpp_mt19937" => Some(Self::CppMt19937),
            "msvcrt_rand" => Some(Self::MsvcrtRand),
            "glibc_rand" => Some(Self::GlibcRand),
            _ => None,
        }
    }
}

// ============================================================================
// Core PRNG Engines (Bit-Exact Pure Rust)
// ============================================================================

struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    fn from_genrand(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            let prev = mt[i - 1];
            mt[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, idx: 624 }
    }

    fn from_python_seed(seed: u64) -> Self {
        let key_buf: [u32; 2] = [seed as u32, (seed >> 32) as u32];
        let key: &[u32] = if seed <= u32::MAX as u64 {
            &key_buf[..1]
        } else {
            &key_buf[..2]
        };
        let mut s = Self::from_genrand(19650218);
        let mut i: usize = 1;
        let mut j: usize = 0;
        let k = 624usize.max(key.len());
        for _ in 0..k {
            let prev = s.mt[i - 1];
            s.mt[i] = (s.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1664525)))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                s.mt[0] = s.mt[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            let prev = s.mt[i - 1];
            s.mt[i] = (s.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1566083941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                s.mt[0] = s.mt[623];
                i = 1;
            }
        }
        s.mt[0] = 0x8000_0000;
        s.idx = 624;
        s
    }

    fn from_r_seed(seed: u32) -> Self {
        let mut s = seed;
        for _ in 0..50 {
            s = s.wrapping_mul(69069).wrapping_add(1);
        }
        // Note: R runs 50 warmups, then 1 extra step for the seed slot, then 624 key words
        s = s.wrapping_mul(69069).wrapping_add(1);
        let mut mt = [0u32; 624];
        for slot in &mut mt {
            s = s.wrapping_mul(69069).wrapping_add(1);
            *slot = s;
        }
        Self { mt, idx: 624 }
    }

    #[inline(always)]
    fn twist(&mut self) {
        const MATRIX_A: u32 = 0x9908_b0df;
        const UPPER_MASK: u32 = 0x8000_0000;
        const LOWER_MASK: u32 = 0x7fff_ffff;
        for kk in 0..227 {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk + 397] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        }
        for kk in 227..623 {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk - 227] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        }
        let y = (self.mt[623] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
        self.mt[623] = self.mt[396] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        self.idx = 0;
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    #[inline(always)]
    fn next_f64_53(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }
}

struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    const MULT: u128 = ((2549297995355413924u64 as u128) << 64) | (4865540595714422341u64 as u128);

    fn from_numpy_seed(seed: u64) -> Self {
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_MULT_L: u32 = 0xca01_f9dd;
        const MIX_MULT_R: u32 = 0x4973_f715;

        let mut hc = INIT_A;
        let mut hashmix = |mut v: u32| -> u32 {
            v ^= hc;
            hc = hc.wrapping_mul(MULT_A);
            v = v.wrapping_mul(hc);
            v ^ (v >> 16)
        };
        let mix = |x: u32, y: u32| -> u32 {
            let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
            r ^ (r >> 16)
        };

        let ent_buf = [seed as u32, (seed >> 32) as u32];
        let ent: &[u32] = if seed <= u32::MAX as u64 {
            &ent_buf[..1]
        } else {
            &ent_buf[..2]
        };

        let mut pool = [0u32; 4];
        for i in 0..4 {
            let v = if i < ent.len() { ent[i] } else { 0 };
            pool[i] = hashmix(v);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
                }
            }
        }

        let mut hc_b = INIT_B;
        let mut words = [0u32; 8];
        for i in 0..8 {
            let mut dv = pool[i % 4];
            dv ^= hc_b;
            hc_b = hc_b.wrapping_mul(MULT_B);
            dv = dv.wrapping_mul(hc_b);
            dv ^= dv >> 16;
            words[i] = dv;
        }
        let s0 = (words[0] as u64) | ((words[1] as u64) << 32);
        let s1 = (words[2] as u64) | ((words[3] as u64) << 32);
        let i0 = (words[4] as u64) | ((words[5] as u64) << 32);
        let i1 = (words[6] as u64) | ((words[7] as u64) << 32);

        let initstate = ((s0 as u128) << 64) | (s1 as u128);
        let initseq = ((i0 as u128) << 64) | (i1 as u128);
        let inc = (initseq << 1) | 1;
        let mut st: u128 = 0;
        st = st.wrapping_mul(Self::MULT).wrapping_add(inc);
        st = st.wrapping_add(initstate);
        st = st.wrapping_mul(Self::MULT).wrapping_add(inc);
        Self { state: st, inc }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    #[inline(always)]
    fn next_normal(&mut self) -> f64 {
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = if (r & 1) != 0 { -1.0 } else { 1.0 };
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let x = (rabs as f64) * WI_DOUBLE[idx] * sign;
            if rabs < KI_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIGGURAT_NOR_INV_R * (-self.next_f64()).ln_1p();
                    let yy = -(-self.next_f64()).ln_1p();
                    if yy + yy > xx * xx {
                        return if ((rabs >> 8) & 1) != 0 {
                            -(ZIGGURAT_NOR_R + xx)
                        } else {
                            ZIGGURAT_NOR_R + xx
                        };
                    }
                }
            } else {
                let u = self.next_f64();
                if (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * u + FI_DOUBLE[idx] < (-0.5 * x * x).exp()
                {
                    return x;
                }
            }
        }
    }
}

struct MatlabZigTable {
    x: [f64; 257],
    density: [f64; 257],
}

fn matlab_zig_table() -> &'static MatlabZigTable {
    static TBL: OnceLock<MatlabZigTable> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut x = [0.0f64; 257];
        x[255] = 3.654152885361009;
        x[256] = 3.91075795952492;
        for i in (1..=254).rev() {
            let a = x[i + 1];
            x[i] = (-2.0 * (0.004928673233974655 / a + (-a * a * 0.5).exp()).ln()).sqrt();
        }
        let mut density = [0.0f64; 257];
        for i in 0..257 {
            density[i] = (-0.5 * x[i] * x[i]).exp();
        }
        MatlabZigTable { x, density }
    })
}

/// Wichura AS241 standard normal quantile (matches R qnorm / scipy ndtri to ~1e-16).
#[inline]
fn qnorm_as241(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q
            * (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r
                + 6.7265770927008700853e4)
                * r
                + 4.5921953931549871457e4)
                * r
                + 1.3731693765509461125e4)
                * r
                + 1.9715909503065514427e3)
                * r
                + 1.3314166789178437745e2)
                * r
                + 3.3871328727963666080e0)
            / (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r
                + 3.9307895800092710610e4)
                * r
                + 2.1213794301586595867e4)
                * r
                + 5.3941960214247511077e3)
                * r
                + 6.8718700749205790830e2)
                * r
                + 4.2313330701600911252e1)
                * r
                + 1.0);
    }
    let r = if q < 0.0 { p } else { 1.0 - p };
    let r = (-r.ln()).sqrt();
    let val = if r <= 5.0 {
        let r = r - 1.6;
        (((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r
            + 2.41780725177450611770e-1)
            * r
            + 1.27045825245236838258e0)
            * r
            + 3.64784832476320460504e0)
            * r
            + 5.76949722146069140550e0)
            * r
            + 4.63033784615654529590e0)
            * r
            + 1.42343711074968357734e0)
            / (((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r
                + 1.51986665636164571966e-2)
                * r
                + 1.48103976427480074590e-1)
                * r
                + 6.89767334985100004550e-1)
                * r
                + 1.67638483018380384940e0)
                * r
                + 2.05319162663775882187e0)
                * r
                + 1.0)
    } else {
        let r = r - 5.0;
        (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r
            + 1.24266094738807843860e-3)
            * r
            + 2.65321895265761230930e-2)
            * r
            + 2.96560571828504891230e-1)
            * r
            + 1.78482653991729133580e0)
            * r
            + 5.46378491116411436990e0)
            * r
            + 6.65790464350110377720e0)
            / (((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r
                + 1.84631831751005468180e-5)
                * r
                + 7.86869131145613259100e-4)
                * r
                + 1.48753612908506148525e-2)
                * r
                + 1.36929880922735805310e-1)
                * r
                + 5.99832206555887937690e-1)
                * r
                + 1.0)
    };
    if q < 0.0 { -val } else { val }
}

struct GlibcRand {
    r: [u32; 31],
    fptr: usize,
    rptr: usize,
}

impl GlibcRand {
    fn new(seed: u32) -> Self {
        let mut init = [0u32; 344];
        init[0] = if seed == 0 { 1 } else { seed };
        for i in 1..31 {
            let prev = init[i - 1] as i32 as i64;
            let mut v = (16807i64 * prev) % 2147483647i64;
            if v < 0 {
                v += 2147483647;
            }
            init[i] = v as u32;
        }
        for i in 31..34 {
            init[i] = init[i - 31];
        }
        for i in 34..344 {
            init[i] = init[i - 31].wrapping_add(init[i - 3]);
        }
        let mut r = [0u32; 31];
        // State after 344 iterations corresponds to cyclic buffer of last 31 entries
        // Actually track directly: index k = 344 % 31 = 3
        for k in 0..31 {
            r[(344 - 31 + k) % 31] = init[344 - 31 + k];
        }
        Self {
            r,
            fptr: 344 % 31, // 3
            rptr: (344 - 3) % 31, // 0
        }
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        let v = self.r[self.fptr].wrapping_add(self.r[self.rptr]);
        self.r[self.fptr] = v;
        self.fptr += 1;
        if self.fptr == 31 {
            self.fptr = 0;
        }
        self.rptr += 1;
        if self.rptr == 31 {
            self.rptr = 0;
        }
        v >> 1
    }
}

enum StreamState {
    MatlabNormal(Mt19937),
    MatlabUniform(Mt19937),
    MatlabAbsNormal(Mt19937),
    MatlabExp(Mt19937),
    NumpyMtNormal(Mt19937, Option<f64>),
    NumpyMtUniform(Mt19937),
    NumpyMtAbsNormal(Mt19937, Option<f64>),
    NumpyMtExp(Mt19937),
    NumpyPcg64Normal(Pcg64),
    NumpyPcg64Uniform(Pcg64),
    NumpyPcg64AbsNormal(Pcg64),
    RNormal(Mt19937),
    RUniform(Mt19937),
    RAbsNormal(Mt19937),
    PythonGauss(Mt19937, Option<f64>),
    PythonAbsGauss(Mt19937, Option<f64>),
    PythonNormalvariate(Mt19937),
    PythonUniform(Mt19937),
    CppMt19937(Mt19937),
    MsvcrtRand(u32),
    GlibcRand(GlibcRand),
}

impl StreamState {
    fn new(kind: Generator, seed: u64) -> Self {
        match kind {
            Generator::MatlabNormal => {
                let s = if seed == 0 { 5489 } else { seed as u32 };
                Self::MatlabNormal(Mt19937::from_genrand(s))
            }
            Generator::MatlabUniform => {
                let s = if seed == 0 { 5489 } else { seed as u32 };
                Self::MatlabUniform(Mt19937::from_genrand(s))
            }
            Generator::MatlabAbsNormal => {
                let s = if seed == 0 { 5489 } else { seed as u32 };
                Self::MatlabAbsNormal(Mt19937::from_genrand(s))
            }
            Generator::MatlabExp => {
                let s = if seed == 0 { 5489 } else { seed as u32 };
                Self::MatlabExp(Mt19937::from_genrand(s))
            }
            Generator::NumpyMtNormal => {
                Self::NumpyMtNormal(Mt19937::from_genrand(seed as u32), None)
            }
            Generator::NumpyMtUniform => Self::NumpyMtUniform(Mt19937::from_genrand(seed as u32)),
            Generator::NumpyMtAbsNormal => {
                Self::NumpyMtAbsNormal(Mt19937::from_genrand(seed as u32), None)
            }
            Generator::NumpyMtExp => Self::NumpyMtExp(Mt19937::from_genrand(seed as u32)),
            Generator::NumpyPcg64Normal => Self::NumpyPcg64Normal(Pcg64::from_numpy_seed(seed)),
            Generator::NumpyPcg64Uniform => Self::NumpyPcg64Uniform(Pcg64::from_numpy_seed(seed)),
            Generator::NumpyPcg64AbsNormal => {
                Self::NumpyPcg64AbsNormal(Pcg64::from_numpy_seed(seed))
            }
            Generator::RNormal => Self::RNormal(Mt19937::from_r_seed(seed as u32)),
            Generator::RUniform => Self::RUniform(Mt19937::from_r_seed(seed as u32)),
            Generator::RAbsNormal => Self::RAbsNormal(Mt19937::from_r_seed(seed as u32)),
            Generator::PythonGauss => Self::PythonGauss(Mt19937::from_python_seed(seed), None),
            Generator::PythonAbsGauss => {
                Self::PythonAbsGauss(Mt19937::from_python_seed(seed), None)
            }
            Generator::PythonNormalvariate => {
                Self::PythonNormalvariate(Mt19937::from_python_seed(seed))
            }
            Generator::PythonUniform => Self::PythonUniform(Mt19937::from_python_seed(seed)),
            Generator::CppMt19937 => Self::CppMt19937(Mt19937::from_genrand(seed as u32)),
            Generator::MsvcrtRand => Self::MsvcrtRand(seed as u32),
            Generator::GlibcRand => Self::GlibcRand(GlibcRand::new(seed as u32)),
        }
    }

    #[inline(always)]
    fn matlab_next_normal(mt: &mut Mt19937) -> f64 {
        let tbl = matlab_zig_table();
        loop {
            let a = mt.next_u32();
            let b = mt.next_u32();
            let i = ((b >> 24) + 1) as usize;
            let raw = (((a >> 3) as u64) * (1u64 << 24) + ((b & 0x00ff_ffff) as u64)) as f64;
            let v = (raw * (1.0 / 4503599627370496.0) - 1.0) * tbl.x[i];
            if v.abs() < tbl.x[i - 1] {
                return v;
            }
            if i == 256 {
                loop {
                    let t = -mt.next_f64_53().ln() / tbl.x[255];
                    if -2.0 * mt.next_f64_53().ln() >= t * t {
                        return (tbl.x[255] + t).copysign(v);
                    }
                }
            } else if tbl.density[i] + mt.next_f64_53() * (tbl.density[i - 1] - tbl.density[i])
                < (-0.5 * v * v).exp()
            {
                return v;
            }
        }
    }

    #[inline(always)]
    fn numpy_mt_next_normal(mt: &mut Mt19937, spare: &mut Option<f64>) -> f64 {
        if let Some(v) = spare.take() {
            return v;
        }
        loop {
            let x1 = 2.0 * mt.next_f64_53() - 1.0;
            let x2 = 2.0 * mt.next_f64_53() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                *spare = Some(f * x1);
                return f * x2;
            }
        }
    }

    #[inline(always)]
    fn r_next_normal(mt: &mut Mt19937) -> f64 {
        let mut u1 = (mt.next_u32() as f64) * (1.0 / 4294967296.0);
        if u1 == 0.0 {
            u1 = 0.5 / 4294967295.0;
        }
        let mut u2 = (mt.next_u32() as f64) * (1.0 / 4294967296.0);
        if u2 == 0.0 {
            u2 = 0.5 / 4294967295.0;
        }
        let p = ((134217728.0 * u1).floor() + u2) * (1.0 / 134217728.0);
        qnorm_as241(p)
    }

    #[inline(always)]
    fn py_next_gauss(mt: &mut Mt19937, spare: &mut Option<f64>) -> f64 {
        if let Some(v) = spare.take() {
            return v;
        }
        let x2pi = mt.next_f64_53() * (2.0 * PI);
        let g2rad = (-2.0 * (1.0 - mt.next_f64_53()).ln()).sqrt();
        let z = x2pi.cos() * g2rad;
        *spare = Some(x2pi.sin() * g2rad);
        z
    }

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        match self {
            Self::MatlabNormal(mt) => Self::matlab_next_normal(mt),
            Self::MatlabAbsNormal(mt) => Self::matlab_next_normal(mt).abs(),
            Self::MatlabExp(mt) => -mt.next_f64_53().max(1e-300).ln(),
            Self::MatlabUniform(mt) | Self::NumpyMtUniform(mt) | Self::PythonUniform(mt) => {
                mt.next_f64_53()
            }
            Self::NumpyMtNormal(mt, spare) => Self::numpy_mt_next_normal(mt, spare),
            Self::NumpyMtAbsNormal(mt, spare) => Self::numpy_mt_next_normal(mt, spare).abs(),
            Self::NumpyMtExp(mt) => -(1.0 - mt.next_f64_53()).max(1e-300).ln(),
            Self::NumpyPcg64Normal(pcg) => pcg.next_normal(),
            Self::NumpyPcg64AbsNormal(pcg) => pcg.next_normal().abs(),
            Self::NumpyPcg64Uniform(pcg) => pcg.next_f64(),
            Self::RUniform(mt) => {
                let mut u = (mt.next_u32() as f64) * (1.0 / 4294967296.0);
                if u == 0.0 {
                    u = 0.5 / 4294967295.0;
                }
                u
            }
            Self::RNormal(mt) => Self::r_next_normal(mt),
            Self::RAbsNormal(mt) => Self::r_next_normal(mt).abs(),
            Self::PythonGauss(mt, spare) => Self::py_next_gauss(mt, spare),
            Self::PythonAbsGauss(mt, spare) => Self::py_next_gauss(mt, spare).abs(),
            Self::PythonNormalvariate(mt) => {
                const NV_MAGICCONST: f64 = 1.7155277699214135; // 4 * exp(-0.5) / sqrt(2)
                loop {
                    let u1 = mt.next_f64_53();
                    let u2 = 1.0 - mt.next_f64_53();
                    let z = NV_MAGICCONST * (u1 - 0.5) / u2;
                    let zz = z * z * 0.25;
                    if zz <= -u2.ln() {
                        return z;
                    }
                }
            }
            Self::CppMt19937(mt) => mt.next_u32() as f64,
            Self::MsvcrtRand(st) => {
                *st = st.wrapping_mul(214013).wrapping_add(2531011);
                ((*st >> 16) & 0x7fff) as f64
            }
            Self::GlibcRand(g) => g.next_u32() as f64,
        }
    }
}

pub fn generate_stream(kind: Generator, seed: u64, n: usize) -> Vec<f64> {
    let mut st = StreamState::new(kind, seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(st.next_f64());
    }
    out
}

pub fn self_test() -> Result<()> {
    let mut out = serde_json::Map::new();
    for &kind in Generator::all_scientific()
        .iter()
        .chain([Generator::MsvcrtRand, Generator::GlibcRand].iter())
    {
        let v0 = generate_stream(kind, 0, 10);
        let v42 = generate_stream(kind, 42, 10);
        out.insert(
            kind.name().to_string(),
            serde_json::json!({ "seed_0": v0, "seed_42": v42 }),
        );
    }
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

// ============================================================================
// Binary Corpus Loader & 14-Element Ordinal Pattern Index
// ============================================================================

#[derive(Clone, Copy)]
struct ColMeta {
    vals_offset: u64,
    vals_len: u32,
    created_ts_sec: i64,
    year: i32,
}

struct Corpus {
    metas: Vec<ColMeta>,
    vals: Vec<f64>,
}

impl Corpus {
    fn load(path: &Path) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hdr = [0u8; 24];
        f.read_exact(&mut hdr)?;
        ensure!(&hdr[0..8] == MAGIC, "bad magic in {}", path.display());
        let version = u32::from_le_bytes(hdr[8..12].try_into()?);
        ensure!(version == 1, "unsupported corpus version {}", version);
        let n_cols = u32::from_le_bytes(hdr[12..16].try_into()?) as usize;
        let total_floats = u64::from_le_bytes(hdr[16..24].try_into()?) as usize;

        let mut meta_buf = vec![0u8; n_cols * 24];
        f.read_exact(&mut meta_buf)?;
        let mut metas = Vec::with_capacity(n_cols);
        for chunk in meta_buf.chunks_exact(24) {
            metas.push(ColMeta {
                vals_offset: u64::from_le_bytes(chunk[0..8].try_into()?),
                vals_len: u32::from_le_bytes(chunk[8..12].try_into()?),
                created_ts_sec: i64::from_le_bytes(chunk[12..20].try_into()?),
                year: i32::from_le_bytes(chunk[20..24].try_into()?),
            });
        }

        let mut vals = vec![0.0f64; total_floats];
        let vals_bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, total_floats * 8)
        };
        f.read_exact(vals_bytes)?;
        Ok(Self { metas, vals })
    }

    #[inline]
    fn col_slice(&self, idx: usize) -> &[f64] {
        let m = self.metas[idx];
        let s = m.vals_offset as usize;
        &self.vals[s..s + m.vals_len as usize]
    }
}

#[inline(always)]
fn ordinal_key_14(w: &[f64]) -> Option<u64> {
    let mut key: u64 = 0;
    for i in 0..WIN_LEN {
        let xi = w[i];
        let mut r: u64 = 0;
        for j in 0..WIN_LEN {
            if i != j {
                let xj = w[j];
                if (xi - xj).abs() <= 1e-12 * xi.abs().max(xj.abs()).max(1.0) {
                    return None; // tie
                }
                r += (xj < xi) as u64;
            }
        }
        key |= r << (i * 4);
    }
    if (key & 0xf) >= 7 {
        key = CANON_FLIP_MASK - key;
    }
    Some(key)
}

#[inline(always)]
fn hash1(k: u64) -> u64 {
    let x = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

#[inline(always)]
fn hash2(k: u64) -> u64 {
    let x = k.wrapping_mul(0x94d0_49bb_1331_11eb);
    (x ^ (x >> 27)).wrapping_mul(0xd6e8_feb8_6659_fd93)
}

#[derive(Clone, Copy)]
struct AnchorEntry {
    key: u64,
    col_idx: u32,
    col_off: u16,
}

struct OrdinalIndex {
    bloom: Vec<u64>,
    entries: Vec<AnchorEntry>,
}

impl OrdinalIndex {
    fn build(corpus: &Corpus) -> Self {
        let t0 = Instant::now();
        let entries_per_chunk: Vec<Vec<AnchorEntry>> = (0..corpus.metas.len())
            .into_par_iter()
            .chunks(16384)
            .map(|chunk| {
                let mut local = Vec::with_capacity(chunk.len() * 3);
                for col_idx in chunk {
                    let x = corpus.col_slice(col_idx);
                    if x.len() < WIN_LEN {
                        continue;
                    }
                    let max_off = x.len() - WIN_LEN;
                    let targets: [usize; 4] = if max_off == 0 {
                        [0, usize::MAX, usize::MAX, usize::MAX]
                    } else if max_off < 14 {
                        [0, max_off, usize::MAX, usize::MAX]
                    } else if max_off < 30 {
                        [0, max_off / 2, max_off, usize::MAX]
                    } else {
                        [0, max_off / 3, (2 * max_off) / 3, max_off]
                    };
                    let mut last_picked = usize::MAX;
                    for &t in &targets {
                        if t == usize::MAX {
                            continue;
                        }
                        let end_search = (t + 8).min(max_off);
                        for off in t..=end_search {
                            if off == last_picked || off > u16::MAX as usize {
                                continue;
                            }
                            if let Some(key) = ordinal_key_14(&x[off..off + WIN_LEN]) {
                                local.push(AnchorEntry {
                                    key,
                                    col_idx: col_idx as u32,
                                    col_off: off as u16,
                                });
                                last_picked = off;
                                break;
                            }
                        }
                    }
                }
                local
            })
            .collect();

        let total_entries: usize = entries_per_chunk.iter().map(|v| v.len()).sum();
        let mut entries = Vec::with_capacity(total_entries);
        for v in entries_per_chunk {
            entries.extend(v);
        }
        entries.par_sort_unstable_by_key(|e| e.key);

        let mut bloom = vec![0u64; 1usize << (BLOOM_BITS_LOG2 - 6)];
        for e in &entries {
            let b1 = (hash1(e.key) & BLOOM_MASK) as usize;
            let b2 = (hash2(e.key) & BLOOM_MASK) as usize;
            bloom[b1 >> 6] |= 1u64 << (b1 & 63);
            bloom[b2 >> 6] |= 1u64 << (b2 & 63);
        }
        eprintln!(
            "[index] built {} anchor windows from {} cols in {:.2}s (bloom=128MB, entries={:.1}MB)",
            entries.len(),
            corpus.metas.len(),
            t0.elapsed().as_secs_f64(),
            (entries.len() * std::mem::size_of::<AnchorEntry>()) as f64 / 1e6
        );
        Self { bloom, entries }
    }

    #[inline(always)]
    fn maybe_contains(&self, key: u64) -> bool {
        let b1 = (hash1(key) & BLOOM_MASK) as usize;
        if (unsafe { *self.bloom.get_unchecked(b1 >> 6) } & (1u64 << (b1 & 63))) == 0 {
            return false;
        }
        let b2 = (hash2(key) & BLOOM_MASK) as usize;
        (unsafe { *self.bloom.get_unchecked(b2 >> 6) } & (1u64 << (b2 & 63))) != 0
    }

    fn lookup(&self, key: u64) -> &[AnchorEntry] {
        let start = self.entries.partition_point(|e| e.key < key);
        if start >= self.entries.len() || self.entries[start].key != key {
            return &[];
        }
        let mut end = start + 1;
        while end < self.entries.len() && self.entries[end].key == key {
            end += 1;
        }
        &self.entries[start..end]
    }
}

#[inline(always)]
fn short_bin_range(t: f64) -> (u64, u64) {
    let f = t * 16.0;
    let lo = (f - 0.25).floor().clamp(0.0, 15.0) as u64;
    let hi = (f + 0.25).floor().clamp(0.0, 15.0) as u64;
    (lo, hi)
}

#[inline(always)]
fn short_keys_10(w: &[f64]) -> Option<(Vec<u64>, usize)> {
    let mut rk = [0u8; WIN_LEN_SHORT];
    for i in 0..WIN_LEN_SHORT {
        let xi = w[i];
        let mut r = 0u8;
        for j in 0..WIN_LEN_SHORT {
            if i != j {
                let xj = w[j];
                if (xi - xj).abs() <= 1e-12 * xi.abs().max(xj.abs()).max(1.0) {
                    return None;
                }
                r += (xj < xi) as u8;
            }
        }
        rk[i] = r;
    }
    let mut by_rank = [0.0f64; WIN_LEN_SHORT];
    for i in 0..WIN_LEN_SHORT {
        by_rank[rk[i] as usize] = w[i];
    }
    let span = by_rank[WIN_LEN_SHORT - 1] - by_rank[0];
    if !(span > 0.0 && span.is_finite()) {
        return None;
    }
    let mut ord: u64 = 0;
    for i in 0..WIN_LEN_SHORT {
        ord |= (rk[i] as u64) << (i * 4);
    }
    let flipped = (ord & 0xf) >= 5;
    if flipped {
        ord = CANON_FLIP_MASK_SHORT - ord;
    }
    let (t2, t5, t7) = if !flipped {
        (
            (by_rank[2] - by_rank[0]) / span,
            (by_rank[5] - by_rank[0]) / span,
            (by_rank[7] - by_rank[0]) / span,
        )
    } else {
        (
            (by_rank[9] - by_rank[7]) / span,
            (by_rank[9] - by_rank[4]) / span,
            (by_rank[9] - by_rank[2]) / span,
        )
    };
    let (b2_lo, b2_hi) = short_bin_range(t2);
    let (b5_lo, b5_hi) = short_bin_range(t5);
    let (b7_lo, b7_hi) = short_bin_range(t7);
    let mut keys = Vec::with_capacity(8);
    for b2 in b2_lo..=b2_hi {
        for b5 in b5_lo..=b5_hi {
            for b7 in b7_lo..=b7_hi {
                keys.push(ord | (b2 << 40) | (b5 << 44) | (b7 << 48));
            }
        }
    }
    let count = keys.len();
    Some((keys, count))
}

struct ShortOrdinalIndex {
    bloom: Vec<u64>,
    entries: Vec<AnchorEntry>,
}

impl ShortOrdinalIndex {
    fn build(corpus: &Corpus) -> Self {
        let t0 = Instant::now();
        let entries_per_chunk: Vec<Vec<AnchorEntry>> = (0..corpus.metas.len())
            .into_par_iter()
            .chunks(16384)
            .map(|chunk| {
                let mut local = Vec::with_capacity(chunk.len() * 2);
                for col_idx in chunk {
                    let x = corpus.col_slice(col_idx);
                    if x.len() < WIN_LEN_SHORT || x.len() >= WIN_LEN {
                        continue;
                    }
                    let max_off = x.len() - WIN_LEN_SHORT;
                    let offs: [usize; 2] = if max_off >= 2 {
                        [0, max_off]
                    } else {
                        [0, usize::MAX]
                    };
                    for &off in &offs {
                        if off == usize::MAX {
                            continue;
                        }
                        if let Some((keys, _)) = short_keys_10(&x[off..off + WIN_LEN_SHORT]) {
                            for key in keys {
                                local.push(AnchorEntry {
                                    key,
                                    col_idx: col_idx as u32,
                                    col_off: off as u16,
                                });
                            }
                        }
                    }
                }
                local
            })
            .collect();

        let total_entries: usize = entries_per_chunk.iter().map(|v| v.len()).sum();
        let mut entries = Vec::with_capacity(total_entries);
        for v in entries_per_chunk {
            entries.extend(v);
        }
        entries.par_sort_unstable_by_key(|e| e.key);

        let mut bloom = vec![0u64; 1usize << (BLOOM_BITS_LOG2 - 6)];
        for e in &entries {
            let b1 = (hash1(e.key) & BLOOM_MASK) as usize;
            let b2 = (hash2(e.key) & BLOOM_MASK) as usize;
            bloom[b1 >> 6] |= 1u64 << (b1 & 63);
            bloom[b2 >> 6] |= 1u64 << (b2 & 63);
        }
        eprintln!(
            "[short-index] built {} anchor keys from 10..13-len cols in {:.2}s (bloom=128MB, entries={:.1}MB)",
            entries.len(),
            t0.elapsed().as_secs_f64(),
            (entries.len() * std::mem::size_of::<AnchorEntry>()) as f64 / 1e6
        );
        Self { bloom, entries }
    }

    #[inline(always)]
    fn maybe_contains(&self, key: u64) -> bool {
        let b1 = (hash1(key) & BLOOM_MASK) as usize;
        if (unsafe { *self.bloom.get_unchecked(b1 >> 6) } & (1u64 << (b1 & 63))) == 0 {
            return false;
        }
        let b2 = (hash2(key) & BLOOM_MASK) as usize;
        (unsafe { *self.bloom.get_unchecked(b2 >> 6) } & (1u64 << (b2 & 63))) != 0
    }

    fn lookup(&self, key: u64) -> &[AnchorEntry] {
        let start = self.entries.partition_point(|e| e.key < key);
        if start >= self.entries.len() || self.entries[start].key != key {
            return &[];
        }
        let mut end = start + 1;
        while end < self.entries.len() && self.entries[end].key == key {
            end += 1;
        }
        &self.entries[start..end]
    }
}

// ============================================================================
// Exact f64 Verifier (OLS + Rounding-Interval Intersection + Bit-Score)
// ============================================================================

#[derive(Debug, Clone, Serialize)]
pub struct VerifiedHit {
    pub col_idx: u32,
    pub created_ts_sec: i64,
    pub year: i32,
    pub generator: &'static str,
    pub seed: u64,
    pub stream_offset: usize,
    pub col_start: usize,
    pub n: usize,
    pub matched: usize,
    pub loc: f64,
    pub scale: f64,
    pub r: f64,
    pub max_resid: f64,
    pub q: f64,
    pub bits_raw: f64,
    pub outlier_offsets: Vec<usize>,
    pub transform: &'static str,
}

fn estimate_precision(x: &[f64]) -> f64 {
    let max_abs = x.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
    let floor = 1e-13 * max_abs;
    let thresh = (0.95 * x.len() as f64).ceil() as usize;
    let mut pow10 = 1.0f64;
    for _d in 0..=9 {
        let close = x
            .iter()
            .filter(|&&v| ((v * pow10).round() / pow10 - v).abs() <= floor)
            .count();
        if close >= thresh {
            return (1.0 / pow10).max(floor);
        }
        pow10 *= 10.0;
    }
    floor.max(1e-10)
}

fn robust_sigma(x: &[f64]) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let med = s[s.len() / 2];
    let mut dev: Vec<f64> = s.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(|a, b| a.total_cmp(b));
    1.4826 * dev[dev.len() / 2]
}

fn fit_affine_verified(
    x: &[f64],
    z: &[f64],
    q: f64,
    min_bits: f64,
    min_len: usize,
) -> Option<(usize, f64, f64, f64, f64, f64, Vec<usize>)> {
    let n = x.len();
    if n < min_len || z.len() < n {
        return None;
    }
    let tol = (0.55 * q).max(1e-11 * x.iter().map(|v| v.abs()).fold(1.0f64, f64::max));

    // Robust initial fit via OLS on all points, then 1-step IRLS trim of up to max_outliers
    let max_outliers = if n >= 40 {
        (n / 25).max(2)
    } else if n >= 16 {
        1
    } else {
        0
    };

    let ols = |mask: &[bool]| -> Option<(f64, f64)> {
        let mut cnt = 0.0;
        let (mut sz, mut sx) = (0.0, 0.0);
        for i in 0..n {
            if mask[i] {
                cnt += 1.0;
                sz += z[i];
                sx += x[i];
            }
        }
        if cnt < 4.0 {
            return None;
        }
        let mz = sz / cnt;
        let mx = sx / cnt;
        let (mut sxx, mut sxy) = (0.0, 0.0);
        for i in 0..n {
            if mask[i] {
                let dz = z[i] - mz;
                sxx += dz * dz;
                sxy += dz * (x[i] - mx);
            }
        }
        if sxx <= 1e-24 {
            return None;
        }
        let b = sxy / sxx;
        let a = mx - b * mz;
        if !a.is_finite() || !b.is_finite() || b == 0.0 {
            return None;
        }
        Some((a, b))
    };

    let mut mask = vec![true; n];
    let (mut a, mut b) = ols(&mask)?;

    // If full OLS has residuals > tol, try dropping largest-residual points (catches single-cell edits like #11872's +10!)
    let mut bad_cnt = (0..n).filter(|&i| (x[i] - (a + b * z[i])).abs() > tol).count();
    if bad_cnt > 0 && max_outliers > 0 {
        // Also try seeding OLS from the 14-point matched core window or median pairwise slope
        let mut order: Vec<usize> = (0..n).collect();
        for _iter in 0..2 {
            order.sort_by(|&i, &j| {
                (x[j] - (a + b * z[j]))
                    .abs()
                    .total_cmp(&(x[i] - (a + b * z[i])).abs())
            });
            mask.fill(true);
            for &idx in order.iter().take(max_outliers) {
                if (x[idx] - (a + b * z[idx])).abs() > tol {
                    mask[idx] = false;
                }
            }
            if let Some((na, nb)) = ols(&mask) {
                a = na;
                b = nb;
            }
        }
        bad_cnt = (0..n).filter(|&i| (x[i] - (a + b * z[i])).abs() > tol).count();
    }

    // If still slightly outside tol due to coarse rounding (e.g. 2dp), refine with exact interval intersection on inliers
    if bad_cnt > 0 && bad_cnt <= max_outliers + 4 && n <= 256 {
        let inliers: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
        if inliers.len() >= min_len {
            let mut lo = f64::NEG_INFINITY;
            let mut hi = f64::INFINITY;
            for ii in 0..inliers.len() {
                let i = inliers[ii];
                for jj in (ii + 1)..inliers.len() {
                    let j = inliers[jj];
                    let dz = z[i] - z[j];
                    if dz.abs() < 1e-12 {
                        continue;
                    }
                    let slope = (x[i] - x[j]) / dz;
                    let eps = (2.0 * tol) / dz.abs();
                    lo = lo.max(slope - eps);
                    hi = hi.min(slope + eps);
                }
            }
            if lo <= hi && lo.is_finite() && hi.is_finite() {
                let nb = 0.5 * (lo + hi);
                let mut rmin = f64::INFINITY;
                let mut rmax = f64::NEG_INFINITY;
                for &i in &inliers {
                    let rv = x[i] - nb * z[i];
                    rmin = rmin.min(rv);
                    rmax = rmax.max(rv);
                }
                if rmax - rmin <= 2.02 * tol {
                    b = nb;
                    a = 0.5 * (rmin + rmax);
                }
            }
        }
    }

    let mut outliers = Vec::new();
    let mut max_inlier_resid = 0.0f64;
    let mut inlier_x = Vec::with_capacity(n);
    let mut inlier_z = Vec::with_capacity(n);
    for i in 0..n {
        let res = (x[i] - (a + b * z[i])).abs();
        if res <= tol {
            max_inlier_resid = max_inlier_resid.max(res);
            inlier_x.push(x[i]);
            inlier_z.push(z[i]);
        } else {
            outliers.push(i);
        }
    }
    let matched = inlier_x.len();
    if matched < min_len || outliers.len() > max_outliers {
        return None;
    }

    // Pearson r on inliers
    let mx = inlier_x.iter().sum::<f64>() / matched as f64;
    let mz = inlier_z.iter().sum::<f64>() / matched as f64;
    let (mut vx, mut vz, mut cov) = (0.0, 0.0, 0.0);
    for i in 0..matched {
        let dx = inlier_x[i] - mx;
        let dz = inlier_z[i] - mz;
        vx += dx * dx;
        vz += dz * dz;
        cov += dx * dz;
    }
    if vx <= 1e-24 || vz <= 1e-24 {
        return None;
    }
    let r = cov / (vx * vz).sqrt();
    if r.abs() < 0.9985 {
        return None;
    }

    let xmin = inlier_x.iter().copied().fold(f64::INFINITY, f64::min);
    let xmax = inlier_x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let width = (robust_sigma(&inlier_x) * (2.0 * PI).sqrt() / 1.1).min(xmax - xmin);
    if width <= 0.0 {
        return None;
    }
    let bits_raw = (matched.saturating_sub(2) as f64) * (width / q).max(1.0).log2();
    if bits_raw < min_bits {
        return None;
    }
    Some((matched, a, b, r, max_inlier_resid, bits_raw, outliers))
}

fn verify_candidate(
    corpus: &Corpus,
    col_idx: u32,
    col_off: u16,
    kind: Generator,
    seed: u64,
    stream_pos: usize,
    stream: &[f64],
    min_bits: f64,
    win_len: usize,
) -> Option<VerifiedHit> {
    let x_full = corpus.col_slice(col_idx as usize);
    let col_off = col_off as usize;
    let (col_start, stream_start) = if stream_pos >= col_off {
        (0usize, stream_pos - col_off)
    } else {
        (col_off - stream_pos, 0usize)
    };
    let avail_col = x_full.len() - col_start;
    let avail_stream = stream.len().saturating_sub(stream_start);
    let cmp_len = avail_col.min(avail_stream);
    if cmp_len < win_len {
        return None;
    }

    // If the column extends past our buffered stream window, regenerate exact tail for this hit
    let owned_z;
    let z_slice = if avail_col > avail_stream && avail_col <= 4096 {
        owned_z = generate_stream(kind, seed, stream_start + avail_col);
        &owned_z[stream_start..stream_start + avail_col]
    } else {
        &stream[stream_start..stream_start + cmp_len]
    };
    let x_slice = &x_full[col_start..col_start + z_slice.len()];

    // Fast reject: check correlation on the anchor window first
    let rel_off = col_off - col_start;
    if rel_off + win_len <= x_slice.len() {
        let xa = &x_slice[rel_off..rel_off + win_len];
        let za = &z_slice[rel_off..rel_off + win_len];
        let mx = xa.iter().sum::<f64>() / win_len as f64;
        let mz = za.iter().sum::<f64>() / win_len as f64;
        let (mut vx, mut vz, mut cov) = (0.0, 0.0, 0.0);
        for i in 0..win_len {
            let dx = xa[i] - mx;
            let dz = za[i] - mz;
            vx += dx * dx;
            vz += dz * dz;
            cov += dx * dz;
        }
        let r_anchor = if vx > 0.0 && vz > 0.0 {
            (cov / (vx * vz).sqrt()).abs()
        } else {
            0.0
        };
        if r_anchor < 0.90 {
            let all_pos = xa.iter().all(|&v| v > 0.0);
            if !all_pos {
                return None;
            }
            let lx: Vec<f64> = xa.iter().map(|v| v.ln()).collect();
            let mlx = lx.iter().sum::<f64>() / win_len as f64;
            let (mut vlx, mut covl) = (0.0, 0.0);
            for i in 0..win_len {
                let dx = lx[i] - mlx;
                let dz = za[i] - mz;
                vlx += dx * dx;
                covl += dx * dz;
            }
            let rl = if vlx > 0.0 && vz > 0.0 {
                (covl / (vlx * vz).sqrt()).abs()
            } else {
                0.0
            };
            if rl < 0.96 {
                return None;
            }
        }
    }

    let q = estimate_precision(x_slice);
    let meta = corpus.metas[col_idx as usize];

    if let Some((matched, loc, scale, r, max_resid, bits_raw, outliers)) =
        fit_affine_verified(x_slice, z_slice, q, min_bits, win_len)
    {
        return Some(VerifiedHit {
            col_idx,
            created_ts_sec: meta.created_ts_sec,
            year: meta.year,
            generator: kind.name(),
            seed,
            stream_offset: stream_start,
            col_start,
            n: x_slice.len(),
            matched,
            loc,
            scale,
            r,
            max_resid,
            q,
            bits_raw,
            outlier_offsets: outliers,
            transform: "identity",
        });
    }

    // Check log-normal (`exp(a + b*z)`) when all values positive
    if x_slice.iter().all(|&v| v > 0.0) {
        let lx: Vec<f64> = x_slice.iter().map(|v| v.ln()).collect();
        let min_x = x_slice.iter().copied().fold(f64::INFINITY, f64::min);
        let q_log = (q / min_x.max(1e-12)).max(1e-12);
        if let Some((matched, loc, scale, r, max_resid, bits_raw, outliers)) =
            fit_affine_verified(&lx, z_slice, q_log, min_bits + 10.0, win_len)
        {
            return Some(VerifiedHit {
                col_idx,
                created_ts_sec: meta.created_ts_sec,
                year: meta.year,
                generator: kind.name(),
                seed,
                stream_offset: stream_start,
                col_start,
                n: x_slice.len(),
                matched,
                loc,
                scale,
                r,
                max_resid,
                q: q_log,
                bits_raw,
                outlier_offsets: outliers,
                transform: "log",
            });
        }
    }
    None
}

// ============================================================================
// Fast Incremental Sliding-Window Stream Scanner
// ============================================================================

fn scan_stream(
    corpus: &Corpus,
    index: &OrdinalIndex,
    kind: Generator,
    seed: u64,
    depth: usize,
    min_bits: f64,
    ts_filter_window: Option<i64>,
    bloom_hits: &AtomicU64,
    out_hits: &mut Vec<VerifiedHit>,
) {
    if depth < WIN_LEN {
        return;
    }
    let mut st = StreamState::new(kind, seed);
    let mut stream = Vec::with_capacity(depth);
    for _ in 0..depth {
        stream.push(st.next_f64());
    }

    // Ring buffer of last 14 values and their exact ranks
    let mut win = [0.0f64; WIN_LEN];
    let mut rk = [0u8; WIN_LEN];
    let mut ties = false;
    for i in 0..WIN_LEN {
        win[i] = stream[i];
    }
    for i in 0..WIN_LEN {
        let mut r = 0u8;
        for j in 0..WIN_LEN {
            if i != j {
                if win[i] == win[j] {
                    ties = true;
                }
                r += (win[j] < win[i]) as u8;
            }
        }
        rk[i] = r;
    }

    let mut seen_cols: HashSet<u32> = HashSet::new();
    let check_pos = |pos: usize, key: u64, seen_cols: &mut HashSet<u32>, out_hits: &mut Vec<VerifiedHit>| {
        if !index.maybe_contains(key) {
            return;
        }
        bloom_hits.fetch_add(1, Ordering::Relaxed);
        for entry in index.lookup(key) {
            if let Some(w_sec) = ts_filter_window {
                let ts = corpus.metas[entry.col_idx as usize].created_ts_sec;
                if ts <= 0 || (ts - seed as i64).abs() > w_sec {
                    continue;
                }
            }
            if seen_cols.contains(&entry.col_idx) {
                continue;
            }
            if let Some(hit) = verify_candidate(
                corpus,
                entry.col_idx,
                entry.col_off,
                kind,
                seed,
                pos,
                &stream,
                min_bits,
                WIN_LEN,
            ) {
                seen_cols.insert(entry.col_idx);
                out_hits.push(hit);
            }
        }
    };

    if !ties {
        let mut key: u64 = 0;
        for i in 0..WIN_LEN {
            key |= (rk[i] as u64) << (i * 4);
        }
        if (key & 0xf) >= 7 {
            key = CANON_FLIP_MASK - key;
        }
        check_pos(0, key, &mut seen_cols, out_hits);
    }

    let mut slot: usize = 0;
    for t in WIN_LEN..depth {
        let z_new = stream[t];
        let r_old = rk[slot];
        let mut r_new: u8 = 0;
        let mut has_tie = false;
        for k in 0..WIN_LEN {
            if k != slot {
                let mut r = rk[k];
                if r > r_old {
                    r -= 1;
                }
                let wk = win[k];
                if wk == z_new {
                    has_tie = true;
                }
                let lt = (wk < z_new) as u8;
                r_new += lt;
                r += 1 - lt;
                rk[k] = r;
            }
        }
        win[slot] = z_new;
        rk[slot] = r_new;
        slot += 1;
        if slot == WIN_LEN {
            slot = 0;
        }

        if has_tie {
            // Rare (only for low-bit LCG like MSVCRT 15-bit rand): recompute cleanly on next window
            ties = true;
            continue;
        }
        if ties {
            // Recompute ranks cleanly if previous window had a tie
            ties = false;
            for i in 0..WIN_LEN {
                let mut r = 0u8;
                for j in 0..WIN_LEN {
                    if i != j {
                        if win[i] == win[j] {
                            ties = true;
                        }
                        r += (win[j] < win[i]) as u8;
                    }
                }
                rk[i] = r;
            }
            if ties {
                continue;
            }
        }

        // Pack ranks in chronological order starting at `slot`
        let mut key: u64 = 0;
        for i in 0..WIN_LEN {
            let idx = if slot + i < WIN_LEN {
                slot + i
            } else {
                slot + i - WIN_LEN
            };
            key |= (rk[idx] as u64) << (i * 4);
        }
        if (key & 0xf) >= 7 {
            key = CANON_FLIP_MASK - key;
        }
        check_pos(t + 1 - WIN_LEN, key, &mut seen_cols, out_hits);
    }
}

fn scan_stream_short(
    corpus: &Corpus,
    index: &ShortOrdinalIndex,
    kind: Generator,
    seed: u64,
    depth: usize,
    min_bits: f64,
    bloom_hits: &AtomicU64,
    out_hits: &mut Vec<VerifiedHit>,
) {
    if depth < WIN_LEN_SHORT {
        return;
    }
    let mut st = StreamState::new(kind, seed);
    let mut stream = Vec::with_capacity(depth);
    for _ in 0..depth {
        stream.push(st.next_f64());
    }

    let mut win = [0.0f64; WIN_LEN_SHORT];
    let mut rk = [0u8; WIN_LEN_SHORT];
    let mut ties = false;
    for i in 0..WIN_LEN_SHORT {
        win[i] = stream[i];
    }
    for i in 0..WIN_LEN_SHORT {
        let mut r = 0u8;
        for j in 0..WIN_LEN_SHORT {
            if i != j {
                if win[i] == win[j] {
                    ties = true;
                }
                r += (win[j] < win[i]) as u8;
            }
        }
        rk[i] = r;
    }

    let mut seen_cols: HashSet<u32> = HashSet::new();
    let probe = |pos: usize,
                 slot: usize,
                 win: &[f64; WIN_LEN_SHORT],
                 rk: &[u8; WIN_LEN_SHORT],
                 seen_cols: &mut HashSet<u32>,
                 out_hits: &mut Vec<VerifiedHit>| {
        let mut ord: u64 = 0;
        let mut by_rank = [0.0f64; WIN_LEN_SHORT];
        for i in 0..WIN_LEN_SHORT {
            let idx = if slot + i < WIN_LEN_SHORT {
                slot + i
            } else {
                slot + i - WIN_LEN_SHORT
            };
            let r = rk[idx];
            ord |= (r as u64) << (i * 4);
            by_rank[r as usize] = win[idx];
        }
        let span = by_rank[WIN_LEN_SHORT - 1] - by_rank[0];
        if !(span > 0.0 && span.is_finite()) {
            return;
        }
        let flipped = (ord & 0xf) >= 5;
        if flipped {
            ord = CANON_FLIP_MASK_SHORT - ord;
        }
        let (t2, t5, t7) = if !flipped {
            (
                (by_rank[2] - by_rank[0]) / span,
                (by_rank[5] - by_rank[0]) / span,
                (by_rank[7] - by_rank[0]) / span,
            )
        } else {
            (
                (by_rank[9] - by_rank[7]) / span,
                (by_rank[9] - by_rank[4]) / span,
                (by_rank[9] - by_rank[2]) / span,
            )
        };
        let b2 = (t2 * 16.0).floor().clamp(0.0, 15.0) as u64;
        let b5 = (t5 * 16.0).floor().clamp(0.0, 15.0) as u64;
        let b7 = (t7 * 16.0).floor().clamp(0.0, 15.0) as u64;
        let key = ord | (b2 << 40) | (b5 << 44) | (b7 << 48);

        if !index.maybe_contains(key) {
            return;
        }
        bloom_hits.fetch_add(1, Ordering::Relaxed);
        for entry in index.lookup(key) {
            if seen_cols.contains(&entry.col_idx) {
                continue;
            }
            if let Some(hit) = verify_candidate(
                corpus,
                entry.col_idx,
                entry.col_off,
                kind,
                seed,
                pos,
                &stream,
                min_bits,
                WIN_LEN_SHORT,
            ) {
                seen_cols.insert(entry.col_idx);
                out_hits.push(hit);
            }
        }
    };

    if !ties {
        probe(0, 0, &win, &rk, &mut seen_cols, out_hits);
    }

    let mut slot: usize = 0;
    for t in WIN_LEN_SHORT..depth {
        let z_new = stream[t];
        let r_old = rk[slot];
        let mut r_new: u8 = 0;
        let mut has_tie = false;
        for k in 0..WIN_LEN_SHORT {
            if k != slot {
                let mut r = rk[k];
                if r > r_old {
                    r -= 1;
                }
                let wk = win[k];
                if wk == z_new {
                    has_tie = true;
                }
                let lt = (wk < z_new) as u8;
                r_new += lt;
                r += 1 - lt;
                rk[k] = r;
            }
        }
        win[slot] = z_new;
        rk[slot] = r_new;
        slot += 1;
        if slot == WIN_LEN_SHORT {
            slot = 0;
        }

        if has_tie {
            ties = true;
            continue;
        }
        if ties {
            ties = false;
            for i in 0..WIN_LEN_SHORT {
                let mut r = 0u8;
                for j in 0..WIN_LEN_SHORT {
                    if i != j {
                        if win[i] == win[j] {
                            ties = true;
                        }
                        r += (win[j] < win[i]) as u8;
                    }
                }
                rk[i] = r;
            }
            if ties {
                continue;
            }
        }

        probe(t + 1 - WIN_LEN_SHORT, slot, &win, &rk, &mut seen_cols, out_hits);
    }
}

// ============================================================================
// Seed List Builders & Public Runner
// ============================================================================

fn build_common_seeds() -> Vec<u64> {
    let mut s = HashSet::new();
    for x in 0..=256u64 {
        s.insert(x);
    }
    for x in [
        300, 314, 400, 420, 500, 666, 777, 888, 999, 1000, 1024, 1111, 1234, 1337, 1984, 2000,
        2048, 2222, 2718, 3000, 3141, 3333, 4096, 4242, 4444, 5000, 5489, 5555, 6666, 7777, 8080,
        8888, 9999, 10000, 11111, 12345, 20000, 31415, 42069, 42424, 50000, 65535, 65536, 99999,
        100000, 111111, 123456, 200000, 271828, 314159, 500000, 999999, 1000000, 1234567, 2000000,
        3141592, 12345678, 31415926, 98765432, 123456789, 987654321, 0xDEAD_BEEF,
    ] {
        s.insert(x);
    }
    for y in 1980..=2030u64 {
        s.insert(y);
    }
    let mut v: Vec<u64> = s.into_iter().collect();
    v.sort_unstable();
    v
}

fn build_wide_seeds(max_int: u64) -> Vec<u64> {
    let mut s: HashSet<u64> = build_common_seeds().into_iter().collect();
    for x in 0..=max_int {
        s.insert(x);
    }
    // Calendar dates YYYYMMDD, DDMMYYYY, MMDDYYYY, YYMMDD (2000-2026)
    for y in 2000..=2026u64 {
        let yy = y % 100;
        for m in 1..=12u64 {
            s.insert(y * 100 + m);
            for d in 1..=31u64 {
                s.insert(y * 10000 + m * 100 + d);
                s.insert(d * 1000000 + m * 10000 + y);
                s.insert(m * 1000000 + d * 10000 + y);
                s.insert(yy * 10000 + m * 100 + d);
            }
        }
    }
    let mut v: Vec<u64> = s.into_iter().collect();
    v.sort_unstable();
    v
}

pub fn run_sweep(
    corpus_bin: &Path,
    mode: &str,
    out_jsonl: &Path,
    depth_override: Option<usize>,
    max_seed_override: Option<u64>,
    ts_window_sec: i64,
    min_bits: f64,
    generators_filter: Option<&[String]>,
) -> Result<()> {
    let t0 = Instant::now();
    let corpus = Corpus::load(corpus_bin)?;
    eprintln!(
        "[sweep] loaded corpus: {} cols, {} floats ({:.2}s)",
        corpus.metas.len(),
        corpus.vals.len(),
        t0.elapsed().as_secs_f64()
    );
    let gens: Vec<Generator> = if let Some(list) = generators_filter {
        let mut g = Vec::new();
        for name in list {
            g.push(
                Generator::from_name(name)
                    .with_context(|| format!("unknown generator: {}", name))?,
            );
        }
        g
    } else if mode == "timestamp" {
        Generator::timestamp_generators().to_vec()
    } else {
        Generator::all_scientific().to_vec()
    };

    let mut tasks: Vec<(Generator, u64, usize, Option<i64>)> = Vec::new();
    match mode {
        "ultra-deep" => {
            let depth = depth_override.unwrap_or(2_000_000);
            let top_seeds = [0u64, 1, 2, 3, 7, 10, 42, 100, 123, 1234, 5489, 12345, 2000000, 123456789];
            for &g in &gens {
                for &seed in &top_seeds {
                    tasks.push((g, seed, depth, None));
                }
            }
        }
        "deep" | "short-deep" => {
            let depth = depth_override.unwrap_or(200_000);
            let seeds = build_common_seeds();
            for &g in &gens {
                for &seed in &seeds {
                    tasks.push((g, seed, depth, None));
                }
            }
        }
        "wide" => {
            let depth = depth_override.unwrap_or(1_000);
            let max_s = max_seed_override.unwrap_or(100_000);
            let seeds = build_wide_seeds(max_s);
            for &g in &gens {
                for &seed in &seeds {
                    tasks.push((g, seed, depth, None));
                }
            }
        }
        "timestamp" => {
            let depth = depth_override.unwrap_or(128);
            // Collect unique Unix timestamps near workbook creation times (2005-01-01 .. 2027-01-01)
            let mut raw_ts: Vec<i64> = corpus
                .metas
                .iter()
                .map(|m| m.created_ts_sec)
                .filter(|&ts| (1_104_537_600..=1_798_761_600).contains(&ts))
                .collect();
            raw_ts.sort_unstable();
            raw_ts.dedup();
            // Expand each unique workbook timestamp by [-ts_window_sec, +15s] merged into intervals
            let mut unique_seeds: Vec<u64> = Vec::new();
            let mut cur_lo: i64 = 0;
            let mut cur_hi: i64 = -1;
            for ts in raw_ts {
                let lo = ts - ts_window_sec;
                let hi = ts + 15;
                if lo <= cur_hi + 1 {
                    cur_hi = cur_hi.max(hi);
                } else {
                    if cur_hi >= cur_lo {
                        for s in cur_lo..=cur_hi {
                            unique_seeds.push(s as u64);
                        }
                    }
                    cur_lo = lo;
                    cur_hi = hi;
                }
            }
            if cur_hi >= cur_lo {
                for s in cur_lo..=cur_hi {
                    unique_seeds.push(s as u64);
                }
            }
            eprintln!(
                "[timestamp] expanded workbook created_ts_sec (+/-{}s) into {} unique Unix-second seeds",
                ts_window_sec,
                unique_seeds.len()
            );
            for &g in &gens {
                for &seed in &unique_seeds {
                    tasks.push((g, seed, depth, Some(ts_window_sec + 60)));
                }
            }
        }
        other => anyhow::bail!("unknown mode '{}'; expected ultra-deep|deep|short-deep|wide|timestamp", other),
    }

    let total_draws: u64 = tasks.iter().map(|t| t.2 as u64).sum();
    eprintln!(
        "[sweep] mode={} gens={} tasks={} total_draws={:.2}M min_bits={:.1}",
        mode,
        gens.len(),
        tasks.len(),
        total_draws as f64 / 1e6,
        min_bits
    );

    let bloom_hits = AtomicU64::new(0);
    let done_tasks = AtomicU64::new(0);
    let total_tasks = tasks.len() as u64;

    let (all_hits, t_scan) = if mode == "short-deep" {
        let short_index = ShortOrdinalIndex::build(&corpus);
        let t_scan = Instant::now();
        let hits: Vec<VerifiedHit> = tasks
            .par_iter()
            .chunks(64)
            .flat_map(|chunk| {
                let mut local = Vec::new();
                for &&(kind, seed, depth, _) in &chunk {
                    scan_stream_short(
                        &corpus,
                        &short_index,
                        kind,
                        seed,
                        depth,
                        min_bits,
                        &bloom_hits,
                        &mut local,
                    );
                }
                let d = done_tasks.fetch_add(chunk.len() as u64, Ordering::Relaxed) + chunk.len() as u64;
                if d == total_tasks || (total_tasks >= 2000 && d % 10000 < chunk.len() as u64) {
                    let elapsed = t_scan.elapsed().as_secs_f64();
                    eprintln!(
                        "[sweep] progress {}/{} tasks ({:.1}%) in {:.1}s",
                        d,
                        total_tasks,
                        100.0 * d as f64 / total_tasks.max(1) as f64,
                        elapsed
                    );
                }
                local
            })
            .collect();
        (hits, t_scan)
    } else {
        let index = OrdinalIndex::build(&corpus);
        let t_scan = Instant::now();
        let hits: Vec<VerifiedHit> = tasks
            .par_iter()
            .chunks(64)
            .flat_map(|chunk| {
                let mut local = Vec::new();
                for &&(kind, seed, depth, ts_win) in &chunk {
                    scan_stream(
                        &corpus,
                        &index,
                        kind,
                        seed,
                        depth,
                        min_bits,
                        ts_win,
                        &bloom_hits,
                        &mut local,
                    );
                }
                let d = done_tasks.fetch_add(chunk.len() as u64, Ordering::Relaxed) + chunk.len() as u64;
                if d == total_tasks || (total_tasks >= 2000 && d % 10000 < chunk.len() as u64) {
                    let elapsed = t_scan.elapsed().as_secs_f64();
                    eprintln!(
                        "[sweep] progress {}/{} tasks ({:.1}%) in {:.1}s",
                        d,
                        total_tasks,
                        100.0 * d as f64 / total_tasks.max(1) as f64,
                        elapsed
                    );
                }
                local
            })
            .collect();
        (hits, t_scan)
    };

    // Deduplicate best hit per col_idx
    let mut best_by_col: HashMap<u32, VerifiedHit> = HashMap::new();
    for h in all_hits {
        best_by_col
            .entry(h.col_idx)
            .and_modify(|cur| {
                if h.bits_raw > cur.bits_raw {
                    *cur = h.clone();
                }
            })
            .or_insert(h);
    }
    let mut deduped: Vec<VerifiedHit> = best_by_col.into_values().collect();
    deduped.sort_by(|a, b| b.bits_raw.total_cmp(&a.bits_raw));

    let scan_sec = t_scan.elapsed().as_secs_f64();
    eprintln!(
        "[sweep] DONE mode={}: {} verified col hits ({} bloom probes) in {:.2}s ({:.1}M draws/s)",
        mode,
        deduped.len(),
        bloom_hits.load(Ordering::Relaxed),
        scan_sec,
        (total_draws as f64 / 1e6) / scan_sec.max(1e-6)
    );

    if let Some(parent) = out_jsonl.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(out_jsonl)?);
    for h in &deduped {
        writeln!(w, "{}", serde_json::to_string(h)?)?;
    }
    w.flush()?;
    Ok(())
}
