//! The kernel set the compressor and decoder dispatch on, picked once per
//! process from fearless_simd's detected [`Level`].

use std::sync::OnceLock;

use fearless_simd::Level;
#[cfg(target_arch = "aarch64")]
use fearless_simd::Neon;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Sse4_2};

/// Stands where a SIMD kernel set takes its witness, for the scalar kernels.
/// fearless_simd exports its own `Fallback` only on targets without a SIMD
/// baseline.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fallback;

/// One variant per kernel set this crate has, each holding the fearless_simd
/// witness that proves the CPU runs it. A level fearless_simd has beyond
/// these (AVX-512, SSE2) maps to the best set it includes, so it never falls
/// through to the scalar code by not being named.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SimdLevel {
    Fallback,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse4_2(Sse4_2),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2(Avx2),
    #[cfg(target_arch = "aarch64")]
    Neon(Neon),
}

impl SimdLevel {
    /// The best kernel set `level` includes.
    pub(crate) fn of(level: Level) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(w) = level.as_avx2() {
            return Self::Avx2(w);
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(w) = level.as_sse4_2() {
            return Self::Sse4_2(w);
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(w) = level.as_neon() {
            return Self::Neon(w);
        }
        let _ = level;
        Self::Fallback
    }

    /// Every kernel set this machine runs, best first, the fallback last:
    /// for tests that check each set against the others.
    #[cfg(test)]
    pub(crate) fn all() -> Vec<Self> {
        let top = Level::new();
        let mut out = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            out.extend(top.as_avx2().map(Self::Avx2));
            out.extend(top.as_sse4_2().map(Self::Sse4_2));
        }
        #[cfg(target_arch = "aarch64")]
        out.extend(top.as_neon().map(Self::Neon));
        let _ = top;
        out.push(Self::Fallback);
        out
    }
}

/// This machine's kernel set, detected once.
pub(crate) fn simd_level() -> SimdLevel {
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| SimdLevel::of(Level::new()))
}
