//! BLAKE3 hashing, keyed hashing, key derivation and extendable output in pure `std`.
//!
//! The compression backend is selected at runtime: AVX2 or SSE4.1 on x86 and
//! x86_64, NEON on little-endian AArch64, and a portable implementation
//! everywhere else.
//! Port of the blake3 crate (CC0-1.0 OR Apache-2.0, Copyright Jack O'Connor and Samuel Neves).

#![allow(dead_code)]

use std::cmp;
use std::fmt;
use std::io;

/// The number of bytes in a [`Hash`], 32.
pub const OUT_LEN: usize = 32;

/// The number of bytes in a key, 32.
pub const KEY_LEN: usize = 32;

/// The number of bytes in a block, 64.
pub const BLOCK_LEN: usize = 64;

/// The number of bytes in a chunk, 1024.
pub const CHUNK_LEN: usize = 1024;

const MAX_DEPTH: usize = 54;

type CVWords = [u32; 8];
type CVBytes = [u8; 32];

const IV: &CVWords = &[
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

const MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

const CHUNK_START: u8 = 1;
const CHUNK_END: u8 = 2;
const PARENT: u8 = 4;
const ROOT: u8 = 8;
const KEYED_HASH: u8 = 16;
const DERIVE_KEY_CONTEXT: u8 = 32;
const DERIVE_KEY_MATERIAL: u8 = 64;

#[inline(always)]
fn counter_low(counter: u64) -> u32 {
    counter as u32
}

#[inline(always)]
fn counter_high(counter: u64) -> u32 {
    (counter >> 32) as u32
}

#[inline(always)]
fn words_from_le_bytes_32(bytes: &[u8; 32]) -> CVWords {
    let mut words = [0; 8];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    words
}

#[inline(always)]
fn words_from_le_bytes_64(bytes: &[u8; 64]) -> [u32; 16] {
    let mut words = [0; 16];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    words
}

#[inline(always)]
fn le_bytes_from_words_32(words: &CVWords) -> CVBytes {
    let mut bytes = [0; 32];
    for (chunk, word) in bytes.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[inline(always)]
fn le_bytes_from_words_64(words: &[u32; 16]) -> [u8; 64] {
    let mut bytes = [0; 64];
    for (chunk, word) in bytes.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[derive(Clone, Copy)]
enum IncrementCounter {
    Yes,
    No,
}

impl IncrementCounter {
    #[inline(always)]
    fn yes(self) -> bool {
        matches!(self, IncrementCounter::Yes)
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const MAX_SIMD_DEGREE: usize = 8;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
const MAX_SIMD_DEGREE: usize = 4;

#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    )
)))]
const MAX_SIMD_DEGREE: usize = 1;

const MAX_SIMD_DEGREE_OR_2: usize = if MAX_SIMD_DEGREE > 2 {
    MAX_SIMD_DEGREE
} else {
    2
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Platform {
    Portable,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse41,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    Neon,
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
const FALLBACK_PLATFORM: Platform = Platform::Neon;

#[cfg(not(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
)))]
const FALLBACK_PLATFORM: Platform = Platform::Portable;

impl fmt::Debug for Platform {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Platform::Portable => "Portable",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 => "SSE41",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Avx2 => "AVX2",
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => "NEON",
        })
    }
}

impl Platform {
    #[inline]
    fn detect() -> Self {
        #[cfg(test)]
        {
            if let Some(platform) = test_support::forced() {
                return platform;
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                return Platform::Avx2;
            }
            if is_x86_feature_detected!("sse4.1") {
                return Platform::Sse41;
            }
        }
        FALLBACK_PLATFORM
    }

    fn id(self) -> &'static str {
        match self {
            Platform::Portable => "portable",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 => "sse41",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Avx2 => "avx2",
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => "neon",
        }
    }

    #[inline]
    fn simd_degree(self) -> usize {
        match self {
            Platform::Portable => 1,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 => sse41::DEGREE,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Avx2 => avx2::DEGREE,
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => neon::DEGREE,
        }
    }

    #[inline]
    fn compress_in_place(
        self,
        cv: &mut CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) {
        match self {
            Platform::Portable => portable::compress_in_place(cv, block, block_len, counter, flags),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 | Platform::Avx2 => unsafe {
                sse41::compress_in_place(cv, block, block_len, counter, flags)
            },
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => portable::compress_in_place(cv, block, block_len, counter, flags),
        }
    }

    #[inline]
    fn compress_xof(
        self,
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) -> [u8; 64] {
        match self {
            Platform::Portable => portable::compress_xof(cv, block, block_len, counter, flags),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 | Platform::Avx2 => unsafe {
                sse41::compress_xof(cv, block, block_len, counter, flags)
            },
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => portable::compress_xof(cv, block, block_len, counter, flags),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hash_many<const N: usize>(
        self,
        inputs: &[&[u8; N]],
        key: &CVWords,
        counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut [u8],
    ) {
        match self {
            Platform::Portable => portable::hash_many(
                inputs,
                key,
                counter,
                increment_counter,
                flags,
                flags_start,
                flags_end,
                out,
            ),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 => unsafe {
                sse41::hash_many(
                    inputs,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    out,
                )
            },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Avx2 => unsafe {
                avx2::hash_many(
                    inputs,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    out,
                )
            },
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => unsafe {
                neon::hash_many(
                    inputs,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    out,
                )
            },
        }
    }

    fn xof_many(
        self,
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        mut counter: u64,
        flags: u8,
        out: &mut [u8],
    ) {
        debug_assert_eq!(0, out.len() % BLOCK_LEN, "whole blocks only");
        for out_block in out.chunks_exact_mut(BLOCK_LEN) {
            out_block.copy_from_slice(&self.compress_xof(cv, block, block_len, counter, flags));
            counter += 1;
        }
    }
}

#[allow(unused_macros)]
macro_rules! transposed_round_fn {
    ($vec:ty) => {
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn g(v: &mut [$vec; 16], a: usize, b: usize, c: usize, d: usize, x: $vec, y: $vec) {
            unsafe {
                v[a] = add(add(v[a], x), v[b]);
                v[d] = rot16(xor(v[d], v[a]));
                v[c] = add(v[c], v[d]);
                v[b] = rot12(xor(v[b], v[c]));
                v[a] = add(add(v[a], y), v[b]);
                v[d] = rot8(xor(v[d], v[a]));
                v[c] = add(v[c], v[d]);
                v[b] = rot7(xor(v[b], v[c]));
            }
        }

        #[inline(always)]
        unsafe fn round(v: &mut [$vec; 16], m: &[$vec; 16], r: usize) {
            let s = &MSG_SCHEDULE[r];
            unsafe {
                g(v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
                g(v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
                g(v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
                g(v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
                g(v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
                g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
                g(v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
                g(v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
            }
        }
    };
}

mod portable {
    use super::{
        counter_high, counter_low, le_bytes_from_words_32, le_bytes_from_words_64,
        words_from_le_bytes_64, CVBytes, CVWords, IncrementCounter, BLOCK_LEN, IV, MSG_SCHEDULE,
        OUT_LEN,
    };

    #[inline(always)]
    fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32) {
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(x);
        state[d] = (state[d] ^ state[a]).rotate_right(16);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(12);
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(y);
        state[d] = (state[d] ^ state[a]).rotate_right(8);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(7);
    }

    #[inline(always)]
    fn round(state: &mut [u32; 16], msg: &[u32; 16], round: usize) {
        let schedule = MSG_SCHEDULE[round];
        g(state, 0, 4, 8, 12, msg[schedule[0]], msg[schedule[1]]);
        g(state, 1, 5, 9, 13, msg[schedule[2]], msg[schedule[3]]);
        g(state, 2, 6, 10, 14, msg[schedule[4]], msg[schedule[5]]);
        g(state, 3, 7, 11, 15, msg[schedule[6]], msg[schedule[7]]);
        g(state, 0, 5, 10, 15, msg[schedule[8]], msg[schedule[9]]);
        g(state, 1, 6, 11, 12, msg[schedule[10]], msg[schedule[11]]);
        g(state, 2, 7, 8, 13, msg[schedule[12]], msg[schedule[13]]);
        g(state, 3, 4, 9, 14, msg[schedule[14]], msg[schedule[15]]);
    }

    #[inline(always)]
    fn compress_pre(
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) -> [u32; 16] {
        let block_words = words_from_le_bytes_64(block);
        let mut state = [
            cv[0],
            cv[1],
            cv[2],
            cv[3],
            cv[4],
            cv[5],
            cv[6],
            cv[7],
            IV[0],
            IV[1],
            IV[2],
            IV[3],
            counter_low(counter),
            counter_high(counter),
            block_len as u32,
            flags as u32,
        ];
        round(&mut state, &block_words, 0);
        round(&mut state, &block_words, 1);
        round(&mut state, &block_words, 2);
        round(&mut state, &block_words, 3);
        round(&mut state, &block_words, 4);
        round(&mut state, &block_words, 5);
        round(&mut state, &block_words, 6);
        state
    }

    pub(super) fn compress_in_place(
        cv: &mut CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) {
        let state = compress_pre(cv, block, block_len, counter, flags);
        let (low, high) = state.split_at(8);
        for ((word, l), h) in cv.iter_mut().zip(low).zip(high) {
            *word = l ^ h;
        }
    }

    pub(super) fn compress_xof(
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) -> [u8; 64] {
        let mut state = compress_pre(cv, block, block_len, counter, flags);
        let (low, high) = state.split_at_mut(8);
        for ((l, h), c) in low.iter_mut().zip(high.iter_mut()).zip(cv) {
            *l ^= *h;
            *h ^= c;
        }
        le_bytes_from_words_64(&state)
    }

    pub(super) fn hash1<const N: usize>(
        input: &[u8; N],
        key: &CVWords,
        counter: u64,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut CVBytes,
    ) {
        debug_assert_eq!(N % BLOCK_LEN, 0, "uneven blocks");
        let mut cv = *key;
        let mut block_flags = flags | flags_start;
        let mut slice: &[u8] = input;
        while slice.len() >= BLOCK_LEN {
            if slice.len() == BLOCK_LEN {
                block_flags |= flags_end;
            }
            let block = slice[..BLOCK_LEN].try_into().unwrap();
            compress_in_place(&mut cv, block, BLOCK_LEN as u8, counter, block_flags);
            block_flags = flags;
            slice = &slice[BLOCK_LEN..];
        }
        *out = le_bytes_from_words_32(&cv);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn hash_many<const N: usize>(
        inputs: &[&[u8; N]],
        key: &CVWords,
        mut counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut [u8],
    ) {
        debug_assert!(out.len() >= inputs.len() * OUT_LEN, "out too short");
        for (&input, output) in inputs.iter().zip(out.chunks_exact_mut(OUT_LEN)) {
            let output = output.try_into().unwrap();
            hash1(input, key, counter, flags, flags_start, flags_end, output);
            if increment_counter.yes() {
                counter += 1;
            }
        }
    }
}

#[allow(unused_macros)]
macro_rules! row_rounds_fn {
    ($vec:ty) => {
        const fn mm_shuffle(z: i32, y: i32, x: i32, w: i32) -> i32 {
            (z << 6) | (y << 4) | (x << 2) | w
        }

        const SHUF_0033: i32 = mm_shuffle(0, 0, 3, 3);
        const SHUF_0132: i32 = mm_shuffle(0, 1, 3, 2);
        const SHUF_0321: i32 = mm_shuffle(0, 3, 2, 1);
        const SHUF_1032: i32 = mm_shuffle(1, 0, 3, 2);
        const SHUF_1320: i32 = mm_shuffle(1, 3, 2, 0);
        const SHUF_2020: i32 = mm_shuffle(2, 0, 2, 0);
        const SHUF_2103: i32 = mm_shuffle(2, 1, 0, 3);
        const SHUF_3112: i32 = mm_shuffle(3, 1, 1, 2);
        const SHUF_3131: i32 = mm_shuffle(3, 1, 3, 1);
        const SHUF_3322: i32 = mm_shuffle(3, 3, 2, 2);

        #[inline(always)]
        unsafe fn g1(r: &mut [$vec; 4], m: $vec) {
            unsafe {
                r[0] = add(add(r[0], m), r[1]);
                r[3] = rot16(xor(r[3], r[0]));
                r[2] = add(r[2], r[3]);
                r[1] = rot12(xor(r[1], r[2]));
            }
        }

        #[inline(always)]
        unsafe fn g2(r: &mut [$vec; 4], m: $vec) {
            unsafe {
                r[0] = add(add(r[0], m), r[1]);
                r[3] = rot8(xor(r[3], r[0]));
                r[2] = add(r[2], r[3]);
                r[1] = rot7(xor(r[1], r[2]));
            }
        }

        #[inline(always)]
        unsafe fn diagonalize(r: &mut [$vec; 4]) {
            unsafe {
                r[0] = shuffle_epi32::<SHUF_2103>(r[0]);
                r[3] = shuffle_epi32::<SHUF_1032>(r[3]);
                r[2] = shuffle_epi32::<SHUF_0321>(r[2]);
            }
        }

        #[inline(always)]
        unsafe fn undiagonalize(r: &mut [$vec; 4]) {
            unsafe {
                r[0] = shuffle_epi32::<SHUF_0321>(r[0]);
                r[3] = shuffle_epi32::<SHUF_1032>(r[3]);
                r[2] = shuffle_epi32::<SHUF_2103>(r[2]);
            }
        }

        #[inline(always)]
        unsafe fn first_round(r: &mut [$vec; 4], m: &mut [$vec; 4]) {
            unsafe {
                let t0 = shuffle2::<SHUF_2020>(m[0], m[1]);
                g1(r, t0);
                let t1 = shuffle2::<SHUF_3131>(m[0], m[1]);
                g2(r, t1);
                diagonalize(r);
                let t2 = shuffle_epi32::<SHUF_2103>(shuffle2::<SHUF_2020>(m[2], m[3]));
                g1(r, t2);
                let t3 = shuffle_epi32::<SHUF_2103>(shuffle2::<SHUF_3131>(m[2], m[3]));
                g2(r, t3);
                undiagonalize(r);
                *m = [t0, t1, t2, t3];
            }
        }

        #[inline(always)]
        unsafe fn permuted_round(r: &mut [$vec; 4], m: &mut [$vec; 4]) {
            unsafe {
                let t0 = shuffle_epi32::<SHUF_0321>(shuffle2::<SHUF_3112>(m[0], m[1]));
                g1(r, t0);
                let t1 = blend_epi16::<0xCC>(
                    shuffle_epi32::<SHUF_0033>(m[0]),
                    shuffle2::<SHUF_3322>(m[2], m[3]),
                );
                g2(r, t1);
                diagonalize(r);
                let t2 = shuffle_epi32::<SHUF_1320>(blend_epi16::<0xC0>(
                    unpacklo_epi64(m[3], m[1]),
                    m[2],
                ));
                g1(r, t2);
                let t3 =
                    shuffle_epi32::<SHUF_0132>(unpacklo_epi32(m[2], unpackhi_epi32(m[1], m[3])));
                g2(r, t3);
                undiagonalize(r);
                *m = [t0, t1, t2, t3];
            }
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unused_unsafe)]
mod sse41 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{
        counter_high, counter_low, CVWords, IncrementCounter, BLOCK_LEN, IV, MSG_SCHEDULE, OUT_LEN,
    };

    pub(super) const DEGREE: usize = 4;

    #[inline(always)]
    unsafe fn loadu(src: *const u8) -> __m128i {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn storeu(src: __m128i, dest: *mut u8) {
        unsafe { _mm_storeu_si128(dest as *mut __m128i, src) }
    }

    #[inline(always)]
    unsafe fn add(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_add_epi32(a, b) }
    }

    #[inline(always)]
    unsafe fn xor(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    unsafe fn set1(x: u32) -> __m128i {
        unsafe { _mm_set1_epi32(x as i32) }
    }

    #[inline(always)]
    unsafe fn set4(a: u32, b: u32, c: u32, d: u32) -> __m128i {
        unsafe { _mm_setr_epi32(a as i32, b as i32, c as i32, d as i32) }
    }

    #[repr(C, align(16))]
    struct ByteMask([u8; 16]);

    static ROT16: ByteMask = ByteMask([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13]);
    static ROT8: ByteMask = ByteMask([1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12]);

    #[inline(always)]
    unsafe fn shuffle_bytes(a: __m128i, mask: &ByteMask) -> __m128i {
        // Volatile load of the mask, applied with one byte shuffle.
        unsafe {
            let mask = std::ptr::read_volatile(mask as *const ByteMask as *const __m128i);
            _mm_shuffle_epi8(a, mask)
        }
    }

    #[inline(always)]
    unsafe fn rot16(a: __m128i) -> __m128i {
        unsafe { shuffle_bytes(a, &ROT16) }
    }

    #[inline(always)]
    unsafe fn rot12(a: __m128i) -> __m128i {
        unsafe { _mm_or_si128(_mm_srli_epi32(a, 12), _mm_slli_epi32(a, 32 - 12)) }
    }

    #[inline(always)]
    unsafe fn rot8(a: __m128i) -> __m128i {
        unsafe { shuffle_bytes(a, &ROT8) }
    }

    #[inline(always)]
    unsafe fn rot7(a: __m128i) -> __m128i {
        unsafe { _mm_or_si128(_mm_srli_epi32(a, 7), _mm_slli_epi32(a, 32 - 7)) }
    }

    #[inline(always)]
    unsafe fn shuffle2<const IMM: i32>(a: __m128i, b: __m128i) -> __m128i {
        unsafe {
            _mm_castps_si128(_mm_shuffle_ps::<IMM>(
                _mm_castsi128_ps(a),
                _mm_castsi128_ps(b),
            ))
        }
    }

    #[inline(always)]
    unsafe fn shuffle_epi32<const IMM: i32>(a: __m128i) -> __m128i {
        unsafe { _mm_shuffle_epi32::<IMM>(a) }
    }

    #[inline(always)]
    unsafe fn blend_epi16<const IMM: i32>(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_blend_epi16::<IMM>(a, b) }
    }

    #[inline(always)]
    unsafe fn unpacklo_epi64(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_unpacklo_epi64(a, b) }
    }

    #[inline(always)]
    unsafe fn unpacklo_epi32(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_unpacklo_epi32(a, b) }
    }

    #[inline(always)]
    unsafe fn unpackhi_epi32(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_unpackhi_epi32(a, b) }
    }

    row_rounds_fn!(__m128i);

    #[inline(always)]
    unsafe fn compress_pre(
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) -> [__m128i; 4] {
        unsafe {
            let mut rows = [
                loadu(cv.as_ptr() as *const u8),
                loadu(cv.as_ptr().add(4) as *const u8),
                set4(IV[0], IV[1], IV[2], IV[3]),
                set4(
                    counter_low(counter),
                    counter_high(counter),
                    block_len as u32,
                    flags as u32,
                ),
            ];
            let mut m = [
                loadu(block.as_ptr()),
                loadu(block.as_ptr().add(16)),
                loadu(block.as_ptr().add(32)),
                loadu(block.as_ptr().add(48)),
            ];
            first_round(&mut rows, &mut m);
            permuted_round(&mut rows, &mut m);
            permuted_round(&mut rows, &mut m);
            permuted_round(&mut rows, &mut m);
            permuted_round(&mut rows, &mut m);
            permuted_round(&mut rows, &mut m);
            permuted_round(&mut rows, &mut m);
            rows
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn compress_in_place(
        cv: &mut CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) {
        unsafe {
            let [row0, row1, row2, row3] = compress_pre(cv, block, block_len, counter, flags);
            storeu(xor(row0, row2), cv.as_mut_ptr() as *mut u8);
            storeu(xor(row1, row3), cv.as_mut_ptr().add(4) as *mut u8);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn compress_xof(
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) -> [u8; 64] {
        unsafe {
            let [row0, row1, row2, row3] = compress_pre(cv, block, block_len, counter, flags);
            let mut out = [0; 64];
            storeu(xor(row0, row2), out.as_mut_ptr());
            storeu(xor(row1, row3), out.as_mut_ptr().add(16));
            storeu(
                xor(row2, loadu(cv.as_ptr() as *const u8)),
                out.as_mut_ptr().add(32),
            );
            storeu(
                xor(row3, loadu(cv.as_ptr().add(4) as *const u8)),
                out.as_mut_ptr().add(48),
            );
            out
        }
    }

    transposed_round_fn!(__m128i);

    #[inline(always)]
    unsafe fn transpose_vecs<const L: usize>(vecs: &mut [__m128i; L], base: usize) {
        unsafe {
            let ab_01 = _mm_unpacklo_epi32(vecs[base], vecs[base + 1]);
            let ab_23 = _mm_unpackhi_epi32(vecs[base], vecs[base + 1]);
            let cd_01 = _mm_unpacklo_epi32(vecs[base + 2], vecs[base + 3]);
            let cd_23 = _mm_unpackhi_epi32(vecs[base + 2], vecs[base + 3]);
            vecs[base] = _mm_unpacklo_epi64(ab_01, cd_01);
            vecs[base + 1] = _mm_unpackhi_epi64(ab_01, cd_01);
            vecs[base + 2] = _mm_unpacklo_epi64(ab_23, cd_23);
            vecs[base + 3] = _mm_unpackhi_epi64(ab_23, cd_23);
        }
    }

    #[inline(always)]
    unsafe fn transpose_msg_vecs(
        inputs: &[*const u8; DEGREE],
        block_offset: usize,
    ) -> [__m128i; 16] {
        unsafe {
            let mut vecs = [_mm_setzero_si128(); 16];
            for (i, vec) in vecs.iter_mut().enumerate() {
                *vec = loadu(inputs[i % DEGREE].add(block_offset + (i / DEGREE) * 16));
            }
            for input in inputs {
                _mm_prefetch(
                    input.wrapping_add(block_offset + 256) as *const i8,
                    _MM_HINT_T0,
                );
            }
            transpose_vecs(&mut vecs, 0);
            transpose_vecs(&mut vecs, 4);
            transpose_vecs(&mut vecs, 8);
            transpose_vecs(&mut vecs, 12);
            vecs
        }
    }

    #[inline(always)]
    unsafe fn load_counters(
        counter: u64,
        increment_counter: IncrementCounter,
    ) -> (__m128i, __m128i) {
        let mask = if increment_counter.yes() { !0 } else { 0 };
        unsafe {
            (
                set4(
                    counter_low(counter),
                    counter_low(counter + (mask & 1)),
                    counter_low(counter + (mask & 2)),
                    counter_low(counter + (mask & 3)),
                ),
                set4(
                    counter_high(counter),
                    counter_high(counter + (mask & 1)),
                    counter_high(counter + (mask & 2)),
                    counter_high(counter + (mask & 3)),
                ),
            )
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hash4(
        inputs: &[*const u8; DEGREE],
        blocks: usize,
        key: &CVWords,
        counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut [u8; DEGREE * OUT_LEN],
    ) {
        unsafe {
            let mut h_vecs = [
                set1(key[0]),
                set1(key[1]),
                set1(key[2]),
                set1(key[3]),
                set1(key[4]),
                set1(key[5]),
                set1(key[6]),
                set1(key[7]),
            ];
            let (counter_low_vec, counter_high_vec) = load_counters(counter, increment_counter);
            let mut block_flags = flags | flags_start;

            for block in 0..blocks {
                if block + 1 == blocks {
                    block_flags |= flags_end;
                }
                let block_len_vec = set1(BLOCK_LEN as u32);
                let block_flags_vec = set1(block_flags as u32);
                let msg_vecs = transpose_msg_vecs(inputs, block * BLOCK_LEN);

                let mut v = [
                    h_vecs[0],
                    h_vecs[1],
                    h_vecs[2],
                    h_vecs[3],
                    h_vecs[4],
                    h_vecs[5],
                    h_vecs[6],
                    h_vecs[7],
                    set1(IV[0]),
                    set1(IV[1]),
                    set1(IV[2]),
                    set1(IV[3]),
                    counter_low_vec,
                    counter_high_vec,
                    block_len_vec,
                    block_flags_vec,
                ];
                round(&mut v, &msg_vecs, 0);
                round(&mut v, &msg_vecs, 1);
                round(&mut v, &msg_vecs, 2);
                round(&mut v, &msg_vecs, 3);
                round(&mut v, &msg_vecs, 4);
                round(&mut v, &msg_vecs, 5);
                round(&mut v, &msg_vecs, 6);
                h_vecs[0] = xor(v[0], v[8]);
                h_vecs[1] = xor(v[1], v[9]);
                h_vecs[2] = xor(v[2], v[10]);
                h_vecs[3] = xor(v[3], v[11]);
                h_vecs[4] = xor(v[4], v[12]);
                h_vecs[5] = xor(v[5], v[13]);
                h_vecs[6] = xor(v[6], v[14]);
                h_vecs[7] = xor(v[7], v[15]);

                block_flags = flags;
            }

            transpose_vecs(&mut h_vecs, 0);
            transpose_vecs(&mut h_vecs, 4);
            let out = out.as_mut_ptr();
            storeu(h_vecs[0], out);
            storeu(h_vecs[4], out.add(16));
            storeu(h_vecs[1], out.add(32));
            storeu(h_vecs[5], out.add(48));
            storeu(h_vecs[2], out.add(64));
            storeu(h_vecs[6], out.add(80));
            storeu(h_vecs[3], out.add(96));
            storeu(h_vecs[7], out.add(112));
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hash_rows<const P: usize, const L: usize>(
        inputs: &[&[u8; L]],
        key: &CVWords,
        counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut [u8],
    ) {
        debug_assert_eq!(inputs.len(), P);
        debug_assert_eq!(out.len(), P * OUT_LEN);
        let blocks = L / BLOCK_LEN;
        let step = if increment_counter.yes() { 1 } else { 0 };
        unsafe {
            let iv = set4(IV[0], IV[1], IV[2], IV[3]);
            let key_rows = [
                loadu(key.as_ptr() as *const u8),
                loadu(key.as_ptr().add(4) as *const u8),
            ];
            let mut cvs = [key_rows; P];
            let mut block_flags = flags | flags_start;
            for block in 0..blocks {
                if block + 1 == blocks {
                    block_flags |= flags_end;
                }
                let offset = block * BLOCK_LEN;
                let mut rows = [[iv; 4]; P];
                let mut msgs = [[iv; 4]; P];
                let lanes = rows.iter_mut().zip(&mut msgs).zip(&cvs);
                for (i, ((row, msg), cv)) in lanes.enumerate() {
                    let ptr = inputs[i].as_ptr().add(offset);
                    *msg = [
                        loadu(ptr),
                        loadu(ptr.add(16)),
                        loadu(ptr.add(32)),
                        loadu(ptr.add(48)),
                    ];
                    let c = counter + step * i as u64;
                    *row = [
                        cv[0],
                        cv[1],
                        iv,
                        set4(
                            counter_low(c),
                            counter_high(c),
                            BLOCK_LEN as u32,
                            block_flags as u32,
                        ),
                    ];
                }
                for (row, msg) in rows.iter_mut().zip(&mut msgs) {
                    first_round(row, msg);
                }
                for _ in 0..6 {
                    for (row, msg) in rows.iter_mut().zip(&mut msgs) {
                        permuted_round(row, msg);
                    }
                }
                for (cv, row) in cvs.iter_mut().zip(&rows) {
                    *cv = [xor(row[0], row[2]), xor(row[1], row[3])];
                }
                block_flags = flags;
            }
            for (i, [lo, hi]) in cvs.iter().enumerate() {
                let dest = out.as_mut_ptr().add(i * OUT_LEN);
                storeu(*lo, dest);
                storeu(*hi, dest.add(16));
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn hash_many<const N: usize>(
        mut inputs: &[&[u8; N]],
        key: &CVWords,
        mut counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        mut out: &mut [u8],
    ) {
        debug_assert!(out.len() >= inputs.len() * OUT_LEN, "out too short");
        while inputs.len() >= DEGREE && out.len() >= DEGREE * OUT_LEN {
            let input_ptrs: [*const u8; DEGREE] = std::array::from_fn(|i| inputs[i].as_ptr());
            let blocks = N / BLOCK_LEN;
            let out_block = (&mut out[..DEGREE * OUT_LEN]).try_into().unwrap();
            unsafe {
                hash4(
                    &input_ptrs,
                    blocks,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    out_block,
                );
            }
            if increment_counter.yes() {
                counter += DEGREE as u64;
            }
            inputs = &inputs[DEGREE..];
            out = &mut out[DEGREE * OUT_LEN..];
        }
        match inputs.len() {
            3 => unsafe {
                hash_rows::<3, N>(
                    inputs,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    &mut out[..3 * OUT_LEN],
                )
            },
            2 => unsafe {
                hash_rows::<2, N>(
                    inputs,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    &mut out[..2 * OUT_LEN],
                )
            },
            1 => unsafe {
                hash_rows::<1, N>(
                    inputs,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    &mut out[..OUT_LEN],
                )
            },
            _ => {}
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unused_unsafe)]
mod avx2 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{
        counter_high, counter_low, CVWords, IncrementCounter, BLOCK_LEN, IV, MSG_SCHEDULE, OUT_LEN,
    };

    pub(super) const DEGREE: usize = 8;

    #[inline(always)]
    unsafe fn loadu(src: *const u8) -> __m256i {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn storeu(src: __m256i, dest: *mut u8) {
        unsafe { _mm256_storeu_si256(dest as *mut __m256i, src) }
    }

    #[inline(always)]
    unsafe fn add(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_add_epi32(a, b) }
    }

    #[inline(always)]
    unsafe fn xor(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    unsafe fn set1(x: u32) -> __m256i {
        unsafe { _mm256_set1_epi32(x as i32) }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn set8(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32) -> __m256i {
        unsafe {
            _mm256_setr_epi32(
                a as i32, b as i32, c as i32, d as i32, e as i32, f as i32, g as i32, h as i32,
            )
        }
    }

    #[repr(C, align(32))]
    struct ByteMask([u8; 32]);

    static ROT16: ByteMask = ByteMask([
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    ]);
    static ROT8: ByteMask = ByteMask([
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12, 1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8,
        13, 14, 15, 12,
    ]);

    #[inline(always)]
    unsafe fn shuffle_bytes(x: __m256i, mask: &ByteMask) -> __m256i {
        // Volatile load of the mask, applied with one byte shuffle.
        unsafe {
            let mask = std::ptr::read_volatile(mask as *const ByteMask as *const __m256i);
            _mm256_shuffle_epi8(x, mask)
        }
    }

    #[inline(always)]
    unsafe fn rot16(x: __m256i) -> __m256i {
        unsafe { shuffle_bytes(x, &ROT16) }
    }

    #[inline(always)]
    unsafe fn rot12(x: __m256i) -> __m256i {
        unsafe { _mm256_or_si256(_mm256_srli_epi32(x, 12), _mm256_slli_epi32(x, 32 - 12)) }
    }

    #[inline(always)]
    unsafe fn rot8(x: __m256i) -> __m256i {
        unsafe { shuffle_bytes(x, &ROT8) }
    }

    #[inline(always)]
    unsafe fn rot7(x: __m256i) -> __m256i {
        unsafe { _mm256_or_si256(_mm256_srli_epi32(x, 7), _mm256_slli_epi32(x, 32 - 7)) }
    }

    #[inline(always)]
    unsafe fn shuffle2<const IMM: i32>(a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            _mm256_castps_si256(_mm256_shuffle_ps::<IMM>(
                _mm256_castsi256_ps(a),
                _mm256_castsi256_ps(b),
            ))
        }
    }

    #[inline(always)]
    unsafe fn shuffle_epi32<const IMM: i32>(a: __m256i) -> __m256i {
        unsafe { _mm256_shuffle_epi32::<IMM>(a) }
    }

    #[inline(always)]
    unsafe fn blend_epi16<const IMM: i32>(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_blend_epi16::<IMM>(a, b) }
    }

    #[inline(always)]
    unsafe fn unpacklo_epi64(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_unpacklo_epi64(a, b) }
    }

    #[inline(always)]
    unsafe fn unpacklo_epi32(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_unpacklo_epi32(a, b) }
    }

    #[inline(always)]
    unsafe fn unpackhi_epi32(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_unpackhi_epi32(a, b) }
    }

    transposed_round_fn!(__m256i);

    row_rounds_fn!(__m256i);

    #[inline(always)]
    unsafe fn interleave128(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
        unsafe {
            (
                _mm256_permute2x128_si256(a, b, 0x20),
                _mm256_permute2x128_si256(a, b, 0x31),
            )
        }
    }

    #[inline(always)]
    unsafe fn transpose_vecs<const L: usize>(vecs: &mut [__m256i; L], base: usize) {
        unsafe {
            let ab_0145 = _mm256_unpacklo_epi32(vecs[base], vecs[base + 1]);
            let ab_2367 = _mm256_unpackhi_epi32(vecs[base], vecs[base + 1]);
            let cd_0145 = _mm256_unpacklo_epi32(vecs[base + 2], vecs[base + 3]);
            let cd_2367 = _mm256_unpackhi_epi32(vecs[base + 2], vecs[base + 3]);
            let ef_0145 = _mm256_unpacklo_epi32(vecs[base + 4], vecs[base + 5]);
            let ef_2367 = _mm256_unpackhi_epi32(vecs[base + 4], vecs[base + 5]);
            let gh_0145 = _mm256_unpacklo_epi32(vecs[base + 6], vecs[base + 7]);
            let gh_2367 = _mm256_unpackhi_epi32(vecs[base + 6], vecs[base + 7]);

            let abcd_04 = _mm256_unpacklo_epi64(ab_0145, cd_0145);
            let abcd_15 = _mm256_unpackhi_epi64(ab_0145, cd_0145);
            let abcd_26 = _mm256_unpacklo_epi64(ab_2367, cd_2367);
            let abcd_37 = _mm256_unpackhi_epi64(ab_2367, cd_2367);
            let efgh_04 = _mm256_unpacklo_epi64(ef_0145, gh_0145);
            let efgh_15 = _mm256_unpackhi_epi64(ef_0145, gh_0145);
            let efgh_26 = _mm256_unpacklo_epi64(ef_2367, gh_2367);
            let efgh_37 = _mm256_unpackhi_epi64(ef_2367, gh_2367);

            let (abcdefgh_0, abcdefgh_4) = interleave128(abcd_04, efgh_04);
            let (abcdefgh_1, abcdefgh_5) = interleave128(abcd_15, efgh_15);
            let (abcdefgh_2, abcdefgh_6) = interleave128(abcd_26, efgh_26);
            let (abcdefgh_3, abcdefgh_7) = interleave128(abcd_37, efgh_37);

            vecs[base] = abcdefgh_0;
            vecs[base + 1] = abcdefgh_1;
            vecs[base + 2] = abcdefgh_2;
            vecs[base + 3] = abcdefgh_3;
            vecs[base + 4] = abcdefgh_4;
            vecs[base + 5] = abcdefgh_5;
            vecs[base + 6] = abcdefgh_6;
            vecs[base + 7] = abcdefgh_7;
        }
    }

    #[inline(always)]
    unsafe fn transpose_msg_vecs(
        inputs: &[*const u8; DEGREE],
        block_offset: usize,
    ) -> [__m256i; 16] {
        unsafe {
            let mut vecs = [_mm256_setzero_si256(); 16];
            for (i, vec) in vecs.iter_mut().enumerate() {
                *vec = loadu(inputs[i % DEGREE].add(block_offset + (i / DEGREE) * 32));
            }
            for input in inputs {
                _mm_prefetch(
                    input.wrapping_add(block_offset + 256) as *const i8,
                    _MM_HINT_T0,
                );
            }
            transpose_vecs(&mut vecs, 0);
            transpose_vecs(&mut vecs, 8);
            vecs
        }
    }

    #[inline(always)]
    unsafe fn load_counters(
        counter: u64,
        increment_counter: IncrementCounter,
    ) -> (__m256i, __m256i) {
        let mask = if increment_counter.yes() { !0 } else { 0 };
        unsafe {
            (
                set8(
                    counter_low(counter),
                    counter_low(counter + (mask & 1)),
                    counter_low(counter + (mask & 2)),
                    counter_low(counter + (mask & 3)),
                    counter_low(counter + (mask & 4)),
                    counter_low(counter + (mask & 5)),
                    counter_low(counter + (mask & 6)),
                    counter_low(counter + (mask & 7)),
                ),
                set8(
                    counter_high(counter),
                    counter_high(counter + (mask & 1)),
                    counter_high(counter + (mask & 2)),
                    counter_high(counter + (mask & 3)),
                    counter_high(counter + (mask & 4)),
                    counter_high(counter + (mask & 5)),
                    counter_high(counter + (mask & 6)),
                    counter_high(counter + (mask & 7)),
                ),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hash8(
        inputs: &[*const u8; DEGREE],
        blocks: usize,
        key: &CVWords,
        counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut [u8; DEGREE * OUT_LEN],
    ) {
        unsafe {
            let mut h_vecs = [
                set1(key[0]),
                set1(key[1]),
                set1(key[2]),
                set1(key[3]),
                set1(key[4]),
                set1(key[5]),
                set1(key[6]),
                set1(key[7]),
            ];
            let (counter_low_vec, counter_high_vec) = load_counters(counter, increment_counter);
            let mut block_flags = flags | flags_start;

            for block in 0..blocks {
                if block + 1 == blocks {
                    block_flags |= flags_end;
                }
                let block_len_vec = set1(BLOCK_LEN as u32);
                let block_flags_vec = set1(block_flags as u32);
                let msg_vecs = transpose_msg_vecs(inputs, block * BLOCK_LEN);

                let mut v = [
                    h_vecs[0],
                    h_vecs[1],
                    h_vecs[2],
                    h_vecs[3],
                    h_vecs[4],
                    h_vecs[5],
                    h_vecs[6],
                    h_vecs[7],
                    set1(IV[0]),
                    set1(IV[1]),
                    set1(IV[2]),
                    set1(IV[3]),
                    counter_low_vec,
                    counter_high_vec,
                    block_len_vec,
                    block_flags_vec,
                ];
                round(&mut v, &msg_vecs, 0);
                round(&mut v, &msg_vecs, 1);
                round(&mut v, &msg_vecs, 2);
                round(&mut v, &msg_vecs, 3);
                round(&mut v, &msg_vecs, 4);
                round(&mut v, &msg_vecs, 5);
                round(&mut v, &msg_vecs, 6);
                h_vecs[0] = xor(v[0], v[8]);
                h_vecs[1] = xor(v[1], v[9]);
                h_vecs[2] = xor(v[2], v[10]);
                h_vecs[3] = xor(v[3], v[11]);
                h_vecs[4] = xor(v[4], v[12]);
                h_vecs[5] = xor(v[5], v[13]);
                h_vecs[6] = xor(v[6], v[14]);
                h_vecs[7] = xor(v[7], v[15]);

                block_flags = flags;
            }

            transpose_vecs(&mut h_vecs, 0);
            let out = out.as_mut_ptr();
            storeu(h_vecs[0], out);
            storeu(h_vecs[1], out.add(32));
            storeu(h_vecs[2], out.add(64));
            storeu(h_vecs[3], out.add(96));
            storeu(h_vecs[4], out.add(128));
            storeu(h_vecs[5], out.add(160));
            storeu(h_vecs[6], out.add(192));
            storeu(h_vecs[7], out.add(224));
        }
    }

    #[inline(always)]
    unsafe fn load_pair(lo: *const u8, hi: *const u8) -> __m256i {
        unsafe {
            _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(lo as *const __m128i)),
                _mm_loadu_si128(hi as *const __m128i),
                1,
            )
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hash_pairs<const P: usize, const L: usize>(
        inputs: &[&[u8; L]],
        key: &CVWords,
        counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut [u8],
    ) {
        debug_assert_eq!(inputs.len(), 2 * P);
        debug_assert_eq!(out.len(), 2 * P * OUT_LEN);
        let blocks = L / BLOCK_LEN;
        let step = if increment_counter.yes() { 1 } else { 0 };
        unsafe {
            let key_lo =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(key.as_ptr() as *const __m128i));
            let key_hi =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(key.as_ptr().add(4) as *const __m128i));
            let iv = set8(IV[0], IV[1], IV[2], IV[3], IV[0], IV[1], IV[2], IV[3]);
            let mut cvs = [[key_lo, key_hi]; P];
            let mut block_flags = flags | flags_start;
            for block in 0..blocks {
                if block + 1 == blocks {
                    block_flags |= flags_end;
                }
                let offset = block * BLOCK_LEN;
                let mut rows = [[iv; 4]; P];
                let mut msgs = [[iv; 4]; P];
                let lanes = rows.iter_mut().zip(&mut msgs).zip(&cvs);
                for (p, ((row, msg), cv)) in lanes.enumerate() {
                    let lo = inputs[2 * p].as_ptr().add(offset);
                    let hi = inputs[2 * p + 1].as_ptr().add(offset);
                    *msg = [
                        load_pair(lo, hi),
                        load_pair(lo.add(16), hi.add(16)),
                        load_pair(lo.add(32), hi.add(32)),
                        load_pair(lo.add(48), hi.add(48)),
                    ];
                    let c_lo = counter + step * (2 * p as u64);
                    let c_hi = c_lo + step;
                    *row = [
                        cv[0],
                        cv[1],
                        iv,
                        set8(
                            counter_low(c_lo),
                            counter_high(c_lo),
                            BLOCK_LEN as u32,
                            block_flags as u32,
                            counter_low(c_hi),
                            counter_high(c_hi),
                            BLOCK_LEN as u32,
                            block_flags as u32,
                        ),
                    ];
                }
                for (row, msg) in rows.iter_mut().zip(&mut msgs) {
                    first_round(row, msg);
                }
                for _ in 0..6 {
                    for (row, msg) in rows.iter_mut().zip(&mut msgs) {
                        permuted_round(row, msg);
                    }
                }
                for (cv, row) in cvs.iter_mut().zip(&rows) {
                    *cv = [xor(row[0], row[2]), xor(row[1], row[3])];
                }
                block_flags = flags;
            }
            for (p, [lo, hi]) in cvs.iter().enumerate() {
                let dest = out.as_mut_ptr().add(2 * p * OUT_LEN);
                storeu(_mm256_permute2x128_si256(*lo, *hi, 0x20), dest);
                storeu(_mm256_permute2x128_si256(*lo, *hi, 0x31), dest.add(OUT_LEN));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn hash_many<const N: usize>(
        mut inputs: &[&[u8; N]],
        key: &CVWords,
        mut counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        mut out: &mut [u8],
    ) {
        debug_assert!(out.len() >= inputs.len() * OUT_LEN, "out too short");
        while inputs.len() >= DEGREE && out.len() >= DEGREE * OUT_LEN {
            let input_ptrs: [*const u8; DEGREE] = std::array::from_fn(|i| inputs[i].as_ptr());
            let blocks = N / BLOCK_LEN;
            let out_block = (&mut out[..DEGREE * OUT_LEN]).try_into().unwrap();
            unsafe {
                hash8(
                    &input_ptrs,
                    blocks,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    out_block,
                );
            }
            if increment_counter.yes() {
                counter += DEGREE as u64;
            }
            inputs = &inputs[DEGREE..];
            out = &mut out[DEGREE * OUT_LEN..];
        }
        if inputs.len() >= 4 {
            unsafe {
                hash_pairs::<2, N>(
                    &inputs[..4],
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    &mut out[..4 * OUT_LEN],
                );
            }
            if increment_counter.yes() {
                counter += 4;
            }
            inputs = &inputs[4..];
            out = &mut out[4 * OUT_LEN..];
        }
        if inputs.len() >= 2 {
            unsafe {
                hash_pairs::<1, N>(
                    &inputs[..2],
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    &mut out[..2 * OUT_LEN],
                );
            }
            if increment_counter.yes() {
                counter += 2;
            }
            inputs = &inputs[2..];
            out = &mut out[2 * OUT_LEN..];
        }
        unsafe {
            super::sse41::hash_many(
                inputs,
                key,
                counter,
                increment_counter,
                flags,
                flags_start,
                flags_end,
                out,
            );
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[allow(unused_unsafe)]
mod neon {
    use std::arch::aarch64::*;

    use super::{
        counter_high, counter_low, portable, CVWords, IncrementCounter, BLOCK_LEN, IV,
        MSG_SCHEDULE, OUT_LEN,
    };

    pub(super) const DEGREE: usize = 4;

    const ROT8_TABLE: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];

    #[inline(always)]
    unsafe fn loadu(src: *const u8) -> uint32x4_t {
        unsafe { vreinterpretq_u32_u8(vld1q_u8(src)) }
    }

    #[inline(always)]
    unsafe fn storeu(src: uint32x4_t, dest: *mut u8) {
        unsafe { vst1q_u8(dest, vreinterpretq_u8_u32(src)) }
    }

    #[inline(always)]
    unsafe fn add(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        unsafe { vaddq_u32(a, b) }
    }

    #[inline(always)]
    unsafe fn xor(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        unsafe { veorq_u32(a, b) }
    }

    #[inline(always)]
    unsafe fn set1(x: u32) -> uint32x4_t {
        unsafe { vdupq_n_u32(x) }
    }

    #[inline(always)]
    unsafe fn set4(a: u32, b: u32, c: u32, d: u32) -> uint32x4_t {
        let words = [a, b, c, d];
        unsafe { vld1q_u32(words.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn rot16(x: uint32x4_t) -> uint32x4_t {
        unsafe { vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x))) }
    }

    #[inline(always)]
    unsafe fn rot12(x: uint32x4_t) -> uint32x4_t {
        unsafe { vsriq_n_u32::<12>(vshlq_n_u32::<20>(x), x) }
    }

    #[inline(always)]
    unsafe fn rot8(x: uint32x4_t) -> uint32x4_t {
        unsafe {
            let table = vld1q_u8(ROT8_TABLE.as_ptr());
            vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), table))
        }
    }

    #[inline(always)]
    unsafe fn rot7(x: uint32x4_t) -> uint32x4_t {
        unsafe { vsriq_n_u32::<7>(vshlq_n_u32::<25>(x), x) }
    }

    transposed_round_fn!(uint32x4_t);

    #[inline(always)]
    unsafe fn transpose_vecs<const L: usize>(vecs: &mut [uint32x4_t; L], base: usize) {
        unsafe {
            let rows01 = vtrnq_u32(vecs[base], vecs[base + 1]);
            let rows23 = vtrnq_u32(vecs[base + 2], vecs[base + 3]);
            vecs[base] = vcombine_u32(vget_low_u32(rows01.0), vget_low_u32(rows23.0));
            vecs[base + 1] = vcombine_u32(vget_low_u32(rows01.1), vget_low_u32(rows23.1));
            vecs[base + 2] = vcombine_u32(vget_high_u32(rows01.0), vget_high_u32(rows23.0));
            vecs[base + 3] = vcombine_u32(vget_high_u32(rows01.1), vget_high_u32(rows23.1));
        }
    }

    #[inline(always)]
    unsafe fn transpose_msg_vecs(
        inputs: &[*const u8; DEGREE],
        block_offset: usize,
    ) -> [uint32x4_t; 16] {
        unsafe {
            let mut vecs = [vdupq_n_u32(0); 16];
            for (i, vec) in vecs.iter_mut().enumerate() {
                *vec = loadu(inputs[i % DEGREE].add(block_offset + (i / DEGREE) * 16));
            }
            transpose_vecs(&mut vecs, 0);
            transpose_vecs(&mut vecs, 4);
            transpose_vecs(&mut vecs, 8);
            transpose_vecs(&mut vecs, 12);
            vecs
        }
    }

    #[inline(always)]
    unsafe fn load_counters(
        counter: u64,
        increment_counter: IncrementCounter,
    ) -> (uint32x4_t, uint32x4_t) {
        let mask = if increment_counter.yes() { !0 } else { 0 };
        unsafe {
            (
                set4(
                    counter_low(counter),
                    counter_low(counter + (mask & 1)),
                    counter_low(counter + (mask & 2)),
                    counter_low(counter + (mask & 3)),
                ),
                set4(
                    counter_high(counter),
                    counter_high(counter + (mask & 1)),
                    counter_high(counter + (mask & 2)),
                    counter_high(counter + (mask & 3)),
                ),
            )
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hash4(
        inputs: &[*const u8; DEGREE],
        blocks: usize,
        key: &CVWords,
        counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: &mut [u8; DEGREE * OUT_LEN],
    ) {
        unsafe {
            let mut h_vecs = [
                set1(key[0]),
                set1(key[1]),
                set1(key[2]),
                set1(key[3]),
                set1(key[4]),
                set1(key[5]),
                set1(key[6]),
                set1(key[7]),
            ];
            let (counter_low_vec, counter_high_vec) = load_counters(counter, increment_counter);
            let mut block_flags = flags | flags_start;

            for block in 0..blocks {
                if block + 1 == blocks {
                    block_flags |= flags_end;
                }
                let block_len_vec = set1(BLOCK_LEN as u32);
                let block_flags_vec = set1(block_flags as u32);
                let msg_vecs = transpose_msg_vecs(inputs, block * BLOCK_LEN);

                let mut v = [
                    h_vecs[0],
                    h_vecs[1],
                    h_vecs[2],
                    h_vecs[3],
                    h_vecs[4],
                    h_vecs[5],
                    h_vecs[6],
                    h_vecs[7],
                    set1(IV[0]),
                    set1(IV[1]),
                    set1(IV[2]),
                    set1(IV[3]),
                    counter_low_vec,
                    counter_high_vec,
                    block_len_vec,
                    block_flags_vec,
                ];
                round(&mut v, &msg_vecs, 0);
                round(&mut v, &msg_vecs, 1);
                round(&mut v, &msg_vecs, 2);
                round(&mut v, &msg_vecs, 3);
                round(&mut v, &msg_vecs, 4);
                round(&mut v, &msg_vecs, 5);
                round(&mut v, &msg_vecs, 6);
                h_vecs[0] = xor(v[0], v[8]);
                h_vecs[1] = xor(v[1], v[9]);
                h_vecs[2] = xor(v[2], v[10]);
                h_vecs[3] = xor(v[3], v[11]);
                h_vecs[4] = xor(v[4], v[12]);
                h_vecs[5] = xor(v[5], v[13]);
                h_vecs[6] = xor(v[6], v[14]);
                h_vecs[7] = xor(v[7], v[15]);

                block_flags = flags;
            }

            transpose_vecs(&mut h_vecs, 0);
            transpose_vecs(&mut h_vecs, 4);
            let out = out.as_mut_ptr();
            storeu(h_vecs[0], out);
            storeu(h_vecs[4], out.add(16));
            storeu(h_vecs[1], out.add(32));
            storeu(h_vecs[5], out.add(48));
            storeu(h_vecs[2], out.add(64));
            storeu(h_vecs[6], out.add(80));
            storeu(h_vecs[3], out.add(96));
            storeu(h_vecs[7], out.add(112));
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn hash_many<const N: usize>(
        mut inputs: &[&[u8; N]],
        key: &CVWords,
        mut counter: u64,
        increment_counter: IncrementCounter,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        mut out: &mut [u8],
    ) {
        debug_assert!(out.len() >= inputs.len() * OUT_LEN, "out too short");
        while inputs.len() >= DEGREE && out.len() >= DEGREE * OUT_LEN {
            let input_ptrs: [*const u8; DEGREE] = std::array::from_fn(|i| inputs[i].as_ptr());
            let blocks = N / BLOCK_LEN;
            let out_block = (&mut out[..DEGREE * OUT_LEN]).try_into().unwrap();
            unsafe {
                hash4(
                    &input_ptrs,
                    blocks,
                    key,
                    counter,
                    increment_counter,
                    flags,
                    flags_start,
                    flags_end,
                    out_block,
                );
            }
            if increment_counter.yes() {
                counter += DEGREE as u64;
            }
            inputs = &inputs[DEGREE..];
            out = &mut out[DEGREE * OUT_LEN..];
        }
        for (&input, output) in inputs.iter().zip(out.chunks_exact_mut(OUT_LEN)) {
            let output = output.try_into().unwrap();
            portable::hash1(input, key, counter, flags, flags_start, flags_end, output);
            if increment_counter.yes() {
                counter += 1;
            }
        }
    }
}

/// A BLAKE3 output of [`OUT_LEN`] bytes whose equality checks run in constant time.
#[derive(Clone, Copy)]
pub struct Hash([u8; OUT_LEN]);

impl Hash {
    /// The raw bytes of the hash.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; OUT_LEN] {
        &self.0
    }

    /// Creates a [`Hash`] from its raw bytes representation.
    pub const fn from_bytes(bytes: [u8; OUT_LEN]) -> Self {
        Self(bytes)
    }

    /// The raw bytes of the hash, as a slice.
    #[inline]
    pub const fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }

    /// Creates a [`Hash`] from a slice of exactly [`OUT_LEN`] bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, std::array::TryFromSliceError> {
        Ok(Self::from_bytes(bytes.try_into()?))
    }

    /// Encodes the hash as 64 lowercase hexadecimal characters.
    #[allow(clippy::wrong_self_convention)]
    pub fn to_hex(&self) -> HexString {
        let table = b"0123456789abcdef";
        let mut hex = [0; 2 * OUT_LEN];
        for (pair, &byte) in hex.chunks_exact_mut(2).zip(self.0.iter()) {
            pair[0] = table[(byte >> 4) as usize];
            pair[1] = table[(byte & 0xf) as usize];
        }
        HexString(hex)
    }

    /// Decodes 64 hexadecimal characters, in either case, into a [`Hash`].
    pub fn from_hex(hex: impl AsRef<[u8]>) -> Result<Self, HexError> {
        fn hex_val(byte: u8) -> Result<u8, HexError> {
            match byte {
                b'A'..=b'F' => Ok(byte - b'A' + 10),
                b'a'..=b'f' => Ok(byte - b'a' + 10),
                b'0'..=b'9' => Ok(byte - b'0'),
                _ => Err(HexError(HexErrorInner::InvalidByte(byte))),
            }
        }
        let hex_bytes: &[u8] = hex.as_ref();
        if hex_bytes.len() != OUT_LEN * 2 {
            return Err(HexError(HexErrorInner::InvalidLen(hex_bytes.len())));
        }
        let mut hash_bytes = [0; OUT_LEN];
        for (byte, pair) in hash_bytes.iter_mut().zip(hex_bytes.chunks_exact(2)) {
            *byte = 16 * hex_val(pair[0])? + hex_val(pair[1])?;
        }
        Ok(Hash::from(hash_bytes))
    }
}

impl From<[u8; OUT_LEN]> for Hash {
    #[inline]
    fn from(bytes: [u8; OUT_LEN]) -> Self {
        Self::from_bytes(bytes)
    }
}

impl From<Hash> for [u8; OUT_LEN] {
    #[inline]
    fn from(hash: Hash) -> Self {
        hash.0
    }
}

impl std::str::FromStr for Hash {
    type Err = HexError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Hash::from_hex(s)
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

impl PartialEq for Hash {
    #[inline]
    fn eq(&self, other: &Hash) -> bool {
        constant_time_eq(&self.0, &other.0)
    }
}

impl PartialEq<[u8; OUT_LEN]> for Hash {
    #[inline]
    fn eq(&self, other: &[u8; OUT_LEN]) -> bool {
        constant_time_eq(&self.0, other)
    }
}

impl PartialEq<[u8]> for Hash {
    #[inline]
    fn eq(&self, other: &[u8]) -> bool {
        constant_time_eq(&self.0, other)
    }
}

impl Eq for Hash {}

impl std::hash::Hash for Hash {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.0, state);
    }
}

impl fmt::Display for Hash {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.to_hex().as_str())
    }
}

impl fmt::Debug for Hash {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let hex = self.to_hex();
        f.debug_tuple("Hash").field(&hex.as_str()).finish()
    }
}

/// The hexadecimal text of a [`Hash`], stored inline without allocating.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct HexString([u8; 2 * OUT_LEN]);

impl HexString {
    /// The hexadecimal text as a string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).expect("hex digits are ASCII")
    }
}

impl std::ops::Deref for HexString {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for HexString {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::borrow::Borrow<str> for HexString {
    #[inline]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl std::hash::Hash for HexString {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(self.as_str(), state);
    }
}

impl PartialEq<str> for HexString {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<HexString> for str {
    fn eq(&self, other: &HexString) -> bool {
        self == other.as_str()
    }
}

impl fmt::Display for HexString {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(self.as_str(), f)
    }
}

impl fmt::Debug for HexString {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

/// The error type for [`Hash::from_hex`].
#[derive(Clone, Debug)]
pub struct HexError(HexErrorInner);

#[derive(Clone, Debug)]
enum HexErrorInner {
    InvalidByte(u8),
    InvalidLen(usize),
}

impl fmt::Display for HexError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.0 {
            HexErrorInner::InvalidByte(byte) => {
                if byte < 128 {
                    write!(f, "invalid hex character: {:?}", byte as char)
                } else {
                    write!(f, "invalid hex character: 0x{:x}", byte)
                }
            }
            HexErrorInner::InvalidLen(len) => {
                write!(f, "expected 64 hex bytes, received {}", len)
            }
        }
    }
}

impl std::error::Error for HexError {}

#[derive(Clone)]
struct Output {
    input_chaining_value: CVWords,
    block: [u8; BLOCK_LEN],
    block_len: u8,
    counter: u64,
    flags: u8,
    platform: Platform,
}

impl Output {
    fn chaining_value(&self) -> CVBytes {
        let mut cv = self.input_chaining_value;
        self.platform.compress_in_place(
            &mut cv,
            &self.block,
            self.block_len,
            self.counter,
            self.flags,
        );
        le_bytes_from_words_32(&cv)
    }

    fn root_hash(&self) -> Hash {
        debug_assert_eq!(self.counter, 0);
        let mut cv = self.input_chaining_value;
        self.platform
            .compress_in_place(&mut cv, &self.block, self.block_len, 0, self.flags | ROOT);
        Hash(le_bytes_from_words_32(&cv))
    }

    fn root_output_block(&self) -> [u8; 2 * OUT_LEN] {
        self.platform.compress_xof(
            &self.input_chaining_value,
            &self.block,
            self.block_len,
            self.counter,
            self.flags | ROOT,
        )
    }
}

#[derive(Clone)]
struct ChunkState {
    cv: CVWords,
    chunk_counter: u64,
    buf: [u8; BLOCK_LEN],
    buf_len: u8,
    blocks_compressed: u8,
    flags: u8,
    platform: Platform,
}

impl ChunkState {
    fn new(key: &CVWords, chunk_counter: u64, flags: u8, platform: Platform) -> Self {
        Self {
            cv: *key,
            chunk_counter,
            buf: [0; BLOCK_LEN],
            buf_len: 0,
            blocks_compressed: 0,
            flags,
            platform,
        }
    }

    fn count(&self) -> usize {
        BLOCK_LEN * self.blocks_compressed as usize + self.buf_len as usize
    }

    fn fill_buf(&mut self, input: &mut &[u8]) {
        let want = BLOCK_LEN - self.buf_len as usize;
        let take = cmp::min(want, input.len());
        self.buf[self.buf_len as usize..][..take].copy_from_slice(&input[..take]);
        self.buf_len += take as u8;
        *input = &input[take..];
    }

    fn start_flag(&self) -> u8 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) -> &mut Self {
        if self.buf_len > 0 {
            self.fill_buf(&mut input);
            if !input.is_empty() {
                debug_assert_eq!(self.buf_len as usize, BLOCK_LEN);
                let block_flags = self.flags | self.start_flag();
                self.platform.compress_in_place(
                    &mut self.cv,
                    &self.buf,
                    BLOCK_LEN as u8,
                    self.chunk_counter,
                    block_flags,
                );
                self.buf_len = 0;
                self.buf = [0; BLOCK_LEN];
                self.blocks_compressed += 1;
            }
        }

        while input.len() > BLOCK_LEN {
            debug_assert_eq!(self.buf_len, 0);
            let block_flags = self.flags | self.start_flag();
            self.platform.compress_in_place(
                &mut self.cv,
                input[..BLOCK_LEN].try_into().unwrap(),
                BLOCK_LEN as u8,
                self.chunk_counter,
                block_flags,
            );
            self.blocks_compressed += 1;
            input = &input[BLOCK_LEN..];
        }

        self.fill_buf(&mut input);
        debug_assert!(input.is_empty());
        debug_assert!(self.count() <= CHUNK_LEN);
        self
    }

    fn output(&self) -> Output {
        Output {
            input_chaining_value: self.cv,
            block: self.buf,
            block_len: self.buf_len,
            counter: self.chunk_counter,
            flags: self.flags | self.start_flag() | CHUNK_END,
            platform: self.platform,
        }
    }
}

fn largest_power_of_two_leq(n: usize) -> usize {
    ((n / 2) + 1).next_power_of_two()
}

fn left_subtree_len(input_len: u64) -> u64 {
    debug_assert!(input_len > CHUNK_LEN as u64);
    input_len.div_ceil(2).next_power_of_two()
}

fn compress_chunks_parallel(
    input: &[u8],
    key: &CVWords,
    chunk_counter: u64,
    flags: u8,
    platform: Platform,
    out: &mut [u8],
) -> usize {
    debug_assert!(!input.is_empty(), "empty chunks below the root");
    debug_assert!(input.len() <= MAX_SIMD_DEGREE * CHUNK_LEN);

    let chunks_so_far = input.len() / CHUNK_LEN;
    let mut chunks_array: [&[u8; CHUNK_LEN]; MAX_SIMD_DEGREE] = [&[0; CHUNK_LEN]; MAX_SIMD_DEGREE];
    for (slot, chunk) in chunks_array.iter_mut().zip(input.chunks_exact(CHUNK_LEN)) {
        *slot = chunk.try_into().unwrap();
    }
    platform.hash_many(
        &chunks_array[..chunks_so_far],
        key,
        chunk_counter,
        IncrementCounter::Yes,
        flags,
        CHUNK_START,
        CHUNK_END,
        out,
    );

    let remainder = &input[chunks_so_far * CHUNK_LEN..];
    if remainder.is_empty() {
        return chunks_so_far;
    }
    let counter = chunk_counter + chunks_so_far as u64;
    let mut chunk_state = ChunkState::new(key, counter, flags, platform);
    chunk_state.update(remainder);
    out[chunks_so_far * OUT_LEN..][..OUT_LEN]
        .copy_from_slice(&chunk_state.output().chaining_value());
    chunks_so_far + 1
}

fn compress_parents_parallel(
    child_chaining_values: &[u8],
    key: &CVWords,
    flags: u8,
    platform: Platform,
    out: &mut [u8],
) -> usize {
    debug_assert_eq!(child_chaining_values.len() % OUT_LEN, 0, "wacky hash bytes");
    let num_children = child_chaining_values.len() / OUT_LEN;
    debug_assert!(num_children >= 2, "not enough children");
    debug_assert!(num_children <= 2 * MAX_SIMD_DEGREE_OR_2, "too many");

    let parents_so_far = child_chaining_values.len() / BLOCK_LEN;
    let mut parents_array: [&[u8; BLOCK_LEN]; MAX_SIMD_DEGREE_OR_2] =
        [&[0; BLOCK_LEN]; MAX_SIMD_DEGREE_OR_2];
    for (slot, parent) in parents_array
        .iter_mut()
        .zip(child_chaining_values.chunks_exact(BLOCK_LEN))
    {
        *slot = parent.try_into().unwrap();
    }
    platform.hash_many(
        &parents_array[..parents_so_far],
        key,
        0,
        IncrementCounter::No,
        flags | PARENT,
        0,
        0,
        out,
    );

    let remainder = &child_chaining_values[parents_so_far * BLOCK_LEN..];
    if remainder.is_empty() {
        return parents_so_far;
    }
    out[parents_so_far * OUT_LEN..][..OUT_LEN].copy_from_slice(remainder);
    parents_so_far + 1
}

fn compress_subtree_wide(
    input: &[u8],
    key: &CVWords,
    chunk_counter: u64,
    flags: u8,
    platform: Platform,
    out: &mut [u8],
) -> usize {
    if input.len() <= platform.simd_degree() * CHUNK_LEN {
        return compress_chunks_parallel(input, key, chunk_counter, flags, platform, out);
    }

    debug_assert_eq!(platform.simd_degree().count_ones(), 1, "power of 2");
    let (left, right) = input.split_at(left_subtree_len(input.len() as u64) as usize);
    let right_chunk_counter = chunk_counter + (left.len() / CHUNK_LEN) as u64;

    let mut cv_array = [0; 2 * MAX_SIMD_DEGREE_OR_2 * OUT_LEN];
    let degree = if left.len() == CHUNK_LEN {
        debug_assert_eq!(platform.simd_degree(), 1);
        1
    } else {
        cmp::max(platform.simd_degree(), 2)
    };
    let (left_out, right_out) = cv_array.split_at_mut(degree * OUT_LEN);

    let left_n = compress_subtree_wide(left, key, chunk_counter, flags, platform, left_out);
    let right_n =
        compress_subtree_wide(right, key, right_chunk_counter, flags, platform, right_out);

    debug_assert_eq!(left_n, degree);
    debug_assert!((1..=left_n).contains(&right_n));
    if left_n == 1 {
        out[..2 * OUT_LEN].copy_from_slice(&cv_array[..2 * OUT_LEN]);
        return 2;
    }

    let num_children = left_n + right_n;
    compress_parents_parallel(
        &cv_array[..num_children * OUT_LEN],
        key,
        flags,
        platform,
        out,
    )
}

fn compress_subtree_to_parent_node(
    input: &[u8],
    key: &CVWords,
    chunk_counter: u64,
    flags: u8,
    platform: Platform,
) -> [u8; BLOCK_LEN] {
    debug_assert!(input.len() > CHUNK_LEN);
    let mut cv_array = [0; MAX_SIMD_DEGREE_OR_2 * OUT_LEN];
    let mut num_cvs =
        compress_subtree_wide(input, key, chunk_counter, flags, platform, &mut cv_array);
    debug_assert!(num_cvs >= 2);

    let mut out_array = [0; MAX_SIMD_DEGREE_OR_2 * OUT_LEN / 2];
    while num_cvs > 2 {
        let cv_slice = &cv_array[..num_cvs * OUT_LEN];
        num_cvs = compress_parents_parallel(cv_slice, key, flags, platform, &mut out_array);
        cv_array[..num_cvs * OUT_LEN].copy_from_slice(&out_array[..num_cvs * OUT_LEN]);
    }
    cv_array[..2 * OUT_LEN].try_into().unwrap()
}

fn hash_all_at_once(input: &[u8], key: &CVWords, flags: u8) -> Output {
    let platform = Platform::detect();

    if input.len() <= CHUNK_LEN {
        return ChunkState::new(key, 0, flags, platform)
            .update(input)
            .output();
    }

    Output {
        input_chaining_value: *key,
        block: compress_subtree_to_parent_node(input, key, 0, flags, platform),
        block_len: BLOCK_LEN as u8,
        counter: 0,
        flags: flags | PARENT,
        platform,
    }
}

fn hash_derive_key_context(context: &str) -> [u8; OUT_LEN] {
    hash_all_at_once(context.as_bytes(), IV, DERIVE_KEY_CONTEXT)
        .root_hash()
        .0
}

/// Hashes `input` with the default BLAKE3 hash function.
pub fn hash(input: &[u8]) -> Hash {
    hash_all_at_once(input, IV, 0).root_hash()
}

/// Hashes `input` with the keyed BLAKE3 hash function under `key`.
pub fn keyed_hash(key: &[u8; KEY_LEN], input: &[u8]) -> Hash {
    let key_words = words_from_le_bytes_32(key);
    hash_all_at_once(input, &key_words, KEYED_HASH).root_hash()
}

/// Derives a 32-byte key from `context` and `key_material` with the BLAKE3 KDF.
pub fn derive_key(context: &str, key_material: &[u8]) -> [u8; OUT_LEN] {
    let context_key = hash_derive_key_context(context);
    let context_key_words = words_from_le_bytes_32(&context_key);
    hash_all_at_once(key_material, &context_key_words, DERIVE_KEY_MATERIAL)
        .root_hash()
        .0
}

fn parent_node_output(
    left_child: &CVBytes,
    right_child: &CVBytes,
    key: &CVWords,
    flags: u8,
    platform: Platform,
) -> Output {
    let mut block = [0; BLOCK_LEN];
    block[..OUT_LEN].copy_from_slice(left_child);
    block[OUT_LEN..].copy_from_slice(right_child);
    Output {
        input_chaining_value: *key,
        block,
        block_len: BLOCK_LEN as u8,
        counter: 0,
        flags: flags | PARENT,
        platform,
    }
}

/// An incremental BLAKE3 hash state.
#[derive(Clone)]
pub struct Hasher {
    key: CVWords,
    chunk_state: ChunkState,
    cv_stack: [CVBytes; MAX_DEPTH + 1],
    cv_stack_len: u8,
}

impl Hasher {
    fn new_internal(key: &CVWords, flags: u8) -> Self {
        Self {
            key: *key,
            chunk_state: ChunkState::new(key, 0, flags, Platform::detect()),
            cv_stack: [[0; OUT_LEN]; MAX_DEPTH + 1],
            cv_stack_len: 0,
        }
    }

    /// Constructs a [`Hasher`] for the default hash function.
    pub fn new() -> Self {
        Self::new_internal(IV, 0)
    }

    /// Constructs a [`Hasher`] for the keyed hash function.
    pub fn new_keyed(key: &[u8; KEY_LEN]) -> Self {
        let key_words = words_from_le_bytes_32(key);
        Self::new_internal(&key_words, KEYED_HASH)
    }

    /// Constructs a [`Hasher`] for the key derivation function under `context`.
    pub fn new_derive_key(context: &str) -> Self {
        let context_key = hash_derive_key_context(context);
        let context_key_words = words_from_le_bytes_32(&context_key);
        Self::new_internal(&context_key_words, DERIVE_KEY_MATERIAL)
    }

    /// Returns the hasher to its freshly constructed state, keeping its key and mode.
    pub fn reset(&mut self) -> &mut Self {
        self.chunk_state = ChunkState::new(
            &self.key,
            0,
            self.chunk_state.flags,
            self.chunk_state.platform,
        );
        self.cv_stack_len = 0;
        self
    }

    fn merge_cv_stack(&mut self, chunk_counter: u64) {
        let post_merge_stack_len = chunk_counter.count_ones() as usize;
        while self.cv_stack_len as usize > post_merge_stack_len {
            let len = self.cv_stack_len as usize;
            let parent_output = parent_node_output(
                &self.cv_stack[len - 2],
                &self.cv_stack[len - 1],
                &self.key,
                self.chunk_state.flags,
                self.chunk_state.platform,
            );
            self.cv_stack[len - 2] = parent_output.chaining_value();
            self.cv_stack_len -= 1;
        }
    }

    fn push_cv(&mut self, new_cv: &CVBytes, chunk_counter: u64) {
        self.merge_cv_stack(chunk_counter);
        self.cv_stack[self.cv_stack_len as usize] = *new_cv;
        self.cv_stack_len += 1;
    }

    /// Adds `input` to the hash state.
    pub fn update(&mut self, mut input: &[u8]) -> &mut Self {
        if self.chunk_state.count() > 0 {
            let want = CHUNK_LEN - self.chunk_state.count();
            let take = cmp::min(want, input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
            if input.is_empty() {
                return self;
            }
            debug_assert_eq!(self.chunk_state.count(), CHUNK_LEN);
            let chunk_cv = self.chunk_state.output().chaining_value();
            self.push_cv(&chunk_cv, self.chunk_state.chunk_counter);
            self.chunk_state = ChunkState::new(
                &self.key,
                self.chunk_state.chunk_counter + 1,
                self.chunk_state.flags,
                self.chunk_state.platform,
            );
        }

        while input.len() > CHUNK_LEN {
            debug_assert_eq!(self.chunk_state.count(), 0, "no partial chunk data");
            let mut subtree_len = largest_power_of_two_leq(input.len());
            let count_so_far = self.chunk_state.chunk_counter * CHUNK_LEN as u64;
            while ((subtree_len - 1) as u64 & count_so_far) != 0 {
                subtree_len /= 2;
            }
            let subtree_chunks = (subtree_len / CHUNK_LEN) as u64;
            if subtree_len <= CHUNK_LEN {
                debug_assert_eq!(subtree_len, CHUNK_LEN);
                let chunk_cv = ChunkState::new(
                    &self.key,
                    self.chunk_state.chunk_counter,
                    self.chunk_state.flags,
                    self.chunk_state.platform,
                )
                .update(&input[..subtree_len])
                .output()
                .chaining_value();
                self.push_cv(&chunk_cv, self.chunk_state.chunk_counter);
            } else {
                let cv_pair = compress_subtree_to_parent_node(
                    &input[..subtree_len],
                    &self.key,
                    self.chunk_state.chunk_counter,
                    self.chunk_state.flags,
                    self.chunk_state.platform,
                );
                let left_cv = cv_pair[..OUT_LEN].try_into().unwrap();
                let right_cv = cv_pair[OUT_LEN..].try_into().unwrap();
                self.push_cv(left_cv, self.chunk_state.chunk_counter);
                self.push_cv(
                    right_cv,
                    self.chunk_state.chunk_counter + (subtree_chunks / 2),
                );
            }
            self.chunk_state.chunk_counter += subtree_chunks;
            input = &input[subtree_len..];
        }

        debug_assert!(input.len() <= CHUNK_LEN);
        if !input.is_empty() {
            self.chunk_state.update(input);
            self.merge_cv_stack(self.chunk_state.chunk_counter);
        }
        self
    }

    fn final_output(&self) -> Output {
        let stack = &self.cv_stack[..self.cv_stack_len as usize];
        if stack.is_empty() {
            return self.chunk_state.output();
        }

        let mut num_cvs_remaining = stack.len();
        let mut output = if self.chunk_state.count() > 0 {
            debug_assert_eq!(
                stack.len(),
                self.chunk_state.chunk_counter.count_ones() as usize,
                "cv stack does not need a merge",
            );
            self.chunk_state.output()
        } else {
            debug_assert!(stack.len() >= 2);
            num_cvs_remaining -= 2;
            parent_node_output(
                &stack[num_cvs_remaining],
                &stack[num_cvs_remaining + 1],
                &self.key,
                self.chunk_state.flags,
                self.chunk_state.platform,
            )
        };
        while num_cvs_remaining > 0 {
            num_cvs_remaining -= 1;
            output = parent_node_output(
                &stack[num_cvs_remaining],
                &output.chaining_value(),
                &self.key,
                self.chunk_state.flags,
                self.chunk_state.platform,
            );
        }
        output
    }

    /// Finalizes the state and returns the 32-byte hash; the state is unchanged.
    pub fn finalize(&self) -> Hash {
        self.final_output().root_hash()
    }

    /// Finalizes the state into a reader of extended output; the state is unchanged.
    pub fn finalize_xof(&self) -> OutputReader {
        OutputReader::new(self.final_output())
    }

    /// The total number of input bytes so far.
    pub fn count(&self) -> u64 {
        self.chunk_state.chunk_counter * CHUNK_LEN as u64 + self.chunk_state.count() as u64
    }

    /// Reads `reader` to its end and adds everything read to the hash state.
    pub fn update_reader(&mut self, mut reader: impl io::Read) -> io::Result<&mut Self> {
        let mut buffer = [0; 65536];
        loop {
            match reader.read(&mut buffer) {
                Ok(0) => return Ok(self),
                Ok(n) => {
                    self.update(&buffer[..n]);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
}

impl fmt::Debug for Hasher {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("Hasher")
            .field("flags", &self.chunk_state.flags)
            .field("platform", &self.chunk_state.platform)
            .finish()
    }
}

impl Default for Hasher {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl io::Write for Hasher {
    #[inline]
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        self.update(input);
        Ok(input.len())
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A reader of BLAKE3 extended output, created by [`Hasher::finalize_xof`].
#[derive(Clone)]
pub struct OutputReader {
    inner: Output,
    position_within_block: u8,
}

impl OutputReader {
    fn new(inner: Output) -> Self {
        Self {
            inner,
            position_within_block: 0,
        }
    }

    fn fill_one_block(&mut self, buf: &mut &mut [u8]) {
        let output_block = self.inner.root_output_block();
        let output_bytes = &output_block[self.position_within_block as usize..];
        let take = cmp::min(buf.len(), output_bytes.len());
        buf[..take].copy_from_slice(&output_bytes[..take]);
        self.position_within_block += take as u8;
        if self.position_within_block == BLOCK_LEN as u8 {
            self.inner.counter += 1;
            self.position_within_block = 0;
        }
        *buf = &mut std::mem::take(buf)[take..];
    }

    /// Fills `buf` with the next output bytes and advances the position.
    pub fn fill(&mut self, mut buf: &mut [u8]) {
        if buf.is_empty() {
            return;
        }

        if self.position_within_block != 0 {
            self.fill_one_block(&mut buf);
        }

        let full_blocks = buf.len() / BLOCK_LEN;
        let full_blocks_len = full_blocks * BLOCK_LEN;
        if full_blocks > 0 {
            debug_assert_eq!(0, self.position_within_block);
            self.inner.platform.xof_many(
                &self.inner.input_chaining_value,
                &self.inner.block,
                self.inner.block_len,
                self.inner.counter,
                self.inner.flags | ROOT,
                &mut buf[..full_blocks_len],
            );
            self.inner.counter += full_blocks as u64;
            buf = &mut buf[full_blocks_len..];
        }

        if !buf.is_empty() {
            debug_assert!(buf.len() < BLOCK_LEN);
            self.fill_one_block(&mut buf);
            debug_assert!(buf.is_empty());
        }
    }

    /// The current position in the output stream, in bytes.
    pub fn position(&self) -> u64 {
        self.inner.counter * BLOCK_LEN as u64 + self.position_within_block as u64
    }

    /// Moves to `position` bytes into the output stream.
    pub fn set_position(&mut self, position: u64) {
        self.position_within_block = (position % BLOCK_LEN as u64) as u8;
        self.inner.counter = position / BLOCK_LEN as u64;
    }
}

impl fmt::Debug for OutputReader {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("OutputReader")
            .field("position", &self.position())
            .finish()
    }
}

impl io::Read for OutputReader {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.fill(buf);
        Ok(buf.len())
    }
}

impl io::Seek for OutputReader {
    fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
        let max_position = u64::MAX as i128;
        let target_position: i128 = match pos {
            io::SeekFrom::Start(x) => x as i128,
            io::SeekFrom::Current(x) => self.position() as i128 + x as i128,
            io::SeekFrom::End(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "seek from end not supported",
                ));
            }
        };
        if target_position < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start",
            ));
        }
        self.set_position(cmp::min(target_position, max_position) as u64);
        Ok(self.position())
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::{IncrementCounter, Platform, BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, PARENT};
    use std::cell::Cell;

    thread_local! {
        static FORCED: Cell<Option<Platform>> = const { Cell::new(None) };
    }

    pub(super) fn forced() -> Option<Platform> {
        FORCED.with(Cell::get)
    }

    fn platform(name: &str) -> Platform {
        match name {
            "portable" => Platform::Portable,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "sse41" if is_x86_feature_detected!("sse4.1") => Platform::Sse41,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "avx2" if is_x86_feature_detected!("avx2") => Platform::Avx2,
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            "neon" => Platform::Neon,
            _ => panic!("backend {name:?} is not available on this machine"),
        }
    }

    /// Names of the backends this machine can run, portable first.
    pub(crate) fn available_backends() -> Vec<&'static str> {
        #[allow(unused_mut)]
        let mut names = vec!["portable"];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("sse4.1") {
                names.push("sse41");
            }
            if is_x86_feature_detected!("avx2") {
                names.push("avx2");
            }
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        names.push("neon");
        names
    }

    /// Forces the named backend for hashing on the current thread; `None` restores detection.
    pub(crate) fn force_backend(name: Option<&str>) {
        let forced = name.map(platform);
        FORCED.with(|cell| cell.set(forced));
    }

    /// Name of the backend the current thread hashes with.
    pub(crate) fn active_backend() -> &'static str {
        Platform::detect().id()
    }

    /// Runs `compress_in_place` and `compress_xof` of the named backend.
    pub(crate) fn compress(
        name: &str,
        cv: &[u32; 8],
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
    ) -> ([u32; 8], [u8; 64]) {
        let platform = platform(name);
        let mut in_place = *cv;
        platform.compress_in_place(&mut in_place, block, block_len, counter, flags);
        (
            in_place,
            platform.compress_xof(cv, block, block_len, counter, flags),
        )
    }

    /// Runs `hash_many` of the named backend over whole chunks.
    pub(crate) fn hash_many_chunks(
        name: &str,
        inputs: &[&[u8; CHUNK_LEN]],
        key: &[u32; 8],
        counter: u64,
        flags: u8,
        out: &mut [u8],
    ) {
        platform(name).hash_many(
            inputs,
            key,
            counter,
            IncrementCounter::Yes,
            flags,
            CHUNK_START,
            CHUNK_END,
            out,
        );
    }

    /// Runs `hash_many` of the named backend over parent blocks.
    pub(crate) fn hash_many_parents(
        name: &str,
        inputs: &[&[u8; BLOCK_LEN]],
        key: &[u32; 8],
        counter: u64,
        flags: u8,
        out: &mut [u8],
    ) {
        platform(name).hash_many(
            inputs,
            key,
            counter,
            IncrementCounter::No,
            flags | PARENT,
            0,
            0,
            out,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &[u8; KEY_LEN] = b"whats the Elvish word for friend";
    const CONTEXT: &str = "BLAKE3 2019-12-27 16:29:52 test vectors context";
    const VECTORS: &[(usize, &str, &str, &str)] = &[
        (
            0,
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
            "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26",
            "2cc39783c223154fea8dfb7c1b1660f2ac2dcbd1c1de8277b0b0dd39b7e50d7d",
        ),
        (
            1,
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
            "6d7878dfff2f485635d39013278ae14f1454b8c0a3a2d34bc1ab38228a80c95b",
            "b3e2e340a117a499c6cf2398a19ee0d29cca2bb7404c73063382693bf66cb06c",
        ),
        (
            1023,
            "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11",
            "c951ecdf03288d0fcc96ee3413563d8a6d3589547f2c2fb36d9786470f1b9d6e",
            "74a16c1c3d44368a86e1ca6df64be6a2f64cce8f09220787450722d85725dea5",
        ),
        (
            1024,
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            "75c46f6f3d9eb4f55ecaaee480db732e6c2105546f1e675003687c31719c7ba4",
            "7356cd7720d5b66b6d0697eb3177d9f8d73a4a5c5e968896eb6a689684302706",
        ),
        (
            1025,
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
            "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69",
            "effaa245f065fbf82ac186839a249707c3bddf6d3fdda22d1b95a3c970379bcb",
        ),
        (
            5121,
            "628bd2cb2004694adaab7bbd778a25df25c47b9d4155a55f8fbd79f2fe154cff",
            "6ccf1c34753e7a044db80798ecd0782a8f76f33563accaddbfbb2e0ea4b2d024",
            "b07f01e518e702f7ccb44a267e9e112d403a7b3f4883a47ffbed4b48339b3c34",
        ),
        (
            8193,
            "bab6c09cb8ce8cf459261398d2e7aef35700bf488116ceb94a36d0f5f1b7bc3b",
            "954a2a75420c8d6547e3ba5b98d963e6fa6491addc8c023189cc519821b4a1f5",
            "af1e0346e389b17c23200270a64aa4e1ead98c61695d917de7d5b00491c9b0f1",
        ),
        (
            31744,
            "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47",
            "efa53b389ab67c593dba624d898d0f7353ab99e4ac9d42302ee64cbf9939a419",
            "39772aef80e0ebe60596361e45b061e8f417429d529171b6764468c22928e28e",
        ),
        (
            102400,
            "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085",
            "1c35d1a5811083fd7119f5d5d1ba027b4d01c0c6c49fb6ff2cf75393ea5db4a7",
            "4652cff7a3f385a6103b5c260fc1593e13c778dbe608efb092fe7ee69df6e9c6",
        ),
    ];
    const EMPTY_XOF: &str = concat!(
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "e00f03e7b69af26b7faaf09fcd333050338ddfe085b8cc869ca98b206c08243a",
        "26f5487789e8f660afe6c99ef9e0c52b92e7393024a80459cf91f476f9ffdbda",
        "7001c22e159b402631f277ca96f2defdf1078282314e763699a31c5363165421",
        "cce14d",
    );

    fn painted(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn official_vectors_on_every_backend() {
        for backend in test_support::available_backends() {
            test_support::force_backend(Some(backend));
            assert_eq!(test_support::active_backend(), backend);
            for &(len, hash_hex, keyed_hex, derive_hex) in VECTORS {
                let input = painted(len);
                assert_eq!(
                    hash(&input).to_hex().as_str(),
                    hash_hex,
                    "{backend} hash {len}"
                );
                assert_eq!(
                    keyed_hash(KEY, &input).to_string(),
                    keyed_hex,
                    "{backend} keyed {len}"
                );
                assert_eq!(
                    hex(&derive_key(CONTEXT, &input)),
                    derive_hex,
                    "{backend} kdf {len}"
                );
                let mut hasher = Hasher::new();
                for byte in &input {
                    hasher.update(std::slice::from_ref(byte));
                }
                assert_eq!(
                    hasher.finalize().to_string(),
                    hash_hex,
                    "{backend} bytewise {len}"
                );
            }
            let mut xof = [0; 131];
            Hasher::new().finalize_xof().fill(&mut xof);
            assert_eq!(hex(&xof), EMPTY_XOF, "{backend} xof");
        }
        test_support::force_backend(None);
    }
}
