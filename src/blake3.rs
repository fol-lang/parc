//! BLAKE3 hashing, keyed hashing, key derivation and extendable output in pure `std`.
//!
//! The compression backend is selected at runtime: the crate's AVX-512, AVX2,
//! SSE4.1 or SSE2 assembly on x86_64 Linux, AVX2 or SSE4.1 intrinsics on other
//! x86 and x86_64 targets, NEON on little-endian AArch64, and a portable
//! implementation everywhere else.
//! Port of the blake3 crate (CC0-1.0 OR Apache-2.0, Copyright Jack O'Connor and Samuel Neves).

#![allow(dead_code)]

use std::cmp;
use std::fmt;
use std::io;
use std::mem::MaybeUninit;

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

// Stack batch width of the assembly build: 16 inputs, as in the crate.
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
const MAX_SIMD_DEGREE: usize = 16;

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_pointer_width = "64"
    ))
))]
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
    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    Sse2,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse41,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    Avx512,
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
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Sse2 => "SSE2",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 => "SSE41",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Avx2 => "AVX2",
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Avx512 => "AVX512",
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => "NEON",
        })
    }
}

// Binds `$compress` to the platform's single-block compression and evaluates `$body` in each arm.
macro_rules! with_compress_in_place {
    ($platform:expr, $compress:ident => $body:expr) => {
        match $platform {
            Platform::Portable => {
                let $compress = portable::compress_in_place;
                $body
            }
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Sse2 => {
                let $compress = |cv: &mut CVWords, block: &[u8; BLOCK_LEN], len, ctr, fl| unsafe {
                    sse2::compress_in_place(cv, block, len, ctr, fl)
                };
                $body
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 | Platform::Avx2 => {
                let $compress = |cv: &mut CVWords, block: &[u8; BLOCK_LEN], len, ctr, fl| unsafe {
                    sse41::compress_in_place(cv, block, len, ctr, fl)
                };
                $body
            }
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Avx512 => {
                let $compress = |cv: &mut CVWords, block: &[u8; BLOCK_LEN], len, ctr, fl| unsafe {
                    avx512::compress_in_place(cv, block, len, ctr, fl)
                };
                $body
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            Platform::Neon => {
                let $compress = portable::compress_in_place;
                $body
            }
        }
    };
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
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") {
                return Platform::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return Platform::Avx2;
            }
            if is_x86_feature_detected!("sse4.1") {
                return Platform::Sse41;
            }
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            if is_x86_feature_detected!("sse2") {
                return Platform::Sse2;
            }
        }
        FALLBACK_PLATFORM
    }

    fn id(self) -> &'static str {
        match self {
            Platform::Portable => "portable",
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Sse2 => "sse2",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 => "sse41",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Avx2 => "avx2",
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Avx512 => "avx512",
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
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Sse2 => sse2::DEGREE,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 => sse41::DEGREE,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Avx2 => avx2::DEGREE,
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Avx512 => avx512::DEGREE,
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
        with_compress_in_place!(self, f => f(cv, block, block_len, counter, flags))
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
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Sse2 => unsafe { sse2::compress_xof(cv, block, block_len, counter, flags) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Platform::Sse41 | Platform::Avx2 => unsafe {
                sse41::compress_xof(cv, block, block_len, counter, flags)
            },
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Avx512 => unsafe {
                avx512::compress_xof(cv, block, block_len, counter, flags)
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
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Sse2 => unsafe {
                sse2::hash_many(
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
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            Platform::Avx512 => unsafe {
                avx512::hash_many(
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
        if out.is_empty() {
            return;
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_pointer_width = "64"
        ))]
        if self == Platform::Avx512 {
            unsafe { avx512::xof_many(cv, block, block_len, counter, flags, out) };
            return;
        }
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

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_pointer_width = "64"
    ))
))]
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

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_pointer_width = "64"
    ))
))]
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

// x86_64 Linux kernels: the blake3 crate's c/blake3_{sse2,sse41,avx2,avx512}_x86-64_unix.S
// as naked functions. Each module's `Data` static reproduces the rodata layout of its .S file.
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
macro_rules! asm_compress_fns {
    ($in_place:ident, $xof:ident) => {
        #[inline]
        pub(super) unsafe fn compress_in_place(
            cv: &mut CVWords,
            block: &[u8; BLOCK_LEN],
            block_len: u8,
            counter: u64,
            flags: u8,
        ) {
            unsafe { $in_place(cv.as_mut_ptr(), block.as_ptr(), block_len, counter, flags) }
        }

        #[inline]
        pub(super) unsafe fn compress_xof(
            cv: &CVWords,
            block: &[u8; BLOCK_LEN],
            block_len: u8,
            counter: u64,
            flags: u8,
        ) -> [u8; 64] {
            let mut out = [0u8; 64];
            unsafe {
                $xof(
                    cv.as_ptr(),
                    block.as_ptr(),
                    block_len,
                    counter,
                    flags,
                    out.as_mut_ptr(),
                )
            };
            out
        }
    };
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
macro_rules! asm_hash_many_fn {
    ($hash_many:ident) => {
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn hash_many<const N: usize>(
            inputs: &[&[u8; N]],
            key: &CVWords,
            counter: u64,
            increment_counter: IncrementCounter,
            flags: u8,
            flags_start: u8,
            flags_end: u8,
            out: &mut [u8],
        ) {
            assert!(out.len() >= inputs.len() * OUT_LEN);
            unsafe {
                $hash_many(
                    inputs.as_ptr() as *const *const u8,
                    inputs.len(),
                    N / BLOCK_LEN,
                    key.as_ptr(),
                    counter,
                    increment_counter.yes(),
                    flags,
                    flags_start,
                    flags_end,
                    out.as_mut_ptr(),
                )
            }
        }
    };
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod sse2 {
    use super::{CVWords, IncrementCounter, BLOCK_LEN, IV, OUT_LEN};
    use std::arch::naked_asm;
    use std::mem::offset_of;

    pub(super) const DEGREE: usize = 4;

    #[repr(C, align(64))]
    struct Data {
        blake3_iv: [u32; 4],
        add0: [u32; 4],
        add1: [u32; 4],
        blake3_iv_0: [u32; 4],
        blake3_iv_1: [u32; 4],
        blake3_iv_2: [u32; 4],
        blake3_iv_3: [u32; 4],
        blake3_block_len: [u32; 4],
        cmp_msb_mask: [u32; 4],
        pblendw_0x33_mask: [u32; 4],
        pblendw_0xcc_mask: [u32; 4],
        pblendw_0x3f_mask: [u32; 4],
        pblendw_0xc0_mask: [u32; 4],
    }

    static DATA: Data = Data {
        blake3_iv: [IV[0], IV[1], IV[2], IV[3]],
        add0: [0, 1, 2, 3],
        add1: [4; 4],
        blake3_iv_0: [IV[0]; 4],
        blake3_iv_1: [IV[1]; 4],
        blake3_iv_2: [IV[2]; 4],
        blake3_iv_3: [IV[3]; 4],
        blake3_block_len: [BLOCK_LEN as u32; 4],
        cmp_msb_mask: [0x80000000; 4],
        pblendw_0x33_mask: [0xFFFFFFFF, 0, 0xFFFFFFFF, 0],
        pblendw_0xcc_mask: [0, 0xFFFFFFFF, 0, 0xFFFFFFFF],
        pblendw_0x3f_mask: [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0],
        pblendw_0xc0_mask: [0, 0, 0, 0xFFFFFFFF],
    };

    asm_compress_fns!(blake3_compress_in_place_sse2, blake3_compress_xof_sse2);
    asm_hash_many_fn!(blake3_hash_many_sse2);

    #[allow(clippy::too_many_arguments)]
    #[unsafe(naked)]
    unsafe extern "C" fn blake3_hash_many_sse2(
        inputs: *const *const u8,
        num_inputs: usize,
        blocks: usize,
        key: *const u32,
        counter: u64,
        increment_counter: bool,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: *mut u8,
    ) {
        naked_asm!(
            r#"
        .p2align  6
        push    r15
        push    r14
        push    r13
        push    r12
        push    rbx
        push    rbp
        mov     rbp, rsp
        sub     rsp, 360
        and     rsp, 0xFFFFFFFFFFFFFFC0
        neg     r9d
        movd    xmm0, r9d
        pshufd  xmm0, xmm0, 0x00
        movdqa  xmmword ptr [rsp+0x130], xmm0
        movdqa  xmm1, xmm0
        pand    xmm1, xmmword ptr [{DATA}+{ADD0}+rip]
        pand    xmm0, xmmword ptr [{DATA}+{ADD1}+rip]
        movdqa  xmmword ptr [rsp+0x150], xmm0
        movd    xmm0, r8d
        pshufd  xmm0, xmm0, 0x00
        paddd   xmm0, xmm1
        movdqa  xmmword ptr [rsp+0x110], xmm0
        pxor    xmm0, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pxor    xmm1, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pcmpgtd xmm1, xmm0
        shr     r8, 32
        movd    xmm2, r8d
        pshufd  xmm2, xmm2, 0x00
        psubd   xmm2, xmm1
        movdqa  xmmword ptr [rsp+0x120], xmm2
        mov     rbx, qword ptr [rbp+0x50]
        mov     r15, rdx
        shl     r15, 6
        movzx   r13d, byte ptr [rbp+0x38]
        movzx   r12d, byte ptr [rbp+0x48]
        cmp     rsi, 4
        jc      3f
2:
        movdqu  xmm3, xmmword ptr [rcx]
        pshufd  xmm0, xmm3, 0x00
        pshufd  xmm1, xmm3, 0x55
        pshufd  xmm2, xmm3, 0xAA
        pshufd  xmm3, xmm3, 0xFF
        movdqu  xmm7, xmmword ptr [rcx+0x10]
        pshufd  xmm4, xmm7, 0x00
        pshufd  xmm5, xmm7, 0x55
        pshufd  xmm6, xmm7, 0xAA
        pshufd  xmm7, xmm7, 0xFF
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
9:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        movdqu  xmm8, xmmword ptr [r8+rdx-0x40]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x40]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x40]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x40]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp], xmm8
        movdqa  xmmword ptr [rsp+0x10], xmm9
        movdqa  xmmword ptr [rsp+0x20], xmm12
        movdqa  xmmword ptr [rsp+0x30], xmm13
        movdqu  xmm8, xmmword ptr [r8+rdx-0x30]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x30]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x30]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x30]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp+0x40], xmm8
        movdqa  xmmword ptr [rsp+0x50], xmm9
        movdqa  xmmword ptr [rsp+0x60], xmm12
        movdqa  xmmword ptr [rsp+0x70], xmm13
        movdqu  xmm8, xmmword ptr [r8+rdx-0x20]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x20]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x20]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x20]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp+0x80], xmm8
        movdqa  xmmword ptr [rsp+0x90], xmm9
        movdqa  xmmword ptr [rsp+0xA0], xmm12
        movdqa  xmmword ptr [rsp+0xB0], xmm13
        movdqu  xmm8, xmmword ptr [r8+rdx-0x10]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x10]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x10]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x10]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp+0xC0], xmm8
        movdqa  xmmword ptr [rsp+0xD0], xmm9
        movdqa  xmmword ptr [rsp+0xE0], xmm12
        movdqa  xmmword ptr [rsp+0xF0], xmm13
        movdqa  xmm9, xmmword ptr [{DATA}+{BLAKE3_IV_1}+rip]
        movdqa  xmm10, xmmword ptr [{DATA}+{BLAKE3_IV_2}+rip]
        movdqa  xmm11, xmmword ptr [{DATA}+{BLAKE3_IV_3}+rip]
        movdqa  xmm12, xmmword ptr [rsp+0x110]
        movdqa  xmm13, xmmword ptr [rsp+0x120]
        movdqa  xmm14, xmmword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip]
        movd    xmm15, eax
        pshufd  xmm15, xmm15, 0x00
        prefetcht0 [r8+rdx+0x80]
        prefetcht0 [r9+rdx+0x80]
        prefetcht0 [r10+rdx+0x80]
        prefetcht0 [r11+rdx+0x80]
        paddd   xmm0, xmmword ptr [rsp]
        paddd   xmm1, xmmword ptr [rsp+0x20]
        paddd   xmm2, xmmword ptr [rsp+0x40]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        movdqa  xmm8, xmmword ptr [{DATA}+{BLAKE3_IV_0}+rip]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x10]
        paddd   xmm1, xmmword ptr [rsp+0x30]
        paddd   xmm2, xmmword ptr [rsp+0x50]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x80]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp+0xC0]
        paddd   xmm3, xmmword ptr [rsp+0xE0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x90]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0xD0]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x20]
        paddd   xmm1, xmmword ptr [rsp+0x30]
        paddd   xmm2, xmmword ptr [rsp+0x70]
        paddd   xmm3, xmmword ptr [rsp+0x40]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x60]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp]
        paddd   xmm3, xmmword ptr [rsp+0xD0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x10]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0x90]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xB0]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp+0xE0]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x30]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp+0xD0]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x40]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0x20]
        paddd   xmm3, xmmword ptr [rsp+0xE0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x60]
        paddd   xmm1, xmmword ptr [rsp+0x90]
        paddd   xmm2, xmmword ptr [rsp+0xB0]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x50]
        paddd   xmm1, xmmword ptr [rsp]
        paddd   xmm2, xmmword ptr [rsp+0xF0]
        paddd   xmm3, xmmword ptr [rsp+0x10]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xA0]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0xE0]
        paddd   xmm3, xmmword ptr [rsp+0xD0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x70]
        paddd   xmm1, xmmword ptr [rsp+0x90]
        paddd   xmm2, xmmword ptr [rsp+0x30]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x40]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0x50]
        paddd   xmm3, xmmword ptr [rsp+0x10]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp]
        paddd   xmm1, xmmword ptr [rsp+0x20]
        paddd   xmm2, xmmword ptr [rsp+0x80]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xC0]
        paddd   xmm1, xmmword ptr [rsp+0x90]
        paddd   xmm2, xmmword ptr [rsp+0xF0]
        paddd   xmm3, xmmword ptr [rsp+0xE0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xD0]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0xA0]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x70]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x20]
        paddd   xmm1, xmmword ptr [rsp+0x30]
        paddd   xmm2, xmmword ptr [rsp+0x10]
        paddd   xmm3, xmmword ptr [rsp+0x40]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x90]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0x80]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xE0]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp+0xC0]
        paddd   xmm3, xmmword ptr [rsp+0x10]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xD0]
        paddd   xmm1, xmmword ptr [rsp]
        paddd   xmm2, xmmword ptr [rsp+0x20]
        paddd   xmm3, xmmword ptr [rsp+0x40]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x30]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp+0x60]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xB0]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp+0x10]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xF0]
        paddd   xmm1, xmmword ptr [rsp]
        paddd   xmm2, xmmword ptr [rsp+0x90]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xE0]
        paddd   xmm1, xmmword ptr [rsp+0x20]
        paddd   xmm2, xmmword ptr [rsp+0x30]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        pshuflw xmm15, xmm15, 0xB1
        pshufhw xmm15, xmm15, 0xB1
        pshuflw xmm12, xmm12, 0xB1
        pshufhw xmm12, xmm12, 0xB1
        pshuflw xmm13, xmm13, 0xB1
        pshufhw xmm13, xmm13, 0xB1
        pshuflw xmm14, xmm14, 0xB1
        pshufhw xmm14, xmm14, 0xB1
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xA0]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0x40]
        paddd   xmm3, xmmword ptr [rsp+0xD0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmm15
        psrld   xmm15, 8
        pslld   xmm8, 24
        pxor    xmm15, xmm8
        movdqa  xmm8, xmm12
        psrld   xmm12, 8
        pslld   xmm8, 24
        pxor    xmm12, xmm8
        movdqa  xmm8, xmm13
        psrld   xmm13, 8
        pslld   xmm8, 24
        pxor    xmm13, xmm8
        movdqa  xmm8, xmm14
        psrld   xmm14, 8
        pslld   xmm8, 24
        pxor    xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        pxor    xmm0, xmm8
        pxor    xmm1, xmm9
        pxor    xmm2, xmm10
        pxor    xmm3, xmm11
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        pxor    xmm4, xmm12
        pxor    xmm5, xmm13
        pxor    xmm6, xmm14
        pxor    xmm7, xmm15
        mov     eax, r13d
        jne     9b
        movdqa  xmm9, xmm0
        punpckldq xmm0, xmm1
        punpckhdq xmm9, xmm1
        movdqa  xmm11, xmm2
        punpckldq xmm2, xmm3
        punpckhdq xmm11, xmm3
        movdqa  xmm1, xmm0
        punpcklqdq xmm0, xmm2
        punpckhqdq xmm1, xmm2
        movdqa  xmm3, xmm9
        punpcklqdq xmm9, xmm11
        punpckhqdq xmm3, xmm11
        movdqu  xmmword ptr [rbx], xmm0
        movdqu  xmmword ptr [rbx+0x20], xmm1
        movdqu  xmmword ptr [rbx+0x40], xmm9
        movdqu  xmmword ptr [rbx+0x60], xmm3
        movdqa  xmm9, xmm4
        punpckldq xmm4, xmm5
        punpckhdq xmm9, xmm5
        movdqa  xmm11, xmm6
        punpckldq xmm6, xmm7
        punpckhdq xmm11, xmm7
        movdqa  xmm5, xmm4
        punpcklqdq xmm4, xmm6
        punpckhqdq xmm5, xmm6
        movdqa  xmm7, xmm9
        punpcklqdq xmm9, xmm11
        punpckhqdq xmm7, xmm11
        movdqu  xmmword ptr [rbx+0x10], xmm4
        movdqu  xmmword ptr [rbx+0x30], xmm5
        movdqu  xmmword ptr [rbx+0x50], xmm9
        movdqu  xmmword ptr [rbx+0x70], xmm7
        movdqa  xmm1, xmmword ptr [rsp+0x110]
        movdqa  xmm0, xmm1
        paddd   xmm1, xmmword ptr [rsp+0x150]
        movdqa  xmmword ptr [rsp+0x110], xmm1
        pxor    xmm0, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pxor    xmm1, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pcmpgtd xmm0, xmm1
        movdqa  xmm1, xmmword ptr [rsp+0x120]
        psubd   xmm1, xmm0
        movdqa  xmmword ptr [rsp+0x120], xmm1
        add     rbx, 128
        add     rdi, 32
        sub     rsi, 4
        cmp     rsi, 4
        jnc     2b
        test    rsi, rsi
        jnz     3f
4:
        mov     rsp, rbp
        pop     rbp
        pop     rbx
        pop     r12
        pop     r13
        pop     r14
        pop     r15
        ret
.p2align 5
3:
        test    esi, 0x2
        je      3f
        movups  xmm0, xmmword ptr [rcx]
        movups  xmm1, xmmword ptr [rcx+0x10]
        movaps  xmm8, xmm0
        movaps  xmm9, xmm1
        movd    xmm13, dword ptr [rsp+0x110]
        movd    xmm14, dword ptr [rsp+0x120]
        punpckldq xmm13, xmm14
        movaps  xmmword ptr [rsp], xmm13
        movd    xmm14, dword ptr [rsp+0x114]
        movd    xmm13, dword ptr [rsp+0x124]
        punpckldq xmm14, xmm13
        movaps  xmmword ptr [rsp+0x10], xmm14
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        movaps  xmm10, xmm2
        movups  xmm4, xmmword ptr [r8+rdx-0x40]
        movups  xmm5, xmmword ptr [r8+rdx-0x30]
        movaps  xmm3, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm3, xmm5, 221
        movaps  xmm5, xmm3
        movups  xmm6, xmmword ptr [r8+rdx-0x20]
        movups  xmm7, xmmword ptr [r8+rdx-0x10]
        movaps  xmm3, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm3, xmm7, 221
        pshufd  xmm7, xmm3, 0x93
        movups  xmm12, xmmword ptr [r9+rdx-0x40]
        movups  xmm13, xmmword ptr [r9+rdx-0x30]
        movaps  xmm11, xmm12
        shufps  xmm12, xmm13, 136
        shufps  xmm11, xmm13, 221
        movaps  xmm13, xmm11
        movups  xmm14, xmmword ptr [r9+rdx-0x20]
        movups  xmm15, xmmword ptr [r9+rdx-0x10]
        movaps  xmm11, xmm14
        shufps  xmm14, xmm15, 136
        pshufd  xmm14, xmm14, 0x93
        shufps  xmm11, xmm15, 221
        pshufd  xmm15, xmm11, 0x93
        shl     rax, 0x20
        or      rax, 0x40
        movq    xmm3, rax
        movdqa  xmmword ptr [rsp+0x20], xmm3
        movaps  xmm3, xmmword ptr [rsp]
        movaps  xmm11, xmmword ptr [rsp+0x10]
        punpcklqdq xmm3, xmmword ptr [rsp+0x20]
        punpcklqdq xmm11, xmmword ptr [rsp+0x20]
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm8, xmm12
        movaps  xmmword ptr [rsp+0x20], xmm4
        movaps  xmmword ptr [rsp+0x30], xmm12
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        pshuflw xmm11, xmm11, 0xB1
        pshufhw xmm11, xmm11, 0xB1
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 20
        psrld   xmm4, 12
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 20
        psrld   xmm4, 12
        por     xmm9, xmm4
        paddd   xmm0, xmm5
        paddd   xmm8, xmm13
        movaps  xmmword ptr [rsp+0x40], xmm5
        movaps  xmmword ptr [rsp+0x50], xmm13
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        movdqa  xmm13, xmm3
        psrld   xmm3, 8
        pslld   xmm13, 24
        pxor    xmm3, xmm13
        movdqa  xmm13, xmm11
        psrld   xmm11, 8
        pslld   xmm13, 24
        pxor    xmm11, xmm13
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 25
        psrld   xmm4, 7
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 25
        psrld   xmm4, 7
        por     xmm9, xmm4
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm8, xmm8, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm11, xmm11, 0x4E
        pshufd  xmm2, xmm2, 0x39
        pshufd  xmm10, xmm10, 0x39
        paddd   xmm0, xmm6
        paddd   xmm8, xmm14
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        pshuflw xmm11, xmm11, 0xB1
        pshufhw xmm11, xmm11, 0xB1
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 20
        psrld   xmm4, 12
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 20
        psrld   xmm4, 12
        por     xmm9, xmm4
        paddd   xmm0, xmm7
        paddd   xmm8, xmm15
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        movdqa  xmm13, xmm3
        psrld   xmm3, 8
        pslld   xmm13, 24
        pxor    xmm3, xmm13
        movdqa  xmm13, xmm11
        psrld   xmm11, 8
        pslld   xmm13, 24
        pxor    xmm11, xmm13
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 25
        psrld   xmm4, 7
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 25
        psrld   xmm4, 7
        por     xmm9, xmm4
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm8, xmm8, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm11, xmm11, 0x4E
        pshufd  xmm2, xmm2, 0x93
        pshufd  xmm10, xmm10, 0x93
        dec     al
        je      9f
        movdqa  xmm12, xmmword ptr [rsp+0x20]
        movdqa  xmm5, xmmword ptr [rsp+0x40]
        pshufd  xmm13, xmm12, 0x0F
        shufps  xmm12, xmm5, 214
        pshufd  xmm4, xmm12, 0x39
        movdqa  xmm12, xmm6
        shufps  xmm12, xmm7, 250
        pand    xmm13, xmmword ptr [{DATA}+{PBLENDW_0x33_MASK}+rip]
        pand    xmm12, xmmword ptr [{DATA}+{PBLENDW_0xCC_MASK}+rip]
        por     xmm13, xmm12
        movdqa  xmmword ptr [rsp+0x20], xmm13
        movdqa  xmm12, xmm7
        punpcklqdq xmm12, xmm5
        movdqa  xmm13, xmm6
        pand    xmm12, xmmword ptr [{DATA}+{PBLENDW_0x3F_MASK}+rip]
        pand    xmm13, xmmword ptr [{DATA}+{PBLENDW_0xC0_MASK}+rip]
        por     xmm12, xmm13
        pshufd  xmm12, xmm12, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmmword ptr [rsp+0x40], xmm12
        movdqa  xmm5, xmmword ptr [rsp+0x30]
        movdqa  xmm13, xmmword ptr [rsp+0x50]
        pshufd  xmm6, xmm5, 0x0F
        shufps  xmm5, xmm13, 214
        pshufd  xmm12, xmm5, 0x39
        movdqa  xmm5, xmm14
        shufps  xmm5, xmm15, 250
        pand    xmm6, xmmword ptr [{DATA}+{PBLENDW_0x33_MASK}+rip]
        pand    xmm5, xmmword ptr [{DATA}+{PBLENDW_0xCC_MASK}+rip]
        por     xmm6, xmm5
        movdqa  xmm5, xmm15
        punpcklqdq xmm5, xmm13
        movdqa  xmmword ptr [rsp+0x30], xmm2
        movdqa  xmm2, xmm14
        pand    xmm5, xmmword ptr [{DATA}+{PBLENDW_0x3F_MASK}+rip]
        pand    xmm2, xmmword ptr [{DATA}+{PBLENDW_0xC0_MASK}+rip]
        por     xmm5, xmm2
        movdqa  xmm2, xmmword ptr [rsp+0x30]
        pshufd  xmm5, xmm5, 0x78
        punpckhdq xmm13, xmm15
        punpckldq xmm14, xmm13
        pshufd  xmm15, xmm14, 0x1E
        movdqa  xmm13, xmm6
        movdqa  xmm14, xmm5
        movdqa  xmm5, xmmword ptr [rsp+0x20]
        movdqa  xmm6, xmmword ptr [rsp+0x40]
        jmp     9b
9:
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        pxor    xmm8, xmm10
        pxor    xmm9, xmm11
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        movups  xmmword ptr [rbx], xmm0
        movups  xmmword ptr [rbx+0x10], xmm1
        movups  xmmword ptr [rbx+0x20], xmm8
        movups  xmmword ptr [rbx+0x30], xmm9
        mov     eax, dword ptr [rsp+0x130]
        neg     eax
        mov    r10d, dword ptr [rsp+0x110+8*rax]
        mov    r11d, dword ptr [rsp+0x120+8*rax]
        mov dword ptr [rsp+0x110], r10d
        mov dword ptr [rsp+0x120], r11d
        add     rdi, 16
        add     rbx, 64
        sub     rsi, 2
3:
        test    esi, 0x1
        je      4b
        movups  xmm0, xmmword ptr [rcx]
        movups  xmm1, xmmword ptr [rcx+0x10]
        movd    xmm13, dword ptr [rsp+0x110]
        movd    xmm14, dword ptr [rsp+0x120]
        punpckldq xmm13, xmm14
        mov     r8, qword ptr [rdi]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        shl     rax, 32
        or      rax, 64
        movq    xmm12, rax
        movdqa  xmm3, xmm13
        punpcklqdq xmm3, xmm12
        movups  xmm4, xmmword ptr [r8+rdx-0x40]
        movups  xmm5, xmmword ptr [r8+rdx-0x30]
        movaps  xmm8, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm8, xmm5, 221
        movaps  xmm5, xmm8
        movups  xmm6, xmmword ptr [r8+rdx-0x20]
        movups  xmm7, xmmword ptr [r8+rdx-0x10]
        movaps  xmm8, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm8, xmm7, 221
        pshufd  xmm7, xmm8, 0x93
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm5
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        movdqa  xmm14, xmm3
        psrld   xmm3, 8
        pslld   xmm14, 24
        pxor    xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x39
        paddd   xmm0, xmm6
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm7
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        movdqa  xmm14, xmm3
        psrld   xmm3, 8
        pslld   xmm14, 24
        pxor    xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x93
        dec     al
        jz      9f
        movdqa  xmm8, xmm4
        shufps  xmm8, xmm5, 214
        pshufd  xmm9, xmm4, 0x0F
        pshufd  xmm4, xmm8, 0x39
        movdqa  xmm8, xmm6
        shufps  xmm8, xmm7, 250
        pand    xmm9, xmmword ptr [{DATA}+{PBLENDW_0x33_MASK}+rip]
        pand    xmm8, xmmword ptr [{DATA}+{PBLENDW_0xCC_MASK}+rip]
        por     xmm9, xmm8
        movdqa  xmm8, xmm7
        punpcklqdq xmm8, xmm5
        movdqa  xmm10, xmm6
        pand    xmm8, xmmword ptr [{DATA}+{PBLENDW_0x3F_MASK}+rip]
        pand    xmm10, xmmword ptr [{DATA}+{PBLENDW_0xC0_MASK}+rip]
        por     xmm8, xmm10
        pshufd  xmm8, xmm8, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmm5, xmm9
        movdqa  xmm6, xmm8
        jmp     9b
9:
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        movups  xmmword ptr [rbx], xmm0
        movups  xmmword ptr [rbx+0x10], xmm1
        jmp     4b
"#,
            DATA = sym DATA,
            ADD0 = const offset_of!(Data, add0),
            ADD1 = const offset_of!(Data, add1),
            CMP_MSB_MASK = const offset_of!(Data, cmp_msb_mask),
            BLAKE3_IV_1 = const offset_of!(Data, blake3_iv_1),
            BLAKE3_IV_2 = const offset_of!(Data, blake3_iv_2),
            BLAKE3_IV_3 = const offset_of!(Data, blake3_iv_3),
            BLAKE3_BLOCK_LEN = const offset_of!(Data, blake3_block_len),
            BLAKE3_IV_0 = const offset_of!(Data, blake3_iv_0),
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
            PBLENDW_0x33_MASK = const offset_of!(Data, pblendw_0x33_mask),
            PBLENDW_0xCC_MASK = const offset_of!(Data, pblendw_0xcc_mask),
            PBLENDW_0x3F_MASK = const offset_of!(Data, pblendw_0x3f_mask),
            PBLENDW_0xC0_MASK = const offset_of!(Data, pblendw_0xc0_mask),
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn blake3_compress_in_place_sse2(
        cv: *mut u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
    ) {
        naked_asm!(
            r#"
.p2align 6
        movups  xmm0, xmmword ptr [rdi]
        movups  xmm1, xmmword ptr [rdi+0x10]
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        shl     r8, 32
        add     rdx, r8
        movq    xmm3, rcx
        movq    xmm4, rdx
        punpcklqdq xmm3, xmm4
        movups  xmm4, xmmword ptr [rsi]
        movups  xmm5, xmmword ptr [rsi+0x10]
        movaps  xmm8, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm8, xmm5, 221
        movaps  xmm5, xmm8
        movups  xmm6, xmmword ptr [rsi+0x20]
        movups  xmm7, xmmword ptr [rsi+0x30]
        movaps  xmm8, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm8, xmm7, 221
        pshufd  xmm7, xmm8, 0x93
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm5
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        movdqa  xmm14, xmm3
        psrld   xmm3, 8
        pslld   xmm14, 24
        pxor    xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x39
        paddd   xmm0, xmm6
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm7
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        movdqa  xmm14, xmm3
        psrld   xmm3, 8
        pslld   xmm14, 24
        pxor    xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x93
        dec     al
        jz      9f
        movdqa  xmm8, xmm4
        shufps  xmm8, xmm5, 214
        pshufd  xmm9, xmm4, 0x0F
        pshufd  xmm4, xmm8, 0x39
        movdqa  xmm8, xmm6
        shufps  xmm8, xmm7, 250
        pand    xmm9, xmmword ptr [{DATA}+{PBLENDW_0x33_MASK}+rip]
        pand    xmm8, xmmword ptr [{DATA}+{PBLENDW_0xCC_MASK}+rip]
        por     xmm9, xmm8
        movdqa  xmm8, xmm7
        punpcklqdq xmm8, xmm5
        movdqa  xmm10, xmm6
        pand    xmm8, xmmword ptr [{DATA}+{PBLENDW_0x3F_MASK}+rip]
        pand    xmm10, xmmword ptr [{DATA}+{PBLENDW_0xC0_MASK}+rip]
        por     xmm8, xmm10
        pshufd  xmm8, xmm8, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmm5, xmm9
        movdqa  xmm6, xmm8
        jmp     9b
9:
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        movups  xmmword ptr [rdi], xmm0
        movups  xmmword ptr [rdi+0x10], xmm1
        ret
"#,
            DATA = sym DATA,
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
            PBLENDW_0x33_MASK = const offset_of!(Data, pblendw_0x33_mask),
            PBLENDW_0xCC_MASK = const offset_of!(Data, pblendw_0xcc_mask),
            PBLENDW_0x3F_MASK = const offset_of!(Data, pblendw_0x3f_mask),
            PBLENDW_0xC0_MASK = const offset_of!(Data, pblendw_0xc0_mask),
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn blake3_compress_xof_sse2(
        cv: *const u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
        out: *mut u8,
    ) {
        naked_asm!(
            r#"
.p2align 6
        movups  xmm0, xmmword ptr [rdi]
        movups  xmm1, xmmword ptr [rdi+0x10]
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        movzx   eax, r8b
        movzx   edx, dl
        shl     rax, 32
        add     rdx, rax
        movq    xmm3, rcx
        movq    xmm4, rdx
        punpcklqdq xmm3, xmm4
        movups  xmm4, xmmword ptr [rsi]
        movups  xmm5, xmmword ptr [rsi+0x10]
        movaps  xmm8, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm8, xmm5, 221
        movaps  xmm5, xmm8
        movups  xmm6, xmmword ptr [rsi+0x20]
        movups  xmm7, xmmword ptr [rsi+0x30]
        movaps  xmm8, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm8, xmm7, 221
        pshufd  xmm7, xmm8, 0x93
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm5
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        movdqa  xmm14, xmm3
        psrld   xmm3, 8
        pslld   xmm14, 24
        pxor    xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x39
        paddd   xmm0, xmm6
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshuflw xmm3, xmm3, 0xB1
        pshufhw xmm3, xmm3, 0xB1
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm7
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        movdqa  xmm14, xmm3
        psrld   xmm3, 8
        pslld   xmm14, 24
        pxor    xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x93
        dec     al
        jz      9f
        movdqa  xmm8, xmm4
        shufps  xmm8, xmm5, 214
        pshufd  xmm9, xmm4, 0x0F
        pshufd  xmm4, xmm8, 0x39
        movdqa  xmm8, xmm6
        shufps  xmm8, xmm7, 250
        pand    xmm9, xmmword ptr [{DATA}+{PBLENDW_0x33_MASK}+rip]
        pand    xmm8, xmmword ptr [{DATA}+{PBLENDW_0xCC_MASK}+rip]
        por     xmm9, xmm8
        movdqa  xmm8, xmm7
        punpcklqdq xmm8, xmm5
        movdqa  xmm10, xmm6
        pand    xmm8, xmmword ptr [{DATA}+{PBLENDW_0x3F_MASK}+rip]
        pand    xmm10, xmmword ptr [{DATA}+{PBLENDW_0xC0_MASK}+rip]
        por     xmm8, xmm10
        pshufd  xmm8, xmm8, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmm5, xmm9
        movdqa  xmm6, xmm8
        jmp     9b
9:
        movdqu  xmm4, xmmword ptr [rdi]
        movdqu  xmm5, xmmword ptr [rdi+0x10]
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        pxor    xmm2, xmm4
        pxor    xmm3, xmm5
        movups  xmmword ptr [r9], xmm0
        movups  xmmword ptr [r9+0x10], xmm1
        movups  xmmword ptr [r9+0x20], xmm2
        movups  xmmword ptr [r9+0x30], xmm3
        ret
"#,
            DATA = sym DATA,
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
            PBLENDW_0x33_MASK = const offset_of!(Data, pblendw_0x33_mask),
            PBLENDW_0xCC_MASK = const offset_of!(Data, pblendw_0xcc_mask),
            PBLENDW_0x3F_MASK = const offset_of!(Data, pblendw_0x3f_mask),
            PBLENDW_0xC0_MASK = const offset_of!(Data, pblendw_0xc0_mask),
        )
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod sse41 {
    use super::{CVWords, IncrementCounter, BLOCK_LEN, IV, OUT_LEN};
    use std::arch::naked_asm;
    use std::mem::offset_of;

    pub(super) const DEGREE: usize = 4;

    #[repr(C, align(64))]
    struct Data {
        blake3_iv: [u32; 4],
        rot16: [u8; 16],
        rot8: [u8; 16],
        add0: [u32; 4],
        add1: [u32; 4],
        blake3_iv_0: [u32; 4],
        blake3_iv_1: [u32; 4],
        blake3_iv_2: [u32; 4],
        blake3_iv_3: [u32; 4],
        blake3_block_len: [u32; 4],
        cmp_msb_mask: [u32; 4],
    }

    static DATA: Data = Data {
        blake3_iv: [IV[0], IV[1], IV[2], IV[3]],
        rot16: [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13],
        rot8: [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12],
        add0: [0, 1, 2, 3],
        add1: [4; 4],
        blake3_iv_0: [IV[0]; 4],
        blake3_iv_1: [IV[1]; 4],
        blake3_iv_2: [IV[2]; 4],
        blake3_iv_3: [IV[3]; 4],
        blake3_block_len: [BLOCK_LEN as u32; 4],
        cmp_msb_mask: [0x80000000; 4],
    };

    asm_compress_fns!(blake3_compress_in_place_sse41, blake3_compress_xof_sse41);
    asm_hash_many_fn!(blake3_hash_many_sse41);

    #[allow(clippy::too_many_arguments)]
    #[unsafe(naked)]
    unsafe extern "C" fn blake3_hash_many_sse41(
        inputs: *const *const u8,
        num_inputs: usize,
        blocks: usize,
        key: *const u32,
        counter: u64,
        increment_counter: bool,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: *mut u8,
    ) {
        naked_asm!(
            r#"
        .p2align  6
        push    r15
        push    r14
        push    r13
        push    r12
        push    rbx
        push    rbp
        mov     rbp, rsp
        sub     rsp, 360
        and     rsp, 0xFFFFFFFFFFFFFFC0
        neg     r9d
        movd    xmm0, r9d
        pshufd  xmm0, xmm0, 0x00
        movdqa  xmmword ptr [rsp+0x130], xmm0
        movdqa  xmm1, xmm0
        pand    xmm1, xmmword ptr [{DATA}+{ADD0}+rip]
        pand    xmm0, xmmword ptr [{DATA}+{ADD1}+rip]
        movdqa  xmmword ptr [rsp+0x150], xmm0
        movd    xmm0, r8d
        pshufd  xmm0, xmm0, 0x00
        paddd   xmm0, xmm1
        movdqa  xmmword ptr [rsp+0x110], xmm0
        pxor    xmm0, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pxor    xmm1, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pcmpgtd xmm1, xmm0
        shr     r8, 32
        movd    xmm2, r8d
        pshufd  xmm2, xmm2, 0x00
        psubd   xmm2, xmm1
        movdqa  xmmword ptr [rsp+0x120], xmm2
        mov     rbx, qword ptr [rbp+0x50]
        mov     r15, rdx
        shl     r15, 6
        movzx   r13d, byte ptr [rbp+0x38]
        movzx   r12d, byte ptr [rbp+0x48]
        cmp     rsi, 4
        jc      3f
2:
        movdqu  xmm3, xmmword ptr [rcx]
        pshufd  xmm0, xmm3, 0x00
        pshufd  xmm1, xmm3, 0x55
        pshufd  xmm2, xmm3, 0xAA
        pshufd  xmm3, xmm3, 0xFF
        movdqu  xmm7, xmmword ptr [rcx+0x10]
        pshufd  xmm4, xmm7, 0x00
        pshufd  xmm5, xmm7, 0x55
        pshufd  xmm6, xmm7, 0xAA
        pshufd  xmm7, xmm7, 0xFF
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
9:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        movdqu  xmm8, xmmword ptr [r8+rdx-0x40]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x40]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x40]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x40]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp], xmm8
        movdqa  xmmword ptr [rsp+0x10], xmm9
        movdqa  xmmword ptr [rsp+0x20], xmm12
        movdqa  xmmword ptr [rsp+0x30], xmm13
        movdqu  xmm8, xmmword ptr [r8+rdx-0x30]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x30]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x30]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x30]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp+0x40], xmm8
        movdqa  xmmword ptr [rsp+0x50], xmm9
        movdqa  xmmword ptr [rsp+0x60], xmm12
        movdqa  xmmword ptr [rsp+0x70], xmm13
        movdqu  xmm8, xmmword ptr [r8+rdx-0x20]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x20]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x20]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x20]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp+0x80], xmm8
        movdqa  xmmword ptr [rsp+0x90], xmm9
        movdqa  xmmword ptr [rsp+0xA0], xmm12
        movdqa  xmmword ptr [rsp+0xB0], xmm13
        movdqu  xmm8, xmmword ptr [r8+rdx-0x10]
        movdqu  xmm9, xmmword ptr [r9+rdx-0x10]
        movdqu  xmm10, xmmword ptr [r10+rdx-0x10]
        movdqu  xmm11, xmmword ptr [r11+rdx-0x10]
        movdqa  xmm12, xmm8
        punpckldq xmm8, xmm9
        punpckhdq xmm12, xmm9
        movdqa  xmm14, xmm10
        punpckldq xmm10, xmm11
        punpckhdq xmm14, xmm11
        movdqa  xmm9, xmm8
        punpcklqdq xmm8, xmm10
        punpckhqdq xmm9, xmm10
        movdqa  xmm13, xmm12
        punpcklqdq xmm12, xmm14
        punpckhqdq xmm13, xmm14
        movdqa  xmmword ptr [rsp+0xC0], xmm8
        movdqa  xmmword ptr [rsp+0xD0], xmm9
        movdqa  xmmword ptr [rsp+0xE0], xmm12
        movdqa  xmmword ptr [rsp+0xF0], xmm13
        movdqa  xmm9, xmmword ptr [{DATA}+{BLAKE3_IV_1}+rip]
        movdqa  xmm10, xmmword ptr [{DATA}+{BLAKE3_IV_2}+rip]
        movdqa  xmm11, xmmword ptr [{DATA}+{BLAKE3_IV_3}+rip]
        movdqa  xmm12, xmmword ptr [rsp+0x110]
        movdqa  xmm13, xmmword ptr [rsp+0x120]
        movdqa  xmm14, xmmword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip]
        movd    xmm15, eax
        pshufd  xmm15, xmm15, 0x00
        prefetcht0 [r8+rdx+0x80]
        prefetcht0 [r9+rdx+0x80]
        prefetcht0 [r10+rdx+0x80]
        prefetcht0 [r11+rdx+0x80]
        paddd   xmm0, xmmword ptr [rsp]
        paddd   xmm1, xmmword ptr [rsp+0x20]
        paddd   xmm2, xmmword ptr [rsp+0x40]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [{DATA}+{BLAKE3_IV_0}+rip]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x10]
        paddd   xmm1, xmmword ptr [rsp+0x30]
        paddd   xmm2, xmmword ptr [rsp+0x50]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x80]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp+0xC0]
        paddd   xmm3, xmmword ptr [rsp+0xE0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x90]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0xD0]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x20]
        paddd   xmm1, xmmword ptr [rsp+0x30]
        paddd   xmm2, xmmword ptr [rsp+0x70]
        paddd   xmm3, xmmword ptr [rsp+0x40]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x60]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp]
        paddd   xmm3, xmmword ptr [rsp+0xD0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x10]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0x90]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xB0]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp+0xE0]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x30]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp+0xD0]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x40]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0x20]
        paddd   xmm3, xmmword ptr [rsp+0xE0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x60]
        paddd   xmm1, xmmword ptr [rsp+0x90]
        paddd   xmm2, xmmword ptr [rsp+0xB0]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x50]
        paddd   xmm1, xmmword ptr [rsp]
        paddd   xmm2, xmmword ptr [rsp+0xF0]
        paddd   xmm3, xmmword ptr [rsp+0x10]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xA0]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0xE0]
        paddd   xmm3, xmmword ptr [rsp+0xD0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x70]
        paddd   xmm1, xmmword ptr [rsp+0x90]
        paddd   xmm2, xmmword ptr [rsp+0x30]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x40]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0x50]
        paddd   xmm3, xmmword ptr [rsp+0x10]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp]
        paddd   xmm1, xmmword ptr [rsp+0x20]
        paddd   xmm2, xmmword ptr [rsp+0x80]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xC0]
        paddd   xmm1, xmmword ptr [rsp+0x90]
        paddd   xmm2, xmmword ptr [rsp+0xF0]
        paddd   xmm3, xmmword ptr [rsp+0xE0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xD0]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0xA0]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x70]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x20]
        paddd   xmm1, xmmword ptr [rsp+0x30]
        paddd   xmm2, xmmword ptr [rsp+0x10]
        paddd   xmm3, xmmword ptr [rsp+0x40]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x90]
        paddd   xmm1, xmmword ptr [rsp+0xB0]
        paddd   xmm2, xmmword ptr [rsp+0x80]
        paddd   xmm3, xmmword ptr [rsp+0xF0]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xE0]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp+0xC0]
        paddd   xmm3, xmmword ptr [rsp+0x10]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xD0]
        paddd   xmm1, xmmword ptr [rsp]
        paddd   xmm2, xmmword ptr [rsp+0x20]
        paddd   xmm3, xmmword ptr [rsp+0x40]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0x30]
        paddd   xmm1, xmmword ptr [rsp+0xA0]
        paddd   xmm2, xmmword ptr [rsp+0x60]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xB0]
        paddd   xmm1, xmmword ptr [rsp+0x50]
        paddd   xmm2, xmmword ptr [rsp+0x10]
        paddd   xmm3, xmmword ptr [rsp+0x80]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xF0]
        paddd   xmm1, xmmword ptr [rsp]
        paddd   xmm2, xmmword ptr [rsp+0x90]
        paddd   xmm3, xmmword ptr [rsp+0x60]
        paddd   xmm0, xmm4
        paddd   xmm1, xmm5
        paddd   xmm2, xmm6
        paddd   xmm3, xmm7
        pxor    xmm12, xmm0
        pxor    xmm13, xmm1
        pxor    xmm14, xmm2
        pxor    xmm15, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        pshufb  xmm15, xmm8
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm12
        paddd   xmm9, xmm13
        paddd   xmm10, xmm14
        paddd   xmm11, xmm15
        pxor    xmm4, xmm8
        pxor    xmm5, xmm9
        pxor    xmm6, xmm10
        pxor    xmm7, xmm11
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xE0]
        paddd   xmm1, xmmword ptr [rsp+0x20]
        paddd   xmm2, xmmword ptr [rsp+0x30]
        paddd   xmm3, xmmword ptr [rsp+0x70]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        movdqa  xmmword ptr [rsp+0x100], xmm8
        movdqa  xmm8, xmm5
        psrld   xmm8, 12
        pslld   xmm5, 20
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 12
        pslld   xmm6, 20
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 12
        pslld   xmm7, 20
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 12
        pslld   xmm4, 20
        por     xmm4, xmm8
        paddd   xmm0, xmmword ptr [rsp+0xA0]
        paddd   xmm1, xmmword ptr [rsp+0xC0]
        paddd   xmm2, xmmword ptr [rsp+0x40]
        paddd   xmm3, xmmword ptr [rsp+0xD0]
        paddd   xmm0, xmm5
        paddd   xmm1, xmm6
        paddd   xmm2, xmm7
        paddd   xmm3, xmm4
        pxor    xmm15, xmm0
        pxor    xmm12, xmm1
        pxor    xmm13, xmm2
        pxor    xmm14, xmm3
        movdqa  xmm8, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm15, xmm8
        pshufb  xmm12, xmm8
        pshufb  xmm13, xmm8
        pshufb  xmm14, xmm8
        paddd   xmm10, xmm15
        paddd   xmm11, xmm12
        movdqa  xmm8, xmmword ptr [rsp+0x100]
        paddd   xmm8, xmm13
        paddd   xmm9, xmm14
        pxor    xmm5, xmm10
        pxor    xmm6, xmm11
        pxor    xmm7, xmm8
        pxor    xmm4, xmm9
        pxor    xmm0, xmm8
        pxor    xmm1, xmm9
        pxor    xmm2, xmm10
        pxor    xmm3, xmm11
        movdqa  xmm8, xmm5
        psrld   xmm8, 7
        pslld   xmm5, 25
        por     xmm5, xmm8
        movdqa  xmm8, xmm6
        psrld   xmm8, 7
        pslld   xmm6, 25
        por     xmm6, xmm8
        movdqa  xmm8, xmm7
        psrld   xmm8, 7
        pslld   xmm7, 25
        por     xmm7, xmm8
        movdqa  xmm8, xmm4
        psrld   xmm8, 7
        pslld   xmm4, 25
        por     xmm4, xmm8
        pxor    xmm4, xmm12
        pxor    xmm5, xmm13
        pxor    xmm6, xmm14
        pxor    xmm7, xmm15
        mov     eax, r13d
        jne     9b
        movdqa  xmm9, xmm0
        punpckldq xmm0, xmm1
        punpckhdq xmm9, xmm1
        movdqa  xmm11, xmm2
        punpckldq xmm2, xmm3
        punpckhdq xmm11, xmm3
        movdqa  xmm1, xmm0
        punpcklqdq xmm0, xmm2
        punpckhqdq xmm1, xmm2
        movdqa  xmm3, xmm9
        punpcklqdq xmm9, xmm11
        punpckhqdq xmm3, xmm11
        movdqu  xmmword ptr [rbx], xmm0
        movdqu  xmmword ptr [rbx+0x20], xmm1
        movdqu  xmmword ptr [rbx+0x40], xmm9
        movdqu  xmmword ptr [rbx+0x60], xmm3
        movdqa  xmm9, xmm4
        punpckldq xmm4, xmm5
        punpckhdq xmm9, xmm5
        movdqa  xmm11, xmm6
        punpckldq xmm6, xmm7
        punpckhdq xmm11, xmm7
        movdqa  xmm5, xmm4
        punpcklqdq xmm4, xmm6
        punpckhqdq xmm5, xmm6
        movdqa  xmm7, xmm9
        punpcklqdq xmm9, xmm11
        punpckhqdq xmm7, xmm11
        movdqu  xmmword ptr [rbx+0x10], xmm4
        movdqu  xmmword ptr [rbx+0x30], xmm5
        movdqu  xmmword ptr [rbx+0x50], xmm9
        movdqu  xmmword ptr [rbx+0x70], xmm7
        movdqa  xmm1, xmmword ptr [rsp+0x110]
        movdqa  xmm0, xmm1
        paddd   xmm1, xmmword ptr [rsp+0x150]
        movdqa  xmmword ptr [rsp+0x110], xmm1
        pxor    xmm0, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pxor    xmm1, xmmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        pcmpgtd xmm0, xmm1
        movdqa  xmm1, xmmword ptr [rsp+0x120]
        psubd   xmm1, xmm0
        movdqa  xmmword ptr [rsp+0x120], xmm1
        add     rbx, 128
        add     rdi, 32
        sub     rsi, 4
        cmp     rsi, 4
        jnc     2b
        test    rsi, rsi
        jnz     3f
4:
        mov     rsp, rbp
        pop     rbp
        pop     rbx
        pop     r12
        pop     r13
        pop     r14
        pop     r15
        ret
.p2align 5
3:
        test    esi, 0x2
        je      3f
        movups  xmm0, xmmword ptr [rcx]
        movups  xmm1, xmmword ptr [rcx+0x10]
        movaps  xmm8, xmm0
        movaps  xmm9, xmm1
        movd    xmm13, dword ptr [rsp+0x110]
        pinsrd  xmm13, dword ptr [rsp+0x120], 1
        pinsrd  xmm13, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        movaps  xmmword ptr [rsp], xmm13
        movd    xmm14, dword ptr [rsp+0x114]
        pinsrd  xmm14, dword ptr [rsp+0x124], 1
        pinsrd  xmm14, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        movaps  xmmword ptr [rsp+0x10], xmm14
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        movaps  xmm10, xmm2
        movups  xmm4, xmmword ptr [r8+rdx-0x40]
        movups  xmm5, xmmword ptr [r8+rdx-0x30]
        movaps  xmm3, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm3, xmm5, 221
        movaps  xmm5, xmm3
        movups  xmm6, xmmword ptr [r8+rdx-0x20]
        movups  xmm7, xmmword ptr [r8+rdx-0x10]
        movaps  xmm3, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm3, xmm7, 221
        pshufd  xmm7, xmm3, 0x93
        movups  xmm12, xmmword ptr [r9+rdx-0x40]
        movups  xmm13, xmmword ptr [r9+rdx-0x30]
        movaps  xmm11, xmm12
        shufps  xmm12, xmm13, 136
        shufps  xmm11, xmm13, 221
        movaps  xmm13, xmm11
        movups  xmm14, xmmword ptr [r9+rdx-0x20]
        movups  xmm15, xmmword ptr [r9+rdx-0x10]
        movaps  xmm11, xmm14
        shufps  xmm14, xmm15, 136
        pshufd  xmm14, xmm14, 0x93
        shufps  xmm11, xmm15, 221
        pshufd  xmm15, xmm11, 0x93
        movaps  xmm3, xmmword ptr [rsp]
        movaps  xmm11, xmmword ptr [rsp+0x10]
        pinsrd  xmm3, eax, 3
        pinsrd  xmm11, eax, 3
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm8, xmm12
        movaps  xmmword ptr [rsp+0x20], xmm4
        movaps  xmmword ptr [rsp+0x30], xmm12
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        movaps  xmm12, xmmword ptr [{DATA}+{ROT16}+rip]
        pshufb  xmm3, xmm12
        pshufb  xmm11, xmm12
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 20
        psrld   xmm4, 12
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 20
        psrld   xmm4, 12
        por     xmm9, xmm4
        paddd   xmm0, xmm5
        paddd   xmm8, xmm13
        movaps  xmmword ptr [rsp+0x40], xmm5
        movaps  xmmword ptr [rsp+0x50], xmm13
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        movaps  xmm13, xmmword ptr [{DATA}+{ROT8}+rip]
        pshufb  xmm3, xmm13
        pshufb  xmm11, xmm13
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 25
        psrld   xmm4, 7
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 25
        psrld   xmm4, 7
        por     xmm9, xmm4
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm8, xmm8, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm11, xmm11, 0x4E
        pshufd  xmm2, xmm2, 0x39
        pshufd  xmm10, xmm10, 0x39
        paddd   xmm0, xmm6
        paddd   xmm8, xmm14
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        pshufb  xmm3, xmm12
        pshufb  xmm11, xmm12
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 20
        psrld   xmm4, 12
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 20
        psrld   xmm4, 12
        por     xmm9, xmm4
        paddd   xmm0, xmm7
        paddd   xmm8, xmm15
        paddd   xmm0, xmm1
        paddd   xmm8, xmm9
        pxor    xmm3, xmm0
        pxor    xmm11, xmm8
        pshufb  xmm3, xmm13
        pshufb  xmm11, xmm13
        paddd   xmm2, xmm3
        paddd   xmm10, xmm11
        pxor    xmm1, xmm2
        pxor    xmm9, xmm10
        movdqa  xmm4, xmm1
        pslld   xmm1, 25
        psrld   xmm4, 7
        por     xmm1, xmm4
        movdqa  xmm4, xmm9
        pslld   xmm9, 25
        psrld   xmm4, 7
        por     xmm9, xmm4
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm8, xmm8, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm11, xmm11, 0x4E
        pshufd  xmm2, xmm2, 0x93
        pshufd  xmm10, xmm10, 0x93
        dec     al
        je      9f
        movdqa  xmm12, xmmword ptr [rsp+0x20]
        movdqa  xmm5, xmmword ptr [rsp+0x40]
        pshufd  xmm13, xmm12, 0x0F
        shufps  xmm12, xmm5, 214
        pshufd  xmm4, xmm12, 0x39
        movdqa  xmm12, xmm6
        shufps  xmm12, xmm7, 250
        pblendw xmm13, xmm12, 0xCC
        movdqa  xmm12, xmm7
        punpcklqdq xmm12, xmm5
        pblendw xmm12, xmm6, 0xC0
        pshufd  xmm12, xmm12, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmmword ptr [rsp+0x20], xmm13
        movdqa  xmmword ptr [rsp+0x40], xmm12
        movdqa  xmm5, xmmword ptr [rsp+0x30]
        movdqa  xmm13, xmmword ptr [rsp+0x50]
        pshufd  xmm6, xmm5, 0x0F
        shufps  xmm5, xmm13, 214
        pshufd  xmm12, xmm5, 0x39
        movdqa  xmm5, xmm14
        shufps  xmm5, xmm15, 250
        pblendw xmm6, xmm5, 0xCC
        movdqa  xmm5, xmm15
        punpcklqdq xmm5, xmm13
        pblendw xmm5, xmm14, 0xC0
        pshufd  xmm5, xmm5, 0x78
        punpckhdq xmm13, xmm15
        punpckldq xmm14, xmm13
        pshufd  xmm15, xmm14, 0x1E
        movdqa  xmm13, xmm6
        movdqa  xmm14, xmm5
        movdqa  xmm5, xmmword ptr [rsp+0x20]
        movdqa  xmm6, xmmword ptr [rsp+0x40]
        jmp     9b
9:
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        pxor    xmm8, xmm10
        pxor    xmm9, xmm11
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        movups  xmmword ptr [rbx], xmm0
        movups  xmmword ptr [rbx+0x10], xmm1
        movups  xmmword ptr [rbx+0x20], xmm8
        movups  xmmword ptr [rbx+0x30], xmm9
        movdqa  xmm0, xmmword ptr [rsp+0x130]
        movdqa  xmm1, xmmword ptr [rsp+0x110]
        movdqa  xmm2, xmmword ptr [rsp+0x120]
        movdqu  xmm3, xmmword ptr [rsp+0x118]
        movdqu  xmm4, xmmword ptr [rsp+0x128]
        blendvps xmm1, xmm3, xmm0
        blendvps xmm2, xmm4, xmm0
        movdqa  xmmword ptr [rsp+0x110], xmm1
        movdqa  xmmword ptr [rsp+0x120], xmm2
        add     rdi, 16
        add     rbx, 64
        sub     rsi, 2
3:
        test    esi, 0x1
        je      4b
        movups  xmm0, xmmword ptr [rcx]
        movups  xmm1, xmmword ptr [rcx+0x10]
        movd    xmm13, dword ptr [rsp+0x110]
        pinsrd  xmm13, dword ptr [rsp+0x120], 1
        pinsrd  xmm13, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        movaps  xmm14, xmmword ptr [{DATA}+{ROT8}+rip]
        movaps  xmm15, xmmword ptr [{DATA}+{ROT16}+rip]
        mov     r8, qword ptr [rdi]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        movaps  xmm3, xmm13
        pinsrd  xmm3, eax, 3
        movups  xmm4, xmmword ptr [r8+rdx-0x40]
        movups  xmm5, xmmword ptr [r8+rdx-0x30]
        movaps  xmm8, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm8, xmm5, 221
        movaps  xmm5, xmm8
        movups  xmm6, xmmword ptr [r8+rdx-0x20]
        movups  xmm7, xmmword ptr [r8+rdx-0x10]
        movaps  xmm8, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm8, xmm7, 221
        pshufd  xmm7, xmm8, 0x93
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm15
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm5
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x39
        paddd   xmm0, xmm6
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm15
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm7
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x93
        dec     al
        jz      9f
        movdqa  xmm8, xmm4
        shufps  xmm8, xmm5, 214
        pshufd  xmm9, xmm4, 0x0F
        pshufd  xmm4, xmm8, 0x39
        movdqa  xmm8, xmm6
        shufps  xmm8, xmm7, 250
        pblendw xmm9, xmm8, 0xCC
        movdqa  xmm8, xmm7
        punpcklqdq xmm8, xmm5
        pblendw xmm8, xmm6, 0xC0
        pshufd  xmm8, xmm8, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmm5, xmm9
        movdqa  xmm6, xmm8
        jmp     9b
9:
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        movups  xmmword ptr [rbx], xmm0
        movups  xmmword ptr [rbx+0x10], xmm1
        jmp     4b
"#,
            DATA = sym DATA,
            ADD0 = const offset_of!(Data, add0),
            ADD1 = const offset_of!(Data, add1),
            CMP_MSB_MASK = const offset_of!(Data, cmp_msb_mask),
            BLAKE3_IV_1 = const offset_of!(Data, blake3_iv_1),
            BLAKE3_IV_2 = const offset_of!(Data, blake3_iv_2),
            BLAKE3_IV_3 = const offset_of!(Data, blake3_iv_3),
            BLAKE3_BLOCK_LEN = const offset_of!(Data, blake3_block_len),
            ROT16 = const offset_of!(Data, rot16),
            BLAKE3_IV_0 = const offset_of!(Data, blake3_iv_0),
            ROT8 = const offset_of!(Data, rot8),
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn blake3_compress_in_place_sse41(
        cv: *mut u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
    ) {
        naked_asm!(
            r#"
.p2align 6
        movups  xmm0, xmmword ptr [rdi]
        movups  xmm1, xmmword ptr [rdi+0x10]
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        shl     r8, 32
        add     rdx, r8
        movq    xmm3, rcx
        movq    xmm4, rdx
        punpcklqdq xmm3, xmm4
        movups  xmm4, xmmword ptr [rsi]
        movups  xmm5, xmmword ptr [rsi+0x10]
        movaps  xmm8, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm8, xmm5, 221
        movaps  xmm5, xmm8
        movups  xmm6, xmmword ptr [rsi+0x20]
        movups  xmm7, xmmword ptr [rsi+0x30]
        movaps  xmm8, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm8, xmm7, 221
        pshufd  xmm7, xmm8, 0x93
        movaps  xmm14, xmmword ptr [{DATA}+{ROT8}+rip]
        movaps  xmm15, xmmword ptr [{DATA}+{ROT16}+rip]
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm15
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm5
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x39
        paddd   xmm0, xmm6
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm15
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm7
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x93
        dec     al
        jz      9f
        movdqa  xmm8, xmm4
        shufps  xmm8, xmm5, 214
        pshufd  xmm9, xmm4, 0x0F
        pshufd  xmm4, xmm8, 0x39
        movdqa  xmm8, xmm6
        shufps  xmm8, xmm7, 250
        pblendw xmm9, xmm8, 0xCC
        movdqa  xmm8, xmm7
        punpcklqdq xmm8, xmm5
        pblendw xmm8, xmm6, 0xC0
        pshufd  xmm8, xmm8, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmm5, xmm9
        movdqa  xmm6, xmm8
        jmp     9b
9:
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        movups  xmmword ptr [rdi], xmm0
        movups  xmmword ptr [rdi+0x10], xmm1
        ret
"#,
            DATA = sym DATA,
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
            ROT8 = const offset_of!(Data, rot8),
            ROT16 = const offset_of!(Data, rot16),
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn blake3_compress_xof_sse41(
        cv: *const u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
        out: *mut u8,
    ) {
        naked_asm!(
            r#"
.p2align 6
        movups  xmm0, xmmword ptr [rdi]
        movups  xmm1, xmmword ptr [rdi+0x10]
        movaps  xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        movzx   eax, r8b
        movzx   edx, dl
        shl     rax, 32
        add     rdx, rax
        movq    xmm3, rcx
        movq    xmm4, rdx
        punpcklqdq xmm3, xmm4
        movups  xmm4, xmmword ptr [rsi]
        movups  xmm5, xmmword ptr [rsi+0x10]
        movaps  xmm8, xmm4
        shufps  xmm4, xmm5, 136
        shufps  xmm8, xmm5, 221
        movaps  xmm5, xmm8
        movups  xmm6, xmmword ptr [rsi+0x20]
        movups  xmm7, xmmword ptr [rsi+0x30]
        movaps  xmm8, xmm6
        shufps  xmm6, xmm7, 136
        pshufd  xmm6, xmm6, 0x93
        shufps  xmm8, xmm7, 221
        pshufd  xmm7, xmm8, 0x93
        movaps  xmm14, xmmword ptr [{DATA}+{ROT8}+rip]
        movaps  xmm15, xmmword ptr [{DATA}+{ROT16}+rip]
        mov     al, 7
9:
        paddd   xmm0, xmm4
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm15
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm5
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x93
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x39
        paddd   xmm0, xmm6
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm15
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 20
        psrld   xmm11, 12
        por     xmm1, xmm11
        paddd   xmm0, xmm7
        paddd   xmm0, xmm1
        pxor    xmm3, xmm0
        pshufb  xmm3, xmm14
        paddd   xmm2, xmm3
        pxor    xmm1, xmm2
        movdqa  xmm11, xmm1
        pslld   xmm1, 25
        psrld   xmm11, 7
        por     xmm1, xmm11
        pshufd  xmm0, xmm0, 0x39
        pshufd  xmm3, xmm3, 0x4E
        pshufd  xmm2, xmm2, 0x93
        dec     al
        jz      9f
        movdqa  xmm8, xmm4
        shufps  xmm8, xmm5, 214
        pshufd  xmm9, xmm4, 0x0F
        pshufd  xmm4, xmm8, 0x39
        movdqa  xmm8, xmm6
        shufps  xmm8, xmm7, 250
        pblendw xmm9, xmm8, 0xCC
        movdqa  xmm8, xmm7
        punpcklqdq xmm8, xmm5
        pblendw xmm8, xmm6, 0xC0
        pshufd  xmm8, xmm8, 0x78
        punpckhdq xmm5, xmm7
        punpckldq xmm6, xmm5
        pshufd  xmm7, xmm6, 0x1E
        movdqa  xmm5, xmm9
        movdqa  xmm6, xmm8
        jmp     9b
9:
        movdqu  xmm4, xmmword ptr [rdi]
        movdqu  xmm5, xmmword ptr [rdi+0x10]
        pxor    xmm0, xmm2
        pxor    xmm1, xmm3
        pxor    xmm2, xmm4
        pxor    xmm3, xmm5
        movups  xmmword ptr [r9], xmm0
        movups  xmmword ptr [r9+0x10], xmm1
        movups  xmmword ptr [r9+0x20], xmm2
        movups  xmmword ptr [r9+0x30], xmm3
        ret
"#,
            DATA = sym DATA,
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
            ROT8 = const offset_of!(Data, rot8),
            ROT16 = const offset_of!(Data, rot16),
        )
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod avx2 {
    use super::{CVWords, IncrementCounter, BLOCK_LEN, IV, OUT_LEN};
    use std::arch::naked_asm;
    use std::mem::offset_of;

    pub(super) const DEGREE: usize = 8;

    #[repr(C, align(64))]
    struct Data {
        add0: [u32; 8],
        add1: [u32; 8],
        blake3_iv_0: [u32; 8],
        blake3_iv_1: [u32; 8],
        blake3_iv_2: [u32; 8],
        blake3_iv_3: [u32; 8],
        blake3_block_len: [u32; 8],
        rot16: [u8; 16],
        rot8: [u8; 16],
        cmp_msb_mask: [u32; 8],
        blake3_iv: [u32; 4],
    }

    static DATA: Data = Data {
        add0: [0, 1, 2, 3, 4, 5, 6, 7],
        add1: [8; 8],
        blake3_iv_0: [IV[0]; 8],
        blake3_iv_1: [IV[1]; 8],
        blake3_iv_2: [IV[2]; 8],
        blake3_iv_3: [IV[3]; 8],
        blake3_block_len: [BLOCK_LEN as u32; 8],
        rot16: [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13],
        rot8: [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12],
        cmp_msb_mask: [0x80000000; 8],
        blake3_iv: [IV[0], IV[1], IV[2], IV[3]],
    };

    asm_hash_many_fn!(blake3_hash_many_avx2);

    #[allow(clippy::too_many_arguments)]
    #[unsafe(naked)]
    unsafe extern "C" fn blake3_hash_many_avx2(
        inputs: *const *const u8,
        num_inputs: usize,
        blocks: usize,
        key: *const u32,
        counter: u64,
        increment_counter: bool,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: *mut u8,
    ) {
        naked_asm!(
            r#"
        .p2align  6
        push    r15
        push    r14
        push    r13
        push    r12
        push    rbx
        push    rbp
        mov     rbp, rsp
        sub     rsp, 680
        and     rsp, 0xFFFFFFFFFFFFFFC0
        neg     r9d
        vmovd   xmm0, r9d
        vpbroadcastd ymm0, xmm0
        vmovdqa ymmword ptr [rsp+0x280], ymm0
        vpand   ymm1, ymm0, ymmword ptr [{DATA}+{ADD0}+rip]
        vpand   ymm2, ymm0, ymmword ptr [{DATA}+{ADD1}+rip]
        vmovdqa ymmword ptr [rsp+0x220], ymm2
        vmovd   xmm2, r8d
        vpbroadcastd ymm2, xmm2
        vpaddd  ymm2, ymm2, ymm1
        vmovdqa ymmword ptr [rsp+0x240], ymm2
        vpxor   ymm1, ymm1, ymmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        vpxor   ymm2, ymm2, ymmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        vpcmpgtd ymm2, ymm1, ymm2
        shr     r8, 32
        vmovd   xmm3, r8d
        vpbroadcastd ymm3, xmm3
        vpsubd  ymm3, ymm3, ymm2
        vmovdqa ymmword ptr [rsp+0x260], ymm3
        shl     rdx, 6
        mov     qword ptr [rsp+0x2A0], rdx
        cmp     rsi, 8
        jc      3f
2:
        vpbroadcastd ymm0, dword ptr [rcx]
        vpbroadcastd ymm1, dword ptr [rcx+0x4]
        vpbroadcastd ymm2, dword ptr [rcx+0x8]
        vpbroadcastd ymm3, dword ptr [rcx+0xC]
        vpbroadcastd ymm4, dword ptr [rcx+0x10]
        vpbroadcastd ymm5, dword ptr [rcx+0x14]
        vpbroadcastd ymm6, dword ptr [rcx+0x18]
        vpbroadcastd ymm7, dword ptr [rcx+0x1C]
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        mov     r12, qword ptr [rdi+0x20]
        mov     r13, qword ptr [rdi+0x28]
        mov     r14, qword ptr [rdi+0x30]
        mov     r15, qword ptr [rdi+0x38]
        movzx   eax, byte ptr [rbp+0x38]
        movzx   ebx, byte ptr [rbp+0x40]
        or      eax, ebx
        xor     edx, edx
.p2align  5
9:
        movzx   ebx, byte ptr [rbp+0x48]
        or      ebx, eax
        add     rdx, 64
        cmp     rdx, qword ptr [rsp+0x2A0]
        cmove   eax, ebx
        mov     dword ptr [rsp+0x200], eax
        vmovups xmm8, xmmword ptr [r8+rdx-0x40]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x40], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x40]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x40], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x40]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x40], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x40]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x40], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm8, ymm12, ymm14, 136
        vmovaps ymmword ptr [rsp], ymm8
        vshufps ymm9, ymm12, ymm14, 221
        vmovaps ymmword ptr [rsp+0x20], ymm9
        vshufps ymm10, ymm13, ymm15, 136
        vmovaps ymmword ptr [rsp+0x40], ymm10
        vshufps ymm11, ymm13, ymm15, 221
        vmovaps ymmword ptr [rsp+0x60], ymm11
        vmovups xmm8, xmmword ptr [r8+rdx-0x30]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x30], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x30]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x30], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x30]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x30], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x30]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x30], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm8, ymm12, ymm14, 136
        vmovaps ymmword ptr [rsp+0x80], ymm8
        vshufps ymm9, ymm12, ymm14, 221
        vmovaps ymmword ptr [rsp+0xA0], ymm9
        vshufps ymm10, ymm13, ymm15, 136
        vmovaps ymmword ptr [rsp+0xC0], ymm10
        vshufps ymm11, ymm13, ymm15, 221
        vmovaps ymmword ptr [rsp+0xE0], ymm11
        vmovups xmm8, xmmword ptr [r8+rdx-0x20]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x20], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x20]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x20], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x20]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x20], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x20]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x20], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm8, ymm12, ymm14, 136
        vmovaps ymmword ptr [rsp+0x100], ymm8
        vshufps ymm9, ymm12, ymm14, 221
        vmovaps ymmword ptr [rsp+0x120], ymm9
        vshufps ymm10, ymm13, ymm15, 136
        vmovaps ymmword ptr [rsp+0x140], ymm10
        vshufps ymm11, ymm13, ymm15, 221
        vmovaps ymmword ptr [rsp+0x160], ymm11
        vmovups xmm8, xmmword ptr [r8+rdx-0x10]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x10], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x10]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x10], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x10]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x10], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x10]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x10], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm8, ymm12, ymm14, 136
        vmovaps ymmword ptr [rsp+0x180], ymm8
        vshufps ymm9, ymm12, ymm14, 221
        vmovaps ymmword ptr [rsp+0x1A0], ymm9
        vshufps ymm10, ymm13, ymm15, 136
        vmovaps ymmword ptr [rsp+0x1C0], ymm10
        vshufps ymm11, ymm13, ymm15, 221
        vmovaps ymmword ptr [rsp+0x1E0], ymm11
        vpbroadcastd ymm15, dword ptr [rsp+0x200]
        prefetcht0 [r8+rdx+0x80]
        prefetcht0 [r12+rdx+0x80]
        prefetcht0 [r9+rdx+0x80]
        prefetcht0 [r13+rdx+0x80]
        prefetcht0 [r10+rdx+0x80]
        prefetcht0 [r14+rdx+0x80]
        prefetcht0 [r11+rdx+0x80]
        prefetcht0 [r15+rdx+0x80]
        vpaddd  ymm0, ymm0, ymmword ptr [rsp]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x40]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x80]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xC0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm0, ymmword ptr [rsp+0x240]
        vpxor   ymm13, ymm1, ymmword ptr [rsp+0x260]
        vpxor   ymm14, ymm2, ymmword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip]
        vpxor   ymm15, ymm3, ymm15
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [{DATA}+{BLAKE3_IV_0}+rip]
        vpaddd  ymm9, ymm13, ymmword ptr [{DATA}+{BLAKE3_IV_1}+rip]
        vpaddd  ymm10, ymm14, ymmword ptr [{DATA}+{BLAKE3_IV_2}+rip]
        vpaddd  ymm11, ymm15, ymmword ptr [{DATA}+{BLAKE3_IV_3}+rip]
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x20]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x60]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0xA0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xE0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x100]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x140]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x180]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1C0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x120]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x160]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x1A0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1E0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x40]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x60]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0xE0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x80]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0xC0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x140]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1A0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x20]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x180]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x120]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1E0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x160]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0xA0]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x1C0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x100]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x60]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x140]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x1A0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xE0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x80]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x180]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x40]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1C0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0xC0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x120]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x160]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x100]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0xA0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x1E0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x20]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x140]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x180]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x1C0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1A0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0xE0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x120]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x60]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1E0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x80]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x160]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0xA0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x20]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x40]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x100]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xC0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x180]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x120]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x1E0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1C0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x1A0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x160]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x140]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x100]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0xE0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0xA0]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xC0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x40]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x60]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x20]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x80]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x120]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x160]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x100]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1E0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x1C0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0xA0]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x180]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x20]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x1A0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x40]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x80]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x60]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x140]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0xC0]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xE0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x160]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0xA0]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x20]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x100]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x1E0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x120]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xC0]
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxor   ymm12, ymm12, ymm0
        vpxor   ymm13, ymm13, ymm1
        vpxor   ymm14, ymm14, ymm2
        vpxor   ymm15, ymm15, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpshufb ymm15, ymm15, ymm8
        vpaddd  ymm8, ymm12, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxor   ymm4, ymm4, ymm8
        vpxor   ymm5, ymm5, ymm9
        vpxor   ymm6, ymm6, ymm10
        vpxor   ymm7, ymm7, ymm11
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x1C0]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x40]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x60]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0xE0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vmovdqa ymmword ptr [rsp+0x200], ymm8
        vpsrld  ymm8, ymm5, 12
        vpslld  ymm5, ymm5, 20
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 12
        vpslld  ymm6, ymm6, 20
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 12
        vpslld  ymm7, ymm7, 20
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 12
        vpslld  ymm4, ymm4, 20
        vpor    ymm4, ymm4, ymm8
        vpaddd  ymm0, ymm0, ymmword ptr [rsp+0x140]
        vpaddd  ymm1, ymm1, ymmword ptr [rsp+0x180]
        vpaddd  ymm2, ymm2, ymmword ptr [rsp+0x80]
        vpaddd  ymm3, ymm3, ymmword ptr [rsp+0x1A0]
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxor   ymm15, ymm15, ymm0
        vpxor   ymm12, ymm12, ymm1
        vpxor   ymm13, ymm13, ymm2
        vpxor   ymm14, ymm14, ymm3
        vbroadcasti128 ymm8, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm15, ymm15, ymm8
        vpshufb ymm12, ymm12, ymm8
        vpshufb ymm13, ymm13, ymm8
        vpshufb ymm14, ymm14, ymm8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm13, ymmword ptr [rsp+0x200]
        vpaddd  ymm9, ymm9, ymm14
        vpxor   ymm5, ymm5, ymm10
        vpxor   ymm6, ymm6, ymm11
        vpxor   ymm7, ymm7, ymm8
        vpxor   ymm4, ymm4, ymm9
        vpxor   ymm0, ymm0, ymm8
        vpxor   ymm1, ymm1, ymm9
        vpxor   ymm2, ymm2, ymm10
        vpxor   ymm3, ymm3, ymm11
        vpsrld  ymm8, ymm5, 7
        vpslld  ymm5, ymm5, 25
        vpor    ymm5, ymm5, ymm8
        vpsrld  ymm8, ymm6, 7
        vpslld  ymm6, ymm6, 25
        vpor    ymm6, ymm6, ymm8
        vpsrld  ymm8, ymm7, 7
        vpslld  ymm7, ymm7, 25
        vpor    ymm7, ymm7, ymm8
        vpsrld  ymm8, ymm4, 7
        vpslld  ymm4, ymm4, 25
        vpor    ymm4, ymm4, ymm8
        vpxor   ymm4, ymm4, ymm12
        vpxor   ymm5, ymm5, ymm13
        vpxor   ymm6, ymm6, ymm14
        vpxor   ymm7, ymm7, ymm15
        movzx   eax, byte ptr [rbp+0x38]
        jne     9b
        mov     rbx, qword ptr [rbp+0x50]
        vunpcklps ymm8, ymm0, ymm1
        vunpcklps ymm9, ymm2, ymm3
        vunpckhps ymm10, ymm0, ymm1
        vunpcklps ymm11, ymm4, ymm5
        vunpcklps ymm0, ymm6, ymm7
        vshufps ymm12, ymm8, ymm9, 78
        vblendps ymm1, ymm8, ymm12, 0xCC
        vshufps ymm8, ymm11, ymm0, 78
        vunpckhps ymm13, ymm2, ymm3
        vblendps ymm2, ymm11, ymm8, 0xCC
        vblendps ymm3, ymm12, ymm9, 0xCC
        vperm2f128 ymm12, ymm1, ymm2, 0x20
        vmovups ymmword ptr [rbx], ymm12
        vunpckhps ymm14, ymm4, ymm5
        vblendps ymm4, ymm8, ymm0, 0xCC
        vunpckhps ymm15, ymm6, ymm7
        vperm2f128 ymm7, ymm3, ymm4, 0x20
        vmovups ymmword ptr [rbx+0x20], ymm7
        vshufps ymm5, ymm10, ymm13, 78
        vblendps ymm6, ymm5, ymm13, 0xCC
        vshufps ymm13, ymm14, ymm15, 78
        vblendps ymm10, ymm10, ymm5, 0xCC
        vblendps ymm14, ymm14, ymm13, 0xCC
        vperm2f128 ymm8, ymm10, ymm14, 0x20
        vmovups ymmword ptr [rbx+0x40], ymm8
        vblendps ymm15, ymm13, ymm15, 0xCC
        vperm2f128 ymm13, ymm6, ymm15, 0x20
        vmovups ymmword ptr [rbx+0x60], ymm13
        vperm2f128 ymm9, ymm1, ymm2, 0x31
        vperm2f128 ymm11, ymm3, ymm4, 0x31
        vmovups ymmword ptr [rbx+0x80], ymm9
        vperm2f128 ymm14, ymm10, ymm14, 0x31
        vperm2f128 ymm15, ymm6, ymm15, 0x31
        vmovups ymmword ptr [rbx+0xA0], ymm11
        vmovups ymmword ptr [rbx+0xC0], ymm14
        vmovups ymmword ptr [rbx+0xE0], ymm15
        vmovdqa ymm0, ymmword ptr [rsp+0x220]
        vpaddd  ymm1, ymm0, ymmword ptr [rsp+0x240]
        vmovdqa ymmword ptr [rsp+0x240], ymm1
        vpxor   ymm0, ymm0, ymmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        vpxor   ymm2, ymm1, ymmword ptr [{DATA}+{CMP_MSB_MASK}+rip]
        vpcmpgtd ymm2, ymm0, ymm2
        vmovdqa ymm0, ymmword ptr [rsp+0x260]
        vpsubd  ymm2, ymm0, ymm2
        vmovdqa ymmword ptr [rsp+0x260], ymm2
        add     rdi, 64
        add     rbx, 256
        mov     qword ptr [rbp+0x50], rbx
        sub     rsi, 8
        cmp     rsi, 8
        jnc     2b
        test    rsi, rsi
        jnz     3f
4:
        vzeroupper
        mov     rsp, rbp
        pop     rbp
        pop     rbx
        pop     r12
        pop     r13
        pop     r14
        pop     r15
        ret
.p2align  5
3:
        mov     rbx, qword ptr [rbp+0x50]
        mov     r15, qword ptr [rsp+0x2A0]
        movzx   r13d, byte ptr [rbp+0x38]
        movzx   r12d, byte ptr [rbp+0x48]
        test    rsi, 0x4
        je      3f
        vbroadcasti128 ymm0, xmmword ptr [rcx]
        vbroadcasti128 ymm1, xmmword ptr [rcx+0x10]
        vmovdqa ymm8, ymm0
        vmovdqa ymm9, ymm1
        vbroadcasti128 ymm12, xmmword ptr [rsp+0x240]
        vbroadcasti128 ymm13, xmmword ptr [rsp+0x260]
        vpunpckldq ymm14, ymm12, ymm13
        vpunpckhdq ymm15, ymm12, ymm13
        vpermq  ymm14, ymm14, 0x50
        vpermq  ymm15, ymm15, 0x50
        vbroadcasti128 ymm12, xmmword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip]
        vpblendd ymm14, ymm14, ymm12, 0x44
        vpblendd ymm15, ymm15, ymm12, 0x44
        vmovdqa ymmword ptr [rsp], ymm14
        vmovdqa ymmword ptr [rsp+0x20], ymm15
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
.p2align  5
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        mov     dword ptr [rsp+0x200], eax
        vmovups ymm2, ymmword ptr [r8+rdx-0x40]
        vinsertf128 ymm2, ymm2, xmmword ptr [r9+rdx-0x40], 0x01
        vmovups ymm3, ymmword ptr [r8+rdx-0x30]
        vinsertf128 ymm3, ymm3, xmmword ptr [r9+rdx-0x30], 0x01
        vshufps ymm4, ymm2, ymm3, 136
        vshufps ymm5, ymm2, ymm3, 221
        vmovups ymm2, ymmword ptr [r8+rdx-0x20]
        vinsertf128 ymm2, ymm2, xmmword ptr [r9+rdx-0x20], 0x01
        vmovups ymm3, ymmword ptr [r8+rdx-0x10]
        vinsertf128 ymm3, ymm3, xmmword ptr [r9+rdx-0x10], 0x01
        vshufps ymm6, ymm2, ymm3, 136
        vshufps ymm7, ymm2, ymm3, 221
        vpshufd ymm6, ymm6, 0x93
        vpshufd ymm7, ymm7, 0x93
        vmovups ymm10, ymmword ptr [r10+rdx-0x40]
        vinsertf128 ymm10, ymm10, xmmword ptr [r11+rdx-0x40], 0x01
        vmovups ymm11, ymmword ptr [r10+rdx-0x30]
        vinsertf128 ymm11, ymm11, xmmword ptr [r11+rdx-0x30], 0x01
        vshufps ymm12, ymm10, ymm11, 136
        vshufps ymm13, ymm10, ymm11, 221
        vmovups ymm10, ymmword ptr [r10+rdx-0x20]
        vinsertf128 ymm10, ymm10, xmmword ptr [r11+rdx-0x20], 0x01
        vmovups ymm11, ymmword ptr [r10+rdx-0x10]
        vinsertf128 ymm11, ymm11, xmmword ptr [r11+rdx-0x10], 0x01
        vshufps ymm14, ymm10, ymm11, 136
        vshufps ymm15, ymm10, ymm11, 221
        vpshufd ymm14, ymm14, 0x93
        vpshufd ymm15, ymm15, 0x93
        prefetcht0 [r8+rdx+0x80]
        prefetcht0 [r9+rdx+0x80]
        prefetcht0 [r10+rdx+0x80]
        prefetcht0 [r11+rdx+0x80]
        vpbroadcastd ymm2, dword ptr [rsp+0x200]
        vmovdqa ymm3, ymmword ptr [rsp]
        vmovdqa ymm11, ymmword ptr [rsp+0x20]
        vpblendd ymm3, ymm3, ymm2, 0x88
        vpblendd ymm11, ymm11, ymm2, 0x88
        vbroadcasti128 ymm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        vmovdqa ymm10, ymm2
        mov     al, 7
9:
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm8, ymm8, ymm12
        vmovdqa ymmword ptr [rsp+0x40], ymm4
        nop
        vmovdqa ymmword ptr [rsp+0x60], ymm12
        nop
        vpaddd  ymm0, ymm0, ymm1
        vpaddd  ymm8, ymm8, ymm9
        vpxor   ymm3, ymm3, ymm0
        vpxor   ymm11, ymm11, ymm8
        vbroadcasti128 ymm4, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm3, ymm3, ymm4
        vpshufb ymm11, ymm11, ymm4
        vpaddd  ymm2, ymm2, ymm3
        vpaddd  ymm10, ymm10, ymm11
        vpxor   ymm1, ymm1, ymm2
        vpxor   ymm9, ymm9, ymm10
        vpsrld  ymm4, ymm1, 12
        vpslld  ymm1, ymm1, 20
        vpor    ymm1, ymm1, ymm4
        vpsrld  ymm4, ymm9, 12
        vpslld  ymm9, ymm9, 20
        vpor    ymm9, ymm9, ymm4
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm0, ymm0, ymm1
        vpaddd  ymm8, ymm8, ymm9
        vmovdqa ymmword ptr [rsp+0x80], ymm5
        vmovdqa ymmword ptr [rsp+0xA0], ymm13
        vpxor   ymm3, ymm3, ymm0
        vpxor   ymm11, ymm11, ymm8
        vbroadcasti128 ymm4, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm3, ymm3, ymm4
        vpshufb ymm11, ymm11, ymm4
        vpaddd  ymm2, ymm2, ymm3
        vpaddd  ymm10, ymm10, ymm11
        vpxor   ymm1, ymm1, ymm2
        vpxor   ymm9, ymm9, ymm10
        vpsrld  ymm4, ymm1, 7
        vpslld  ymm1, ymm1, 25
        vpor    ymm1, ymm1, ymm4
        vpsrld  ymm4, ymm9, 7
        vpslld  ymm9, ymm9, 25
        vpor    ymm9, ymm9, ymm4
        vpshufd ymm0, ymm0, 0x93
        vpshufd ymm8, ymm8, 0x93
        vpshufd ymm3, ymm3, 0x4E
        vpshufd ymm11, ymm11, 0x4E
        vpshufd ymm2, ymm2, 0x39
        vpshufd ymm10, ymm10, 0x39
        vpaddd  ymm0, ymm0, ymm6
        vpaddd  ymm8, ymm8, ymm14
        vpaddd  ymm0, ymm0, ymm1
        vpaddd  ymm8, ymm8, ymm9
        vpxor   ymm3, ymm3, ymm0
        vpxor   ymm11, ymm11, ymm8
        vbroadcasti128 ymm4, xmmword ptr [{DATA}+{ROT16}+rip]
        vpshufb ymm3, ymm3, ymm4
        vpshufb ymm11, ymm11, ymm4
        vpaddd  ymm2, ymm2, ymm3
        vpaddd  ymm10, ymm10, ymm11
        vpxor   ymm1, ymm1, ymm2
        vpxor   ymm9, ymm9, ymm10
        vpsrld  ymm4, ymm1, 12
        vpslld  ymm1, ymm1, 20
        vpor    ymm1, ymm1, ymm4
        vpsrld  ymm4, ymm9, 12
        vpslld  ymm9, ymm9, 20
        vpor    ymm9, ymm9, ymm4
        vpaddd  ymm0, ymm0, ymm7
        vpaddd  ymm8, ymm8, ymm15
        vpaddd  ymm0, ymm0, ymm1
        vpaddd  ymm8, ymm8, ymm9
        vpxor   ymm3, ymm3, ymm0
        vpxor   ymm11, ymm11, ymm8
        vbroadcasti128 ymm4, xmmword ptr [{DATA}+{ROT8}+rip]
        vpshufb ymm3, ymm3, ymm4
        vpshufb ymm11, ymm11, ymm4
        vpaddd  ymm2, ymm2, ymm3
        vpaddd  ymm10, ymm10, ymm11
        vpxor   ymm1, ymm1, ymm2
        vpxor   ymm9, ymm9, ymm10
        vpsrld  ymm4, ymm1, 7
        vpslld  ymm1, ymm1, 25
        vpor    ymm1, ymm1, ymm4
        vpsrld  ymm4, ymm9, 7
        vpslld  ymm9, ymm9, 25
        vpor    ymm9, ymm9, ymm4
        vpshufd ymm0, ymm0, 0x39
        vpshufd ymm8, ymm8, 0x39
        vpshufd ymm3, ymm3, 0x4E
        vpshufd ymm11, ymm11, 0x4E
        vpshufd ymm2, ymm2, 0x93
        vpshufd ymm10, ymm10, 0x93
        dec     al
        je      9f
        vmovdqa ymm4, ymmword ptr [rsp+0x40]
        vmovdqa ymm5, ymmword ptr [rsp+0x80]
        vshufps ymm12, ymm4, ymm5, 214
        vpshufd ymm13, ymm4, 0x0F
        vpshufd ymm4, ymm12, 0x39
        vshufps ymm12, ymm6, ymm7, 250
        vpblendd ymm13, ymm13, ymm12, 0xAA
        vpunpcklqdq ymm12, ymm7, ymm5
        vpblendd ymm12, ymm12, ymm6, 0x88
        vpshufd ymm12, ymm12, 0x78
        vpunpckhdq ymm5, ymm5, ymm7
        vpunpckldq ymm6, ymm6, ymm5
        vpshufd ymm7, ymm6, 0x1E
        vmovdqa ymmword ptr [rsp+0x40], ymm13
        vmovdqa ymmword ptr [rsp+0x80], ymm12
        vmovdqa ymm12, ymmword ptr [rsp+0x60]
        vmovdqa ymm13, ymmword ptr [rsp+0xA0]
        vshufps ymm5, ymm12, ymm13, 214
        vpshufd ymm6, ymm12, 0x0F
        vpshufd ymm12, ymm5, 0x39
        vshufps ymm5, ymm14, ymm15, 250
        vpblendd ymm6, ymm6, ymm5, 0xAA
        vpunpcklqdq ymm5, ymm15, ymm13
        vpblendd ymm5, ymm5, ymm14, 0x88
        vpshufd ymm5, ymm5, 0x78
        vpunpckhdq ymm13, ymm13, ymm15
        vpunpckldq ymm14, ymm14, ymm13
        vpshufd ymm15, ymm14, 0x1E
        vmovdqa ymm13, ymm6
        vmovdqa ymm14, ymm5
        vmovdqa ymm5, ymmword ptr [rsp+0x40]
        vmovdqa ymm6, ymmword ptr [rsp+0x80]
        jmp     9b
9:
        vpxor   ymm0, ymm0, ymm2
        vpxor   ymm1, ymm1, ymm3
        vpxor   ymm8, ymm8, ymm10
        vpxor   ymm9, ymm9, ymm11
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        vmovdqu xmmword ptr [rbx], xmm0
        vmovdqu xmmword ptr [rbx+0x10], xmm1
        vextracti128 xmmword ptr [rbx+0x20], ymm0, 0x01
        vextracti128 xmmword ptr [rbx+0x30], ymm1, 0x01
        vmovdqu xmmword ptr [rbx+0x40], xmm8
        vmovdqu xmmword ptr [rbx+0x50], xmm9
        vextracti128 xmmword ptr [rbx+0x60], ymm8, 0x01
        vextracti128 xmmword ptr [rbx+0x70], ymm9, 0x01
        vmovaps xmm8, xmmword ptr [rsp+0x280]
        vmovaps xmm0, xmmword ptr [rsp+0x240]
        vmovaps xmm1, xmmword ptr [rsp+0x250]
        vmovaps xmm2, xmmword ptr [rsp+0x260]
        vmovaps xmm3, xmmword ptr [rsp+0x270]
        vblendvps xmm0, xmm0, xmm1, xmm8
        vblendvps xmm2, xmm2, xmm3, xmm8
        vmovaps xmmword ptr [rsp+0x240], xmm0
        vmovaps xmmword ptr [rsp+0x260], xmm2
        add     rbx, 128
        add     rdi, 32
        sub     rsi, 4
3:
        test    rsi, 0x2
        je      3f
        vbroadcasti128 ymm0, xmmword ptr [rcx]
        vbroadcasti128 ymm1, xmmword ptr [rcx+0x10]
        vmovd   xmm13, dword ptr [rsp+0x240]
        vpinsrd xmm13, xmm13, dword ptr [rsp+0x260], 1
        vpinsrd xmm13, xmm13, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        vmovd   xmm14, dword ptr [rsp+0x244]
        vpinsrd xmm14, xmm14, dword ptr [rsp+0x264], 1
        vpinsrd xmm14, xmm14, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        vinserti128 ymm13, ymm13, xmm14, 0x01
        vbroadcasti128 ymm14, xmmword ptr [{DATA}+{ROT16}+rip]
        vbroadcasti128 ymm15, xmmword ptr [{DATA}+{ROT8}+rip]
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
.p2align  5
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        mov     dword ptr [rsp+0x200], eax
        vbroadcasti128 ymm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        vpbroadcastd ymm8, dword ptr [rsp+0x200]
        vpblendd ymm3, ymm13, ymm8, 0x88
        vmovups ymm8, ymmword ptr [r8+rdx-0x40]
        vinsertf128 ymm8, ymm8, xmmword ptr [r9+rdx-0x40], 0x01
        vmovups ymm9, ymmword ptr [r8+rdx-0x30]
        vinsertf128 ymm9, ymm9, xmmword ptr [r9+rdx-0x30], 0x01
        vshufps ymm4, ymm8, ymm9, 136
        vshufps ymm5, ymm8, ymm9, 221
        vmovups ymm8, ymmword ptr [r8+rdx-0x20]
        vinsertf128 ymm8, ymm8, xmmword ptr [r9+rdx-0x20], 0x01
        vmovups ymm9, ymmword ptr [r8+rdx-0x10]
        vinsertf128 ymm9, ymm9, xmmword ptr [r9+rdx-0x10], 0x01
        vshufps ymm6, ymm8, ymm9, 136
        vshufps ymm7, ymm8, ymm9, 221
        vpshufd ymm6, ymm6, 0x93
        vpshufd ymm7, ymm7, 0x93
        mov     al, 7
9:
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm0, ymm0, ymm1
        vpxor   ymm3, ymm3, ymm0
        vpshufb ymm3, ymm3, ymm14
        vpaddd  ymm2, ymm2, ymm3
        vpxor   ymm1, ymm1, ymm2
        vpsrld  ymm8, ymm1, 12
        vpslld  ymm1, ymm1, 20
        vpor    ymm1, ymm1, ymm8
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm0, ymm0, ymm1
        vpxor   ymm3, ymm3, ymm0
        vpshufb ymm3, ymm3, ymm15
        vpaddd  ymm2, ymm2, ymm3
        vpxor   ymm1, ymm1, ymm2
        vpsrld  ymm8, ymm1, 7
        vpslld  ymm1, ymm1, 25
        vpor    ymm1, ymm1, ymm8
        vpshufd ymm0, ymm0, 0x93
        vpshufd ymm3, ymm3, 0x4E
        vpshufd ymm2, ymm2, 0x39
        vpaddd  ymm0, ymm0, ymm6
        vpaddd  ymm0, ymm0, ymm1
        vpxor   ymm3, ymm3, ymm0
        vpshufb ymm3, ymm3, ymm14
        vpaddd  ymm2, ymm2, ymm3
        vpxor   ymm1, ymm1, ymm2
        vpsrld  ymm8, ymm1, 12
        vpslld  ymm1, ymm1, 20
        vpor    ymm1, ymm1, ymm8
        vpaddd  ymm0, ymm0, ymm7
        vpaddd  ymm0, ymm0, ymm1
        vpxor   ymm3, ymm3, ymm0
        vpshufb ymm3, ymm3, ymm15
        vpaddd  ymm2, ymm2, ymm3
        vpxor   ymm1, ymm1, ymm2
        vpsrld  ymm8, ymm1, 7
        vpslld  ymm1, ymm1, 25
        vpor    ymm1, ymm1, ymm8
        vpshufd ymm0, ymm0, 0x39
        vpshufd ymm3, ymm3, 0x4E
        vpshufd ymm2, ymm2, 0x93
        dec     al
        jz      9f
        vshufps ymm8, ymm4, ymm5, 214
        vpshufd ymm9, ymm4, 0x0F
        vpshufd ymm4, ymm8, 0x39
        vshufps ymm8, ymm6, ymm7, 250
        vpblendd ymm9, ymm9, ymm8, 0xAA
        vpunpcklqdq ymm8, ymm7, ymm5
        vpblendd ymm8, ymm8, ymm6, 0x88
        vpshufd ymm8, ymm8, 0x78
        vpunpckhdq ymm5, ymm5, ymm7
        vpunpckldq ymm6, ymm6, ymm5
        vpshufd ymm7, ymm6, 0x1E
        vmovdqa ymm5, ymm9
        vmovdqa ymm6, ymm8
        jmp     9b
9:
        vpxor   ymm0, ymm0, ymm2
        vpxor   ymm1, ymm1, ymm3
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        vmovdqu xmmword ptr [rbx], xmm0
        vmovdqu xmmword ptr [rbx+0x10], xmm1
        vextracti128 xmmword ptr [rbx+0x20], ymm0, 0x01
        vextracti128 xmmword ptr [rbx+0x30], ymm1, 0x01
        vmovaps ymm8, ymmword ptr [rsp+0x280]
        vmovaps ymm0, ymmword ptr [rsp+0x240]
        vmovups ymm1, ymmword ptr [rsp+0x248]
        vmovaps ymm2, ymmword ptr [rsp+0x260]
        vmovups ymm3, ymmword ptr [rsp+0x268]
        vblendvps ymm0, ymm0, ymm1, ymm8
        vblendvps ymm2, ymm2, ymm3, ymm8
        vmovaps ymmword ptr [rsp+0x240], ymm0
        vmovaps ymmword ptr [rsp+0x260], ymm2
        add     rbx, 64
        add     rdi, 16
        sub     rsi, 2
3:
        test    rsi, 0x1
        je      4b
        vmovdqu xmm0, xmmword ptr [rcx]
        vmovdqu xmm1, xmmword ptr [rcx+0x10]
        vmovd   xmm3, dword ptr [rsp+0x240]
        vpinsrd xmm3, xmm3, dword ptr [rsp+0x260], 1
        vpinsrd xmm13, xmm3, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        vmovdqa xmm14, xmmword ptr [{DATA}+{ROT16}+rip]
        vmovdqa xmm15, xmmword ptr [{DATA}+{ROT8}+rip]
        mov     r8, qword ptr [rdi]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
.p2align  5
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        vmovdqa xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        vmovdqa xmm3, xmm13
        vpinsrd xmm3, xmm3, eax, 3
        vmovups xmm8, xmmword ptr [r8+rdx-0x40]
        vmovups xmm9, xmmword ptr [r8+rdx-0x30]
        vshufps xmm4, xmm8, xmm9, 136
        vshufps xmm5, xmm8, xmm9, 221
        vmovups xmm8, xmmword ptr [r8+rdx-0x20]
        vmovups xmm9, xmmword ptr [r8+rdx-0x10]
        vshufps xmm6, xmm8, xmm9, 136
        vshufps xmm7, xmm8, xmm9, 221
        vpshufd xmm6, xmm6, 0x93
        vpshufd xmm7, xmm7, 0x93
        mov     al, 7
9:
        vpaddd  xmm0, xmm0, xmm4
        vpaddd  xmm0, xmm0, xmm1
        vpxor   xmm3, xmm3, xmm0
        vpshufb xmm3, xmm3, xmm14
        vpaddd  xmm2, xmm2, xmm3
        vpxor   xmm1, xmm1, xmm2
        vpsrld  xmm8, xmm1, 12
        vpslld  xmm1, xmm1, 20
        vpor    xmm1, xmm1, xmm8
        vpaddd  xmm0, xmm0, xmm5
        vpaddd  xmm0, xmm0, xmm1
        vpxor   xmm3, xmm3, xmm0
        vpshufb xmm3, xmm3, xmm15
        vpaddd  xmm2, xmm2, xmm3
        vpxor   xmm1, xmm1, xmm2
        vpsrld  xmm8, xmm1, 7
        vpslld  xmm1, xmm1, 25
        vpor    xmm1, xmm1, xmm8
        vpshufd xmm0, xmm0, 0x93
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x39
        vpaddd  xmm0, xmm0, xmm6
        vpaddd  xmm0, xmm0, xmm1
        vpxor   xmm3, xmm3, xmm0
        vpshufb xmm3, xmm3, xmm14
        vpaddd  xmm2, xmm2, xmm3
        vpxor   xmm1, xmm1, xmm2
        vpsrld  xmm8, xmm1, 12
        vpslld  xmm1, xmm1, 20
        vpor    xmm1, xmm1, xmm8
        vpaddd  xmm0, xmm0, xmm7
        vpaddd  xmm0, xmm0, xmm1
        vpxor   xmm3, xmm3, xmm0
        vpshufb xmm3, xmm3, xmm15
        vpaddd  xmm2, xmm2, xmm3
        vpxor   xmm1, xmm1, xmm2
        vpsrld  xmm8, xmm1, 7
        vpslld  xmm1, xmm1, 25
        vpor    xmm1, xmm1, xmm8
        vpshufd xmm0, xmm0, 0x39
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x93
        dec     al
        jz      9f
        vshufps xmm8, xmm4, xmm5, 214
        vpshufd xmm9, xmm4, 0x0F
        vpshufd xmm4, xmm8, 0x39
        vshufps xmm8, xmm6, xmm7, 250
        vpblendd xmm9, xmm9, xmm8, 0xAA
        vpunpcklqdq xmm8, xmm7, xmm5
        vpblendd xmm8, xmm8, xmm6, 0x88
        vpshufd xmm8, xmm8, 0x78
        vpunpckhdq xmm5, xmm5, xmm7
        vpunpckldq xmm6, xmm6, xmm5
        vpshufd xmm7, xmm6, 0x1E
        vmovdqa xmm5, xmm9
        vmovdqa xmm6, xmm8
        jmp     9b
9:
        vpxor   xmm0, xmm0, xmm2
        vpxor   xmm1, xmm1, xmm3
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        vmovdqu xmmword ptr [rbx], xmm0
        vmovdqu xmmword ptr [rbx+0x10], xmm1
        jmp     4b
"#,
            DATA = sym DATA,
            ADD0 = const offset_of!(Data, add0),
            ADD1 = const offset_of!(Data, add1),
            CMP_MSB_MASK = const offset_of!(Data, cmp_msb_mask),
            BLAKE3_BLOCK_LEN = const offset_of!(Data, blake3_block_len),
            ROT16 = const offset_of!(Data, rot16),
            BLAKE3_IV_0 = const offset_of!(Data, blake3_iv_0),
            BLAKE3_IV_1 = const offset_of!(Data, blake3_iv_1),
            BLAKE3_IV_2 = const offset_of!(Data, blake3_iv_2),
            BLAKE3_IV_3 = const offset_of!(Data, blake3_iv_3),
            ROT8 = const offset_of!(Data, rot8),
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
        )
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod avx512 {
    use super::{CVWords, IncrementCounter, BLOCK_LEN, IV, OUT_LEN};
    use std::arch::naked_asm;
    use std::mem::offset_of;

    pub(super) const DEGREE: usize = 16;

    #[repr(C, align(64))]
    struct Data {
        index0: [u32; 16],
        index1: [u32; 16],
        add0: [u32; 16],
        add1: u32,
        add16: u32,
        blake3_block_len: u32,
        pad: [u32; 13],
        blake3_iv: [u32; 4],
    }

    static DATA: Data = Data {
        index0: [0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27],
        index1: [4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31],
        add0: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        add1: 1,
        add16: 16,
        blake3_block_len: BLOCK_LEN as u32,
        pad: [0; 13],
        blake3_iv: [IV[0], IV[1], IV[2], IV[3]],
    };

    const _: () = assert!(offset_of!(Data, blake3_iv) == 256);

    asm_compress_fns!(blake3_compress_in_place_avx512, blake3_compress_xof_avx512);
    asm_hash_many_fn!(blake3_hash_many_avx512);

    #[inline]
    pub(super) unsafe fn xof_many(
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
        out: &mut [u8],
    ) {
        debug_assert_eq!(0, out.len() % BLOCK_LEN, "whole blocks only");
        unsafe {
            blake3_xof_many_avx512(
                cv.as_ptr(),
                block.as_ptr(),
                block_len,
                counter,
                flags,
                out.as_mut_ptr(),
                out.len() / BLOCK_LEN,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[unsafe(naked)]
    unsafe extern "C" fn blake3_hash_many_avx512(
        inputs: *const *const u8,
        num_inputs: usize,
        blocks: usize,
        key: *const u32,
        counter: u64,
        increment_counter: bool,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: *mut u8,
    ) {
        naked_asm!(
            r#"
.p2align  6
        push    r15
        push    r14
        push    r13
        push    r12
        push    rbx
        push    rbp
        mov     rbp, rsp
        sub     rsp, 144
        and     rsp, 0xFFFFFFFFFFFFFFC0
        neg     r9
        kmovw   k1, r9d
        vmovd   xmm0, r8d
        vpbroadcastd ymm0, xmm0
        shr     r8, 32
        vmovd   xmm1, r8d
        vpbroadcastd ymm1, xmm1
        vmovdqa ymm4, ymm1
        vmovdqa ymm5, ymm1
        vpaddd  ymm2, ymm0, ymmword ptr [{DATA}+{ADD0}+rip]
        vpaddd  ymm3, ymm0, ymmword ptr [{DATA}+{ADD0}+32+rip]
        vpcmpltud k2, ymm2, ymm0
        vpcmpltud k3, ymm3, ymm0
        vpaddd  ymm4 {{k2}}, ymm4, dword ptr [{DATA}+{ADD1}+rip] {{1to8}}
        vpaddd  ymm5 {{k3}}, ymm5, dword ptr [{DATA}+{ADD1}+rip] {{1to8}}
        knotw   k2, k1
        vmovdqa32 ymm2 {{k2}}, ymm0
        vmovdqa32 ymm3 {{k2}}, ymm0
        vmovdqa32 ymm4 {{k2}}, ymm1
        vmovdqa32 ymm5 {{k2}}, ymm1
        vmovdqa ymmword ptr [rsp], ymm2
        vmovdqa ymmword ptr [rsp+0x1*0x20], ymm3
        vmovdqa ymmword ptr [rsp+0x2*0x20], ymm4
        vmovdqa ymmword ptr [rsp+0x3*0x20], ymm5
        shl     rdx, 6
        mov     qword ptr [rsp+0x80], rdx
        cmp     rsi, 16
        jc      3f
2:
        vpbroadcastd zmm0, dword ptr [rcx]
        vpbroadcastd zmm1, dword ptr [rcx+0x1*0x4]
        vpbroadcastd zmm2, dword ptr [rcx+0x2*0x4]
        vpbroadcastd zmm3, dword ptr [rcx+0x3*0x4]
        vpbroadcastd zmm4, dword ptr [rcx+0x4*0x4]
        vpbroadcastd zmm5, dword ptr [rcx+0x5*0x4]
        vpbroadcastd zmm6, dword ptr [rcx+0x6*0x4]
        vpbroadcastd zmm7, dword ptr [rcx+0x7*0x4]
        movzx   eax, byte ptr [rbp+0x38]
        movzx   ebx, byte ptr [rbp+0x40]
        or      eax, ebx
        xor     edx, edx
.p2align 5
9:
        movzx   ebx, byte ptr [rbp+0x48]
        or      ebx, eax
        add     rdx, 64
        cmp     rdx, qword ptr [rsp+0x80]
        cmove   eax, ebx
        mov     dword ptr [rsp+0x88], eax
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        mov     r12, qword ptr [rdi+0x40]
        mov     r13, qword ptr [rdi+0x48]
        mov     r14, qword ptr [rdi+0x50]
        mov     r15, qword ptr [rdi+0x58]
        vmovdqu32 ymm16, ymmword ptr [rdx+r8-0x2*0x20]
        vinserti64x4 zmm16, zmm16, ymmword ptr [rdx+r12-0x2*0x20], 0x01
        vmovdqu32 ymm17, ymmword ptr [rdx+r9-0x2*0x20]
        vinserti64x4 zmm17, zmm17, ymmword ptr [rdx+r13-0x2*0x20], 0x01
        vpunpcklqdq zmm8, zmm16, zmm17
        vpunpckhqdq zmm9, zmm16, zmm17
        vmovdqu32 ymm18, ymmword ptr [rdx+r10-0x2*0x20]
        vinserti64x4 zmm18, zmm18, ymmword ptr [rdx+r14-0x2*0x20], 0x01
        vmovdqu32 ymm19, ymmword ptr [rdx+r11-0x2*0x20]
        vinserti64x4 zmm19, zmm19, ymmword ptr [rdx+r15-0x2*0x20], 0x01
        vpunpcklqdq zmm10, zmm18, zmm19
        vpunpckhqdq zmm11, zmm18, zmm19
        mov     r8, qword ptr [rdi+0x20]
        mov     r9, qword ptr [rdi+0x28]
        mov     r10, qword ptr [rdi+0x30]
        mov     r11, qword ptr [rdi+0x38]
        mov     r12, qword ptr [rdi+0x60]
        mov     r13, qword ptr [rdi+0x68]
        mov     r14, qword ptr [rdi+0x70]
        mov     r15, qword ptr [rdi+0x78]
        vmovdqu32 ymm16, ymmword ptr [rdx+r8-0x2*0x20]
        vinserti64x4 zmm16, zmm16, ymmword ptr [rdx+r12-0x2*0x20], 0x01
        vmovdqu32 ymm17, ymmword ptr [rdx+r9-0x2*0x20]
        vinserti64x4 zmm17, zmm17, ymmword ptr [rdx+r13-0x2*0x20], 0x01
        vpunpcklqdq zmm12, zmm16, zmm17
        vpunpckhqdq zmm13, zmm16, zmm17
        vmovdqu32 ymm18, ymmword ptr [rdx+r10-0x2*0x20]
        vinserti64x4 zmm18, zmm18, ymmword ptr [rdx+r14-0x2*0x20], 0x01
        vmovdqu32 ymm19, ymmword ptr [rdx+r11-0x2*0x20]
        vinserti64x4 zmm19, zmm19, ymmword ptr [rdx+r15-0x2*0x20], 0x01
        vpunpcklqdq zmm14, zmm18, zmm19
        vpunpckhqdq zmm15, zmm18, zmm19
        vmovdqa32 zmm27, zmmword ptr [{DATA}+{INDEX0}+rip]
        vmovdqa32 zmm31, zmmword ptr [{DATA}+{INDEX1}+rip]
        vshufps zmm16, zmm8, zmm10, 136
        vshufps zmm17, zmm12, zmm14, 136
        vmovdqa32 zmm20, zmm16
        vpermt2d zmm16, zmm27, zmm17
        vpermt2d zmm20, zmm31, zmm17
        vshufps zmm17, zmm8, zmm10, 221
        vshufps zmm30, zmm12, zmm14, 221
        vmovdqa32 zmm21, zmm17
        vpermt2d zmm17, zmm27, zmm30
        vpermt2d zmm21, zmm31, zmm30
        vshufps zmm18, zmm9, zmm11, 136
        vshufps zmm8, zmm13, zmm15, 136
        vmovdqa32 zmm22, zmm18
        vpermt2d zmm18, zmm27, zmm8
        vpermt2d zmm22, zmm31, zmm8
        vshufps zmm19, zmm9, zmm11, 221
        vshufps zmm8, zmm13, zmm15, 221
        vmovdqa32 zmm23, zmm19
        vpermt2d zmm19, zmm27, zmm8
        vpermt2d zmm23, zmm31, zmm8
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        mov     r12, qword ptr [rdi+0x40]
        mov     r13, qword ptr [rdi+0x48]
        mov     r14, qword ptr [rdi+0x50]
        mov     r15, qword ptr [rdi+0x58]
        vmovdqu32 ymm24, ymmword ptr [r8+rdx-0x1*0x20]
        vinserti64x4 zmm24, zmm24, ymmword ptr [r12+rdx-0x1*0x20], 0x01
        vmovdqu32 ymm25, ymmword ptr [r9+rdx-0x1*0x20]
        vinserti64x4 zmm25, zmm25, ymmword ptr [r13+rdx-0x1*0x20], 0x01
        vpunpcklqdq zmm8, zmm24, zmm25
        vpunpckhqdq zmm9, zmm24, zmm25
        vmovdqu32 ymm24, ymmword ptr [r10+rdx-0x1*0x20]
        vinserti64x4 zmm24, zmm24, ymmword ptr [r14+rdx-0x1*0x20], 0x01
        vmovdqu32 ymm25, ymmword ptr [r11+rdx-0x1*0x20]
        vinserti64x4 zmm25, zmm25, ymmword ptr [r15+rdx-0x1*0x20], 0x01
        vpunpcklqdq zmm10, zmm24, zmm25
        vpunpckhqdq zmm11, zmm24, zmm25
        prefetcht0 [r8+rdx+0x80]
        prefetcht0 [r12+rdx+0x80]
        prefetcht0 [r9+rdx+0x80]
        prefetcht0 [r13+rdx+0x80]
        prefetcht0 [r10+rdx+0x80]
        prefetcht0 [r14+rdx+0x80]
        prefetcht0 [r11+rdx+0x80]
        prefetcht0 [r15+rdx+0x80]
        mov     r8, qword ptr [rdi+0x20]
        mov     r9, qword ptr [rdi+0x28]
        mov     r10, qword ptr [rdi+0x30]
        mov     r11, qword ptr [rdi+0x38]
        mov     r12, qword ptr [rdi+0x60]
        mov     r13, qword ptr [rdi+0x68]
        mov     r14, qword ptr [rdi+0x70]
        mov     r15, qword ptr [rdi+0x78]
        vmovdqu32 ymm24, ymmword ptr [r8+rdx-0x1*0x20]
        vinserti64x4 zmm24, zmm24, ymmword ptr [r12+rdx-0x1*0x20], 0x01
        vmovdqu32 ymm25, ymmword ptr [r9+rdx-0x1*0x20]
        vinserti64x4 zmm25, zmm25, ymmword ptr [r13+rdx-0x1*0x20], 0x01
        vpunpcklqdq zmm12, zmm24, zmm25
        vpunpckhqdq zmm13, zmm24, zmm25
        vmovdqu32 ymm24, ymmword ptr [r10+rdx-0x1*0x20]
        vinserti64x4 zmm24, zmm24, ymmword ptr [r14+rdx-0x1*0x20], 0x01
        vmovdqu32 ymm25, ymmword ptr [r11+rdx-0x1*0x20]
        vinserti64x4 zmm25, zmm25, ymmword ptr [r15+rdx-0x1*0x20], 0x01
        vpunpcklqdq zmm14, zmm24, zmm25
        vpunpckhqdq zmm15, zmm24, zmm25
        prefetcht0 [r8+rdx+0x80]
        prefetcht0 [r12+rdx+0x80]
        prefetcht0 [r9+rdx+0x80]
        prefetcht0 [r13+rdx+0x80]
        prefetcht0 [r10+rdx+0x80]
        prefetcht0 [r14+rdx+0x80]
        prefetcht0 [r11+rdx+0x80]
        prefetcht0 [r15+rdx+0x80]
        vshufps zmm24, zmm8, zmm10, 136
        vshufps zmm30, zmm12, zmm14, 136
        vmovdqa32 zmm28, zmm24
        vpermt2d zmm24, zmm27, zmm30
        vpermt2d zmm28, zmm31, zmm30
        vshufps zmm25, zmm8, zmm10, 221
        vshufps zmm30, zmm12, zmm14, 221
        vmovdqa32 zmm29, zmm25
        vpermt2d zmm25, zmm27, zmm30
        vpermt2d zmm29, zmm31, zmm30
        vshufps zmm26, zmm9, zmm11, 136
        vshufps zmm8, zmm13, zmm15, 136
        vmovdqa32 zmm30, zmm26
        vpermt2d zmm26, zmm27, zmm8
        vpermt2d zmm30, zmm31, zmm8
        vshufps zmm8, zmm9, zmm11, 221
        vshufps zmm10, zmm13, zmm15, 221
        vpermi2d zmm27, zmm8, zmm10
        vpermi2d zmm31, zmm8, zmm10
        vpbroadcastd zmm8, dword ptr [{DATA}+{BLAKE3_IV_0}+rip]
        vpbroadcastd zmm9, dword ptr [{DATA}+{BLAKE3_IV_1}+rip]
        vpbroadcastd zmm10, dword ptr [{DATA}+{BLAKE3_IV_2}+rip]
        vpbroadcastd zmm11, dword ptr [{DATA}+{BLAKE3_IV_3}+rip]
        vmovdqa32 zmm12, zmmword ptr [rsp]
        vmovdqa32 zmm13, zmmword ptr [rsp+0x1*0x40]
        vpbroadcastd zmm14, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip]
        vpbroadcastd zmm15, dword ptr [rsp+0x22*0x4]
        vpaddd  zmm0, zmm0, zmm16
        vpaddd  zmm1, zmm1, zmm18
        vpaddd  zmm2, zmm2, zmm20
        vpaddd  zmm3, zmm3, zmm22
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vprord  zmm15, zmm15, 16
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 12
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vpaddd  zmm0, zmm0, zmm17
        vpaddd  zmm1, zmm1, zmm19
        vpaddd  zmm2, zmm2, zmm21
        vpaddd  zmm3, zmm3, zmm23
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vprord  zmm15, zmm15, 8
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 7
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vpaddd  zmm0, zmm0, zmm24
        vpaddd  zmm1, zmm1, zmm26
        vpaddd  zmm2, zmm2, zmm28
        vpaddd  zmm3, zmm3, zmm30
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 16
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vprord  zmm4, zmm4, 12
        vpaddd  zmm0, zmm0, zmm25
        vpaddd  zmm1, zmm1, zmm27
        vpaddd  zmm2, zmm2, zmm29
        vpaddd  zmm3, zmm3, zmm31
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 8
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vprord  zmm4, zmm4, 7
        vpaddd  zmm0, zmm0, zmm18
        vpaddd  zmm1, zmm1, zmm19
        vpaddd  zmm2, zmm2, zmm23
        vpaddd  zmm3, zmm3, zmm20
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vprord  zmm15, zmm15, 16
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 12
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vpaddd  zmm0, zmm0, zmm22
        vpaddd  zmm1, zmm1, zmm26
        vpaddd  zmm2, zmm2, zmm16
        vpaddd  zmm3, zmm3, zmm29
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vprord  zmm15, zmm15, 8
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 7
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vpaddd  zmm0, zmm0, zmm17
        vpaddd  zmm1, zmm1, zmm28
        vpaddd  zmm2, zmm2, zmm25
        vpaddd  zmm3, zmm3, zmm31
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 16
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vprord  zmm4, zmm4, 12
        vpaddd  zmm0, zmm0, zmm27
        vpaddd  zmm1, zmm1, zmm21
        vpaddd  zmm2, zmm2, zmm30
        vpaddd  zmm3, zmm3, zmm24
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 8
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vprord  zmm4, zmm4, 7
        vpaddd  zmm0, zmm0, zmm19
        vpaddd  zmm1, zmm1, zmm26
        vpaddd  zmm2, zmm2, zmm29
        vpaddd  zmm3, zmm3, zmm23
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vprord  zmm15, zmm15, 16
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 12
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vpaddd  zmm0, zmm0, zmm20
        vpaddd  zmm1, zmm1, zmm28
        vpaddd  zmm2, zmm2, zmm18
        vpaddd  zmm3, zmm3, zmm30
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vprord  zmm15, zmm15, 8
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 7
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vpaddd  zmm0, zmm0, zmm22
        vpaddd  zmm1, zmm1, zmm25
        vpaddd  zmm2, zmm2, zmm27
        vpaddd  zmm3, zmm3, zmm24
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 16
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vprord  zmm4, zmm4, 12
        vpaddd  zmm0, zmm0, zmm21
        vpaddd  zmm1, zmm1, zmm16
        vpaddd  zmm2, zmm2, zmm31
        vpaddd  zmm3, zmm3, zmm17
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 8
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vprord  zmm4, zmm4, 7
        vpaddd  zmm0, zmm0, zmm26
        vpaddd  zmm1, zmm1, zmm28
        vpaddd  zmm2, zmm2, zmm30
        vpaddd  zmm3, zmm3, zmm29
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vprord  zmm15, zmm15, 16
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 12
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vpaddd  zmm0, zmm0, zmm23
        vpaddd  zmm1, zmm1, zmm25
        vpaddd  zmm2, zmm2, zmm19
        vpaddd  zmm3, zmm3, zmm31
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vprord  zmm15, zmm15, 8
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 7
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vpaddd  zmm0, zmm0, zmm20
        vpaddd  zmm1, zmm1, zmm27
        vpaddd  zmm2, zmm2, zmm21
        vpaddd  zmm3, zmm3, zmm17
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 16
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vprord  zmm4, zmm4, 12
        vpaddd  zmm0, zmm0, zmm16
        vpaddd  zmm1, zmm1, zmm18
        vpaddd  zmm2, zmm2, zmm24
        vpaddd  zmm3, zmm3, zmm22
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 8
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vprord  zmm4, zmm4, 7
        vpaddd  zmm0, zmm0, zmm28
        vpaddd  zmm1, zmm1, zmm25
        vpaddd  zmm2, zmm2, zmm31
        vpaddd  zmm3, zmm3, zmm30
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vprord  zmm15, zmm15, 16
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 12
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vpaddd  zmm0, zmm0, zmm29
        vpaddd  zmm1, zmm1, zmm27
        vpaddd  zmm2, zmm2, zmm26
        vpaddd  zmm3, zmm3, zmm24
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vprord  zmm15, zmm15, 8
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 7
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vpaddd  zmm0, zmm0, zmm23
        vpaddd  zmm1, zmm1, zmm21
        vpaddd  zmm2, zmm2, zmm16
        vpaddd  zmm3, zmm3, zmm22
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 16
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vprord  zmm4, zmm4, 12
        vpaddd  zmm0, zmm0, zmm18
        vpaddd  zmm1, zmm1, zmm19
        vpaddd  zmm2, zmm2, zmm17
        vpaddd  zmm3, zmm3, zmm20
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 8
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vprord  zmm4, zmm4, 7
        vpaddd  zmm0, zmm0, zmm25
        vpaddd  zmm1, zmm1, zmm27
        vpaddd  zmm2, zmm2, zmm24
        vpaddd  zmm3, zmm3, zmm31
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vprord  zmm15, zmm15, 16
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 12
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vpaddd  zmm0, zmm0, zmm30
        vpaddd  zmm1, zmm1, zmm21
        vpaddd  zmm2, zmm2, zmm28
        vpaddd  zmm3, zmm3, zmm17
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vprord  zmm15, zmm15, 8
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 7
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vpaddd  zmm0, zmm0, zmm29
        vpaddd  zmm1, zmm1, zmm16
        vpaddd  zmm2, zmm2, zmm18
        vpaddd  zmm3, zmm3, zmm20
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 16
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vprord  zmm4, zmm4, 12
        vpaddd  zmm0, zmm0, zmm19
        vpaddd  zmm1, zmm1, zmm26
        vpaddd  zmm2, zmm2, zmm22
        vpaddd  zmm3, zmm3, zmm23
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 8
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vprord  zmm4, zmm4, 7
        vpaddd  zmm0, zmm0, zmm27
        vpaddd  zmm1, zmm1, zmm21
        vpaddd  zmm2, zmm2, zmm17
        vpaddd  zmm3, zmm3, zmm24
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vprord  zmm15, zmm15, 16
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 12
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vpaddd  zmm0, zmm0, zmm31
        vpaddd  zmm1, zmm1, zmm16
        vpaddd  zmm2, zmm2, zmm25
        vpaddd  zmm3, zmm3, zmm22
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm1, zmm1, zmm5
        vpaddd  zmm2, zmm2, zmm6
        vpaddd  zmm3, zmm3, zmm7
        vpxord  zmm12, zmm12, zmm0
        vpxord  zmm13, zmm13, zmm1
        vpxord  zmm14, zmm14, zmm2
        vpxord  zmm15, zmm15, zmm3
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vprord  zmm15, zmm15, 8
        vpaddd  zmm8, zmm8, zmm12
        vpaddd  zmm9, zmm9, zmm13
        vpaddd  zmm10, zmm10, zmm14
        vpaddd  zmm11, zmm11, zmm15
        vpxord  zmm4, zmm4, zmm8
        vpxord  zmm5, zmm5, zmm9
        vpxord  zmm6, zmm6, zmm10
        vpxord  zmm7, zmm7, zmm11
        vprord  zmm4, zmm4, 7
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vpaddd  zmm0, zmm0, zmm30
        vpaddd  zmm1, zmm1, zmm18
        vpaddd  zmm2, zmm2, zmm19
        vpaddd  zmm3, zmm3, zmm23
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 16
        vprord  zmm12, zmm12, 16
        vprord  zmm13, zmm13, 16
        vprord  zmm14, zmm14, 16
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 12
        vprord  zmm6, zmm6, 12
        vprord  zmm7, zmm7, 12
        vprord  zmm4, zmm4, 12
        vpaddd  zmm0, zmm0, zmm26
        vpaddd  zmm1, zmm1, zmm28
        vpaddd  zmm2, zmm2, zmm20
        vpaddd  zmm3, zmm3, zmm29
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm1, zmm1, zmm6
        vpaddd  zmm2, zmm2, zmm7
        vpaddd  zmm3, zmm3, zmm4
        vpxord  zmm15, zmm15, zmm0
        vpxord  zmm12, zmm12, zmm1
        vpxord  zmm13, zmm13, zmm2
        vpxord  zmm14, zmm14, zmm3
        vprord  zmm15, zmm15, 8
        vprord  zmm12, zmm12, 8
        vprord  zmm13, zmm13, 8
        vprord  zmm14, zmm14, 8
        vpaddd  zmm10, zmm10, zmm15
        vpaddd  zmm11, zmm11, zmm12
        vpaddd  zmm8, zmm8, zmm13
        vpaddd  zmm9, zmm9, zmm14
        vpxord  zmm5, zmm5, zmm10
        vpxord  zmm6, zmm6, zmm11
        vpxord  zmm7, zmm7, zmm8
        vpxord  zmm4, zmm4, zmm9
        vprord  zmm5, zmm5, 7
        vprord  zmm6, zmm6, 7
        vprord  zmm7, zmm7, 7
        vprord  zmm4, zmm4, 7
        vpxord  zmm0, zmm0, zmm8
        vpxord  zmm1, zmm1, zmm9
        vpxord  zmm2, zmm2, zmm10
        vpxord  zmm3, zmm3, zmm11
        vpxord  zmm4, zmm4, zmm12
        vpxord  zmm5, zmm5, zmm13
        vpxord  zmm6, zmm6, zmm14
        vpxord  zmm7, zmm7, zmm15
        movzx   eax, byte ptr [rbp+0x38]
        jne     9b
        mov     rbx, qword ptr [rbp+0x50]
        vpunpckldq zmm16, zmm0, zmm1
        vpunpckhdq zmm17, zmm0, zmm1
        vpunpckldq zmm18, zmm2, zmm3
        vpunpckhdq zmm19, zmm2, zmm3
        vpunpckldq zmm20, zmm4, zmm5
        vpunpckhdq zmm21, zmm4, zmm5
        vpunpckldq zmm22, zmm6, zmm7
        vpunpckhdq zmm23, zmm6, zmm7
        vpunpcklqdq zmm0, zmm16, zmm18
        vpunpckhqdq zmm1, zmm16, zmm18
        vpunpcklqdq zmm2, zmm17, zmm19
        vpunpckhqdq zmm3, zmm17, zmm19
        vpunpcklqdq zmm4, zmm20, zmm22
        vpunpckhqdq zmm5, zmm20, zmm22
        vpunpcklqdq zmm6, zmm21, zmm23
        vpunpckhqdq zmm7, zmm21, zmm23
        vshufi32x4 zmm16, zmm0, zmm4, 0x88
        vshufi32x4 zmm17, zmm1, zmm5, 0x88
        vshufi32x4 zmm18, zmm2, zmm6, 0x88
        vshufi32x4 zmm19, zmm3, zmm7, 0x88
        vshufi32x4 zmm20, zmm0, zmm4, 0xDD
        vshufi32x4 zmm21, zmm1, zmm5, 0xDD
        vshufi32x4 zmm22, zmm2, zmm6, 0xDD
        vshufi32x4 zmm23, zmm3, zmm7, 0xDD
        vshufi32x4 zmm0, zmm16, zmm17, 0x88
        vshufi32x4 zmm1, zmm18, zmm19, 0x88
        vshufi32x4 zmm2, zmm20, zmm21, 0x88
        vshufi32x4 zmm3, zmm22, zmm23, 0x88
        vshufi32x4 zmm4, zmm16, zmm17, 0xDD
        vshufi32x4 zmm5, zmm18, zmm19, 0xDD
        vshufi32x4 zmm6, zmm20, zmm21, 0xDD
        vshufi32x4 zmm7, zmm22, zmm23, 0xDD
        vmovdqu32 zmmword ptr [rbx], zmm0
        vmovdqu32 zmmword ptr [rbx+0x1*0x40], zmm1
        vmovdqu32 zmmword ptr [rbx+0x2*0x40], zmm2
        vmovdqu32 zmmword ptr [rbx+0x3*0x40], zmm3
        vmovdqu32 zmmword ptr [rbx+0x4*0x40], zmm4
        vmovdqu32 zmmword ptr [rbx+0x5*0x40], zmm5
        vmovdqu32 zmmword ptr [rbx+0x6*0x40], zmm6
        vmovdqu32 zmmword ptr [rbx+0x7*0x40], zmm7
        vmovdqa32 zmm0, zmmword ptr [rsp]
        vmovdqa32 zmm1, zmmword ptr [rsp+0x1*0x40]
        vmovdqa32 zmm2, zmm0
        vpaddd  zmm2{{k1}}, zmm0, dword ptr [{DATA}+{ADD16}+rip] {{1to16}}
        vpcmpltud k2, zmm2, zmm0
        vpaddd  zmm1 {{k2}}, zmm1, dword ptr [{DATA}+{ADD1}+rip] {{1to16}}
        vmovdqa32 zmmword ptr [rsp], zmm2
        vmovdqa32 zmmword ptr [rsp+0x1*0x40], zmm1
        add     rdi, 128
        add     rbx, 512
        mov     qword ptr [rbp+0x50], rbx
        sub     rsi, 16
        cmp     rsi, 16
        jnc     2b
        test    rsi, rsi
        jnz     3f
4:
        vzeroupper
        mov     rsp, rbp
        pop     rbp
        pop     rbx
        pop     r12
        pop     r13
        pop     r14
        pop     r15
        ret
.p2align 6
3:
        test    esi, 0x8
        je      3f
        vpbroadcastd ymm0, dword ptr [rcx]
        vpbroadcastd ymm1, dword ptr [rcx+0x4]
        vpbroadcastd ymm2, dword ptr [rcx+0x8]
        vpbroadcastd ymm3, dword ptr [rcx+0xC]
        vpbroadcastd ymm4, dword ptr [rcx+0x10]
        vpbroadcastd ymm5, dword ptr [rcx+0x14]
        vpbroadcastd ymm6, dword ptr [rcx+0x18]
        vpbroadcastd ymm7, dword ptr [rcx+0x1C]
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        mov     r12, qword ptr [rdi+0x20]
        mov     r13, qword ptr [rdi+0x28]
        mov     r14, qword ptr [rdi+0x30]
        mov     r15, qword ptr [rdi+0x38]
        movzx   eax, byte ptr [rbp+0x38]
        movzx   ebx, byte ptr [rbp+0x40]
        or      eax, ebx
        xor     edx, edx
2:
        movzx   ebx, byte ptr [rbp+0x48]
        or      ebx, eax
        add     rdx, 64
        cmp     rdx, qword ptr [rsp+0x80]
        cmove   eax, ebx
        mov     dword ptr [rsp+0x88], eax
        vmovups xmm8, xmmword ptr [r8+rdx-0x40]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x40], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x40]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x40], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x40]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x40], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x40]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x40], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm16, ymm12, ymm14, 136
        vshufps ymm17, ymm12, ymm14, 221
        vshufps ymm18, ymm13, ymm15, 136
        vshufps ymm19, ymm13, ymm15, 221
        vmovups xmm8, xmmword ptr [r8+rdx-0x30]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x30], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x30]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x30], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x30]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x30], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x30]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x30], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm20, ymm12, ymm14, 136
        vshufps ymm21, ymm12, ymm14, 221
        vshufps ymm22, ymm13, ymm15, 136
        vshufps ymm23, ymm13, ymm15, 221
        vmovups xmm8, xmmword ptr [r8+rdx-0x20]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x20], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x20]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x20], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x20]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x20], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x20]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x20], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm24, ymm12, ymm14, 136
        vshufps ymm25, ymm12, ymm14, 221
        vshufps ymm26, ymm13, ymm15, 136
        vshufps ymm27, ymm13, ymm15, 221
        vmovups xmm8, xmmword ptr [r8+rdx-0x10]
        vinsertf128 ymm8, ymm8, xmmword ptr [r12+rdx-0x10], 0x01
        vmovups xmm9, xmmword ptr [r9+rdx-0x10]
        vinsertf128 ymm9, ymm9, xmmword ptr [r13+rdx-0x10], 0x01
        vunpcklpd ymm12, ymm8, ymm9
        vunpckhpd ymm13, ymm8, ymm9
        vmovups xmm10, xmmword ptr [r10+rdx-0x10]
        vinsertf128 ymm10, ymm10, xmmword ptr [r14+rdx-0x10], 0x01
        vmovups xmm11, xmmword ptr [r11+rdx-0x10]
        vinsertf128 ymm11, ymm11, xmmword ptr [r15+rdx-0x10], 0x01
        vunpcklpd ymm14, ymm10, ymm11
        vunpckhpd ymm15, ymm10, ymm11
        vshufps ymm28, ymm12, ymm14, 136
        vshufps ymm29, ymm12, ymm14, 221
        vshufps ymm30, ymm13, ymm15, 136
        vshufps ymm31, ymm13, ymm15, 221
        vpbroadcastd ymm8, dword ptr [{DATA}+{BLAKE3_IV_0}+rip]
        vpbroadcastd ymm9, dword ptr [{DATA}+{BLAKE3_IV_1}+rip]
        vpbroadcastd ymm10, dword ptr [{DATA}+{BLAKE3_IV_2}+rip]
        vpbroadcastd ymm11, dword ptr [{DATA}+{BLAKE3_IV_3}+rip]
        vmovdqa ymm12, ymmword ptr [rsp]
        vmovdqa ymm13, ymmword ptr [rsp+0x40]
        vpbroadcastd ymm14, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip]
        vpbroadcastd ymm15, dword ptr [rsp+0x88]
        vpaddd  ymm0, ymm0, ymm16
        vpaddd  ymm1, ymm1, ymm18
        vpaddd  ymm2, ymm2, ymm20
        vpaddd  ymm3, ymm3, ymm22
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vprord  ymm15, ymm15, 16
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 12
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vpaddd  ymm0, ymm0, ymm17
        vpaddd  ymm1, ymm1, ymm19
        vpaddd  ymm2, ymm2, ymm21
        vpaddd  ymm3, ymm3, ymm23
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vprord  ymm15, ymm15, 8
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 7
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vpaddd  ymm0, ymm0, ymm24
        vpaddd  ymm1, ymm1, ymm26
        vpaddd  ymm2, ymm2, ymm28
        vpaddd  ymm3, ymm3, ymm30
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 16
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vprord  ymm4, ymm4, 12
        vpaddd  ymm0, ymm0, ymm25
        vpaddd  ymm1, ymm1, ymm27
        vpaddd  ymm2, ymm2, ymm29
        vpaddd  ymm3, ymm3, ymm31
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 8
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vprord  ymm4, ymm4, 7
        vpaddd  ymm0, ymm0, ymm18
        vpaddd  ymm1, ymm1, ymm19
        vpaddd  ymm2, ymm2, ymm23
        vpaddd  ymm3, ymm3, ymm20
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vprord  ymm15, ymm15, 16
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 12
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vpaddd  ymm0, ymm0, ymm22
        vpaddd  ymm1, ymm1, ymm26
        vpaddd  ymm2, ymm2, ymm16
        vpaddd  ymm3, ymm3, ymm29
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vprord  ymm15, ymm15, 8
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 7
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vpaddd  ymm0, ymm0, ymm17
        vpaddd  ymm1, ymm1, ymm28
        vpaddd  ymm2, ymm2, ymm25
        vpaddd  ymm3, ymm3, ymm31
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 16
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vprord  ymm4, ymm4, 12
        vpaddd  ymm0, ymm0, ymm27
        vpaddd  ymm1, ymm1, ymm21
        vpaddd  ymm2, ymm2, ymm30
        vpaddd  ymm3, ymm3, ymm24
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 8
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vprord  ymm4, ymm4, 7
        vpaddd  ymm0, ymm0, ymm19
        vpaddd  ymm1, ymm1, ymm26
        vpaddd  ymm2, ymm2, ymm29
        vpaddd  ymm3, ymm3, ymm23
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vprord  ymm15, ymm15, 16
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 12
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vpaddd  ymm0, ymm0, ymm20
        vpaddd  ymm1, ymm1, ymm28
        vpaddd  ymm2, ymm2, ymm18
        vpaddd  ymm3, ymm3, ymm30
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vprord  ymm15, ymm15, 8
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 7
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vpaddd  ymm0, ymm0, ymm22
        vpaddd  ymm1, ymm1, ymm25
        vpaddd  ymm2, ymm2, ymm27
        vpaddd  ymm3, ymm3, ymm24
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 16
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vprord  ymm4, ymm4, 12
        vpaddd  ymm0, ymm0, ymm21
        vpaddd  ymm1, ymm1, ymm16
        vpaddd  ymm2, ymm2, ymm31
        vpaddd  ymm3, ymm3, ymm17
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 8
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vprord  ymm4, ymm4, 7
        vpaddd  ymm0, ymm0, ymm26
        vpaddd  ymm1, ymm1, ymm28
        vpaddd  ymm2, ymm2, ymm30
        vpaddd  ymm3, ymm3, ymm29
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vprord  ymm15, ymm15, 16
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 12
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vpaddd  ymm0, ymm0, ymm23
        vpaddd  ymm1, ymm1, ymm25
        vpaddd  ymm2, ymm2, ymm19
        vpaddd  ymm3, ymm3, ymm31
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vprord  ymm15, ymm15, 8
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 7
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vpaddd  ymm0, ymm0, ymm20
        vpaddd  ymm1, ymm1, ymm27
        vpaddd  ymm2, ymm2, ymm21
        vpaddd  ymm3, ymm3, ymm17
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 16
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vprord  ymm4, ymm4, 12
        vpaddd  ymm0, ymm0, ymm16
        vpaddd  ymm1, ymm1, ymm18
        vpaddd  ymm2, ymm2, ymm24
        vpaddd  ymm3, ymm3, ymm22
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 8
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vprord  ymm4, ymm4, 7
        vpaddd  ymm0, ymm0, ymm28
        vpaddd  ymm1, ymm1, ymm25
        vpaddd  ymm2, ymm2, ymm31
        vpaddd  ymm3, ymm3, ymm30
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vprord  ymm15, ymm15, 16
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 12
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vpaddd  ymm0, ymm0, ymm29
        vpaddd  ymm1, ymm1, ymm27
        vpaddd  ymm2, ymm2, ymm26
        vpaddd  ymm3, ymm3, ymm24
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vprord  ymm15, ymm15, 8
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 7
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vpaddd  ymm0, ymm0, ymm23
        vpaddd  ymm1, ymm1, ymm21
        vpaddd  ymm2, ymm2, ymm16
        vpaddd  ymm3, ymm3, ymm22
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 16
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vprord  ymm4, ymm4, 12
        vpaddd  ymm0, ymm0, ymm18
        vpaddd  ymm1, ymm1, ymm19
        vpaddd  ymm2, ymm2, ymm17
        vpaddd  ymm3, ymm3, ymm20
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 8
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vprord  ymm4, ymm4, 7
        vpaddd  ymm0, ymm0, ymm25
        vpaddd  ymm1, ymm1, ymm27
        vpaddd  ymm2, ymm2, ymm24
        vpaddd  ymm3, ymm3, ymm31
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vprord  ymm15, ymm15, 16
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 12
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vpaddd  ymm0, ymm0, ymm30
        vpaddd  ymm1, ymm1, ymm21
        vpaddd  ymm2, ymm2, ymm28
        vpaddd  ymm3, ymm3, ymm17
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vprord  ymm15, ymm15, 8
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 7
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vpaddd  ymm0, ymm0, ymm29
        vpaddd  ymm1, ymm1, ymm16
        vpaddd  ymm2, ymm2, ymm18
        vpaddd  ymm3, ymm3, ymm20
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 16
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vprord  ymm4, ymm4, 12
        vpaddd  ymm0, ymm0, ymm19
        vpaddd  ymm1, ymm1, ymm26
        vpaddd  ymm2, ymm2, ymm22
        vpaddd  ymm3, ymm3, ymm23
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 8
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vprord  ymm4, ymm4, 7
        vpaddd  ymm0, ymm0, ymm27
        vpaddd  ymm1, ymm1, ymm21
        vpaddd  ymm2, ymm2, ymm17
        vpaddd  ymm3, ymm3, ymm24
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vprord  ymm15, ymm15, 16
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 12
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vpaddd  ymm0, ymm0, ymm31
        vpaddd  ymm1, ymm1, ymm16
        vpaddd  ymm2, ymm2, ymm25
        vpaddd  ymm3, ymm3, ymm22
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm1, ymm1, ymm5
        vpaddd  ymm2, ymm2, ymm6
        vpaddd  ymm3, ymm3, ymm7
        vpxord  ymm12, ymm12, ymm0
        vpxord  ymm13, ymm13, ymm1
        vpxord  ymm14, ymm14, ymm2
        vpxord  ymm15, ymm15, ymm3
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vprord  ymm15, ymm15, 8
        vpaddd  ymm8, ymm8, ymm12
        vpaddd  ymm9, ymm9, ymm13
        vpaddd  ymm10, ymm10, ymm14
        vpaddd  ymm11, ymm11, ymm15
        vpxord  ymm4, ymm4, ymm8
        vpxord  ymm5, ymm5, ymm9
        vpxord  ymm6, ymm6, ymm10
        vpxord  ymm7, ymm7, ymm11
        vprord  ymm4, ymm4, 7
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vpaddd  ymm0, ymm0, ymm30
        vpaddd  ymm1, ymm1, ymm18
        vpaddd  ymm2, ymm2, ymm19
        vpaddd  ymm3, ymm3, ymm23
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 16
        vprord  ymm12, ymm12, 16
        vprord  ymm13, ymm13, 16
        vprord  ymm14, ymm14, 16
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 12
        vprord  ymm6, ymm6, 12
        vprord  ymm7, ymm7, 12
        vprord  ymm4, ymm4, 12
        vpaddd  ymm0, ymm0, ymm26
        vpaddd  ymm1, ymm1, ymm28
        vpaddd  ymm2, ymm2, ymm20
        vpaddd  ymm3, ymm3, ymm29
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm1, ymm1, ymm6
        vpaddd  ymm2, ymm2, ymm7
        vpaddd  ymm3, ymm3, ymm4
        vpxord  ymm15, ymm15, ymm0
        vpxord  ymm12, ymm12, ymm1
        vpxord  ymm13, ymm13, ymm2
        vpxord  ymm14, ymm14, ymm3
        vprord  ymm15, ymm15, 8
        vprord  ymm12, ymm12, 8
        vprord  ymm13, ymm13, 8
        vprord  ymm14, ymm14, 8
        vpaddd  ymm10, ymm10, ymm15
        vpaddd  ymm11, ymm11, ymm12
        vpaddd  ymm8, ymm8, ymm13
        vpaddd  ymm9, ymm9, ymm14
        vpxord  ymm5, ymm5, ymm10
        vpxord  ymm6, ymm6, ymm11
        vpxord  ymm7, ymm7, ymm8
        vpxord  ymm4, ymm4, ymm9
        vprord  ymm5, ymm5, 7
        vprord  ymm6, ymm6, 7
        vprord  ymm7, ymm7, 7
        vprord  ymm4, ymm4, 7
        vpxor   ymm0, ymm0, ymm8
        vpxor   ymm1, ymm1, ymm9
        vpxor   ymm2, ymm2, ymm10
        vpxor   ymm3, ymm3, ymm11
        vpxor   ymm4, ymm4, ymm12
        vpxor   ymm5, ymm5, ymm13
        vpxor   ymm6, ymm6, ymm14
        vpxor   ymm7, ymm7, ymm15
        movzx   eax, byte ptr [rbp+0x38]
        jne     2b
        mov     rbx, qword ptr [rbp+0x50]
        vunpcklps ymm8, ymm0, ymm1
        vunpcklps ymm9, ymm2, ymm3
        vunpckhps ymm10, ymm0, ymm1
        vunpcklps ymm11, ymm4, ymm5
        vunpcklps ymm0, ymm6, ymm7
        vshufps ymm12, ymm8, ymm9, 78
        vblendps ymm1, ymm8, ymm12, 0xCC
        vshufps ymm8, ymm11, ymm0, 78
        vunpckhps ymm13, ymm2, ymm3
        vblendps ymm2, ymm11, ymm8, 0xCC
        vblendps ymm3, ymm12, ymm9, 0xCC
        vperm2f128 ymm12, ymm1, ymm2, 0x20
        vmovups ymmword ptr [rbx], ymm12
        vunpckhps ymm14, ymm4, ymm5
        vblendps ymm4, ymm8, ymm0, 0xCC
        vunpckhps ymm15, ymm6, ymm7
        vperm2f128 ymm7, ymm3, ymm4, 0x20
        vmovups ymmword ptr [rbx+0x20], ymm7
        vshufps ymm5, ymm10, ymm13, 78
        vblendps ymm6, ymm5, ymm13, 0xCC
        vshufps ymm13, ymm14, ymm15, 78
        vblendps ymm10, ymm10, ymm5, 0xCC
        vblendps ymm14, ymm14, ymm13, 0xCC
        vperm2f128 ymm8, ymm10, ymm14, 0x20
        vmovups ymmword ptr [rbx+0x40], ymm8
        vblendps ymm15, ymm13, ymm15, 0xCC
        vperm2f128 ymm13, ymm6, ymm15, 0x20
        vmovups ymmword ptr [rbx+0x60], ymm13
        vperm2f128 ymm9, ymm1, ymm2, 0x31
        vperm2f128 ymm11, ymm3, ymm4, 0x31
        vmovups ymmword ptr [rbx+0x80], ymm9
        vperm2f128 ymm14, ymm10, ymm14, 0x31
        vperm2f128 ymm15, ymm6, ymm15, 0x31
        vmovups ymmword ptr [rbx+0xA0], ymm11
        vmovups ymmword ptr [rbx+0xC0], ymm14
        vmovups ymmword ptr [rbx+0xE0], ymm15
        vmovdqa ymm0, ymmword ptr [rsp]
        vmovdqa ymm2, ymmword ptr [rsp+0x2*0x20]
        vmovdqa32 ymm0 {{k1}}, ymmword ptr [rsp+0x1*0x20]
        vmovdqa32 ymm2 {{k1}}, ymmword ptr [rsp+0x3*0x20]
        vmovdqa ymmword ptr [rsp], ymm0
        vmovdqa ymmword ptr [rsp+0x2*0x20], ymm2
        add     rbx, 256
        mov     qword ptr [rbp+0x50], rbx
        add     rdi, 64
        sub     rsi, 8
3:
        mov     rbx, qword ptr [rbp+0x50]
        mov     r15, qword ptr [rsp+0x80]
        movzx   r13, byte ptr [rbp+0x38]
        movzx   r12, byte ptr [rbp+0x48]
        test    esi, 0x4
        je      3f
        vbroadcasti32x4 zmm0, xmmword ptr [rcx]
        vbroadcasti32x4 zmm1, xmmword ptr [rcx+0x1*0x10]
        vmovdqa xmm12, xmmword ptr [rsp]
        vmovdqa xmm13, xmmword ptr [rsp+0x4*0x10]
        vpunpckldq xmm14, xmm12, xmm13
        vpunpckhdq xmm15, xmm12, xmm13
        vpermq  ymm14, ymm14, 0xDC
        vpermq  ymm15, ymm15, 0xDC
        vpbroadcastd zmm12, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip]
        vinserti64x4 zmm13, zmm14, ymm15, 0x01
        mov     eax, 17476
        kmovw   k2, eax
        vpblendmd zmm13 {{k2}}, zmm13, zmm12
        vbroadcasti32x4 zmm15, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        mov     r10, qword ptr [rdi+0x10]
        mov     r11, qword ptr [rdi+0x18]
        mov     eax, 43690
        kmovw   k3, eax
        mov     eax, 34952
        kmovw   k4, eax
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
.p2align 5
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        mov     dword ptr [rsp+0x88], eax
        vmovdqa32 zmm2, zmm15
        vpbroadcastd zmm8, dword ptr [rsp+0x22*0x4]
        vpblendmd zmm3 {{k4}}, zmm13, zmm8
        vmovups zmm8, zmmword ptr [r8+rdx-0x1*0x40]
        vinserti32x4 zmm8, zmm8, xmmword ptr [r9+rdx-0x4*0x10], 0x01
        vinserti32x4 zmm8, zmm8, xmmword ptr [r10+rdx-0x4*0x10], 0x02
        vinserti32x4 zmm8, zmm8, xmmword ptr [r11+rdx-0x4*0x10], 0x03
        vmovups zmm9, zmmword ptr [r8+rdx-0x30]
        vinserti32x4 zmm9, zmm9, xmmword ptr [r9+rdx-0x3*0x10], 0x01
        vinserti32x4 zmm9, zmm9, xmmword ptr [r10+rdx-0x3*0x10], 0x02
        vinserti32x4 zmm9, zmm9, xmmword ptr [r11+rdx-0x3*0x10], 0x03
        vshufps zmm4, zmm8, zmm9, 136
        vshufps zmm5, zmm8, zmm9, 221
        vmovups zmm8, zmmword ptr [r8+rdx-0x20]
        vinserti32x4 zmm8, zmm8, xmmword ptr [r9+rdx-0x2*0x10], 0x01
        vinserti32x4 zmm8, zmm8, xmmword ptr [r10+rdx-0x2*0x10], 0x02
        vinserti32x4 zmm8, zmm8, xmmword ptr [r11+rdx-0x2*0x10], 0x03
        vmovups zmm9, zmmword ptr [r8+rdx-0x10]
        vinserti32x4 zmm9, zmm9, xmmword ptr [r9+rdx-0x1*0x10], 0x01
        vinserti32x4 zmm9, zmm9, xmmword ptr [r10+rdx-0x1*0x10], 0x02
        vinserti32x4 zmm9, zmm9, xmmword ptr [r11+rdx-0x1*0x10], 0x03
        vshufps zmm6, zmm8, zmm9, 136
        vshufps zmm7, zmm8, zmm9, 221
        vpshufd zmm6, zmm6, 0x93
        vpshufd zmm7, zmm7, 0x93
        mov     al, 7
9:
        vpaddd  zmm0, zmm0, zmm4
        vpaddd  zmm0, zmm0, zmm1
        vpxord  zmm3, zmm3, zmm0
        vprord  zmm3, zmm3, 16
        vpaddd  zmm2, zmm2, zmm3
        vpxord  zmm1, zmm1, zmm2
        vprord  zmm1, zmm1, 12
        vpaddd  zmm0, zmm0, zmm5
        vpaddd  zmm0, zmm0, zmm1
        vpxord  zmm3, zmm3, zmm0
        vprord  zmm3, zmm3, 8
        vpaddd  zmm2, zmm2, zmm3
        vpxord  zmm1, zmm1, zmm2
        vprord  zmm1, zmm1, 7
        vpshufd zmm0, zmm0, 0x93
        vpshufd zmm3, zmm3, 0x4E
        vpshufd zmm2, zmm2, 0x39
        vpaddd  zmm0, zmm0, zmm6
        vpaddd  zmm0, zmm0, zmm1
        vpxord  zmm3, zmm3, zmm0
        vprord  zmm3, zmm3, 16
        vpaddd  zmm2, zmm2, zmm3
        vpxord  zmm1, zmm1, zmm2
        vprord  zmm1, zmm1, 12
        vpaddd  zmm0, zmm0, zmm7
        vpaddd  zmm0, zmm0, zmm1
        vpxord  zmm3, zmm3, zmm0
        vprord  zmm3, zmm3, 8
        vpaddd  zmm2, zmm2, zmm3
        vpxord  zmm1, zmm1, zmm2
        vprord  zmm1, zmm1, 7
        vpshufd zmm0, zmm0, 0x39
        vpshufd zmm3, zmm3, 0x4E
        vpshufd zmm2, zmm2, 0x93
        dec     al
        jz      9f
        vshufps zmm8, zmm4, zmm5, 214
        vpshufd zmm9, zmm4, 0x0F
        vpshufd zmm4, zmm8, 0x39
        vshufps zmm8, zmm6, zmm7, 250
        vpblendmd zmm9 {{k3}}, zmm9, zmm8
        vpunpcklqdq zmm8, zmm7, zmm5
        vpblendmd zmm8 {{k4}}, zmm8, zmm6
        vpshufd zmm8, zmm8, 0x78
        vpunpckhdq zmm5, zmm5, zmm7
        vpunpckldq zmm6, zmm6, zmm5
        vpshufd zmm7, zmm6, 0x1E
        vmovdqa32 zmm5, zmm9
        vmovdqa32 zmm6, zmm8
        jmp     9b
9:
        vpxord  zmm0, zmm0, zmm2
        vpxord  zmm1, zmm1, zmm3
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        vmovdqu xmmword ptr [rbx], xmm0
        vmovdqu xmmword ptr [rbx+0x10], xmm1
        vextracti128 xmmword ptr [rbx+0x20], ymm0, 0x01
        vextracti128 xmmword ptr [rbx+0x30], ymm1, 0x01
        vextracti32x4 xmmword ptr [rbx+0x4*0x10], zmm0, 0x02
        vextracti32x4 xmmword ptr [rbx+0x5*0x10], zmm1, 0x02
        vextracti32x4 xmmword ptr [rbx+0x6*0x10], zmm0, 0x03
        vextracti32x4 xmmword ptr [rbx+0x7*0x10], zmm1, 0x03
        vmovdqa xmm0, xmmword ptr [rsp]
        vmovdqa xmm2, xmmword ptr [rsp+0x40]
        vmovdqa32 xmm0 {{k1}}, xmmword ptr [rsp+0x1*0x10]
        vmovdqa32 xmm2 {{k1}}, xmmword ptr [rsp+0x5*0x10]
        vmovdqa xmmword ptr [rsp], xmm0
        vmovdqa xmmword ptr [rsp+0x40], xmm2
        add     rbx, 128
        add     rdi, 32
        sub     rsi, 4
3:
        test    esi, 0x2
        je      3f
        vbroadcasti128 ymm0, xmmword ptr [rcx]
        vbroadcasti128 ymm1, xmmword ptr [rcx+0x10]
        vmovd   xmm13, dword ptr [rsp]
        vpinsrd xmm13, xmm13, dword ptr [rsp+0x40], 1
        vpinsrd xmm13, xmm13, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        vmovd   xmm14, dword ptr [rsp+0x4]
        vpinsrd xmm14, xmm14, dword ptr [rsp+0x44], 1
        vpinsrd xmm14, xmm14, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        vinserti128 ymm13, ymm13, xmm14, 0x01
        mov     r8, qword ptr [rdi]
        mov     r9, qword ptr [rdi+0x8]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
.p2align 5
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        mov     dword ptr [rsp+0x88], eax
        vbroadcasti128 ymm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        vpbroadcastd ymm8, dword ptr [rsp+0x88]
        vpblendd ymm3, ymm13, ymm8, 0x88
        vmovups ymm8, ymmword ptr [r8+rdx-0x40]
        vinsertf128 ymm8, ymm8, xmmword ptr [r9+rdx-0x40], 0x01
        vmovups ymm9, ymmword ptr [r8+rdx-0x30]
        vinsertf128 ymm9, ymm9, xmmword ptr [r9+rdx-0x30], 0x01
        vshufps ymm4, ymm8, ymm9, 136
        vshufps ymm5, ymm8, ymm9, 221
        vmovups ymm8, ymmword ptr [r8+rdx-0x20]
        vinsertf128 ymm8, ymm8, xmmword ptr [r9+rdx-0x20], 0x01
        vmovups ymm9, ymmword ptr [r8+rdx-0x10]
        vinsertf128 ymm9, ymm9, xmmword ptr [r9+rdx-0x10], 0x01
        vshufps ymm6, ymm8, ymm9, 136
        vshufps ymm7, ymm8, ymm9, 221
        vpshufd ymm6, ymm6, 0x93
        vpshufd ymm7, ymm7, 0x93
        mov     al, 7
9:
        vpaddd  ymm0, ymm0, ymm4
        vpaddd  ymm0, ymm0, ymm1
        vpxord  ymm3, ymm3, ymm0
        vprord  ymm3, ymm3, 16
        vpaddd  ymm2, ymm2, ymm3
        vpxord  ymm1, ymm1, ymm2
        vprord  ymm1, ymm1, 12
        vpaddd  ymm0, ymm0, ymm5
        vpaddd  ymm0, ymm0, ymm1
        vpxord  ymm3, ymm3, ymm0
        vprord  ymm3, ymm3, 8
        vpaddd  ymm2, ymm2, ymm3
        vpxord  ymm1, ymm1, ymm2
        vprord  ymm1, ymm1, 7
        vpshufd ymm0, ymm0, 0x93
        vpshufd ymm3, ymm3, 0x4E
        vpshufd ymm2, ymm2, 0x39
        vpaddd  ymm0, ymm0, ymm6
        vpaddd  ymm0, ymm0, ymm1
        vpxord  ymm3, ymm3, ymm0
        vprord  ymm3, ymm3, 16
        vpaddd  ymm2, ymm2, ymm3
        vpxord  ymm1, ymm1, ymm2
        vprord  ymm1, ymm1, 12
        vpaddd  ymm0, ymm0, ymm7
        vpaddd  ymm0, ymm0, ymm1
        vpxord  ymm3, ymm3, ymm0
        vprord  ymm3, ymm3, 8
        vpaddd  ymm2, ymm2, ymm3
        vpxord  ymm1, ymm1, ymm2
        vprord  ymm1, ymm1, 7
        vpshufd ymm0, ymm0, 0x39
        vpshufd ymm3, ymm3, 0x4E
        vpshufd ymm2, ymm2, 0x93
        dec     al
        jz      9f
        vshufps ymm8, ymm4, ymm5, 214
        vpshufd ymm9, ymm4, 0x0F
        vpshufd ymm4, ymm8, 0x39
        vshufps ymm8, ymm6, ymm7, 250
        vpblendd ymm9, ymm9, ymm8, 0xAA
        vpunpcklqdq ymm8, ymm7, ymm5
        vpblendd ymm8, ymm8, ymm6, 0x88
        vpshufd ymm8, ymm8, 0x78
        vpunpckhdq ymm5, ymm5, ymm7
        vpunpckldq ymm6, ymm6, ymm5
        vpshufd ymm7, ymm6, 0x1E
        vmovdqa ymm5, ymm9
        vmovdqa ymm6, ymm8
        jmp     9b
9:
        vpxor   ymm0, ymm0, ymm2
        vpxor   ymm1, ymm1, ymm3
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        vmovdqu xmmword ptr [rbx], xmm0
        vmovdqu xmmword ptr [rbx+0x10], xmm1
        vextracti128 xmmword ptr [rbx+0x20], ymm0, 0x01
        vextracti128 xmmword ptr [rbx+0x30], ymm1, 0x01
        vmovdqa xmm0, xmmword ptr [rsp]
        vmovdqa xmm2, xmmword ptr [rsp+0x4*0x10]
        vmovdqu32 xmm0 {{k1}}, xmmword ptr [rsp+0x8]
        vmovdqu32 xmm2 {{k1}}, xmmword ptr [rsp+0x48]
        vmovdqa xmmword ptr [rsp], xmm0
        vmovdqa xmmword ptr [rsp+0x4*0x10], xmm2
        add     rbx, 64
        add     rdi, 16
        sub     rsi, 2
3:
        test    esi, 0x1
        je      4b
        vmovdqu xmm0, xmmword ptr [rcx]
        vmovdqu xmm1, xmmword ptr [rcx+0x10]
        vmovd   xmm14, dword ptr [rsp]
        vpinsrd xmm14, xmm14, dword ptr [rsp+0x40], 1
        vpinsrd xmm14, xmm14, dword ptr [{DATA}+{BLAKE3_BLOCK_LEN}+rip], 2
        vmovdqa xmm15, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        mov     r8, qword ptr [rdi]
        movzx   eax, byte ptr [rbp+0x40]
        or      eax, r13d
        xor     edx, edx
.p2align 5
2:
        mov     r14d, eax
        or      eax, r12d
        add     rdx, 64
        cmp     rdx, r15
        cmovne  eax, r14d
        vpinsrd xmm3, xmm14, eax, 3
        vmovdqa xmm2, xmm15
        vmovups xmm8, xmmword ptr [r8+rdx-0x40]
        vmovups xmm9, xmmword ptr [r8+rdx-0x30]
        vshufps xmm4, xmm8, xmm9, 136
        vshufps xmm5, xmm8, xmm9, 221
        vmovups xmm8, xmmword ptr [r8+rdx-0x20]
        vmovups xmm9, xmmword ptr [r8+rdx-0x10]
        vshufps xmm6, xmm8, xmm9, 136
        vshufps xmm7, xmm8, xmm9, 221
        vpshufd xmm6, xmm6, 0x93
        vpshufd xmm7, xmm7, 0x93
        mov     al, 7
9:
        vpaddd  xmm0, xmm0, xmm4
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 16
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 12
        vpaddd  xmm0, xmm0, xmm5
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 8
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 7
        vpshufd xmm0, xmm0, 0x93
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x39
        vpaddd  xmm0, xmm0, xmm6
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 16
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 12
        vpaddd  xmm0, xmm0, xmm7
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 8
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 7
        vpshufd xmm0, xmm0, 0x39
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x93
        dec     al
        jz      9f
        vshufps xmm8, xmm4, xmm5, 214
        vpshufd xmm9, xmm4, 0x0F
        vpshufd xmm4, xmm8, 0x39
        vshufps xmm8, xmm6, xmm7, 250
        vpblendd xmm9, xmm9, xmm8, 0xAA
        vpunpcklqdq xmm8, xmm7, xmm5
        vpblendd xmm8, xmm8, xmm6, 0x88
        vpshufd xmm8, xmm8, 0x78
        vpunpckhdq xmm5, xmm5, xmm7
        vpunpckldq xmm6, xmm6, xmm5
        vpshufd xmm7, xmm6, 0x1E
        vmovdqa xmm5, xmm9
        vmovdqa xmm6, xmm8
        jmp     9b
9:
        vpxor   xmm0, xmm0, xmm2
        vpxor   xmm1, xmm1, xmm3
        mov     eax, r13d
        cmp     rdx, r15
        jne     2b
        vmovdqu xmmword ptr [rbx], xmm0
        vmovdqu xmmword ptr [rbx+0x10], xmm1
        jmp     4b
"#,
            DATA = sym DATA,
            ADD0 = const offset_of!(Data, add0),
            ADD1 = const offset_of!(Data, add1),
            INDEX0 = const offset_of!(Data, index0),
            INDEX1 = const offset_of!(Data, index1),
            BLAKE3_IV_0 = const offset_of!(Data, blake3_iv),
            BLAKE3_IV_1 = const offset_of!(Data, blake3_iv) + 4,
            BLAKE3_IV_2 = const offset_of!(Data, blake3_iv) + 8,
            BLAKE3_IV_3 = const offset_of!(Data, blake3_iv) + 12,
            BLAKE3_BLOCK_LEN = const offset_of!(Data, blake3_block_len),
            ADD16 = const offset_of!(Data, add16),
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn blake3_compress_in_place_avx512(
        cv: *mut u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
    ) {
        naked_asm!(
            r#"
.p2align 6
        vmovdqu xmm0, xmmword ptr [rdi]
        vmovdqu xmm1, xmmword ptr [rdi+0x10]
        movzx   eax, r8b
        movzx   edx, dl
        shl     rax, 32
        add     rdx, rax
        vmovq   xmm3, rcx
        vmovq   xmm4, rdx
        vpunpcklqdq xmm3, xmm3, xmm4
        vmovaps xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        vmovups xmm8, xmmword ptr [rsi]
        vmovups xmm9, xmmword ptr [rsi+0x10]
        vshufps xmm4, xmm8, xmm9, 136
        vshufps xmm5, xmm8, xmm9, 221
        vmovups xmm8, xmmword ptr [rsi+0x20]
        vmovups xmm9, xmmword ptr [rsi+0x30]
        vshufps xmm6, xmm8, xmm9, 136
        vshufps xmm7, xmm8, xmm9, 221
        vpshufd xmm6, xmm6, 0x93
        vpshufd xmm7, xmm7, 0x93
        mov     al, 7
9:
        vpaddd  xmm0, xmm0, xmm4
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 16
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 12
        vpaddd  xmm0, xmm0, xmm5
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 8
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 7
        vpshufd xmm0, xmm0, 0x93
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x39
        vpaddd  xmm0, xmm0, xmm6
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 16
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 12
        vpaddd  xmm0, xmm0, xmm7
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 8
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 7
        vpshufd xmm0, xmm0, 0x39
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x93
        dec     al
        jz      9f
        vshufps xmm8, xmm4, xmm5, 214
        vpshufd xmm9, xmm4, 0x0F
        vpshufd xmm4, xmm8, 0x39
        vshufps xmm8, xmm6, xmm7, 250
        vpblendd xmm9, xmm9, xmm8, 0xAA
        vpunpcklqdq xmm8, xmm7, xmm5
        vpblendd xmm8, xmm8, xmm6, 0x88
        vpshufd xmm8, xmm8, 0x78
        vpunpckhdq xmm5, xmm5, xmm7
        vpunpckldq xmm6, xmm6, xmm5
        vpshufd xmm7, xmm6, 0x1E
        vmovdqa xmm5, xmm9
        vmovdqa xmm6, xmm8
        jmp     9b
9:
        vpxor   xmm0, xmm0, xmm2
        vpxor   xmm1, xmm1, xmm3
        vmovdqu xmmword ptr [rdi], xmm0
        vmovdqu xmmword ptr [rdi+0x10], xmm1
        ret
"#,
            DATA = sym DATA,
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn blake3_compress_xof_avx512(
        cv: *const u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
        out: *mut u8,
    ) {
        naked_asm!(
            r#"
.p2align 6
        vmovdqu xmm0, xmmword ptr [rdi]
        vmovdqu xmm1, xmmword ptr [rdi+0x10]
        movzx   eax, r8b
        movzx   edx, dl
        shl     rax, 32
        add     rdx, rax
        vmovq   xmm3, rcx
        vmovq   xmm4, rdx
        vpunpcklqdq xmm3, xmm3, xmm4
        vmovaps xmm2, xmmword ptr [{DATA}+{BLAKE3_IV}+rip]
        vmovups xmm8, xmmword ptr [rsi]
        vmovups xmm9, xmmword ptr [rsi+0x10]
        vshufps xmm4, xmm8, xmm9, 136
        vshufps xmm5, xmm8, xmm9, 221
        vmovups xmm8, xmmword ptr [rsi+0x20]
        vmovups xmm9, xmmword ptr [rsi+0x30]
        vshufps xmm6, xmm8, xmm9, 136
        vshufps xmm7, xmm8, xmm9, 221
        vpshufd xmm6, xmm6, 0x93
        vpshufd xmm7, xmm7, 0x93
        mov     al, 7
9:
        vpaddd  xmm0, xmm0, xmm4
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 16
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 12
        vpaddd  xmm0, xmm0, xmm5
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 8
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 7
        vpshufd xmm0, xmm0, 0x93
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x39
        vpaddd  xmm0, xmm0, xmm6
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 16
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 12
        vpaddd  xmm0, xmm0, xmm7
        vpaddd  xmm0, xmm0, xmm1
        vpxord  xmm3, xmm3, xmm0
        vprord  xmm3, xmm3, 8
        vpaddd  xmm2, xmm2, xmm3
        vpxord  xmm1, xmm1, xmm2
        vprord  xmm1, xmm1, 7
        vpshufd xmm0, xmm0, 0x39
        vpshufd xmm3, xmm3, 0x4E
        vpshufd xmm2, xmm2, 0x93
        dec     al
        jz      9f
        vshufps xmm8, xmm4, xmm5, 214
        vpshufd xmm9, xmm4, 0x0F
        vpshufd xmm4, xmm8, 0x39
        vshufps xmm8, xmm6, xmm7, 250
        vpblendd xmm9, xmm9, xmm8, 0xAA
        vpunpcklqdq xmm8, xmm7, xmm5
        vpblendd xmm8, xmm8, xmm6, 0x88
        vpshufd xmm8, xmm8, 0x78
        vpunpckhdq xmm5, xmm5, xmm7
        vpunpckldq xmm6, xmm6, xmm5
        vpshufd xmm7, xmm6, 0x1E
        vmovdqa xmm5, xmm9
        vmovdqa xmm6, xmm8
        jmp     9b
9:
        vpxor   xmm0, xmm0, xmm2
        vpxor   xmm1, xmm1, xmm3
        vpxor   xmm2, xmm2, [rdi]
        vpxor   xmm3, xmm3, [rdi+0x10]
        vmovdqu xmmword ptr [r9], xmm0
        vmovdqu xmmword ptr [r9+0x10], xmm1
        vmovdqu xmmword ptr [r9+0x20], xmm2
        vmovdqu xmmword ptr [r9+0x30], xmm3
        ret
"#,
            DATA = sym DATA,
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn blake3_xof_many_avx512(
        cv: *const u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
        out: *mut u8,
        outblocks: usize,
    ) {
        naked_asm!(
            r#"
.p2align 6
        mov    r10,QWORD PTR [rsp+0x8]
        cmp    r10,0x1
        ja     2f
        vmovdqu xmm0,XMMWORD PTR [rdi]
        vmovdqu xmm1,XMMWORD PTR [rdi+0x10]
        movzx  eax,r8b
        movzx  edx,dl
        shl    rax,0x20
        add    rdx,rax
        vmovq  xmm3,rcx
        vmovq  xmm4,rdx
        vpunpcklqdq xmm3,xmm3,xmm4
        vmovaps xmm2,XMMWORD PTR [{DATA}+{BLAKE3_IV}+rip]
        vmovups xmm8,XMMWORD PTR [rsi]
        vmovups xmm9,XMMWORD PTR [rsi+0x10]
        vshufps xmm4,xmm8,xmm9,0x88
        vshufps xmm5,xmm8,xmm9,0xdd
        vmovups xmm8,XMMWORD PTR [rsi+0x20]
        vmovups xmm9,XMMWORD PTR [rsi+0x30]
        vshufps xmm6,xmm8,xmm9,0x88
        vshufps xmm7,xmm8,xmm9,0xdd
        vpshufd xmm6,xmm6,0x93
        vpshufd xmm7,xmm7,0x93
        mov    al,0x7
3:
        vpaddd xmm0,xmm0,xmm4
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x10
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0xc
        vpaddd xmm0,xmm0,xmm5
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x8
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0x7
        vpshufd xmm0,xmm0,0x93
        vpshufd xmm3,xmm3,0x4e
        vpshufd xmm2,xmm2,0x39
        vpaddd xmm0,xmm0,xmm6
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x10
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0xc
        vpaddd xmm0,xmm0,xmm7
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x8
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0x7
        vpshufd xmm0,xmm0,0x39
        vpshufd xmm3,xmm3,0x4e
        vpshufd xmm2,xmm2,0x93
        dec    al
        je     3f
        vshufps xmm8,xmm4,xmm5,0xd6
        vpshufd xmm9,xmm4,0xf
        vpshufd xmm4,xmm8,0x39
        vshufps xmm8,xmm6,xmm7,0xfa
        vpblendd xmm9,xmm9,xmm8,0xaa
        vpunpcklqdq xmm8,xmm7,xmm5
        vpblendd xmm8,xmm8,xmm6,0x88
        vpshufd xmm8,xmm8,0x78
        vpunpckhdq xmm5,xmm5,xmm7
        vpunpckldq xmm6,xmm6,xmm5
        vpshufd xmm7,xmm6,0x1e
        vmovdqa xmm5,xmm9
        vmovdqa xmm6,xmm8
        jmp    3b
3:
        vpxor  xmm0,xmm0,xmm2
        vpxor  xmm1,xmm1,xmm3
        vpxor  xmm2,xmm2,XMMWORD PTR [rdi]
        vpxor  xmm3,xmm3,XMMWORD PTR [rdi+0x10]
        vmovdqu XMMWORD PTR [r9],xmm0
        vmovdqu XMMWORD PTR [r9+0x10],xmm1
        vmovdqu XMMWORD PTR [r9+0x20],xmm2
        vmovdqu XMMWORD PTR [r9+0x30],xmm3
        ret
.p2align 6
2:
        push   rbp
        mov    rbp,rsp
        sub    rsp,0x90
        and    rsp,0xffffffffffffffc0
        vpbroadcastd zmm0,ecx
        shr    rcx,0x20
        vpbroadcastd zmm1,ecx
        vpaddd zmm2,zmm0,ZMMWORD PTR [{DATA}+{ADD0}+rip]
        vpcmpltud k1,zmm2,zmm0
        vpaddd zmm1{{k1}},zmm1,DWORD PTR [{DATA}+{ADD1}+rip]{{1to16}}
        vmovdqa32 ZMMWORD PTR [rsp],zmm2
        vmovdqa32 ZMMWORD PTR [rsp+0x40],zmm1
        cmp    r10,0x10
        jb     2f
3:
        vpbroadcastd zmm16,DWORD PTR [rsi]
        vpbroadcastd zmm17,DWORD PTR [rsi+0x4]
        vpbroadcastd zmm18,DWORD PTR [rsi+0x8]
        vpbroadcastd zmm19,DWORD PTR [rsi+0xc]
        vpbroadcastd zmm20,DWORD PTR [rsi+0x10]
        vpbroadcastd zmm21,DWORD PTR [rsi+0x14]
        vpbroadcastd zmm22,DWORD PTR [rsi+0x18]
        vpbroadcastd zmm23,DWORD PTR [rsi+0x1c]
        vpbroadcastd zmm24,DWORD PTR [rsi+0x20]
        vpbroadcastd zmm25,DWORD PTR [rsi+0x24]
        vpbroadcastd zmm26,DWORD PTR [rsi+0x28]
        vpbroadcastd zmm27,DWORD PTR [rsi+0x2c]
        vpbroadcastd zmm28,DWORD PTR [rsi+0x30]
        vpbroadcastd zmm29,DWORD PTR [rsi+0x34]
        vpbroadcastd zmm30,DWORD PTR [rsi+0x38]
        vpbroadcastd zmm31,DWORD PTR [rsi+0x3c]
        vpbroadcastd zmm0,DWORD PTR [rdi]
        vpbroadcastd zmm1,DWORD PTR [rdi+0x4]
        vpbroadcastd zmm2,DWORD PTR [rdi+0x8]
        vpbroadcastd zmm3,DWORD PTR [rdi+0xc]
        vpbroadcastd zmm4,DWORD PTR [rdi+0x10]
        vpbroadcastd zmm5,DWORD PTR [rdi+0x14]
        vpbroadcastd zmm6,DWORD PTR [rdi+0x18]
        vpbroadcastd zmm7,DWORD PTR [rdi+0x1c]
        vpbroadcastd zmm8,DWORD PTR [{DATA}+{BLAKE3_IV_0}+rip]
        vpbroadcastd zmm9,DWORD PTR [{DATA}+{BLAKE3_IV_1}+rip]
        vpbroadcastd zmm10,DWORD PTR [{DATA}+{BLAKE3_IV_2}+rip]
        vpbroadcastd zmm11,DWORD PTR [{DATA}+{BLAKE3_IV_3}+rip]
        vmovdqa32 zmm12,ZMMWORD PTR [rsp]
        vmovdqa32 zmm13,ZMMWORD PTR [rsp+0x40]
        vpbroadcastd zmm14,edx
        vpbroadcastd zmm15,r8d
        vpaddd zmm0,zmm0,zmm16
        vpaddd zmm1,zmm1,zmm18
        vpaddd zmm2,zmm2,zmm20
        vpaddd zmm3,zmm3,zmm22
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vprord zmm15,zmm15,0x10
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0xc
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vpaddd zmm0,zmm0,zmm17
        vpaddd zmm1,zmm1,zmm19
        vpaddd zmm2,zmm2,zmm21
        vpaddd zmm3,zmm3,zmm23
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vprord zmm15,zmm15,0x8
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0x7
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vpaddd zmm0,zmm0,zmm24
        vpaddd zmm1,zmm1,zmm26
        vpaddd zmm2,zmm2,zmm28
        vpaddd zmm3,zmm3,zmm30
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x10
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vprord zmm4,zmm4,0xc
        vpaddd zmm0,zmm0,zmm25
        vpaddd zmm1,zmm1,zmm27
        vpaddd zmm2,zmm2,zmm29
        vpaddd zmm3,zmm3,zmm31
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x8
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vprord zmm4,zmm4,0x7
        vpaddd zmm0,zmm0,zmm18
        vpaddd zmm1,zmm1,zmm19
        vpaddd zmm2,zmm2,zmm23
        vpaddd zmm3,zmm3,zmm20
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vprord zmm15,zmm15,0x10
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0xc
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vpaddd zmm0,zmm0,zmm22
        vpaddd zmm1,zmm1,zmm26
        vpaddd zmm2,zmm2,zmm16
        vpaddd zmm3,zmm3,zmm29
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vprord zmm15,zmm15,0x8
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0x7
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vpaddd zmm0,zmm0,zmm17
        vpaddd zmm1,zmm1,zmm28
        vpaddd zmm2,zmm2,zmm25
        vpaddd zmm3,zmm3,zmm31
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x10
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vprord zmm4,zmm4,0xc
        vpaddd zmm0,zmm0,zmm27
        vpaddd zmm1,zmm1,zmm21
        vpaddd zmm2,zmm2,zmm30
        vpaddd zmm3,zmm3,zmm24
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x8
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vprord zmm4,zmm4,0x7
        vpaddd zmm0,zmm0,zmm19
        vpaddd zmm1,zmm1,zmm26
        vpaddd zmm2,zmm2,zmm29
        vpaddd zmm3,zmm3,zmm23
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vprord zmm15,zmm15,0x10
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0xc
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vpaddd zmm0,zmm0,zmm20
        vpaddd zmm1,zmm1,zmm28
        vpaddd zmm2,zmm2,zmm18
        vpaddd zmm3,zmm3,zmm30
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vprord zmm15,zmm15,0x8
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0x7
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vpaddd zmm0,zmm0,zmm22
        vpaddd zmm1,zmm1,zmm25
        vpaddd zmm2,zmm2,zmm27
        vpaddd zmm3,zmm3,zmm24
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x10
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vprord zmm4,zmm4,0xc
        vpaddd zmm0,zmm0,zmm21
        vpaddd zmm1,zmm1,zmm16
        vpaddd zmm2,zmm2,zmm31
        vpaddd zmm3,zmm3,zmm17
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x8
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vprord zmm4,zmm4,0x7
        vpaddd zmm0,zmm0,zmm26
        vpaddd zmm1,zmm1,zmm28
        vpaddd zmm2,zmm2,zmm30
        vpaddd zmm3,zmm3,zmm29
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vprord zmm15,zmm15,0x10
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0xc
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vpaddd zmm0,zmm0,zmm23
        vpaddd zmm1,zmm1,zmm25
        vpaddd zmm2,zmm2,zmm19
        vpaddd zmm3,zmm3,zmm31
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vprord zmm15,zmm15,0x8
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0x7
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vpaddd zmm0,zmm0,zmm20
        vpaddd zmm1,zmm1,zmm27
        vpaddd zmm2,zmm2,zmm21
        vpaddd zmm3,zmm3,zmm17
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x10
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vprord zmm4,zmm4,0xc
        vpaddd zmm0,zmm0,zmm16
        vpaddd zmm1,zmm1,zmm18
        vpaddd zmm2,zmm2,zmm24
        vpaddd zmm3,zmm3,zmm22
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x8
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vprord zmm4,zmm4,0x7
        vpaddd zmm0,zmm0,zmm28
        vpaddd zmm1,zmm1,zmm25
        vpaddd zmm2,zmm2,zmm31
        vpaddd zmm3,zmm3,zmm30
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vprord zmm15,zmm15,0x10
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0xc
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vpaddd zmm0,zmm0,zmm29
        vpaddd zmm1,zmm1,zmm27
        vpaddd zmm2,zmm2,zmm26
        vpaddd zmm3,zmm3,zmm24
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vprord zmm15,zmm15,0x8
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0x7
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vpaddd zmm0,zmm0,zmm23
        vpaddd zmm1,zmm1,zmm21
        vpaddd zmm2,zmm2,zmm16
        vpaddd zmm3,zmm3,zmm22
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x10
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vprord zmm4,zmm4,0xc
        vpaddd zmm0,zmm0,zmm18
        vpaddd zmm1,zmm1,zmm19
        vpaddd zmm2,zmm2,zmm17
        vpaddd zmm3,zmm3,zmm20
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x8
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vprord zmm4,zmm4,0x7
        vpaddd zmm0,zmm0,zmm25
        vpaddd zmm1,zmm1,zmm27
        vpaddd zmm2,zmm2,zmm24
        vpaddd zmm3,zmm3,zmm31
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vprord zmm15,zmm15,0x10
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0xc
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vpaddd zmm0,zmm0,zmm30
        vpaddd zmm1,zmm1,zmm21
        vpaddd zmm2,zmm2,zmm28
        vpaddd zmm3,zmm3,zmm17
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vprord zmm15,zmm15,0x8
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0x7
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vpaddd zmm0,zmm0,zmm29
        vpaddd zmm1,zmm1,zmm16
        vpaddd zmm2,zmm2,zmm18
        vpaddd zmm3,zmm3,zmm20
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x10
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vprord zmm4,zmm4,0xc
        vpaddd zmm0,zmm0,zmm19
        vpaddd zmm1,zmm1,zmm26
        vpaddd zmm2,zmm2,zmm22
        vpaddd zmm3,zmm3,zmm23
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x8
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vprord zmm4,zmm4,0x7
        vpaddd zmm0,zmm0,zmm27
        vpaddd zmm1,zmm1,zmm21
        vpaddd zmm2,zmm2,zmm17
        vpaddd zmm3,zmm3,zmm24
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vprord zmm15,zmm15,0x10
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0xc
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vpaddd zmm0,zmm0,zmm31
        vpaddd zmm1,zmm1,zmm16
        vpaddd zmm2,zmm2,zmm25
        vpaddd zmm3,zmm3,zmm22
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm1,zmm1,zmm5
        vpaddd zmm2,zmm2,zmm6
        vpaddd zmm3,zmm3,zmm7
        vpxord zmm12,zmm12,zmm0
        vpxord zmm13,zmm13,zmm1
        vpxord zmm14,zmm14,zmm2
        vpxord zmm15,zmm15,zmm3
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vprord zmm15,zmm15,0x8
        vpaddd zmm8,zmm8,zmm12
        vpaddd zmm9,zmm9,zmm13
        vpaddd zmm10,zmm10,zmm14
        vpaddd zmm11,zmm11,zmm15
        vpxord zmm4,zmm4,zmm8
        vpxord zmm5,zmm5,zmm9
        vpxord zmm6,zmm6,zmm10
        vpxord zmm7,zmm7,zmm11
        vprord zmm4,zmm4,0x7
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vpaddd zmm0,zmm0,zmm30
        vpaddd zmm1,zmm1,zmm18
        vpaddd zmm2,zmm2,zmm19
        vpaddd zmm3,zmm3,zmm23
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x10
        vprord zmm12,zmm12,0x10
        vprord zmm13,zmm13,0x10
        vprord zmm14,zmm14,0x10
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0xc
        vprord zmm6,zmm6,0xc
        vprord zmm7,zmm7,0xc
        vprord zmm4,zmm4,0xc
        vpaddd zmm0,zmm0,zmm26
        vpaddd zmm1,zmm1,zmm28
        vpaddd zmm2,zmm2,zmm20
        vpaddd zmm3,zmm3,zmm29
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm1,zmm1,zmm6
        vpaddd zmm2,zmm2,zmm7
        vpaddd zmm3,zmm3,zmm4
        vpxord zmm15,zmm15,zmm0
        vpxord zmm12,zmm12,zmm1
        vpxord zmm13,zmm13,zmm2
        vpxord zmm14,zmm14,zmm3
        vprord zmm15,zmm15,0x8
        vprord zmm12,zmm12,0x8
        vprord zmm13,zmm13,0x8
        vprord zmm14,zmm14,0x8
        vpaddd zmm10,zmm10,zmm15
        vpaddd zmm11,zmm11,zmm12
        vpaddd zmm8,zmm8,zmm13
        vpaddd zmm9,zmm9,zmm14
        vpxord zmm5,zmm5,zmm10
        vpxord zmm6,zmm6,zmm11
        vpxord zmm7,zmm7,zmm8
        vpxord zmm4,zmm4,zmm9
        vprord zmm5,zmm5,0x7
        vprord zmm6,zmm6,0x7
        vprord zmm7,zmm7,0x7
        vprord zmm4,zmm4,0x7
        vpxord zmm0,zmm0,zmm8
        vpxord zmm1,zmm1,zmm9
        vpxord zmm2,zmm2,zmm10
        vpxord zmm3,zmm3,zmm11
        vpxord zmm4,zmm4,zmm12
        vpxord zmm5,zmm5,zmm13
        vpxord zmm6,zmm6,zmm14
        vpxord zmm7,zmm7,zmm15
        vpxord zmm8,zmm8,DWORD PTR [rdi]{{1to16}}
        vpxord zmm9,zmm9,DWORD PTR [rdi+0x4]{{1to16}}
        vpxord zmm10,zmm10,DWORD PTR [rdi+0x8]{{1to16}}
        vpxord zmm11,zmm11,DWORD PTR [rdi+0xc]{{1to16}}
        vpxord zmm12,zmm12,DWORD PTR [rdi+0x10]{{1to16}}
        vpxord zmm13,zmm13,DWORD PTR [rdi+0x14]{{1to16}}
        vpxord zmm14,zmm14,DWORD PTR [rdi+0x18]{{1to16}}
        vpxord zmm15,zmm15,DWORD PTR [rdi+0x1c]{{1to16}}
        vpunpckldq zmm16,zmm0,zmm1
        vpunpckhdq zmm17,zmm0,zmm1
        vpunpckldq zmm18,zmm2,zmm3
        vpunpckhdq zmm19,zmm2,zmm3
        vpunpckldq zmm20,zmm4,zmm5
        vpunpckhdq zmm21,zmm4,zmm5
        vpunpckldq zmm22,zmm6,zmm7
        vpunpckhdq zmm23,zmm6,zmm7
        vpunpckldq zmm24,zmm8,zmm9
        vpunpckhdq zmm25,zmm8,zmm9
        vpunpckldq zmm26,zmm10,zmm11
        vpunpckhdq zmm27,zmm10,zmm11
        vpunpckldq zmm28,zmm12,zmm13
        vpunpckhdq zmm29,zmm12,zmm13
        vpunpckldq zmm30,zmm14,zmm15
        vpunpckhdq zmm31,zmm14,zmm15
        vpunpcklqdq zmm0,zmm16,zmm18
        vpunpckhqdq zmm1,zmm16,zmm18
        vpunpcklqdq zmm2,zmm17,zmm19
        vpunpckhqdq zmm3,zmm17,zmm19
        vpunpcklqdq zmm4,zmm20,zmm22
        vpunpckhqdq zmm5,zmm20,zmm22
        vpunpcklqdq zmm6,zmm21,zmm23
        vpunpckhqdq zmm7,zmm21,zmm23
        vpunpcklqdq zmm8,zmm24,zmm26
        vpunpckhqdq zmm9,zmm24,zmm26
        vpunpcklqdq zmm10,zmm25,zmm27
        vpunpckhqdq zmm11,zmm25,zmm27
        vpunpcklqdq zmm12,zmm28,zmm30
        vpunpckhqdq zmm13,zmm28,zmm30
        vpunpcklqdq zmm14,zmm29,zmm31
        vpunpckhqdq zmm15,zmm29,zmm31
        vshufi32x4 zmm16,zmm0,zmm4,0x88
        vshufi32x4 zmm17,zmm1,zmm5,0x88
        vshufi32x4 zmm18,zmm2,zmm6,0x88
        vshufi32x4 zmm19,zmm3,zmm7,0x88
        vshufi32x4 zmm20,zmm0,zmm4,0xdd
        vshufi32x4 zmm21,zmm1,zmm5,0xdd
        vshufi32x4 zmm22,zmm2,zmm6,0xdd
        vshufi32x4 zmm23,zmm3,zmm7,0xdd
        vshufi32x4 zmm24,zmm8,zmm12,0x88
        vshufi32x4 zmm25,zmm9,zmm13,0x88
        vshufi32x4 zmm26,zmm10,zmm14,0x88
        vshufi32x4 zmm27,zmm11,zmm15,0x88
        vshufi32x4 zmm28,zmm8,zmm12,0xdd
        vshufi32x4 zmm29,zmm9,zmm13,0xdd
        vshufi32x4 zmm30,zmm10,zmm14,0xdd
        vshufi32x4 zmm31,zmm11,zmm15,0xdd
        vshufi32x4 zmm0,zmm16,zmm24,0x88
        vshufi32x4 zmm1,zmm17,zmm25,0x88
        vshufi32x4 zmm2,zmm18,zmm26,0x88
        vshufi32x4 zmm3,zmm19,zmm27,0x88
        vshufi32x4 zmm4,zmm20,zmm28,0x88
        vshufi32x4 zmm5,zmm21,zmm29,0x88
        vshufi32x4 zmm6,zmm22,zmm30,0x88
        vshufi32x4 zmm7,zmm23,zmm31,0x88
        vshufi32x4 zmm8,zmm16,zmm24,0xdd
        vshufi32x4 zmm9,zmm17,zmm25,0xdd
        vshufi32x4 zmm10,zmm18,zmm26,0xdd
        vshufi32x4 zmm11,zmm19,zmm27,0xdd
        vshufi32x4 zmm12,zmm20,zmm28,0xdd
        vshufi32x4 zmm13,zmm21,zmm29,0xdd
        vshufi32x4 zmm14,zmm22,zmm30,0xdd
        vshufi32x4 zmm15,zmm23,zmm31,0xdd
        vmovdqu32 ZMMWORD PTR [r9],zmm0
        vmovdqu32 ZMMWORD PTR [r9+0x40],zmm1
        vmovdqu32 ZMMWORD PTR [r9+0x80],zmm2
        vmovdqu32 ZMMWORD PTR [r9+0xc0],zmm3
        vmovdqu32 ZMMWORD PTR [r9+0x100],zmm4
        vmovdqu32 ZMMWORD PTR [r9+0x140],zmm5
        vmovdqu32 ZMMWORD PTR [r9+0x180],zmm6
        vmovdqu32 ZMMWORD PTR [r9+0x1c0],zmm7
        vmovdqu32 ZMMWORD PTR [r9+0x200],zmm8
        vmovdqu32 ZMMWORD PTR [r9+0x240],zmm9
        vmovdqu32 ZMMWORD PTR [r9+0x280],zmm10
        vmovdqu32 ZMMWORD PTR [r9+0x2c0],zmm11
        vmovdqu32 ZMMWORD PTR [r9+0x300],zmm12
        vmovdqu32 ZMMWORD PTR [r9+0x340],zmm13
        vmovdqu32 ZMMWORD PTR [r9+0x380],zmm14
        vmovdqu32 ZMMWORD PTR [r9+0x3c0],zmm15
        vmovdqa32 zmm0,ZMMWORD PTR [rsp]
        vmovdqa32 zmm1,ZMMWORD PTR [rsp+0x40]
        vpaddd zmm2,zmm0,DWORD PTR [{DATA}+{ADD16}+rip]{{1to16}}
        vpcmpltud k1,zmm2,zmm0
        vpaddd zmm1{{k1}},zmm1,DWORD PTR [{DATA}+{ADD1}+rip]{{1to16}}
        vmovdqa32 ZMMWORD PTR [rsp],zmm2
        vmovdqa32 ZMMWORD PTR [rsp+0x40],zmm1
        add    r9,0x400
        sub    r10,0x10
        cmp    r10,0x10
        jae    3b
        test   r10,r10
        jne    2f
9:
        vzeroupper
        mov    rsp,rbp
        pop    rbp
        ret
2:
        test   r10,0x8
        je     2f
        vpbroadcastd ymm16,DWORD PTR [rsi]
        vpbroadcastd ymm17,DWORD PTR [rsi+0x4]
        vpbroadcastd ymm18,DWORD PTR [rsi+0x8]
        vpbroadcastd ymm19,DWORD PTR [rsi+0xc]
        vpbroadcastd ymm20,DWORD PTR [rsi+0x10]
        vpbroadcastd ymm21,DWORD PTR [rsi+0x14]
        vpbroadcastd ymm22,DWORD PTR [rsi+0x18]
        vpbroadcastd ymm23,DWORD PTR [rsi+0x1c]
        vpbroadcastd ymm24,DWORD PTR [rsi+0x20]
        vpbroadcastd ymm25,DWORD PTR [rsi+0x24]
        vpbroadcastd ymm26,DWORD PTR [rsi+0x28]
        vpbroadcastd ymm27,DWORD PTR [rsi+0x2c]
        vpbroadcastd ymm28,DWORD PTR [rsi+0x30]
        vpbroadcastd ymm29,DWORD PTR [rsi+0x34]
        vpbroadcastd ymm30,DWORD PTR [rsi+0x38]
        vpbroadcastd ymm31,DWORD PTR [rsi+0x3c]
        vpbroadcastd ymm0,DWORD PTR [rdi]
        vpbroadcastd ymm1,DWORD PTR [rdi+0x4]
        vpbroadcastd ymm2,DWORD PTR [rdi+0x8]
        vpbroadcastd ymm3,DWORD PTR [rdi+0xc]
        vpbroadcastd ymm4,DWORD PTR [rdi+0x10]
        vpbroadcastd ymm5,DWORD PTR [rdi+0x14]
        vpbroadcastd ymm6,DWORD PTR [rdi+0x18]
        vpbroadcastd ymm7,DWORD PTR [rdi+0x1c]
        vpbroadcastd ymm8,DWORD PTR [{DATA}+{BLAKE3_IV_0}+rip]
        vpbroadcastd ymm9,DWORD PTR [{DATA}+{BLAKE3_IV_1}+rip]
        vpbroadcastd ymm10,DWORD PTR [{DATA}+{BLAKE3_IV_2}+rip]
        vpbroadcastd ymm11,DWORD PTR [{DATA}+{BLAKE3_IV_3}+rip]
        vmovdqa ymm12,YMMWORD PTR [rsp]
        vmovdqa ymm13,YMMWORD PTR [rsp+0x40]
        vpbroadcastd ymm14,edx
        vpbroadcastd ymm15,r8d
        vpaddd ymm0,ymm0,ymm16
        vpaddd ymm1,ymm1,ymm18
        vpaddd ymm2,ymm2,ymm20
        vpaddd ymm3,ymm3,ymm22
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vprord ymm15,ymm15,0x10
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0xc
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vpaddd ymm0,ymm0,ymm17
        vpaddd ymm1,ymm1,ymm19
        vpaddd ymm2,ymm2,ymm21
        vpaddd ymm3,ymm3,ymm23
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vprord ymm15,ymm15,0x8
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0x7
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vpaddd ymm0,ymm0,ymm24
        vpaddd ymm1,ymm1,ymm26
        vpaddd ymm2,ymm2,ymm28
        vpaddd ymm3,ymm3,ymm30
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x10
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vprord ymm4,ymm4,0xc
        vpaddd ymm0,ymm0,ymm25
        vpaddd ymm1,ymm1,ymm27
        vpaddd ymm2,ymm2,ymm29
        vpaddd ymm3,ymm3,ymm31
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x8
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vprord ymm4,ymm4,0x7
        vpaddd ymm0,ymm0,ymm18
        vpaddd ymm1,ymm1,ymm19
        vpaddd ymm2,ymm2,ymm23
        vpaddd ymm3,ymm3,ymm20
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vprord ymm15,ymm15,0x10
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0xc
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vpaddd ymm0,ymm0,ymm22
        vpaddd ymm1,ymm1,ymm26
        vpaddd ymm2,ymm2,ymm16
        vpaddd ymm3,ymm3,ymm29
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vprord ymm15,ymm15,0x8
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0x7
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vpaddd ymm0,ymm0,ymm17
        vpaddd ymm1,ymm1,ymm28
        vpaddd ymm2,ymm2,ymm25
        vpaddd ymm3,ymm3,ymm31
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x10
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vprord ymm4,ymm4,0xc
        vpaddd ymm0,ymm0,ymm27
        vpaddd ymm1,ymm1,ymm21
        vpaddd ymm2,ymm2,ymm30
        vpaddd ymm3,ymm3,ymm24
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x8
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vprord ymm4,ymm4,0x7
        vpaddd ymm0,ymm0,ymm19
        vpaddd ymm1,ymm1,ymm26
        vpaddd ymm2,ymm2,ymm29
        vpaddd ymm3,ymm3,ymm23
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vprord ymm15,ymm15,0x10
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0xc
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vpaddd ymm0,ymm0,ymm20
        vpaddd ymm1,ymm1,ymm28
        vpaddd ymm2,ymm2,ymm18
        vpaddd ymm3,ymm3,ymm30
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vprord ymm15,ymm15,0x8
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0x7
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vpaddd ymm0,ymm0,ymm22
        vpaddd ymm1,ymm1,ymm25
        vpaddd ymm2,ymm2,ymm27
        vpaddd ymm3,ymm3,ymm24
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x10
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vprord ymm4,ymm4,0xc
        vpaddd ymm0,ymm0,ymm21
        vpaddd ymm1,ymm1,ymm16
        vpaddd ymm2,ymm2,ymm31
        vpaddd ymm3,ymm3,ymm17
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x8
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vprord ymm4,ymm4,0x7
        vpaddd ymm0,ymm0,ymm26
        vpaddd ymm1,ymm1,ymm28
        vpaddd ymm2,ymm2,ymm30
        vpaddd ymm3,ymm3,ymm29
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vprord ymm15,ymm15,0x10
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0xc
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vpaddd ymm0,ymm0,ymm23
        vpaddd ymm1,ymm1,ymm25
        vpaddd ymm2,ymm2,ymm19
        vpaddd ymm3,ymm3,ymm31
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vprord ymm15,ymm15,0x8
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0x7
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vpaddd ymm0,ymm0,ymm20
        vpaddd ymm1,ymm1,ymm27
        vpaddd ymm2,ymm2,ymm21
        vpaddd ymm3,ymm3,ymm17
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x10
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vprord ymm4,ymm4,0xc
        vpaddd ymm0,ymm0,ymm16
        vpaddd ymm1,ymm1,ymm18
        vpaddd ymm2,ymm2,ymm24
        vpaddd ymm3,ymm3,ymm22
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x8
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vprord ymm4,ymm4,0x7
        vpaddd ymm0,ymm0,ymm28
        vpaddd ymm1,ymm1,ymm25
        vpaddd ymm2,ymm2,ymm31
        vpaddd ymm3,ymm3,ymm30
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vprord ymm15,ymm15,0x10
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0xc
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vpaddd ymm0,ymm0,ymm29
        vpaddd ymm1,ymm1,ymm27
        vpaddd ymm2,ymm2,ymm26
        vpaddd ymm3,ymm3,ymm24
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vprord ymm15,ymm15,0x8
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0x7
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vpaddd ymm0,ymm0,ymm23
        vpaddd ymm1,ymm1,ymm21
        vpaddd ymm2,ymm2,ymm16
        vpaddd ymm3,ymm3,ymm22
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x10
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vprord ymm4,ymm4,0xc
        vpaddd ymm0,ymm0,ymm18
        vpaddd ymm1,ymm1,ymm19
        vpaddd ymm2,ymm2,ymm17
        vpaddd ymm3,ymm3,ymm20
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x8
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vprord ymm4,ymm4,0x7
        vpaddd ymm0,ymm0,ymm25
        vpaddd ymm1,ymm1,ymm27
        vpaddd ymm2,ymm2,ymm24
        vpaddd ymm3,ymm3,ymm31
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vprord ymm15,ymm15,0x10
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0xc
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vpaddd ymm0,ymm0,ymm30
        vpaddd ymm1,ymm1,ymm21
        vpaddd ymm2,ymm2,ymm28
        vpaddd ymm3,ymm3,ymm17
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vprord ymm15,ymm15,0x8
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0x7
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vpaddd ymm0,ymm0,ymm29
        vpaddd ymm1,ymm1,ymm16
        vpaddd ymm2,ymm2,ymm18
        vpaddd ymm3,ymm3,ymm20
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x10
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vprord ymm4,ymm4,0xc
        vpaddd ymm0,ymm0,ymm19
        vpaddd ymm1,ymm1,ymm26
        vpaddd ymm2,ymm2,ymm22
        vpaddd ymm3,ymm3,ymm23
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x8
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vprord ymm4,ymm4,0x7
        vpaddd ymm0,ymm0,ymm27
        vpaddd ymm1,ymm1,ymm21
        vpaddd ymm2,ymm2,ymm17
        vpaddd ymm3,ymm3,ymm24
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vprord ymm15,ymm15,0x10
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0xc
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vpaddd ymm0,ymm0,ymm31
        vpaddd ymm1,ymm1,ymm16
        vpaddd ymm2,ymm2,ymm25
        vpaddd ymm3,ymm3,ymm22
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm1,ymm1,ymm5
        vpaddd ymm2,ymm2,ymm6
        vpaddd ymm3,ymm3,ymm7
        vpxord ymm12,ymm12,ymm0
        vpxord ymm13,ymm13,ymm1
        vpxord ymm14,ymm14,ymm2
        vpxord ymm15,ymm15,ymm3
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vprord ymm15,ymm15,0x8
        vpaddd ymm8,ymm8,ymm12
        vpaddd ymm9,ymm9,ymm13
        vpaddd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm15
        vpxord ymm4,ymm4,ymm8
        vpxord ymm5,ymm5,ymm9
        vpxord ymm6,ymm6,ymm10
        vpxord ymm7,ymm7,ymm11
        vprord ymm4,ymm4,0x7
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vpaddd ymm0,ymm0,ymm30
        vpaddd ymm1,ymm1,ymm18
        vpaddd ymm2,ymm2,ymm19
        vpaddd ymm3,ymm3,ymm23
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x10
        vprord ymm12,ymm12,0x10
        vprord ymm13,ymm13,0x10
        vprord ymm14,ymm14,0x10
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0xc
        vprord ymm6,ymm6,0xc
        vprord ymm7,ymm7,0xc
        vprord ymm4,ymm4,0xc
        vpaddd ymm0,ymm0,ymm26
        vpaddd ymm1,ymm1,ymm28
        vpaddd ymm2,ymm2,ymm20
        vpaddd ymm3,ymm3,ymm29
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm1,ymm1,ymm6
        vpaddd ymm2,ymm2,ymm7
        vpaddd ymm3,ymm3,ymm4
        vpxord ymm15,ymm15,ymm0
        vpxord ymm12,ymm12,ymm1
        vpxord ymm13,ymm13,ymm2
        vpxord ymm14,ymm14,ymm3
        vprord ymm15,ymm15,0x8
        vprord ymm12,ymm12,0x8
        vprord ymm13,ymm13,0x8
        vprord ymm14,ymm14,0x8
        vpaddd ymm10,ymm10,ymm15
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm8,ymm8,ymm13
        vpaddd ymm9,ymm9,ymm14
        vpxord ymm5,ymm5,ymm10
        vpxord ymm6,ymm6,ymm11
        vpxord ymm7,ymm7,ymm8
        vpxord ymm4,ymm4,ymm9
        vprord ymm5,ymm5,0x7
        vprord ymm6,ymm6,0x7
        vprord ymm7,ymm7,0x7
        vprord ymm4,ymm4,0x7
        vpxor  ymm0,ymm0,ymm8
        vpxor  ymm1,ymm1,ymm9
        vpxor  ymm2,ymm2,ymm10
        vpxor  ymm3,ymm3,ymm11
        vpxor  ymm4,ymm4,ymm12
        vpxor  ymm5,ymm5,ymm13
        vpxor  ymm6,ymm6,ymm14
        vpxor  ymm7,ymm7,ymm15
        vpxord ymm8,ymm8,DWORD PTR [rdi]{{1to8}}
        vpxord ymm9,ymm9,DWORD PTR [rdi+0x4]{{1to8}}
        vpxord ymm10,ymm10,DWORD PTR [rdi+0x8]{{1to8}}
        vpxord ymm11,ymm11,DWORD PTR [rdi+0xc]{{1to8}}
        vpxord ymm12,ymm12,DWORD PTR [rdi+0x10]{{1to8}}
        vpxord ymm13,ymm13,DWORD PTR [rdi+0x14]{{1to8}}
        vpxord ymm14,ymm14,DWORD PTR [rdi+0x18]{{1to8}}
        vpxord ymm15,ymm15,DWORD PTR [rdi+0x1c]{{1to8}}
        vpunpckldq ymm16,ymm0,ymm1
        vpunpckhdq ymm17,ymm0,ymm1
        vpunpckldq ymm18,ymm2,ymm3
        vpunpckhdq ymm19,ymm2,ymm3
        vpunpckldq ymm20,ymm4,ymm5
        vpunpckhdq ymm21,ymm4,ymm5
        vpunpckldq ymm22,ymm6,ymm7
        vpunpckhdq ymm23,ymm6,ymm7
        vpunpckldq ymm24,ymm8,ymm9
        vpunpckhdq ymm25,ymm8,ymm9
        vpunpckldq ymm26,ymm10,ymm11
        vpunpckhdq ymm27,ymm10,ymm11
        vpunpckldq ymm28,ymm12,ymm13
        vpunpckhdq ymm29,ymm12,ymm13
        vpunpckldq ymm30,ymm14,ymm15
        vpunpckhdq ymm31,ymm14,ymm15
        vpunpcklqdq ymm0,ymm16,ymm18
        vpunpckhqdq ymm1,ymm16,ymm18
        vpunpcklqdq ymm2,ymm17,ymm19
        vpunpckhqdq ymm3,ymm17,ymm19
        vpunpcklqdq ymm4,ymm20,ymm22
        vpunpckhqdq ymm5,ymm20,ymm22
        vpunpcklqdq ymm6,ymm21,ymm23
        vpunpckhqdq ymm7,ymm21,ymm23
        vpunpcklqdq ymm8,ymm24,ymm26
        vpunpckhqdq ymm9,ymm24,ymm26
        vpunpcklqdq ymm10,ymm25,ymm27
        vpunpckhqdq ymm11,ymm25,ymm27
        vpunpcklqdq ymm12,ymm28,ymm30
        vpunpckhqdq ymm13,ymm28,ymm30
        vpunpcklqdq ymm14,ymm29,ymm31
        vpunpckhqdq ymm15,ymm29,ymm31
        vshufi32x4 ymm16,ymm0,ymm4,0x0
        vshufi32x4 ymm17,ymm8,ymm12,0x0
        vshufi32x4 ymm18,ymm1,ymm5,0x0
        vshufi32x4 ymm19,ymm9,ymm13,0x0
        vshufi32x4 ymm20,ymm2,ymm6,0x0
        vshufi32x4 ymm21,ymm10,ymm14,0x0
        vshufi32x4 ymm22,ymm3,ymm7,0x0
        vshufi32x4 ymm23,ymm11,ymm15,0x0
        vshufi32x4 ymm24,ymm0,ymm4,0x3
        vshufi32x4 ymm25,ymm8,ymm12,0x3
        vshufi32x4 ymm26,ymm1,ymm5,0x3
        vshufi32x4 ymm27,ymm9,ymm13,0x3
        vshufi32x4 ymm28,ymm2,ymm6,0x3
        vshufi32x4 ymm29,ymm10,ymm14,0x3
        vshufi32x4 ymm30,ymm3,ymm7,0x3
        vshufi32x4 ymm31,ymm11,ymm15,0x3
        vmovdqu32 YMMWORD PTR [r9],ymm16
        vmovdqu32 YMMWORD PTR [r9+0x20],ymm17
        vmovdqu32 YMMWORD PTR [r9+0x40],ymm18
        vmovdqu32 YMMWORD PTR [r9+0x60],ymm19
        vmovdqu32 YMMWORD PTR [r9+0x80],ymm20
        vmovdqu32 YMMWORD PTR [r9+0xa0],ymm21
        vmovdqu32 YMMWORD PTR [r9+0xc0],ymm22
        vmovdqu32 YMMWORD PTR [r9+0xe0],ymm23
        vmovdqu32 YMMWORD PTR [r9+0x100],ymm24
        vmovdqu32 YMMWORD PTR [r9+0x120],ymm25
        vmovdqu32 YMMWORD PTR [r9+0x140],ymm26
        vmovdqu32 YMMWORD PTR [r9+0x160],ymm27
        vmovdqu32 YMMWORD PTR [r9+0x180],ymm28
        vmovdqu32 YMMWORD PTR [r9+0x1a0],ymm29
        vmovdqu32 YMMWORD PTR [r9+0x1c0],ymm30
        vmovdqu32 YMMWORD PTR [r9+0x1e0],ymm31
        vmovdqa ymm0,YMMWORD PTR [rsp+0x20]
        vmovdqa ymm1,YMMWORD PTR [rsp+0x60]
        vmovdqa YMMWORD PTR [rsp],ymm0
        vmovdqa YMMWORD PTR [rsp+0x40],ymm1
        add    r9,0x200
        sub    r10,0x8
2:
        test   r10,0x4
        je     2f
        vbroadcasti32x4 zmm0,XMMWORD PTR [rdi]
        vbroadcasti32x4 zmm1,XMMWORD PTR [rdi+0x10]
        vbroadcasti32x4 zmm2,XMMWORD PTR [{DATA}+{BLAKE3_IV}+rip]
        vmovdqa xmm12,XMMWORD PTR [rsp]
        vmovdqa xmm13,XMMWORD PTR [rsp+0x40]
        vpunpckldq xmm14,xmm12,xmm13
        vpunpckhdq xmm15,xmm12,xmm13
        vpermq ymm14,ymm14,0xdc
        vpermq ymm15,ymm15,0xdc
        vpbroadcastd zmm12,edx
        vinserti64x4 zmm13,zmm14,ymm15,0x1
        mov    eax,0x4444
        kmovw  k2,eax
        vpblendmd zmm13{{k2}},zmm13,zmm12
        vpbroadcastd zmm15,r8d
        mov    eax,0x8888
        kmovw  k4,eax
        vpblendmd zmm3{{k4}},zmm13,zmm15
        mov    eax,0xaaaa
        kmovw  k3,eax
        vbroadcasti32x4 zmm8,XMMWORD PTR [rsi]
        vbroadcasti32x4 zmm9,XMMWORD PTR [rsi+0x10]
        vshufps zmm4,zmm8,zmm9,0x88
        vshufps zmm5,zmm8,zmm9,0xdd
        vbroadcasti32x4 zmm8,XMMWORD PTR [rsi+0x20]
        vbroadcasti32x4 zmm9,XMMWORD PTR [rsi+0x30]
        vshufps zmm6,zmm8,zmm9,0x88
        vshufps zmm7,zmm8,zmm9,0xdd
        vpshufd zmm6,zmm6,0x93
        vpshufd zmm7,zmm7,0x93
        mov    al,0x7
3:
        vpaddd zmm0,zmm0,zmm4
        vpaddd zmm0,zmm0,zmm1
        vpxord zmm3,zmm3,zmm0
        vprord zmm3,zmm3,0x10
        vpaddd zmm2,zmm2,zmm3
        vpxord zmm1,zmm1,zmm2
        vprord zmm1,zmm1,0xc
        vpaddd zmm0,zmm0,zmm5
        vpaddd zmm0,zmm0,zmm1
        vpxord zmm3,zmm3,zmm0
        vprord zmm3,zmm3,0x8
        vpaddd zmm2,zmm2,zmm3
        vpxord zmm1,zmm1,zmm2
        vprord zmm1,zmm1,0x7
        vpshufd zmm0,zmm0,0x93
        vpshufd zmm3,zmm3,0x4e
        vpshufd zmm2,zmm2,0x39
        vpaddd zmm0,zmm0,zmm6
        vpaddd zmm0,zmm0,zmm1
        vpxord zmm3,zmm3,zmm0
        vprord zmm3,zmm3,0x10
        vpaddd zmm2,zmm2,zmm3
        vpxord zmm1,zmm1,zmm2
        vprord zmm1,zmm1,0xc
        vpaddd zmm0,zmm0,zmm7
        vpaddd zmm0,zmm0,zmm1
        vpxord zmm3,zmm3,zmm0
        vprord zmm3,zmm3,0x8
        vpaddd zmm2,zmm2,zmm3
        vpxord zmm1,zmm1,zmm2
        vprord zmm1,zmm1,0x7
        vpshufd zmm0,zmm0,0x39
        vpshufd zmm3,zmm3,0x4e
        vpshufd zmm2,zmm2,0x93
        dec    al
        je     3f
        vshufps zmm8,zmm4,zmm5,0xd6
        vpshufd zmm9,zmm4,0xf
        vpshufd zmm4,zmm8,0x39
        vshufps zmm8,zmm6,zmm7,0xfa
        vpblendmd zmm9{{k3}},zmm9,zmm8
        vpunpcklqdq zmm8,zmm7,zmm5
        vpblendmd zmm8{{k4}},zmm8,zmm6
        vpshufd zmm8,zmm8,0x78
        vpunpckhdq zmm5,zmm5,zmm7
        vpunpckldq zmm6,zmm6,zmm5
        vpshufd zmm7,zmm6,0x1e
        vmovdqa32 zmm5,zmm9
        vmovdqa32 zmm6,zmm8
        jmp    3b
3:
        vpxord zmm0,zmm0,zmm2
        vpxord zmm1,zmm1,zmm3
        vbroadcasti32x4 zmm8,XMMWORD PTR [rdi]
        vbroadcasti32x4 zmm9,XMMWORD PTR [rdi+0x10]
        vpxord zmm2,zmm2,zmm8
        vpxord zmm3,zmm3,zmm9
        vmovdqu XMMWORD PTR [r9],xmm0
        vmovdqu XMMWORD PTR [r9+0x10],xmm1
        vmovdqu XMMWORD PTR [r9+0x20],xmm2
        vmovdqu XMMWORD PTR [r9+0x30],xmm3
        vextracti128 XMMWORD PTR [r9+0x40],ymm0,0x1
        vextracti128 XMMWORD PTR [r9+0x50],ymm1,0x1
        vextracti128 XMMWORD PTR [r9+0x60],ymm2,0x1
        vextracti128 XMMWORD PTR [r9+0x70],ymm3,0x1
        vextracti32x4 XMMWORD PTR [r9+0x80],zmm0,0x2
        vextracti32x4 XMMWORD PTR [r9+0x90],zmm1,0x2
        vextracti32x4 XMMWORD PTR [r9+0xa0],zmm2,0x2
        vextracti32x4 XMMWORD PTR [r9+0xb0],zmm3,0x2
        vextracti32x4 XMMWORD PTR [r9+0xc0],zmm0,0x3
        vextracti32x4 XMMWORD PTR [r9+0xd0],zmm1,0x3
        vextracti32x4 XMMWORD PTR [r9+0xe0],zmm2,0x3
        vextracti32x4 XMMWORD PTR [r9+0xf0],zmm3,0x3
        vmovdqa xmm0,XMMWORD PTR [rsp+0x10]
        vmovdqa xmm1,XMMWORD PTR [rsp+0x50]
        vmovdqa XMMWORD PTR [rsp],xmm0
        vmovdqa XMMWORD PTR [rsp+0x40],xmm1
        add    r9,0x100
        sub    r10,0x4
2:
        test   r10,0x2
        je     2f
        vbroadcasti128 ymm0,XMMWORD PTR [rdi]
        vbroadcasti128 ymm1,XMMWORD PTR [rdi+0x10]
        vmovd  xmm13,DWORD PTR [rsp]
        vpinsrd xmm13,xmm13,DWORD PTR [rsp+0x40],0x1
        vpinsrd xmm13,xmm13,edx,0x2
        vmovd  xmm14,DWORD PTR [rsp+0x4]
        vpinsrd xmm14,xmm14,DWORD PTR [rsp+0x44],0x1
        vpinsrd xmm14,xmm14,edx,0x2
        vinserti128 ymm13,ymm13,xmm14,0x1
        vbroadcasti128 ymm2,XMMWORD PTR [{DATA}+{BLAKE3_IV}+rip]
        vpbroadcastd ymm8,r8d
        vpblendd ymm3,ymm13,ymm8,0x88
        vbroadcasti128 ymm8,XMMWORD PTR [rsi]
        vbroadcasti128 ymm9,XMMWORD PTR [rsi+0x10]
        vshufps ymm4,ymm8,ymm9,0x88
        vshufps ymm5,ymm8,ymm9,0xdd
        vbroadcasti128 ymm8,XMMWORD PTR [rsi+0x20]
        vbroadcasti128 ymm9,XMMWORD PTR [rsi+0x30]
        vshufps ymm6,ymm8,ymm9,0x88
        vshufps ymm7,ymm8,ymm9,0xdd
        vpshufd ymm6,ymm6,0x93
        vpshufd ymm7,ymm7,0x93
        mov    al,0x7
3:
        vpaddd ymm0,ymm0,ymm4
        vpaddd ymm0,ymm0,ymm1
        vpxord ymm3,ymm3,ymm0
        vprord ymm3,ymm3,0x10
        vpaddd ymm2,ymm2,ymm3
        vpxord ymm1,ymm1,ymm2
        vprord ymm1,ymm1,0xc
        vpaddd ymm0,ymm0,ymm5
        vpaddd ymm0,ymm0,ymm1
        vpxord ymm3,ymm3,ymm0
        vprord ymm3,ymm3,0x8
        vpaddd ymm2,ymm2,ymm3
        vpxord ymm1,ymm1,ymm2
        vprord ymm1,ymm1,0x7
        vpshufd ymm0,ymm0,0x93
        vpshufd ymm3,ymm3,0x4e
        vpshufd ymm2,ymm2,0x39
        vpaddd ymm0,ymm0,ymm6
        vpaddd ymm0,ymm0,ymm1
        vpxord ymm3,ymm3,ymm0
        vprord ymm3,ymm3,0x10
        vpaddd ymm2,ymm2,ymm3
        vpxord ymm1,ymm1,ymm2
        vprord ymm1,ymm1,0xc
        vpaddd ymm0,ymm0,ymm7
        vpaddd ymm0,ymm0,ymm1
        vpxord ymm3,ymm3,ymm0
        vprord ymm3,ymm3,0x8
        vpaddd ymm2,ymm2,ymm3
        vpxord ymm1,ymm1,ymm2
        vprord ymm1,ymm1,0x7
        vpshufd ymm0,ymm0,0x39
        vpshufd ymm3,ymm3,0x4e
        vpshufd ymm2,ymm2,0x93
        dec    al
        je     3f
        vshufps ymm8,ymm4,ymm5,0xd6
        vpshufd ymm9,ymm4,0xf
        vpshufd ymm4,ymm8,0x39
        vshufps ymm8,ymm6,ymm7,0xfa
        vpblendd ymm9,ymm9,ymm8,0xaa
        vpunpcklqdq ymm8,ymm7,ymm5
        vpblendd ymm8,ymm8,ymm6,0x88
        vpshufd ymm8,ymm8,0x78
        vpunpckhdq ymm5,ymm5,ymm7
        vpunpckldq ymm6,ymm6,ymm5
        vpshufd ymm7,ymm6,0x1e
        vmovdqa ymm5,ymm9
        vmovdqa ymm6,ymm8
        jmp    3b
3:
        vpxor  ymm0,ymm0,ymm2
        vpxor  ymm1,ymm1,ymm3
        vbroadcasti128 ymm8,XMMWORD PTR [rdi]
        vbroadcasti128 ymm9,XMMWORD PTR [rdi+0x10]
        vpxor  ymm2,ymm2,ymm8
        vpxor  ymm3,ymm3,ymm9
        vmovdqu XMMWORD PTR [r9],xmm0
        vmovdqu XMMWORD PTR [r9+0x10],xmm1
        vmovdqu XMMWORD PTR [r9+0x20],xmm2
        vmovdqu XMMWORD PTR [r9+0x30],xmm3
        vextracti128 XMMWORD PTR [r9+0x40],ymm0,0x1
        vextracti128 XMMWORD PTR [r9+0x50],ymm1,0x1
        vextracti128 XMMWORD PTR [r9+0x60],ymm2,0x1
        vextracti128 XMMWORD PTR [r9+0x70],ymm3,0x1
        vmovdqu xmm0,XMMWORD PTR [rsp+0x8]
        vmovdqu xmm1,XMMWORD PTR [rsp+0x48]
        vmovdqa XMMWORD PTR [rsp],xmm0
        vmovdqa XMMWORD PTR [rsp+0x40],xmm1
        add    r9,0x80
        sub    r10,0x2
2:
        test   r10,0x1
        je     9b
        vmovdqu xmm0,XMMWORD PTR [rdi]
        vmovdqu xmm1,XMMWORD PTR [rdi+0x10]
        vmovd  xmm14,DWORD PTR [rsp]
        vpinsrd xmm14,xmm14,DWORD PTR [rsp+0x40],0x1
        vpinsrd xmm14,xmm14,edx,0x2
        vmovdqa xmm2,XMMWORD PTR [{DATA}+{BLAKE3_IV}+rip]
        vpinsrd xmm3,xmm14,r8d,0x3
        vmovups xmm8,XMMWORD PTR [rsi]
        vmovups xmm9,XMMWORD PTR [rsi+0x10]
        vshufps xmm4,xmm8,xmm9,0x88
        vshufps xmm5,xmm8,xmm9,0xdd
        vmovups xmm8,XMMWORD PTR [rsi+0x20]
        vmovups xmm9,XMMWORD PTR [rsi+0x30]
        vshufps xmm6,xmm8,xmm9,0x88
        vshufps xmm7,xmm8,xmm9,0xdd
        vpshufd xmm6,xmm6,0x93
        vpshufd xmm7,xmm7,0x93
        mov    al,0x7
3:
        vpaddd xmm0,xmm0,xmm4
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x10
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0xc
        vpaddd xmm0,xmm0,xmm5
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x8
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0x7
        vpshufd xmm0,xmm0,0x93
        vpshufd xmm3,xmm3,0x4e
        vpshufd xmm2,xmm2,0x39
        vpaddd xmm0,xmm0,xmm6
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x10
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0xc
        vpaddd xmm0,xmm0,xmm7
        vpaddd xmm0,xmm0,xmm1
        vpxord xmm3,xmm3,xmm0
        vprord xmm3,xmm3,0x8
        vpaddd xmm2,xmm2,xmm3
        vpxord xmm1,xmm1,xmm2
        vprord xmm1,xmm1,0x7
        vpshufd xmm0,xmm0,0x39
        vpshufd xmm3,xmm3,0x4e
        vpshufd xmm2,xmm2,0x93
        dec    al
        je     3f
        vshufps xmm8,xmm4,xmm5,0xd6
        vpshufd xmm9,xmm4,0xf
        vpshufd xmm4,xmm8,0x39
        vshufps xmm8,xmm6,xmm7,0xfa
        vpblendd xmm9,xmm9,xmm8,0xaa
        vpunpcklqdq xmm8,xmm7,xmm5
        vpblendd xmm8,xmm8,xmm6,0x88
        vpshufd xmm8,xmm8,0x78
        vpunpckhdq xmm5,xmm5,xmm7
        vpunpckldq xmm6,xmm6,xmm5
        vpshufd xmm7,xmm6,0x1e
        vmovdqa xmm5,xmm9
        vmovdqa xmm6,xmm8
        jmp    3b
3:
        vpxor  xmm0,xmm0,xmm2
        vpxor  xmm1,xmm1,xmm3
        vpxor  xmm2,xmm2,XMMWORD PTR [rdi]
        vpxor  xmm3,xmm3,XMMWORD PTR [rdi+0x10]
        vmovdqu XMMWORD PTR [r9],xmm0
        vmovdqu XMMWORD PTR [r9+0x10],xmm1
        vmovdqu XMMWORD PTR [r9+0x20],xmm2
        vmovdqu XMMWORD PTR [r9+0x30],xmm3
        jmp    9b
"#,
            DATA = sym DATA,
            BLAKE3_IV = const offset_of!(Data, blake3_iv),
            ADD0 = const offset_of!(Data, add0),
            ADD1 = const offset_of!(Data, add1),
            BLAKE3_IV_0 = const offset_of!(Data, blake3_iv),
            BLAKE3_IV_1 = const offset_of!(Data, blake3_iv) + 4,
            BLAKE3_IV_2 = const offset_of!(Data, blake3_iv) + 8,
            BLAKE3_IV_3 = const offset_of!(Data, blake3_iv) + 12,
            ADD16 = const offset_of!(Data, add16),
        )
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
    #[inline]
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

    #[inline(always)]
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
            if input.is_empty() {
                return self;
            }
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

        if input.len() > BLOCK_LEN {
            with_compress_in_place!(self.platform, f => self.compress_blocks(&mut input, f));
        }

        debug_assert_eq!(self.buf_len, 0);
        self.buf[..input.len()].copy_from_slice(input);
        self.buf_len = input.len() as u8;
        debug_assert!(self.count() <= CHUNK_LEN);
        self
    }

    #[inline(always)]
    fn compress_blocks(
        &mut self,
        input: &mut &[u8],
        compress: impl Fn(&mut CVWords, &[u8; BLOCK_LEN], u8, u64, u8),
    ) {
        while input.len() > BLOCK_LEN {
            debug_assert_eq!(self.buf_len, 0);
            let block_flags = self.flags | self.start_flag();
            compress(
                &mut self.cv,
                input[..BLOCK_LEN].try_into().unwrap(),
                BLOCK_LEN as u8,
                self.chunk_counter,
                block_flags,
            );
            self.blocks_compressed += 1;
            *input = &input[BLOCK_LEN..];
        }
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

#[inline(always)]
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
    cv_stack: [MaybeUninit<CVBytes>; MAX_DEPTH + 1],
    cv_stack_len: u8,
}

impl Hasher {
    fn new_internal(key: &CVWords, flags: u8) -> Self {
        Self {
            key: *key,
            chunk_state: ChunkState::new(key, 0, flags, Platform::detect()),
            cv_stack: [MaybeUninit::uninit(); MAX_DEPTH + 1],
            cv_stack_len: 0,
        }
    }

    // The initialized prefix of the CV stack: entries below `cv_stack_len`.
    #[inline]
    fn cv_stack(&self) -> &[CVBytes] {
        let len = self.cv_stack_len as usize;
        assert!(len <= self.cv_stack.len());
        unsafe { std::slice::from_raw_parts(self.cv_stack.as_ptr().cast::<CVBytes>(), len) }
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
            let stack = self.cv_stack();
            let parent_output = parent_node_output(
                &stack[len - 2],
                &stack[len - 1],
                &self.key,
                self.chunk_state.flags,
                self.chunk_state.platform,
            );
            self.cv_stack[len - 2] = MaybeUninit::new(parent_output.chaining_value());
            self.cv_stack_len -= 1;
        }
    }

    fn push_cv(&mut self, new_cv: &CVBytes, chunk_counter: u64) {
        self.merge_cv_stack(chunk_counter);
        self.cv_stack[self.cv_stack_len as usize] = MaybeUninit::new(*new_cv);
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
        let stack = self.cv_stack();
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

    fn supported(name: &str) -> Option<Platform> {
        Some(match name {
            "portable" => Platform::Portable,
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            "sse2" if is_x86_feature_detected!("sse2") => Platform::Sse2,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "sse41" if is_x86_feature_detected!("sse4.1") => Platform::Sse41,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "avx2" if is_x86_feature_detected!("avx2") => Platform::Avx2,
            #[cfg(all(
                target_arch = "x86_64",
                target_os = "linux",
                target_pointer_width = "64"
            ))]
            "avx512"
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") =>
            {
                Platform::Avx512
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            "neon" => Platform::Neon,
            _ => return None,
        })
    }

    fn platform(name: &str) -> Platform {
        supported(name)
            .unwrap_or_else(|| panic!("backend {name:?} is not available on this machine"))
    }

    /// Names of the backends this machine can run, portable first.
    pub(crate) fn available_backends() -> Vec<&'static str> {
        ["portable", "sse2", "sse41", "avx2", "avx512", "neon"]
            .into_iter()
            .filter(|name| supported(name).is_some())
            .collect()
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

    /// Runs `xof_many` of the named backend; `out` holds whole blocks.
    pub(crate) fn xof_many(
        name: &str,
        cv: &[u32; 8],
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
        out: &mut [u8],
    ) {
        platform(name).xof_many(cv, block, block_len, counter, flags, out);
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
