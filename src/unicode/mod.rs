//! Canonical composition (Unicode NFC) of text.

mod tables;

use tables::{
    composition_table_astral, CANONICAL_COMBINING_CLASS_KV, CANONICAL_COMBINING_CLASS_SALT,
    CANONICAL_DECOMPOSED_CHARS, CANONICAL_DECOMPOSED_KV, CANONICAL_DECOMPOSED_SALT,
    COMPOSITION_TABLE_KV, COMPOSITION_TABLE_SALT,
};

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// Returns the canonical composition (NFC) of `text`.
pub(crate) fn nfc(text: &str) -> String {
    if text.is_ascii() {
        return text.to_owned();
    }
    let mut composer = Composer::with_capacity(text.len());
    for character in text.chars() {
        composer.push(character);
    }
    composer.finish()
}

/// Canonical combining class of `character`; zero for starters.
pub(crate) fn combining_class(character: char) -> u8 {
    let key = character as u32;
    if key < 0x300 {
        return 0;
    }
    lookup(
        key,
        CANONICAL_COMBINING_CLASS_SALT,
        CANONICAL_COMBINING_CLASS_KV,
        |entry| entry >> 8,
    )
    .map_or(0, |entry| (entry & 0xff) as u8)
}

/// Full canonical decomposition of a non-Hangul `character`, if it has one.
pub(crate) fn canonical_decomposition(character: char) -> Option<&'static [char]> {
    let key = character as u32;
    if key < 0xC0 {
        return None;
    }
    let (_, (start, len)) = lookup(
        key,
        CANONICAL_DECOMPOSED_SALT,
        CANONICAL_DECOMPOSED_KV,
        |(entry_key, _)| entry_key,
    )?;
    Some(&CANONICAL_DECOMPOSED_CHARS[usize::from(start)..][..usize::from(len)])
}

/// Primary composite of `first` followed by `second`, if one exists.
pub(crate) fn compose_pair(first: char, second: char) -> Option<char> {
    let (first_value, second_value) = (first as u32, second as u32);
    if second_value < 0x300 {
        return None;
    }
    if (L_BASE..L_BASE + L_COUNT).contains(&first_value)
        && (V_BASE..V_BASE + V_COUNT).contains(&second_value)
    {
        let leading = first_value - L_BASE;
        let vowel = second_value - V_BASE;
        return char::from_u32(S_BASE + leading * N_COUNT + vowel * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&first_value)
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&second_value)
        && (first_value - S_BASE) % T_COUNT == 0
    {
        return char::from_u32(first_value + (second_value - T_BASE));
    }
    if first_value < 0x10000 && second_value < 0x10000 {
        lookup(
            (first_value << 16) | second_value,
            COMPOSITION_TABLE_SALT,
            COMPOSITION_TABLE_KV,
            |(entry_key, _)| entry_key,
        )
        .map(|(_, composed)| composed)
    } else {
        composition_table_astral(first, second)
    }
}

/// Minimal perfect hash lookup over a salt table and its key/value table.
fn lookup<T: Copy>(key: u32, salts: &[u16], entries: &[T], key_of: impl Fn(T) -> u32) -> Option<T> {
    let salt = u32::from(salts[slot(key, 0, salts.len())]);
    let entry = entries[slot(key, salt, salts.len())];
    (key_of(entry) == key).then_some(entry)
}

fn slot(key: u32, salt: u32, len: usize) -> usize {
    let hash = key.wrapping_add(salt).wrapping_mul(2654435769) ^ key.wrapping_mul(0x31415926);
    ((u64::from(hash) * len as u64) >> 32) as usize
}

/// Decomposes characters, reorders each run of non-starters by combining
/// class, and composes the result into `output`.
struct Composer {
    output: String,
    pending: InlineBuffer<(u8, char)>,
    starter: Option<char>,
    uncomposed: InlineBuffer<char>,
    last_class: Option<u8>,
}

impl Composer {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            output: String::with_capacity(capacity),
            pending: InlineBuffer::new(),
            starter: None,
            uncomposed: InlineBuffer::new(),
            last_class: None,
        }
    }

    fn push(&mut self, character: char) {
        let value = character as u32;
        if value < 0x80 {
            self.push_starter(character);
        } else if (S_BASE..S_BASE + S_COUNT).contains(&value) {
            let index = value - S_BASE;
            let trailing = index % T_COUNT;
            let jamo = [
                L_BASE + index / N_COUNT,
                V_BASE + (index % N_COUNT) / T_COUNT,
                T_BASE + trailing,
            ];
            let count = if trailing == 0 { 2 } else { 3 };
            for part in jamo[..count].iter().copied().filter_map(char::from_u32) {
                self.push_starter(part);
            }
        } else if let Some(parts) = canonical_decomposition(character) {
            for &part in parts {
                self.push_decomposed(part);
            }
        } else {
            self.push_decomposed(character);
        }
    }

    fn push_decomposed(&mut self, character: char) {
        match combining_class(character) {
            0 => self.push_starter(character),
            class => self.pending.push((class, character)),
        }
    }

    fn push_starter(&mut self, character: char) {
        self.flush_pending();
        self.compose(character, 0);
    }

    fn flush_pending(&mut self) {
        if self.pending.len == 0 {
            return;
        }
        let mut pending = std::mem::replace(&mut self.pending, InlineBuffer::new());
        pending.items().sort_by_key(|&(class, _)| class);
        for &(class, character) in pending.items().iter() {
            self.compose(character, class);
        }
        pending.clear();
        self.pending = pending;
    }

    fn emit_uncomposed(&mut self) {
        for &character in self.uncomposed.items().iter() {
            self.output.push(character);
        }
        self.uncomposed.clear();
    }

    fn compose(&mut self, character: char, class: u8) {
        let Some(starter) = self.starter else {
            if class == 0 {
                self.starter = Some(character);
            } else {
                self.output.push(character);
            }
            return;
        };
        let blocked = self.last_class.is_some_and(|last| last >= class);
        if !blocked {
            if let Some(composed) = compose_pair(starter, character) {
                self.starter = Some(composed);
                return;
            }
        }
        if class == 0 {
            self.output.push(starter);
            self.emit_uncomposed();
            self.starter = Some(character);
            self.last_class = None;
        } else {
            self.uncomposed.push(character);
            self.last_class = Some(class);
        }
    }

    fn finish(mut self) -> String {
        self.flush_pending();
        if let Some(starter) = self.starter {
            self.output.push(starter);
        }
        self.emit_uncomposed();
        self.output
    }
}

/// Up to four items stored inline, spilling every item to the heap beyond that.
struct InlineBuffer<T> {
    inline: [T; 4],
    len: usize,
    spilled: Vec<T>,
}

impl<T: Copy + Default> InlineBuffer<T> {
    fn new() -> Self {
        Self {
            inline: [T::default(); 4],
            len: 0,
            spilled: Vec::new(),
        }
    }

    fn push(&mut self, item: T) {
        if self.len < self.inline.len() {
            self.inline[self.len] = item;
        } else {
            if self.len == self.inline.len() {
                self.spilled.extend_from_slice(&self.inline);
            }
            self.spilled.push(item);
        }
        self.len += 1;
    }

    fn items(&mut self) -> &mut [T] {
        if self.len <= self.inline.len() {
            &mut self.inline[..self.len]
        } else {
            &mut self.spilled
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.spilled.clear();
    }
}
