//! Port of serde_json (MIT OR Apache-2.0, Copyright David Tolnay).

use super::error::{Error, ErrorCode};
use super::ryu;
use super::ToJson;

/// Output sink for [ToJson]: appends compact or pretty JSON to a byte buffer.
pub struct Writer {
    buf: Vec<u8>,
    pretty: bool,
    indent: usize,
    has_value: bool,
    value_mode: bool,
    error: Option<Error>,
}

/// State of an open object or array.
#[derive(Clone, Copy)]
pub struct Compound {
    first: bool,
}

impl Default for Writer {
    fn default() -> Self {
        Writer::new()
    }
}

impl Writer {
    /// Compact writer.
    pub fn new() -> Self {
        Writer::with_buffer(Vec::with_capacity(128), false)
    }

    /// Pretty writer: two-space indent, `": "` separators.
    pub fn pretty() -> Self {
        Writer::with_buffer(Vec::with_capacity(128), true)
    }

    /// Writer appending to an existing buffer.
    pub fn with_buffer(buf: Vec<u8>, pretty: bool) -> Self {
        Writer {
            buf,
            pretty,
            indent: 0,
            has_value: false,
            value_mode: false,
            error: None,
        }
    }

    pub(super) fn for_value() -> Self {
        let mut w = Writer::new();
        w.value_mode = true;
        w
    }

    /// True while building the text of a `to_value` conversion.
    pub fn is_value_mode(&self) -> bool {
        self.value_mode
    }

    /// Records the first error; the output is discarded by the caller.
    #[cold]
    pub fn fail(&mut self, error: Error) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    pub fn has_failed(&self) -> bool {
        self.error.is_some()
    }

    /// Returns the buffer, or the first recorded error.
    pub fn finish(self) -> Result<Vec<u8>, Error> {
        match self.error {
            Some(error) => Err(error),
            None => Ok(self.buf),
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn write_null(&mut self) {
        self.buf.extend_from_slice(b"null");
    }

    #[inline]
    pub fn write_bool(&mut self, value: bool) {
        self.buf
            .extend_from_slice(if value { b"true" as &[u8] } else { b"false" });
    }

    #[inline]
    pub fn write_u64(&mut self, value: u64) {
        write_u64(&mut self.buf, value);
    }

    #[inline]
    pub fn write_i64(&mut self, value: i64) {
        if value < 0 {
            self.buf.push(b'-');
        }
        write_u64(&mut self.buf, value.unsigned_abs());
    }

    pub fn write_u128(&mut self, value: u128) {
        if self.value_mode && value > u64::MAX as u128 {
            self.fail(Error::syntax(ErrorCode::NumberOutOfRange, 0, 0));
            return;
        }
        write_u128(&mut self.buf, value);
    }

    pub fn write_i128(&mut self, value: i128) {
        if self.value_mode && (value < i64::MIN as i128 || value > u64::MAX as i128) {
            self.fail(Error::syntax(ErrorCode::NumberOutOfRange, 0, 0));
            return;
        }
        if value < 0 {
            self.buf.push(b'-');
        }
        write_u128(&mut self.buf, value.unsigned_abs());
    }

    #[inline]
    pub fn write_f64(&mut self, value: f64) {
        if value.is_finite() {
            ryu::write_f64(value, &mut self.buf);
        } else {
            self.write_null();
        }
    }

    #[inline]
    pub fn write_f32(&mut self, value: f32) {
        if self.value_mode {
            self.write_f64(value as f64);
        } else if value.is_finite() {
            ryu::write_f32(value, &mut self.buf);
        } else {
            self.write_null();
        }
    }

    /// Writes a quoted, escaped string.
    #[inline]
    pub fn write_str(&mut self, value: &str) {
        self.buf.push(b'"');
        write_escaped(&mut self.buf, value.as_bytes());
        self.buf.push(b'"');
    }

    /// Writes `value` verbatim; it must already be valid JSON.
    #[inline]
    pub fn write_raw(&mut self, value: &str) {
        self.buf.extend_from_slice(value.as_bytes());
    }

    #[inline]
    pub fn begin_object(&mut self) -> Compound {
        if self.pretty {
            self.indent += 1;
            self.has_value = false;
        }
        self.buf.push(b'{');
        Compound { first: true }
    }

    /// Writes the separator before a key; the key itself follows.
    #[inline]
    pub fn begin_key(&mut self, state: &mut Compound) {
        if self.pretty {
            self.buf
                .extend_from_slice(if state.first { b"\n" as &[u8] } else { b",\n" });
            self.write_indent();
        } else if !state.first {
            self.buf.push(b',');
        }
        state.first = false;
    }

    /// Writes the separator between a key and its value.
    #[inline]
    pub fn begin_value(&mut self) {
        if self.pretty {
            self.buf.extend_from_slice(b": ");
        } else {
            self.buf.push(b':');
        }
    }

    /// Marks the end of an object value or array element.
    #[inline]
    pub fn end_value(&mut self) {
        self.has_value = true;
    }

    /// Writes a string key followed by its separator.
    #[inline]
    pub fn key(&mut self, state: &mut Compound, key: &str) {
        self.begin_key(state);
        self.write_str(key);
        self.begin_value();
    }

    /// Writes one `"key": value` entry.
    #[inline]
    pub fn field<T: ?Sized + ToJson>(&mut self, state: &mut Compound, key: &str, value: &T) {
        self.key(state, key);
        value.to_json(self);
        self.end_value();
    }

    #[inline]
    pub fn end_object(&mut self, _state: Compound) {
        if self.pretty {
            self.indent -= 1;
            if self.has_value {
                self.buf.push(b'\n');
                self.write_indent();
            }
        }
        self.buf.push(b'}');
    }

    #[inline]
    pub fn begin_array(&mut self) -> Compound {
        if self.pretty {
            self.indent += 1;
            self.has_value = false;
        }
        self.buf.push(b'[');
        Compound { first: true }
    }

    /// Writes the separator before an array element.
    #[inline]
    pub fn begin_element(&mut self, state: &mut Compound) {
        if self.pretty {
            self.buf
                .extend_from_slice(if state.first { b"\n" as &[u8] } else { b",\n" });
            self.write_indent();
        } else if !state.first {
            self.buf.push(b',');
        }
        state.first = false;
    }

    /// Writes one array element.
    #[inline]
    pub fn element<T: ?Sized + ToJson>(&mut self, state: &mut Compound, value: &T) {
        self.begin_element(state);
        value.to_json(self);
        self.end_value();
    }

    #[inline]
    pub fn end_array(&mut self, _state: Compound) {
        if self.pretty {
            self.indent -= 1;
            if self.has_value {
                self.buf.push(b'\n');
                self.write_indent();
            }
        }
        self.buf.push(b']');
    }

    /// Writes `{"name": value}`, the externally tagged form of a variant.
    pub fn variant<T: ?Sized + ToJson>(&mut self, name: &str, value: &T) {
        let mut state = self.begin_object();
        self.field(&mut state, name, value);
        self.end_object(state);
    }

    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.buf.extend_from_slice(b"  ");
        }
    }
}

const BB: u8 = b'b';
const TT: u8 = b't';
const NN: u8 = b'n';
const FF: u8 = b'f';
const RR: u8 = b'r';
const QU: u8 = b'"';
const BS: u8 = b'\\';
const UU: u8 = b'u';
const __: u8 = 0;

static ESCAPE: [u8; 256] = [
    UU, UU, UU, UU, UU, UU, UU, UU, BB, TT, NN, UU, FF, RR, UU, UU,
    UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU,
    __, __, QU, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, BS, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
    __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __,
];

static HEX_DIGITS: [u8; 16] = *b"0123456789abcdef";

/// Appends the escaped contents of a string (without quotes).
#[inline]
pub(super) fn write_escaped(out: &mut Vec<u8>, bytes: &[u8]) {
    let mut start = 0;
    for (i, &byte) in bytes.iter().enumerate() {
        let escape = ESCAPE[byte as usize];
        if escape == 0 {
            continue;
        }
        if start < i {
            out.extend_from_slice(&bytes[start..i]);
        }
        match escape {
            UU => out.extend_from_slice(&[
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX_DIGITS[(byte >> 4) as usize],
                HEX_DIGITS[(byte & 0xF) as usize],
            ]),
            other => out.extend_from_slice(&[b'\\', other]),
        }
        start = i + 1;
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
}

#[inline]
pub(super) fn write_u64(out: &mut Vec<u8>, mut n: u64) {
    let lut = &ryu::DIGIT_TABLE;
    let mut buf = [0u8; 20];
    let mut curr = buf.len();
    while n >= 10000 {
        let rem = (n % 10000) as usize;
        n /= 10000;
        let d1 = (rem / 100) * 2;
        let d2 = (rem % 100) * 2;
        curr -= 4;
        buf[curr..curr + 2].copy_from_slice(&lut[d1..d1 + 2]);
        buf[curr + 2..curr + 4].copy_from_slice(&lut[d2..d2 + 2]);
    }
    let mut n = n as usize;
    if n >= 100 {
        let d1 = (n % 100) * 2;
        n /= 100;
        curr -= 2;
        buf[curr..curr + 2].copy_from_slice(&lut[d1..d1 + 2]);
    }
    if n < 10 {
        curr -= 1;
        buf[curr] = b'0' + n as u8;
    } else {
        let d1 = n * 2;
        curr -= 2;
        buf[curr..curr + 2].copy_from_slice(&lut[d1..d1 + 2]);
    }
    out.extend_from_slice(&buf[curr..]);
}

fn write_u128(out: &mut Vec<u8>, n: u128) {
    const TEN19: u128 = 10_000_000_000_000_000_000;
    if n <= u64::MAX as u128 {
        write_u64(out, n as u64);
        return;
    }
    let low = (n % TEN19) as u64;
    let rest = n / TEN19;
    if rest <= u64::MAX as u128 {
        write_u64(out, rest as u64);
    } else {
        write_u64(out, (rest / TEN19) as u64);
        write_padded19(out, (rest % TEN19) as u64);
    }
    write_padded19(out, low);
}

fn write_padded19(out: &mut Vec<u8>, n: u64) {
    let mut digits = Vec::with_capacity(20);
    write_u64(&mut digits, n);
    for _ in digits.len()..19 {
        out.push(b'0');
    }
    out.extend_from_slice(&digits);
}
