use std::{fmt, str::FromStr};

use super::canonical::CanonicalHasher;
use crate::json::{self, FromJson, Reader, ToJson, Writer};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Digest32([u8; 32]);

impl Digest32 {
    pub(crate) const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub(crate) const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FingerprintParseError {
    Prefix { expected: &'static str },
    Shape,
}

impl fmt::Display for FingerprintParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prefix { expected } => {
                write!(formatter, "expected fingerprint prefix '{expected}'")
            }
            Self::Shape => formatter
                .write_str("fingerprint must contain exactly 64 lowercase hexadecimal digits"),
        }
    }
}

impl std::error::Error for FingerprintParseError {}

/// A prefix followed by the lowercase hex of a 32-byte digest, built on the stack.
pub(crate) struct PrefixedHex {
    text: [u8; 80],
    len: usize,
}

impl PrefixedHex {
    pub(crate) fn new(prefix: &str, bytes: &[u8; 32]) -> Self {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut text = [0_u8; 80];
        let start = prefix.len();
        text[..start].copy_from_slice(prefix.as_bytes());
        for (index, byte) in bytes.iter().enumerate() {
            text[start + index * 2] = HEX[(byte >> 4) as usize];
            text[start + index * 2 + 1] = HEX[(byte & 0x0f) as usize];
        }
        Self {
            text,
            len: start + 64,
        }
    }

    pub(crate) fn as_str(&self) -> &str {
        std::str::from_utf8(&self.text[..self.len]).expect("prefix and hex digits are UTF-8")
    }
}

fn decode_prefixed(value: &str, prefix: &'static str) -> Result<Digest32, FingerprintParseError> {
    let Some(hex) = value.strip_prefix(prefix) else {
        return Err(FingerprintParseError::Prefix { expected: prefix });
    };
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(FingerprintParseError::Shape);
    }
    let mut bytes = [0_u8; 32];
    for (index, pair) in hex.as_bytes().chunks_exact(2).enumerate() {
        let high = decode_nibble(pair[0]);
        let low = decode_nibble(pair[1]);
        bytes[index] = (high << 4) | low;
    }
    Ok(Digest32::new(bytes))
}

fn decode_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => unreachable!("shape checked before decoding"),
    }
}

macro_rules! fingerprint_type {
    ($name:ident, $prefix:literal, $context:literal) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(Digest32);

        impl $name {
            pub(crate) fn derive(bytes: &[u8]) -> Self {
                let mut hasher = CanonicalHasher::new($context);
                hasher.field(bytes);
                Self(Digest32::new(hasher.finish()))
            }

            pub const fn as_bytes(&self) -> &[u8; 32] {
                self.0.as_bytes()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(PrefixedHex::new($prefix, self.as_bytes()).as_str())
            }
        }

        impl FromStr for $name {
            type Err = FingerprintParseError;

            fn from_str(value: &str) -> Result<Self, Self::Err> {
                decode_prefixed(value, $prefix).map(Self)
            }
        }

        impl ToJson for $name {
            fn to_json(&self, out: &mut Writer) {
                out.write_str(PrefixedHex::new($prefix, self.as_bytes()).as_str());
            }
        }

        impl FromJson for $name {
            fn from_json(input: &mut Reader<'_>) -> json::Result<Self> {
                let value = String::from_json(input)?;
                value.parse().map_err(json::Error::custom)
            }
        }
    };
}

fingerprint_type!(
    ContentFingerprint,
    "pcontent1_",
    "follang.parc.content-fingerprint.v1"
);
fingerprint_type!(
    TargetFingerprint,
    "ptarget1_",
    "follang.parc.target-fingerprint.v1"
);
fingerprint_type!(
    SourceFingerprint,
    "psource2_",
    "follang.parc.source-package-fingerprint.v2"
);

impl ContentFingerprint {
    pub fn from_content(content: &[u8]) -> Self {
        Self::derive(content)
    }

    pub(crate) fn from_reader(reader: impl std::io::Read, length: u64) -> std::io::Result<Self> {
        let mut hasher = CanonicalHasher::new("follang.parc.content-fingerprint.v1");
        hasher.field_reader(length, reader)?;
        Ok(Self(Digest32::new(hasher.finish())))
    }
}
