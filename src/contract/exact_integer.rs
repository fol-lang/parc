//! Exact, canonical JSON transport for the full signed and unsigned C integer domain.

/// An integer value whose signedness and complete 128-bit magnitude are
/// preserved by the source contract.
///
/// JSON uses an explicit `sign` tag and a canonical decimal string so values
/// above `i128::MAX` are never rounded, truncated, or reinterpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExactInteger {
    Signed { value: i128 },
    Unsigned { value: u128 },
}
crate::json_enum! {
    #[tag = "sign"] #[deny_unknown_fields]
    ExactInteger {
        Signed: "signed" { value: "value" [with = signed_decimal] },
        Unsigned: "unsigned" { value: "value" [with = unsigned_decimal] },
    }
}

impl ExactInteger {
    pub const fn signed(value: i128) -> Self {
        Self::Signed { value }
    }

    pub const fn unsigned(value: u128) -> Self {
        Self::Unsigned { value }
    }

    pub const fn as_signed(self) -> Option<i128> {
        match self {
            Self::Signed { value } => Some(value),
            Self::Unsigned { .. } => None,
        }
    }

    pub const fn as_unsigned(self) -> Option<u128> {
        match self {
            Self::Unsigned { value } => Some(value),
            Self::Signed { .. } => None,
        }
    }
}

mod signed_decimal {
    use super::validate_decimal;
    use crate::json::{Error, FromJson, Reader, Result, Writer};

    pub(super) fn to_json(value: &i128, out: &mut Writer) {
        out.write_str(&value.to_string());
    }

    pub(super) fn from_json(input: &mut Reader<'_>) -> Result<i128> {
        let value = String::from_json(input)?;
        validate_decimal(&value, true)
            .then_some(())
            .ok_or_else(|| Error::custom("expected canonical decimal i128 string"))?;
        value.parse().map_err(Error::custom)
    }
}

mod unsigned_decimal {
    use super::validate_decimal;
    use crate::json::{Error, FromJson, Reader, Result, Writer};

    pub(super) fn to_json(value: &u128, out: &mut Writer) {
        out.write_str(&value.to_string());
    }

    pub(super) fn from_json(input: &mut Reader<'_>) -> Result<u128> {
        let value = String::from_json(input)?;
        validate_decimal(&value, false)
            .then_some(())
            .ok_or_else(|| Error::custom("expected canonical decimal u128 string"))?;
        value.parse().map_err(Error::custom)
    }
}

fn validate_decimal(value: &str, signed: bool) -> bool {
    if value.is_empty()
        || value.starts_with('+')
        || (value.starts_with('0') && value.len() != 1)
        || value.starts_with("-0")
    {
        return false;
    }
    value
        .bytes()
        .enumerate()
        .all(|(index, byte)| byte.is_ascii_digit() || (signed && index == 0 && byte == b'-'))
}
