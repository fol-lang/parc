use std::{fmt, str::FromStr};

use super::{DeclarationId, SourceRange, TargetFingerprint};
use crate::json::{self, FromJson, Reader, ToJson, Writer};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidDiagnosticCode;

impl fmt::Display for InvalidDiagnosticCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("diagnostic code must match PARC-[EWP][0-9][0-9][0-9][0-9]")
    }
}

impl std::error::Error for InvalidDiagnosticCode {}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DiagnosticCode(String);

impl DiagnosticCode {
    pub fn new(value: impl Into<String>) -> Result<Self, InvalidDiagnosticCode> {
        let value = value.into();
        let bytes = value.as_bytes();
        if bytes.len() == 10
            && &bytes[..5] == b"PARC-"
            && matches!(bytes[5], b'E' | b'W' | b'P')
            && bytes[6..].iter().all(u8::is_ascii_digit)
        {
            Ok(Self(value))
        } else {
            Err(InvalidDiagnosticCode)
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for DiagnosticCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for DiagnosticCode {
    type Err = InvalidDiagnosticCode;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value)
    }
}

impl ToJson for DiagnosticCode {
    fn to_json(&self, out: &mut Writer) {
        out.write_str(self.as_str());
    }
}

impl FromJson for DiagnosticCode {
    fn from_json(input: &mut Reader<'_>) -> json::Result<Self> {
        let value = String::from_json(input)?;
        Self::new(value).map_err(json::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiagnosticStage {
    Configuration,
    Preprocess,
    Parse,
    Recovery,
    Extract,
    Contract,
}
crate::json_enum! {
    DiagnosticStage {
        Configuration: "configuration",
        Preprocess: "preprocess",
        Parse: "parse",
        Recovery: "recovery",
        Extract: "extract",
        Contract: "contract",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Note,
    Warning,
    Error,
}
crate::json_enum! {
    Severity {
        Note: "note",
        Warning: "warning",
        Error: "error",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RelatedSource {
    pub message: String,
    pub range: SourceRange,
}
crate::json_struct! {
    #[deny_unknown_fields]
    RelatedSource {
        message: "message",
        range: "range",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SourceDiagnostic {
    pub code: DiagnosticCode,
    pub stage: DiagnosticStage,
    pub severity: Severity,
    /// Explicit effect on the package completeness proof. Scanners must use a
    /// forcing value for missing includes, unsupported directives, budget
    /// truncation, and every recovery event.
    pub completeness_impact: DiagnosticCompletenessImpact,
    pub message: String,
    pub range: Option<SourceRange>,
    pub related: Vec<RelatedSource>,
    pub declaration: Option<DeclarationId>,
    pub target: TargetFingerprint,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceDiagnostic {
        code: "code",
        stage: "stage",
        severity: "severity",
        completeness_impact: "completeness_impact",
        message: "message",
        range: "range",
        related: "related",
        declaration: "declaration",
        target: "target",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiagnosticCompletenessImpact {
    Informational,
    ForcesPartial,
    ForcesRejected,
}
crate::json_enum! {
    DiagnosticCompletenessImpact {
        Informational: "informational",
        ForcesPartial: "forces_partial",
        ForcesRejected: "forces_rejected",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupportStatus {
    Supported,
    Partial {
        code: DiagnosticCode,
        reason: String,
    },
    Unsupported {
        code: DiagnosticCode,
        reason: String,
    },
}
crate::json_enum! {
    #[tag = "status"] #[deny_unknown_fields]
    SupportStatus {
        Supported: "supported",
        Partial: "partial" { code: "code", reason: "reason" },
        Unsupported: "unsupported" { code: "code", reason: "reason" },
    }
}

impl SupportStatus {
    pub fn is_supported(&self) -> bool {
        matches!(self, Self::Supported)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Completeness {
    Complete,
    Partial { reasons: Vec<CompletenessReason> },
    Rejected { reasons: Vec<CompletenessReason> },
}
crate::json_enum! {
    #[tag = "state"] #[deny_unknown_fields]
    Completeness {
        Complete: "complete",
        Partial: "partial" { reasons: "reasons" },
        Rejected: "rejected" { reasons: "reasons" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CompletenessReason {
    pub code: DiagnosticCode,
    pub message: String,
    pub range: Option<SourceRange>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    CompletenessReason {
        code: "code",
        message: "message",
        range: "range",
    }
}
