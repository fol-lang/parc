//! Private schema-v2 data-transfer objects.
//!
//! Keeping these types private lets the typed API evolve without making
//! ordinary JSON construction a way to forge a checked domain value.

use crate::json::{self, RawValue};

use super::super::{
    Completeness, EffectiveSourceInputs, SchemaHeader, SourceDeclaration, SourceDiagnostic,
    SourceFile, SourceFingerprint, SourceMacro, SourcePackage, TargetFingerprint, TargetSpec,
    TargetSpecParts,
};
use crate::contract::package::SourcePackageParts;

#[derive(Debug)]
pub(crate) struct RawSourcePackageEnvelope {
    pub kind: String,
    pub schema: SchemaHeader,
    pub fingerprint: SourceFingerprint,
    pub payload: Box<RawValue>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    RawSourcePackageEnvelope {
        kind: "kind",
        schema: "schema",
        fingerprint: "fingerprint",
        payload: "payload",
    }
}

#[derive(Debug)]
pub(crate) struct SourcePackageEnvelope<'a> {
    pub kind: &'static str,
    pub schema: &'a SchemaHeader,
    pub fingerprint: SourceFingerprint,
    pub payload: SourcePackageWire,
}
crate::json_struct! {
    #[deny_unknown_fields]
    #[ser_only]
    SourcePackageEnvelope<'a> {
        kind: "kind",
        schema: "schema",
        fingerprint: "fingerprint",
        payload: "payload",
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TargetSpecWire {
    pub spec: TargetSpecParts,
    pub fingerprint: TargetFingerprint,
}
crate::json_struct! {
    #[deny_unknown_fields]
    TargetSpecWire {
        spec: "spec",
        fingerprint: "fingerprint",
    }
}

impl TargetSpecWire {
    pub(crate) fn from_domain(target: &TargetSpec) -> Self {
        Self {
            spec: target.parts(),
            fingerprint: target.fingerprint(),
        }
    }

    pub(crate) fn into_domain(self) -> Result<TargetSpec, super::super::TargetValidationError> {
        TargetSpec::try_from_parts_with_fingerprint(self.spec, self.fingerprint)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SourcePackageWire {
    pub schema: SchemaHeader,
    pub target: TargetSpecWire,
    pub files: Vec<SourceFile>,
    pub inputs: EffectiveSourceInputs,
    pub declarations: Vec<SourceDeclaration>,
    pub macros: Vec<SourceMacro>,
    pub diagnostics: Vec<SourceDiagnostic>,
    pub completeness: Completeness,
    pub fingerprint: SourceFingerprint,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourcePackageWire {
        schema: "schema",
        target: "target",
        files: "files",
        inputs: "inputs",
        declarations: "declarations",
        macros: "macros",
        diagnostics: "diagnostics",
        completeness: "completeness",
        fingerprint: "fingerprint",
    }
}

impl SourcePackageWire {
    pub(crate) fn from_domain(package: &SourcePackage) -> Self {
        Self {
            schema: package.schema().clone(),
            target: TargetSpecWire::from_domain(package.target()),
            files: package.files().to_vec(),
            inputs: package.inputs().clone(),
            declarations: package.declarations().to_vec(),
            macros: package.macros().to_vec(),
            diagnostics: package.diagnostics().to_vec(),
            completeness: package.completeness().clone(),
            fingerprint: package.fingerprint(),
        }
    }

    pub(crate) fn into_domain(self) -> Result<SourcePackage, super::super::TargetValidationError> {
        let target = self.target.into_domain()?;
        Ok(SourcePackage::from_parts(SourcePackageParts {
            schema: self.schema,
            target,
            files: self.files,
            inputs: self.inputs,
            declarations: self.declarations,
            macros: self.macros,
            diagnostics: self.diagnostics,
            completeness: self.completeness,
            fingerprint: self.fingerprint,
        }))
    }
}

struct FingerprintPayload<'a> {
    schema: &'a SchemaHeader,
    target: TargetSpecWire,
    files: &'a [SourceFile],
    inputs: &'a EffectiveSourceInputs,
    declarations: &'a [SourceDeclaration],
    macros: &'a [SourceMacro],
    diagnostics: &'a [SourceDiagnostic],
    completeness: &'a Completeness,
}
crate::json_struct! {
    #[deny_unknown_fields]
    #[ser_only]
    FingerprintPayload<'a> {
        schema: "schema",
        target: "target",
        files: "files",
        inputs: "inputs",
        declarations: "declarations",
        macros: "macros",
        diagnostics: "diagnostics",
        completeness: "completeness",
    }
}

/// Returns the canonical schema-v2 payload bytes used by the source
/// fingerprint. The cached source fingerprint itself is deliberately absent.
pub(crate) fn canonical_payload_bytes(package: &SourcePackage) -> Result<Vec<u8>, json::Error> {
    json::to_vec(&FingerprintPayload {
        schema: package.schema(),
        target: TargetSpecWire::from_domain(package.target()),
        files: package.files(),
        inputs: package.inputs(),
        declarations: package.declarations(),
        macros: package.macros(),
        diagnostics: package.diagnostics(),
        completeness: package.completeness(),
    })
}
