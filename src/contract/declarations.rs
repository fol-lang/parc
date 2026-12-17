use super::{
    CType, CallingConvention, ChildId, DeclarationId, DiagnosticCode, ExactInteger,
    FunctionPrototype, OccurrenceId, SourceAttribute, SourceProvenance, SourceRange, SupportStatus,
};
use super::{ContentFingerprint, EntityNamespace, EntityScope};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceDeclaration {
    pub id: DeclarationId,
    pub identity: DeclarationIdentity,
    pub name: Option<SourceName>,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub occurrences: Vec<DeclarationOccurrence>,
    pub support: SupportStatus,
    pub kind: SourceDeclarationKind,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceDeclaration {
        id: "id",
        identity: "identity",
        name: "name",
        linkage: "linkage",
        visibility: "visibility",
        occurrences: "occurrences",
        support: "support",
        kind: "kind",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclarationIdentity {
    Named {
        namespace: EntityNamespace,
        scope: EntityScope,
        normalized_name: String,
    },
    Anonymous {
        scope: EntityScope,
        token_fingerprint: ContentFingerprint,
        duplicate_ordinal: u64,
    },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    DeclarationIdentity {
        Named: "named" {
            namespace: "namespace",
            scope: "scope",
            normalized_name: "normalized_name",
        },
        Anonymous: "anonymous" {
            scope: "scope",
            token_fingerprint: "token_fingerprint",
            duplicate_ordinal: "duplicate_ordinal",
        },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceName {
    pub normalized: String,
    pub original: String,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceName {
        normalized: "normalized",
        original: "original",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Linkage {
    External,
    Internal,
    None,
}
crate::json_enum! {
    Linkage {
        External: "external",
        Internal: "internal",
        None: "none",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    /// No explicit source visibility and no proven target/compiler default.
    Unspecified,
    /// An explicit source `visibility("default")` request.
    ExplicitDefault,
    /// Default visibility proven from the effective target/compiler inputs.
    TargetDefault,
    Hidden,
    Protected,
    Internal,
}
crate::json_enum! {
    Visibility {
        Unspecified: "unspecified",
        ExplicitDefault: "explicit_default",
        TargetDefault: "target_default",
        Hidden: "hidden",
        Protected: "protected",
        Internal: "internal",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclarationOccurrence {
    pub id: OccurrenceId,
    pub range: SourceRange,
    pub name_range: Option<SourceRange>,
    pub spelling: String,
    pub normalized_tokens: Vec<String>,
    pub duplicate_ordinal: u64,
    pub storage: StorageClass,
    pub is_definition: bool,
    pub attributes: Vec<SourceAttribute>,
    pub provenance: SourceProvenance,
}
crate::json_struct! {
    #[deny_unknown_fields]
    DeclarationOccurrence {
        id: "id",
        range: "range",
        name_range: "name_range",
        spelling: "spelling",
        normalized_tokens: "normalized_tokens",
        duplicate_ordinal: "duplicate_ordinal",
        storage: "storage",
        is_definition: "is_definition",
        attributes: "attributes",
        provenance: "provenance",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageClass {
    None,
    Typedef,
    Extern,
    Static,
    ThreadLocal,
    Auto,
    Register,
}
crate::json_enum! {
    StorageClass {
        None: "none",
        Typedef: "typedef",
        Extern: "extern",
        Static: "static",
        ThreadLocal: "thread_local",
        Auto: "auto",
        Register: "register",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceDeclarationKind {
    Function(SourceFunction),
    Record(SourceRecord),
    Enum(SourceEnum),
    TypeAlias(SourceTypeAlias),
    Variable(SourceVariable),
    Unsupported(SourceUnsupported),
}
crate::json_enum! {
    #[tag = "kind"] #[content = "value"] #[deny_unknown_fields]
    SourceDeclarationKind {
        Function: "function" (_),
        Record: "record" (_),
        Enum: "enum" (_),
        TypeAlias: "type_alias" (_),
        Variable: "variable" (_),
        Unsupported: "unsupported" (_),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFunction {
    pub link_name: String,
    pub return_type: CType,
    pub parameters: Vec<SourceParameter>,
    pub prototype: FunctionPrototype,
    pub calling_convention: CallingConvention,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceFunction {
        link_name: "link_name",
        return_type: "return_type",
        parameters: "parameters",
        prototype: "prototype",
        calling_convention: "calling_convention",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceParameter {
    pub id: ChildId,
    /// Zero-based semantic prototype position. Parameter names are deliberately
    /// excluded from identity because C redeclarations may rename or omit them.
    pub ordinal: u64,
    pub name: Option<SourceName>,
    pub ty: CType,
    pub range: SourceRange,
    pub provenance: SourceProvenance,
    pub attributes: Vec<SourceAttribute>,
    pub support: SupportStatus,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceParameter {
        id: "id",
        ordinal: "ordinal",
        name: "name",
        ty: "ty",
        range: "range",
        provenance: "provenance",
        attributes: "attributes",
        support: "support",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    Struct,
    Union,
}
crate::json_enum! {
    RecordKind {
        Struct: "struct",
        Union: "union",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordCompleteness {
    Complete,
    Incomplete,
}
crate::json_enum! {
    RecordCompleteness {
        Complete: "complete",
        Incomplete: "incomplete",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRecord {
    pub kind: RecordKind,
    pub completeness: RecordCompleteness,
    pub fields: Vec<SourceField>,
    /// A minimum alignment the declaration requests beyond its fields' own --
    /// `struct __attribute__((aligned(64))) S` -- in bytes. Absent for the
    /// natural alignment, which is what every record without the attribute
    /// has, so such a package serializes exactly as it did.
    pub alignment_bytes: Option<u64>,
    /// The `#pragma pack(N)` width, in bytes, active across the whole
    /// definition: no member is aligned beyond it. Absent without packing.
    pub packing_bytes: Option<u64>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceRecord {
        kind: "kind",
        completeness: "completeness",
        fields: "fields",
        alignment_bytes: "alignment_bytes" [default, skip_if = Option::is_none],
        packing_bytes: "packing_bytes" [default, skip_if = Option::is_none],
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceField {
    pub id: ChildId,
    pub name: Option<SourceName>,
    pub ty: CType,
    pub bit_width: Option<BitWidth>,
    pub range: SourceRange,
    pub provenance: SourceProvenance,
    pub attributes: Vec<SourceAttribute>,
    pub support: SupportStatus,
    pub identity_tokens: Vec<String>,
    pub duplicate_ordinal: u64,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceField {
        id: "id",
        name: "name",
        ty: "ty",
        bit_width: "bit_width",
        range: "range",
        provenance: "provenance",
        attributes: "attributes",
        support: "support",
        identity_tokens: "identity_tokens",
        duplicate_ordinal: "duplicate_ordinal",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BitWidth {
    Known {
        bits: u64,
    },
    Expression {
        normalized_expression: String,
    },
    Invalid {
        spelling: String,
        diagnostic: DiagnosticCode,
    },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    BitWidth {
        Known: "known" { bits: "bits" },
        Expression: "expression" { normalized_expression: "normalized_expression" },
        Invalid: "invalid" { spelling: "spelling", diagnostic: "diagnostic" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceEnum {
    pub explicit_underlying_type: Option<CType>,
    pub variants: Vec<SourceEnumVariant>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceEnum {
        explicit_underlying_type: "explicit_underlying_type",
        variants: "variants",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceEnumVariant {
    pub id: ChildId,
    pub name: SourceName,
    pub value: EnumValue,
    pub range: SourceRange,
    pub provenance: SourceProvenance,
    pub attributes: Vec<SourceAttribute>,
    pub support: SupportStatus,
    pub identity_tokens: Vec<String>,
    pub duplicate_ordinal: u64,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceEnumVariant {
        id: "id",
        name: "name",
        value: "value",
        range: "range",
        provenance: "provenance",
        attributes: "attributes",
        support: "support",
        identity_tokens: "identity_tokens",
        duplicate_ordinal: "duplicate_ordinal",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnumValue {
    Evaluated { value: ExactInteger },
    Unevaluated { normalized_expression: String },
}
crate::json_enum! {
    #[tag = "state"] #[deny_unknown_fields]
    EnumValue {
        Evaluated: "evaluated" { value: "value" },
        Unevaluated: "unevaluated" { normalized_expression: "normalized_expression" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceTypeAlias {
    pub target: CType,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceTypeAlias {
        target: "target",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceVariable {
    pub link_name: String,
    pub ty: CType,
    pub thread_local: bool,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceVariable {
        link_name: "link_name",
        ty: "ty",
        thread_local: "thread_local",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceUnsupported {
    pub category: UnsupportedDeclarationCategory,
    pub spelling: String,
    pub diagnostic: DiagnosticCode,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceUnsupported {
        category: "category",
        spelling: "spelling",
        diagnostic: "diagnostic",
    }
}

/// Closed classification for declarations that cannot be represented as a
/// typed source declaration. Exact source spelling remains available on
/// [`SourceUnsupported`] for diagnostics, never as a dispatch key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedDeclarationCategory {
    StaticAssertion,
    InlineAssembly,
    CompilerBuiltin,
    UnsupportedExtension,
    InvalidDeclaration,
}
crate::json_enum! {
    UnsupportedDeclarationCategory {
        StaticAssertion: "static_assertion",
        InlineAssembly: "inline_assembly",
        CompilerBuiltin: "compiler_builtin",
        UnsupportedExtension: "unsupported_extension",
        InvalidDeclaration: "invalid_declaration",
    }
}
