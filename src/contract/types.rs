use super::{DeclarationId, DiagnosticCode, SourceRange, SupportStatus};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CType {
    pub qualifiers: TypeQualifiers,
    pub nullability: Nullability,
    pub kind: CTypeKind,
    pub support: SupportStatus,
}
crate::json_struct! {
    #[deny_unknown_fields]
    CType {
        qualifiers: "qualifiers",
        nullability: "nullability",
        kind: "kind",
        support: "support",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeQualifiers {
    pub is_const: bool,
    pub is_volatile: bool,
    pub is_restrict: bool,
    pub is_atomic: bool,
}
crate::json_struct! {
    #[deny_unknown_fields]
    TypeQualifiers {
        is_const: "is_const",
        is_volatile: "is_volatile",
        is_restrict: "is_restrict",
        is_atomic: "is_atomic",
    }
}

impl TypeQualifiers {
    pub const NONE: Self = Self {
        is_const: false,
        is_volatile: false,
        is_restrict: false,
        is_atomic: false,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nullability {
    Unspecified,
    Nonnull,
    Nullable,
    NullUnspecified,
}
crate::json_enum! {
    Nullability {
        Unspecified: "unspecified",
        Nonnull: "nonnull",
        Nullable: "nullable",
        NullUnspecified: "null_unspecified",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CTypeKind {
    Void,
    Bool,
    Integer(CIntegerType),
    Floating(CFloatingType),
    Complex(CFloatingType),
    Pointer(Box<CType>),
    Array {
        element: Box<CType>,
        bound: ArrayBound,
        /// Qualifiers written inside a function-parameter array declarator,
        /// which qualify the pointer produced by C parameter adjustment.
        parameter_qualifiers: TypeQualifiers,
    },
    Function(CFunctionType),
    AliasRef(DeclarationId),
    RecordRef(DeclarationId),
    EnumRef(DeclarationId),
    Unsupported {
        category: UnsupportedTypeCategory,
        spelling: String,
    },
}
crate::json_enum! {
    #[tag = "kind"] #[content = "value"] #[deny_unknown_fields]
    CTypeKind {
        Void: "void",
        Bool: "bool",
        Integer: "integer" (_),
        Floating: "floating" (_),
        Complex: "complex" (_),
        Pointer: "pointer" (_),
        Array: "array" {
            element: "element",
            bound: "bound",
            parameter_qualifiers: "parameter_qualifiers",
        },
        Function: "function" (_),
        AliasRef: "alias_ref" (_),
        RecordRef: "record_ref" (_),
        EnumRef: "enum_ref" (_),
        Unsupported: "unsupported" { category: "category", spelling: "spelling" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CIntegerType {
    Char {
        signedness: CharTypeSignedness,
    },
    Short {
        signedness: Signedness,
    },
    Int {
        signedness: Signedness,
    },
    Long {
        signedness: Signedness,
    },
    LongLong {
        signedness: Signedness,
    },
    Int128 {
        signedness: Signedness,
    },
    BitInt {
        signedness: Signedness,
        width: BitIntWidth,
    },
}
crate::json_enum! {
    #[tag = "rank"] #[deny_unknown_fields]
    CIntegerType {
        Char: "char" { signedness: "signedness" },
        Short: "short" { signedness: "signedness" },
        Int: "int" { signedness: "signedness" },
        Long: "long" { signedness: "signedness" },
        LongLong: "long_long" { signedness: "signedness" },
        Int128: "int128" { signedness: "signedness" },
        BitInt: "bit_int" { signedness: "signedness", width: "width" },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharTypeSignedness {
    Plain,
    Signed,
    Unsigned,
}
crate::json_enum! {
    CharTypeSignedness {
        Plain: "plain",
        Signed: "signed",
        Unsigned: "unsigned",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signedness {
    Signed,
    Unsigned,
}
crate::json_enum! {
    Signedness {
        Signed: "signed",
        Unsigned: "unsigned",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BitIntWidth {
    Known { bits: u64 },
    Expression { normalized_expression: String },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    BitIntWidth {
        Known: "known" { bits: "bits" },
        Expression: "expression" { normalized_expression: "normalized_expression" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CFloatingType {
    Float,
    Double,
    LongDouble,
    Float128,
    Ts18661 { format: Ts18661Format, width: u16 },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    CFloatingType {
        Float: "float",
        Double: "double",
        LongDouble: "long_double",
        Float128: "float128",
        Ts18661: "ts18661" { format: "format", width: "width" },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ts18661Format {
    BinaryInterchange,
    BinaryExtended,
    DecimalInterchange,
    DecimalExtended,
}
crate::json_enum! {
    Ts18661Format {
        BinaryInterchange: "binary_interchange",
        BinaryExtended: "binary_extended",
        DecimalInterchange: "decimal_interchange",
        DecimalExtended: "decimal_extended",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrayBound {
    Fixed {
        elements: u64,
    },
    Incomplete,
    Flexible,
    Variable {
        normalized_expression: String,
    },
    StaticMinimum {
        minimum: ArrayMinimumBound,
    },
    Invalid {
        spelling: String,
        diagnostic: DiagnosticCode,
    },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    ArrayBound {
        Fixed: "fixed" { elements: "elements" },
        Incomplete: "incomplete",
        Flexible: "flexible",
        Variable: "variable" { normalized_expression: "normalized_expression" },
        StaticMinimum: "static_minimum" { minimum: "minimum" },
        Invalid: "invalid" { spelling: "spelling", diagnostic: "diagnostic" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrayMinimumBound {
    Fixed { elements: u64 },
    Variable { normalized_expression: String },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    ArrayMinimumBound {
        Fixed: "fixed" { elements: "elements" },
        Variable: "variable" { normalized_expression: "normalized_expression" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CFunctionType {
    pub return_type: Box<CType>,
    pub parameters: Vec<CFunctionParameter>,
    pub prototype: FunctionPrototype,
    pub calling_convention: CallingConvention,
}
crate::json_struct! {
    #[deny_unknown_fields]
    CFunctionType {
        return_type: "return_type",
        parameters: "parameters",
        prototype: "prototype",
        calling_convention: "calling_convention",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CFunctionParameter {
    pub name: Option<String>,
    pub ty: CType,
}
crate::json_struct! {
    #[deny_unknown_fields]
    CFunctionParameter {
        name: "name",
        ty: "ty",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionPrototype {
    Prototyped { variadic: bool },
    UnspecifiedParameters,
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    FunctionPrototype {
        Prototyped: "prototyped" { variadic: "variadic" },
        UnspecifiedParameters: "unspecified_parameters",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallingConvention {
    C,
    Cdecl,
    Stdcall,
    Fastcall,
    Vectorcall,
    Thiscall,
    SysV64,
    Win64,
    Aapcs,
    Unsupported { spelling: String },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    CallingConvention {
        C: "c",
        Cdecl: "cdecl",
        Stdcall: "stdcall",
        Fastcall: "fastcall",
        Vectorcall: "vectorcall",
        Thiscall: "thiscall",
        SysV64: "sys_v64",
        Win64: "win64",
        Aapcs: "aapcs",
        Unsupported: "unsupported" { spelling: "spelling" },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedTypeCategory {
    Typeof,
    Vector,
    BlockPointer,
    ComplexRepresentation,
    CompilerBuiltin,
    InvalidSpecifierCombination,
    Other,
}
crate::json_enum! {
    UnsupportedTypeCategory {
        Typeof: "typeof",
        Vector: "vector",
        BlockPointer: "block_pointer",
        ComplexRepresentation: "complex_representation",
        CompilerBuiltin: "compiler_builtin",
        InvalidSpecifierCombination: "invalid_specifier_combination",
        Other: "other",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceAttribute {
    pub namespace: Option<String>,
    pub name: String,
    pub arguments: Vec<String>,
    pub spelling: String,
    pub range: SourceRange,
    pub disposition: AttributeDisposition,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceAttribute {
        namespace: "namespace",
        name: "name",
        arguments: "arguments",
        spelling: "spelling",
        range: "range",
        disposition: "disposition",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttributeDisposition {
    Modeled,
    Preserved,
    UnsupportedAbiRelevant,
}
crate::json_enum! {
    AttributeDisposition {
        Modeled: "modeled",
        Preserved: "preserved",
        UnsupportedAbiRelevant: "unsupported_abi_relevant",
    }
}
