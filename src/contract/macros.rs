use super::{
    ExactInteger, FileId, MacroId, OccurrenceId, SourceProvenance, SourceRange, SupportStatus,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceMacro {
    pub id: MacroId,
    pub identity_file: FileId,
    pub name: String,
    pub form: MacroForm,
    pub category: MacroCategory,
    pub body: String,
    pub normalized_tokens: Vec<String>,
    pub value: Option<MacroValue>,
    pub occurrences: Vec<MacroOccurrence>,
    pub support: SupportStatus,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceMacro {
        id: "id",
        identity_file: "identity_file",
        name: "name",
        form: "form",
        category: "category",
        body: "body",
        normalized_tokens: "normalized_tokens",
        value: "value",
        occurrences: "occurrences",
        support: "support",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacroForm {
    ObjectLike,
    FunctionLike,
}
crate::json_enum! {
    MacroForm {
        ObjectLike: "object_like",
        FunctionLike: "function_like",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacroCategory {
    BindableConstant,
    ConfigurationFlag,
    AbiAffecting,
    Unsupported,
}
crate::json_enum! {
    MacroCategory {
        BindableConstant: "bindable_constant",
        ConfigurationFlag: "configuration_flag",
        AbiAffecting: "abi_affecting",
        Unsupported: "unsupported",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MacroValue {
    Integer { value: ExactInteger },
    String { value: String },
    Tokens { tokens: Vec<String> },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    MacroValue {
        Integer: "integer" { value: "value" },
        String: "string" { value: "value" },
        Tokens: "tokens" { tokens: "tokens" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroOccurrence {
    pub id: OccurrenceId,
    pub range: SourceRange,
    pub normalized_tokens: Vec<String>,
    pub duplicate_ordinal: u64,
    pub provenance: SourceProvenance,
}
crate::json_struct! {
    #[deny_unknown_fields]
    MacroOccurrence {
        id: "id",
        range: "range",
        normalized_tokens: "normalized_tokens",
        duplicate_ordinal: "duplicate_ordinal",
        provenance: "provenance",
    }
}
