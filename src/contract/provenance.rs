use super::SourceRange;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceProvenance {
    pub origin: SourceOrigin,
    pub include_chain: Vec<IncludeSite>,
    pub macro_expansions: Vec<MacroExpansion>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceProvenance {
        origin: "origin",
        include_chain: "include_chain",
        macro_expansions: "macro_expansions",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceOrigin {
    Entry,
    UserInclude,
    SystemInclude,
    Builtin,
    Generated,
}
crate::json_enum! {
    SourceOrigin {
        Entry: "entry",
        UserInclude: "user_include",
        SystemInclude: "system_include",
        Builtin: "builtin",
        Generated: "generated",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncludeSite {
    pub directive: SourceRange,
    pub included: super::FileId,
}
crate::json_struct! {
    #[deny_unknown_fields]
    IncludeSite {
        directive: "directive",
        included: "included",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroExpansion {
    pub macro_name: String,
    pub invocation: SourceRange,
    pub definition: Option<SourceRange>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    MacroExpansion {
        macro_name: "macro_name",
        invocation: "invocation",
        definition: "definition",
    }
}
