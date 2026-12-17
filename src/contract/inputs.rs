use super::{ContentFingerprint, FileId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveSourceInputs {
    /// Canonical, strictly FileId-ordered set of translation-unit entries.
    pub entry_files: Vec<FileId>,
    /// Ordered search sequence; repetition is semantic and preserved.
    pub include_search: Vec<IncludeSearchEntry>,
    /// Ordered command-line event stream; repetition is semantic and preserved.
    pub define_events: Vec<DefineEvent>,
    /// Ordered forced-include sequence; repetition is semantic and preserved.
    pub forced_includes: Vec<FileId>,
    pub preprocessor: PreprocessorIdentity,
    pub environment: EnvironmentInputs,
    pub path_mapping_fingerprint: ContentFingerprint,
}
crate::json_struct! {
    #[deny_unknown_fields]
    EffectiveSourceInputs {
        entry_files: "entry_files",
        include_search: "include_search",
        define_events: "define_events",
        forced_includes: "forced_includes",
        preprocessor: "preprocessor",
        environment: "environment",
        path_mapping_fingerprint: "path_mapping_fingerprint",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncludeSearchEntry {
    pub logical_path: String,
    pub kind: IncludeSearchKind,
    pub content: Option<ContentFingerprint>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    IncludeSearchEntry {
        logical_path: "logical_path",
        kind: "kind",
        content: "content",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncludeSearchKind {
    Quote,
    User,
    System,
    Framework,
}
crate::json_enum! {
    IncludeSearchKind {
        Quote: "quote",
        User: "user",
        System: "system",
        Framework: "framework",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefineEvent {
    Define { name: String, value: Option<String> },
    Undefine { name: String },
}
crate::json_enum! {
    #[tag = "action"] #[deny_unknown_fields]
    DefineEvent {
        Define: "define" { name: "name", value: "value" },
        Undefine: "undefine" { name: "name" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreprocessorIdentity {
    Builtin {
        implementation_version: String,
    },
    External {
        executable: String,
        executable_fingerprint: ContentFingerprint,
        /// Ordered argv suffix; repetition is semantic and preserved.
        arguments: Vec<String>,
    },
}
crate::json_enum! {
    #[tag = "kind"] #[deny_unknown_fields]
    PreprocessorIdentity {
        Builtin: "builtin" { implementation_version: "implementation_version" },
        External: "external" {
            executable: "executable",
            executable_fingerprint: "executable_fingerprint",
            arguments: "arguments",
        },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvironmentInputs {
    Hermetic,
    /// Canonical, strictly name-ordered captured environment set.
    Captured {
        variables: Vec<CapturedEnvironment>,
    },
}
crate::json_enum! {
    #[tag = "policy"] #[deny_unknown_fields]
    EnvironmentInputs {
        Hermetic: "hermetic",
        Captured: "captured" { variables: "variables" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedEnvironment {
    pub name: String,
    pub value_fingerprint: ContentFingerprint,
}
crate::json_struct! {
    #[deny_unknown_fields]
    CapturedEnvironment {
        name: "name",
        value_fingerprint: "value_fingerprint",
    }
}
