use super::{ContentFingerprint, FileId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFileRole {
    Entry,
    UserInclude,
    SystemInclude,
    Builtin,
    Generated,
}
crate::json_enum! {
    SourceFileRole {
        Entry: "entry",
        UserInclude: "user_include",
        SystemInclude: "system_include",
        Builtin: "builtin",
        Generated: "generated",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
    pub id: FileId,
    pub logical_path: String,
    pub role: SourceFileRole,
    pub content: ContentFingerprint,
    pub byte_len: u64,
    pub line_starts: Vec<u64>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceFile {
        id: "id",
        logical_path: "logical_path",
        role: "role",
        content: "content",
        byte_len: "byte_len",
        line_starts: "line_starts",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SourceRange {
    pub file: FileId,
    pub start: u64,
    pub end: u64,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SourceRange {
        file: "file",
        start: "start",
        end: "end",
    }
}
