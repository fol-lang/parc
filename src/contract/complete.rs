//! Proof wrapper for a complete, supported declaration closure.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use super::{
    ArrayBound, AttributeDisposition, CType, CTypeKind, CallingConvention, Completeness,
    CompletenessReason, DeclarationId, DiagnosticCompletenessImpact, DiagnosticStage, Selection,
    SourceDeclaration, SourceDeclarationKind, SourcePackage, SupportStatus,
};

/// A package plus the exact selected transitive declaration closure for which
/// source completeness and support were proved.
///
/// Fields are private and this type has no serde implementation. It can only
/// be obtained through [`SourcePackage::into_complete`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompleteSourcePackage {
    package: SourcePackage,
    selection: Selection,
    declaration_closure: Vec<DeclarationClosureEntry>,
}

/// The level of source definition proved necessary for one selected closure
/// member. Downstream ABI stages use this to avoid demanding measured layout
/// for records reached only through pointers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClosureRequirement {
    Opaque,
    Definition,
}

/// One immutable, DeclarationId-ordered member of a complete source closure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclarationClosureEntry {
    declaration: DeclarationId,
    requirement: ClosureRequirement,
}

impl DeclarationClosureEntry {
    pub const fn declaration(&self) -> DeclarationId {
        self.declaration
    }

    pub const fn requirement(&self) -> ClosureRequirement {
        self.requirement
    }
}

impl CompleteSourcePackage {
    pub fn package(&self) -> &SourcePackage {
        &self.package
    }

    /// Semantic alias used by downstream typed stages.
    pub fn source(&self) -> &SourcePackage {
        &self.package
    }

    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    pub fn declaration_closure(&self) -> &[DeclarationClosureEntry] {
        &self.declaration_closure
    }

    pub fn into_package(self) -> SourcePackage {
        self.package
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletionBlocker {
    PackageIncomplete {
        reasons: Vec<CompletenessReason>,
    },
    MissingDeclaration {
        id: DeclarationId,
    },
    Unsupported {
        id: DeclarationId,
        path: String,
        reason: String,
    },
    IncompleteRecord {
        id: DeclarationId,
    },
    OpaqueRootIsNotRecord {
        id: DeclarationId,
    },
}

impl fmt::Display for CompletionBlocker {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PackageIncomplete { .. } => {
                formatter.write_str("source package is partial or rejected")
            }
            Self::MissingDeclaration { id } => {
                write!(
                    formatter,
                    "selected or transitive declaration {id} is missing"
                )
            }
            Self::Unsupported { id, path, reason } => {
                write!(
                    formatter,
                    "declaration {id} is not fully supported at {path}: {reason}"
                )
            }
            Self::IncompleteRecord { id } => write!(
                formatter,
                "record declaration {id} is incomplete but a complete definition is required"
            ),
            Self::OpaqueRootIsNotRecord { id } => {
                write!(
                    formatter,
                    "opaque selection root {id} is not a record declaration"
                )
            }
        }
    }
}

impl std::error::Error for CompletionBlocker {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompleteSource {
    blockers: Vec<CompletionBlocker>,
}

impl fmt::Display for IncompleteSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "selected source closure has {count} blocker(s)",
            count = self.blockers.len()
        )
    }
}

impl std::error::Error for IncompleteSource {}

impl IncompleteSource {
    pub fn blockers(&self) -> &[CompletionBlocker] {
        &self.blockers
    }

    pub fn into_blockers(self) -> Vec<CompletionBlocker> {
        self.blockers
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Need {
    OpaqueSufficient,
    Definition,
}

impl SourcePackage {
    /// Consumes a checked package and proves completeness for the selected
    /// roots and every declaration reached from their types.
    pub fn into_complete(
        self,
        selected: &Selection,
    ) -> Result<CompleteSourcePackage, IncompleteSource> {
        let mut blockers = Vec::new();
        match self.completeness() {
            Completeness::Complete => {}
            // A rejected package is not a package. `ForcesRejected` is reserved
            // for failures of the scan itself -- the external preprocessor
            // timing out, its output exceeding the cap -- after which nothing
            // that was read can be trusted, whatever was selected.
            Completeness::Rejected { reasons } => {
                blockers.push(CompletionBlocker::PackageIncomplete {
                    reasons: reasons.clone(),
                });
            }
            // A *partial* package is judged by how far its reasons reach, and
            // only the ones that reach the whole package block it.
            //
            // A diagnostic that names a declaration scopes to that declaration.
            // The closure walk below is the authority for those, and a stricter
            // one than this check was: a selected declaration that is
            // unsupported is refused by `reject_status`, one destroyed before
            // it entered `declarations` returns as `MissingDeclaration`, and a
            // caller naming a symbol that did not survive gets no root at all.
            //
            // Parser recovery names none, but only because the declaration it
            // destroyed was never built to be named; its reach is still that
            // one declaration, and `MissingDeclaration` is the exact check for
            // it. Every real C header has a construct this parser cannot read
            // -- `sqlite3.h` declares three `va_list` routines -- and refusing
            // the package refuses a header over declarations the caller never
            // asked for.
            //
            // A macro names none either, and carries its own `support` instead.
            // Where a macro already records the same code, that macro is the
            // subject and the package is not: `luaconf.h` pastes a float suffix
            // and glibc's `stdint.h` builds `INT64_C` that way, and a caller
            // wanting a routine never asked for either.
            //
            // What is left names no subject because it has none to name.
            // Preprocessing without exact include and macro provenance
            // (`PARC-P0001`) does not impugn one declaration; it impugns the
            // source text all of them were read from, and that text is what
            // this package's fingerprint binds downstream evidence to.
            Completeness::Partial { .. } => {
                let attributed: BTreeSet<_> = self
                    .macros()
                    .iter()
                    .filter_map(|macro_item| match &macro_item.support {
                        SupportStatus::Supported => None,
                        SupportStatus::Partial { code, .. }
                        | SupportStatus::Unsupported { code, .. } => Some(code.clone()),
                    })
                    .collect();
                let package_scoped: Vec<_> = self
                    .diagnostics()
                    .iter()
                    .filter(|diagnostic| {
                        diagnostic.completeness_impact
                            != DiagnosticCompletenessImpact::Informational
                            && diagnostic.declaration.is_none()
                            && diagnostic.stage != DiagnosticStage::Recovery
                            && !attributed.contains(&diagnostic.code)
                    })
                    .map(|diagnostic| CompletenessReason {
                        code: diagnostic.code.clone(),
                        message: diagnostic.message.clone(),
                        range: diagnostic.range,
                    })
                    .collect();
                if !package_scoped.is_empty() {
                    blockers.push(CompletionBlocker::PackageIncomplete {
                        reasons: package_scoped,
                    });
                }
            }
        }

        let roots: Vec<_> = match selected {
            Selection::AllSupported => self
                .declarations()
                .iter()
                .filter(|declaration| declaration.support.is_supported())
                .map(|declaration| {
                    let need = match &declaration.kind {
                        SourceDeclarationKind::Record(record)
                            if record.completeness == super::RecordCompleteness::Incomplete =>
                        {
                            Need::OpaqueSufficient
                        }
                        _ => Need::Definition,
                    };
                    (declaration.id, need)
                })
                .collect(),
            Selection::Only(ids) => ids
                .iter()
                .copied()
                .map(|id| (id, Need::Definition))
                .collect(),
            Selection::OpaqueOnly(ids) => ids
                .iter()
                .copied()
                .map(|id| (id, Need::OpaqueSufficient))
                .collect(),
        };

        let mut required = BTreeMap::<DeclarationId, Need>::new();
        let mut queue = VecDeque::new();
        for (id, need) in roots {
            enqueue(&mut required, &mut queue, id, need);
        }

        while let Some((id, need)) = queue.pop_front() {
            // An earlier opaque visit may have been upgraded while queued.
            let current_need = required.get(&id).copied().unwrap_or(need);
            if current_need != need && need == Need::OpaqueSufficient {
                continue;
            }
            let Some(declaration) = self.declaration(id) else {
                blockers.push(CompletionBlocker::MissingDeclaration { id });
                continue;
            };
            if matches!(selected, Selection::OpaqueOnly(_))
                && need == Need::OpaqueSufficient
                && !matches!(declaration.kind, SourceDeclarationKind::Record(_))
            {
                blockers.push(CompletionBlocker::OpaqueRootIsNotRecord { id });
                continue;
            }
            validate_declaration_closure(
                declaration,
                current_need,
                &mut required,
                &mut queue,
                &mut blockers,
            );
        }

        blockers.sort_by_key(|left| left.to_string());
        blockers.dedup();
        if !blockers.is_empty() {
            return Err(IncompleteSource { blockers });
        }

        Ok(CompleteSourcePackage {
            package: self,
            selection: selected.clone(),
            declaration_closure: required
                .into_iter()
                .map(|(declaration, need)| DeclarationClosureEntry {
                    declaration,
                    requirement: match need {
                        Need::OpaqueSufficient => ClosureRequirement::Opaque,
                        Need::Definition => ClosureRequirement::Definition,
                    },
                })
                .collect(),
        })
    }
}

fn validate_declaration_closure(
    declaration: &SourceDeclaration,
    need: Need,
    required: &mut BTreeMap<DeclarationId, Need>,
    queue: &mut VecDeque<(DeclarationId, Need)>,
    blockers: &mut Vec<CompletionBlocker>,
) {
    let id = declaration.id;
    reject_status(id, "support", &declaration.support, blockers);
    for (index, occurrence) in declaration.occurrences.iter().enumerate() {
        reject_attributes(
            id,
            &format!("occurrences[{index}].attributes"),
            &occurrence.attributes,
            blockers,
        );
    }

    match &declaration.kind {
        SourceDeclarationKind::Function(function) => {
            if let CallingConvention::Unsupported { spelling } = &function.calling_convention {
                reject(id, "kind.function.calling_convention", spelling, blockers);
            }
            visit_type(
                id,
                "kind.function.return_type",
                &function.return_type,
                false,
                required,
                queue,
                blockers,
            );
            for (index, parameter) in function.parameters.iter().enumerate() {
                let path = format!("kind.function.parameters[{index}]");
                reject_status(id, &format!("{path}.support"), &parameter.support, blockers);
                reject_attributes(
                    id,
                    &format!("{path}.attributes"),
                    &parameter.attributes,
                    blockers,
                );
                visit_type(
                    id,
                    &format!("{path}.ty"),
                    &parameter.ty,
                    false,
                    required,
                    queue,
                    blockers,
                );
            }
        }
        SourceDeclarationKind::Record(record) => {
            if need == Need::Definition
                && record.completeness == super::RecordCompleteness::Incomplete
            {
                blockers.push(CompletionBlocker::IncompleteRecord { id });
            }
            if need == Need::Definition {
                for (index, field) in record.fields.iter().enumerate() {
                    let path = format!("kind.record.fields[{index}]");
                    reject_status(id, &format!("{path}.support"), &field.support, blockers);
                    reject_attributes(
                        id,
                        &format!("{path}.attributes"),
                        &field.attributes,
                        blockers,
                    );
                    visit_type(
                        id,
                        &format!("{path}.ty"),
                        &field.ty,
                        false,
                        required,
                        queue,
                        blockers,
                    );
                }
            }
        }
        SourceDeclarationKind::Enum(enumeration) => {
            if let Some(underlying) = &enumeration.explicit_underlying_type {
                visit_type(
                    id,
                    "kind.enum.explicit_underlying_type",
                    underlying,
                    false,
                    required,
                    queue,
                    blockers,
                );
            }
            for (index, variant) in enumeration.variants.iter().enumerate() {
                let path = format!("kind.enum.variants[{index}]");
                reject_status(id, &format!("{path}.support"), &variant.support, blockers);
                reject_attributes(
                    id,
                    &format!("{path}.attributes"),
                    &variant.attributes,
                    blockers,
                );
            }
        }
        SourceDeclarationKind::TypeAlias(alias) => visit_type(
            id,
            "kind.type_alias.target",
            &alias.target,
            need == Need::OpaqueSufficient,
            required,
            queue,
            blockers,
        ),
        SourceDeclarationKind::Variable(variable) => visit_type(
            id,
            "kind.variable.ty",
            &variable.ty,
            false,
            required,
            queue,
            blockers,
        ),
        SourceDeclarationKind::Unsupported(unsupported) => {
            reject(id, "kind.unsupported", &unsupported.spelling, blockers)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_type(
    owner: DeclarationId,
    path: &str,
    ty: &CType,
    behind_pointer: bool,
    required: &mut BTreeMap<DeclarationId, Need>,
    queue: &mut VecDeque<(DeclarationId, Need)>,
    blockers: &mut Vec<CompletionBlocker>,
) {
    reject_status(owner, &format!("{path}.support"), &ty.support, blockers);
    match &ty.kind {
        CTypeKind::Pointer(pointee) => visit_type(
            owner,
            &format!("{path}.pointee"),
            pointee,
            true,
            required,
            queue,
            blockers,
        ),
        CTypeKind::Array { element, bound, .. } => {
            if let ArrayBound::Invalid { spelling, .. } = bound {
                reject(owner, format!("{path}.bound"), spelling, blockers);
            }
            visit_type(
                owner,
                &format!("{path}.element"),
                element,
                behind_pointer,
                required,
                queue,
                blockers,
            );
        }
        CTypeKind::Function(function) => {
            if let CallingConvention::Unsupported { spelling } = &function.calling_convention {
                reject(
                    owner,
                    format!("{path}.calling_convention"),
                    spelling,
                    blockers,
                );
            }
            visit_type(
                owner,
                &format!("{path}.return_type"),
                &function.return_type,
                false,
                required,
                queue,
                blockers,
            );
            for (index, parameter) in function.parameters.iter().enumerate() {
                visit_type(
                    owner,
                    &format!("{path}.parameters[{index}]"),
                    &parameter.ty,
                    false,
                    required,
                    queue,
                    blockers,
                );
            }
        }
        CTypeKind::AliasRef(id) => enqueue(
            required,
            queue,
            *id,
            if behind_pointer {
                Need::OpaqueSufficient
            } else {
                Need::Definition
            },
        ),
        CTypeKind::EnumRef(id) => enqueue(required, queue, *id, Need::Definition),
        CTypeKind::RecordRef(id) => enqueue(
            required,
            queue,
            *id,
            if behind_pointer {
                Need::OpaqueSufficient
            } else {
                Need::Definition
            },
        ),
        CTypeKind::Unsupported { spelling, .. } => reject(owner, path, spelling, blockers),
        CTypeKind::Void
        | CTypeKind::Bool
        | CTypeKind::Integer(_)
        | CTypeKind::Floating(_)
        | CTypeKind::Complex(_) => {}
    }
}

fn enqueue(
    required: &mut BTreeMap<DeclarationId, Need>,
    queue: &mut VecDeque<(DeclarationId, Need)>,
    id: DeclarationId,
    need: Need,
) {
    match required.get_mut(&id) {
        None => {
            required.insert(id, need);
            queue.push_back((id, need));
        }
        Some(existing) if *existing < need => {
            *existing = need;
            queue.push_back((id, need));
        }
        Some(_) => {}
    }
}

fn reject_status(
    owner: DeclarationId,
    path: &str,
    status: &SupportStatus,
    blockers: &mut Vec<CompletionBlocker>,
) {
    match status {
        SupportStatus::Supported => {}
        SupportStatus::Partial { reason, .. } | SupportStatus::Unsupported { reason, .. } => {
            reject(owner, path, reason, blockers);
        }
    }
}

fn reject_attributes(
    owner: DeclarationId,
    path: &str,
    attributes: &[super::SourceAttribute],
    blockers: &mut Vec<CompletionBlocker>,
) {
    for (index, attribute) in attributes.iter().enumerate() {
        if attribute.disposition == AttributeDisposition::UnsupportedAbiRelevant {
            reject(
                owner,
                format!("{path}[{index}]"),
                &attribute.spelling,
                blockers,
            );
        }
    }
}

fn reject(
    id: DeclarationId,
    path: impl Into<String>,
    reason: impl Into<String>,
    blockers: &mut Vec<CompletionBlocker>,
) {
    blockers.push(CompletionBlocker::Unsupported {
        id,
        path: path.into(),
        reason: reason.into(),
    });
}
