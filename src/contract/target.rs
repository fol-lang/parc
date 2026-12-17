//! Checked compiler, target, and C data-model identity.
//!
//! A [`TargetSpec`] is deliberately not deserializable or directly
//! constructible. Callers build [`TargetSpecParts`] from explicit toolchain
//! evidence and pass it to [`TargetSpec::try_new`]. This keeps downstream
//! stages from accidentally treating a guessed host configuration as an ABI
//! identity.

use std::fmt;

use super::fingerprint::{ContentFingerprint, TargetFingerprint};
use super::types::Signedness;

const TARGET_CANONICAL_FORMAT: &str = "follang.parc.target-canonical.v1";

/// A fully checked target identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpec {
    triple: String,
    architecture: Architecture,
    vendor: Vendor,
    operating_system: OperatingSystem,
    environment: Environment,
    object_format: ObjectFormat,
    endian: Endian,
    pointer_width: u16,
    c_data_model: CDataModel,
    language_standard: LanguageStandard,
    extension_profile: ExtensionProfile,
    compiler: CompilerIdentity,
    sysroot: Option<SysrootIdentity>,
    abi_flags: Vec<NormalizedCompilerArg>,
    fingerprint: TargetFingerprint,
}

/// Explicit, unfingerprinted input to [`TargetSpec::try_new`].
///
/// The public fields make configuration assembly straightforward without
/// making the resulting checked [`TargetSpec`] mutable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpecParts {
    pub triple: String,
    pub architecture: Architecture,
    pub vendor: Vendor,
    pub operating_system: OperatingSystem,
    pub environment: Environment,
    pub object_format: ObjectFormat,
    pub endian: Endian,
    pub pointer_width: u16,
    pub c_data_model: CDataModel,
    pub language_standard: LanguageStandard,
    pub extension_profile: ExtensionProfile,
    pub compiler: CompilerIdentity,
    pub sysroot: Option<SysrootIdentity>,
    /// ABI-affecting arguments in command-line order. Repetition is semantic
    /// and is therefore preserved.
    pub abi_flags: Vec<NormalizedCompilerArg>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    TargetSpecParts {
        triple: "triple",
        architecture: "architecture",
        vendor: "vendor",
        operating_system: "operating_system",
        environment: "environment",
        object_format: "object_format",
        endian: "endian",
        pointer_width: "pointer_width",
        c_data_model: "c_data_model",
        language_standard: "language_standard",
        extension_profile: "extension_profile",
        compiler: "compiler",
        sysroot: "sysroot",
        abi_flags: "abi_flags",
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CortexM4FloatMode {
    Soft,
    SoftFp,
}

impl TargetSpec {
    /// Validates explicit target facts, derives the target fingerprint, and
    /// returns an immutable target identity.
    pub fn try_new(parts: TargetSpecParts) -> Result<Self, TargetValidationError> {
        parts.validate()?;
        let fingerprint = TargetFingerprint::derive(&canonical_parts_bytes(&parts));
        Ok(Self::from_parts_unchecked(parts, fingerprint))
    }

    /// Reconstructs a target from a checked wire fingerprint.
    ///
    /// This is crate-private because public callers must not supply their own
    /// cached fingerprint. The codec uses it after parsing the schema-v2 DTO.
    pub(crate) fn try_from_parts_with_fingerprint(
        parts: TargetSpecParts,
        fingerprint: TargetFingerprint,
    ) -> Result<Self, TargetValidationError> {
        let mut violations = collect_violations(&parts);
        let expected = TargetFingerprint::derive(&canonical_parts_bytes(&parts));
        if fingerprint != expected {
            violations.push(TargetViolation::TargetFingerprintMismatch {
                stored: fingerprint.to_string(),
                recomputed: expected.to_string(),
            });
        }
        if !violations.is_empty() {
            return Err(TargetValidationError::new(violations));
        }
        Ok(Self::from_parts_unchecked(parts, fingerprint))
    }

    fn from_parts_unchecked(parts: TargetSpecParts, fingerprint: TargetFingerprint) -> Self {
        Self {
            triple: parts.triple,
            architecture: parts.architecture,
            vendor: parts.vendor,
            operating_system: parts.operating_system,
            environment: parts.environment,
            object_format: parts.object_format,
            endian: parts.endian,
            pointer_width: parts.pointer_width,
            c_data_model: parts.c_data_model,
            language_standard: parts.language_standard,
            extension_profile: parts.extension_profile,
            compiler: parts.compiler,
            sysroot: parts.sysroot,
            abi_flags: parts.abi_flags,
            fingerprint,
        }
    }

    /// Re-runs every target invariant, including the cached fingerprint.
    pub fn validate(&self) -> Result<(), TargetValidationError> {
        let parts = self.parts();
        let mut violations = collect_violations(&parts);
        let expected = TargetFingerprint::derive(&canonical_parts_bytes(&parts));
        if self.fingerprint != expected {
            violations.push(TargetViolation::TargetFingerprintMismatch {
                stored: self.fingerprint.to_string(),
                recomputed: expected.to_string(),
            });
        }
        if violations.is_empty() {
            Ok(())
        } else {
            Err(TargetValidationError::new(violations))
        }
    }

    pub fn triple(&self) -> &str {
        &self.triple
    }

    pub fn architecture(&self) -> Architecture {
        self.architecture
    }

    pub fn vendor(&self) -> &Vendor {
        &self.vendor
    }

    pub fn operating_system(&self) -> OperatingSystem {
        self.operating_system
    }

    pub fn environment(&self) -> Environment {
        self.environment
    }

    pub fn object_format(&self) -> ObjectFormat {
        self.object_format
    }

    pub fn endian(&self) -> Endian {
        self.endian
    }

    pub fn pointer_width(&self) -> u16 {
        self.pointer_width
    }

    pub fn c_data_model(&self) -> &CDataModel {
        &self.c_data_model
    }

    pub fn language_standard(&self) -> LanguageStandard {
        self.language_standard
    }

    pub fn extension_profile(&self) -> &ExtensionProfile {
        &self.extension_profile
    }

    pub fn compiler(&self) -> &CompilerIdentity {
        &self.compiler
    }

    pub fn sysroot(&self) -> Option<&SysrootIdentity> {
        self.sysroot.as_ref()
    }

    pub fn abi_flags(&self) -> &[NormalizedCompilerArg] {
        &self.abi_flags
    }

    pub(crate) fn cortex_m4_gcc_float_mode(&self) -> Option<CortexM4FloatMode> {
        cortex_m4_gcc_float_mode(&self.compiler, &self.triple, &self.abi_flags)
    }

    pub const fn fingerprint(&self) -> TargetFingerprint {
        self.fingerprint
    }

    pub(crate) fn parts(&self) -> TargetSpecParts {
        TargetSpecParts {
            triple: self.triple.clone(),
            architecture: self.architecture,
            vendor: self.vendor.clone(),
            operating_system: self.operating_system,
            environment: self.environment,
            object_format: self.object_format,
            endian: self.endian,
            pointer_width: self.pointer_width,
            c_data_model: self.c_data_model.clone(),
            language_standard: self.language_standard,
            extension_profile: self.extension_profile.clone(),
            compiler: self.compiler.clone(),
            sysroot: self.sysroot.clone(),
            abi_flags: self.abi_flags.clone(),
        }
    }
}

impl TargetSpecParts {
    /// Validates all target, compiler, and C data-model facts together.
    pub fn validate(&self) -> Result<(), TargetValidationError> {
        let violations = collect_violations(self);
        if violations.is_empty() {
            Ok(())
        } else {
            Err(TargetValidationError::new(violations))
        }
    }
}

/// Architectures intentionally supported by the contract. There is no
/// catch-all variant: an unrecognized architecture is a construction error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Architecture {
    X86,
    X86_64,
    Arm,
    Aarch64,
    RiscV32,
    RiscV64,
    PowerPc,
    PowerPc64,
    S390x,
    Mips,
    Mips64,
    Sparc64,
    Wasm32,
    Wasm64,
}
crate::json_enum! {
    Architecture {
        X86: "x86",
        X86_64: "x86_64",
        Arm: "arm",
        Aarch64: "aarch64",
        RiscV32: "risc_v32",
        RiscV64: "risc_v64",
        PowerPc: "power_pc",
        PowerPc64: "power_pc64",
        S390x: "s390x",
        Mips: "mips",
        Mips64: "mips64",
        Sparc64: "sparc64",
        Wasm32: "wasm32",
        Wasm64: "wasm64",
    }
}

/// Explicit normalized vendor component of a target triple.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Vendor(String);
crate::json_struct! {
    #[transparent]
    Vendor(_)
}

impl Vendor {
    pub fn try_new(value: impl Into<String>) -> Result<Self, TargetValueError> {
        let value = value.into();
        validate_component("vendor", &value)?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Vendor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OperatingSystem {
    Linux,
    Android,
    Darwin,
    MacOs,
    Ios,
    TvOs,
    WatchOs,
    Windows,
    FreeBsd,
    NetBsd,
    OpenBsd,
    DragonFly,
    None,
}
crate::json_enum! {
    OperatingSystem {
        Linux: "linux",
        Android: "android",
        Darwin: "darwin",
        MacOs: "mac_os",
        Ios: "ios",
        TvOs: "tv_os",
        WatchOs: "watch_os",
        Windows: "windows",
        FreeBsd: "free_bsd",
        NetBsd: "net_bsd",
        OpenBsd: "open_bsd",
        DragonFly: "dragon_fly",
        None: "none",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Environment {
    None,
    Gnu,
    GnuAbi64,
    Musl,
    Msvc,
    Android,
    Eabi,
    Eabihf,
    Simulator,
}
crate::json_enum! {
    Environment {
        None: "none",
        Gnu: "gnu",
        GnuAbi64: "gnu_abi64",
        Musl: "musl",
        Msvc: "msvc",
        Android: "android",
        Eabi: "eabi",
        Eabihf: "eabihf",
        Simulator: "simulator",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjectFormat {
    Elf,
    MachO,
    Coff,
    Wasm,
    Xcoff,
}
crate::json_enum! {
    ObjectFormat {
        Elf: "elf",
        MachO: "mach_o",
        Coff: "coff",
        Wasm: "wasm",
        Xcoff: "xcoff",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Endian {
    Little,
    Big,
}
crate::json_enum! {
    Endian {
        Little: "little",
        Big: "big",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LanguageStandard {
    C89,
    C95,
    C99,
    C11,
    C17,
    C23,
}
crate::json_enum! {
    LanguageStandard {
        C89: "c89",
        C95: "c95",
        C99: "c99",
        C11: "c11",
        C17: "c17",
        C23: "c23",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensionProfile {
    pub family: ExtensionFamily,
    /// Canonical set: normalized, sorted, and unique.
    pub enabled: Vec<ExtensionId>,
}
crate::json_struct! {
    #[deny_unknown_fields]
    ExtensionProfile {
        family: "family",
        enabled: "enabled",
    }
}

impl ExtensionProfile {
    /// Creates the canonical set representation for enabled extensions.
    pub fn new(family: ExtensionFamily, enabled: impl IntoIterator<Item = ExtensionId>) -> Self {
        let mut enabled: Vec<_> = enabled.into_iter().collect();
        enabled.sort();
        enabled.dedup();
        Self { family, enabled }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExtensionFamily {
    Strict,
    Gnu,
    Clang,
    Msvc,
}
crate::json_enum! {
    ExtensionFamily {
        Strict: "strict",
        Gnu: "gnu",
        Clang: "clang",
        Msvc: "msvc",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExtensionId(String);
crate::json_struct! {
    #[transparent]
    ExtensionId(_)
}

impl ExtensionId {
    pub fn try_new(value: impl Into<String>) -> Result<Self, TargetValueError> {
        let value = value.into();
        validate_normalized_identifier("extension id", &value)?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ExtensionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompilerFamily {
    Gcc,
    Clang,
    AppleClang,
    Msvc,
}
crate::json_enum! {
    CompilerFamily {
        Gcc: "gcc",
        Clang: "clang",
        AppleClang: "apple_clang",
        Msvc: "msvc",
    }
}

/// Stable identity of the compiler which produced the effective source view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilerIdentity {
    family: CompilerFamily,
    logical_executable: String,
    executable_content: ContentFingerprint,
    version_text: ContentFingerprint,
    reported_target: String,
    version: String,
}
crate::json_struct! {
    #[deny_unknown_fields]
    CompilerIdentity {
        family: "family",
        logical_executable: "logical_executable",
        executable_content: "executable_content",
        version_text: "version_text",
        reported_target: "reported_target",
        version: "version",
    }
}

impl CompilerIdentity {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        family: CompilerFamily,
        logical_executable: impl Into<String>,
        executable_content: ContentFingerprint,
        version_text: ContentFingerprint,
        reported_target: impl Into<String>,
        version: impl Into<String>,
    ) -> Result<Self, TargetValueError> {
        let logical_executable = logical_executable.into();
        validate_logical_path("compiler logical executable", &logical_executable)?;
        let reported_target = reported_target.into();
        validate_target_text("compiler reported target", &reported_target)?;
        let version = version.into();
        validate_human_text("compiler version", &version)?;
        Ok(Self {
            family,
            logical_executable,
            executable_content,
            version_text,
            reported_target,
            version,
        })
    }

    pub fn family(&self) -> CompilerFamily {
        self.family
    }

    pub fn logical_executable(&self) -> &str {
        &self.logical_executable
    }

    pub fn executable_content(&self) -> ContentFingerprint {
        self.executable_content
    }

    pub fn version_text(&self) -> ContentFingerprint {
        self.version_text
    }

    pub fn reported_target(&self) -> &str {
        &self.reported_target
    }

    pub fn version(&self) -> &str {
        &self.version
    }
}

/// Stable identity of the compiler's effective sysroot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SysrootIdentity {
    logical_path: String,
    content: ContentFingerprint,
}
crate::json_struct! {
    #[deny_unknown_fields]
    SysrootIdentity {
        logical_path: "logical_path",
        content: "content",
    }
}

impl SysrootIdentity {
    pub fn try_new(
        logical_path: impl Into<String>,
        content: ContentFingerprint,
    ) -> Result<Self, TargetValueError> {
        let logical_path = logical_path.into();
        validate_logical_path("sysroot logical path", &logical_path)?;
        Ok(Self {
            logical_path,
            content,
        })
    }

    pub fn logical_path(&self) -> &str {
        &self.logical_path
    }

    pub fn content(&self) -> ContentFingerprint {
        self.content
    }
}

/// One normalized ABI-affecting compiler argument.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NormalizedCompilerArg(String);
crate::json_struct! {
    #[transparent]
    NormalizedCompilerArg(_)
}

impl NormalizedCompilerArg {
    pub fn try_new(value: impl Into<String>) -> Result<Self, TargetValueError> {
        let value = value.into();
        validate_compiler_arg(&value)?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NormalizedCompilerArg {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CDataModel {
    pub class: CDataModelClass,
    pub char_bit: u16,
    pub char_signedness: CharSignedness,
    pub signed_integer_representation: SignedIntegerRepresentation,

    pub bool_layout: ScalarLayout,
    pub char_layout: ScalarLayout,
    pub short_layout: ScalarLayout,
    pub int_layout: ScalarLayout,
    pub long_layout: ScalarLayout,
    pub long_long_layout: ScalarLayout,
    pub int128_layout: Option<ScalarLayout>,
    pub pointer_layout: ScalarLayout,

    pub float_layout: FloatingLayout,
    pub double_layout: FloatingLayout,
    pub long_double_layout: FloatingLayout,

    pub wchar_layout: IntegerLayout,
    pub size_t_layout: IntegerLayout,
    pub ptrdiff_t_layout: IntegerLayout,
}
crate::json_struct! {
    #[deny_unknown_fields]
    CDataModel {
        class: "class",
        char_bit: "char_bit",
        char_signedness: "char_signedness",
        signed_integer_representation: "signed_integer_representation",
        bool_layout: "bool_layout",
        char_layout: "char_layout",
        short_layout: "short_layout",
        int_layout: "int_layout",
        long_layout: "long_layout",
        long_long_layout: "long_long_layout",
        int128_layout: "int128_layout",
        pointer_layout: "pointer_layout",
        float_layout: "float_layout",
        double_layout: "double_layout",
        long_double_layout: "long_double_layout",
        wchar_layout: "wchar_layout",
        size_t_layout: "size_t_layout",
        ptrdiff_t_layout: "ptrdiff_t_layout",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CDataModelClass {
    ILP32,
    LP64,
    LLP64,
    ILP64,
    Explicit(String),
}
crate::json_enum! {
    #[tag = "class"] #[content = "name"]
    CDataModelClass {
        ILP32: "i_l_p32",
        LP64: "l_p64",
        LLP64: "l_l_p64",
        ILP64: "i_l_p64",
        Explicit: "explicit" (_),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalarLayout {
    pub storage_bits: u16,
    pub alignment_bits: u16,
}
crate::json_struct! {
    #[deny_unknown_fields]
    ScalarLayout {
        storage_bits: "storage_bits",
        alignment_bits: "alignment_bits",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerLayout {
    pub scalar: ScalarLayout,
    pub signedness: Signedness,
    pub representation: SignedIntegerRepresentation,
}
crate::json_struct! {
    #[deny_unknown_fields]
    IntegerLayout {
        scalar: "scalar",
        signedness: "signedness",
        representation: "representation",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatingLayout {
    pub scalar: ScalarLayout,
    pub format: FloatingFormat,
}
crate::json_struct! {
    #[deny_unknown_fields]
    FloatingLayout {
        scalar: "scalar",
        format: "format",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FloatingFormat {
    IeeeBinary32,
    IeeeBinary64,
    IeeeBinary128,
    X87Extended80,
    IbmDoubleDouble128,
    Decimal32,
    Decimal64,
    Decimal128,
    Explicit {
        name: String,
        radix: u16,
        precision_bits: u16,
    },
}
crate::json_enum! {
    #[tag = "format"] #[deny_unknown_fields]
    FloatingFormat {
        IeeeBinary32: "ieee_binary32",
        IeeeBinary64: "ieee_binary64",
        IeeeBinary128: "ieee_binary128",
        X87Extended80: "x87_extended80",
        IbmDoubleDouble128: "ibm_double_double128",
        Decimal32: "decimal32",
        Decimal64: "decimal64",
        Decimal128: "decimal128",
        Explicit: "explicit" {
            name: "name",
            radix: "radix",
            precision_bits: "precision_bits",
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CharSignedness {
    Signed,
    Unsigned,
}
crate::json_enum! {
    CharSignedness {
        Signed: "signed",
        Unsigned: "unsigned",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SignedIntegerRepresentation {
    TwosComplement,
    OnesComplement,
    SignMagnitude,
}
crate::json_enum! {
    SignedIntegerRepresentation {
        TwosComplement: "twos_complement",
        OnesComplement: "ones_complement",
        SignMagnitude: "sign_magnitude",
    }
}

/// Failure while constructing one normalized target value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetValueError {
    Empty {
        field: &'static str,
    },
    NotNfc {
        field: &'static str,
    },
    SurroundingWhitespace {
        field: &'static str,
    },
    ControlCharacter {
        field: &'static str,
        index: usize,
    },
    InvalidCharacter {
        field: &'static str,
        character: char,
        index: usize,
    },
    AbsolutePath {
        field: &'static str,
    },
    ForbiddenPathComponent {
        field: &'static str,
        component: String,
    },
}

impl fmt::Display for TargetValueError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty { field } => write!(formatter, "{field} must not be empty"),
            Self::NotNfc { field } => write!(formatter, "{field} must be NFC-normalized"),
            Self::SurroundingWhitespace { field } => {
                write!(
                    formatter,
                    "{field} must not have leading or trailing whitespace"
                )
            }
            Self::ControlCharacter { field, index } => {
                write!(
                    formatter,
                    "{field} contains a control or NUL character at byte {index}"
                )
            }
            Self::InvalidCharacter {
                field,
                character,
                index,
            } => write!(
                formatter,
                "{field} contains invalid character {character:?} at byte {index}"
            ),
            Self::AbsolutePath { field } => {
                write!(formatter, "{field} must be a relative logical path")
            }
            Self::ForbiddenPathComponent { field, component } => {
                write!(
                    formatter,
                    "{field} contains forbidden path component {component:?}"
                )
            }
        }
    }
}

impl std::error::Error for TargetValueError {}

/// One independently reportable target invariant failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetViolation {
    InvalidTriple {
        detail: String,
    },
    TripleArchitectureMismatch {
        component: String,
        declared: Architecture,
    },
    TripleVendorMismatch {
        component: String,
        declared: String,
    },
    TripleOperatingSystemMismatch {
        component: String,
        declared: OperatingSystem,
    },
    TripleEnvironmentMismatch {
        component: String,
        declared: Environment,
    },
    TripleEndianMismatch {
        component: String,
        implied: Endian,
        declared: Endian,
    },
    TriplePointerWidthMismatch {
        component: String,
        implied: u16,
        declared: u16,
    },
    PointerWidthMismatch {
        pointer_width: u16,
        storage_bits: u16,
    },
    InvalidLayout {
        field: &'static str,
        detail: String,
    },
    DataModelClassMismatch {
        class: CDataModelClass,
        field: &'static str,
        expected: u16,
        actual: u16,
    },
    InvalidDataModelFact {
        field: &'static str,
        detail: String,
    },
    FloatingFormatMismatch {
        field: &'static str,
        format: FloatingFormat,
        detail: String,
    },
    UnsupportedTargetCombination {
        detail: String,
    },
    InvalidExtensionProfile {
        detail: String,
    },
    InvalidCompilerIdentity {
        field: &'static str,
        detail: String,
    },
    CompilerReportedTargetMismatch {
        reported: String,
        requested: String,
    },
    InvalidSysrootIdentity {
        detail: String,
    },
    InvalidAbiFlag {
        index: usize,
        detail: String,
    },
    TargetFingerprintMismatch {
        stored: String,
        recomputed: String,
    },
}

impl fmt::Display for TargetViolation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTriple { detail } => write!(formatter, "invalid target triple: {detail}"),
            Self::TripleArchitectureMismatch { component, declared } => write!(
                formatter,
                "target triple architecture component {component:?} does not match {declared:?}"
            ),
            Self::TripleVendorMismatch { component, declared } => write!(
                formatter,
                "target triple vendor component {component:?} does not match {declared:?}"
            ),
            Self::TripleOperatingSystemMismatch { component, declared } => write!(
                formatter,
                "target triple OS component {component:?} does not match {declared:?}"
            ),
            Self::TripleEnvironmentMismatch { component, declared } => write!(
                formatter,
                "target triple environment component {component:?} does not match {declared:?}"
            ),
            Self::TripleEndianMismatch { component, implied, declared } => write!(
                formatter,
                "target triple architecture component {component:?} implies {implied:?} endian, not {declared:?}"
            ),
            Self::TriplePointerWidthMismatch { component, implied, declared } => write!(
                formatter,
                "target triple architecture component {component:?} implies {implied}-bit pointers, not {declared}"
            ),
            Self::PointerWidthMismatch { pointer_width, storage_bits } => write!(
                formatter,
                "target pointer width {pointer_width} does not match C pointer storage width {storage_bits}"
            ),
            Self::InvalidLayout { field, detail } => {
                write!(formatter, "invalid {field} layout: {detail}")
            }
            Self::DataModelClassMismatch { class, field, expected, actual } => write!(
                formatter,
                "C data-model class {class:?} requires {field}={expected}, found {actual}"
            ),
            Self::InvalidDataModelFact { field, detail } => {
                write!(formatter, "invalid C data-model fact {field}: {detail}")
            }
            Self::FloatingFormatMismatch { field, format, detail } => {
                write!(formatter, "floating layout {field} with format {format:?}: {detail}")
            }
            Self::UnsupportedTargetCombination { detail } => {
                write!(formatter, "unsupported target combination: {detail}")
            }
            Self::InvalidExtensionProfile { detail } => {
                write!(formatter, "invalid extension profile: {detail}")
            }
            Self::InvalidCompilerIdentity { field, detail } => {
                write!(formatter, "invalid compiler identity field {field}: {detail}")
            }
            Self::CompilerReportedTargetMismatch { reported, requested } => write!(
                formatter,
                "compiler reported target {reported:?} does not match requested target {requested:?}"
            ),
            Self::InvalidSysrootIdentity { detail } => {
                write!(formatter, "invalid sysroot identity: {detail}")
            }
            Self::InvalidAbiFlag { index, detail } => {
                write!(formatter, "invalid ABI compiler argument at index {index}: {detail}")
            }
            Self::TargetFingerprintMismatch { stored, recomputed } => write!(
                formatter,
                "target fingerprint mismatch: stored {stored}, recomputed {recomputed}"
            ),
        }
    }
}

impl std::error::Error for TargetViolation {}

/// Aggregated target validation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetValidationError {
    violations: Vec<TargetViolation>,
}

impl fmt::Display for TargetValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "target specification has {count} violation(s)",
            count = self.violations.len()
        )
    }
}

impl std::error::Error for TargetValidationError {}

impl TargetValidationError {
    fn new(violations: Vec<TargetViolation>) -> Self {
        debug_assert!(!violations.is_empty());
        Self { violations }
    }

    pub fn violations(&self) -> &[TargetViolation] {
        &self.violations
    }

    pub fn into_violations(self) -> Vec<TargetViolation> {
        self.violations
    }
}

fn collect_violations(parts: &TargetSpecParts) -> Vec<TargetViolation> {
    let mut violations = Vec::new();

    let parsed = match parse_target_triple(&parts.triple) {
        Ok(parsed) => Some(parsed),
        Err(detail) => {
            violations.push(TargetViolation::InvalidTriple { detail });
            None
        }
    };

    if let Some(parsed) = parsed.as_ref() {
        if parsed.architecture != parts.architecture {
            violations.push(TargetViolation::TripleArchitectureMismatch {
                component: parsed.architecture_component.to_owned(),
                declared: parts.architecture,
            });
        }
        if parsed.vendor != parts.vendor.as_str() {
            violations.push(TargetViolation::TripleVendorMismatch {
                component: parsed.vendor.to_owned(),
                declared: parts.vendor.as_str().to_owned(),
            });
        }
        if parsed.operating_system != parts.operating_system {
            violations.push(TargetViolation::TripleOperatingSystemMismatch {
                component: parsed.operating_system_component.to_owned(),
                declared: parts.operating_system,
            });
        }
        if parsed.environment != parts.environment {
            violations.push(TargetViolation::TripleEnvironmentMismatch {
                component: parsed.environment_component.unwrap_or("").to_owned(),
                declared: parts.environment,
            });
        }
        if parsed.endian != parts.endian {
            violations.push(TargetViolation::TripleEndianMismatch {
                component: parsed.architecture_component.to_owned(),
                implied: parsed.endian,
                declared: parts.endian,
            });
        }
        if parsed.pointer_width != parts.pointer_width {
            violations.push(TargetViolation::TriplePointerWidthMismatch {
                component: parsed.architecture_component.to_owned(),
                implied: parsed.pointer_width,
                declared: parts.pointer_width,
            });
        }

        validate_target_combination(parts, parsed, &mut violations);
    }

    if parts.pointer_width != parts.c_data_model.pointer_layout.storage_bits {
        violations.push(TargetViolation::PointerWidthMismatch {
            pointer_width: parts.pointer_width,
            storage_bits: parts.c_data_model.pointer_layout.storage_bits,
        });
    }

    validate_c_data_model(&parts.c_data_model, &mut violations);
    validate_extension_profile(&parts.extension_profile, &mut violations);
    validate_compiler_identity(
        &parts.compiler,
        &parts.triple,
        &parts.abi_flags,
        &mut violations,
    );

    if let Some(sysroot) = &parts.sysroot {
        if let Err(error) = validate_logical_path("sysroot logical path", &sysroot.logical_path) {
            violations.push(TargetViolation::InvalidSysrootIdentity {
                detail: error.to_string(),
            });
        }
    }

    for (index, flag) in parts.abi_flags.iter().enumerate() {
        if let Err(error) = validate_compiler_arg(flag.as_str()) {
            violations.push(TargetViolation::InvalidAbiFlag {
                index,
                detail: error.to_string(),
            });
        }
    }

    violations
}

fn validate_target_combination(
    parts: &TargetSpecParts,
    parsed: &ParsedTargetTriple<'_>,
    violations: &mut Vec<TargetViolation>,
) {
    if !environment_is_supported(parts.operating_system, parts.environment) {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: format!(
                "environment {:?} is not valid for {:?}",
                parts.environment, parts.operating_system
            ),
        });
    }

    if !architecture_os_is_supported(parts.architecture, parts.operating_system) {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: format!(
                "architecture {:?} is not supported for {:?}",
                parts.architecture, parts.operating_system
            ),
        });
    }

    let object_format_matches = match parts.object_format {
        ObjectFormat::Wasm => matches!(
            parts.architecture,
            Architecture::Wasm32 | Architecture::Wasm64
        ),
        ObjectFormat::MachO => is_apple_os(parts.operating_system),
        ObjectFormat::Coff => parts.operating_system == OperatingSystem::Windows,
        ObjectFormat::Xcoff => {
            matches!(
                parts.architecture,
                Architecture::PowerPc | Architecture::PowerPc64
            ) && parts.vendor.as_str() == "ibm"
                && parts.operating_system == OperatingSystem::None
        }
        ObjectFormat::Elf => {
            !matches!(
                parts.architecture,
                Architecture::Wasm32 | Architecture::Wasm64
            ) && !is_apple_os(parts.operating_system)
                && parts.operating_system != OperatingSystem::Windows
        }
    };
    if !object_format_matches {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: format!(
                "object format {:?} is incompatible with {:?}/{:?}",
                parts.object_format, parts.architecture, parts.operating_system
            ),
        });
    }

    if is_apple_os(parts.operating_system) && parts.vendor.as_str() != "apple" {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: format!(
                "Apple operating system {:?} requires vendor apple, found {}",
                parts.operating_system, parts.vendor
            ),
        });
    }

    if matches!(
        parts.architecture,
        Architecture::Wasm32 | Architecture::Wasm64
    ) && parts.object_format != ObjectFormat::Wasm
    {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: "WebAssembly architectures require the wasm object format".to_owned(),
        });
    }
    if !matches!(
        parts.architecture,
        Architecture::Wasm32 | Architecture::Wasm64
    ) && parts.object_format == ObjectFormat::Wasm
    {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: "the wasm object format requires a WebAssembly architecture".to_owned(),
        });
    }

    // Keep the parsed facts in this validation lane so changes to alias
    // handling cannot accidentally bypass combination checks.
    if parsed.architecture == Architecture::S390x && parsed.endian != Endian::Big {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: "s390x is only supported as big-endian".to_owned(),
        });
    }

    let compiler_combination_is_supported = match parts.compiler.family {
        CompilerFamily::Msvc => {
            parts.operating_system == OperatingSystem::Windows
                && parts.environment == Environment::Msvc
        }
        CompilerFamily::AppleClang => is_apple_os(parts.operating_system),
        CompilerFamily::Gcc => parts.environment != Environment::Msvc,
        CompilerFamily::Clang => true,
    };
    if !compiler_combination_is_supported {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: format!(
                "compiler family {:?} is incompatible with {:?}/{:?}",
                parts.compiler.family, parts.operating_system, parts.environment
            ),
        });
    }
    if parts.environment == Environment::Msvc
        && !matches!(
            parts.compiler.family,
            CompilerFamily::Msvc | CompilerFamily::Clang
        )
    {
        violations.push(TargetViolation::UnsupportedTargetCombination {
            detail: format!(
                "MSVC environment requires an MSVC-compatible compiler, found {:?}",
                parts.compiler.family
            ),
        });
    }
}

fn environment_is_supported(os: OperatingSystem, environment: Environment) -> bool {
    match os {
        OperatingSystem::Linux => matches!(
            environment,
            Environment::None
                | Environment::Gnu
                | Environment::GnuAbi64
                | Environment::Musl
                | Environment::Android
        ),
        OperatingSystem::Android => {
            matches!(environment, Environment::None | Environment::Android)
        }
        OperatingSystem::Darwin | OperatingSystem::MacOs => environment == Environment::None,
        OperatingSystem::Ios | OperatingSystem::TvOs | OperatingSystem::WatchOs => {
            matches!(environment, Environment::None | Environment::Simulator)
        }
        OperatingSystem::Windows => {
            matches!(
                environment,
                Environment::None | Environment::Gnu | Environment::Msvc
            )
        }
        OperatingSystem::FreeBsd
        | OperatingSystem::NetBsd
        | OperatingSystem::OpenBsd
        | OperatingSystem::DragonFly => environment == Environment::None,
        OperatingSystem::None => matches!(
            environment,
            Environment::None | Environment::Eabi | Environment::Eabihf
        ),
    }
}

fn architecture_os_is_supported(
    architecture: Architecture,
    operating_system: OperatingSystem,
) -> bool {
    match operating_system {
        OperatingSystem::Linux => {
            !matches!(architecture, Architecture::Wasm32 | Architecture::Wasm64)
        }
        OperatingSystem::Android => matches!(
            architecture,
            Architecture::X86
                | Architecture::X86_64
                | Architecture::Arm
                | Architecture::Aarch64
                | Architecture::RiscV64
        ),
        OperatingSystem::Darwin | OperatingSystem::MacOs => matches!(
            architecture,
            Architecture::X86 | Architecture::X86_64 | Architecture::Aarch64
        ),
        OperatingSystem::Ios | OperatingSystem::TvOs | OperatingSystem::WatchOs => {
            matches!(
                architecture,
                Architecture::X86
                    | Architecture::X86_64
                    | Architecture::Arm
                    | Architecture::Aarch64
            )
        }
        OperatingSystem::Windows => matches!(
            architecture,
            Architecture::X86 | Architecture::X86_64 | Architecture::Arm | Architecture::Aarch64
        ),
        OperatingSystem::FreeBsd
        | OperatingSystem::NetBsd
        | OperatingSystem::OpenBsd
        | OperatingSystem::DragonFly => !matches!(
            architecture,
            Architecture::Wasm32 | Architecture::Wasm64 | Architecture::S390x
        ),
        OperatingSystem::None => true,
    }
}

fn is_apple_os(os: OperatingSystem) -> bool {
    matches!(
        os,
        OperatingSystem::Darwin
            | OperatingSystem::MacOs
            | OperatingSystem::Ios
            | OperatingSystem::TvOs
            | OperatingSystem::WatchOs
    )
}

fn validate_c_data_model(model: &CDataModel, violations: &mut Vec<TargetViolation>) {
    if model.char_bit == 0 {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "char_bit",
            detail: "must be nonzero".to_owned(),
        });
    }

    validate_scalar_layout("bool", model.bool_layout, model.char_bit, violations);
    validate_scalar_layout("char", model.char_layout, model.char_bit, violations);
    validate_scalar_layout("short", model.short_layout, model.char_bit, violations);
    validate_scalar_layout("int", model.int_layout, model.char_bit, violations);
    validate_scalar_layout("long", model.long_layout, model.char_bit, violations);
    validate_scalar_layout(
        "long_long",
        model.long_long_layout,
        model.char_bit,
        violations,
    );
    if let Some(layout) = model.int128_layout {
        validate_scalar_layout("int128", layout, model.char_bit, violations);
        if layout.storage_bits != 128 {
            violations.push(TargetViolation::InvalidDataModelFact {
                field: "int128.storage_bits",
                detail: format!("must be 128, found {}", layout.storage_bits),
            });
        }
    }
    validate_scalar_layout("pointer", model.pointer_layout, model.char_bit, violations);
    validate_floating_layout("float", &model.float_layout, model.char_bit, violations);
    validate_floating_layout("double", &model.double_layout, model.char_bit, violations);
    validate_floating_layout(
        "long_double",
        &model.long_double_layout,
        model.char_bit,
        violations,
    );
    validate_scalar_layout(
        "wchar",
        model.wchar_layout.scalar,
        model.char_bit,
        violations,
    );
    validate_scalar_layout(
        "size_t",
        model.size_t_layout.scalar,
        model.char_bit,
        violations,
    );
    validate_scalar_layout(
        "ptrdiff_t",
        model.ptrdiff_t_layout.scalar,
        model.char_bit,
        violations,
    );

    if model.char_layout.storage_bits != model.char_bit {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "char.storage_bits",
            detail: format!(
                "must equal char_bit {}, found {}",
                model.char_bit, model.char_layout.storage_bits
            ),
        });
    }

    let ordered_integer_widths = [
        ("short", model.short_layout.storage_bits),
        ("int", model.int_layout.storage_bits),
        ("long", model.long_layout.storage_bits),
        ("long_long", model.long_long_layout.storage_bits),
    ];
    for pair in ordered_integer_widths.windows(2) {
        let (left_name, left_width) = pair[0];
        let (right_name, right_width) = pair[1];
        if left_width > right_width {
            violations.push(TargetViolation::InvalidDataModelFact {
                field: "integer rank widths",
                detail: format!(
                    "{left_name} width {left_width} exceeds {right_name} width {right_width}"
                ),
            });
        }
    }

    if model.size_t_layout.scalar.storage_bits != model.pointer_layout.storage_bits {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "size_t.storage_bits",
            detail: format!(
                "must match pointer width {}, found {}",
                model.pointer_layout.storage_bits, model.size_t_layout.scalar.storage_bits
            ),
        });
    }
    if model.ptrdiff_t_layout.scalar.storage_bits != model.pointer_layout.storage_bits {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "ptrdiff_t.storage_bits",
            detail: format!(
                "must match pointer width {}, found {}",
                model.pointer_layout.storage_bits, model.ptrdiff_t_layout.scalar.storage_bits
            ),
        });
    }
    if model.size_t_layout.signedness != Signedness::Unsigned {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "size_t.signedness",
            detail: "must be unsigned".to_owned(),
        });
    }
    if model.ptrdiff_t_layout.signedness != Signedness::Signed {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "ptrdiff_t.signedness",
            detail: "must be signed".to_owned(),
        });
    }
    if model.ptrdiff_t_layout.representation != model.signed_integer_representation {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "ptrdiff_t.representation",
            detail: "must match the target signed integer representation".to_owned(),
        });
    }
    if model.wchar_layout.signedness == Signedness::Signed
        && model.wchar_layout.representation != model.signed_integer_representation
    {
        violations.push(TargetViolation::InvalidDataModelFact {
            field: "wchar.representation",
            detail: "signed wchar_t must match the target signed integer representation".to_owned(),
        });
    }

    validate_data_model_class(model, violations);
}

fn validate_scalar_layout(
    field: &'static str,
    layout: ScalarLayout,
    char_bit: u16,
    violations: &mut Vec<TargetViolation>,
) {
    if layout.storage_bits == 0 {
        violations.push(TargetViolation::InvalidLayout {
            field,
            detail: "storage width must be nonzero".to_owned(),
        });
    }
    if layout.alignment_bits == 0 {
        violations.push(TargetViolation::InvalidLayout {
            field,
            detail: "alignment must be nonzero".to_owned(),
        });
    } else if !layout.alignment_bits.is_power_of_two() {
        violations.push(TargetViolation::InvalidLayout {
            field,
            detail: format!("alignment {} is not a power of two", layout.alignment_bits),
        });
    }
    if char_bit != 0 && !layout.storage_bits.is_multiple_of(char_bit) {
        violations.push(TargetViolation::InvalidLayout {
            field,
            detail: format!(
                "storage width {} is not a whole number of {}-bit C bytes",
                layout.storage_bits, char_bit
            ),
        });
    }
    if char_bit != 0 && !layout.alignment_bits.is_multiple_of(char_bit) {
        violations.push(TargetViolation::InvalidLayout {
            field,
            detail: format!(
                "alignment {} is not a whole number of {}-bit C bytes",
                layout.alignment_bits, char_bit
            ),
        });
    }
}

fn validate_floating_layout(
    field: &'static str,
    layout: &FloatingLayout,
    char_bit: u16,
    violations: &mut Vec<TargetViolation>,
) {
    validate_scalar_layout(field, layout.scalar, char_bit, violations);
    let storage = layout.scalar.storage_bits;
    let valid_storage = match &layout.format {
        FloatingFormat::IeeeBinary32 | FloatingFormat::Decimal32 => storage == 32,
        FloatingFormat::IeeeBinary64 | FloatingFormat::Decimal64 => storage == 64,
        FloatingFormat::IeeeBinary128
        | FloatingFormat::IbmDoubleDouble128
        | FloatingFormat::Decimal128 => storage == 128,
        // x87 values have 80 significant storage bits but common ABIs place
        // them in 80-, 96-, or 128-bit scalar storage slots.
        FloatingFormat::X87Extended80 => matches!(storage, 80 | 96 | 128),
        FloatingFormat::Explicit {
            name,
            radix,
            precision_bits,
        } => {
            if let Err(error) = validate_normalized_identifier("floating format name", name) {
                violations.push(TargetViolation::FloatingFormatMismatch {
                    field,
                    format: layout.format.clone(),
                    detail: error.to_string(),
                });
            }
            if *radix < 2 {
                violations.push(TargetViolation::FloatingFormatMismatch {
                    field,
                    format: layout.format.clone(),
                    detail: format!("radix must be at least 2, found {radix}"),
                });
            }
            if *precision_bits == 0 || *precision_bits > storage {
                violations.push(TargetViolation::FloatingFormatMismatch {
                    field,
                    format: layout.format.clone(),
                    detail: format!("precision must be in 1..={storage}, found {precision_bits}"),
                });
            }
            true
        }
    };
    if !valid_storage {
        violations.push(TargetViolation::FloatingFormatMismatch {
            field,
            format: layout.format.clone(),
            detail: format!("incompatible storage width {storage}"),
        });
    }
}

fn validate_data_model_class(model: &CDataModel, violations: &mut Vec<TargetViolation>) {
    match &model.class {
        CDataModelClass::ILP32 => {
            require_model_width(model, "int", model.int_layout.storage_bits, 32, violations);
            require_model_width(
                model,
                "long",
                model.long_layout.storage_bits,
                32,
                violations,
            );
            require_model_width(
                model,
                "pointer",
                model.pointer_layout.storage_bits,
                32,
                violations,
            );
        }
        CDataModelClass::LP64 => {
            require_model_width(model, "int", model.int_layout.storage_bits, 32, violations);
            require_model_width(
                model,
                "long",
                model.long_layout.storage_bits,
                64,
                violations,
            );
            require_model_width(
                model,
                "pointer",
                model.pointer_layout.storage_bits,
                64,
                violations,
            );
        }
        CDataModelClass::LLP64 => {
            require_model_width(model, "int", model.int_layout.storage_bits, 32, violations);
            require_model_width(
                model,
                "long",
                model.long_layout.storage_bits,
                32,
                violations,
            );
            require_model_width(
                model,
                "long_long",
                model.long_long_layout.storage_bits,
                64,
                violations,
            );
            require_model_width(
                model,
                "pointer",
                model.pointer_layout.storage_bits,
                64,
                violations,
            );
        }
        CDataModelClass::ILP64 => {
            require_model_width(model, "int", model.int_layout.storage_bits, 64, violations);
            require_model_width(
                model,
                "long",
                model.long_layout.storage_bits,
                64,
                violations,
            );
            require_model_width(
                model,
                "pointer",
                model.pointer_layout.storage_bits,
                64,
                violations,
            );
        }
        CDataModelClass::Explicit(name) => {
            if let Err(error) = validate_normalized_identifier("explicit data-model name", name) {
                violations.push(TargetViolation::InvalidDataModelFact {
                    field: "class",
                    detail: error.to_string(),
                });
            }
        }
    }
}

fn require_model_width(
    model: &CDataModel,
    field: &'static str,
    actual: u16,
    expected: u16,
    violations: &mut Vec<TargetViolation>,
) {
    if actual != expected {
        violations.push(TargetViolation::DataModelClassMismatch {
            class: model.class.clone(),
            field,
            expected,
            actual,
        });
    }
}

fn validate_extension_profile(profile: &ExtensionProfile, violations: &mut Vec<TargetViolation>) {
    for extension in &profile.enabled {
        if let Err(error) = validate_normalized_identifier("extension id", extension.as_str()) {
            violations.push(TargetViolation::InvalidExtensionProfile {
                detail: error.to_string(),
            });
        }
    }
    for pair in profile.enabled.windows(2) {
        if pair[0] >= pair[1] {
            violations.push(TargetViolation::InvalidExtensionProfile {
                detail: format!(
                    "extension IDs must be strictly sorted and unique; found {} before {}",
                    pair[0], pair[1]
                ),
            });
        }
    }
}

fn validate_compiler_identity(
    compiler: &CompilerIdentity,
    requested_target: &str,
    abi_flags: &[NormalizedCompilerArg],
    violations: &mut Vec<TargetViolation>,
) {
    if let Err(error) =
        validate_logical_path("compiler logical executable", compiler.logical_executable())
    {
        violations.push(TargetViolation::InvalidCompilerIdentity {
            field: "logical_executable",
            detail: error.to_string(),
        });
    }
    if let Err(error) = validate_target_text("compiler reported target", compiler.reported_target())
    {
        violations.push(TargetViolation::InvalidCompilerIdentity {
            field: "reported_target",
            detail: error.to_string(),
        });
    }
    if let Err(error) = validate_human_text("compiler version", compiler.version()) {
        violations.push(TargetViolation::InvalidCompilerIdentity {
            field: "version",
            detail: error.to_string(),
        });
    }
    if !compiler_matches_target(compiler, requested_target, abi_flags) {
        violations.push(TargetViolation::CompilerReportedTargetMismatch {
            reported: compiler.reported_target().to_owned(),
            requested: requested_target.to_owned(),
        });
    }
}

fn compiler_matches_target(
    compiler: &CompilerIdentity,
    requested_target: &str,
    abi_flags: &[NormalizedCompilerArg],
) -> bool {
    compiler_reported_target_matches(compiler.reported_target(), requested_target)
        || cortex_m4_gcc_float_mode(compiler, requested_target, abi_flags).is_some()
}

fn cortex_m4_gcc_float_mode(
    compiler: &CompilerIdentity,
    requested_target: &str,
    abi_flags: &[NormalizedCompilerArg],
) -> Option<CortexM4FloatMode> {
    if compiler.family() != CompilerFamily::Gcc
        || compiler.reported_target() != "arm-none-eabi"
        || requested_target != "thumbv7em-unknown-none-eabi"
    {
        return None;
    }
    let abi_flags = match abi_flags.split_last() {
        Some((last, remaining)) if last.as_str() == "-ffreestanding" => remaining,
        _ => abi_flags,
    };
    let matches = |flags: &[&str]| {
        abi_flags
            .iter()
            .map(NormalizedCompilerArg::as_str)
            .eq(flags.iter().copied())
    };
    if matches(&["-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=soft"]) {
        Some(CortexM4FloatMode::Soft)
    } else if matches(&[
        "-mcpu=cortex-m4",
        "-mthumb",
        "-mfpu=fpv4-sp-d16",
        "-mfloat-abi=softfp",
    ]) {
        Some(CortexM4FloatMode::SoftFp)
    } else {
        None
    }
}

/// Preserve the compiler's actual reported identity while accepting the exact
/// GNU x86-64 spellings emitted by the certified GCC and Clang toolchains.
/// Their omitted or `pc` vendor is semantically identical to the canonical
/// `unknown` vendor. This is intentionally one-way and closed; no general
/// target normalization or guessing occurs.
fn compiler_reported_target_matches(reported: &str, requested: &str) -> bool {
    reported == requested
        || (matches!(reported, "x86_64-linux-gnu" | "x86_64-pc-linux-gnu")
            && requested == "x86_64-unknown-linux-gnu")
}

struct ParsedTargetTriple<'a> {
    architecture_component: &'a str,
    architecture: Architecture,
    vendor: &'a str,
    operating_system_component: &'a str,
    operating_system: OperatingSystem,
    environment_component: Option<&'a str>,
    environment: Environment,
    endian: Endian,
    pointer_width: u16,
}

fn parse_target_triple(triple: &str) -> Result<ParsedTargetTriple<'_>, String> {
    validate_target_text("target triple", triple).map_err(|error| error.to_string())?;
    let components: Vec<_> = triple.split('-').collect();
    if !matches!(components.len(), 3 | 4) {
        return Err(format!(
            "expected architecture-vendor-os[-environment], found {} components",
            components.len()
        ));
    }

    let (architecture, endian, pointer_width) = parse_architecture(components[0])
        .ok_or_else(|| format!("unsupported architecture component {:?}", components[0]))?;
    validate_component("target vendor", components[1]).map_err(|error| error.to_string())?;
    let operating_system = parse_operating_system(components[2])
        .ok_or_else(|| format!("unsupported operating-system component {:?}", components[2]))?;
    let (environment_component, environment) = if components.len() == 4 {
        let component = components[3];
        let environment = parse_environment(component)
            .ok_or_else(|| format!("unsupported environment component {component:?}"))?;
        (Some(component), environment)
    } else {
        (None, Environment::None)
    };

    Ok(ParsedTargetTriple {
        architecture_component: components[0],
        architecture,
        vendor: components[1],
        operating_system_component: components[2],
        operating_system,
        environment_component,
        environment,
        endian,
        pointer_width,
    })
}

fn parse_architecture(component: &str) -> Option<(Architecture, Endian, u16)> {
    let parsed = match component {
        "x86" | "i386" | "i486" | "i586" | "i686" => (Architecture::X86, Endian::Little, 32),
        "x86_64" => (Architecture::X86_64, Endian::Little, 64),
        "arm" | "thumb" => (Architecture::Arm, Endian::Little, 32),
        "armeb" | "thumbeb" => (Architecture::Arm, Endian::Big, 32),
        "aarch64" => (Architecture::Aarch64, Endian::Little, 64),
        "aarch64_be" => (Architecture::Aarch64, Endian::Big, 64),
        "powerpc" | "ppc" => (Architecture::PowerPc, Endian::Big, 32),
        "powerpcle" | "ppcle" => (Architecture::PowerPc, Endian::Little, 32),
        "powerpc64" | "ppc64" => (Architecture::PowerPc64, Endian::Big, 64),
        "powerpc64le" | "ppc64le" => (Architecture::PowerPc64, Endian::Little, 64),
        "s390x" => (Architecture::S390x, Endian::Big, 64),
        "mips" => (Architecture::Mips, Endian::Big, 32),
        "mipsel" => (Architecture::Mips, Endian::Little, 32),
        "mips64" => (Architecture::Mips64, Endian::Big, 64),
        "mips64el" => (Architecture::Mips64, Endian::Little, 64),
        "sparc64" => (Architecture::Sparc64, Endian::Big, 64),
        "wasm32" => (Architecture::Wasm32, Endian::Little, 32),
        "wasm64" => (Architecture::Wasm64, Endian::Little, 64),
        _ if component.starts_with("armv") || component.starts_with("thumbv") => {
            (Architecture::Arm, Endian::Little, 32)
        }
        _ if component.starts_with("riscv32") => (Architecture::RiscV32, Endian::Little, 32),
        _ if component.starts_with("riscv64") => (Architecture::RiscV64, Endian::Little, 64),
        _ => return None,
    };
    Some(parsed)
}

fn parse_operating_system(component: &str) -> Option<OperatingSystem> {
    match component {
        "linux" => Some(OperatingSystem::Linux),
        "android" => Some(OperatingSystem::Android),
        "darwin" => Some(OperatingSystem::Darwin),
        "macos" => Some(OperatingSystem::MacOs),
        "ios" => Some(OperatingSystem::Ios),
        "tvos" => Some(OperatingSystem::TvOs),
        "watchos" => Some(OperatingSystem::WatchOs),
        "windows" => Some(OperatingSystem::Windows),
        "freebsd" => Some(OperatingSystem::FreeBsd),
        "netbsd" => Some(OperatingSystem::NetBsd),
        "openbsd" => Some(OperatingSystem::OpenBsd),
        "dragonfly" => Some(OperatingSystem::DragonFly),
        "none" => Some(OperatingSystem::None),
        _ => None,
    }
}

fn parse_environment(component: &str) -> Option<Environment> {
    match component {
        "gnu" => Some(Environment::Gnu),
        "gnuabi64" => Some(Environment::GnuAbi64),
        "musl" => Some(Environment::Musl),
        "msvc" => Some(Environment::Msvc),
        "android" => Some(Environment::Android),
        "eabi" => Some(Environment::Eabi),
        "eabihf" => Some(Environment::Eabihf),
        "sim" | "simulator" => Some(Environment::Simulator),
        _ => None,
    }
}

fn validate_component(field: &'static str, value: &str) -> Result<(), TargetValueError> {
    validate_nfc_nonempty(field, value)?;
    for (index, character) in value.char_indices() {
        if !(character.is_ascii_lowercase() || character.is_ascii_digit() || character == '_') {
            return Err(TargetValueError::InvalidCharacter {
                field,
                character,
                index,
            });
        }
    }
    Ok(())
}

fn validate_normalized_identifier(
    field: &'static str,
    value: &str,
) -> Result<(), TargetValueError> {
    validate_nfc_nonempty(field, value)?;
    for (index, character) in value.char_indices() {
        if !(character.is_ascii_lowercase()
            || character.is_ascii_digit()
            || matches!(character, '_' | '-' | '.' | '+'))
        {
            return Err(TargetValueError::InvalidCharacter {
                field,
                character,
                index,
            });
        }
    }
    Ok(())
}

fn validate_target_text(field: &'static str, value: &str) -> Result<(), TargetValueError> {
    validate_nfc_nonempty(field, value)?;
    for (index, character) in value.char_indices() {
        if !(character.is_ascii_lowercase()
            || character.is_ascii_digit()
            || matches!(character, '_' | '-'))
        {
            return Err(TargetValueError::InvalidCharacter {
                field,
                character,
                index,
            });
        }
    }
    if value.split('-').any(str::is_empty) {
        return Err(TargetValueError::ForbiddenPathComponent {
            field,
            component: String::new(),
        });
    }
    Ok(())
}

fn validate_human_text(field: &'static str, value: &str) -> Result<(), TargetValueError> {
    validate_nfc_nonempty(field, value)?;
    if value.trim() != value {
        return Err(TargetValueError::SurroundingWhitespace { field });
    }
    validate_no_controls(field, value)
}

fn validate_compiler_arg(value: &str) -> Result<(), TargetValueError> {
    let field = "normalized compiler argument";
    validate_nfc_nonempty(field, value)?;
    if value.trim() != value {
        return Err(TargetValueError::SurroundingWhitespace { field });
    }
    validate_no_controls(field, value)
}

fn validate_logical_path(field: &'static str, value: &str) -> Result<(), TargetValueError> {
    validate_nfc_nonempty(field, value)?;
    validate_no_controls(field, value)?;
    if value.starts_with('/') || value.starts_with('\\') {
        return Err(TargetValueError::AbsolutePath { field });
    }
    if value.contains('\\') {
        let index = value.find('\\').expect("contains was checked");
        return Err(TargetValueError::InvalidCharacter {
            field,
            character: '\\',
            index,
        });
    }
    for component in value.split('/') {
        if component.is_empty() || matches!(component, "." | "..") {
            return Err(TargetValueError::ForbiddenPathComponent {
                field,
                component: component.to_owned(),
            });
        }
    }
    // Reject Windows drive-relative forms such as C:tool even on Unix hosts.
    if value.as_bytes().get(1) == Some(&b':')
        && value
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
    {
        return Err(TargetValueError::AbsolutePath { field });
    }
    Ok(())
}

fn validate_nfc_nonempty(field: &'static str, value: &str) -> Result<(), TargetValueError> {
    if value.is_empty() {
        return Err(TargetValueError::Empty { field });
    }
    if crate::unicode::nfc(value) != value {
        return Err(TargetValueError::NotNfc { field });
    }
    Ok(())
}

fn validate_no_controls(field: &'static str, value: &str) -> Result<(), TargetValueError> {
    if let Some((index, _)) = value
        .char_indices()
        .find(|(_, character)| character.is_control())
    {
        return Err(TargetValueError::ControlCharacter { field, index });
    }
    Ok(())
}

fn canonical_parts_bytes(parts: &TargetSpecParts) -> Vec<u8> {
    let mut encoder = TargetCanonicalEncoder::new();
    encoder.text(TARGET_CANONICAL_FORMAT);
    encoder.text(&parts.triple);
    encoder.text(architecture_name(parts.architecture));
    encoder.text(parts.vendor.as_str());
    encoder.text(operating_system_name(parts.operating_system));
    encoder.text(environment_name(parts.environment));
    encoder.text(object_format_name(parts.object_format));
    encoder.text(endian_name(parts.endian));
    encoder.u16(parts.pointer_width);
    encode_c_data_model(&mut encoder, &parts.c_data_model);
    encoder.text(language_standard_name(parts.language_standard));
    encoder.text(extension_family_name(parts.extension_profile.family));
    encoder.count(parts.extension_profile.enabled.len());
    for extension in &parts.extension_profile.enabled {
        encoder.text(extension.as_str());
    }
    encoder.text(compiler_family_name(parts.compiler.family));
    encoder.text(&parts.compiler.logical_executable);
    encoder.bytes(parts.compiler.executable_content.as_bytes());
    encoder.bytes(parts.compiler.version_text.as_bytes());
    encoder.text(&parts.compiler.reported_target);
    encoder.text(&parts.compiler.version);
    match &parts.sysroot {
        Some(sysroot) => {
            encoder.text("some");
            encoder.text(&sysroot.logical_path);
            encoder.bytes(sysroot.content.as_bytes());
        }
        None => encoder.text("none"),
    }
    encoder.count(parts.abi_flags.len());
    for flag in &parts.abi_flags {
        encoder.text(flag.as_str());
    }
    encoder.finish()
}

fn encode_c_data_model(encoder: &mut TargetCanonicalEncoder, model: &CDataModel) {
    match &model.class {
        CDataModelClass::ILP32 => encoder.text("ilp32"),
        CDataModelClass::LP64 => encoder.text("lp64"),
        CDataModelClass::LLP64 => encoder.text("llp64"),
        CDataModelClass::ILP64 => encoder.text("ilp64"),
        CDataModelClass::Explicit(name) => {
            encoder.text("explicit");
            encoder.text(name);
        }
    }
    encoder.u16(model.char_bit);
    encoder.text(char_signedness_name(model.char_signedness));
    encoder.text(signed_representation_name(
        model.signed_integer_representation,
    ));
    encoder.scalar(model.bool_layout);
    encoder.scalar(model.char_layout);
    encoder.scalar(model.short_layout);
    encoder.scalar(model.int_layout);
    encoder.scalar(model.long_layout);
    encoder.scalar(model.long_long_layout);
    match model.int128_layout {
        Some(layout) => {
            encoder.text("some");
            encoder.scalar(layout);
        }
        None => encoder.text("none"),
    }
    encoder.scalar(model.pointer_layout);
    encode_floating_layout(encoder, &model.float_layout);
    encode_floating_layout(encoder, &model.double_layout);
    encode_floating_layout(encoder, &model.long_double_layout);
    encode_integer_layout(encoder, model.wchar_layout);
    encode_integer_layout(encoder, model.size_t_layout);
    encode_integer_layout(encoder, model.ptrdiff_t_layout);
}

fn encode_floating_layout(encoder: &mut TargetCanonicalEncoder, layout: &FloatingLayout) {
    encoder.scalar(layout.scalar);
    match &layout.format {
        FloatingFormat::IeeeBinary32 => encoder.text("ieee_binary32"),
        FloatingFormat::IeeeBinary64 => encoder.text("ieee_binary64"),
        FloatingFormat::IeeeBinary128 => encoder.text("ieee_binary128"),
        FloatingFormat::X87Extended80 => encoder.text("x87_extended80"),
        FloatingFormat::IbmDoubleDouble128 => encoder.text("ibm_double_double128"),
        FloatingFormat::Decimal32 => encoder.text("decimal32"),
        FloatingFormat::Decimal64 => encoder.text("decimal64"),
        FloatingFormat::Decimal128 => encoder.text("decimal128"),
        FloatingFormat::Explicit {
            name,
            radix,
            precision_bits,
        } => {
            encoder.text("explicit");
            encoder.text(name);
            encoder.u16(*radix);
            encoder.u16(*precision_bits);
        }
    }
}

fn encode_integer_layout(encoder: &mut TargetCanonicalEncoder, layout: IntegerLayout) {
    encoder.scalar(layout.scalar);
    encoder.text(signedness_name(layout.signedness));
    encoder.text(signed_representation_name(layout.representation));
}

struct TargetCanonicalEncoder {
    bytes: Vec<u8>,
}

impl TargetCanonicalEncoder {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn text(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }

    fn bytes(&mut self, value: &[u8]) {
        let length = u64::try_from(value.len()).expect("target field exceeds u64");
        self.bytes.extend_from_slice(&length.to_le_bytes());
        self.bytes.extend_from_slice(value);
    }

    fn u16(&mut self, value: u16) {
        self.bytes(&value.to_le_bytes());
    }

    fn count(&mut self, value: usize) {
        let value = u64::try_from(value).expect("target vector length exceeds u64");
        self.bytes(&value.to_le_bytes());
    }

    fn scalar(&mut self, layout: ScalarLayout) {
        self.u16(layout.storage_bits);
        self.u16(layout.alignment_bits);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn architecture_name(value: Architecture) -> &'static str {
    match value {
        Architecture::X86 => "x86",
        Architecture::X86_64 => "x86_64",
        Architecture::Arm => "arm",
        Architecture::Aarch64 => "aarch64",
        Architecture::RiscV32 => "riscv32",
        Architecture::RiscV64 => "riscv64",
        Architecture::PowerPc => "power_pc",
        Architecture::PowerPc64 => "power_pc64",
        Architecture::S390x => "s390x",
        Architecture::Mips => "mips",
        Architecture::Mips64 => "mips64",
        Architecture::Sparc64 => "sparc64",
        Architecture::Wasm32 => "wasm32",
        Architecture::Wasm64 => "wasm64",
    }
}

fn operating_system_name(value: OperatingSystem) -> &'static str {
    match value {
        OperatingSystem::Linux => "linux",
        OperatingSystem::Android => "android",
        OperatingSystem::Darwin => "darwin",
        OperatingSystem::MacOs => "mac_os",
        OperatingSystem::Ios => "ios",
        OperatingSystem::TvOs => "tv_os",
        OperatingSystem::WatchOs => "watch_os",
        OperatingSystem::Windows => "windows",
        OperatingSystem::FreeBsd => "free_bsd",
        OperatingSystem::NetBsd => "net_bsd",
        OperatingSystem::OpenBsd => "open_bsd",
        OperatingSystem::DragonFly => "dragon_fly",
        OperatingSystem::None => "none",
    }
}

fn environment_name(value: Environment) -> &'static str {
    match value {
        Environment::None => "none",
        Environment::Gnu => "gnu",
        Environment::GnuAbi64 => "gnu_abi64",
        Environment::Musl => "musl",
        Environment::Msvc => "msvc",
        Environment::Android => "android",
        Environment::Eabi => "eabi",
        Environment::Eabihf => "eabihf",
        Environment::Simulator => "simulator",
    }
}

fn object_format_name(value: ObjectFormat) -> &'static str {
    match value {
        ObjectFormat::Elf => "elf",
        ObjectFormat::MachO => "mach_o",
        ObjectFormat::Coff => "coff",
        ObjectFormat::Wasm => "wasm",
        ObjectFormat::Xcoff => "xcoff",
    }
}

fn endian_name(value: Endian) -> &'static str {
    match value {
        Endian::Little => "little",
        Endian::Big => "big",
    }
}

fn language_standard_name(value: LanguageStandard) -> &'static str {
    match value {
        LanguageStandard::C89 => "c89",
        LanguageStandard::C95 => "c95",
        LanguageStandard::C99 => "c99",
        LanguageStandard::C11 => "c11",
        LanguageStandard::C17 => "c17",
        LanguageStandard::C23 => "c23",
    }
}

fn extension_family_name(value: ExtensionFamily) -> &'static str {
    match value {
        ExtensionFamily::Strict => "strict",
        ExtensionFamily::Gnu => "gnu",
        ExtensionFamily::Clang => "clang",
        ExtensionFamily::Msvc => "msvc",
    }
}

fn compiler_family_name(value: CompilerFamily) -> &'static str {
    match value {
        CompilerFamily::Gcc => "gcc",
        CompilerFamily::Clang => "clang",
        CompilerFamily::AppleClang => "apple_clang",
        CompilerFamily::Msvc => "msvc",
    }
}

fn char_signedness_name(value: CharSignedness) -> &'static str {
    match value {
        CharSignedness::Signed => "signed",
        CharSignedness::Unsigned => "unsigned",
    }
}

fn signedness_name(value: Signedness) -> &'static str {
    match value {
        Signedness::Signed => "signed",
        Signedness::Unsigned => "unsigned",
    }
}

fn signed_representation_name(value: SignedIntegerRepresentation) -> &'static str {
    match value {
        SignedIntegerRepresentation::TwosComplement => "twos_complement",
        SignedIntegerRepresentation::OnesComplement => "ones_complement",
        SignedIntegerRepresentation::SignMagnitude => "sign_magnitude",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(storage_bits: u16, alignment_bits: u16) -> ScalarLayout {
        ScalarLayout {
            storage_bits,
            alignment_bits,
        }
    }

    fn integer(storage_bits: u16, alignment_bits: u16, signedness: Signedness) -> IntegerLayout {
        IntegerLayout {
            scalar: scalar(storage_bits, alignment_bits),
            signedness,
            representation: SignedIntegerRepresentation::TwosComplement,
        }
    }

    fn lp64_data_model() -> CDataModel {
        CDataModel {
            class: CDataModelClass::LP64,
            char_bit: 8,
            char_signedness: CharSignedness::Signed,
            signed_integer_representation: SignedIntegerRepresentation::TwosComplement,
            bool_layout: scalar(8, 8),
            char_layout: scalar(8, 8),
            short_layout: scalar(16, 16),
            int_layout: scalar(32, 32),
            long_layout: scalar(64, 64),
            long_long_layout: scalar(64, 64),
            int128_layout: Some(scalar(128, 128)),
            pointer_layout: scalar(64, 64),
            float_layout: FloatingLayout {
                scalar: scalar(32, 32),
                format: FloatingFormat::IeeeBinary32,
            },
            double_layout: FloatingLayout {
                scalar: scalar(64, 64),
                format: FloatingFormat::IeeeBinary64,
            },
            long_double_layout: FloatingLayout {
                scalar: scalar(128, 128),
                format: FloatingFormat::X87Extended80,
            },
            wchar_layout: integer(32, 32, Signedness::Signed),
            size_t_layout: integer(64, 64, Signedness::Unsigned),
            ptrdiff_t_layout: integer(64, 64, Signedness::Signed),
        }
    }

    fn compiler(target: &str) -> CompilerIdentity {
        CompilerIdentity::try_new(
            CompilerFamily::Gcc,
            "toolchains/gcc/bin/gcc",
            ContentFingerprint::derive(b"gcc executable"),
            ContentFingerprint::derive(b"gcc version output"),
            target,
            "13.2.0",
        )
        .expect("valid compiler identity")
    }

    fn lp64_parts() -> TargetSpecParts {
        TargetSpecParts {
            triple: "x86_64-unknown-linux-gnu".to_owned(),
            architecture: Architecture::X86_64,
            vendor: Vendor::try_new("unknown").expect("valid vendor"),
            operating_system: OperatingSystem::Linux,
            environment: Environment::Gnu,
            object_format: ObjectFormat::Elf,
            endian: Endian::Little,
            pointer_width: 64,
            c_data_model: lp64_data_model(),
            language_standard: LanguageStandard::C17,
            extension_profile: ExtensionProfile::new(
                ExtensionFamily::Gnu,
                [
                    ExtensionId::try_new("vector-types").expect("valid extension"),
                    ExtensionId::try_new("attributes").expect("valid extension"),
                ],
            ),
            compiler: compiler("x86_64-unknown-linux-gnu"),
            sysroot: Some(
                SysrootIdentity::try_new(
                    "toolchains/gcc/sysroot",
                    ContentFingerprint::derive(b"sysroot"),
                )
                .expect("valid sysroot"),
            ),
            abi_flags: vec![
                NormalizedCompilerArg::try_new("-m64").expect("valid argument"),
                NormalizedCompilerArg::try_new("-fshort-enums").expect("valid argument"),
                NormalizedCompilerArg::try_new("-m64").expect("valid repeated argument"),
            ],
        }
    }

    #[test]
    fn checked_target_is_deterministic_and_accepts_x87_storage_slot() {
        let first = TargetSpec::try_new(lp64_parts()).expect("valid target");
        let second = TargetSpec::try_new(lp64_parts()).expect("valid target");
        assert_eq!(first.fingerprint(), second.fingerprint());
        assert_eq!(
            first.c_data_model().long_double_layout.format,
            FloatingFormat::X87Extended80
        );
        assert_eq!(
            first
                .abi_flags()
                .iter()
                .map(NormalizedCompilerArg::as_str)
                .collect::<Vec<_>>(),
            ["-m64", "-fshort-enums", "-m64"]
        );
    }

    #[test]
    fn ordered_repeated_abi_flags_affect_fingerprint() {
        let original = TargetSpec::try_new(lp64_parts()).expect("valid target");
        let mut reordered = lp64_parts();
        reordered.abi_flags.swap(0, 1);
        let reordered = TargetSpec::try_new(reordered).expect("valid target");
        assert_ne!(original.fingerprint(), reordered.fingerprint());

        let mut deduplicated = lp64_parts();
        deduplicated.abi_flags.pop();
        let deduplicated = TargetSpec::try_new(deduplicated).expect("valid target");
        assert_ne!(original.fingerprint(), deduplicated.fingerprint());
    }

    #[test]
    fn canonical_x86_64_gnu_target_preserves_exact_known_compiler_aliases() {
        let canonical = TargetSpec::try_new(lp64_parts()).expect("canonical target");
        for reported in ["x86_64-linux-gnu", "x86_64-pc-linux-gnu"] {
            let mut alias_parts = lp64_parts();
            alias_parts.compiler = compiler(reported);
            let alias = TargetSpec::try_new(alias_parts).expect("known GNU alias");

            assert_eq!(alias.triple(), "x86_64-unknown-linux-gnu");
            assert_eq!(alias.compiler().reported_target(), reported);
            assert_ne!(alias.fingerprint(), canonical.fingerprint());
        }
    }

    #[test]
    fn compiler_target_alias_policy_rejects_reverse_and_unknown_mismatches() {
        assert!(!compiler_reported_target_matches(
            "x86_64-unknown-linux-gnu",
            "x86_64-linux-gnu"
        ));
        for reported in [
            "amd64-linux-gnu",
            "x86_64-redhat-linux-gnu",
            "aarch64-linux-gnu",
        ] {
            let mut parts = lp64_parts();
            parts.compiler = compiler(reported);
            let error = TargetSpec::try_new(parts).expect_err("unknown target mismatch");
            assert!(error.violations().iter().any(|violation| matches!(
                violation,
                TargetViolation::CompilerReportedTargetMismatch { .. }
            )));
        }
    }

    #[test]
    fn arm_gcc_generic_report_requires_an_exact_cortex_m4_base_pcs_profile() {
        let mut parts = lp64_parts();
        parts.triple = "thumbv7em-unknown-none-eabi".into();
        parts.architecture = Architecture::Arm;
        parts.operating_system = OperatingSystem::None;
        parts.environment = Environment::Eabi;
        parts.pointer_width = 32;
        parts.c_data_model.class = CDataModelClass::ILP32;
        parts.c_data_model.char_signedness = CharSignedness::Unsigned;
        parts.c_data_model.long_layout = scalar(32, 32);
        parts.c_data_model.pointer_layout = scalar(32, 32);
        parts.c_data_model.int128_layout = None;
        parts.c_data_model.long_double_layout = parts.c_data_model.double_layout.clone();
        parts.c_data_model.wchar_layout = integer(32, 32, Signedness::Unsigned);
        parts.c_data_model.size_t_layout = integer(32, 32, Signedness::Unsigned);
        parts.c_data_model.ptrdiff_t_layout = integer(32, 32, Signedness::Signed);
        parts.compiler = compiler("arm-none-eabi");
        let args = |values: &[&str]| {
            values
                .iter()
                .map(|flag| NormalizedCompilerArg::try_new(*flag).unwrap())
                .collect::<Vec<_>>()
        };
        let soft = ["-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=soft"];
        let softfp = [
            "-mcpu=cortex-m4",
            "-mthumb",
            "-mfpu=fpv4-sp-d16",
            "-mfloat-abi=softfp",
        ];
        let mut approved = Vec::new();
        for flags in [soft.as_slice(), softfp.as_slice()] {
            parts.abi_flags = args(flags);
            let target = TargetSpec::try_new(parts.clone()).unwrap();
            assert_eq!(target.compiler().reported_target(), "arm-none-eabi");
            assert_eq!(target.triple(), "thumbv7em-unknown-none-eabi");
            approved.push(target.fingerprint());
        }
        assert_ne!(approved[0], approved[1]);
        for flags in [
            &[][..],
            &["-mcpu=cortex-m7", "-mthumb", "-mfloat-abi=soft"],
            &[
                "-mcpu=cortex-m4",
                "-mthumb",
                "-mfpu=fpv4-sp-d16",
                "-mfloat-abi=hard",
            ],
            &[
                "-mcpu=cortex-m4",
                "-mthumb",
                "-mfloat-abi=soft",
                "-mbig-endian",
            ],
        ] {
            parts.abi_flags = args(flags);
            let error = TargetSpec::try_new(parts.clone()).unwrap_err();
            assert!(error.violations().iter().any(|violation| matches!(
                violation,
                TargetViolation::CompilerReportedTargetMismatch { .. }
            )));
        }
    }

    #[test]
    fn extension_profile_is_sorted_and_unique() {
        let profile = ExtensionProfile::new(
            ExtensionFamily::Gnu,
            [
                ExtensionId::try_new("z").expect("valid extension"),
                ExtensionId::try_new("a").expect("valid extension"),
                ExtensionId::try_new("z").expect("valid extension"),
            ],
        );
        assert_eq!(
            profile
                .enabled
                .iter()
                .map(ExtensionId::as_str)
                .collect::<Vec<_>>(),
            ["a", "z"]
        );
    }

    #[test]
    fn reports_independent_target_and_data_model_mismatches() {
        let mut parts = lp64_parts();
        parts.architecture = Architecture::Aarch64;
        parts.pointer_width = 32;
        parts.c_data_model.long_layout.storage_bits = 32;
        let error = TargetSpec::try_new(parts).expect_err("invalid target");
        assert!(error.violations().iter().any(|violation| matches!(
            violation,
            TargetViolation::TripleArchitectureMismatch { .. }
        )));
        assert!(error.violations().iter().any(|violation| matches!(
            violation,
            TargetViolation::TriplePointerWidthMismatch { .. }
        )));
        assert!(error.violations().iter().any(|violation| matches!(
            violation,
            TargetViolation::DataModelClassMismatch { field: "long", .. }
        )));
    }

    #[test]
    fn checked_wire_path_rejects_stale_fingerprint() {
        let parts = lp64_parts();
        let unrelated = TargetFingerprint::derive(b"not this target");
        let error = TargetSpec::try_from_parts_with_fingerprint(parts, unrelated)
            .expect_err("stale fingerprint");
        assert!(error.violations().iter().any(|violation| matches!(
            violation,
            TargetViolation::TargetFingerprintMismatch { .. }
        )));
    }

    #[test]
    fn logical_identities_reject_absolute_and_parent_paths() {
        let content = ContentFingerprint::derive(b"identity");
        assert!(SysrootIdentity::try_new("/usr", content).is_err());
        assert!(SysrootIdentity::try_new("toolchain/../usr", content).is_err());
        assert!(CompilerIdentity::try_new(
            CompilerFamily::Gcc,
            "C:\\gcc.exe",
            content,
            content,
            "x86_64-unknown-linux-gnu",
            "13.2.0",
        )
        .is_err());
    }
}
