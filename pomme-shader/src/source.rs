//! Read-only access to a pack's files: a folder, or files held in memory,
//! with loading limits. Zipped packs arrive with pack selection.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::diagnostic::{Diagnostic, Span};

/// The most files a pack may hold.
const MAX_FILES: usize = 10_000;
/// The largest file a pack may hold.
const MAX_FILE: u64 = 64 << 20;

/// Why a file could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadError {
    Missing,
    /// The pack holds the file under this path, which differs only by case.
    CaseMismatch(String),
    /// The path leaves the pack or is malformed.
    NotAllowed(&'static str),
    TooLarge(u64),
    Unreadable,
}

impl ReadError {
    /// The diagnostic for reading `path`, referenced at `span`.
    pub fn diagnostic(&self, path: &str, span: Option<Span>) -> Diagnostic {
        match self {
            Self::Missing => {
                Diagnostic::new("E0109", format!("the pack has no file `{path}`")).at(span)
            }
            Self::CaseMismatch(actual) => Diagnostic::new(
                "E0104",
                format!("`{path}` differs only by case from the pack's file `{actual}`"),
            )
            .at(span)
            .help(format!("write `{actual}`")),
            Self::NotAllowed(why) => {
                Diagnostic::new("E0112", format!("path `{path}` is not allowed: {why}")).at(span)
            }
            Self::TooLarge(limit) => Diagnostic::new(
                "E0703",
                format!("`{path}` is larger than {} MiB", limit >> 20),
            )
            .at(span),
            Self::Unreadable => {
                Diagnostic::new("E0109", format!("`{path}` cannot be read")).at(span)
            }
        }
    }
}

/// A pack's files. Implementations are read-only and usable from worker
/// threads.
pub trait PackSource: Send + Sync {
    /// Every file, as a sorted pack-relative path with `/` separators.
    fn files(&self) -> &[String];

    /// The bytes of `path`, which [`PackSource::files`] lists.
    fn read_listed(&self, path: &str) -> Result<Vec<u8>, ReadError>;
}

impl dyn PackSource + '_ {
    /// The bytes of `path`, which must stay inside the pack.
    pub fn read(&self, path: &str) -> Result<Vec<u8>, ReadError> {
        check_path(path)?;
        let files = self.files();
        if files.binary_search_by(|f| f.as_str().cmp(path)).is_ok() {
            return self.read_listed(path);
        }
        match files.iter().find(|f| f.eq_ignore_ascii_case(path)) {
            Some(actual) => Err(ReadError::CaseMismatch(actual.clone())),
            None => Err(ReadError::Missing),
        }
    }

    /// `path` as UTF-8 text.
    pub fn read_text(&self, path: &str) -> Result<String, ReadError> {
        String::from_utf8(self.read(path)?).map_err(|_| ReadError::Unreadable)
    }

    /// Whether `path` exists with exactly this case.
    pub fn contains(&self, path: &str) -> bool {
        self.files()
            .binary_search_by(|f| f.as_str().cmp(path))
            .is_ok()
    }
}

/// Whether `path` is relative, `/`-separated, without `..` and without a
/// drive letter.
pub fn check_path(path: &str) -> Result<(), ReadError> {
    if path.is_empty() {
        return Err(ReadError::NotAllowed("it is empty"));
    }
    if path.starts_with('/') {
        return Err(ReadError::NotAllowed("it starts with `/`"));
    }
    if path.contains('\\') {
        return Err(ReadError::NotAllowed("it contains `\\`; use `/`"));
    }
    if path.contains(':') || path.contains('\0') {
        return Err(ReadError::NotAllowed("it contains a drive letter or `:`"));
    }
    if path
        .split('/')
        .any(|part| part == ".." || part == "." || part.is_empty())
    {
        return Err(ReadError::NotAllowed(
            "it contains an empty, `.` or `..` segment",
        ));
    }
    Ok(())
}

/// A pack folder. Symbolic links must not lead outside it.
pub struct FolderSource {
    root: PathBuf,
    files: Vec<String>,
}

impl FolderSource {
    /// Open a folder and validate its file tree.
    pub fn open(path: &Path) -> Result<Self, Diagnostic> {
        let root = path.canonicalize().map_err(|_| {
            Diagnostic::new("E0109", format!("`{}` cannot be opened", path.display()))
        })?;
        let mut files = Vec::new();
        let mut visited = BTreeSet::new();
        walk(&root, &root, "", &mut files, &mut visited)?;
        files.sort();
        Ok(Self { root, files })
    }
}

/// Lists the files below `dir`, skipping hidden entries such as `.pomme`.
fn walk(
    root: &Path,
    dir: &Path,
    prefix: &str,
    files: &mut Vec<String>,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<(), Diagnostic> {
    let too_many = || {
        Diagnostic::new(
            "E0703",
            format!("the pack folder holds more than {MAX_FILES} files"),
        )
    };
    if !visited.insert(dir.to_path_buf()) {
        return Err(Diagnostic::new(
            "E0703",
            format!("a symbolic link under `{prefix}` loops back into the pack"),
        ));
    }
    if visited.len() > MAX_FILES {
        return Err(too_many());
    }
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|_| Diagnostic::new("E0109", format!("`{prefix}` cannot be listed")))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| Diagnostic::new("E0109", format!("`{prefix}` cannot be listed")))?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let relative = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        check_path(&relative).map_err(|e| e.diagnostic(&relative, None))?;
        let target = entry
            .path()
            .canonicalize()
            .map_err(|_| ReadError::Unreadable.diagnostic(&relative, None))?;
        if !target.starts_with(root) {
            return Err(
                ReadError::NotAllowed("a symbolic link leads outside the pack")
                    .diagnostic(&relative, None),
            );
        }
        if target.is_dir() {
            walk(root, &target, &relative, files, visited)?;
        } else if target.is_file() {
            files.push(relative);
        }
        if files.len() > MAX_FILES {
            return Err(too_many());
        }
    }
    Ok(())
}

impl PackSource for FolderSource {
    fn files(&self) -> &[String] {
        &self.files
    }

    fn read_listed(&self, path: &str) -> Result<Vec<u8>, ReadError> {
        let target = self
            .root
            .join(path)
            .canonicalize()
            .map_err(|_| ReadError::Unreadable)?;
        if !target.starts_with(&self.root) {
            return Err(ReadError::NotAllowed(
                "a symbolic link leads outside the pack",
            ));
        }
        let file = std::fs::File::open(&target).map_err(|_| ReadError::Unreadable)?;
        let mut bytes = Vec::new();
        file.take(MAX_FILE + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| ReadError::Unreadable)?;
        if bytes.len() as u64 > MAX_FILE {
            return Err(ReadError::TooLarge(MAX_FILE));
        }
        Ok(bytes)
    }
}

/// Files held in memory, such as packs tests build.
pub struct MemorySource {
    files: Vec<String>,
    contents: BTreeMap<String, Vec<u8>>,
}

impl MemorySource {
    /// Checks every path.
    pub fn new(contents: BTreeMap<String, Vec<u8>>) -> Result<Self, Diagnostic> {
        for path in contents.keys() {
            check_path(path).map_err(|e| e.diagnostic(path, None))?;
        }
        Ok(Self {
            files: contents.keys().cloned().collect(),
            contents,
        })
    }
}

impl PackSource for MemorySource {
    fn files(&self) -> &[String] {
        &self.files
    }

    fn read_listed(&self, path: &str) -> Result<Vec<u8>, ReadError> {
        self.contents.get(path).cloned().ok_or(ReadError::Missing)
    }
}
