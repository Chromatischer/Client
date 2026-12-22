//! A pack's `shaders/` tree, read from a folder or straight out of its zip.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// The most files a pack's zip or folder may hold.
const MAX_FILES: usize = 10_000;
/// The largest file a pack may hold.
const MAX_FILE: u64 = 64 << 20;
/// The most a zipped pack's `shaders/` may hold, unpacked.
const MAX_TOTAL: u64 = 256 << 20;

pub enum PackSource {
    /// The pack folder's `shaders/` directory.
    Dir(PathBuf),
    /// Every file under the zip's `shaders/`, keyed by its path below it.
    Zip(HashMap<String, Vec<u8>>),
}

#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("no shaders/ folder")]
    NoShaders,
    #[error("{0}")]
    TooLarge(String),
}

impl PackSource {
    pub fn open(path: &Path) -> Result<Self, SourceError> {
        if path.is_dir() {
            let shaders = path.join("shaders");
            return if shaders.is_dir() {
                Ok(Self::Dir(shaders))
            } else {
                Err(SourceError::NoShaders)
            };
        }
        let mut archive = zip::ZipArchive::new(std::fs::File::open(path)?)?;
        if archive.len() > MAX_FILES {
            return Err(SourceError::TooLarge(format!(
                "the zip has {} entries; a pack has at most {MAX_FILES}",
                archive.len()
            )));
        }
        // Some zips nest the pack in a folder: take the shallowest `shaders/`.
        let prefix = (0..archive.len())
            .filter_map(|i| {
                let name = archive.name_for_index(i)?.ok()?;
                // A whole `shaders` segment, not the end of `sildurs_shaders/`.
                let at = name
                    .match_indices("shaders/")
                    .map(|(at, _)| at)
                    .find(|&at| at == 0 || name[..at].ends_with('/'))?;
                Some(name[..at + "shaders/".len()].to_owned())
            })
            .min_by_key(|p| p.len())
            .ok_or(SourceError::NoShaders)?;
        let mut files = HashMap::new();
        let mut total = 0;
        for i in 0..archive.len() {
            let mut file = archive.by_index(i)?;
            let name = file.name()?;
            let Some(rel) = name.strip_prefix(&prefix).map(str::to_owned) else {
                continue;
            };
            if file.is_dir() || rel.is_empty() {
                continue;
            }
            // The entry's declared size isn't trusted for the allocation.
            let mut bytes = Vec::new();
            (&mut file).take(MAX_FILE + 1).read_to_end(&mut bytes)?;
            total += bytes.len() as u64;
            if bytes.len() as u64 > MAX_FILE {
                return Err(SourceError::TooLarge(format!(
                    "`{rel}` is larger than {} MiB",
                    MAX_FILE >> 20
                )));
            }
            if total > MAX_TOTAL {
                return Err(SourceError::TooLarge(format!(
                    "the pack's shaders are larger than {} MiB",
                    MAX_TOTAL >> 20
                )));
            }
            files.insert(rel, bytes);
        }
        Ok(Self::Zip(files))
    }

    /// The file at `path`, relative to `shaders/` with `/` separators.
    pub fn read(&self, path: &str) -> Option<String> {
        let bytes = self.bytes(path)?;
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn bytes(&self, path: &str) -> Option<Cow<'_, [u8]>> {
        match self {
            Self::Dir(root) => {
                let path = root.join(inside(path)?);
                if std::fs::metadata(&path).ok()?.len() > MAX_FILE {
                    return None;
                }
                std::fs::read(path).ok().map(Cow::Owned)
            }
            Self::Zip(files) => files.get(path).map(|b| Cow::Borrowed(&b[..])),
        }
    }

    /// The binary file at `path`, as [`PackSource::read`] finds it, unless a
    /// symlink takes it out of the pack.
    pub fn read_binary(&self, path: &str) -> Option<Cow<'_, [u8]>> {
        if let Self::Dir(root) = self {
            let real = std::fs::canonicalize(root.join(inside(path)?)).ok()?;
            if !real.starts_with(std::fs::canonicalize(root).ok()?) {
                return None;
            }
        }
        self.bytes(path)
    }

    /// Every file's path, relative to `shaders/`, sorted.
    pub fn files(&self) -> Vec<String> {
        let mut files = match self {
            Self::Dir(root) => {
                let mut files = Vec::new();
                let mut dirs = vec![root.clone()];
                // Each folder once, however symlinks lead back to it.
                let mut seen = HashSet::new();
                'walk: while let Some(dir) = dirs.pop() {
                    if seen.len() >= MAX_FILES {
                        break;
                    }
                    if !std::fs::canonicalize(&dir).is_ok_and(|real| seen.insert(real)) {
                        continue;
                    }
                    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                        if files.len() >= MAX_FILES {
                            break 'walk;
                        }
                        let path = entry.path();
                        if path.is_dir() {
                            dirs.push(path);
                        } else if let Ok(rel) = path.strip_prefix(root) {
                            files.push(rel.to_string_lossy().replace('\\', "/"));
                        }
                    }
                }
                files
            }
            Self::Zip(files) => files.keys().cloned().collect(),
        };
        files.sort_unstable();
        files
    }

    pub fn exists(&self, path: &str) -> bool {
        match self {
            Self::Dir(root) => inside(path).is_some_and(|p| root.join(p).is_file()),
            Self::Zip(files) => files.contains_key(path),
        }
    }

    pub fn has_folder(&self, path: &str) -> bool {
        match self {
            Self::Dir(root) => inside(path).is_some_and(|p| root.join(p).is_dir()),
            Self::Zip(files) => {
                let prefix = format!("{path}/");
                files.keys().any(|f| f.starts_with(&prefix))
            }
        }
    }
}

/// `path` if it stays inside the pack: plain names only, so no `..`, root
/// or drive (`C:`) can take a join outside it.
fn inside(path: &str) -> Option<&Path> {
    let path = Path::new(path);
    path.components()
        .all(|c| matches!(c, Component::Normal(_)))
        .then_some(path)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn nested_zip_shaders_folder() {
        let path = std::env::temp_dir().join(format!("pomme_pack_{}.zip", std::process::id()));
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        for name in [
            "sildurs_shaders/readme.txt",
            "sildurs_shaders/shaders/final.fsh",
        ] {
            zip.start_file(name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(b"x").unwrap();
        }
        zip.finish().unwrap();
        let source = PackSource::open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(source.unwrap().exists("final.fsh"));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_loops_list_once() {
        let root = std::env::temp_dir().join(format!("pomme_pack_loop_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("shaders/lib")).unwrap();
        std::fs::write(root.join("shaders/final.fsh"), "x").unwrap();
        std::os::unix::fs::symlink(root.join("shaders"), root.join("shaders/lib/loop")).unwrap();
        let files = PackSource::open(&root).unwrap().files();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(files, ["final.fsh"]);
    }

    #[cfg(unix)]
    #[test]
    fn binary_files_stay_inside_the_pack() {
        let root = std::env::temp_dir().join(format!("pomme_pack_link_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("shaders")).unwrap();
        std::fs::write(root.join("outside.png"), "x").unwrap();
        std::fs::write(root.join("shaders/own.png"), "x").unwrap();
        std::os::unix::fs::symlink("own.png", root.join("shaders/alias.png")).unwrap();
        std::os::unix::fs::symlink("../outside.png", root.join("shaders/link.png")).unwrap();
        let source = PackSource::open(&root).unwrap();
        let read = ["own.png", "alias.png", "link.png", "../outside.png"]
            .map(|path| source.read_binary(path).is_some());
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(read, [true, true, false, false]);
    }

    #[test]
    fn paths_stay_inside_the_pack() {
        assert!(inside("world0/composite.fsh").is_some());
        assert!(inside("../outside.glsl").is_none());
        assert!(inside("/etc/passwd").is_none());
        // Only a drive on Windows; elsewhere `C:` is a plain folder name.
        #[cfg(windows)]
        assert!(inside("C:/Windows/win.ini").is_none());
    }
}
