//! Shader packs' pipeline caches on disk: what the driver's pipeline cache
//! held after a pack's last build, so activating the pack again, or after a
//! restart, makes its pipelines from the cache rather than compiling them.
//!
//! Each pack has one file, and an Iris pack one per dimension, so the files
//! stay as many as the packs used. A file holds the key it was saved under:
//! this client build, the GPU and driver, the pack's files and options and
//! the dimension. A file whose key differs is ignored and overwritten by
//! the next save, so stale pipelines don't pile up. Vulkan keys each cached
//! pipeline by everything that made it, so the key keeps the files small
//! and fresh; what keeps a foreign cache from the driver is the device
//! check, here and in [`backend::PipelineCache::new`].

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::{fs, io};

use sha2::{Digest, Sha256};

use super::rhi::backend;

const MAGIC: &[u8; 8] = b"POMMEPC1";
/// The magic, the key, the payload's length and its digest.
const HEADER: usize = 8 + 32 + 8 + 32;
/// How deep a pack folder is read for its key.
const MAX_DEPTH: u32 = 16;

/// One pack's cache file and the key what it holds must have been saved
/// under.
#[derive(Debug)]
pub struct CacheFile {
    path: PathBuf,
    key: [u8; 32],
}

impl CacheFile {
    /// The file in `dir` for the pack at `pack` (a folder or a zip) built
    /// for `dimension`. Reads the pack's files, and an Iris pack's options
    /// file beside it, for the key.
    pub fn new(
        dir: &Path,
        pack: &Path,
        dimension: Option<&str>,
        device: &backend::DeviceIdentity,
    ) -> io::Result<Self> {
        let name = pack
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut key = Sha256::new();
        key.update(client_build().as_bytes());
        key.update(device.vendor_id.to_le_bytes());
        key.update(device.device_id.to_le_bytes());
        key.update(device.driver_version.to_le_bytes());
        key.update(device.pipeline_cache_uuid);
        field(&mut key, dimension.unwrap_or_default().as_bytes());
        hash_tree(&mut key, pack, "", 0)?;
        // An Iris pack's option values, saved as OptiFine does.
        match fs::read(pack.with_file_name(format!("{name}.txt"))) {
            Ok(options) => field(&mut key, &options),
            Err(e) if e.kind() == io::ErrorKind::NotFound => field(&mut key, b""),
            Err(e) => return Err(e),
        }
        let file = match dimension {
            Some(dimension) => format!("{name}.{}.vkcache", file_safe(dimension)),
            None => format!("{name}.vkcache"),
        };
        Ok(Self {
            path: dir.join(file_safe(&file)),
            key: key.finalize().into(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What the file holds if it was saved under this key and is whole;
    /// nothing otherwise.
    pub fn load(&self) -> Vec<u8> {
        let Ok(data) = fs::read(&self.path) else {
            return Vec::new();
        };
        match self.payload(&data) {
            Some(payload) => payload.to_vec(),
            None => {
                tracing::debug!("Ignoring {}: saved for another key", self.path.display());
                Vec::new()
            }
        }
    }

    fn payload<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        let (header, payload) = data.split_at_checked(HEADER)?;
        let length = u64::from_le_bytes(header[40..48].try_into().ok()?);
        (header[..8] == *MAGIC
            && header[8..40] == self.key
            && length == payload.len() as u64
            && header[48..] == *Sha256::digest(payload))
        .then_some(payload)
    }

    /// Writes `payload` under this key, by way of a temporary file so a
    /// crash leaves the old file or the new one, never half of one.
    pub fn save(&self, payload: &[u8]) -> io::Result<()> {
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir)?;
        }
        let mut data = Vec::with_capacity(HEADER + payload.len());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&self.key);
        data.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        data.extend_from_slice(&Sha256::digest(payload));
        data.extend_from_slice(payload);
        let partial = self.path.with_extension("partial");
        fs::write(&partial, &data)?;
        fs::rename(&partial, &self.path)
    }
}

/// Adds `bytes` to `key` with their length first, so fields can't run into
/// each other.
fn field(key: &mut Sha256, bytes: &[u8]) {
    key.update((bytes.len() as u64).to_le_bytes());
    key.update(bytes);
}

/// Adds the file at `path`, or every file below the folder at `path` in
/// name order, with its path relative to the pack.
fn hash_tree(key: &mut Sha256, path: &Path, relative: &str, depth: u32) -> io::Result<()> {
    if !fs::metadata(path)?.is_dir() {
        field(key, relative.as_bytes());
        field(key, &fs::read(path)?);
        return Ok(());
    }
    if depth >= MAX_DEPTH {
        return Ok(());
    }
    let mut entries: Vec<_> = fs::read_dir(path)?
        .map(|entry| entry.map(|e| e.file_name()))
        .collect::<io::Result<_>>()?;
    entries.sort();
    for name in entries {
        let name = name.to_string_lossy();
        hash_tree(
            key,
            &path.join(&*name),
            &format!("{relative}/{name}"),
            depth + 1,
        )?;
    }
    Ok(())
}

/// This build of the client: its release, and the executable's size and
/// time, which change with every build.
fn client_build() -> &'static str {
    static BUILD: OnceLock<String> = OnceLock::new();
    BUILD.get_or_init(|| {
        let release = option_env!("POMME_RELEASE").unwrap_or(env!("CARGO_PKG_VERSION"));
        let executable = std::env::current_exe()
            .and_then(fs::metadata)
            .map(|m| {
                let modified = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .unwrap_or_default();
                format!("{} {}", m.len(), modified.as_nanos())
            })
            .unwrap_or_default();
        format!("{release} {executable}")
    })
}

/// `name` with what a file name can't hold replaced.
fn file_safe(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEVICE: backend::DeviceIdentity = backend::DeviceIdentity {
        vendor_id: 0x10de,
        device_id: 0x2504,
        driver_version: 7,
        pipeline_cache_uuid: [3; 16],
    };

    fn pack(dir: &Path) -> PathBuf {
        let pack = dir.join("packs").join("my pack");
        fs::create_dir_all(pack.join("src")).unwrap();
        fs::write(pack.join("pomme-shader.toml"), "name = 1").unwrap();
        fs::write(pack.join("src/main.wgsl"), "fn main() {}").unwrap();
        pack
    }

    fn file(dir: &Path, pack: &Path, dimension: Option<&str>) -> CacheFile {
        CacheFile::new(&dir.join("cache"), pack, dimension, &DEVICE).unwrap()
    }

    #[test]
    fn a_saved_cache_loads_under_its_key_alone() {
        let dir = tempfile::tempdir().unwrap();
        let pack = pack(dir.path());
        let cache = file(dir.path(), &pack, None);
        assert!(cache.path().ends_with("cache/my_pack.vkcache"));
        assert!(cache.load().is_empty());
        cache.save(b"pipelines").unwrap();
        assert_eq!(file(dir.path(), &pack, None).load(), b"pipelines");

        let other_device = backend::DeviceIdentity {
            driver_version: 8,
            ..DEVICE
        };
        let moved = CacheFile::new(&dir.path().join("cache"), &pack, None, &other_device).unwrap();
        assert_eq!(moved.path(), cache.path());
        assert!(moved.load().is_empty(), "a driver update discards it");

        fs::write(pack.join("src/main.wgsl"), "fn main() { }").unwrap();
        assert!(file(dir.path(), &pack, None).load().is_empty(), "an edit");
    }

    #[test]
    fn options_and_dimensions_key_their_own_caches() {
        let dir = tempfile::tempdir().unwrap();
        let pack = pack(dir.path());
        let overworld = file(dir.path(), &pack, Some("minecraft:overworld"));
        let nether = file(dir.path(), &pack, Some("minecraft:the_nether"));
        assert_ne!(overworld.path(), nether.path());
        overworld.save(b"overworld").unwrap();
        nether.save(b"nether").unwrap();
        assert_eq!(overworld.load(), b"overworld");

        fs::write(dir.path().join("packs/my pack.txt"), "SHADOWS=false").unwrap();
        let changed = file(dir.path(), &pack, Some("minecraft:overworld"));
        assert!(changed.load().is_empty(), "changed options");
    }

    #[test]
    fn a_damaged_file_loads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let pack = pack(dir.path());
        let cache = file(dir.path(), &pack, None);
        cache.save(b"pipelines").unwrap();
        let mut data = fs::read(cache.path()).unwrap();
        *data.last_mut().unwrap() ^= 1;
        fs::write(cache.path(), &data).unwrap();
        assert!(cache.load().is_empty(), "a flipped bit");
        fs::write(cache.path(), &data[..HEADER + 3]).unwrap();
        assert!(cache.load().is_empty(), "a truncated file");
        fs::write(cache.path(), b"POMMEPC1").unwrap();
        assert!(cache.load().is_empty(), "a header cut short");
    }

    #[test]
    fn a_zipped_pack_keys_by_its_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let zip = dir.path().join("Pack v1.zip");
        fs::write(&zip, b"PK one").unwrap();
        let cache = file(dir.path(), &zip, Some("minecraft:the_end"));
        assert!(
            cache
                .path()
                .ends_with("cache/Pack_v1.zip.minecraft_the_end.vkcache")
        );
        cache.save(b"x").unwrap();
        fs::write(&zip, b"PK two").unwrap();
        assert!(
            file(dir.path(), &zip, Some("minecraft:the_end"))
                .load()
                .is_empty()
        );
    }
}
