//! Shader packs' pipeline caches on disk: what the driver's pipeline cache
//! held after a pack's last build, so activating the pack again, or after a
//! restart, makes its pipelines from the cache rather than compiling them.
//!
//! Each pack has one file, and an Iris pack one per dimension, so the files
//! stay as many as the packs used; the folder is pruned to [`MAX_DIR_BYTES`].
//! A file holds the key it was saved under: this client build, the GPU and
//! driver, the pack's files and options and the dimension. A file whose key
//! differs is ignored and overwritten by the next save, so stale pipelines
//! don't pile up. Vulkan keys each cached pipeline by everything that made
//! it, so the key keeps the files small and fresh; what keeps a foreign
//! cache from the driver is the device check, here and in
//! [`backend::PipelineCache::new`].
//!
//! Packs are untrusted: reading one for its key follows no links, skips
//! hidden entries and anything but regular files, and stops at
//! [`MAX_FILES`] files or [`MAX_PACK_BYTES`] bytes. A pack past a bound is
//! built without a cache, not refused.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use sha2::{Digest, Sha256};

use super::rhi::backend;

const MAGIC: &[u8; 8] = b"POMMEPC1";
/// The magic, the key, the payload's length and its digest.
const HEADER: usize = 8 + 32 + 8 + 32;
/// How deep a pack folder is read for its key.
const MAX_DEPTH: u32 = 16;
/// How many files of a pack, and how many bytes of them and its options
/// file, are read for its key.
const MAX_FILES: usize = 10_000;
const MAX_PACK_BYTES: u64 = 256 << 20;
/// The largest cache file loaded.
const MAX_FILE_BYTES: u64 = 128 << 20;
/// What the cache folder is pruned to, oldest files first.
const MAX_DIR_BYTES: u64 = 512 << 20;
const EXTENSION: &str = "vkcache";
/// How much of a pack's name its file name keeps.
const NAME_PREFIX: usize = 48;

/// One pack's cache file and the key what it holds must have been saved
/// under.
#[derive(Debug)]
pub struct CacheFile {
    path: PathBuf,
    key: [u8; 32],
}

impl CacheFile {
    /// The file in `dir` for the pack at `pack` (a folder or a zip): an Iris
    /// pack built for `dimension`, or a native pack with none. Reads the
    /// pack's files, and an Iris pack's options file beside it, for the
    /// key, until `cancel` is set. A pack past a bound gives an error: it
    /// builds without a cache.
    pub fn new(
        dir: &Path,
        pack: &Path,
        dimension: Option<&str>,
        device: &backend::DeviceIdentity,
        cancel: &AtomicBool,
    ) -> io::Result<Self> {
        let name = pack.file_name().unwrap_or_default();
        let mut key = Sha256::new();
        field(&mut key, client_build().as_bytes());
        key.update(device.vendor_id.to_le_bytes());
        key.update(device.device_id.to_le_bytes());
        key.update(device.driver_version.to_le_bytes());
        key.update(device.pipeline_cache_uuid);
        let slot = slot(name, dimension);
        key.update(slot);
        let mut budget = Budget {
            files: 0,
            bytes: 0,
            cancel,
        };
        // The pack itself, which may be a link the player made; nothing
        // inside it is followed.
        if fs::metadata(pack)?.is_dir() {
            hash_folder(&mut key, &mut budget, pack, Path::new(""), 0)?;
        } else {
            hash_file(&mut key, &mut budget, pack)?;
        }
        // An Iris pack's option values, saved beside it as OptiFine does.
        let mut options = pack.as_os_str().to_owned();
        options.push(".txt");
        let options = PathBuf::from(options);
        match fs::symlink_metadata(&options) {
            Ok(meta) if meta.is_file() => hash_file(&mut key, &mut budget, &options)?,
            Ok(_) => field(&mut key, b"not a file"),
            Err(e) if e.kind() == io::ErrorKind::NotFound => field(&mut key, b""),
            Err(e) => return Err(e),
        }
        Ok(Self {
            path: dir.join(file_name(name, dimension)),
            key: key.finalize().into(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What the file holds if it was saved under this key and is whole;
    /// nothing otherwise.
    pub fn load(&self) -> Vec<u8> {
        match self.read() {
            Ok(Some(payload)) => payload,
            Ok(None) => {
                tracing::debug!("Ignoring {}: saved for another key", self.path.display());
                Vec::new()
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                tracing::warn!("Cannot read {}: {e}", self.path.display());
                Vec::new()
            }
        }
    }

    /// The payload, read only once the header says it is this key's and
    /// the file is no bigger than a cache file can be.
    fn read(&self) -> io::Result<Option<Vec<u8>>> {
        let mut file = File::open(&self.path)?;
        let size = file.metadata()?.len();
        if !(HEADER as u64..=MAX_FILE_BYTES).contains(&size) {
            return Ok(None);
        }
        let mut header = [0; HEADER];
        file.read_exact(&mut header)?;
        let length = u64::from_le_bytes(header[40..48].try_into().expect("8 bytes"));
        if header[..8] != *MAGIC || header[8..40] != self.key || length != size - HEADER as u64 {
            return Ok(None);
        }
        let mut payload = Vec::with_capacity(length as usize);
        file.take(length).read_to_end(&mut payload)?;
        Ok(
            (payload.len() as u64 == length && header[48..] == *Sha256::digest(&payload))
                .then_some(payload),
        )
    }

    /// Writes `payload` under this key through a temporary file of its own,
    /// so a crash or another client saving the same pack leaves one whole
    /// file, then prunes the folder.
    pub fn save(&self, payload: &[u8]) -> io::Result<()> {
        let dir = self.path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(dir)?;
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        file.write_all(MAGIC)?;
        file.write_all(&self.key)?;
        file.write_all(&(payload.len() as u64).to_le_bytes())?;
        file.write_all(&Sha256::digest(payload))?;
        file.write_all(payload)?;
        file.persist(&self.path).map_err(|e| e.error)?;
        // The cache is saved; a folder that can't be pruned now is next time.
        if let Err(e) = prune(dir, &self.path, MAX_DIR_BYTES) {
            tracing::warn!("Cannot prune {}: {e}", dir.display());
        }
        Ok(())
    }
}

/// Deletes the oldest cache files in `dir` but `keep` until they all take
/// at most `limit` bytes.
/// Another client may save or prune the same folder at once, so a file
/// that is gone, or can't be deleted, is passed over.
fn prune(dir: &Path, keep: &Path, limit: u64) -> io::Result<()> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension() != Some(OsStr::new(EXTENSION)) {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if meta.is_file() {
            files.push((meta.modified()?, meta.len(), path));
        }
    }
    let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
    files.sort();
    for (_, len, path) in files {
        if total <= limit {
            break;
        }
        if path == keep {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => total -= len,
            Err(e) if e.kind() == io::ErrorKind::NotFound => total -= len,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The file name of a pack's cache: a readable prefix of the pack's name
/// and a hash of its whole name and dimension, short and safe on every
/// file system.
fn file_name(name: &OsStr, dimension: Option<&str>) -> String {
    let prefix: String = name
        .to_string_lossy()
        .trim_start_matches('.')
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(NAME_PREFIX)
        .collect();
    let slot = slot(name, dimension);
    let id = u64::from_le_bytes(slot[..8].try_into().expect("8 bytes"));
    format!("{prefix}-{id:016x}.{EXTENSION}")
}

/// Which cache a pack's name and dimension (none for a native pack) have:
/// different names and kinds get different files, whatever their
/// characters.
fn slot(name: &OsStr, dimension: Option<&str>) -> [u8; 32] {
    let mut slot = Sha256::new();
    field(&mut slot, name.as_encoded_bytes());
    match dimension {
        Some(dimension) => {
            slot.update([1]);
            field(&mut slot, dimension.as_bytes());
        }
        None => slot.update([0]),
    }
    slot.finalize().into()
}

/// Adds `bytes` to `key` with their length first, so fields can't run into
/// each other.
fn field(key: &mut Sha256, bytes: &[u8]) {
    key.update((bytes.len() as u64).to_le_bytes());
    key.update(bytes);
}

/// What reading a pack for its key may still take.
struct Budget<'a> {
    files: usize,
    bytes: u64,
    cancel: &'a AtomicBool,
}

fn too_big(what: &str) -> io::Error {
    io::Error::other(format!("the pack has too many {what} to key a cache by"))
}

/// Adds the regular files below the folder at `path`, in name order, each
/// with its path below the pack; links, hidden entries and anything else
/// are left out.
fn hash_folder(
    key: &mut Sha256,
    budget: &mut Budget<'_>,
    path: &Path,
    relative: &Path,
    depth: u32,
) -> io::Result<()> {
    if depth >= MAX_DEPTH {
        return Err(too_big("folder levels"));
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(path)? {
        let name = entry?.file_name();
        if !name.as_encoded_bytes().starts_with(b".") {
            entries.push(name);
        }
    }
    entries.sort();
    for name in entries {
        let path = path.join(&name);
        let relative = relative.join(&name);
        let meta = fs::symlink_metadata(&path)?;
        if meta.is_dir() {
            hash_folder(key, budget, &path, &relative, depth + 1)?;
        } else if meta.is_file() {
            field(key, relative.as_os_str().as_encoded_bytes());
            hash_file(key, budget, &path)?;
        }
    }
    Ok(())
}

/// Adds the regular file at `path`, read in chunks within `budget`.
fn hash_file(key: &mut Sha256, budget: &mut Budget<'_>, path: &Path) -> io::Result<()> {
    if budget.cancel.load(Ordering::Relaxed) {
        return Err(io::Error::other("cancelled"));
    }
    budget.files += 1;
    if budget.files > MAX_FILES {
        return Err(too_big("files"));
    }
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    budget.bytes += size;
    if budget.bytes > MAX_PACK_BYTES {
        return Err(too_big("bytes"));
    }
    key.update(size.to_le_bytes());
    let mut buffer = [0; 64 << 10];
    let mut left = size;
    while left > 0 {
        let chunk = left.min(buffer.len() as u64) as usize;
        let read = file.read(&mut buffer[..chunk])?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        key.update(&buffer[..read]);
        left -= read as u64;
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

#[cfg(test)]
mod tests {
    use super::*;

    const DEVICE: backend::DeviceIdentity = backend::DeviceIdentity {
        vendor_id: 0x10de,
        device_id: 0x2504,
        driver_version: 7,
        pipeline_cache_uuid: [3; 16],
    };
    static GO: AtomicBool = AtomicBool::new(false);

    fn pack(dir: &Path) -> PathBuf {
        let pack = dir.join("packs").join("my pack");
        fs::create_dir_all(pack.join("src")).unwrap();
        fs::write(pack.join("pomme-shader.toml"), "name = 1").unwrap();
        fs::write(pack.join("src/main.wgsl"), "fn main() {}").unwrap();
        pack
    }

    fn file(dir: &Path, pack: &Path, dimension: Option<&str>) -> CacheFile {
        CacheFile::new(&dir.join("cache"), pack, dimension, &DEVICE, &GO).unwrap()
    }

    #[test]
    fn a_saved_cache_loads_under_its_key_alone() {
        let dir = tempfile::tempdir().unwrap();
        let pack = pack(dir.path());
        let cache = file(dir.path(), &pack, None);
        let name = cache.path().file_name().unwrap().to_string_lossy();
        assert!(name.starts_with("my_pack-") && name.ends_with(".vkcache"));
        assert!(cache.load().is_empty());
        cache.save(b"pipelines").unwrap();
        assert_eq!(file(dir.path(), &pack, None).load(), b"pipelines");

        let other_device = backend::DeviceIdentity {
            driver_version: 8,
            ..DEVICE
        };
        let moved =
            CacheFile::new(&dir.path().join("cache"), &pack, None, &other_device, &GO).unwrap();
        assert_eq!(moved.path(), cache.path());
        assert!(moved.load().is_empty(), "a driver update discards it");

        fs::write(pack.join("src/main.wgsl"), "fn main() { }").unwrap();
        assert!(file(dir.path(), &pack, None).load().is_empty(), "an edit");
        // Hidden files and links aren't part of the pack.
        let edited = file(dir.path(), &pack, None);
        edited.save(b"again").unwrap();
        fs::write(pack.join(".notes"), "x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/dev/zero", pack.join("src/zero")).unwrap();
        assert_eq!(file(dir.path(), &pack, None).load(), b"again");
    }

    #[test]
    fn options_dimensions_and_kinds_key_their_own_caches() {
        let dir = tempfile::tempdir().unwrap();
        let pack = pack(dir.path());
        let overworld = file(dir.path(), &pack, Some("minecraft:overworld"));
        let nether = file(dir.path(), &pack, Some("minecraft:the_nether"));
        let native = file(dir.path(), &pack, None);
        assert_ne!(overworld.path(), nether.path());
        assert_ne!(overworld.path(), native.path());
        overworld.save(b"overworld").unwrap();
        nether.save(b"nether").unwrap();
        assert_eq!(overworld.load(), b"overworld");

        fs::write(dir.path().join("packs/my pack.txt"), "SHADOWS=false").unwrap();
        let changed = file(dir.path(), &pack, Some("minecraft:overworld"));
        assert!(changed.load().is_empty(), "changed options");
    }

    #[test]
    fn names_that_read_alike_get_their_own_files() {
        let names: Vec<String> = ["光影A", "测试A", "Pack (Low)", "Pack [Low]", "CON"]
            .iter()
            .map(|name| file_name(OsStr::new(name), None))
            .chain([file_name(OsStr::new("CON"), Some("minecraft:overworld"))])
            .collect();
        for (i, a) in names.iter().enumerate() {
            assert!(names[i + 1..].iter().all(|b| a != b), "{a} is shared");
        }
        assert!(
            names[4].starts_with("CON-"),
            "not a device name: {}",
            names[4]
        );
        let long = file_name(OsStr::new(&"x".repeat(250)), Some("minecraft:overworld"));
        assert!(long.len() < 80, "{long}");
    }

    #[test]
    fn a_damaged_or_foreign_file_loads_nothing() {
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
    fn a_pack_past_a_bound_or_a_cancelled_read_keys_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let pack = pack(dir.path());
        let mut deep = pack.clone();
        for _ in 0..MAX_DEPTH {
            deep.push("d");
        }
        fs::create_dir_all(&deep).unwrap();
        let cache = dir.path().join("cache");
        assert!(CacheFile::new(&cache, &pack, None, &DEVICE, &GO).is_err());
        let cancelled = AtomicBool::new(true);
        let zip = dir.path().join("p.zip");
        fs::write(&zip, "PK").unwrap();
        assert!(CacheFile::new(&cache, &zip, None, &DEVICE, &cancelled).is_err());
    }

    #[test]
    fn the_folder_is_pruned_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        for (i, name) in ["a", "b", "c"].iter().enumerate() {
            fs::write(dir.path().join(format!("{name}.vkcache")), [0; 100]).unwrap();
            let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(i as u64 + 1);
            File::options()
                .write(true)
                .open(dir.path().join(format!("{name}.vkcache")))
                .unwrap()
                .set_modified(time)
                .unwrap();
        }
        // Not a cache file, whatever its size.
        fs::write(dir.path().join("notes.txt"), [0; 1000]).unwrap();
        prune(dir.path(), &dir.path().join("a.vkcache"), 200).unwrap();
        let left = |n: &str| dir.path().join(format!("{n}.vkcache")).exists();
        assert!(left("a") && !left("b") && left("c"));
        assert!(dir.path().join("notes.txt").exists());
    }

    #[test]
    fn a_zipped_pack_keys_by_its_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let zip = dir.path().join("Pack v1.zip");
        fs::write(&zip, b"PK one").unwrap();
        let cache = file(dir.path(), &zip, Some("minecraft:the_end"));
        cache.save(b"x").unwrap();
        fs::write(&zip, b"PK two").unwrap();
        assert!(
            file(dir.path(), &zip, Some("minecraft:the_end"))
                .load()
                .is_empty()
        );
    }
}
