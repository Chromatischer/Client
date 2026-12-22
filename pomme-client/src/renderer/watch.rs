//! Hot reload's view of a native pack on disk: a thread looks at the pack's
//! files a few times a second and counts a change once they have kept still
//! for a moment, as an editor saves several files or one in several writes.
//!
//! Its cost is bounded whatever the folder holds: one number counts the
//! changes, so nothing queues up; a look visits at most [`MAX_ENTRIES`]
//! entries and follows no links; and a folder slow to look at is looked at
//! less often.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The time between two looks at the pack, at least.
const POLL: Duration = Duration::from_millis(250);
/// How much longer than a look the thread rests after it, at least.
const REST: u32 = 20;
/// How long the pack must keep still for a change to count.
const SETTLE: Duration = Duration::from_millis(300);
/// The files and folders a look visits, as many as a pack may hold.
const MAX_ENTRIES: usize = 10_000;

/// Watches one pack folder; dropping it ends its thread at the next look.
pub struct Watcher {
    changes: Arc<AtomicU64>,
    seen: u64,
}

impl Watcher {
    /// Starts watching folder `path`. Without a thread for it, the pack is
    /// only built again when asked.
    pub fn new(path: PathBuf) -> Self {
        let changes = Arc::new(AtomicU64::new(0));
        let watcher = Arc::downgrade(&changes);
        let spawned = std::thread::Builder::new()
            .name("shader pack watcher".to_owned())
            .spawn(move || {
                let mut debounce = Debounce::new(fingerprint(&path));
                let mut rest = POLL;
                loop {
                    std::thread::sleep(rest);
                    let Some(changes) = watcher.upgrade() else {
                        return;
                    };
                    let started = Instant::now();
                    let seen = fingerprint(&path);
                    let now = Instant::now();
                    rest = POLL.max((now - started) * REST);
                    if debounce.observe(seen, now) {
                        changes.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        if let Err(e) = spawned {
            tracing::warn!("Cannot watch the shader pack for changes: {e}");
        }
        Self { changes, seen: 0 }
    }

    /// Whether the pack changed, and settled, since the last call.
    pub fn changed(&mut self) -> bool {
        let changes = self.changes.load(Ordering::Relaxed);
        std::mem::replace(&mut self.seen, changes) != changes
    }
}

/// Turns looks at a pack into one change per burst of edits.
struct Debounce {
    last: u64,
    /// When the pack last looked different, if that isn't reported yet.
    changed_at: Option<Instant>,
}

impl Debounce {
    fn new(fingerprint: u64) -> Self {
        Self {
            last: fingerprint,
            changed_at: None,
        }
    }

    /// Takes a look's `fingerprint` at time `now`; returns whether the pack
    /// has changed and then kept still for [`SETTLE`].
    fn observe(&mut self, fingerprint: u64, now: Instant) -> bool {
        if fingerprint != self.last {
            self.last = fingerprint;
            self.changed_at = Some(now);
            return false;
        }
        let settled = self
            .changed_at
            .is_some_and(|at| now.duration_since(at) >= SETTLE);
        if settled {
            self.changed_at = None;
        }
        settled
    }
}

/// A number that changes with the path, size or modification time of any of
/// the pack's files. Hidden entries, which aren't the pack's, are left out,
/// and a link counts as itself: what it may lead to lies inside the pack.
fn fingerprint(pack: &Path) -> u64 {
    let mut entries: Vec<(PathBuf, u64, Option<std::time::SystemTime>)> = Vec::new();
    let mut folders = vec![pack.to_path_buf()];
    'look: while let Some(folder) = folders.pop() {
        let Ok(listing) = std::fs::read_dir(&folder) else {
            continue;
        };
        for entry in listing.flatten() {
            if entries.len() >= MAX_ENTRIES {
                break 'look;
            }
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            // Of the entry itself, not of what a link leads to.
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                folders.push(entry.path());
                // Its own time changes with entries that aren't the pack's.
                entries.push((entry.path(), 0, None));
            } else {
                entries.push((entry.path(), meta.len(), meta.modified().ok()));
            }
        }
    }
    entries.sort();
    let mut hasher = DefaultHasher::new();
    entries.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_burst_of_edits_is_one_change_once_it_settles() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut debounce = Debounce::new(1);
        assert!(!debounce.observe(1, at(0)), "nothing changed");
        assert!(!debounce.observe(1, at(5000)));
        assert!(!debounce.observe(2, at(5250)), "just changed");
        assert!(!debounce.observe(3, at(5500)), "still changing");
        assert!(!debounce.observe(3, at(5750)), "still for 250 ms");
        assert!(debounce.observe(3, at(6000)), "settled");
        assert!(!debounce.observe(3, at(6250)), "reported once");
        assert!(!debounce.observe(4, at(6500)));
        assert!(debounce.observe(4, at(6800)), "the next edit");
    }

    #[test]
    fn a_pack_that_never_keeps_still_never_reports() {
        let start = Instant::now();
        let mut debounce = Debounce::new(0);
        for i in 1..1000 {
            assert!(!debounce.observe(i, start + POLL * i as u32));
        }
    }

    #[test]
    fn the_fingerprint_follows_the_packs_files_and_nothing_else() {
        let dir = std::env::temp_dir().join(format!("pomme-watch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).expect("make the pack");
        std::fs::write(dir.join("src/a.wgsl"), "a").expect("write a file");
        let first = fingerprint(&dir);
        assert_eq!(first, fingerprint(&dir));
        std::fs::create_dir_all(dir.join(".git")).expect("make a hidden folder");
        std::fs::write(dir.join(".git/index"), "x").expect("write in it");
        std::fs::write(dir.join("src/.a.wgsl.swp"), "x").expect("write a hidden file");
        assert_eq!(first, fingerprint(&dir), "hidden entries aren't the pack's");
        std::fs::write(dir.join("src/a.wgsl"), "ab").expect("edit the file");
        let edited = fingerprint(&dir);
        assert_ne!(first, edited);
        std::fs::rename(dir.join("src/a.wgsl"), dir.join("src/b.wgsl")).expect("rename it");
        assert_ne!(edited, fingerprint(&dir));
        // A link to a parent isn't followed around.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&dir, dir.join("src/loop")).expect("make a link");
            fingerprint(&dir);
        }
        std::fs::remove_dir_all(&dir).expect("remove the pack");
        fingerprint(&dir);
    }
}
