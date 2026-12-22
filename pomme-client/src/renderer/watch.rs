//! Hot reload's view of a native pack on disk: a thread looks at the pack's
//! files a few times a second and counts a change once they have kept still
//! for a moment, as an editor saves several files or one in several writes.
//!
//! Its cost is bounded whatever the folder holds: one number counts the
//! changes, so nothing queues up; a look visits at most [`MAX_ENTRIES`]
//! entries, hidden ones too, and follows no links; and a folder slow to look
//! at is looked at less often.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

/// The time between two looks at the pack, at least.
const POLL: Duration = Duration::from_millis(250);
/// How much longer than a look the thread rests after it, at least.
const REST: u32 = 20;
/// The longest rest, however slow a look.
const MAX_REST: Duration = Duration::from_secs(10);
/// How long the pack must keep still for a change to count.
const SETTLE: Duration = Duration::from_millis(300);
/// The files and folders a look visits, as many as a pack may hold.
const MAX_ENTRIES: usize = 10_000;

/// Watches one pack folder; dropping it wakes its thread and ends it.
pub struct Watcher {
    changes: Arc<AtomicU64>,
    seen: u64,
    /// Never sent through: its thread stops once this is gone.
    _stop: mpsc::Sender<()>,
}

impl Watcher {
    /// Starts watching folder `path`, and returns what is disconnected once
    /// the first look is done: edits to files read after that are noticed.
    /// Without a thread for it, the pack is only built again when asked.
    pub fn new(path: PathBuf) -> (Self, Receiver<()>) {
        let changes = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&changes);
        let (stop, stopped) = mpsc::channel::<()>();
        let (looking, looked) = mpsc::channel::<()>();
        let spawned = std::thread::Builder::new()
            .name("shader pack watcher".to_owned())
            .spawn(move || {
                let look = || {
                    let started = Instant::now();
                    let seen = fingerprint(&path);
                    let now = Instant::now();
                    (seen, now, rest_after(now - started))
                };
                let (first, _, mut rest) = look();
                drop(looking);
                let mut debounce = Debounce::new(first);
                while stopped.recv_timeout(rest) == Err(RecvTimeoutError::Timeout) {
                    let (seen, now, next) = look();
                    rest = next;
                    if debounce.observe(seen, now) {
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        if let Err(e) = spawned {
            tracing::warn!("Cannot watch the shader pack for changes: {e}");
        }
        let watcher = Self {
            changes,
            seen: 0,
            _stop: stop,
        };
        (watcher, looked)
    }

    /// Whether the pack changed, and settled, since the last call.
    pub fn changed(&mut self) -> bool {
        let changes = self.changes.load(Ordering::Relaxed);
        std::mem::replace(&mut self.seen, changes) != changes
    }
}

/// How long to rest after a look that took `look`.
fn rest_after(look: Duration) -> Duration {
    look.saturating_mul(REST).clamp(POLL, MAX_REST)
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
    look(pack, MAX_ENTRIES).0
}

/// The [`fingerprint`] of the first `most` entries, and how many it visited.
fn look(pack: &Path, most: usize) -> (u64, usize) {
    let mut visited = 0;
    let mut entries: Vec<(PathBuf, u64, Option<std::time::SystemTime>)> = Vec::new();
    let mut folders = vec![pack.to_path_buf()];
    'look: while visited < most
        && let Some(folder) = folders.pop()
    {
        let Ok(listing) = std::fs::read_dir(&folder) else {
            continue;
        };
        for entry in listing {
            // Every entry costs a visit, hidden or unreadable ones too.
            if visited >= most {
                break 'look;
            }
            visited += 1;
            let Ok(entry) = entry else {
                continue;
            };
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
    (hasher.finish(), visited)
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
    fn a_slow_look_is_followed_by_a_longer_rest_up_to_a_limit() {
        assert_eq!(rest_after(Duration::ZERO), POLL);
        assert_eq!(
            rest_after(Duration::from_millis(100)),
            Duration::from_secs(2)
        );
        assert_eq!(rest_after(Duration::from_secs(60)), MAX_REST);
    }

    #[test]
    fn hidden_entries_count_toward_a_looks_limit() {
        let dir = std::env::temp_dir().join(format!("pomme-watch-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("make the pack");
        for i in 0..8 {
            std::fs::write(dir.join(format!(".{i}")), "").expect("write a hidden file");
        }
        assert_eq!(look(&dir, 5).1, 5);
        assert_eq!(look(&dir, 100).1, 8);
        std::fs::remove_dir_all(&dir).expect("remove the pack");
    }

    #[test]
    fn dropping_the_watcher_ends_its_thread() {
        let (watcher, looked) = Watcher::new(std::env::temp_dir().join("pomme-no-such-pack"));
        assert!(looked.recv().is_err(), "the first look is done");
        let changes = Arc::downgrade(&watcher.changes);
        drop(watcher);
        let start = Instant::now();
        while changes.strong_count() > 0 {
            assert!(start.elapsed() < Duration::from_secs(10), "it still runs");
            std::thread::sleep(Duration::from_millis(1));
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
