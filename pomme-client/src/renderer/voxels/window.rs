//! The voxel window's bookkeeping: which section each slot of the window
//! holds, which slots wait for an upload, and each slot's brick occupancy.
//! The window is `slots` sections per axis, addressed by section position
//! modulo that, so it slides by whole sections without moving what it
//! already holds.

use std::collections::HashSet;

use glam::IVec3;

use super::fields::{self, Fields};
use crate::position::ChunkPos;

/// Voxels in a section.
pub const SECTION_VOXELS: usize = 4096;

/// Which section each slot holds, and what changed since its upload.
pub struct VoxelSlots {
    /// Sections along each axis.
    slots: IVec3,
    /// The window's lowest section.
    origin: IVec3,
    /// Per slot, the section it holds and whether its upload is current.
    held: Vec<Option<(IVec3, bool)>>,
    /// Per slot, which of its 4³-voxel bricks hold anything, as the GPU
    /// has them; a slot waiting for its section reads empty.
    pub bricks: Vec<u64>,
    /// Per slot, whether it holds its section's voxels, if perhaps stale.
    valid: Vec<bool>,
    /// Per slot, a number no upload before its last had, so what a pack
    /// computed from a section can tell when it is out of date.
    revisions: Vec<u32>,
    revision: u32,
    /// Whether the GPU's copy of the slots is out of date.
    pub bricks_changed: bool,
    /// The boxes of empty sections in their 4³ parents.
    fields: Fields,
    /// Sections whose blocks or light changed.
    dirty: HashSet<IVec3>,
    /// Slots whose upload is not current after the last plan.
    pending: usize,
}

impl VoxelSlots {
    /// A window of `slots` sections per axis, holding nothing yet.
    pub fn new(slots: IVec3) -> Self {
        let count = (slots.x * slots.y * slots.z) as usize;
        Self {
            slots,
            origin: IVec3::ZERO,
            held: vec![None; count],
            bricks: vec![0; count],
            valid: vec![false; count],
            revisions: vec![0; count],
            revision: 0,
            bricks_changed: true,
            fields: Fields::new(),
            dirty: HashSet::new(),
            pending: count,
        }
    }

    pub fn count(&self) -> usize {
        self.held.len()
    }

    /// The slot a section lands in.
    pub fn slot_index(&self, section: IVec3) -> usize {
        let s = section.rem_euclid(self.slots);
        (s.x + self.slots.x * (s.y + self.slots.y * s.z)) as usize
    }

    /// The slot's place in the 3D texture, in voxels.
    pub fn slot_offset(&self, slot: usize) -> IVec3 {
        let s = slot as i32;
        IVec3::new(
            s % self.slots.x,
            s / self.slots.x % self.slots.y,
            s / (self.slots.x * self.slots.y),
        ) * 16
    }

    /// The window's lowest corner, in world blocks.
    pub fn origin_blocks(&self) -> IVec3 {
        self.origin * 16
    }

    /// Slots whose section's voxels are not current: 0 once the window
    /// holds every section around the eye.
    pub fn pending(&self) -> usize {
        self.pending
    }

    pub fn mark_dirty(&mut self, section: IVec3) {
        // A section outside the window gets a fresh upload on entry.
        // Only a resident or reserved slot can have stale contents now.
        if self.held[self.slot_index(section)].is_some_and(|(held, _)| held == section) {
            self.dirty.insert(section);
        }
    }

    /// Every section of a column, as when it unloads.
    pub fn mark_column_dirty(&mut self, pos: ChunkPos) {
        for y in self.origin.y..self.origin.y + self.slots.y {
            self.mark_dirty(IVec3::new(pos.x, y, pos.z));
        }
    }

    /// Centers the window on `camera_section` and lists the sections to
    /// upload, nearest first, at most `budget` of them, with their slots.
    pub fn plan(&mut self, camera_section: IVec3, budget: usize) -> Vec<(usize, IVec3)> {
        let origin = camera_section - self.slots / 2;
        if self.pending == 0 && self.dirty.is_empty() && self.origin == origin {
            return Vec::new();
        }
        self.origin = origin;
        for section in std::mem::take(&mut self.dirty) {
            let slot = self.slot_index(section);
            if let Some((held, current)) = &mut self.held[slot]
                && *held == section
            {
                *current = false;
            }
        }
        let mut wanted = Vec::new();
        for z in 0..self.slots.z {
            for y in 0..self.slots.y {
                for x in 0..self.slots.x {
                    let section = self.origin + IVec3::new(x, y, z);
                    let slot = self.slot_index(section);
                    match self.held[slot] {
                        Some((held, true)) if held == section => continue,
                        Some((held, false)) if held == section => {}
                        _ => {
                            // Until its upload, the slot reads empty rather
                            // than as the section it held.
                            self.held[slot] = Some((section, false));
                            if self.valid[slot] {
                                self.bricks[slot] = 0;
                                self.valid[slot] = false;
                                self.touch(slot);
                            }
                        }
                    }
                    let d = section - camera_section;
                    wanted.push((d.length_squared(), slot, section));
                }
            }
        }
        self.pending = wanted.len().saturating_sub(budget);
        if self.pending != 0 {
            wanted.select_nth_unstable_by_key(budget, |&(d, ..)| d);
            wanted.truncate(budget);
        }
        wanted.sort_unstable_by_key(|&(d, ..)| d);
        wanted
            .into_iter()
            .map(|(_, slot, section)| (slot, section))
            .collect()
    }

    /// Whether a section encoded for `slot` still belongs there: the window
    /// may have moved on, been reset, or the section changed since the
    /// plan, which the next one sees to.
    pub fn accepts(&self, slot: usize, section: IVec3) -> bool {
        self.held[slot] == Some((section, false)) && !self.dirty.contains(&section)
    }

    fn touch(&mut self, slot: usize) {
        // 0 is a slot nothing was ever in.
        self.revision = self.revision.checked_add(1).unwrap_or(1);
        self.revisions[slot] = self.revision;
        self.bricks_changed = true;
    }

    /// Records a section's upload.
    pub fn uploaded(&mut self, slot: usize, section: IVec3, bricks: u64) {
        self.held[slot] = Some((section, true));
        self.bricks[slot] = bricks;
        self.valid[slot] = true;
        self.touch(slot);
    }

    /// The slots as the GPU reads them (`pomme::voxels::voxel_slots`): a
    /// slot's bricks, whether it holds its section and the box around it if
    /// it is empty ([`fields::sections`]), and its revision.
    pub fn gpu_slots(&mut self) -> Vec<[u32; 4]> {
        let mut gpu: Vec<_> = self
            .bricks
            .iter()
            .zip(&self.valid)
            .zip(&self.revisions)
            .map(|((&b, &valid), &revision)| {
                [b as u32, (b >> 32) as u32, u32::from(valid), revision]
            })
            .collect();
        fields::sections(&mut gpu, self.slots, &mut self.fields);
        gpu
    }

    /// Forgets every section, as when the world's chunks all go. A batch
    /// still being encoded is no longer accepted.
    pub fn reset(&mut self) {
        self.held.fill(None);
        self.valid.fill(false);
        self.bricks.fill(0);
        self.revisions.fill(0);
        self.bricks_changed = true;
        self.dirty.clear();
        self.pending = self.count();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: IVec3 = IVec3::splat(16);

    #[test]
    fn obsolete_jobs_cannot_publish_after_an_edit_unload_or_reset() {
        let mut slots = VoxelSlots::new(GRID);
        let (slot, section) = slots.plan(IVec3::ZERO, 1)[0];
        assert!(slots.accepts(slot, section));
        slots.mark_dirty(section);
        assert!(!slots.accepts(slot, section));
        assert_eq!(slots.plan(IVec3::ZERO, 1), [(slot, section)]);
        slots.mark_column_dirty(ChunkPos::new(0, 0));
        assert!(!slots.accepts(slot, section));
        slots.plan(IVec3::ZERO, 1);
        slots.uploaded(slot, section, 1);
        slots.mark_dirty(section);
        slots.plan(IVec3::ZERO, 1);
        let origin = slots.origin_blocks();
        slots.reset();
        assert_eq!(slots.origin_blocks(), origin);
        assert_eq!(slots.pending(), slots.count());
        assert!(!slots.accepts(slot, section));
        assert!(slots.gpu_slots().iter().all(|s| *s == [0; 4]));
    }

    #[test]
    fn slots_wrap_around_the_window() {
        let slots = VoxelSlots::new(GRID);
        assert_eq!(slots.slot_index(IVec3::ZERO), 0);
        assert_eq!(slots.slot_index(IVec3::new(-1, 0, 0)), 15);
        assert_eq!(slots.slot_index(IVec3::new(16, 17, -16)), 16);
        assert_eq!(
            slots.slot_offset(slots.slot_index(IVec3::new(3, -2, 5))),
            IVec3::new(48, 224, 80)
        );
        // A window longer than it is tall.
        let flat = VoxelSlots::new(IVec3::new(16, 8, 16));
        assert_eq!(flat.count(), 16 * 8 * 16);
        assert_eq!(
            flat.slot_offset(flat.slot_index(IVec3::new(1, 9, 2))),
            IVec3::new(16, 16, 32)
        );
    }

    /// Moving the window by a section re-uploads only the sections it now
    /// covers; their slots read empty until then.
    #[test]
    fn moving_the_window_uploads_only_the_new_sections() {
        let mut slots = VoxelSlots::new(GRID);
        let first = slots.plan(IVec3::ZERO, usize::MAX);
        assert_eq!(first.len(), slots.count());
        assert_eq!(first[0].1, IVec3::ZERO, "nearest first");
        assert_eq!(slots.origin_blocks(), IVec3::splat(-128));
        for (slot, section) in first {
            slots.uploaded(slot, section, 1);
        }
        let moved = slots.plan(IVec3::X, usize::MAX);
        assert_eq!(slots.origin_blocks(), IVec3::new(-112, -128, -128));
        assert_eq!(moved.len(), 16 * 16);
        assert!(moved.iter().all(|(_, s)| s.x == 8));
        assert!(moved.iter().all(|&(slot, _)| slots.bricks[slot] == 0));
        slots.mark_dirty(IVec3::new(1, 0, 0));
        for (slot, section) in moved {
            slots.uploaded(slot, section, 1);
        }
        assert_eq!(
            slots.plan(IVec3::X, usize::MAX),
            [(slots.slot_index(IVec3::X), IVec3::X)]
        );
    }

    /// At most `budget` sections a frame, nearest first; the rest wait and
    /// are counted.
    #[test]
    fn uploads_keep_to_the_budget() {
        let mut slots = VoxelSlots::new(GRID);
        let mut frames = 0;
        loop {
            let plan = slots.plan(IVec3::new(5, 2, -3), 96);
            if plan.is_empty() {
                break;
            }
            assert!(plan.len() <= 96);
            if frames == 0 {
                assert_eq!(
                    plan[0].1,
                    IVec3::new(5, 2, -3),
                    "the eye's own section first"
                );
                assert_eq!(slots.pending(), 4096 - 96);
            }
            for (slot, section) in plan {
                slots.uploaded(slot, section, 0);
            }
            frames += 1;
        }
        assert_eq!(frames, 4096_usize.div_ceil(96));
        assert_eq!(slots.pending(), 0);
    }

    /// Revision 0 stays that of a slot nothing was ever in.
    #[test]
    fn revisions_start_over_at_one() {
        let mut slots = VoxelSlots::new(GRID);
        slots.revision = u32::MAX;
        slots.uploaded(0, IVec3::ZERO, 0);
        assert_eq!(slots.gpu_slots()[0][3], 1);
    }

    /// The GPU's copy of a slot: the two halves of its brick mask, whether
    /// it holds its section with the box of an empty one, and a revision
    /// that every upload changes, even one with the same mask.
    #[test]
    fn slots_reach_the_gpu() {
        let mut slots = VoxelSlots::new(GRID);
        let (slot, section) = slots.plan(IVec3::ZERO, 1)[0];
        slots.bricks_changed = false;
        slots.uploaded(slot, section, 0x8000_0000_0000_0001);
        assert!(slots.bricks_changed);
        let before = slots.gpu_slots()[slot];
        assert_eq!(&before[..3], &[1, 0x8000_0000, 1]);
        slots.uploaded(slot, section, 0x8000_0000_0000_0001);
        assert_ne!(before[3], slots.gpu_slots()[slot][3]);
        assert_eq!(slots.gpu_slots()[slot + 1], [0, 0, 0, 0]);

        // An empty section among ones still waiting is a box of its own.
        slots.uploaded(slot, section, 0);
        assert_eq!(slots.gpu_slots()[slot][2], 1 | 1 << 1);
    }
}
