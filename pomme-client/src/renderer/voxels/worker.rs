//! Encodes sections for the voxel window on a thread of its own, one
//! bounded batch at a time. The thread holds references to the chunk
//! columns and light of its batch, never the chunk store or anything of the
//! GPU's: slots, staging memory and commands stay on the render thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use glam::IVec3;
use parking_lot::RwLock;

use super::fields::Fields;
use super::window::SECTION_VOXELS;
use crate::position::ChunkPos;
use crate::world::chunk::{Chunk, ChunkLightData, ChunkStore};

/// A section to encode.
struct Section {
    slot: usize,
    position: IVec3,
    /// Its column, if it is loaded and as tall.
    chunk: Option<Arc<RwLock<Chunk>>>,
    light: Option<Arc<ChunkLightData>>,
    /// Its index in the column.
    index: usize,
    /// Whether it is above the world's top.
    above: bool,
    /// Whether the dimension has sky light. Not its column's word for it:
    /// nothing changes a section above the world when that arrives.
    has_sky: bool,
}

/// A section as the window's texture holds it.
pub struct Encoded {
    pub slot: usize,
    pub position: IVec3,
    /// Which of its 4³ bricks hold anything.
    pub bricks: u64,
    pub voxels: Voxels,
}

pub enum Voxels {
    /// Every voxel the same, light included.
    Uniform(u32),
    /// `SECTION_VOXELS` of them, x fastest, then y, then z.
    Mixed(Box<[u32]>),
}

pub struct Worker {
    /// Closed to end the thread.
    jobs: Option<Sender<Vec<Section>>>,
    results: Receiver<Vec<Encoded>>,
    /// Ends the thread before it has encoded its batch.
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    /// Sections in the batch it has.
    pending: usize,
}

impl Worker {
    /// `occupied` says, by state id, which states rays and light look at.
    pub fn new(occupied: Vec<bool>) -> Result<Self, String> {
        let (jobs, input) = bounded::<Vec<Section>>(1);
        let (output, results) = bounded(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&cancel);
        let thread = std::thread::Builder::new()
            .name("voxel encoder".to_owned())
            .spawn(move || {
                let mut encoder = Encoder::new(occupied);
                for batch in input {
                    let mut encoded = Vec::with_capacity(batch.len());
                    for section in batch {
                        if cancelled.load(Ordering::Relaxed) {
                            return;
                        }
                        encoded.push(encoder.section(&section));
                    }
                    if output.send(encoded).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| format!("cannot start the voxel encoder: {e}"))?;
        Ok(Self {
            jobs: Some(jobs),
            results,
            cancel,
            thread: Some(thread),
            pending: 0,
        })
    }

    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Gives the thread `plan`, slots and the sections to encode for them,
    /// once it has none ([`Self::pending`] is 0). Takes only references to
    /// the columns.
    pub fn submit(&mut self, plan: Vec<(usize, IVec3)>, chunks: &ChunkStore) -> Result<(), String> {
        debug_assert_eq!(self.pending, 0);
        if plan.is_empty() {
            return Ok(());
        }
        self.pending = plan.len();
        let jobs = plan
            .into_iter()
            .map(|(slot, position)| {
                let pos = ChunkPos::new(position.x, position.z);
                let index = position.y - chunks.min_y().div_euclid(16);
                let above = index >= chunks.section_count();
                let chunk = if index >= 0 && !above {
                    chunks.get_chunk(&pos)
                } else {
                    None
                };
                Section {
                    slot,
                    position,
                    chunk,
                    light: chunks.light_data.get(&(pos.x, pos.z)).cloned(),
                    index: index as usize,
                    above,
                    has_sky: chunks.has_sky,
                }
            })
            .collect();
        self.jobs
            .as_ref()
            .and_then(|sender| sender.try_send(jobs).ok())
            .ok_or_else(|| STOPPED.to_owned())
    }

    /// The batch, once it is encoded; never waits.
    pub fn poll(&mut self) -> Result<Vec<Encoded>, String> {
        if self.pending == 0 {
            return Ok(Vec::new());
        }
        match self.results.try_recv() {
            Ok(done) => {
                self.pending = 0;
                Ok(done)
            }
            Err(TryRecvError::Empty) => Ok(Vec::new()),
            Err(TryRecvError::Disconnected) => Err(STOPPED.to_owned()),
        }
    }
}

const STOPPED: &str = "the voxel encoder stopped";

impl Drop for Worker {
    /// Ends the thread, which has at most the section it is encoding left.
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What the thread keeps from section to section.
struct Encoder {
    occupied: Vec<bool>,
    fields: Fields,
    words: Box<[u32]>,
}

impl Encoder {
    fn new(occupied: Vec<bool>) -> Self {
        Self {
            occupied,
            fields: Fields::new(),
            words: vec![0; SECTION_VOXELS].into_boxed_slice(),
        }
    }

    fn section(&mut self, section: &Section) -> Encoded {
        let bricks = encode(section, &self.occupied, &mut self.fields, &mut self.words);
        let first = self.words[0];
        let voxels = if self.words.iter().all(|word| *word == first) {
            Voxels::Uniform(first)
        } else {
            let next = vec![0; SECTION_VOXELS].into_boxed_slice();
            Voxels::Mixed(std::mem::replace(&mut self.words, next))
        };
        Encoded {
            slot: section.slot,
            position: section.position,
            bricks,
            voxels,
        }
    }
}

/// Writes a section's voxels into `out` (x fastest, then y, then z) and
/// returns its brick occupancy: bit `bx + 4 * (by + 4 * bz)` for the 4³
/// brick at `b`. A voxel is its state id (bits 0..15), sky light (16..19),
/// block light (20..23) and, if it is empty, its box's code (24..31, see
/// [`super::fields`]).
fn encode(section: &Section, occupied: &[bool], fields: &mut Fields, out: &mut [u32]) -> u64 {
    let light = section.light.as_deref();
    let base = section.position * 16;
    // The sky light of what has none stored.
    let open = if section.has_sky { 15 } else { 0 };
    let Some(chunk) = &section.chunk else {
        // Above the world or not loaded: open sky, if there is one. Below
        // the world: dark.
        let sky = if section.above || light.is_none() {
            open
        } else {
            0
        };
        out.fill(u32::from(sky) << 16);
        return 0;
    };
    // Lets the column go before the slow part, for whoever edits it.
    let Some(states) = chunk
        .read()
        .sections
        .get(section.index)
        .map(|s| s.states.clone())
    else {
        out.fill(u32::from(open) << 16);
        return 0;
    };
    let uniform = states.single_value();
    let mut bricks = 0u64;
    let mut cells = [0u64; 64];
    for z in 0..16u32 {
        for y in 0..16u32 {
            for x in 0..16u32 {
                let id = uniform.unwrap_or_else(|| states.get(x, y, z));
                let world = base + IVec3::new(x as i32, y as i32, z as i32);
                let (sky, block) = light.map_or((open, 0), |l| {
                    (
                        l.get_sky_light(world.x, world.y, world.z),
                        l.get_block_light(world.x, world.y, world.z),
                    )
                });
                // A state past what a voxel holds reads as air.
                let state = if id <= 0xFFFF { id } else { 0 };
                out[(x + 16 * (y + 16 * z)) as usize] =
                    state | u32::from(sky) << 16 | u32::from(block) << 20;
                if occupied.get(state as usize).copied().unwrap_or_default() {
                    let b = (x >> 2) + 4 * ((y >> 2) + 4 * (z >> 2));
                    bricks |= 1 << b;
                    cells[b as usize] |= 1 << ((x & 3) + 4 * ((y & 3) + 4 * (z & 3)));
                }
            }
        }
    }
    fields.encode(out, bricks, &cells);
    bricks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::block::BlockStateTable;
    use crate::world::light::DataLayer;

    const STONE: u32 = 1;
    const FLOWER: u32 = 2;

    /// A store of one column at the origin, its lowest section at y -64,
    /// with sky light 9 in it.
    fn lit() -> ChunkStore {
        let mut chunks = ChunkStore::with_origin_chunk();
        let layers = chunks.section_count() as usize + 2;
        let mut sky = vec![None; layers];
        sky[1] = Some(DataLayer::filled(9));
        chunks.light_data.insert(
            (0, 0),
            Arc::new(ChunkLightData {
                sky_sections: sky,
                block_sections: vec![None; layers],
                min_y: chunks.min_y(),
                has_sky: true,
                sky_top_section: Some(2),
            }),
        );
        chunks
    }

    fn set(chunks: &ChunkStore, [x, y, z]: [i32; 3], id: u32) {
        let blocks = BlockStateTable::native();
        chunks.set_block_state(x, y, z, blocks.try_state(id).unwrap(), blocks);
    }

    /// Encodes the sections at `positions`, whose states are seen but for
    /// air and `FLOWER`.
    fn encoded(chunks: &ChunkStore, positions: &[IVec3]) -> Vec<Encoded> {
        let mut occupied = vec![true; 16];
        occupied[0] = false;
        occupied[FLOWER as usize] = false;
        let mut worker = Worker::new(occupied).unwrap();
        worker
            .submit(positions.iter().copied().enumerate().collect(), chunks)
            .unwrap();
        assert_eq!(worker.pending(), positions.len());
        loop {
            let done = worker.poll().unwrap();
            if !done.is_empty() {
                assert_eq!(worker.pending(), 0);
                return done;
            }
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_section_holds_its_states_light_and_boxes() {
        let chunks = lit();
        set(&chunks, [5, -64, 0], STONE);
        set(&chunks, [0, -63, 0], FLOWER);
        let [section] = &encoded(&chunks, &[IVec3::new(0, -4, 0)])[..] else {
            panic!("one section");
        };
        let Voxels::Mixed(voxels) = &section.voxels else {
            panic!("it isn't uniform");
        };
        let at = |x: usize, y: usize, z: usize| voxels[x + 16 * (y + 16 * z)];
        assert_eq!(section.bricks, 1 << 1, "the brick at x 4 to 7");
        assert_eq!(at(5, 0, 0), STONE | 9 << 16, "a block has no box");
        // The state is there, though nothing for a ray to stop at.
        assert_eq!(at(0, 1, 0) & 0xFF_FFFF, FLOWER | 9 << 16);
        // Beside the block, in its brick: nothing to the -x side's edge.
        assert_eq!(at(4, 0, 0) >> 24, 1 + 6 * 3 + 36 * 3);
        // Bricks 2 and 3 reach to the section's +x side, or all along it.
        assert_ne!(at(8, 0, 0) >> 24, 0);
        assert_eq!(at(8, 0, 0) >> 24, at(11, 3, 3) >> 24, "one box per brick");
    }

    #[test]
    fn what_is_not_loaded_is_open_sky() {
        let chunks = lit();
        let sections = encoded(
            &chunks,
            &[
                IVec3::new(7, 0, 0),
                IVec3::new(0, 100, 0),
                IVec3::new(0, -5, 0),
                IVec3::new(0, -4, 0),
            ],
        );
        let uniform: Vec<Option<u32>> = sections
            .iter()
            .map(|s| match s.voxels {
                Voxels::Uniform(voxel) => Some(voxel),
                Voxels::Mixed(_) => None,
            })
            .collect();
        let sky = Some(15 << 16);
        assert_eq!(
            uniform,
            [sky, sky, Some(0), Some(9 << 16)],
            "no column, above the world, below it, and an empty section in it"
        );
        assert!(sections.iter().all(|s| s.bricks == 0));
    }

    /// The Nether has no sky light above it, nor in it, also where the
    /// column, its light or one of its sections is missing.
    #[test]
    fn a_world_without_sky_is_dark() {
        let mut chunks = lit();
        chunks.has_sky = false;
        chunks.light_data.clear();
        let positions = [[0, 100, 0], [7, 100, 0], [0, -4, 0]].map(IVec3::from);
        for section in encoded(&chunks, &positions) {
            assert!(matches!(section.voxels, Voxels::Uniform(0)));
        }

        let mut section = Section {
            slot: 0,
            position: IVec3::ZERO,
            chunk: chunks.get_chunk(&ChunkPos::new(0, 0)),
            light: None,
            index: usize::MAX,
            above: false,
            has_sky: false,
        };
        let mut encoder = Encoder::new(Vec::new());
        assert!(section.chunk.is_some());
        for (has_sky, light) in [(false, 0), (true, 15 << 16)] {
            section.has_sky = has_sky;
            let voxels = encoder.section(&section).voxels;
            assert!(matches!(voxels, Voxels::Uniform(voxel) if voxel == light));
        }
    }

    /// A pack can go while its worker encodes: it stops within a section.
    #[test]
    fn dropping_the_worker_ends_its_thread() {
        let chunks = lit();
        let mut worker = Worker::new(vec![false; 16]).unwrap();
        let cancel = Arc::downgrade(&worker.cancel);
        let plan = (0..4096).map(|i| (i, IVec3::new(0, -4, 0))).collect();
        worker.submit(plan, &chunks).unwrap();
        drop(worker);
        assert!(cancel.upgrade().is_none(), "the thread let go of it");
    }
}
