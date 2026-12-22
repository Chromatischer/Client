//! The voxel window (`pomme::voxels`): the blocks around the eye in a 3D
//! texture that a native pack's shaders march rays through, made for a pack
//! whose manifest asks for one (`[engine] voxels`) and owned by it.
//!
//! The render thread decides which sections the window needs
//! ([`window::VoxelSlots`]), a worker encodes a batch of them at a time
//! ([`worker::Worker`]) and the render thread uploads the batch with the
//! next frame's commands. Before any section, the materials of every block
//! state are built and uploaded, some each frame ([`materials::Builder`]):
//! air's, which is what the empty window reads as, with the first.

mod fields;
mod materials;
mod window;
mod worker;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use glam::{DVec3, IVec3};
use pomme_shader::catalog;

use self::materials::Material;
use self::window::{SECTION_VOXELS, VoxelSlots};
use self::worker::{Voxels, Worker};
use super::MAX_FRAMES_IN_FLIGHT;
use super::chunk::atlas::TextureAtlas;
use super::chunk::mesher::ChunkMeshData;
use super::graph::textures::check_memory;
use super::rhi::{self, backend};
use crate::position::ChunkPos;
use crate::world::block::BlockStateTable;
use crate::world::block::render_assets::BlockRenderView;
use crate::world::chunk::ChunkStore;

/// Sections encoded and uploaded at a time: 1.5 MiB of staging memory.
const BATCH: usize = 96;
const SECTION_BYTES: usize = SECTION_VOXELS * size_of::<u32>();
/// Block states whose materials are built per frame.
const MATERIALS_PER_FRAME: usize = 2048;
// Staging memory has room for a batch, and materials go before any.
const _: () = assert!(MATERIALS_PER_FRAME * size_of::<Material>() <= BATCH * SECTION_BYTES);

/// What a pack's group 0 binds of the window and the block atlas, in
/// `EngineBinding`'s order without the window's uniform buffer. Two are the
/// same only if they name the same live objects.
#[derive(Clone, Copy, PartialEq)]
pub struct Bindings {
    pub voxels: backend::BindingResource,
    pub slots: backend::BindingResource,
    pub materials: backend::BindingResource,
    pub blocks_albedo: backend::BindingResource,
    pub sprites: backend::BindingResource,
    /// New for every window made, as new objects can have the handles of
    /// destroyed ones.
    generation: u64,
}

/// The window as one frame's shaders read it.
#[derive(Clone, Copy)]
pub struct VoxelFrame {
    pub bindings: Bindings,
    pub window: catalog::VoxelWindow,
}

/// What the first fill of the window took, for the log.
struct Fill {
    started: Instant,
    sections: usize,
    bytes: usize,
}

pub struct VoxelWorld {
    size: [u32; 3],
    /// The table the materials are of.
    table: BlockStateTable,
    slots: VoxelSlots,
    texture: backend::Texture,
    slot_buffer: backend::Buffer,
    materials: backend::Buffer,
    /// Per frame in flight, room for a batch or some materials, then the
    /// slots.
    staging: Vec<backend::Buffer>,
    /// Until every state's material is built.
    builder: Option<materials::Builder>,
    /// From then on.
    worker: Option<Worker>,
    /// Whether nothing is recorded yet, so the texture's layout is
    /// undefined, and what the materials' memory holds is too.
    fresh: bool,
    bindings: Bindings,
    /// Until the window is first full.
    fill: Option<Fill>,
}

/// The bytes of the texture of a window of `size` blocks, all but some MB of
/// what the window takes on the GPU.
pub fn volume_bytes(size: [u32; 3]) -> u64 {
    let texels: u64 = size.iter().map(|v| u64::from(*v)).product();
    texels * size_of::<u32>() as u64
}

impl VoxelWorld {
    /// A window of `size` blocks for the block states of `table`, over
    /// `atlas`, holding nothing yet.
    pub fn new(
        device: &backend::Device,
        size: [u32; 3],
        table: BlockStateTable,
        atlas: &TextureAtlas,
    ) -> Result<Self, String> {
        let most = device.max_volume_size;
        if size.into_iter().any(|v| v > most) {
            return Err(format!(
                "the pack asks for a voxel window of {} × {} × {} blocks; this GPU makes 3D textures of at most {most} per axis",
                size[0], size[1], size[2]
            ));
        }
        let volume = volume_bytes(size);
        if volume > device.max_memory_allocation_size {
            return Err(format!(
                "the pack's voxel window of {} × {} × {} blocks takes {} MiB; this GPU allocates at most {} MiB at once",
                size[0],
                size[1],
                size[2],
                volume >> 20,
                device.max_memory_allocation_size >> 20
            ));
        }
        check_memory(device, volume).map_err(|e| format!("its voxel window needs {e}"))?;
        let slots = VoxelSlots::new(IVec3::from(size.map(|v| v as i32 / 16)));
        let slot_bytes = slots.count() * size_of::<[u32; 4]>();
        let material_bytes = table.state_count().max(1) * size_of::<Material>();
        let staging_bytes = BATCH * SECTION_BYTES + slot_bytes;
        let texture = backend::Texture::try_new(
            device,
            &rhi::TextureDesc {
                layers: size[2],
                dimension: rhi::TextureViewDimension::D3,
                ..rhi::TextureDesc::new(
                    "voxel_window",
                    size[0],
                    size[1],
                    rhi::TextureFormat::R32Uint,
                    rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::COPY_DST,
                )
            },
        )?;
        let read = (
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
            rhi::MemoryLocation::Device,
        );
        let staged = (rhi::BufferUsages::COPY_SRC, rhi::MemoryLocation::Host);
        let wanted = [
            ("voxel_slots", slot_bytes, read),
            ("voxel_materials", material_bytes, read),
        ]
        .into_iter()
        .chain([("voxel_staging", staging_bytes, staged); MAX_FRAMES_IN_FLIGHT]);
        let mut buffers = Vec::new();
        for (label, bytes, (usage, location)) in wanted {
            match backend::Buffer::try_new(device, label, bytes as u64, usage, location) {
                Ok(buffer) => buffers.push(buffer),
                Err(e) => {
                    for buffer in buffers {
                        buffer.destroy(device);
                    }
                    texture.destroy(device);
                    return Err(e);
                }
            }
        }
        let staging = buffers.split_off(2);
        let materials = buffers.remove(1);
        let slot_buffer = buffers.remove(0);
        static GENERATION: AtomicU64 = AtomicU64::new(0);
        let storage = |buffer: &backend::Buffer, bytes: usize| {
            backend::BindingResource::storage(buffer, bytes as u64)
        };
        let bindings = Bindings {
            voxels: backend::BindingResource::Texture(texture.handle()),
            slots: storage(&slot_buffer, slot_bytes),
            materials: storage(&materials, material_bytes),
            blocks_albedo: backend::BindingResource::Texture(atlas.texture.handle()),
            sprites: backend::BindingResource::storage(
                &atlas.sprite_rects,
                atlas.sprite_rects_bytes(),
            ),
            generation: GENERATION.fetch_add(1, Ordering::Relaxed),
        };
        tracing::debug!(
            "Voxel window of {} × {} × {} blocks: {} KiB on the GPU, {} KiB of staging memory",
            size[0],
            size[1],
            size[2],
            (volume as usize + slot_bytes + material_bytes) >> 10,
            (staging_bytes * MAX_FRAMES_IN_FLIGHT) >> 10
        );
        Ok(Self {
            size,
            table,
            slots,
            texture,
            slot_buffer,
            materials,
            staging,
            builder: Some(materials::Builder::default()),
            worker: None,
            fresh: true,
            bindings,
            fill: Some(Fill {
                started: Instant::now(),
                sections: 0,
                bytes: 0,
            }),
        })
    }

    /// Whether the materials are those of `table`'s states.
    pub fn is_for(&self, table: BlockStateTable) -> bool {
        self.table.is_same(table)
    }

    /// Brings the window toward `eye` and what `chunks` hold: takes what
    /// the worker encoded and records its upload, and gives the worker the
    /// next batch. The commands come before any pass that reads the
    /// window; `in_flight` names the frame, whose staging buffer the GPU
    /// is done with. The materials are of `view`'s models over `atlas`.
    pub fn update(
        &mut self,
        encoder: &backend::CommandEncoder,
        in_flight: usize,
        view: BlockRenderView<'_>,
        atlas: &TextureAtlas,
        chunks: &ChunkStore,
        eye: DVec3,
    ) -> Result<VoxelFrame, String> {
        let staging = &mut self.staging[in_flight];
        let mut offset = 0;
        let mut buffer_copies = Vec::new();
        if let Some(builder) = &mut self.builder {
            let start = builder.done() * size_of::<Material>();
            let built = builder.advance(view, &atlas.uv_map, MATERIALS_PER_FRAME);
            let bytes: &[u8] = bytemuck::cast_slice(&built);
            if !bytes.is_empty() {
                staging.write_at(0, bytes);
                buffer_copies.push((
                    self.materials.handle(),
                    rhi::BufferCopy {
                        src_offset: 0,
                        dst_offset: start as u64,
                        size: bytes.len() as u64,
                    },
                ));
                offset = bytes.len();
            }
            if builder.done() == self.table.state_count() {
                self.worker = Some(Worker::new(std::mem::take(&mut builder.occupied))?);
                self.builder = None;
            }
        }

        let mut volume_copies = Vec::new();
        if let Some(worker) = &mut self.worker {
            for section in worker.poll()? {
                if !self.slots.accepts(section.slot, section.position) {
                    continue;
                }
                match &section.voxels {
                    Voxels::Uniform(voxel) => {
                        staging.write_at(offset, bytemuck::cast_slice(&[*voxel; SECTION_VOXELS]));
                    }
                    Voxels::Mixed(voxels) => {
                        staging.write_at(offset, bytemuck::cast_slice(voxels));
                    }
                }
                volume_copies.push(rhi::VolumeCopy {
                    buffer_offset: offset as u64,
                    origin: self.slots.slot_offset(section.slot).as_uvec3().to_array(),
                    size: [16; 3],
                });
                offset += SECTION_BYTES;
                self.slots
                    .uploaded(section.slot, section.position, section.bricks);
            }
            // The window moves only with a plan, so what a batch in flight
            // is for stays where it was planned.
            if worker.pending() == 0 {
                let section = (eye / 16.0).floor().as_ivec3();
                worker.submit(self.slots.plan(section, BATCH), chunks)?;
            }
        }
        if std::mem::take(&mut self.slots.bricks_changed) {
            let slots = self.slots.gpu_slots();
            let bytes: &[u8] = bytemuck::cast_slice(&slots);
            staging.write_at(offset, bytes);
            buffer_copies.push((
                self.slot_buffer.handle(),
                rhi::BufferCopy {
                    src_offset: offset as u64,
                    dst_offset: 0,
                    size: bytes.len() as u64,
                },
            ));
        }
        self.record(encoder, in_flight, &volume_copies, &buffer_copies);

        // A batch from before a reset is of slots that wait again.
        let encoding = self.worker.as_ref().map_or(0, Worker::pending);
        let waiting = (self.slots.pending() + encoding).min(self.slots.count());
        self.report(volume_copies.len(), waiting);
        Ok(VoxelFrame {
            bindings: self.bindings,
            window: catalog::VoxelWindow {
                origin: self.slots.origin_blocks().to_array(),
                pending: waiting as u32,
            },
        })
    }

    /// Records the copies out of frame `in_flight`'s staging buffer: into
    /// the texture, and into the buffers given with theirs.
    fn record(
        &mut self,
        encoder: &backend::CommandEncoder,
        in_flight: usize,
        volume_copies: &[rhi::VolumeCopy],
        buffer_copies: &[(backend::BufferHandle, rhi::BufferCopy)],
    ) {
        let staging = self.staging[in_flight].handle();
        let transition =
            |from, to| backend::TextureTransition::color(self.texture.handle(), from, to);
        let fresh = std::mem::take(&mut self.fresh);
        let before = if fresh {
            rhi::TextureUse::Undefined
        } else {
            rhi::TextureUse::AnyShaderRead
        };
        if !volume_copies.is_empty() {
            encoder.transition_textures(&[transition(before, rhi::TextureUse::CopyDst)]);
            encoder.copy_buffer_to_volume(staging, self.texture.handle(), volume_copies);
            encoder.transition_textures(&[transition(
                rhi::TextureUse::CopyDst,
                rhi::TextureUse::AnyShaderRead,
            )]);
        } else if before == rhi::TextureUse::Undefined {
            // Shaders see that no slot holds anything, but still bind it.
            encoder.transition_textures(&[transition(before, rhi::TextureUse::AnyShaderRead)]);
        }
        if fresh || !buffer_copies.is_empty() {
            encoder.transition_buffers(rhi::BufferUse::AnyShaderRead, rhi::BufferUse::CopyDst);
            if fresh {
                // The materials not built yet, past those copied now, so the
                // two need no order.
                let built = buffer_copies
                    .iter()
                    .find(|(buffer, _)| *buffer == self.materials.handle())
                    .map_or(0, |(_, copy)| copy.dst_offset + copy.size);
                let rest = self.materials.size() - built;
                if rest > 0 {
                    encoder.fill_buffer(self.materials.handle(), built, rest, 0);
                }
            }
            for (buffer, copy) in buffer_copies {
                encoder.copy_buffer(staging, *buffer, &[*copy]);
            }
            encoder.transition_buffers(rhi::BufferUse::CopyDst, rhi::BufferUse::AnyShaderRead);
        }
    }

    /// Counts `sections` uploaded, and logs what filling the window took
    /// once none are `waiting`.
    fn report(&mut self, sections: usize, waiting: usize) {
        let Some(fill) = &mut self.fill else {
            return;
        };
        fill.sections += sections;
        fill.bytes += sections * SECTION_BYTES;
        if waiting == 0 && self.worker.is_some() {
            tracing::info!(
                "Voxel window of {} × {} × {} blocks filled in {} ms: {} sections, {} KiB uploaded",
                self.size[0],
                self.size[1],
                self.size[2],
                fill.started.elapsed().as_millis(),
                fill.sections,
                fill.bytes >> 10
            );
            self.fill = None;
        }
    }

    /// The sections `mesh` covers changed, blocks or light.
    pub fn mark_meshed(&mut self, mesh: &ChunkMeshData) {
        let bottom = mesh.min_y.div_euclid(16);
        for index in mesh.replaced.clone() {
            self.slots
                .mark_dirty(IVec3::new(mesh.pos.x, bottom + index, mesh.pos.z));
        }
    }

    /// Column `pos` unloaded.
    pub fn mark_unloaded(&mut self, pos: ChunkPos) {
        self.slots.mark_column_dirty(pos);
    }

    /// Every chunk went, as when the world changes.
    pub fn reset(&mut self) {
        self.slots.reset();
    }

    /// Ends the worker and frees the GPU objects, which the GPU must be
    /// done with.
    pub fn destroy(self, device: &backend::Device) {
        drop(self.worker);
        self.texture.destroy(device);
        for buffer in self
            .staging
            .into_iter()
            .chain([self.slot_buffer, self.materials])
        {
            buffer.destroy(device);
        }
    }
}
