//! Blocks a piston is moving, drawn as terrain: meshed each frame by
//! `MeshDispatcher::mesh_moving_block` and drawn through the chunk pipelines
//! with a one-instance origin per block, like vanilla's `solidMovingBlock`,
//! `cutoutMovingBlock` and `translucentMovingBlock` render types.

use super::buffer::{ChunkMeta, Layer};
use super::mesher::{MovingBlockMesh, PackedVertex, QuadRecord};
use crate::renderer::{MAX_FRAMES_IN_FLIGHT, rhi};

/// One moving block's mesh and the cell its vertices are relative to.
pub struct MovingBlockRender {
    pub origin: [i32; 3],
    pub mesh: MovingBlockMesh,
}

/// Starting room for a large contraption: 12 blocks per piston and a few
/// pistons. A frame with more grows its buffers.
const INITIAL_BLOCKS: usize = 256;

#[derive(Clone, Copy)]
struct Draw {
    vertex_offset: i32,
    first_index: u32,
    solid_count: u32,
    cutout_count: u32,
    translucent_count: u32,
}

/// A host-visible buffer that's replaced by a bigger one when a frame needs
/// more room.
struct Mapped {
    buffer: rhi::backend::Buffer,
    capacity: usize,
    usage: rhi::BufferUsages,
    name: &'static str,
}

impl Mapped {
    fn new(
        device: &rhi::backend::Device,
        capacity: usize,
        usage: rhi::BufferUsages,
        name: &'static str,
    ) -> Self {
        let buffer = rhi::backend::Buffer::new(
            device,
            name,
            capacity as u64,
            usage,
            rhi::MemoryLocation::Host,
        );
        Self {
            buffer,
            capacity,
            usage,
            name,
        }
    }

    /// Writes `bytes`, first growing the buffer if they don't fit, which
    /// it returns whether it did. Only safe once this frame's fence has
    /// signalled.
    fn write(&mut self, device: &rhi::backend::Device, bytes: &[u8]) -> bool {
        let grow = bytes.len() > self.capacity;
        if grow {
            let capacity = bytes.len().max(self.capacity * 2);
            let old = std::mem::replace(self, Self::new(device, capacity, self.usage, self.name));
            old.destroy(device);
        }
        self.buffer.write(bytes);
        grow
    }

    fn destroy(self, device: &rhi::backend::Device) {
        self.buffer.destroy(device);
    }
}

struct FrameBuffers {
    vertices: Mapped,
    indices: Mapped,
    meta: Mapped,
    records: Mapped,
    /// `records` as the chunk store's `RECORDS_LAYOUT` binds an arena's.
    records_group: rhi::backend::BindGroup,
}

impl FrameBuffers {
    fn bind_records(
        &mut self,
        device: &rhi::backend::Device,
        layout: rhi::backend::BindGroupLayout,
    ) {
        let records = (
            0,
            rhi::backend::BindingResource::storage(
                &self.records.buffer,
                self.records.capacity as u64,
            ),
        );
        self.records_group.replace(device, layout, &[records]);
    }
}

pub struct MovingBlockBuffers {
    frames: Vec<FrameBuffers>,
    draws: Vec<Draw>,
    records_layout: rhi::backend::BindGroupLayout,
}

impl MovingBlockBuffers {
    /// Buffers whose quad records bind with `records_layout`, the chunk
    /// store's.
    pub fn new(
        device: &rhi::backend::Device,
        records_layout: rhi::backend::BindGroupLayout,
    ) -> Self {
        let frames = (0..MAX_FRAMES_IN_FLIGHT)
            .map(|_| FrameBuffers {
                vertices: Mapped::new(
                    device,
                    INITIAL_BLOCKS * 24 * 4 * size_of::<PackedVertex>(),
                    rhi::BufferUsages::VERTEX,
                    "moving_block_vertices",
                ),
                indices: Mapped::new(
                    device,
                    INITIAL_BLOCKS * 24 * 6 * size_of::<u32>(),
                    rhi::BufferUsages::INDEX,
                    "moving_block_indices",
                ),
                meta: Mapped::new(
                    device,
                    INITIAL_BLOCKS * size_of::<ChunkMeta>(),
                    rhi::BufferUsages::VERTEX,
                    "moving_block_meta",
                ),
                records: Mapped::new(
                    device,
                    INITIAL_BLOCKS * 24 * size_of::<QuadRecord>(),
                    rhi::BufferUsages::STORAGE,
                    "moving_block_records",
                ),
                records_group: rhi::backend::BindGroup::default(),
            })
            .map(|mut frame| {
                frame.bind_records(device, records_layout);
                frame
            })
            .collect();
        Self {
            frames,
            draws: Vec::new(),
            records_layout,
        }
    }

    /// Copies this frame's blocks into `frame`'s buffers, after its fence.
    pub fn upload(
        &mut self,
        device: &rhi::backend::Device,
        frame: usize,
        blocks: &[MovingBlockRender],
    ) {
        self.draws.clear();
        let mut vertices: Vec<PackedVertex> = Vec::new();
        let mut records: Vec<QuadRecord> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut meta: Vec<ChunkMeta> = Vec::new();
        for block in blocks {
            let mesh = &block.mesh;
            self.draws.push(Draw {
                vertex_offset: vertices.len() as i32,
                first_index: indices.len() as u32,
                solid_count: mesh.solid.len() as u32,
                cutout_count: mesh.cutout.len() as u32,
                translucent_count: mesh.translucent.len() as u32,
            });
            vertices.extend_from_slice(&mesh.vertices);
            records.extend_from_slice(&mesh.records);
            indices.extend_from_slice(&mesh.solid);
            indices.extend_from_slice(&mesh.cutout);
            indices.extend_from_slice(&mesh.translucent);
            meta.push(ChunkMeta::instance(block.origin));
        }
        let buffers = &mut self.frames[frame];
        buffers
            .vertices
            .write(device, bytemuck::cast_slice(&vertices));
        if buffers
            .records
            .write(device, bytemuck::cast_slice(&records))
        {
            buffers.bind_records(device, self.records_layout);
        }
        buffers
            .indices
            .write(device, bytemuck::cast_slice(&indices));
        buffers.meta.write(device, bytemuck::cast_slice(&meta));
    }

    /// Draws the uploaded blocks' quads of `layer`; the caller binds the
    /// matching chunk pipeline first. With `records`, their quad records are
    /// bound at that set, as the chunk store binds an arena's.
    pub fn draw(
        &self,
        pass: &rhi::backend::RenderPassEncoder,
        frame: usize,
        layer: Layer,
        records: Option<u32>,
    ) {
        if self.draws.is_empty() {
            return;
        }
        let buffers = &self.frames[frame];
        if let Some(set) = records {
            pass.set_bind_group(set, buffers.records_group);
        }
        pass.set_vertex_buffer(0, buffers.vertices.buffer.handle());
        pass.set_vertex_buffer(1, buffers.meta.buffer.handle());
        pass.set_index_buffer(buffers.indices.buffer.handle());
        for (instance, draw) in self.draws.iter().enumerate() {
            let (first, count) = match layer {
                Layer::Solid => (draw.first_index, draw.solid_count),
                Layer::Cutout => (draw.first_index + draw.solid_count, draw.cutout_count),
                Layer::Translucent => (
                    draw.first_index + draw.solid_count + draw.cutout_count,
                    draw.translucent_count,
                ),
            };
            if count > 0 {
                pass.draw_indexed(count, 1, first, draw.vertex_offset, instance as u32);
            }
        }
    }

    pub fn destroy(&mut self, device: &rhi::backend::Device) {
        for frame in self.frames.drain(..) {
            frame.records_group.destroy(device);
            for buffer in [frame.vertices, frame.indices, frame.meta, frame.records] {
                buffer.destroy(device);
            }
        }
    }
}
