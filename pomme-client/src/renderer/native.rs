//! A native shader pack: built with `pomme-shader` on a worker when the
//! pack is selected, its passes joined to every world frame shape with
//! their pipelines made, and what its shaders read about the frame.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use pomme_shader::catalog::View;
use pomme_shader::classes::Source;
use pomme_shader::ir::PassKind;
use pomme_shader::source::{FolderSource, PackSource};

use super::chunk::atlas::TextureAtlas;
use super::clock::Moment;
use super::graph::ShaderFrame;
use super::graph::tools::{self, Viewable};
use super::graph::vanilla::PackGraphs;
use super::rhi::backend;
use super::voxels::{VoxelFrame, VoxelWorld};
use crate::world::block::render_assets::BlockRenderView;
use crate::world::chunk::ChunkStore;

/// Whether `path` holds a native pack rather than an Iris one.
pub fn is_native(path: &Path) -> bool {
    path.join(pomme_shader::native::MANIFEST).is_file()
}

pub struct NativePack {
    pub name: String,
    graphs: PackGraphs,
    /// Whether a pass draws distant terrain.
    pub draws_distant: bool,
    /// The camera of the last frame it drew, if the next one follows it.
    last_view: Option<View>,
    /// The voxel window, if the pack asks for one, from its first frame on.
    voxels: Option<VoxelWorld>,
}

/// What the voxel window is made from: the world's models and chunks, and
/// where the eye is.
pub struct VoxelSource<'a> {
    pub view: BlockRenderView<'a>,
    pub atlas: &'a TextureAtlas,
    pub chunks: &'a ChunkStore,
    pub eye: glam::DVec3,
}

impl NativePack {
    /// Builds the pack in folder `path`. A pack that doesn't build gives
    /// every finding, rendered with the pack's lines.
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_source(&FolderSource::open(path).map_err(|d| d.to_string())?)
    }

    /// Builds the pack `source` holds, as [`Self::load`] does.
    pub fn from_source(source: &dyn PackSource) -> Result<Self, String> {
        let pack = pomme_shader::native::build(source)
            .map_err(|d| pomme_shader::native::render(&d, source))?;
        let draws_distant = pack.graph.passes.iter().any(|pass| match &pass.kind {
            PassKind::Geometry { draws } => {
                draws.iter().any(|d| d.class.source() == Source::Distant)
            }
            _ => false,
        });
        let graphs = PackGraphs::native(pack.graph)?;
        Ok(Self {
            name: format!("{} {}", pack.name, pack.version),
            graphs,
            draws_distant,
            last_view: None,
            voxels: None,
        })
    }

    /// The passes the debug tools can bypass, in the pack's order.
    pub fn bypassable(&self) -> Vec<String> {
        tools::bypassable(self.graphs.pack())
    }

    /// The resources the debug tools can show, in the pack's order.
    pub fn viewable(&self) -> Vec<Viewable> {
        tools::viewable(self.graphs.pack())
    }

    /// Makes every shape's pipelines through `cache`, for frames drawn into
    /// a swapchain of format `swapchain`, until `cancel` is set. Runs on a
    /// shader pack worker with [`Self::load`] (see [`super::packs`]).
    pub fn make_pipelines(
        &mut self,
        device: &backend::Device,
        cache: Option<&backend::PipelineCache>,
        swapchain: backend::Format,
        cancel: &AtomicBool,
    ) -> Result<(), String> {
        self.graphs.check_textures(device)?;
        let engine = |name: &str| super::frame::engine_format(name, swapchain);
        self.graphs.make_pipelines(device, cache, &engine, cancel)
    }

    /// The world frame's executors, with the pack's passes.
    pub fn graphs(&mut self) -> &mut PackGraphs {
        &mut self.graphs
    }

    /// What this frame's shaders read: `in_flight` names the frame's
    /// uniform buffers, `size` the render and output size, `moment` the
    /// time, `distances` how far loaded and distant terrain draw, in blocks,
    /// `voxels` what [`Self::update_voxels`] gave and `view` the camera,
    /// which this gives the last frame's too: its own where the pack starts
    /// over, as its first frame does and the next after its textures were
    /// freed.
    pub fn frame(
        &mut self,
        in_flight: usize,
        size: [u32; 2],
        moment: Moment,
        mut view: View,
        distances: [f32; 2],
        voxels: Option<VoxelFrame>,
    ) -> ShaderFrame {
        let last = self.last_view.filter(|_| self.graphs.has_textures());
        view.follow(last.as_ref());
        self.last_view = Some(view);
        ShaderFrame {
            in_flight,
            screen: size,
            output: size,
            seconds: moment.seconds,
            delta: moment.delta,
            index: moment.index,
            render_distance: distances[0],
            distant_distance: distances[1],
            view,
            voxels,
        }
    }

    /// The world the pack drew is gone, and the GPU done with it: what it
    /// kept from frame to frame starts over.
    pub fn reset(&mut self) {
        self.graphs.reset();
        self.last_view = None;
        if let Some(voxels) = &mut self.voxels {
            voxels.reset();
        }
    }

    /// The voxel window, to tell of changes in the world.
    pub fn voxels_mut(&mut self) -> Option<&mut VoxelWorld> {
        self.voxels.as_mut()
    }

    /// Frees the voxel window, which the GPU must be done with; the next
    /// frame makes it again. For when the block atlas or models change.
    pub fn forget_voxels(&mut self, device: &backend::Device) {
        if let Some(voxels) = self.voxels.take() {
            voxels.destroy(device);
        }
    }

    /// Records this frame's changes to the voxel window, making it first if
    /// it isn't; `None` for a pack that doesn't ask for one.
    pub fn update_voxels(
        &mut self,
        device: &backend::Device,
        encoder: &backend::CommandEncoder,
        in_flight: usize,
        source: &VoxelSource<'_>,
    ) -> Result<Option<VoxelFrame>, String> {
        let Some(size) = self.graphs.pack().voxels else {
            return Ok(None);
        };
        let table = source.view.block_state_table();
        if self.voxels.as_ref().is_some_and(|v| !v.is_for(table)) {
            device.wait_idle();
            self.forget_voxels(device);
        }
        let voxels = match &mut self.voxels {
            Some(voxels) => voxels,
            None => self
                .voxels
                .insert(VoxelWorld::new(device, size, table, source.atlas)?),
        };
        let VoxelSource {
            view,
            atlas,
            chunks,
            eye,
        } = *source;
        voxels
            .update(encoder, in_flight, view, atlas, chunks, eye)
            .map(Some)
    }

    /// Whether a frame of size `size` has textures or the voxel window to
    /// make and the free GPU memory doesn't fit them.
    pub fn short_of_memory(&self, device: &backend::Device, size: [u32; 2]) -> bool {
        let window = self.graphs.pack().voxels.filter(|_| self.voxels.is_none());
        let window = window.map(super::voxels::volume_bytes);
        self.graphs.short_of_memory(device, size, window)
    }

    /// Whether it holds textures or a voxel window.
    pub fn holds_memory(&self) -> bool {
        self.graphs.has_textures() || self.voxels.is_some()
    }

    /// Frees the pack's textures and voxel window, which the GPU must be
    /// done with; its next frame makes them again and starts over.
    pub fn free_memory(&mut self, device: &backend::Device) {
        self.graphs.free_textures(device);
        self.forget_voxels(device);
    }

    /// Whether the pack's textures can be made at frame size `size`.
    pub fn fits(&self, device: &backend::Device, size: [u32; 2]) -> bool {
        self.graphs.fits(device, size)
    }

    /// Frees the pack's GPU objects, which the GPU must be done with.
    pub fn destroy(mut self, device: &backend::Device) {
        self.graphs.destroy(device);
        self.forget_voxels(device);
    }
}
