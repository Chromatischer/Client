//! A native shader pack: built with `pomme-shader` on a worker when the
//! pack is selected, its passes joined to every world frame shape with
//! their pipelines made, and what its shaders read about the frame.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use pomme_shader::source::{FolderSource, PackSource};

use super::clock::Moment;
use super::graph::ShaderFrame;
use super::graph::tools::{self, Viewable};
use super::graph::vanilla::PackGraphs;
use super::rhi::backend;

/// Whether `path` holds a native pack rather than an Iris one.
pub fn is_native(path: &Path) -> bool {
    path.join(pomme_shader::native::MANIFEST).is_file()
}

pub struct NativePack {
    pub name: String,
    graphs: PackGraphs,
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
        let graphs = PackGraphs::native(pack.graph)?;
        Ok(Self {
            name: format!("{} {}", pack.name, pack.version),
            graphs,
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
    /// time and `view` the camera.
    pub fn frame(
        in_flight: usize,
        size: [u32; 2],
        moment: Moment,
        view: pomme_shader::catalog::View,
    ) -> ShaderFrame {
        ShaderFrame {
            in_flight,
            screen: size,
            output: size,
            seconds: moment.seconds,
            delta: moment.delta,
            index: moment.index,
            view,
        }
    }

    /// Whether the pack's textures can be made at frame size `size`.
    pub fn fits(&self, device: &backend::Device, size: [u32; 2]) -> bool {
        self.graphs.fits(device, size)
    }

    /// Frees the pack's GPU objects, which the GPU must be done with.
    pub fn destroy(mut self, device: &backend::Device) {
        self.graphs.destroy(device);
    }
}
