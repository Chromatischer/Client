//! A native shader pack: built with `pomme-shader` on a worker when the
//! pack is selected, its passes joined to every world frame shape with
//! their pipelines made, and what its shaders read about the frame.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use pomme_shader::source::FolderSource;

use super::graph::ShaderFrame;
use super::graph::vanilla::NativeGraphs;
use super::rhi::backend;

/// Whether `path` holds a native pack rather than an Iris one.
pub fn is_native(path: &Path) -> bool {
    path.join(pomme_shader::native::MANIFEST).is_file()
}

pub struct NativePack {
    pub name: String,
    /// The pack's own graph, before it joins the frame.
    graph: pomme_shader::ir::FrameGraph,
    graphs: NativeGraphs,
    activated: Instant,
    last_frame: Instant,
    frames: u32,
}

impl NativePack {
    /// Builds the pack in folder `path`. A pack that doesn't build gives
    /// every finding, rendered with the pack's lines.
    pub fn load(path: &Path) -> Result<Self, String> {
        let source = FolderSource::open(path).map_err(|d| d.to_string())?;
        let pack = pomme_shader::native::build(&source)
            .map_err(|d| pomme_shader::native::render(&d, &source))?;
        let graphs = NativeGraphs::new(&pack.graph)?;
        let now = Instant::now();
        Ok(Self {
            name: format!("{} {}", pack.name, pack.version),
            graph: pack.graph,
            graphs,
            activated: now,
            last_frame: now,
            frames: 0,
        })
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
        let engine = |name: &str| super::frame::engine_format(name, swapchain);
        self.graphs.make_pipelines(device, cache, &engine, cancel)
    }

    /// Starts the pack's clock, as it starts drawing.
    pub fn restart_clock(&mut self) {
        let now = Instant::now();
        self.activated = now;
        self.last_frame = now;
        self.frames = 0;
    }

    /// The world frame's executors, with the pack's passes.
    pub fn graphs(&mut self) -> &mut NativeGraphs {
        &mut self.graphs
    }

    /// What this frame's shaders read: `in_flight` names the frame's
    /// uniform buffers, `size` the render and output size, `view` the
    /// camera.
    pub fn frame(
        &mut self,
        in_flight: usize,
        size: [u32; 2],
        view: pomme_shader::catalog::View,
    ) -> ShaderFrame {
        let now = Instant::now();
        let frame = ShaderFrame {
            in_flight,
            screen: size,
            output: size,
            seconds: now.duration_since(self.activated).as_secs_f32() % 3600.0,
            delta: now.duration_since(self.last_frame).as_secs_f32(),
            index: self.frames,
            view,
        };
        self.last_frame = now;
        self.frames = self.frames.wrapping_add(1);
        frame
    }

    /// Whether the pack's textures can be made at frame size `size`.
    pub fn fits(&self, device: &backend::Device, size: [u32; 2]) -> bool {
        super::graph::gpu::fits(device, &self.graph, size, size)
    }

    /// The swapchain was made again, its depth with it, and `resized`: drop
    /// what names the old views. The GPU is idle.
    pub fn swapchain_recreated(&mut self, device: &backend::Device, resized: bool) {
        self.graphs.forget_views(device, resized);
    }

    /// Frees the pack's GPU objects, which the GPU must be done with.
    pub fn destroy(mut self, device: &backend::Device) {
        self.graphs.destroy(device);
    }
}
