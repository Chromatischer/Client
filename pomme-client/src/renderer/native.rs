//! The active native shader pack: built with `pomme-shader` when the pack
//! is selected, its passes joined to every world frame shape, and what its
//! shaders read about the frame.

use std::path::Path;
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
            graphs,
            activated: now,
            last_frame: now,
            frames: 0,
        })
    }

    /// The world frame's executors, with the pack's passes.
    pub fn graphs(&mut self) -> &mut NativeGraphs {
        &mut self.graphs
    }

    /// What this frame's shaders read: `in_flight` names the frame's
    /// uniform buffer, `size` the render and output size.
    pub fn frame(&mut self, in_flight: usize, size: [u32; 2]) -> ShaderFrame {
        let now = Instant::now();
        let frame = ShaderFrame {
            in_flight,
            screen: size,
            output: size,
            seconds: now.duration_since(self.activated).as_secs_f32() % 3600.0,
            delta: now.duration_since(self.last_frame).as_secs_f32(),
            index: self.frames,
        };
        self.last_frame = now;
        self.frames = self.frames.wrapping_add(1);
        frame
    }

    /// Frees the pack's GPU objects, which the GPU must be done with.
    pub fn destroy(mut self, device: &backend::Device) {
        self.graphs.destroy(device);
    }
}
