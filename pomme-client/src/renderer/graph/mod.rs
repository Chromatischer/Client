//! The frame graph executor: compiles a [`FrameGraph`] with `pomme-shader`
//! and plans it once, then records it every frame. The vanilla frame is
//! such a graph ([`vanilla`]), and a native shader pack's passes join it.
//!
//! The executor records the transitions the plan calls for, begins and ends
//! render passes with the compiled load and store operations, sharing one
//! between consecutive passes over the same targets, and hands each engine
//! pass to the engine through [`Hooks`]. It allocates the graph's own
//! textures and records its full-screen, compute and copy passes itself
//! ([`gpu`]); for a geometry pass it binds each class's pipeline and the
//! engine draws the class's geometry.

pub mod gpu;
pub mod plan;
pub mod vanilla;

pub use gpu::ShaderFrame;
pub use plan::EngineMode;
use plan::{From, Group, Load, Plan, Step, Transition};
use pomme_shader::classes::Class;
use pomme_shader::graph::{self as compiler, StoreOp, Use};
use pomme_shader::ir::{Access, FrameGraph, ResourceId, ResourceKind};

use crate::renderer::pipelines::shaderpack::PackBinding;
use crate::renderer::rhi::{self, backend};

/// An image the engine owns, as it binds it for one frame. Engine images
/// have one mip and one layer.
#[derive(Clone, Copy)]
pub struct EngineTexture {
    pub texture: backend::TextureHandle,
    pub format: backend::Format,
    pub extent: rhi::Extent,
    /// The use it is in when the frame starts.
    pub current: Use,
    /// The use it must be in when the frame ends, if any.
    pub exit: Option<Use>,
    /// What a render pass that clears it clears it to this frame, in place
    /// of the graph's value: the fog color changes every frame.
    pub clear: Option<[f32; 4]>,
}

/// What a pass records into.
pub enum Target<'a> {
    Render(&'a mut backend::RenderPassEncoder),
    Commands(&'a backend::CommandEncoder),
}

/// The engine's side of a frame.
pub trait Hooks {
    /// The device the frame records with.
    fn device(&self) -> &backend::Device;

    /// Engine image `name` this frame, or `None` if the engine lacks it.
    fn engine_texture(&mut self, name: &str) -> Option<EngineTexture>;

    /// What a graph with its own textures or shader passes reads about the
    /// frame; `None` if the engine runs no such graph.
    fn shader_frame(&mut self) -> Option<ShaderFrame> {
        None
    }

    /// Records engine pass `name`.
    fn engine_pass(&mut self, name: &str, target: Target<'_>);

    /// Draws the engine's geometry of `class` into the open render pass
    /// with `binding`: a geometry pass's pipeline for the class and its
    /// groups 0 to 2.
    fn geometry(
        &mut self,
        _class: Class,
        _render: &mut backend::RenderPassEncoder,
        _binding: &PackBinding,
    ) {
    }

    /// Pass `name`, an engine pass if `engine`, is recorded: where a GPU
    /// timer stamps its end.
    fn pass_recorded(&mut self, encoder: &backend::CommandEncoder, name: &str, engine: bool);
}

/// An image as one frame records it: an engine image, or a texture the
/// graph owns.
#[derive(Clone, Copy)]
struct Image {
    /// The view of every mip.
    texture: backend::TextureHandle,
    format: backend::Format,
    /// Mip 0's size.
    extent: rhi::Extent,
    /// An engine image's use when the frame starts.
    current: Use,
    exit: Option<Use>,
    clear: Option<[f32; 4]>,
    /// Mips of a graph-owned texture; 0 for an engine image.
    owned_mips: u32,
}

impl std::convert::From<EngineTexture> for Image {
    fn from(t: EngineTexture) -> Self {
        Self {
            texture: t.texture,
            format: t.format,
            extent: t.extent,
            current: t.current,
            exit: t.exit,
            clear: t.clear,
            owned_mips: 0,
        }
    }
}

/// A graph built once and recorded every frame by [`Self::execute`].
pub struct Executor {
    plan: Plan,
    graph: FrameGraph,
    /// This frame's images, per IR resource.
    bound: Vec<Image>,
    /// Scratch for each barrier's transitions.
    barriers: Vec<backend::TextureTransition>,
    /// The graph's own textures and shader passes, if it has any.
    gpu: Option<gpu::Gpu>,
}

impl Executor {
    /// Compiles and plans `graph`; `mode` says how each engine pass
    /// records.
    pub fn new(
        graph: FrameGraph,
        mode: &dyn Fn(&str) -> Option<EngineMode>,
    ) -> Result<Self, String> {
        let compiled = compiler::compile(&graph).map_err(|diagnostics| {
            diagnostics
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        })?;
        let plan = plan::plan(&graph, &compiled, mode)?;
        Ok(Self {
            plan,
            gpu: gpu::needed(&graph).then(gpu::Gpu::default),
            graph,
            bound: Vec::new(),
            barriers: Vec::new(),
        })
    }

    /// Drops the bind groups the executor made, and its textures if
    /// `textures`, which the GPU must be done with: the views they name
    /// changed.
    pub fn forget_views(&mut self, device: &backend::Device, textures: bool) {
        if let Some(gpu) = &mut self.gpu {
            gpu.forget_views(device, textures);
        }
    }

    /// Makes the pipelines of the graph's shader passes ahead of its first
    /// frame, through `cache`, for the formats `engine` gives the engine's
    /// images by name. A shader pack's worker calls it while the render
    /// thread draws (see [`gpu::Gpu::make_pipelines`]).
    pub fn make_pipelines(
        &mut self,
        device: &backend::Device,
        cache: Option<&backend::PipelineCache>,
        engine: &dyn Fn(&str) -> Option<backend::Format>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<(), String> {
        let Some(gpu) = &mut self.gpu else {
            return Ok(());
        };
        let graph = &self.graph;
        // Before a render pass is made for a format the device can't draw
        // into, which would fail outright.
        gpu::check_formats(device, graph)?;
        let format = |id: ResourceId| match &graph.resources.get(id.0 as usize)?.kind {
            ResourceKind::Engine { name, .. } => engine(name),
            ResourceKind::Texture(_) => None,
        };
        gpu.make_pipelines(device, cache, graph, &format, Some(cancel))
    }

    /// Frees what the executor made on the GPU, which must be done with it.
    pub fn destroy(&mut self, device: &backend::Device) {
        if let Some(gpu) = &mut self.gpu {
            gpu.destroy(device);
        }
    }

    /// Records the frame, leaving each engine image in its exit use. Fails,
    /// recording nothing, if the engine lacks an image the graph names or
    /// the graph's textures or pipelines can't be made.
    pub fn execute(
        &mut self,
        encoder: &backend::CommandEncoder,
        hooks: &mut dyn Hooks,
    ) -> Result<(), String> {
        let Self {
            plan,
            graph,
            bound,
            barriers,
            gpu,
        } = self;
        bound.clear();
        for resource in &graph.resources {
            let image = match &resource.kind {
                ResourceKind::Engine { name, .. } => hooks
                    .engine_texture(name)
                    .ok_or_else(|| format!("the engine lacks image `{name}`"))?
                    .into(),
                // Filled in below, once the textures are made.
                ResourceKind::Texture(_) => Image {
                    texture: backend::TextureHandle::default(),
                    format: backend::Format::default(),
                    extent: rhi::Extent {
                        width: 1,
                        height: 1,
                    },
                    current: Use::Undefined,
                    exit: None,
                    clear: None,
                    owned_mips: 0,
                },
            };
            bound.push(image);
        }
        let frame = match gpu {
            Some(gpu) => {
                let frame = hooks
                    .shader_frame()
                    .ok_or("the engine gives no frame values for the graph's shaders")?;
                let engine = |id: ResourceId| {
                    let image = bound.get(id.0 as usize)?;
                    Some((image.texture, image.format))
                };
                gpu.prepare(hooks.device(), graph, &frame, &engine)?;
                for (index, image) in bound.iter_mut().enumerate() {
                    if let Some((texture, format, [width, height], mips)) =
                        gpu.texture(ResourceId(index as u32))
                    {
                        image.texture = texture;
                        image.format = format;
                        image.extent = rhi::Extent { width, height };
                        image.owned_mips = mips;
                    }
                }
                Some(frame)
            }
            None => None,
        };
        let gpu = gpu.as_mut();

        let mut open: Option<backend::RenderPassEncoder> = None;
        for (index, step) in plan.passes.iter().enumerate() {
            let opening = match step.group {
                Some((group, true)) => Some(&plan.groups[group]),
                _ => None,
            };
            if (step.mode == EngineMode::Commands || opening.is_some())
                && let Some(pass) = open.take()
            {
                pass.end();
            }
            barriers.clear();
            for t in &step.transitions {
                push_barriers(barriers, bound, plan, gpu.as_deref(), t, opening);
            }
            if !barriers.is_empty() {
                encoder.transition_textures(barriers);
            }
            if let Some(group) = opening {
                open = Some(begin(bound, gpu.as_deref(), hooks.device(), encoder, group));
            }
            match (&step.step, step.mode, open.as_mut()) {
                (Step::Engine(name), EngineMode::Render, Some(render)) => {
                    hooks.engine_pass(name, Target::Render(render));
                }
                (Step::Engine(name), EngineMode::Commands, _) => {
                    hooks.engine_pass(name, Target::Commands(encoder));
                }
                (Step::Fullscreen { .. }, _, Some(render)) => {
                    if let (Some(gpu), Some(frame)) = (gpu.as_deref(), &frame) {
                        let target = plan.groups[step.group.map_or(0, |(g, _)| g)].color[0];
                        let size = mip_extent(bound, target.image, target.mip);
                        gpu.draw(render, index, frame.in_flight, size);
                    }
                }
                (Step::Compute { .. }, _, _) => {
                    if let (Some(gpu), Some(frame)) = (gpu.as_deref(), &frame) {
                        gpu.dispatch(encoder, graph, index, frame);
                    }
                }
                (Step::Copy { from, to }, _, _) => copy(encoder, bound, *from, *to),
                (Step::Geometry, _, Some(render)) => {
                    if let (Some(gpu), Some(frame)) = (gpu.as_deref(), &frame) {
                        for (class, binding) in gpu.geometry(index, frame.in_flight) {
                            hooks.geometry(class, render, &binding);
                        }
                    }
                }
                // The planner opens a render pass before every pass that
                // draws in one.
                (Step::Engine(_) | Step::Fullscreen { .. } | Step::Geometry, _, None) => {
                    debug_assert!(false, "no render pass is open");
                }
            }
            let engine = matches!(step.step, Step::Engine(_));
            hooks.pass_recorded(encoder, &step.name, engine);
        }
        if let Some(pass) = open {
            pass.end();
        }
        barriers.clear();
        for &(image, left) in &plan.engine_final {
            let texture = &bound[image.0 as usize];
            if let Some(exit) = texture.exit
                && texture_use(exit) != texture_use(left)
            {
                barriers.push(backend::TextureTransition::color(
                    texture.texture,
                    texture_use(left),
                    texture_use(exit),
                ));
            }
        }
        if !barriers.is_empty() {
            encoder.transition_textures(barriers);
        }
        if let Some(gpu) = gpu {
            gpu.recorded();
        }
        Ok(())
    }
}

/// The size of mip `mip` of `image`.
fn mip_extent(bound: &[Image], image: ResourceId, mip: u32) -> [u32; 2] {
    let e = bound[image.0 as usize].extent;
    [e.width, e.height].map(|v| (v >> mip.min(31)).max(1))
}

/// The view of mip `mip` of `image`: an engine image's only view, or one
/// mip of a graph-owned texture.
fn mip_view(
    bound: &[Image],
    gpu: Option<&gpu::Gpu>,
    image: ResourceId,
    mip: u32,
) -> backend::TextureHandle {
    match gpu.and_then(|g| g.mip(image, mip)) {
        Some((view, _)) => view,
        None => bound[image.0 as usize].texture,
    }
}

/// Begins the render pass of `group`.
fn begin(
    bound: &[Image],
    gpu: Option<&gpu::Gpu>,
    device: &backend::Device,
    encoder: &backend::CommandEncoder,
    group: &Group,
) -> backend::RenderPassEncoder {
    // The RHI stores every color target as the first says.
    let color_store = if group.color.iter().any(|a| a.store == StoreOp::Store) {
        rhi::StoreOp::Store
    } else {
        rhi::StoreOp::Discard
    };
    let mut colors = group.color.iter().map(|a| {
        let image = &bound[a.image.0 as usize];
        backend::ColorAttachment {
            texture: mip_view(bound, gpu, a.image, a.mip),
            format: image.format,
            load: match a.load {
                Load::Keep => rhi::LoadOp::Load,
                Load::Clear(c) => rhi::LoadOp::Clear(image.clear.unwrap_or(c)),
            },
            store: color_store,
        }
    });
    let depth = group.depth.map(|a| backend::DepthAttachment {
        texture: mip_view(bound, gpu, a.image, a.mip),
        load: match a.load {
            Load::Keep => rhi::LoadOp::Load,
            Load::Clear(d) => rhi::LoadOp::Clear(d),
        },
        store: store(a.store),
    });
    let first = group
        .color
        .first()
        .map(|a| (a.image, a.mip))
        .or(group.depth.map(|a| (a.image, a.mip)));
    // The planner gives every render pass a target.
    let [width, height] = first.map_or([1, 1], |(image, mip)| mip_extent(bound, image, mip));
    encoder.begin_render_pass(
        device,
        &backend::RenderPassDesc {
            color: colors.next(),
            extra_colors: colors.collect(),
            depth,
            extent: rhi::Extent { width, height },
        },
    )
}

/// Blits mip `from` into mip `to`, scaled to fit.
fn copy(encoder: &backend::CommandEncoder, bound: &[Image], from: Access, to: Access) {
    let level = |a: Access| a.mip.unwrap_or(0);
    encoder.blit(
        bound[from.resource.0 as usize].texture,
        bound[to.resource.0 as usize].texture,
        &rhi::Blit {
            src_level: level(from),
            src_size: mip_extent(bound, from.resource, level(from)),
            dst_level: level(to),
            dst_size: mip_extent(bound, to.resource, level(to)),
            layers: 1,
        },
    );
}

/// Pushes the RHI barriers `t` needs. A graph-owned texture moves mip by
/// mip, each from the use the previous frame left it in when `t` leaves
/// the frame's entry.
fn push_barriers(
    out: &mut Vec<backend::TextureTransition>,
    bound: &[Image],
    plan: &Plan,
    gpu: Option<&gpu::Gpu>,
    t: &Transition,
    opening: Option<&Group>,
) {
    let image = &bound[t.image.0 as usize];
    let cleared = |mip: u32| {
        opening.is_some_and(|g| {
            let color = g
                .color
                .iter()
                .any(|a| a.image == t.image && a.mip == mip && a.load != Load::Keep);
            let depth = g
                .depth
                .is_some_and(|a| a.image == t.image && a.mip == mip && a.load != Load::Keep);
            color || depth
        })
    };
    match gpu.filter(|_| image.owned_mips > 0) {
        None => {
            let from = match t.from {
                From::Use(usage) => usage,
                From::Entry => image.current,
            };
            if needs_barrier(from, t.to, cleared(0)) {
                out.push(backend::TextureTransition::color(
                    image.texture,
                    texture_use(from),
                    texture_use(t.to),
                ));
            }
        }
        Some(gpu) => {
            let mips = match t.mip {
                Some(mip) => mip..mip + 1,
                None => 0..image.owned_mips,
            };
            for mip in mips.filter(|m| *m < image.owned_mips) {
                let from = match t.from {
                    From::Use(usage) => usage,
                    From::Entry => gpu.entry(plan, t.image, mip),
                };
                if needs_barrier(from, t.to, cleared(mip)) {
                    out.push(backend::TextureTransition {
                        range: rhi::TextureRange {
                            first_mip: mip,
                            ..rhi::TextureRange::BASE
                        },
                        ..backend::TextureTransition::color(
                            image.texture,
                            texture_use(from),
                            texture_use(t.to),
                        )
                    });
                }
            }
        }
    }
}

/// Whether moving from `from` to `to` needs a barrier. None is needed
/// between uses the RHI knows as one, except storage writes and copies,
/// which no render pass orders; nor into an attachment its render pass
/// `cleared` when the pass's dependency covers what the image was in: it
/// starts from `Undefined` and waits on earlier attachment writes, but not
/// on shader reads, transfers or presentation.
fn needs_barrier(from: Use, to: Use, cleared: bool) -> bool {
    let covered = matches!(
        from,
        Use::Undefined | Use::ColorAttachment | Use::DepthAttachment | Use::DepthTest
    );
    let moves = texture_use(from) != texture_use(to) || plan::unordered_write(to);
    moves && !(cleared && covered)
}

fn store(store: StoreOp) -> rhi::StoreOp {
    match store {
        StoreOp::Store => rhi::StoreOp::Store,
        StoreOp::Discard => rhi::StoreOp::Discard,
    }
}

/// The RHI's texture use for `usage`; a tested depth stays in the attachment
/// layout.
fn texture_use(usage: Use) -> rhi::TextureUse {
    match usage {
        Use::Undefined => rhi::TextureUse::Undefined,
        Use::ShaderRead => rhi::TextureUse::ShaderRead,
        Use::DepthRead => rhi::TextureUse::DepthRead,
        Use::ComputeRead => rhi::TextureUse::ComputeRead,
        Use::DepthComputeRead => rhi::TextureUse::DepthComputeRead,
        Use::StorageWrite => rhi::TextureUse::Storage,
        Use::CopySrc => rhi::TextureUse::CopySrc,
        Use::CopyDst => rhi::TextureUse::CopyDst,
        Use::ColorAttachment => rhi::TextureUse::ColorAttachment,
        Use::DepthAttachment | Use::DepthTest => rhi::TextureUse::DepthAttachment,
        Use::Present => rhi::TextureUse::Present,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Use; 12] = [
        Use::Undefined,
        Use::ShaderRead,
        Use::DepthRead,
        Use::ComputeRead,
        Use::DepthComputeRead,
        Use::StorageWrite,
        Use::CopySrc,
        Use::CopyDst,
        Use::ColorAttachment,
        Use::DepthAttachment,
        Use::DepthTest,
        Use::Present,
    ];

    /// A render pass that clears its target covers the move from what its
    /// dependency waits on, and from nothing else.
    #[test]
    fn a_cleared_target_elides_only_covered_barriers() {
        for to in [Use::ColorAttachment, Use::DepthAttachment] {
            for from in [
                Use::Undefined,
                Use::ColorAttachment,
                Use::DepthAttachment,
                Use::DepthTest,
            ] {
                assert!(!needs_barrier(from, to, true), "{from:?} -> {to:?}");
            }
            for from in [
                Use::ShaderRead,
                Use::DepthRead,
                Use::ComputeRead,
                Use::DepthComputeRead,
                Use::StorageWrite,
                Use::CopySrc,
                Use::CopyDst,
                Use::Present,
            ] {
                assert!(needs_barrier(from, to, true), "{from:?} -> {to:?}");
            }
        }
    }

    /// A kept target needs a barrier for every change of RHI use, and none
    /// between uses the RHI knows as one.
    #[test]
    fn a_kept_target_moves_on_every_change_of_use() {
        for from in ALL {
            for to in ALL.into_iter().filter(|u| *u != Use::Undefined) {
                assert_eq!(
                    needs_barrier(from, to, false),
                    texture_use(from) != texture_use(to) || plan::unordered_write(to),
                    "{from:?} -> {to:?}"
                );
            }
        }
        assert!(!needs_barrier(Use::DepthTest, Use::DepthAttachment, false));
        // Last frame's storage write or copy, and this frame's, on one
        // texture: nothing else orders them.
        assert!(needs_barrier(Use::StorageWrite, Use::StorageWrite, false));
        assert!(needs_barrier(Use::CopyDst, Use::CopyDst, false));
        assert!(needs_barrier(Use::DepthAttachment, Use::DepthRead, false));
    }
}
