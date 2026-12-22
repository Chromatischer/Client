//! The frame graph executor: compiles a [`FrameGraph`] with `pomme-shader`
//! and plans it once, then records it every frame. The vanilla frame is
//! such a graph ([`vanilla`]), and a shader pack's passes join it.
//!
//! The executor records the transitions the plan calls for, begins and ends
//! render passes with the compiled load and store operations, sharing one
//! between consecutive passes over the same targets, and hands each engine
//! pass to the engine through [`Hooks`]. It allocates the graph's own
//! textures ([`textures`]) and records its full-screen, compute and copy
//! passes itself ([`gpu`]); for a geometry pass it binds each class's
//! pipeline and the engine draws the class's geometry.

pub mod gpu;
pub mod plan;
pub mod textures;
pub mod tools;
pub mod vanilla;

pub use gpu::ShaderFrame;
pub use plan::EngineMode;
use plan::{Color, From, Group, Load, Plan, Step, Transition};
use pomme_shader::classes::Class;
use pomme_shader::graph::{self as compiler, StoreOp, Use};
use pomme_shader::ir::{Access, FrameGraph, ResourceId, ResourceKind};
use textures::{Textures, mip_size};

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

    /// What a clear to the engine's fog color clears to this frame.
    fn fog_color(&self) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }

    /// The graph's own textures are made, before anything records: where
    /// the engine makes what its passes bind of them, again if their
    /// generation changed.
    fn textures_ready(&mut self, _textures: &Textures) -> Result<(), String> {
        Ok(())
    }

    /// What a graph with its own textures or shader passes needs is made,
    /// and its passes record next: where a CPU timer stops for it.
    fn prepared(&mut self) {}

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

    /// Pass `name` of the graph is recorded, which ran `engine` if it is an
    /// engine pass: where a GPU timer stamps its end.
    fn pass_recorded(
        &mut self,
        encoder: &backend::CommandEncoder,
        name: &str,
        engine: Option<&str>,
    );
}

/// An image as one frame records it: an engine image, or a texture the
/// graph owns.
#[derive(Clone, Copy)]
struct Image {
    /// The view of every mip and layer.
    texture: backend::TextureHandle,
    format: backend::Format,
    /// Mip 0's size.
    extent: rhi::Extent,
    /// An engine image's use when the frame starts.
    current: Use,
    exit: Option<Use>,
    clear: Option<[f32; 4]>,
    /// A graph-owned texture's place in [`Textures`], its mips and its
    /// layers; `None` for an engine image.
    owned: Option<(usize, u32, u32)>,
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
            owned: None,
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
    /// Per IR resource, its place among the graph's own textures.
    owned: Vec<Option<usize>>,
    /// The graph's shader passes, if it has any.
    gpu: Option<gpu::Gpu>,
}

/// Each of `graph`'s resources' place among its own textures, as
/// [`Textures`] keeps them; `None` for an engine image.
pub fn owned_places(graph: &FrameGraph) -> Vec<Option<usize>> {
    let mut places = 0..;
    graph
        .resources
        .iter()
        .map(|r| match r.kind {
            ResourceKind::Texture(_) => places.next(),
            ResourceKind::Engine { .. } => None,
        })
        .collect()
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
            owned: owned_places(&graph),
            gpu: (!graph.shaders.is_empty()).then(gpu::Gpu::default),
            graph,
            bound: Vec::new(),
            barriers: Vec::new(),
        })
    }

    /// Drops the bind groups the executor made, which the GPU must be done
    /// with: the views they name changed.
    pub fn forget_groups(&mut self, device: &backend::Device) {
        if let Some(gpu) = &mut self.gpu {
            gpu.forget_groups(device);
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

    /// Records the frame over `textures`, which every executor of the same
    /// pack shares, leaving each engine image in its exit use, with what
    /// the debug `tools` change about it. Fails, recording nothing, if the
    /// engine lacks an image the graph names or the graph's textures or
    /// pipelines can't be made.
    pub fn execute(
        &mut self,
        encoder: &backend::CommandEncoder,
        textures: &mut Textures,
        hooks: &mut dyn Hooks,
        mut tools: Option<&mut tools::Tools>,
    ) -> Result<(), String> {
        let Self {
            plan,
            graph,
            bound,
            barriers,
            owned,
            gpu,
        } = self;
        let place = |id: ResourceId| owned.get(id.0 as usize).copied().flatten();
        let owns = owned.iter().any(Option::is_some);
        let frame = if owns || gpu.is_some() {
            let frame = hooks
                .shader_frame()
                .ok_or("the engine gives no frame values for the graph")?;
            textures.prepare(hooks.device(), graph, frame.screen, frame.output)?;
            Some(frame)
        } else {
            None
        };
        bound.clear();
        for (index, resource) in graph.resources.iter().enumerate() {
            let image = match &resource.kind {
                ResourceKind::Engine { name, .. } => hooks
                    .engine_texture(name)
                    .ok_or_else(|| format!("the engine lacks image `{name}`"))?
                    .into(),
                ResourceKind::Texture(_) => {
                    let (place, view) = owned[index]
                        .and_then(|place| Some((place, textures.view(place)?)))
                        .ok_or_else(|| format!("texture `{}` isn't made", resource.name))?;
                    let [width, height] = view.size;
                    Image {
                        texture: view.texture,
                        format: view.format,
                        extent: rhi::Extent { width, height },
                        current: Use::Undefined,
                        exit: None,
                        clear: None,
                        owned: Some((place, view.mips, view.layers)),
                    }
                }
            };
            bound.push(image);
        }
        check_sizes(plan, graph, bound)?;
        if let (Some(gpu), Some(frame)) = (gpu.as_mut(), &frame) {
            let engine = |id: ResourceId| {
                let image = bound.get(id.0 as usize)?;
                Some((image.texture, image.format))
            };
            gpu.prepare(hooks.device(), graph, frame, textures, &place, &engine)?;
        }
        if owns {
            hooks.textures_ready(textures)?;
            textures.clear_kept(encoder);
        }
        let fog = hooks.fog_color();
        let gpu = gpu.as_ref();
        let view = match (&mut tools, &frame) {
            (Some(tools), Some(frame)) => {
                tools.prepare(hooks.device(), graph, plan, bound, textures, frame)
            }
            _ => None,
        };
        let keep = tools.as_ref().is_some_and(|t| t.keeps());
        if frame.is_some() {
            hooks.prepared();
        }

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
                push_barriers(barriers, bound, textures, t, opening);
            }
            if !barriers.is_empty() {
                encoder.transition_textures(barriers);
            }
            if let Some(group) = opening {
                let device = hooks.device();
                open = Some(begin(bound, textures, fog, device, encoder, group, keep));
            }
            match (&step.step, step.mode, open.as_mut()) {
                _ if tools
                    .as_ref()
                    .is_some_and(|t| t.skips(&step.name, &step.step)) => {}
                (Step::Fullscreen { .. }, _, Some(render))
                    if view.is_some() && step.name == tools::PRESENT =>
                {
                    if let (Some(tools), Some(view)) = (&tools, &view) {
                        tools.present(render, view);
                    }
                }
                (Step::Engine(name), EngineMode::Render, Some(render)) => {
                    hooks.engine_pass(name, Target::Render(render));
                }
                (Step::Engine(name), EngineMode::Commands, _) => {
                    hooks.engine_pass(name, Target::Commands(encoder));
                }
                (Step::Fullscreen { .. }, _, Some(render)) => {
                    if let (Some(gpu), Some(frame)) = (gpu, &frame) {
                        let target = plan.groups[step.group.map_or(0, |(g, _)| g)].color[0];
                        let size = mip_extent(bound, target.image, target.mip);
                        gpu.draw(render, index, frame.in_flight, size);
                    }
                }
                (Step::Compute { .. }, _, _) => {
                    if let (Some(gpu), Some(frame)) = (gpu, &frame) {
                        let written = graph.passes[index].writes.first();
                        let target = written.map_or(frame.screen, |a| {
                            mip_extent(bound, a.resource, a.mip.unwrap_or(0))
                        });
                        gpu.dispatch(encoder, graph, index, frame, target);
                    }
                }
                (Step::Copy { from, to, exact }, _, _) => {
                    copy(encoder, graph, bound, *from, *to, *exact);
                }
                (Step::Geometry, _, Some(render)) => {
                    if let (Some(gpu), Some(frame)) = (gpu, &frame) {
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
            match &step.step {
                Step::Engine(engine) => hooks.pass_recorded(encoder, &step.name, Some(engine)),
                _ => hooks.pass_recorded(encoder, &step.name, None),
            }
            if let (Some(tools), Some(view)) = (&mut tools, &view)
                && view.after == index
            {
                // The last pass of its render pass, if it draws in one.
                if let Some(pass) = open.take() {
                    pass.end();
                }
                tools.copy(hooks.device(), encoder, view);
                hooks.pass_recorded(encoder, tools::VIEW, None);
            }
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
        textures.recorded(plan, &place);
        Ok(())
    }
}

/// The size of mip `mip` of `image`.
fn mip_extent(bound: &[Image], image: ResourceId, mip: u32) -> [u32; 2] {
    let e = bound[image.0 as usize].extent;
    mip_size([e.width, e.height], mip)
}

/// The view of `layer` of mip `mip` of `image`: an engine image's only view,
/// or that part of a graph-owned texture.
fn part_view(
    bound: &[Image],
    textures: &Textures,
    image: ResourceId,
    mip: u32,
    layer: u32,
) -> backend::TextureHandle {
    let image = &bound[image.0 as usize];
    let owned = image
        .owned
        .and_then(|(place, ..)| textures.part(place, Some(mip), Some(layer)));
    owned.map_or(image.texture, |view| view.texture)
}

/// Begins the render pass of `group`; `fog` is the engine's fog color. It
/// keeps what the graph would discard if `keep`.
fn begin(
    bound: &[Image],
    textures: &Textures,
    fog: [f32; 4],
    device: &backend::Device,
    encoder: &backend::CommandEncoder,
    group: &Group,
    keep: bool,
) -> backend::RenderPassEncoder {
    // The RHI stores every color target as the first says.
    let color_store = if keep || group.color.iter().any(|a| a.store == StoreOp::Store) {
        rhi::StoreOp::Store
    } else {
        rhi::StoreOp::Discard
    };
    let mut colors = group.color.iter().map(|a| {
        let image = &bound[a.image.0 as usize];
        backend::ColorAttachment {
            texture: part_view(bound, textures, a.image, a.mip, a.layer),
            format: image.format,
            load: match a.load {
                Load::Keep => rhi::LoadOp::Load,
                Load::Clear(Color::Value(c)) => rhi::LoadOp::Clear(image.clear.unwrap_or(c)),
                Load::Clear(Color::EngineFog) => rhi::LoadOp::Clear(fog),
            },
            store: color_store,
        }
    });
    let depth = group.depth.map(|a| backend::DepthAttachment {
        texture: part_view(bound, textures, a.image, a.mip, a.layer),
        load: match a.load {
            Load::Keep => rhi::LoadOp::Load,
            Load::Clear(d) => rhi::LoadOp::Clear(d),
        },
        store: if keep {
            rhi::StoreOp::Store
        } else {
            store(a.store)
        },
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

/// Whether each pass's attachments have one size this frame, and the ends of
/// each exact copy. The compiler lets nothing else through, but a wrong one
/// would write outside its smallest image. An engine pass on the encoder
/// declares the attachments of the render passes it opens itself.
fn check_sizes(plan: &Plan, graph: &FrameGraph, bound: &[Image]) -> Result<(), String> {
    let differ = |a: Access, b: Access| {
        let size = |a: Access| mip_extent(bound, a.resource, a.mip.unwrap_or(0));
        let ([w, h], [to_w, to_h]) = (size(a), size(b));
        let name = |a: Access| &graph.resource(a.resource).name;
        ([w, h] != [to_w, to_h]).then(|| {
            format!(
                "`{}` is {w}×{h} and `{}` is {to_w}×{to_h}",
                name(a),
                name(b)
            )
        })
    };
    for (pass, step) in graph.passes.iter().zip(&plan.passes) {
        let mut targets = pass
            .color
            .iter()
            .map(|c| c.target)
            .chain(pass.depth.as_ref().map(|d| d.target));
        if let Some(first) = targets.next()
            && let Some(sizes) = targets.find_map(|t| differ(first, t))
        {
            return Err(format!(
                "attachments of pass `{}` differ in size: {sizes}",
                pass.name
            ));
        }
        if let Step::Copy {
            from,
            to,
            exact: true,
        } = step.step
            && let Some(sizes) = differ(from, to)
        {
            return Err(format!("copy `{}` isn't exact: {sizes}", pass.name));
        }
    }
    Ok(())
}

/// Copies mip `from` into mip `to`: texel for texel if `exact`, else as a
/// blit scaled to fit.
fn copy(
    encoder: &backend::CommandEncoder,
    graph: &FrameGraph,
    bound: &[Image],
    from: Access,
    to: Access,
    exact: bool,
) {
    let level = |a: Access| a.mip.unwrap_or(0);
    let (src, dst) = (
        bound[from.resource.0 as usize].texture,
        bound[to.resource.0 as usize].texture,
    );
    let src_size = mip_extent(bound, from.resource, level(from));
    if exact {
        let copy = rhi::TextureCopy {
            src_level: level(from),
            dst_level: level(to),
            size: src_size,
            depth: compiler::texture(graph.resource(from.resource))
                .format
                .is_depth(),
        };
        encoder.copy_texture(src, dst, &copy);
        return;
    }
    let blit = rhi::Blit {
        src_level: level(from),
        src_size,
        dst_level: level(to),
        dst_size: mip_extent(bound, to.resource, level(to)),
        layers: 1,
    };
    encoder.blit(src, dst, &blit);
}

/// Pushes the RHI barriers `t` needs. A graph-owned texture moves mip by
/// mip and layer by layer, each from the use the previous frame left it in
/// when `t` leaves the frame's entry.
fn push_barriers(
    out: &mut Vec<backend::TextureTransition>,
    bound: &[Image],
    textures: &Textures,
    t: &Transition,
    opening: Option<&Group>,
) {
    let image = &bound[t.image.0 as usize];
    let cleared = |mip: u32, layer: u32| {
        let part = (t.image, mip, layer);
        opening.is_some_and(|g| {
            let color = g
                .color
                .iter()
                .any(|a| (a.image, a.mip, a.layer) == part && a.load != Load::Keep);
            let depth = g
                .depth
                .is_some_and(|a| (a.image, a.mip, a.layer) == part && a.load != Load::Keep);
            color || depth
        })
    };
    match image.owned {
        None => {
            let from = match t.from {
                From::Use(usage) => usage,
                From::Entry => image.current,
            };
            if needs_barrier(from, t.to, cleared(0, 0)) {
                out.push(backend::TextureTransition::color(
                    image.texture,
                    texture_use(from),
                    texture_use(t.to),
                ));
            }
        }
        Some((place, mips, layers)) => {
            let part = |one: Option<u32>, count: u32| match one {
                Some(i) => i..(i + 1).min(count),
                None => 0..count,
            };
            for mip in part(t.mip, mips) {
                for layer in part(t.layer, layers) {
                    let from = match t.from {
                        From::Use(usage) => usage,
                        From::Entry => textures.entry(place, mip, layer),
                    };
                    if needs_barrier(from, t.to, cleared(mip, layer)) {
                        out.push(backend::TextureTransition {
                            range: rhi::TextureRange {
                                first_mip: mip,
                                first_layer: layer,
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
        Use::DepthCopySrc => rhi::TextureUse::DepthCopySrc,
        Use::DepthCopyDst => rhi::TextureUse::DepthCopyDst,
        Use::ColorAttachment => rhi::TextureUse::ColorAttachment,
        Use::DepthAttachment | Use::DepthTest => rhi::TextureUse::DepthAttachment,
        Use::Present => rhi::TextureUse::Present,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Use; 14] = [
        Use::Undefined,
        Use::ShaderRead,
        Use::DepthRead,
        Use::ComputeRead,
        Use::DepthComputeRead,
        Use::StorageWrite,
        Use::CopySrc,
        Use::CopyDst,
        Use::DepthCopySrc,
        Use::DepthCopyDst,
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
                Use::DepthCopySrc,
                Use::DepthCopyDst,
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

    /// A pass whose attachments differ in size this frame fails instead of
    /// drawing outside one, whether the executor or the engine opens its
    /// render pass, and so does an exact copy whose ends differ.
    #[test]
    fn attachments_and_exact_copies_check_their_sizes() {
        use pomme_shader::ir::{
            ColorTarget, DepthTarget, Format, Lifetime, Pass, PassKind, Resource, TextureDesc,
        };
        let texture = |name: &str, format| Resource {
            name: name.to_owned(),
            kind: ResourceKind::Texture(TextureDesc::screen(format)),
            lifetime: Lifetime::External,
        };
        let base = |id| Access::base(ResourceId(id));
        let color = |id| ColorTarget {
            target: base(id),
            load: None,
            blends: false,
        };
        let image = |width| Image {
            texture: backend::TextureHandle::default(),
            format: backend::texture_format(rhi::TextureFormat::Rgba8Unorm),
            extent: rhi::Extent {
                width,
                height: 2160,
            },
            current: Use::Undefined,
            exit: None,
            clear: None,
            owned: None,
        };
        let check = |pass: Pass, mode, widths: [u32; 3]| {
            let graph = FrameGraph {
                resources: vec![
                    texture("a", Format::Rgba8Unorm),
                    texture("b", Format::Rgba8Unorm),
                    texture("z", Format::Depth32Float),
                ],
                passes: vec![pass],
                ..FrameGraph::default()
            };
            let compiled = compiler::compile(&graph).expect("the graph compiles");
            let plan = plan::plan(&graph, &compiled, &|_| Some(mode)).expect("the graph plans");
            check_sizes(&plan, &graph, &widths.map(image))
        };
        let copy = Pass {
            kind: PassKind::Copy {
                from: base(0),
                to: base(1),
            },
            ..Pass::engine("keep")
        };
        let colors = Pass {
            color: vec![color(0), color(1)],
            ..Pass::engine("draw")
        };
        let depth = Pass {
            color: vec![color(0)],
            depth: Some(DepthTarget {
                target: base(2),
                test: true,
                write: true,
                load: None,
            }),
            ..Pass::engine("draw")
        };
        for (pass, mode, widths) in [
            (copy, EngineMode::Commands, [3840, 3839, 3840]),
            (colors.clone(), EngineMode::Render, [3840, 3839, 3840]),
            (colors, EngineMode::Commands, [3840, 3839, 3840]),
            (depth, EngineMode::Render, [3840, 3840, 3839]),
        ] {
            assert_eq!(check(pass.clone(), mode, [3840; 3]), Ok(()));
            let error = check(pass.clone(), mode, widths).expect_err("the sizes differ");
            assert!(error.contains(&format!("`{}`", pass.name)), "{error}");
        }
    }
}
