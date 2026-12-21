//! The frame graph executor: compiles a [`FrameGraph`] with `pomme-shader`
//! and plans it once, then records it every frame. The vanilla frame is
//! such a graph ([`vanilla`]).
//!
//! The executor records the transitions the plan calls for, begins and ends
//! render passes with the compiled load and store operations, sharing one
//! between consecutive passes over the same targets, and hands each pass to
//! the engine through [`Hooks`]. It records graphs over the engine's own
//! images: graph-owned textures compile, and the planner refuses them until
//! something allocates them.

pub mod plan;
pub mod vanilla;

pub use plan::EngineMode;
use plan::{From, Group, Plan, Transition};
use pomme_shader::graph::{self as compiler, CompiledGraph, LoadOp, StoreOp, Use};
use pomme_shader::ir::{Access, ClearValue, FrameGraph, PassKind, ResourceId, ResourceKind};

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

    /// Records engine pass `name`.
    fn engine_pass(&mut self, name: &str, target: Target<'_>);

    /// Pass `name` is recorded: where a GPU timer stamps its end.
    fn pass_recorded(&mut self, encoder: &backend::CommandEncoder, name: &str);
}

/// A graph built once and recorded every frame by [`Self::execute`].
pub struct Executor {
    graph: FrameGraph,
    compiled: CompiledGraph,
    plan: Plan,
    /// Per IR resource, this frame's engine binding.
    engine: Vec<Option<EngineTexture>>,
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
        let engine = vec![None; graph.resources.len()];
        Ok(Self {
            graph,
            compiled,
            plan,
            engine,
        })
    }

    /// Records the frame, leaving each engine image in its exit use. Fails
    /// before recording anything if the engine lacks an image the graph
    /// names.
    pub fn execute(
        &mut self,
        encoder: &backend::CommandEncoder,
        hooks: &mut dyn Hooks,
    ) -> Result<(), String> {
        for (id, resource) in self.graph.resources.iter().enumerate() {
            if let ResourceKind::Engine { name, .. } = &resource.kind {
                let texture = hooks
                    .engine_texture(name)
                    .ok_or_else(|| format!("the engine lacks image `{name}`"))?;
                self.engine[id] = Some(texture);
            }
        }
        let mut open = None;
        let recorded = self.record(encoder, hooks, &mut open);
        if let Some(pass) = open {
            pass.end();
        }
        for id in 0..self.engine.len() {
            let Some(texture) = self.engine[id].take() else {
                continue;
            };
            let left = self
                .plan
                .engine_final
                .iter()
                .find(|(r, _)| *r == ResourceId(id as u32))
                .map_or(texture.current, |(_, usage)| *usage);
            if let Some(exit) = texture.exit
                && exit != left
            {
                encoder.transition_textures(&[backend::TextureTransition::color(
                    texture.texture,
                    texture_use(left),
                    texture_use(exit),
                )]);
            }
        }
        recorded
    }

    /// Records the plan's passes; the render pass still open at the end, or
    /// at an error, is left in `open`.
    fn record(
        &self,
        encoder: &backend::CommandEncoder,
        hooks: &mut dyn Hooks,
        open: &mut Option<backend::RenderPassEncoder>,
    ) -> Result<(), String> {
        for step in &self.plan.passes {
            let opening = step
                .opens
                .then(|| step.group.map(|g| &self.plan.groups[g]))
                .flatten();
            if (step.mode == EngineMode::Commands || step.opens)
                && let Some(pass) = open.take()
            {
                pass.end();
            }
            self.transition(encoder, &step.transitions, opening);
            if let Some(group) = opening {
                *open = Some(self.begin(hooks.device(), encoder, group)?);
            }
            let pass = &self.graph.passes[self.compiled.passes[step.compiled].pass];
            let PassKind::Engine { name } = &pass.kind;
            match step.mode {
                EngineMode::Render => {
                    let render = open.as_mut().ok_or("no render pass is open")?;
                    hooks.engine_pass(name, Target::Render(render));
                }
                EngineMode::Commands => hooks.engine_pass(name, Target::Commands(encoder)),
            }
            hooks.pass_recorded(encoder, name);
        }
        Ok(())
    }

    fn engine(&self, id: ResourceId) -> Result<&EngineTexture, String> {
        self.engine[id.0 as usize]
            .as_ref()
            .ok_or_else(|| format!("`{}` is not bound", self.graph.resource(id).name))
    }

    /// Records `transitions` as one barrier. Moving into an attachment that
    /// the render pass `opening` clears needs none: the pass starts from
    /// `Undefined`, and its dependency waits on earlier attachment writes and
    /// shader reads, though not on transfers.
    fn transition(
        &self,
        encoder: &backend::CommandEncoder,
        transitions: &[Transition],
        opening: Option<&Group>,
    ) {
        let cleared = |access: Access| {
            opening.is_some_and(|g| {
                g.color
                    .iter()
                    .chain(&g.depth)
                    .any(|a| a.load != LoadOp::Keep && a.target.resource == access.resource)
            })
        };
        let barriers: Vec<_> = transitions
            .iter()
            .filter_map(|t| {
                let texture = self.engine[t.access.resource.0 as usize]?;
                let from = match t.from {
                    From::Use(usage) => usage,
                    From::Entry => texture.current,
                };
                let transfer = matches!(from, Use::CopyDst | Use::DepthCopyDst);
                (from != t.to && (transfer || !cleared(t.access))).then(|| {
                    backend::TextureTransition::color(
                        texture.texture,
                        texture_use(from),
                        texture_use(t.to),
                    )
                })
            })
            .collect();
        if !barriers.is_empty() {
            encoder.transition_textures(&barriers);
        }
    }

    /// Begins the render pass of `group`.
    fn begin(
        &self,
        device: &backend::Device,
        encoder: &backend::CommandEncoder,
        group: &Group,
    ) -> Result<backend::RenderPassEncoder, String> {
        let mut colors = Vec::new();
        for attachment in &group.color {
            let engine = self.engine(attachment.target.resource)?;
            let load = match attachment.load {
                LoadOp::Keep => rhi::LoadOp::Load,
                LoadOp::Clear(ClearValue::Color(c)) => {
                    rhi::LoadOp::Clear(engine.clear.unwrap_or(c))
                }
                LoadOp::Clear(ClearValue::Depth(_)) => {
                    return Err("a color attachment cleared to a depth".to_owned());
                }
                // Nothing to keep: any value will do.
                LoadOp::Discard => rhi::LoadOp::Clear([0.0; 4]),
            };
            colors.push(backend::ColorAttachment {
                texture: engine.texture,
                format: engine.format,
                load,
                store: store(attachment.store),
            });
        }
        // The RHI stores every color target as the first says.
        if let Some(first) = colors.first_mut()
            && group.color.iter().any(|a| a.store == StoreOp::Store)
        {
            first.store = rhi::StoreOp::Store;
        }
        let depth = match &group.depth {
            Some(attachment) => Some(backend::DepthAttachment {
                texture: self.engine(attachment.target.resource)?.texture,
                load: match attachment.load {
                    LoadOp::Keep => rhi::LoadOp::Load,
                    LoadOp::Clear(ClearValue::Depth(d)) => rhi::LoadOp::Clear(d),
                    LoadOp::Clear(ClearValue::Color(_)) => {
                        return Err("a depth attachment cleared to a color".to_owned());
                    }
                    LoadOp::Discard => rhi::LoadOp::Clear(1.0),
                },
                store: store(attachment.store),
            }),
            None => None,
        };
        let first = group
            .color
            .first()
            .or(group.depth.as_ref())
            .ok_or("a render pass without targets")?;
        let extent = self.engine(first.target.resource)?.extent;
        let mut colors = colors.into_iter();
        Ok(encoder.begin_render_pass(
            device,
            &backend::RenderPassDesc {
                color: colors.next(),
                extra_colors: colors.collect(),
                depth,
                extent,
            },
        ))
    }
}

fn store(store: StoreOp) -> rhi::StoreOp {
    match store {
        StoreOp::Store => rhi::StoreOp::Store,
        StoreOp::Discard => rhi::StoreOp::Discard,
    }
}

/// The RHI's texture use for `usage`.
fn texture_use(usage: Use) -> rhi::TextureUse {
    match usage {
        Use::Undefined => rhi::TextureUse::Undefined,
        Use::CopyDst => rhi::TextureUse::CopyDst,
        Use::DepthCopyDst => rhi::TextureUse::DepthCopyDst,
        Use::ShaderRead => rhi::TextureUse::ShaderRead,
        Use::DepthRead => rhi::TextureUse::DepthRead,
        Use::ColorAttachment => rhi::TextureUse::ColorAttachment,
        Use::DepthAttachment => rhi::TextureUse::DepthAttachment,
        Use::Present => rhi::TextureUse::Present,
    }
}
