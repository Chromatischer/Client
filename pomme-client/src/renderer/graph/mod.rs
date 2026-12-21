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
use plan::{From, Group, Load, Plan, Transition};
use pomme_shader::graph::{self as compiler, StoreOp, Use};
use pomme_shader::ir::{FrameGraph, ResourceKind};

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
    plan: Plan,
    /// Per IR resource, the engine image's name.
    images: Vec<String>,
    /// This frame's bindings, per IR resource.
    bound: Vec<EngineTexture>,
    /// Scratch for each barrier's transitions.
    barriers: Vec<backend::TextureTransition>,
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
        let images = graph
            .resources
            .iter()
            .map(|r| match &r.kind {
                ResourceKind::Engine { name, .. } => name.clone(),
                ResourceKind::Texture(_) => r.name.clone(),
            })
            .collect();
        Ok(Self {
            plan,
            images,
            bound: Vec::new(),
            barriers: Vec::new(),
        })
    }

    /// Records the frame, leaving each engine image in its exit use. Fails,
    /// recording nothing, if the engine lacks an image the graph names.
    pub fn execute(
        &mut self,
        encoder: &backend::CommandEncoder,
        hooks: &mut dyn Hooks,
    ) -> Result<(), String> {
        self.bound.clear();
        for name in &self.images {
            let texture = hooks
                .engine_texture(name)
                .ok_or_else(|| format!("the engine lacks image `{name}`"))?;
            self.bound.push(texture);
        }
        let mut open: Option<backend::RenderPassEncoder> = None;
        for step in &self.plan.passes {
            let opening = match step.group {
                Some((group, true)) => Some(&self.plan.groups[group]),
                _ => None,
            };
            if (step.mode == EngineMode::Commands || opening.is_some())
                && let Some(pass) = open.take()
            {
                pass.end();
            }
            self.barriers.clear();
            self.barriers.extend(
                step.transitions
                    .iter()
                    .filter_map(|t| barrier(&self.bound, t, opening)),
            );
            if !self.barriers.is_empty() {
                encoder.transition_textures(&self.barriers);
            }
            if let Some(group) = opening {
                open = Some(self.begin(hooks.device(), encoder, group));
            }
            match (step.mode, open.as_mut()) {
                (EngineMode::Render, Some(render)) => {
                    hooks.engine_pass(&step.name, Target::Render(render));
                }
                (EngineMode::Commands, _) => {
                    hooks.engine_pass(&step.name, Target::Commands(encoder));
                }
                // The planner opens a render pass before every pass that
                // draws in one.
                (EngineMode::Render, None) => debug_assert!(false, "no render pass is open"),
            }
            hooks.pass_recorded(encoder, &step.name);
        }
        if let Some(pass) = open {
            pass.end();
        }
        self.barriers.clear();
        for &(image, left) in &self.plan.engine_final {
            let texture = &self.bound[image.0 as usize];
            if let Some(exit) = texture.exit
                && texture_use(exit) != texture_use(left)
            {
                self.barriers.push(backend::TextureTransition::color(
                    texture.texture,
                    texture_use(left),
                    texture_use(exit),
                ));
            }
        }
        if !self.barriers.is_empty() {
            encoder.transition_textures(&self.barriers);
        }
        Ok(())
    }

    /// Begins the render pass of `group`.
    fn begin(
        &self,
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
            let image = &self.bound[a.image.0 as usize];
            backend::ColorAttachment {
                texture: image.texture,
                format: image.format,
                load: match a.load {
                    Load::Keep => rhi::LoadOp::Load,
                    Load::Clear(c) => rhi::LoadOp::Clear(image.clear.unwrap_or(c)),
                },
                store: color_store,
            }
        });
        let depth = group.depth.map(|a| backend::DepthAttachment {
            texture: self.bound[a.image.0 as usize].texture,
            load: match a.load {
                Load::Keep => rhi::LoadOp::Load,
                Load::Clear(d) => rhi::LoadOp::Clear(d),
            },
            store: store(a.store),
        });
        let first = group
            .color
            .first()
            .map(|a| a.image)
            .or(group.depth.map(|a| a.image));
        // The planner gives every render pass a target.
        let extent = first.map_or(
            rhi::Extent {
                width: 1,
                height: 1,
            },
            |image| self.bound[image.0 as usize].extent,
        );
        encoder.begin_render_pass(
            device,
            &backend::RenderPassDesc {
                color: colors.next(),
                extra_colors: colors.collect(),
                depth,
                extent,
            },
        )
    }
}

/// The RHI barrier `t` needs, if any.
fn barrier(
    bound: &[EngineTexture],
    t: &Transition,
    opening: Option<&Group>,
) -> Option<backend::TextureTransition> {
    let image = &bound[t.image.0 as usize];
    let from = match t.from {
        From::Use(usage) => usage,
        From::Entry => image.current,
    };
    let cleared = opening.is_some_and(|g| {
        let color = g
            .color
            .iter()
            .any(|a| a.image == t.image && a.load != Load::Keep);
        let depth = g
            .depth
            .is_some_and(|a| a.image == t.image && a.load != Load::Keep);
        color || depth
    });
    needs_barrier(from, t.to, cleared).then(|| {
        backend::TextureTransition::color(image.texture, texture_use(from), texture_use(t.to))
    })
}

/// Whether moving from `from` to `to` needs a barrier. None is needed
/// between uses the RHI knows as one, nor into an attachment its render
/// pass `cleared` when the pass's dependency covers what the image was in:
/// it starts from `Undefined` and waits on earlier attachment writes, but
/// not on shader reads, transfers or presentation.
fn needs_barrier(from: Use, to: Use, cleared: bool) -> bool {
    let covered = matches!(
        from,
        Use::Undefined | Use::ColorAttachment | Use::DepthAttachment | Use::DepthTest
    );
    texture_use(from) != texture_use(to) && !(cleared && covered)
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
        Use::ColorAttachment => rhi::TextureUse::ColorAttachment,
        Use::DepthAttachment | Use::DepthTest => rhi::TextureUse::DepthAttachment,
        Use::Present => rhi::TextureUse::Present,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Use; 7] = [
        Use::Undefined,
        Use::ShaderRead,
        Use::DepthRead,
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
            for from in [Use::ShaderRead, Use::DepthRead, Use::Present] {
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
                    texture_use(from) != texture_use(to),
                    "{from:?} -> {to:?}"
                );
            }
        }
        assert!(!needs_barrier(Use::DepthTest, Use::DepthAttachment, false));
        assert!(needs_barrier(Use::DepthAttachment, Use::DepthRead, false));
    }
}
