//! What the executor records for a compiled graph, worked out once per
//! build and without a GPU: the transitions before each pass, which passes
//! share a render pass, each render pass's attachments, and the use each
//! graph-owned mip and layer ends the frame in.
//!
//! Engine images have one mip and one layer; graph-owned textures are 2D
//! with any number of mips, or 2D arrays of depth layers with one mip.

use pomme_shader::graph::{self, CompiledGraph, LoadOp, StoreOp, Use};
use pomme_shader::ir::{
    Access, ClearValue, Dimension, Dispatch, FrameGraph, Mips, PassKind, ResourceId, ResourceKind,
    ShaderId, TextureDesc,
};

/// How an engine pass records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineMode {
    /// Inside a render pass over its color and depth targets, which the
    /// executor begins with the compiled load and store operations and
    /// shares with neighbouring passes over the same targets.
    Render,
    /// On the command encoder outside any render pass. Its targets arrive in
    /// their attachment use and must be left in it.
    Commands,
}

/// The use an image leaves for a transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Use(Use),
    /// The use the image is in when the frame starts, which only the engine
    /// knows.
    Entry,
}

/// An image, or one mip or layer of it, moving to `to` before a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub image: ResourceId,
    /// One mip, or all of them.
    pub mip: Option<u32>,
    /// One layer, or all of them.
    pub layer: Option<u32>,
    pub from: From,
    pub to: Use,
}

/// What an attachment holds when its render pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load<T> {
    Keep,
    Clear(T),
}

/// What a color attachment clears to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Color {
    Value([f32; 4]),
    /// The engine's fog color, which it gives each frame.
    EngineFog,
}

/// An attachment of a render pass, with the load operation of the pass
/// that begins it and the store operation of the pass that ends it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attachment<T> {
    pub image: ResourceId,
    pub mip: u32,
    pub layer: u32,
    pub load: Load<T>,
    pub store: StoreOp,
}

/// Consecutive passes drawing into one render pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub color: Vec<Attachment<Color>>,
    pub depth: Option<Attachment<f32>>,
}

/// What a pass records.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Engine pass `name`, which the engine records.
    Engine(String),
    /// One triangle with these shaders over the open render pass.
    Fullscreen {
        vertex: ShaderId,
        fragment: ShaderId,
    },
    Compute {
        shader: ShaderId,
        dispatch: Dispatch,
    },
    /// A copy of one mip into another: texel for texel if `exact`, else a
    /// blit scaled to fit.
    Copy {
        from: Access,
        to: Access,
        exact: bool,
    },
    /// The engine's geometry of each class through the class's stages, in
    /// the open render pass.
    Geometry,
}

/// One compiled pass as the executor records it.
#[derive(Clone, Debug)]
pub struct PassPlan {
    /// The pass's name in the graph.
    pub name: String,
    pub step: Step,
    /// Where it records: a full-screen pass draws in a render pass, a
    /// compute pass or a copy on the encoder.
    pub mode: EngineMode,
    /// Transitions before the pass.
    pub transitions: Vec<Transition>,
    /// The render pass an [`EngineMode::Render`] pass draws in, and whether
    /// the pass begins it.
    pub group: Option<(usize, bool)>,
}

/// The whole frame.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub passes: Vec<PassPlan>,
    pub groups: Vec<Group>,
    /// Each engine image the frame touches and the use it leaves it in.
    pub engine_final: Vec<(ResourceId, Use)>,
    /// Each mip and layer of a graph-owned texture the frame touches and the
    /// use it leaves it in, which the next frame starts from.
    pub owned_final: Vec<(Access, Use)>,
}

/// Whether `usage` writes outside a render pass, so nothing but a barrier
/// orders it after an earlier use the same.
pub fn unordered_write(usage: Use) -> bool {
    matches!(usage, Use::StorageWrite | Use::CopyDst | Use::DepthCopyDst)
}

/// The use the RHI knows `usage` as: a depth attachment that is only tested
/// is in the attachment layout.
fn attached(usage: Use) -> Use {
    match usage {
        Use::DepthTest => Use::DepthAttachment,
        other => other,
    }
}

/// Plans `compiled`, the compiled form of `graph`. `mode` says how each
/// engine pass records; an engine pass it doesn't know is an error.
pub fn plan(
    graph: &FrameGraph,
    compiled: &CompiledGraph,
    mode: &dyn Fn(&str) -> Option<EngineMode>,
) -> Result<Plan, String> {
    for resource in &graph.resources {
        match &resource.kind {
            ResourceKind::Engine { desc, .. }
                if desc.layers != 1 || desc.mips != Mips::Count(1) =>
            {
                return Err(format!(
                    "engine image `{}` must have exactly one mip and one layer",
                    resource.name
                ));
            }
            ResourceKind::Texture(desc) if !shape_fits(desc) => {
                return Err(format!(
                    "texture `{}` of graph `{}` must be 2D with one layer, or a 2D array of depth layers with one mip",
                    resource.name, graph.label
                ));
            }
            ResourceKind::Engine { .. } | ResourceKind::Texture(_) => {}
        }
    }

    let mut passes: Vec<PassPlan> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    // The open group and the mips and layers it draws into.
    let mut open: Option<(usize, Vec<Access>)> = None;
    for cp in &compiled.passes {
        let pass = &graph.passes[cp.pass];
        let name = &pass.name;
        let (step, mode) = match &pass.kind {
            PassKind::Engine { name } => (
                Step::Engine(name.clone()),
                mode(name).ok_or_else(|| format!("the engine has no pass `{name}`"))?,
            ),
            PassKind::Fullscreen { vertex, fragment } => {
                if cp.color.is_empty() || cp.depth.is_some() {
                    return Err(format!(
                        "full-screen pass `{name}` needs color targets and no depth"
                    ));
                }
                let step = Step::Fullscreen {
                    vertex: *vertex,
                    fragment: *fragment,
                };
                (step, EngineMode::Render)
            }
            PassKind::Compute { shader, dispatch } => {
                let step = Step::Compute {
                    shader: *shader,
                    dispatch: dispatch.clone(),
                };
                (step, EngineMode::Commands)
            }
            PassKind::Copy { from, to } => {
                let array = |a: &Access| {
                    let desc = graph::texture(graph.resource(a.resource));
                    desc.dimension == Dimension::D2Array
                };
                // Only layer 0 would be copied. No front end lowers one:
                // packs can't copy depth, and arrays are depth.
                if array(from) || array(to) {
                    return Err(format!("copy `{name}` names a layered texture"));
                }
                // The compiler refuses other copies of depth and of 32-bit
                // float textures, which a blit can't filter.
                let exact = graph::exact_copy(graph, *from, *to)
                    .ok_or_else(|| format!("copy `{name}` names an unknown texture"))?;
                let step = Step::Copy {
                    from: *from,
                    to: *to,
                    exact,
                };
                (step, EngineMode::Commands)
            }
            PassKind::Geometry { .. } => (Step::Geometry, EngineMode::Render),
        };
        if mode == EngineMode::Render && cp.color.is_empty() && cp.depth.is_none() {
            return Err(format!("pass `{name}` draws without targets"));
        }
        // A pass on the encoder opens its own render passes, each over some
        // of the targets, as the sky's two programs do.
        if mode == EngineMode::Render && cp.color.len() > crate::renderer::rhi::MAX_COLOR_TARGETS {
            return Err(format!(
                "pass `{name}` has more color targets than a render pass can"
            ));
        }
        // Moving between equal uses needs no barrier for reads, nor for
        // attachment writes, which render pass dependencies order. Storage
        // writes and copies run outside render passes and need one.
        let transitions: Vec<Transition> = cp
            .barriers
            .iter()
            .filter_map(|b| {
                let to = attached(b.to);
                let from = match b.from {
                    Use::Undefined => From::Entry,
                    from => From::Use(attached(from)),
                };
                (from != From::Use(to) || unordered_write(to)).then_some(Transition {
                    image: b.subresource.resource,
                    mip: b.subresource.mip,
                    layer: b.subresource.layer,
                    from,
                    to,
                })
            })
            .collect();

        let images: Vec<Access> = cp.color.iter().chain(&cp.depth).map(|a| a.target).collect();
        let continues = mode == EngineMode::Render
            && transitions.is_empty()
            && open.as_ref().is_some_and(|(_, t)| *t == images)
            && cp
                .color
                .iter()
                .chain(&cp.depth)
                .all(|a| a.load == LoadOp::Keep);
        let group = match mode {
            EngineMode::Render if continues => {
                let index = open.as_ref().map_or(0, |(g, _)| *g);
                let g = &mut groups[index];
                for (slot, ops) in g.color.iter_mut().zip(&cp.color) {
                    slot.store = ops.store;
                }
                if let (Some(slot), Some(ops)) = (&mut g.depth, &cp.depth) {
                    slot.store = ops.store;
                }
                Some((index, false))
            }
            EngineMode::Render => {
                groups.push(Group {
                    color: cp
                        .color
                        .iter()
                        .map(|ops| attachment(ops, name, color_clear))
                        .collect::<Result<_, _>>()?,
                    depth: cp
                        .depth
                        .as_ref()
                        .map(|ops| attachment(ops, name, depth_clear))
                        .transpose()?,
                });
                open = Some((groups.len() - 1, images));
                Some((groups.len() - 1, true))
            }
            EngineMode::Commands => {
                open = None;
                None
            }
        };
        passes.push(PassPlan {
            name: name.clone(),
            step,
            mode,
            transitions,
            group,
        });
    }

    let owned = |id: ResourceId| matches!(graph.resource(id).kind, ResourceKind::Texture(_));
    let engine_final = compiled
        .final_uses
        .iter()
        .enumerate()
        .map(|(id, usage)| (ResourceId(id as u32), attached(*usage)))
        .filter(|(id, usage)| *usage != Use::Undefined && !owned(*id))
        .collect();
    let owned_final = compiled
        .final_cells
        .iter()
        .filter(|(access, _)| owned(access.resource))
        .map(|(access, usage)| (*access, attached(*usage)))
        .collect();
    Ok(Plan {
        passes,
        groups,
        engine_final,
        owned_final,
    })
}

/// Whether the executor makes textures like `desc`.
fn shape_fits(desc: &TextureDesc) -> bool {
    match desc.dimension {
        Dimension::D2 => desc.layers == 1,
        Dimension::D2Array => desc.format.is_depth() && desc.mips == Mips::Count(1),
        Dimension::Cube => false,
    }
}

/// A color attachment's clear; a discarded one clears to anything.
fn color_clear(load: LoadOp) -> Option<Load<Color>> {
    match load {
        LoadOp::Keep => Some(Load::Keep),
        LoadOp::Clear(ClearValue::Color(c)) => Some(Load::Clear(Color::Value(c))),
        LoadOp::Clear(ClearValue::EngineFog) => Some(Load::Clear(Color::EngineFog)),
        LoadOp::Discard => Some(Load::Clear(Color::Value([0.0; 4]))),
        LoadOp::Clear(ClearValue::Depth(_)) => None,
    }
}

/// A depth attachment's clear; a discarded one clears to anything.
fn depth_clear(load: LoadOp) -> Option<Load<f32>> {
    match load {
        LoadOp::Keep => Some(Load::Keep),
        LoadOp::Clear(ClearValue::Depth(d)) => Some(Load::Clear(d)),
        LoadOp::Discard => Some(Load::Clear(1.0)),
        LoadOp::Clear(ClearValue::Color(_) | ClearValue::EngineFog) => None,
    }
}

fn attachment<T>(
    ops: &graph::AttachmentOps,
    pass: &str,
    load: fn(LoadOp) -> Option<Load<T>>,
) -> Result<Attachment<T>, String> {
    Ok(Attachment {
        image: ops.target.resource,
        mip: ops.target.mip.unwrap_or(0),
        layer: ops.target.layer.unwrap_or(0),
        load: load(ops.load)
            .ok_or_else(|| format!("pass `{pass}` clears an attachment to the wrong kind"))?,
        store: ops.store,
    })
}

#[cfg(test)]
mod tests {
    use pomme_shader::graph::compile;
    use pomme_shader::ir::{ColorTarget, DepthTarget, Format, Lifetime, Pass, Resource};

    use super::*;

    fn engine(name: &str, format: Format, lifetime: Lifetime) -> Resource {
        Resource {
            name: name.to_owned(),
            kind: ResourceKind::Engine {
                name: name.to_owned(),
                desc: TextureDesc::screen(format),
            },
            lifetime,
        }
    }

    /// The swapchain image and the frame's depth, then any others.
    fn images(extra: &[(&str, Format)]) -> Vec<Resource> {
        let mut out = vec![
            engine("swapchain", Format::Swapchain, Lifetime::External),
            engine("depth", Format::Depth32Float, Lifetime::Transient),
        ];
        out.extend(
            extra
                .iter()
                .map(|(name, format)| engine(name, *format, Lifetime::External)),
        );
        out
    }

    fn color(resource: u32, load: Option<pomme_shader::ir::Load>) -> ColorTarget {
        ColorTarget {
            target: Access::base(ResourceId(resource)),
            load,
            blends: false,
        }
    }

    fn depth(resource: u32, write: bool, load: Option<pomme_shader::ir::Load>) -> DepthTarget {
        DepthTarget {
            target: Access::base(ResourceId(resource)),
            test: true,
            write,
            load,
        }
    }

    fn drawing(
        name: &str,
        load: Option<pomme_shader::ir::Load>,
        depth_load: Option<pomme_shader::ir::Load>,
    ) -> Pass {
        Pass {
            color: vec![color(0, load)],
            depth: Some(depth(1, true, depth_load)),
            ..Pass::engine(name)
        }
    }

    fn modes(name: &str) -> Option<EngineMode> {
        match name {
            "distant" | "uploads" => Some(EngineMode::Commands),
            _ => Some(EngineMode::Render),
        }
    }

    fn planned(graph: &FrameGraph) -> Plan {
        let compiled = compile(graph).expect("the graph compiles");
        plan(graph, &compiled, &modes).expect("the graph plans")
    }

    fn opens(plan: &Plan) -> Vec<bool> {
        plan.passes
            .iter()
            .map(|p| p.group.is_some_and(|(_, opens)| opens))
            .collect()
    }

    const CLEAR: Option<pomme_shader::ir::Load> =
        Some(pomme_shader::ir::Load::Clear(ClearValue::Color([0.0; 4])));
    const CLEAR_DEPTH: Option<pomme_shader::ir::Load> =
        Some(pomme_shader::ir::Load::Clear(ClearValue::Depth(1.0)));
    const KEEP: Option<pomme_shader::ir::Load> = Some(pomme_shader::ir::Load::Keep);

    /// Sky, terrain and hand over the cleared swapchain image and depth
    /// share one render pass.
    #[test]
    fn passes_over_the_same_targets_share_a_render_pass() {
        let graph = FrameGraph {
            resources: images(&[]),
            passes: vec![
                Pass::engine("uploads"),
                drawing("sky", CLEAR, CLEAR_DEPTH),
                drawing("terrain", KEEP, KEEP),
                drawing("hand", KEEP, KEEP),
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert_eq!(plan.groups.len(), 1);
        let group = &plan.groups[0];
        assert_eq!(group.color[0].load, Load::Clear(Color::Value([0.0; 4])));
        assert_eq!(group.color[0].store, StoreOp::Store);
        // Nothing reads the depth after the frame.
        assert_eq!(group.depth.map(|d| d.store), Some(StoreOp::Discard));
        assert_eq!(opens(&plan), [false, true, false, false]);
        assert_eq!(plan.passes[0].mode, EngineMode::Commands);
        // The first touch of each image leaves whatever the engine had it
        // in; nothing after that moves.
        let first = &plan.passes[1].transitions;
        assert_eq!(first.len(), 2);
        assert!(first.iter().all(|t| t.from == From::Entry));
        assert!(plan.passes[2..].iter().all(|p| p.transitions.is_empty()));
        assert_eq!(
            plan.engine_final,
            [
                (ResourceId(0), Use::ColorAttachment),
                (ResourceId(1), Use::DepthAttachment)
            ]
        );
    }

    /// Distant terrain samples the depth between two render passes over it:
    /// the depth moves to `DepthRead` and back, the first render pass stores
    /// it for that, and the image distant terrain draws moves to be sampled
    /// by the composite.
    #[test]
    fn a_pass_sampling_the_depth_splits_the_render_pass() {
        let graph = FrameGraph {
            resources: images(&[("distant_color", Format::Rgba8Unorm)]),
            passes: vec![
                drawing("terrain", CLEAR, CLEAR_DEPTH),
                Pass {
                    reads: vec![Access::whole(ResourceId(1))],
                    color: vec![color(2, CLEAR)],
                    ..Pass::engine("distant")
                },
                Pass {
                    reads: vec![Access::whole(ResourceId(2))],
                    ..drawing("composite", KEEP, KEEP)
                },
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.groups[0].depth.map(|d| d.store), Some(StoreOp::Store));
        let distant = &plan.passes[1];
        assert_eq!(distant.mode, EngineMode::Commands);
        assert!(distant.transitions.contains(&Transition {
            image: ResourceId(1),
            mip: None,
            layer: None,
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
        assert!(distant.transitions.contains(&Transition {
            image: ResourceId(2),
            mip: None,
            layer: None,
            from: From::Entry,
            to: Use::ColorAttachment,
        }));
        let composite = &plan.passes[2];
        assert_eq!(composite.group, Some((1, true)));
        assert!(composite.transitions.contains(&Transition {
            image: ResourceId(1),
            mip: None,
            layer: None,
            from: From::Use(Use::DepthRead),
            to: Use::DepthAttachment,
        }));
        assert!(composite.transitions.contains(&Transition {
            image: ResourceId(2),
            mip: None,
            layer: None,
            from: From::Use(Use::ColorAttachment),
            to: Use::ShaderRead,
        }));
    }

    /// A pass over the open render pass's targets still begins its own when
    /// an image it samples has to move first.
    #[test]
    fn a_transition_ends_the_open_render_pass() {
        let graph = FrameGraph {
            resources: images(&[("lightmap", Format::Rgba8Unorm)]),
            passes: vec![
                drawing("sky", CLEAR, CLEAR_DEPTH),
                Pass {
                    reads: vec![Access::whole(ResourceId(2))],
                    ..drawing("terrain", KEEP, KEEP)
                },
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert_eq!(opens(&plan), [true, true]);
        assert_eq!(
            plan.passes[1].transitions,
            [Transition {
                image: ResourceId(2),
                mip: None,
                layer: None,
                from: From::Entry,
                to: Use::ShaderRead,
            }]
        );
        assert_eq!(plan.groups[1].color[0].load, Load::Keep);
    }

    /// A depth target the pass only tests stays attached, so sampling it in
    /// the next pass still needs a transition.
    #[test]
    fn a_tested_depth_target_is_attached_before_it_is_sampled() {
        let graph = FrameGraph {
            resources: images(&[]),
            passes: vec![
                drawing("opaque", CLEAR, CLEAR_DEPTH),
                Pass {
                    color: vec![color(0, KEEP)],
                    depth: Some(depth(1, false, KEEP)),
                    ..Pass::engine("water")
                },
                Pass {
                    reads: vec![Access::whole(ResourceId(1))],
                    ..Pass::engine("uploads")
                },
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert_eq!(plan.passes[1].group, Some((0, false)));
        assert_eq!(
            plan.passes[2].transitions,
            [Transition {
                image: ResourceId(1),
                mip: None,
                layer: None,
                from: From::Use(Use::DepthAttachment),
                to: Use::DepthRead,
            }]
        );
    }

    fn owned(name: &str, mips: u32) -> Resource {
        Resource {
            name: name.to_owned(),
            kind: ResourceKind::Texture(TextureDesc {
                mips: Mips::Count(mips),
                ..TextureDesc::screen(Format::Rgba16Float)
            }),
            lifetime: Lifetime::Transient,
        }
    }

    fn fullscreen(name: &str) -> Pass {
        Pass {
            kind: PassKind::Fullscreen {
                vertex: ShaderId(0),
                fragment: ShaderId(1),
            },
            ..Pass::engine(name)
        }
    }

    /// A full-screen pass draws a texture's first mip, a copy shrinks it
    /// into the second, and a last pass samples both: each mip moves on
    /// its own, and the plan says what each ends the frame in.
    #[test]
    fn graph_owned_mips_move_on_their_own() {
        let mip = |mip: u32| Access {
            mip: Some(mip),
            ..Access::base(ResourceId(0))
        };
        let graph = FrameGraph {
            resources: vec![owned("bloom", 2), owned("out", 1)],
            passes: vec![
                Pass {
                    color: vec![color(0, None)],
                    ..fullscreen("seed")
                },
                Pass {
                    kind: PassKind::Copy {
                        from: mip(0),
                        to: mip(1),
                    },
                    ..Pass::engine("shrink")
                },
                Pass {
                    reads: vec![Access::whole(ResourceId(0))],
                    color: vec![color(1, None)],
                    ..fullscreen("combine")
                },
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        let modes: Vec<EngineMode> = plan.passes.iter().map(|p| p.mode).collect();
        assert_eq!(
            modes,
            [EngineMode::Render, EngineMode::Commands, EngineMode::Render]
        );
        assert!(matches!(plan.passes[1].step, Step::Copy { .. }));
        let shrink = &plan.passes[1].transitions;
        assert!(shrink.contains(&Transition {
            image: ResourceId(0),
            mip: Some(0),
            layer: None,
            from: From::Use(Use::ColorAttachment),
            to: Use::CopySrc,
        }));
        assert!(shrink.contains(&Transition {
            image: ResourceId(0),
            mip: Some(1),
            layer: None,
            from: From::Entry,
            to: Use::CopyDst,
        }));
        let combine = &plan.passes[2].transitions;
        assert!(combine.contains(&Transition {
            image: ResourceId(0),
            mip: Some(1),
            layer: None,
            from: From::Use(Use::CopyDst),
            to: Use::ShaderRead,
        }));
        // The first write of each texture discards, and the copy's source
        // is stored for it.
        assert_eq!(
            plan.groups[0].color[0].load,
            Load::Clear(Color::Value([0.0; 4]))
        );
        assert_eq!(plan.groups[0].color[0].store, StoreOp::Store);
        assert_eq!(
            plan.owned_final,
            [
                (mip(0), Use::ShaderRead),
                (mip(1), Use::ShaderRead),
                (Access::base(ResourceId(1)), Use::ColorAttachment),
            ]
        );
        assert!(plan.engine_final.is_empty());
    }

    /// Two compute passes writing one texture, and two copies into one
    /// mip, each wait on the one before: no render pass orders them. The
    /// texture ends the frame in the write, which the next frame's first
    /// write waits on too.
    #[test]
    fn repeated_storage_writes_and_copies_keep_their_barriers() {
        let compute = |name: &str| Pass {
            kind: PassKind::Compute {
                shader: ShaderId(0),
                dispatch: Dispatch::Groups([1, 1, 1]),
            },
            writes: vec![Access::base(ResourceId(0))],
            ..Pass::engine(name)
        };
        let copy = |name: &str| Pass {
            kind: PassKind::Copy {
                from: Access::base(ResourceId(0)),
                to: Access::base(ResourceId(1)),
            },
            ..Pass::engine(name)
        };
        let graph = FrameGraph {
            resources: vec![owned("accumulate", 1), owned("copy", 1)],
            passes: vec![
                compute("first"),
                compute("second"),
                copy("one"),
                copy("two"),
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        let moved = |pass: usize, image: u32, usage: Use| {
            plan.passes[pass].transitions.contains(&Transition {
                image: ResourceId(image),
                mip: None,
                layer: None,
                from: From::Use(usage),
                to: usage,
            })
        };
        assert!(moved(1, 0, Use::StorageWrite));
        assert!(moved(3, 1, Use::CopyDst));
        let copied = (Access::base(ResourceId(1)), Use::CopyDst);
        assert!(plan.owned_final.contains(&copied));
    }

    fn array(format: Format) -> Resource {
        Resource {
            name: "cascades".to_owned(),
            kind: ResourceKind::Texture(TextureDesc {
                dimension: Dimension::D2Array,
                layers: 3,
                ..TextureDesc::screen(format)
            }),
            lifetime: Lifetime::Transient,
        }
    }

    /// Each layer of a depth array is its own attachment: passes into two
    /// layers don't share a render pass, a pass can sample a layer while
    /// another is still undrawn, and only the layers that moved move back
    /// when the whole array is sampled.
    #[test]
    fn depth_layers_move_on_their_own() {
        let layer = |layer: u32| Access {
            layer: Some(layer),
            ..Access::base(ResourceId(0))
        };
        let cascade = |name: &str, at: u32, load| Pass {
            depth: Some(DepthTarget {
                target: layer(at),
                ..depth(0, true, load)
            }),
            ..Pass::engine(name)
        };
        let graph = FrameGraph {
            resources: vec![array(Format::Depth32Float), owned("out", 1)],
            passes: vec![
                cascade("near", 0, CLEAR_DEPTH),
                cascade("near_again", 0, KEEP),
                cascade("middle", 1, CLEAR_DEPTH),
                Pass {
                    reads: vec![Access {
                        mip: None,
                        ..layer(0)
                    }],
                    color: vec![color(1, None)],
                    ..cascade("far", 2, CLEAR_DEPTH)
                },
                Pass {
                    reads: vec![Access::whole(ResourceId(0))],
                    color: vec![color(1, None)],
                    ..fullscreen("light")
                },
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert_eq!(opens(&plan), [true, false, true, true, true]);
        let layers: Vec<Option<u32>> = plan
            .groups
            .iter()
            .map(|g| g.depth.map(|d| d.layer))
            .collect();
        assert_eq!(layers, [Some(0), Some(1), Some(2), None]);
        assert!(plan.groups[..3].iter().all(
            |g| g.depth.map(|d| (d.load, d.store)) == Some((Load::Clear(1.0), StoreOp::Store))
        ));
        let moved = |pass: usize| -> Vec<Transition> {
            plan.passes[pass]
                .transitions
                .iter()
                .copied()
                .filter(|t| t.image == ResourceId(0))
                .collect()
        };
        let step = |layer: u32, from, to| Transition {
            image: ResourceId(0),
            mip: Some(0),
            layer: Some(layer),
            from,
            to,
        };
        assert_eq!(moved(0), [step(0, From::Entry, Use::DepthAttachment)]);
        assert_eq!(moved(1), []);
        assert_eq!(moved(2), [step(1, From::Entry, Use::DepthAttachment)]);
        let far = moved(3);
        assert_eq!(far.len(), 2);
        assert!(far.contains(&step(2, From::Entry, Use::DepthAttachment)));
        let written = From::Use(Use::DepthAttachment);
        assert!(far.contains(&step(0, written, Use::DepthRead)));
        // Layer 0 is sampled already.
        assert_eq!(
            moved(4),
            [
                step(1, written, Use::DepthRead),
                step(2, written, Use::DepthRead)
            ]
        );
        assert_eq!(
            plan.owned_final[..3],
            [0, 1, 2].map(|l| (layer(l), Use::DepthRead))
        );
    }

    #[test]
    fn only_depth_arrays_are_made() {
        let graph = FrameGraph {
            resources: vec![array(Format::Rgba16Float)],
            passes: vec![Pass {
                color: vec![color(0, None)],
                ..fullscreen("draw")
            }],
            ..FrameGraph::default()
        };
        let compiled = compile(&graph).expect("the graph compiles");
        let error = plan(&graph, &compiled, &modes).expect_err("a color array");
        assert!(error.contains("cascades"));
    }

    #[test]
    fn layered_textures_dont_copy() {
        let base = |id| Access::base(ResourceId(id));
        let layer = Access {
            layer: Some(1),
            ..base(0)
        };
        for (from, to) in [(layer, base(1)), (base(1), layer)] {
            let mut resources = vec![array(Format::Depth32Float), array(Format::Depth32Float)];
            if let ResourceKind::Texture(desc) = &mut resources[1].kind {
                (desc.dimension, desc.layers) = (Dimension::D2, 1);
            }
            resources
                .iter_mut()
                .for_each(|r| r.lifetime = Lifetime::External);
            let graph = FrameGraph {
                resources,
                passes: vec![Pass {
                    kind: PassKind::Copy { from, to },
                    ..Pass::engine("keep")
                }],
                ..FrameGraph::default()
            };
            let compiled = compile(&graph).expect("the graph compiles");
            let error = plan(&graph, &compiled, &modes).expect_err("a layer's copy");
            assert!(error.contains("`keep`"), "{error}");
        }
    }

    /// Depth, and textures of one format and size, copy texel for texel,
    /// between the depth's own copy uses; a mip into a smaller one is a
    /// blit.
    #[test]
    fn copies_of_the_same_format_and_size_are_exact() {
        let kept = |name: &str, format| Resource {
            name: name.into(),
            kind: ResourceKind::Texture(TextureDesc {
                mips: Mips::Count(if format == Format::Depth32Float { 1 } else { 2 }),
                ..TextureDesc::screen(format)
            }),
            lifetime: Lifetime::External,
        };
        let copy = |name: &str, from: Access, to: Access| Pass {
            kind: PassKind::Copy { from, to },
            ..Pass::engine(name)
        };
        let base = |id| Access::base(ResourceId(id));
        let graph = FrameGraph {
            resources: vec![
                kept("depthtex0", Format::Depth32Float),
                kept("depthtex1", Format::Depth32Float),
                kept("colortex3.alt", Format::Rgba32Float),
                kept("colortex3", Format::Rgba32Float),
                kept("colortex4", Format::Rgba16Float),
            ],
            passes: vec![
                copy("depth", base(0), base(1)),
                copy("float", base(2), base(3)),
                copy(
                    "shrink",
                    base(4),
                    Access {
                        mip: Some(1),
                        ..base(4)
                    },
                ),
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        let exact: Vec<bool> = plan
            .passes
            .iter()
            .map(|p| matches!(p.step, Step::Copy { exact: true, .. }))
            .collect();
        assert_eq!(exact, [true, true, false]);
        let to: Vec<Use> = plan.passes[..2]
            .iter()
            .flat_map(|p| &p.transitions)
            .map(|t| t.to)
            .collect();
        assert_eq!(
            to,
            [
                Use::DepthCopySrc,
                Use::DepthCopyDst,
                Use::CopySrc,
                Use::CopyDst
            ]
        );
    }

    /// A pass on the encoder can declare more targets than one render pass
    /// has, as the sky's two programs can together; a drawing one can't.
    #[test]
    fn only_a_render_pass_bounds_its_targets() {
        let count = crate::renderer::rhi::MAX_COLOR_TARGETS as u32 + 2;
        let graph = |name: &str| FrameGraph {
            resources: (0..count)
                .map(|i| {
                    engine(
                        &format!("colortex{i}"),
                        Format::Rgba8Unorm,
                        Lifetime::External,
                    )
                })
                .collect(),
            passes: vec![Pass {
                color: (0..count).map(|i| color(i, None)).collect(),
                ..Pass::engine(name)
            }],
            ..FrameGraph::default()
        };
        let sky = planned(&graph("uploads"));
        assert_eq!(sky.passes[0].mode, EngineMode::Commands);
        assert_eq!(sky.passes[0].transitions.len(), count as usize);
        let drawn = graph("terrain");
        let compiled = compile(&drawn).expect("the graph compiles");
        let error = plan(&drawn, &compiled, &modes).expect_err("too many targets");
        assert!(error.contains("terrain"), "{error}");
    }

    /// A clear to the fog color stays one, for the engine to give each
    /// frame.
    #[test]
    fn a_fog_clear_waits_for_the_frame() {
        let graph = FrameGraph {
            resources: images(&[]),
            passes: vec![drawing(
                "clear",
                Some(pomme_shader::ir::Load::Clear(ClearValue::EngineFog)),
                CLEAR_DEPTH,
            )],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert_eq!(plan.groups[0].color[0].load, Load::Clear(Color::EngineFog));
    }

    #[test]
    fn an_unknown_engine_pass_is_an_error() {
        let graph = FrameGraph {
            passes: vec![Pass::engine("teleport")],
            ..FrameGraph::default()
        };
        let compiled = compile(&graph).expect("the graph compiles");
        let error = plan(&graph, &compiled, &|_| None).expect_err("no such pass");
        assert!(error.contains("teleport"));
    }
}
