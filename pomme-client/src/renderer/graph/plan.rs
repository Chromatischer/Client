//! What the executor records for a compiled graph, worked out once per
//! build and without a GPU: the transitions before each pass, which passes
//! share a render pass, and each render pass's attachments.
//!
//! Graphs over the engine's own images plan. A graph-owned texture is
//! refused until something allocates them, as is a pass sampling the depth
//! it tests, which needs a read-only depth layout the RHI lacks.

use pomme_shader::graph::{self, CompiledGraph, LoadOp, StoreOp, Use};
use pomme_shader::ir::{ClearValue, FrameGraph, Mips, PassKind, ResourceId, ResourceKind};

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

/// An engine image moving to `to` before a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub image: ResourceId,
    pub from: From,
    pub to: Use,
}

/// What an attachment holds when its render pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load<T> {
    Keep,
    Clear(T),
}

/// An attachment of a render pass, with the load operation of the pass
/// that begins it and the store operation of the pass that ends it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attachment<T> {
    pub image: ResourceId,
    pub load: Load<T>,
    pub store: StoreOp,
}

/// Consecutive passes drawing into one render pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub color: Vec<Attachment<[f32; 4]>>,
    pub depth: Option<Attachment<f32>>,
}

/// One compiled pass as the executor records it.
#[derive(Clone, Debug)]
pub struct PassPlan {
    /// The engine pass's name.
    pub name: String,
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
            ResourceKind::Engine { desc, .. } if desc.layers > 1 || desc.mips != Mips::Count(1) => {
                return Err(format!(
                    "engine image `{}` has more than one mip or layer",
                    resource.name
                ));
            }
            ResourceKind::Engine { .. } => {}
            ResourceKind::Texture(_) => {
                return Err(format!(
                    "graph `{}` owns texture `{}`, which nothing allocates yet",
                    graph.label, resource.name
                ));
            }
        }
    }

    let mut passes: Vec<PassPlan> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    // The open group and the images it draws into.
    let mut open: Option<(usize, Vec<ResourceId>)> = None;
    for cp in &compiled.passes {
        let pass = &graph.passes[cp.pass];
        let PassKind::Engine { name } = &pass.kind;
        let mode = mode(name).ok_or_else(|| format!("the engine has no pass `{name}`"))?;
        if mode == EngineMode::Render && cp.color.is_empty() && cp.depth.is_none() {
            return Err(format!("pass `{name}` draws without targets"));
        }
        if let Some(depth) = &pass.depth
            && pass
                .reads
                .iter()
                .any(|r| r.resource == depth.target.resource)
        {
            return Err(format!(
                "pass `{name}` samples the depth it tests, which needs a read-only depth layout"
            ));
        }

        // Moving between equal uses needs no barrier: these are attachment
        // writes, which render pass dependencies order, and reads.
        let transitions: Vec<Transition> = cp
            .barriers
            .iter()
            .filter_map(|b| {
                let to = attached(b.to);
                let from = match b.from {
                    Use::Undefined => From::Entry,
                    from => From::Use(attached(from)),
                };
                (from != From::Use(to)).then_some(Transition {
                    image: b.subresource.resource,
                    from,
                    to,
                })
            })
            .collect();

        let images: Vec<ResourceId> = cp
            .color
            .iter()
            .chain(&cp.depth)
            .map(|a| a.target.resource)
            .collect();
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
            mode,
            transitions,
            group,
        });
    }

    let engine_final = compiled
        .final_uses
        .iter()
        .enumerate()
        .filter(|(_, usage)| **usage != Use::Undefined)
        .map(|(id, usage)| (ResourceId(id as u32), attached(*usage)))
        .collect();
    Ok(Plan {
        passes,
        groups,
        engine_final,
    })
}

/// A color attachment's clear; a discarded one clears to anything.
fn color_clear(load: LoadOp) -> Option<Load<[f32; 4]>> {
    match load {
        LoadOp::Keep => Some(Load::Keep),
        LoadOp::Clear(ClearValue::Color(c)) => Some(Load::Clear(c)),
        LoadOp::Discard => Some(Load::Clear([0.0; 4])),
        LoadOp::Clear(ClearValue::Depth(_)) => None,
    }
}

/// A depth attachment's clear; a discarded one clears to anything.
fn depth_clear(load: LoadOp) -> Option<Load<f32>> {
    match load {
        LoadOp::Keep => Some(Load::Keep),
        LoadOp::Clear(ClearValue::Depth(d)) => Some(Load::Clear(d)),
        LoadOp::Discard => Some(Load::Clear(1.0)),
        LoadOp::Clear(ClearValue::Color(_)) => None,
    }
}

fn attachment<T>(
    ops: &graph::AttachmentOps,
    pass: &str,
    load: fn(LoadOp) -> Option<Load<T>>,
) -> Result<Attachment<T>, String> {
    Ok(Attachment {
        image: ops.target.resource,
        load: load(ops.load)
            .ok_or_else(|| format!("pass `{pass}` clears an attachment to the wrong kind"))?,
        store: ops.store,
    })
}

#[cfg(test)]
mod tests {
    use pomme_shader::graph::compile;
    use pomme_shader::ir::{
        Access, ColorTarget, DepthTarget, Format, Lifetime, Pass, Resource, TextureDesc,
    };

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
        assert_eq!(group.color[0].load, Load::Clear([0.0; 4]));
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
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
        assert!(distant.transitions.contains(&Transition {
            image: ResourceId(2),
            from: From::Entry,
            to: Use::ColorAttachment,
        }));
        let composite = &plan.passes[2];
        assert_eq!(composite.group, Some((1, true)));
        assert!(composite.transitions.contains(&Transition {
            image: ResourceId(1),
            from: From::Use(Use::DepthRead),
            to: Use::DepthAttachment,
        }));
        assert!(composite.transitions.contains(&Transition {
            image: ResourceId(2),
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
                from: From::Use(Use::DepthAttachment),
                to: Use::DepthRead,
            }]
        );
    }

    #[test]
    fn sampling_the_tested_depth_is_refused() {
        let graph = FrameGraph {
            resources: images(&[]),
            passes: vec![
                drawing("opaque", CLEAR, CLEAR_DEPTH),
                Pass {
                    reads: vec![Access::whole(ResourceId(1))],
                    color: vec![color(0, KEEP)],
                    depth: Some(depth(1, false, KEEP)),
                    ..Pass::engine("water")
                },
            ],
            ..FrameGraph::default()
        };
        let compiled = compile(&graph).expect("the compiler allows it");
        let error = plan(&graph, &compiled, &modes).expect_err("the RHI can't");
        assert!(error.contains("water"));
    }

    #[test]
    fn a_graph_owned_texture_is_refused() {
        let graph = FrameGraph {
            resources: vec![Resource {
                name: "bloom".to_owned(),
                kind: ResourceKind::Texture(TextureDesc::screen(Format::Rgba16Float)),
                lifetime: Lifetime::Transient,
            }],
            passes: vec![Pass {
                color: vec![color(0, None)],
                ..Pass::engine("bloom")
            }],
            ..FrameGraph::default()
        };
        let compiled = compile(&graph).expect("the graph compiles");
        let error = plan(&graph, &compiled, &modes).expect_err("nothing allocates it");
        assert!(error.contains("bloom"));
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
