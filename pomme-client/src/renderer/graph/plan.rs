//! What the executor records for a compiled graph, worked out once per
//! build and without a GPU: the transitions before each pass from the use
//! each image is in, which passes share a render pass, and the attachment
//! operations of each render pass.
//!
//! Graphs over the engine's own images plan; a graph-owned texture is
//! refused until something allocates them, clears them at frame start and
//! swaps their history.

use std::collections::HashMap;

use pomme_shader::graph::{self, CompiledGraph, LoadOp, StoreOp, Use};
use pomme_shader::ir::{Access, FrameGraph, Mips, PassKind, ResourceId, ResourceKind};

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

/// The use a subresource leaves for a transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Use(Use),
    /// The use an engine image is in when the frame starts, which only the
    /// engine knows.
    Entry,
}

/// A subresource moving to `to` before a pass; `mip` and `layer` of
/// `access` are `None` for all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub access: Access,
    pub from: From,
    pub to: Use,
}

/// An attachment of a render pass, with the load operation of the pass
/// that begins it and the store operation of the pass that ends it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attachment {
    pub target: Access,
    pub load: LoadOp,
    pub store: StoreOp,
}

/// Consecutive passes drawing into one render pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub color: Vec<Attachment>,
    pub depth: Option<Attachment>,
}

/// One compiled pass as the executor records it.
#[derive(Clone, Debug)]
pub struct PassPlan {
    /// Index into [`CompiledGraph::passes`].
    pub compiled: usize,
    pub mode: EngineMode,
    /// Transitions before the pass.
    pub transitions: Vec<Transition>,
    /// The render pass an [`EngineMode::Render`] pass draws in.
    pub group: Option<usize>,
    /// Whether the pass begins its group's render pass, ending the open one.
    pub opens: bool,
}

/// The whole frame.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub passes: Vec<PassPlan>,
    pub groups: Vec<Group>,
    /// Each engine image the frame touches and the use the frame leaves it
    /// in.
    pub engine_final: Vec<(ResourceId, Use)>,
}

/// One mip of one layer of one copy of a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Cell {
    resource: ResourceId,
    previous: bool,
    mip: u32,
    layer: u32,
}

impl Cell {
    fn access(self) -> Access {
        Access {
            resource: self.resource,
            previous: self.previous,
            mip: Some(self.mip),
            layer: Some(self.layer),
        }
    }
}

fn is_depth(graph: &FrameGraph, id: ResourceId) -> bool {
    graph::texture(graph.resource(id)).is_some_and(|d| d.format.is_depth())
}

/// Mips and layers of an image as the compiler counts them; images without
/// a description have one of each.
fn extent(graph: &FrameGraph, id: ResourceId) -> (u32, u32) {
    graph::texture(graph.resource(id))
        .map_or((1, 1), |d| (graph::mip_count(d), graph::layer_count(d)))
}

fn cells(graph: &FrameGraph, access: Access) -> Vec<Cell> {
    let (mips, layers) = extent(graph, access.resource);
    let mip_range = access.mip.map_or(0..mips, |m| m..m + 1);
    let layer_range = access.layer.map_or(0..layers, |l| l..l + 1);
    mip_range
        .flat_map(|mip| {
            layer_range.clone().map(move |layer| Cell {
                resource: access.resource,
                previous: access.previous,
                mip,
                layer,
            })
        })
        .collect()
}

/// The transitions that bring `cells` to `to`, updating `state`; cells of
/// one image moving alike are merged into one whole-image transition.
/// Moving between equal uses needs no barrier: these are attachment writes,
/// which render pass dependencies order, and reads.
fn transition(
    graph: &FrameGraph,
    state: &mut HashMap<Cell, From>,
    cells: &[Cell],
    to: Use,
) -> Vec<Transition> {
    let mut moved: Vec<(Cell, From)> = Vec::new();
    for &cell in cells {
        let from = state
            .get(&cell)
            .copied()
            .unwrap_or(From::Use(Use::Undefined));
        if from == From::Use(to) {
            continue;
        }
        state.insert(cell, From::Use(to));
        moved.push((cell, from));
    }
    let mut out: Vec<Transition> = Vec::new();
    let mut i = 0;
    while i < moved.len() {
        let (cell, from) = moved[i];
        let run = moved[i..]
            .iter()
            .take_while(|(c, f)| {
                c.resource == cell.resource && c.previous == cell.previous && *f == from
            })
            .count();
        let (mips, layers) = extent(graph, cell.resource);
        if run as u32 == mips * layers {
            out.push(Transition {
                access: Access {
                    previous: cell.previous,
                    ..Access::whole(cell.resource)
                },
                from,
                to,
            });
        } else {
            out.extend(moved[i..i + run].iter().map(|(c, f)| Transition {
                access: c.access(),
                from: *f,
                to,
            }));
        }
        i += run;
    }
    out
}

/// The attachments a pass draws into, in order: color targets, then depth.
fn targets(graph: &FrameGraph, pass: usize) -> Vec<Access> {
    let p = &graph.passes[pass];
    p.color
        .iter()
        .map(|c| c.target)
        .chain(p.depth.as_ref().map(|d| d.target))
        .collect()
}

/// Plans `compiled`, the compiled form of `graph`. `mode` says how each
/// engine pass records; an engine pass it doesn't know, or a graph-owned
/// texture, is an error.
pub fn plan(
    graph: &FrameGraph,
    compiled: &CompiledGraph,
    mode: &dyn Fn(&str) -> Option<EngineMode>,
) -> Result<Plan, String> {
    let mut state: HashMap<Cell, From> = HashMap::new();
    for (id, resource) in graph.resources.iter().enumerate() {
        match &resource.kind {
            ResourceKind::Engine { desc: Some(d), .. }
                if d.layers > 1 || d.mips != Mips::Count(1) =>
            {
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
        for cell in cells(graph, Access::whole(ResourceId(id as u32))) {
            state.insert(cell, From::Entry);
        }
    }

    let mut passes: Vec<PassPlan> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    // The open group and the targets it draws into.
    let mut open: Option<(usize, Vec<Access>)> = None;
    for (index, cp) in compiled.passes.iter().enumerate() {
        let pass = &graph.passes[cp.pass];
        let PassKind::Engine { name } = &pass.kind;
        let mode = mode(name).ok_or_else(|| format!("the engine has no pass `{name}`"))?;
        if mode == EngineMode::Render && cp.color.is_empty() && cp.depth.is_none() {
            return Err(format!("pass `{}` draws without targets", cp.name));
        }

        let depth_target = pass.depth.as_ref().map(|d| d.target.resource);
        let mut transitions = Vec::new();
        for barrier in &cp.barriers {
            // A depth target the pass only tests is still attached, which
            // needs the attachment use; `DepthRead` there means sampling
            // elsewhere.
            let to = if barrier.to == Use::DepthRead
                && Some(barrier.subresource.resource) == depth_target
            {
                Use::DepthAttachment
            } else {
                barrier.to
            };
            let cells = cells(graph, barrier.subresource);
            transitions.extend(transition(graph, &mut state, &cells, to));
        }
        // To the compiler, testing a depth target and sampling it are both
        // `DepthRead`, with nothing to move between them; here one is
        // attached and the other not.
        if let Some(depth) = &pass.depth {
            let cells = cells(graph, depth.target);
            transitions.extend(transition(graph, &mut state, &cells, Use::DepthAttachment));
        }
        for read in &pass.reads {
            if Some(read.resource) != depth_target && is_depth(graph, read.resource) {
                let cells = cells(graph, *read);
                transitions.extend(transition(graph, &mut state, &cells, Use::DepthRead));
            }
        }

        let attachments = targets(graph, cp.pass);
        let continues = mode == EngineMode::Render
            && transitions.is_empty()
            && open.as_ref().is_some_and(|(_, t)| *t == attachments)
            && cp
                .color
                .iter()
                .chain(&cp.depth)
                .all(|a| a.load == LoadOp::Keep);
        let (group, opens) = match mode {
            EngineMode::Render if continues => {
                let (group, _) = open.as_ref().ok_or("no render pass is open")?;
                let g = &mut groups[*group];
                for (slot, ops) in g.color.iter_mut().zip(&cp.color) {
                    slot.store = ops.store;
                }
                if let (Some(slot), Some(ops)) = (&mut g.depth, &cp.depth) {
                    slot.store = ops.store;
                }
                (Some(*group), false)
            }
            EngineMode::Render => {
                let attachment = |ops: &graph::AttachmentOps| Attachment {
                    target: ops.target,
                    load: ops.load,
                    store: ops.store,
                };
                groups.push(Group {
                    color: cp.color.iter().map(attachment).collect(),
                    depth: cp.depth.as_ref().map(attachment),
                });
                open = Some((groups.len() - 1, attachments));
                (Some(groups.len() - 1), true)
            }
            EngineMode::Commands => {
                open = None;
                (None, false)
            }
        };
        passes.push(PassPlan {
            compiled: index,
            mode,
            transitions,
            group,
            opens,
        });
    }

    let mut engine_final: Vec<(ResourceId, Use)> = state
        .into_iter()
        .filter_map(|(cell, from)| match from {
            From::Use(usage) => Some((cell.resource, usage)),
            From::Entry => None,
        })
        .collect();
    engine_final.sort();
    Ok(Plan {
        passes,
        groups,
        engine_final,
    })
}

#[cfg(test)]
mod tests {
    use pomme_shader::graph::compile;
    use pomme_shader::ir::*;

    use super::*;

    fn engine(name: &str, format: Format) -> Resource {
        Resource {
            name: name.to_owned(),
            kind: ResourceKind::Engine {
                name: name.to_owned(),
                desc: Some(TextureDesc::screen(format)),
            },
            lifetime: Lifetime::External,
        }
    }

    fn color(resource: u32, load: Option<Load>) -> ColorTarget {
        ColorTarget {
            target: Access::base(ResourceId(resource)),
            load,
            blends: false,
        }
    }

    fn depth(resource: u32, write: bool, load: Option<Load>) -> DepthTarget {
        DepthTarget {
            target: Access::base(ResourceId(resource)),
            test: true,
            write,
            load,
        }
    }

    fn drawing(name: &str, load: Option<Load>, depth_load: Option<Load>) -> Pass {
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

    fn whole(resource: u32) -> Access {
        Access::whole(ResourceId(resource))
    }

    const CLEAR: Option<Load> = Some(Load::Clear(ClearValue::Color([0.0; 4])));
    const CLEAR_DEPTH: Option<Load> = Some(Load::Clear(ClearValue::Depth(1.0)));
    const KEEP: Option<Load> = Some(Load::Keep);

    /// Sky, terrain and hand over the cleared swapchain image and depth
    /// share one render pass.
    #[test]
    fn passes_over_the_same_targets_share_a_render_pass() {
        let graph = FrameGraph {
            resources: vec![
                engine("swapchain", Format::Bgra8UnormSrgb),
                engine("depth", Format::Depth32Float),
            ],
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
        assert_eq!(
            group.color[0].load,
            LoadOp::Clear(ClearValue::Color([0.0; 4]))
        );
        assert_eq!(group.depth.map(|d| d.store), Some(StoreOp::Store));
        let opens: Vec<bool> = plan.passes.iter().map(|p| p.opens).collect();
        assert_eq!(opens, [false, true, false, false]);
        assert_eq!(plan.passes[0].mode, EngineMode::Commands);
        // The first touch of each engine image leaves whatever the engine
        // had it in; nothing after that moves.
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
    /// the depth moves to `DepthRead` and back, and the image it draws moves
    /// to be sampled by the composite.
    #[test]
    fn a_pass_sampling_the_depth_splits_the_render_pass() {
        let graph = FrameGraph {
            resources: vec![
                engine("swapchain", Format::Bgra8UnormSrgb),
                engine("depth", Format::Depth32Float),
                engine("distant_color", Format::Rgba8Unorm),
            ],
            passes: vec![
                drawing("terrain", CLEAR, CLEAR_DEPTH),
                Pass {
                    reads: vec![whole(1)],
                    color: vec![color(2, CLEAR)],
                    ..Pass::engine("distant")
                },
                Pass {
                    reads: vec![whole(2)],
                    ..drawing("composite", KEEP, KEEP)
                },
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert_eq!(plan.groups.len(), 2);
        let distant = &plan.passes[1];
        assert_eq!(distant.mode, EngineMode::Commands);
        assert!(distant.transitions.contains(&Transition {
            access: whole(1),
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
        assert!(distant.transitions.contains(&Transition {
            access: whole(2),
            from: From::Entry,
            to: Use::ColorAttachment,
        }));
        let composite = &plan.passes[2];
        assert!(composite.opens);
        assert!(composite.transitions.contains(&Transition {
            access: whole(1),
            from: From::Use(Use::DepthRead),
            to: Use::DepthAttachment,
        }));
        assert!(composite.transitions.contains(&Transition {
            access: whole(2),
            from: From::Use(Use::ColorAttachment),
            to: Use::ShaderRead,
        }));
    }

    /// A depth target the pass only tests stays attached, so sampling it in
    /// the next pass still needs a transition.
    #[test]
    fn a_tested_depth_target_is_attached_before_it_is_sampled() {
        let graph = FrameGraph {
            resources: vec![
                engine("scene", Format::Rgba16Float),
                engine("depth", Format::Depth32Float),
                engine("swapchain", Format::Bgra8UnormSrgb),
            ],
            passes: vec![
                drawing("opaque", CLEAR, CLEAR_DEPTH),
                Pass {
                    color: vec![color(0, KEEP)],
                    depth: Some(depth(1, false, KEEP)),
                    ..Pass::engine("water")
                },
                Pass {
                    reads: vec![whole(0), whole(1)],
                    color: vec![color(2, KEEP)],
                    ..Pass::engine("fog")
                },
            ],
            ..FrameGraph::default()
        };
        let plan = planned(&graph);
        assert!(!plan.passes[1].opens);
        assert_eq!(plan.passes[1].group, Some(0));
        let fog = &plan.passes[2];
        assert!(
            fog.transitions.contains(&Transition {
                access: whole(1),
                from: From::Use(Use::DepthAttachment),
                to: Use::DepthRead,
            }),
            "{:?}",
            fog.transitions
        );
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
