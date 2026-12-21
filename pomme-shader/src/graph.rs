//! The frame graph compiler: checks a [`FrameGraph`]'s accesses and hazards
//! and derives what a renderer records per pass: frame-start clears,
//! barriers, and attachment load and store operations. It also computes when
//! each resource is in use, which transients can share memory, and which
//! history resources swap copies after the frame.

use std::collections::{BTreeMap, BTreeSet};

use crate::diagnostic::{self, Diagnostic};
use crate::ir::*;

/// How a subresource is used between two barriers; these map one to one
/// onto the renderer's texture uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Use {
    /// Contents do not matter; only valid as the use being left.
    Undefined,
    /// A clear's destination.
    CopyDst,
    /// A depth clear's destination.
    DepthCopyDst,
    /// Sampled by a vertex or fragment shader.
    ShaderRead,
    /// Sampled as depth, or a depth attachment that is only tested.
    DepthRead,
    ColorAttachment,
    DepthAttachment,
    /// Handed to presentation; only engine images leave the frame in it.
    Present,
}

impl Use {
    /// Whether this use can modify the contents.
    pub fn writes(self) -> bool {
        matches!(
            self,
            Self::CopyDst | Self::DepthCopyDst | Self::ColorAttachment | Self::DepthAttachment
        )
    }
}

/// `subresource` moving from one use to the next. `mip` or `layer` `None`
/// means all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    pub subresource: Access,
    pub from: Use,
    pub to: Use,
}

/// A frame-start clear recorded before a pass, after `barrier` moves the
/// subresource to `CopyDst` or `DepthCopyDst`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameClear {
    pub subresource: Access,
    pub value: ClearValue,
    pub barrier: Barrier,
}

/// Attachment contents at the beginning of a render pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp {
    Keep,
    Clear(ClearValue),
    Discard,
}

/// Whether attachment contents survive the render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOp {
    Store,
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttachmentOps {
    pub target: Access,
    pub load: LoadOp,
    pub store: StoreOp,
}

/// What a renderer records for one pass, in order: `clears`, then
/// `barriers`, then the pass.
#[derive(Clone, Debug)]
pub struct CompiledPass {
    /// Index into [`FrameGraph::passes`].
    pub pass: usize,
    pub name: String,
    pub clears: Vec<FrameClear>,
    pub barriers: Vec<Barrier>,
    /// Per color target, in the pass's order.
    pub color: Vec<AttachmentOps>,
    pub depth: Option<AttachmentOps>,
}

/// The passes in which a resource is used, inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLifetime {
    pub first: usize,
    pub last: usize,
}

/// Resources sharing one allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasAllocation {
    pub resources: Vec<ResourceId>,
}

/// The result of [`compile`].
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    pub passes: Vec<CompiledPass>,
    /// Per resource, the passes using it; `None` if none does.
    pub lifetimes: Vec<Option<ResourceLifetime>>,
    /// Graph-owned resources grouped by the allocation they share; every
    /// used graph-owned resource is in exactly one group.
    pub allocations: Vec<AliasAllocation>,
    /// Per resource, the use it rests in between frames: after creation, and
    /// after `end_barriers`. `Undefined` for transient, cleared and engine
    /// resources.
    pub rest_uses: Vec<Use>,
    /// Barriers after the last pass that return history and persistent
    /// resources to their rest use.
    pub end_barriers: Vec<Barrier>,
    /// History resources whose two copies swap after the frame.
    pub history_swaps: Vec<ResourceId>,
}

/// Mips tracked for a `Mips::Full` chain whose size follows the screen:
/// enough for 16,384 texels.
const DYNAMIC_MIPS: u32 = 15;

/// Resolutions at which screen-relative sizes are compared.
const PROBES: [[u32; 2]; 4] = [[1920, 1080], [1280, 720], [2560, 1440], [1366, 768]];

/// The description of a graph-owned texture, or of an engine image that has
/// one.
pub fn texture(r: &Resource) -> Option<&TextureDesc> {
    match &r.kind {
        ResourceKind::Texture(d) | ResourceKind::Engine { desc: Some(d), .. } => Some(d),
        ResourceKind::Engine { desc: None, .. } => None,
    }
}

fn is_depth(r: &Resource) -> bool {
    texture(r).is_some_and(|d| d.format.is_depth())
}

/// The mips the compiler tracks for `d`.
pub fn mip_count(d: &TextureDesc) -> u32 {
    match d.mips {
        Mips::Count(n) => n,
        Mips::Full if d.size.is_dynamic() => DYNAMIC_MIPS,
        Mips::Full => {
            let side = d
                .size
                .resolve([1, 1], [1, 1])
                .into_iter()
                .max()
                .unwrap_or(1);
            32 - side.leading_zeros()
        }
    }
}

/// The layers of `d`; cube maps have 6 per cube.
pub fn layer_count(d: &TextureDesc) -> u32 {
    d.layers.max(1)
}

/// One mip of one layer of one copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Cell {
    resource: ResourceId,
    previous: bool,
    mip: u32,
    layer: u32,
}

/// Where in a pass an access is declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    Read,
    Color(usize),
    Depth,
}

/// One access of a pass, as the compiler sees it.
#[derive(Clone, Copy, Debug)]
struct Touch {
    access: Access,
    usage: Use,
    /// Reads existing contents.
    read: bool,
    write: bool,
    slot: Slot,
}

struct Compiler<'a> {
    graph: &'a FrameGraph,
    diagnostics: Vec<Diagnostic>,
}

impl Compiler<'_> {
    fn resource(&self, id: ResourceId) -> &Resource {
        self.graph.resource(id)
    }

    fn cells(&self, access: Access) -> Vec<Cell> {
        let (mips, layers) = texture(self.resource(access.resource))
            .map_or((1, 1), |d| (mip_count(d), layer_count(d)));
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

    fn error(&mut self, code: &'static str, message: String) -> &mut Diagnostic {
        self.diagnostics.push(Diagnostic::new(code, message));
        let last = self.diagnostics.len() - 1;
        &mut self.diagnostics[last]
    }

    /// The accesses of pass `index`.
    fn touches(&self, index: usize) -> Vec<Touch> {
        let pass = &self.graph.passes[index];
        let mut out = Vec::new();
        for a in &pass.reads {
            let depth = self
                .graph
                .resources
                .get(a.resource.0 as usize)
                .is_some_and(is_depth);
            out.push(Touch {
                access: *a,
                usage: if depth {
                    Use::DepthRead
                } else {
                    Use::ShaderRead
                },
                read: true,
                write: false,
                slot: Slot::Read,
            });
        }
        for (i, c) in pass.color.iter().enumerate() {
            let keep = matches!(c.load, Some(Load::Keep));
            let clear = matches!(c.load, Some(Load::Clear(_)));
            let read = (keep || c.blends) && !clear;
            out.push(Touch {
                access: c.target,
                usage: Use::ColorAttachment,
                read,
                write: true,
                slot: Slot::Color(i),
            });
        }
        if let Some(d) = &pass.depth {
            let clear = matches!(d.load, Some(Load::Clear(_)));
            let read = (d.test || matches!(d.load, Some(Load::Keep)) || !d.write) && !clear;
            out.push(Touch {
                access: d.target,
                usage: if d.write {
                    Use::DepthAttachment
                } else {
                    Use::DepthRead
                },
                read,
                write: d.write,
                slot: Slot::Depth,
            });
        }
        out
    }

    /// E0107, E0212, E0214: each access names a resource that allows it.
    fn check_accesses(&mut self, index: usize, touches: &[Touch]) -> bool {
        let before = self.diagnostics.len();
        let name = self.graph.passes[index].name.clone();
        for t in touches {
            let Some(r) = self.graph.resources.get(t.access.resource.0 as usize) else {
                self.error(
                    "E0107",
                    format!(
                        "pass `{name}` uses resource {}, which the graph lacks",
                        t.access.resource.0
                    ),
                );
                continue;
            };
            let rname = r.name.clone();
            let history = matches!(r.lifetime, Lifetime::History { .. });
            if t.access.previous && !history {
                self.error(
                    "E0212",
                    format!(
                        "pass `{name}` reads `{rname}.previous`, but `{rname}` keeps no history"
                    ),
                );
            }
            if t.access.previous && t.write {
                self.error(
                    "E0212",
                    format!("pass `{name}` writes `{rname}.previous`, which is read-only"),
                );
            }
            let desc = texture(r).cloned();
            match (&desc, t.slot) {
                (Some(d), Slot::Color(_)) if d.format.is_depth() => {
                    self.error(
                        "E0212",
                        format!("pass `{name}` uses depth texture `{rname}` as a color attachment"),
                    );
                }
                (Some(d), Slot::Depth) if !d.format.is_depth() => {
                    self.error(
                        "E0212",
                        format!(
                            "pass `{name}` uses `{rname}` ({}) as its depth attachment, which needs `depth32float`",
                            d.format.name()
                        ),
                    );
                }
                _ => {}
            }
            if let Some(d) = &desc {
                if let Some(mip) = t.access.mip
                    && mip >= mip_count(d)
                {
                    self.error(
                        "E0214",
                        format!(
                            "pass `{name}` selects mip {mip} of `{rname}`, which has {} mips",
                            mip_count(d)
                        ),
                    );
                }
                if let Some(layer) = t.access.layer
                    && layer >= layer_count(d)
                {
                    self.error(
                        "E0214",
                        format!(
                            "pass `{name}` selects layer {layer} of `{rname}`, which has {} layers",
                            layer_count(d)
                        ),
                    );
                }
            }
        }
        self.diagnostics.len() == before
    }

    /// E0211: a pass reads and writes overlapping subresources.
    fn check_overlaps(&mut self, index: usize, touches: &[Touch]) {
        let name = self.graph.passes[index].name.clone();
        for (i, a) in touches.iter().enumerate() {
            for b in &touches[i + 1..] {
                let conflicting = (a.read && !a.write && b.write)
                    || (b.read && !b.write && a.write)
                    || (a.write && b.write);
                if !conflicting
                    || a.access.resource != b.access.resource
                    || a.access.previous != b.access.previous
                {
                    continue;
                }
                let same = |x: Option<u32>, y: Option<u32>| x.is_none() || y.is_none() || x == y;
                if !same(a.access.mip, b.access.mip) || !same(a.access.layer, b.access.layer) {
                    continue;
                }
                let rname = self.resource(a.access.resource).name.clone();
                self.error(
                    "E0211",
                    format!("pass `{name}` reads and writes the same subresource of `{rname}`"),
                )
                .help = Some("write to another resource, or another mip or layer".to_owned());
            }
        }
    }

    /// E0215: the attachments of one pass have the same size at every probe
    /// resolution.
    fn check_sizes(&mut self, index: usize) {
        let pass = &self.graph.passes[index];
        let targets: Vec<Access> = pass
            .color
            .iter()
            .map(|c| c.target)
            .chain(pass.depth.as_ref().map(|d| d.target))
            .collect();
        let graph = self.graph;
        let extent = |a: &Access| -> Option<Vec<[u32; 2]>> {
            let d = texture(graph.resource(a.resource))?;
            let mip = a.mip.unwrap_or(0);
            Some(
                PROBES
                    .iter()
                    .map(|p| {
                        let [w, h] = d.size.resolve(*p, *p);
                        [(w >> mip).max(1), (h >> mip).max(1)]
                    })
                    .collect(),
            )
        };
        let Some(first) = targets.first() else {
            return;
        };
        let expected = extent(first);
        for target in &targets[1..] {
            if extent(target) != expected {
                let (a, b) = (
                    self.resource(first.resource).name.clone(),
                    self.resource(target.resource).name.clone(),
                );
                let name = pass.name.clone();
                self.error(
                    "E0215",
                    format!("attachments `{a}` and `{b}` of pass `{name}` differ in size"),
                );
            }
        }
    }

    /// E0207: transient subresources are written before they are read.
    fn check_initialization(&mut self, touches: &[Vec<Touch>]) {
        let mut written: BTreeSet<Cell> = BTreeSet::new();
        let mut reported = BTreeSet::new();
        for (index, ts) in touches.iter().enumerate() {
            for t in ts {
                let r = self.resource(t.access.resource);
                if !t.read || t.access.previous || r.lifetime != Lifetime::Transient {
                    continue;
                }
                if self.cells(t.access).iter().all(|c| written.contains(c))
                    || !reported.insert((index, t.access.resource))
                {
                    continue;
                }
                let name = self.graph.passes[index].name.clone();
                let rname = r.name.clone();
                let later = touches[index + 1..]
                    .iter()
                    .position(|ts| {
                        ts.iter()
                            .any(|w| w.write && w.access.resource == t.access.resource)
                    })
                    .map(|i| self.graph.passes[i + index + 1].name.clone());
                let mut diagnostic = Diagnostic::new(
                    "E0207",
                    format!("pass `{name}` reads `{rname}` before any pass writes it this frame"),
                )
                .note(format!("`{rname}` is transient"));
                if let Some(writer) = later {
                    diagnostic = diagnostic
                        .note(format!("pass `{writer}` writes `{rname}` but runs later"))
                        .help(format!(
                            "move pass `{writer}` above `{name}`, or give `{rname}` a lifetime that keeps or clears it"
                        ));
                } else {
                    diagnostic = diagnostic.help(format!(
                        "write `{rname}` in an earlier pass, or give it a lifetime that keeps or clears it"
                    ));
                }
                self.diagnostics.push(diagnostic);
            }
            for t in ts.iter().filter(|t| t.write) {
                written.extend(self.cells(t.access));
            }
        }
    }
}

/// The use a resource rests in between frames.
fn rest_use(r: &Resource) -> Use {
    match r.lifetime {
        Lifetime::Transient | Lifetime::Cleared(_) | Lifetime::External => Use::Undefined,
        Lifetime::History { .. } | Lifetime::Persistent { .. } if is_depth(r) => Use::DepthRead,
        Lifetime::History { .. } | Lifetime::Persistent { .. } => Use::ShaderRead,
    }
}

/// Merges per-cell transitions into whole-resource, per-mip or per-cell
/// barriers.
fn merge(compiler: &Compiler, transitions: Vec<(Cell, Use, Use)>) -> Vec<Barrier> {
    type Key = (ResourceId, bool, Use, Use);
    let mut groups: BTreeMap<Key, BTreeSet<(u32, u32)>> = BTreeMap::new();
    for (cell, from, to) in transitions {
        groups
            .entry((cell.resource, cell.previous, from, to))
            .or_default()
            .insert((cell.mip, cell.layer));
    }
    let mut out = Vec::new();
    for ((resource, previous, from, to), cells) in groups {
        let all: BTreeSet<(u32, u32)> = compiler
            .cells(Access::whole(resource))
            .into_iter()
            .map(|c| (c.mip, c.layer))
            .collect();
        let base = Access {
            previous,
            ..Access::whole(resource)
        };
        if cells == all {
            out.push(Barrier {
                subresource: base,
                from,
                to,
            });
            continue;
        }
        let layers = texture(compiler.resource(resource)).map_or(1, layer_count);
        let mips: BTreeSet<u32> = cells.iter().map(|(m, _)| *m).collect();
        for mip in mips {
            let in_mip: Vec<u32> = cells
                .iter()
                .filter(|(m, _)| *m == mip)
                .map(|(_, l)| *l)
                .collect();
            if in_mip.len() as u32 == layers {
                out.push(Barrier {
                    subresource: Access {
                        mip: Some(mip),
                        ..base
                    },
                    from,
                    to,
                });
            } else {
                out.extend(in_mip.into_iter().map(|layer| Barrier {
                    subresource: Access {
                        mip: Some(mip),
                        layer: Some(layer),
                        ..base
                    },
                    from,
                    to,
                }));
            }
        }
    }
    out
}

/// Compiles `graph`, or says everything wrong with it.
pub fn compile(graph: &FrameGraph) -> Result<CompiledGraph, Vec<Diagnostic>> {
    let mut c = Compiler {
        graph,
        diagnostics: Vec::new(),
    };
    let touches: Vec<Vec<Touch>> = (0..graph.passes.len()).map(|i| c.touches(i)).collect();
    let mut valid = true;
    for (index, ts) in touches.iter().enumerate() {
        valid &= c.check_accesses(index, ts);
    }
    if valid {
        for (index, ts) in touches.iter().enumerate() {
            c.check_overlaps(index, ts);
            c.check_sizes(index);
        }
        c.check_initialization(&touches);
    }
    if !c.diagnostics.is_empty() {
        diagnostic::sort(&mut c.diagnostics);
        return Err(c.diagnostics);
    }

    let rest: Vec<Use> = graph.resources.iter().map(rest_use).collect();
    let mut state: BTreeMap<Cell, Use> = BTreeMap::new();
    for (id, r) in graph.resources.iter().enumerate() {
        let id = ResourceId(id as u32);
        let mut cells = c.cells(Access::whole(id));
        if matches!(r.lifetime, Lifetime::History { .. }) {
            cells.extend(c.cells(Access {
                previous: true,
                ..Access::whole(id)
            }));
        }
        for cell in cells {
            state.insert(cell, rest[id.0 as usize]);
        }
    }
    let mut touched: BTreeSet<Cell> = BTreeSet::new();
    let mut lifetimes: Vec<Option<ResourceLifetime>> = vec![None; graph.resources.len()];
    let mut passes = Vec::new();
    for (index, pass) in graph.passes.iter().enumerate() {
        let ts = &touches[index];
        let later_reads = |cell: &Cell| {
            touches[index + 1..].iter().any(|later| {
                later
                    .iter()
                    .any(|t| t.read && c.cells(t.access).contains(cell))
            })
        };

        // A cleared resource's first touch this frame clears it: by its load
        // operation where a pass writes it as an attachment that sets none,
        // else by a clear before the pass.
        let mut clears = Vec::new();
        let mut attachment_clears: BTreeMap<Slot, ClearValue> = BTreeMap::new();
        for t in ts {
            let r = c.resource(t.access.resource);
            let Lifetime::Cleared(value) = r.lifetime else {
                continue;
            };
            let fresh: Vec<Cell> = c
                .cells(t.access)
                .into_iter()
                .filter(|cell| !touched.contains(cell))
                .collect();
            if fresh.is_empty() {
                continue;
            }
            let load = match t.slot {
                Slot::Color(i) => pass.color[i].load,
                Slot::Depth => pass.depth.as_ref().and_then(|d| d.load),
                Slot::Read => Some(Load::Keep),
            };
            if load.is_none() && t.write {
                attachment_clears.insert(t.slot, value);
            } else {
                let to = if is_depth(r) {
                    Use::DepthCopyDst
                } else {
                    Use::CopyDst
                };
                for cell in &fresh {
                    let from = state.get(cell).copied().unwrap_or(Use::Undefined);
                    state.insert(*cell, to);
                    let subresource = Access {
                        resource: cell.resource,
                        previous: false,
                        mip: Some(cell.mip),
                        layer: Some(cell.layer),
                    };
                    clears.push(FrameClear {
                        subresource,
                        value,
                        barrier: Barrier {
                            subresource,
                            from,
                            to,
                        },
                    });
                }
            }
            touched.extend(fresh);
        }
        if let Some(first) = clears.first().copied()
            && clears.len() == c.cells(Access::whole(first.subresource.resource)).len()
            && clears
                .iter()
                .all(|cl| cl.subresource.resource == first.subresource.resource)
        {
            let whole = Access::whole(first.subresource.resource);
            clears = vec![FrameClear {
                subresource: whole,
                value: first.value,
                barrier: Barrier {
                    subresource: whole,
                    ..first.barrier
                },
            }];
        }

        let mut transitions = Vec::new();
        let mut first_touch: BTreeMap<Slot, bool> = BTreeMap::new();
        for t in ts {
            let cells = c.cells(t.access);
            first_touch.insert(
                t.slot,
                cells.iter().all(|cell| !touched.contains(cell))
                    || attachment_clears.contains_key(&t.slot),
            );
            for cell in cells {
                let from = state.get(&cell).copied().unwrap_or(Use::Undefined);
                if from != t.usage || from.writes() || t.usage.writes() {
                    transitions.push((cell, from, t.usage));
                }
                state.insert(cell, t.usage);
                touched.insert(cell);
            }
            let slot = &mut lifetimes[t.access.resource.0 as usize];
            match slot {
                Some(interval) => interval.last = index,
                None => {
                    *slot = Some(ResourceLifetime {
                        first: index,
                        last: index,
                    })
                }
            }
        }
        transitions.dedup_by(|a, b| a.0 == b.0 && a.2 == b.2);

        let ops = |target: Access, load: Option<Load>, slot: Slot| -> AttachmentOps {
            let r = c.resource(target.resource);
            let load = match load {
                Some(Load::Keep) => LoadOp::Keep,
                Some(Load::Clear(v)) => LoadOp::Clear(v),
                None => match attachment_clears.get(&slot) {
                    Some(v) => LoadOp::Clear(*v),
                    None if first_touch.get(&slot) == Some(&true)
                        && r.lifetime == Lifetime::Transient =>
                    {
                        LoadOp::Discard
                    }
                    None => LoadOp::Keep,
                },
            };
            let persists = !matches!(r.lifetime, Lifetime::Transient | Lifetime::Cleared(_));
            let store = if persists || c.cells(target).iter().any(&later_reads) {
                StoreOp::Store
            } else {
                StoreOp::Discard
            };
            AttachmentOps {
                target,
                load,
                store,
            }
        };
        passes.push(CompiledPass {
            pass: index,
            name: pass.name.clone(),
            clears,
            barriers: merge(&c, transitions),
            color: pass
                .color
                .iter()
                .enumerate()
                .map(|(i, t)| ops(t.target, t.load, Slot::Color(i)))
                .collect(),
            depth: pass
                .depth
                .as_ref()
                .map(|d| ops(d.target, d.load, Slot::Depth)),
        });
    }

    let last = passes.len().saturating_sub(1);
    for (id, usage) in rest.iter().enumerate() {
        if *usage != Use::Undefined
            && let Some(interval) = &mut lifetimes[id]
        {
            *interval = ResourceLifetime { first: 0, last };
        }
    }
    let end: Vec<(Cell, Use, Use)> = state
        .iter()
        .filter_map(|(cell, usage)| {
            let want = rest[cell.resource.0 as usize];
            (want != Use::Undefined && *usage != want).then_some((*cell, *usage, want))
        })
        .collect();
    let end_barriers = merge(&c, end);

    // Transients of one description share an allocation when their passes
    // don't overlap.
    let mut allocations: Vec<Vec<ResourceId>> = Vec::new();
    let mut by_first: Vec<usize> = (0..graph.resources.len())
        .filter(|i| {
            lifetimes[*i].is_some() && matches!(graph.resources[*i].kind, ResourceKind::Texture(_))
        })
        .collect();
    by_first.sort_by_key(|i| lifetimes[*i].map(|l| l.first));
    for id in by_first {
        let r = &graph.resources[id];
        let interval = lifetimes[id].unwrap_or(ResourceLifetime { first: 0, last });
        let shared = (r.lifetime == Lifetime::Transient)
            .then(|| {
                allocations.iter_mut().find(|group| {
                    group.iter().all(|other| {
                        let o = graph.resource(*other);
                        o.lifetime == Lifetime::Transient
                            && texture(o) == texture(r)
                            && lifetimes[other.0 as usize]
                                .is_some_and(|l| l.last < interval.first || interval.last < l.first)
                    })
                })
            })
            .flatten();
        match shared {
            Some(group) => group.push(ResourceId(id as u32)),
            None => allocations.push(vec![ResourceId(id as u32)]),
        }
    }
    let history_swaps = graph
        .resources
        .iter()
        .enumerate()
        .filter(|(i, r)| lifetimes[*i].is_some() && matches!(r.lifetime, Lifetime::History { .. }))
        .map(|(i, _)| ResourceId(i as u32))
        .collect();
    Ok(CompiledGraph {
        passes,
        lifetimes,
        allocations: allocations
            .into_iter()
            .map(|resources| AliasAllocation { resources })
            .collect(),
        rest_uses: rest,
        end_barriers,
        history_swaps,
    })
}
