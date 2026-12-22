//! The frame graph compiler: checks a [`FrameGraph`]'s accesses and hazards
//! and derives what a renderer records per pass: the barriers between uses,
//! and attachment load and store operations.

use std::collections::BTreeMap;

use crate::diagnostic::{self, Diagnostic, Span};
use crate::ir::*;

/// How a subresource is used between two barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Use {
    /// Contents do not matter; only valid as the use being left.
    Undefined,
    /// Sampled by a vertex or fragment shader.
    ShaderRead,
    /// A depth texture sampled by a vertex or fragment shader.
    DepthRead,
    /// Sampled by a compute shader.
    ComputeRead,
    /// A depth texture sampled by a compute shader.
    DepthComputeRead,
    /// Written by a compute shader as a storage texture.
    StorageWrite,
    /// A copy's source.
    CopySrc,
    /// A copy's destination.
    CopyDst,
    /// A depth texture as a copy's source.
    DepthCopySrc,
    /// A depth texture as a copy's destination.
    DepthCopyDst,
    ColorAttachment,
    DepthAttachment,
    /// A depth attachment the pass only tests.
    DepthTest,
    /// Handed to presentation; only engine images leave the frame in it.
    Present,
}

impl Use {
    /// Whether this use can modify the contents.
    pub fn writes(self) -> bool {
        matches!(
            self,
            Self::ColorAttachment
                | Self::DepthAttachment
                | Self::StorageWrite
                | Self::CopyDst
                | Self::DepthCopyDst
        )
    }
}

/// `subresource` moving from one use to the next. `mip` or `layer` `None`
/// means all of them. A resource's first barrier in the frame comes from
/// `Undefined`: what it was in before the frame is its owner's to know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    pub subresource: Access,
    pub from: Use,
    pub to: Use,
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

/// What a renderer records for one pass: `barriers`, then the pass.
#[derive(Clone, Debug)]
pub struct CompiledPass {
    /// Index into [`FrameGraph::passes`].
    pub pass: usize,
    pub name: String,
    pub barriers: Vec<Barrier>,
    /// Per color target, in the pass's order.
    pub color: Vec<AttachmentOps>,
    pub depth: Option<AttachmentOps>,
}

/// The result of [`compile`].
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    pub passes: Vec<CompiledPass>,
    /// Per resource, the use the last pass touching its first mip and layer
    /// leaves them in; `Undefined` if no pass does.
    pub final_uses: Vec<Use>,
    /// Every mip and layer the frame touches, as one-mip, one-layer
    /// accesses, with the use the frame leaves it in.
    pub final_cells: Vec<(Access, Use)>,
}

/// Mips tracked for a `Mips::Full` chain whose size follows the frame:
/// enough for 16,384 texels.
const DYNAMIC_MIPS: u32 = 15;

/// The description of a resource.
pub fn texture(r: &Resource) -> &TextureDesc {
    match &r.kind {
        ResourceKind::Texture(d) | ResourceKind::Engine { desc: d, .. } => d,
    }
}

fn is_depth(r: &Resource) -> bool {
    texture(r).format.is_depth()
}

/// Whether `a` and `b`, accesses of textures `da` and `db`, are of mips of
/// one size in every frame. Sizes that follow the frame are only if they
/// are written the same, for the same mip: others can agree at one frame
/// size and differ at the next.
fn same_size((da, a): (&TextureDesc, Access), (db, b): (&TextureDesc, Access)) -> bool {
    let (a, b) = (a.mip.unwrap_or(0), b.mip.unwrap_or(0));
    if da.size.is_dynamic() || db.size.is_dynamic() {
        return da.size == db.size && a == b;
    }
    let extent = |d: &TextureDesc, mip: u32| {
        let shrink = |v: u32| v.checked_shr(mip).unwrap_or(0).max(1);
        d.size.resolve([1, 1], [1, 1]).map(shrink)
    };
    extent(da, a) == extent(db, b)
}

/// Whether copying mip `from` into mip `to` is exact: one mip into another
/// of the same format and, in every frame, the same size, texel for texel,
/// with no filtering. `None` if `graph` lacks either.
pub fn exact_copy(graph: &FrameGraph, from: Access, to: Access) -> Option<bool> {
    let get = |a: Access| graph.resources.get(a.resource.0 as usize).map(texture);
    let (a, b) = (get(from)?, get(to)?);
    Some(a.format == b.format && same_size((a, from), (b, to)))
}

/// The mips the compiler tracks for `d`, at least one.
pub fn mip_count(d: &TextureDesc) -> u32 {
    match d.mips {
        Mips::Count(n) => n.max(1),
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

/// The layers of `d`, at least one; cube maps have 6 per cube.
pub fn layer_count(d: &TextureDesc) -> u32 {
    d.layers.max(1)
}

/// One mip of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Cell {
    resource: ResourceId,
    mip: u32,
    layer: u32,
}

/// Where in a pass an access is declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    Read,
    Write(usize),
    CopyFrom,
    CopyTo,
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
    /// An attachment's contents when its pass begins.
    load: Option<LoadOp>,
}

struct Compiler<'a> {
    graph: &'a FrameGraph,
    diagnostics: Vec<Diagnostic>,
    /// Where each pass is declared, if a pack declares it.
    locate: &'a dyn Fn(usize) -> Option<Span>,
}

impl Compiler<'_> {
    fn resource(&self, id: ResourceId) -> &Resource {
        self.graph.resource(id)
    }

    fn cells(&self, access: Access) -> Vec<Cell> {
        let d = texture(self.resource(access.resource));
        let mip_range = access.mip.map_or(0..mip_count(d), |m| m..m + 1);
        let layer_range = access.layer.map_or(0..layer_count(d), |l| l..l + 1);
        mip_range
            .flat_map(|mip| {
                layer_range.clone().map(move |layer| Cell {
                    resource: access.resource,
                    mip,
                    layer,
                })
            })
            .collect()
    }

    /// Places the findings from `since` on at pass `index`.
    fn locate_since(&mut self, since: usize, index: usize) {
        let span = (self.locate)(index);
        for d in &mut self.diagnostics[since..] {
            d.span = d.span.take().or_else(|| span.clone().map(Box::new));
        }
    }

    fn error(&mut self, code: &'static str, message: String) -> &mut Diagnostic {
        self.diagnostics.push(Diagnostic::new(code, message));
        let last = self.diagnostics.len() - 1;
        &mut self.diagnostics[last]
    }

    /// Whether a pass before `index` touches any subresource of `access`.
    fn touched_before(&self, index: usize, access: Access) -> bool {
        let overlaps = |a: Option<u32>, b: Option<u32>| a.is_none() || b.is_none() || a == b;
        self.graph.passes[..index].iter().any(|p| {
            p.accesses().any(|a| {
                a.resource == access.resource
                    && overlaps(a.mip, access.mip)
                    && overlaps(a.layer, access.layer)
            })
        })
    }

    /// What attachment `target` of pass `index` holds when the pass begins.
    /// Without a declared load, the first write of a subresource that
    /// starts the frame undefined discards and every other write keeps; so
    /// does a target the pass reads through blending or a depth test.
    fn load(&self, index: usize, target: Access, load: Option<Load>, reads: bool) -> LoadOp {
        match load {
            Some(Load::Keep) => LoadOp::Keep,
            Some(Load::Clear(value)) => LoadOp::Clear(value),
            None if reads => LoadOp::Keep,
            None => {
                let undefined = self
                    .graph
                    .resources
                    .get(target.resource.0 as usize)
                    .is_some_and(|r| r.lifetime.starts_undefined());
                if undefined && !self.touched_before(index, target) {
                    LoadOp::Discard
                } else {
                    LoadOp::Keep
                }
            }
        }
    }

    /// The accesses of pass `index`. An attachment that keeps its contents
    /// reads them, so the pass before stores them.
    fn touches(&self, index: usize) -> Vec<Touch> {
        let pass = &self.graph.passes[index];
        let compute = matches!(pass.kind, PassKind::Compute { .. });
        let depth = |a: &Access| {
            self.graph
                .resources
                .get(a.resource.0 as usize)
                .is_some_and(is_depth)
        };
        let mut out = Vec::new();
        for a in &pass.reads {
            out.push(Touch {
                access: *a,
                usage: match (compute, depth(a)) {
                    (false, false) => Use::ShaderRead,
                    (false, true) => Use::DepthRead,
                    (true, false) => Use::ComputeRead,
                    (true, true) => Use::DepthComputeRead,
                },
                read: true,
                write: false,
                slot: Slot::Read,
                load: None,
            });
        }
        if let PassKind::Copy { from, to } = pass.kind {
            out.push(Touch {
                access: from,
                usage: if depth(&from) {
                    Use::DepthCopySrc
                } else {
                    Use::CopySrc
                },
                read: true,
                write: false,
                slot: Slot::CopyFrom,
                load: None,
            });
            // A copy covers its destination mip whole.
            out.push(Touch {
                access: to,
                usage: if depth(&to) {
                    Use::DepthCopyDst
                } else {
                    Use::CopyDst
                },
                read: false,
                write: true,
                slot: Slot::CopyTo,
                load: None,
            });
        }
        for (i, w) in pass.writes.iter().enumerate() {
            // As an attachment without a load: the first write of a texture
            // that starts undefined replaces the contents, later ones keep
            // what they don't write.
            let load = self.load(index, *w, None, false);
            out.push(Touch {
                access: *w,
                usage: Use::StorageWrite,
                read: load == LoadOp::Keep,
                write: true,
                slot: Slot::Write(i),
                load: None,
            });
        }
        for (i, c) in pass.color.iter().enumerate() {
            let load = self.load(index, c.target, c.load, c.blends);
            out.push(Touch {
                access: c.target,
                usage: Use::ColorAttachment,
                read: load == LoadOp::Keep,
                write: true,
                slot: Slot::Color(i),
                load: Some(load),
            });
        }
        if let Some(d) = &pass.depth {
            let load = self.load(index, d.target, d.load, d.test || !d.write);
            out.push(Touch {
                access: d.target,
                usage: if d.write {
                    Use::DepthAttachment
                } else {
                    Use::DepthTest
                },
                read: load == LoadOp::Keep,
                // A clear writes the depth whether or not the pass does.
                write: d.write || matches!(load, LoadOp::Clear(_)),
                slot: Slot::Depth,
                load: Some(load),
            });
        }
        out
    }

    /// E0107, E0212, E0214: each access names a resource that allows it.
    fn check_accesses(&mut self, index: usize, touches: &[Touch]) -> bool {
        let before = self.diagnostics.len();
        let pass = &self.graph.passes[index];
        let name = pass.name.clone();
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
            let d = texture(r).clone();
            if t.write && matches!(r.lifetime, Lifetime::Previous(_)) {
                self.error(
                    "E0212",
                    format!(
                        "pass `{name}` writes `{rname}`, the last frame's, which passes only read"
                    ),
                );
            }
            match t.slot {
                Slot::Write(_) if !d.format.storage() => {
                    self.error(
                        "E0212",
                        format!(
                            "pass `{name}` writes `{rname}` ({}) from a compute shader, which needs `rgba8unorm`, `rgba16float`, `r32float`, `rg32float` or `rgba32float`",
                            d.format.name()
                        ),
                    );
                }
                Slot::CopyFrom if matches!(self.copy_kind(&pass.kind), Some((_, _, false))) => {
                    if d.format.is_depth() {
                        self.error(
                            "E0212",
                            format!(
                                "pass `{name}` copies depth texture `{rname}` into another format or size; depth is copied only exactly"
                            ),
                        );
                    } else if d.format.unfilterable() {
                        self.error(
                            "E0212",
                            format!(
                                "pass `{name}` copies `{rname}` ({}) into another format or size, which not every device can filter; only exact copies of it are allowed",
                                d.format.name()
                            ),
                        );
                    }
                }
                // Once per copy: the source's error covers a depth source.
                Slot::CopyTo
                    if d.format.is_depth()
                        && matches!(self.copy_kind(&pass.kind), Some((from, _, false)) if !from.is_depth()) =>
                {
                    self.error(
                        "E0212",
                        format!(
                            "pass `{name}` copies into depth texture `{rname}` from another format or size; depth is copied only exactly"
                        ),
                    );
                }
                Slot::Color(_) if d.format.is_depth() => {
                    self.error(
                        "E0212",
                        format!("pass `{name}` uses depth texture `{rname}` as a color attachment"),
                    );
                }
                Slot::Depth if !d.format.is_depth() => {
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
            if t.slot != Slot::Read && (t.access.mip.is_none() || t.access.layer.is_none()) {
                self.error(
                    "E0212",
                    format!("pass `{name}` writes or copies `{rname}` without selecting one mip and layer"),
                );
            }
            if let Some(mip) = t.access.mip
                && mip >= mip_count(&d)
            {
                self.error(
                    "E0214",
                    format!(
                        "pass `{name}` selects mip {mip} of `{rname}`, which has {} mips",
                        mip_count(&d)
                    ),
                );
            }
            if let Some(layer) = t.access.layer
                && layer >= layer_count(&d)
            {
                self.error(
                    "E0214",
                    format!(
                        "pass `{name}` selects layer {layer} of `{rname}`, which has {} layers",
                        layer_count(&d)
                    ),
                );
            }
        }
        let color_clears = pass.color.iter().map(|c| (c.load, false));
        let depth_clear = pass.depth.iter().map(|d| (d.load, true));
        for (load, depth) in color_clears.chain(depth_clear) {
            if let Some(Load::Clear(value)) = load
                && matches!(value, ClearValue::Depth(_)) != depth
            {
                let what = if depth { "depth" } else { "color" };
                self.error(
                    "E0212",
                    format!(
                        "pass `{name}` clears its {what} attachment with a value of another kind"
                    ),
                );
            }
        }
        if let Some(d) = &pass.depth
            && !d.write
            && matches!(d.load, Some(Load::Clear(_)))
        {
            self.error(
                "E0212",
                format!("pass `{name}` clears a depth attachment it doesn't write"),
            )
            .help = Some("set `write`, or keep the depth".to_owned());
        }
        self.diagnostics.len() == before
    }

    /// A copy pass's source and destination formats, and whether it copies
    /// exactly ([`exact_copy`]); `None` for any other pass, or a copy naming
    /// a resource the graph lacks (E0107).
    fn copy_kind(&self, kind: &PassKind) -> Option<(Format, Format, bool)> {
        let PassKind::Copy { from, to } = kind else {
            return None;
        };
        let exact = exact_copy(self.graph, *from, *to)?;
        let format = |a: &Access| texture(self.resource(a.resource)).format;
        Some((format(from), format(to), exact))
    }

    /// E0211: a pass reads and writes overlapping subresources. E0217: a
    /// pass samples a depth it tests, which needs a layout that is both
    /// sampled and attached, which [`Use`] doesn't model.
    fn check_overlaps(&mut self, index: usize, touches: &[Touch]) {
        let name = self.graph.passes[index].name.clone();
        for (i, a) in touches.iter().enumerate() {
            for b in &touches[i + 1..] {
                let same = |x: Option<u32>, y: Option<u32>| x.is_none() || y.is_none() || x == y;
                if a.access.resource != b.access.resource
                    || !same(a.access.mip, b.access.mip)
                    || !same(a.access.layer, b.access.layer)
                {
                    continue;
                }
                let conflicting = (a.read && !a.write && b.write)
                    || (b.read && !b.write && a.write)
                    || (a.write && b.write);
                let rname = self.resource(a.access.resource).name.clone();
                if conflicting {
                    self.error(
                        "E0211",
                        format!("pass `{name}` reads and writes the same subresource of `{rname}`"),
                    )
                    .help = Some("write to another resource, or another mip or layer".to_owned());
                } else if [a.slot, b.slot].contains(&Slot::Depth) {
                    self.error(
                        "E0217",
                        format!(
                            "pass `{name}` samples `{rname}`, which it also tests as its depth"
                        ),
                    )
                    .help = Some("sample a copy of the depth, or don't test it".to_owned());
                }
            }
        }
    }

    /// E0215: the attachments of one pass have one size in every frame
    /// ([`same_size`]).
    fn check_sizes(&mut self, index: usize) {
        let graph = self.graph;
        let pass = &graph.passes[index];
        let mut targets = pass
            .color
            .iter()
            .map(|c| c.target)
            .chain(pass.depth.as_ref().map(|d| d.target))
            .map(|a| (graph.resource(a.resource), a));
        let Some((first, a)) = targets.next() else {
            return;
        };
        for (other, b) in targets {
            if !same_size((texture(first), a), (texture(other), b)) {
                self.error(
                    "E0215",
                    format!(
                        "attachments `{}` and `{}` of pass `{}` differ in size",
                        first.name, other.name, pass.name
                    ),
                )
                .help = Some(
                    "sizes that follow the frame match only if they are written the same, for the same mip"
                        .to_owned(),
                );
            }
        }
    }

    /// E0207: subresources that start the frame undefined are written before
    /// they are read.
    fn check_initialization(&mut self, touches: &[Vec<Touch>]) {
        let mut written: Vec<Cell> = Vec::new();
        let mut reported: Vec<(usize, ResourceId)> = Vec::new();
        for (index, ts) in touches.iter().enumerate() {
            for t in ts {
                let r = self.resource(t.access.resource);
                if !t.read || !r.lifetime.starts_undefined() {
                    continue;
                }
                if self.cells(t.access).iter().all(|c| written.contains(c))
                    || reported.contains(&(index, t.access.resource))
                {
                    continue;
                }
                reported.push((index, t.access.resource));
                let name = self.graph.passes[index].name.clone();
                let rname = r.name.clone();
                let later = touches[index + 1..]
                    .iter()
                    .position(|ts| {
                        ts.iter()
                            .any(|w| w.write && w.access.resource == t.access.resource)
                    })
                    .map(|i| self.graph.passes[i + index + 1].name.clone());
                let missing: Vec<String> = self
                    .cells(t.access)
                    .iter()
                    .filter(|c| c.mip == 0 && !written.contains(c))
                    .map(|c| c.layer.to_string())
                    .collect();
                let layers = layer_count(texture(r)) as usize;
                // Some layers of an array are written, others not.
                let part = if layers > 1 && !missing.is_empty() && missing.len() < layers {
                    format!(
                        "layer{} {} of `{rname}`",
                        if missing.len() == 1 { "" } else { "s" },
                        missing.join(", ")
                    )
                } else {
                    format!("`{rname}`")
                };
                let mut diagnostic = Diagnostic::new(
                    "E0207",
                    format!("pass `{name}` reads {part} before any pass writes it this frame"),
                )
                .note(match r.lifetime {
                    Lifetime::History { .. } => format!(
                        "`{rname}` is this frame's; `{rname}.previous` holds the last frame's"
                    ),
                    _ => format!("`{rname}` is transient"),
                });
                diagnostic = match later {
                    Some(writer) => diagnostic
                        .note(format!("pass `{writer}` writes `{rname}` but runs later"))
                        .help(format!("move pass `{writer}` above `{name}`")),
                    None => diagnostic.help(format!("write `{rname}` in an earlier pass")),
                };
                self.diagnostics.push(diagnostic.at((self.locate)(index)));
            }
            for t in ts.iter().filter(|t| t.write) {
                written.extend(self.cells(t.access));
            }
        }
    }
}

/// Merges per-cell transitions into whole-resource, per-mip or per-cell
/// barriers.
fn merge(compiler: &Compiler, transitions: Vec<(Cell, Use, Use)>) -> Vec<Barrier> {
    let mut groups: BTreeMap<(ResourceId, Use, Use), Vec<(u32, u32)>> = BTreeMap::new();
    for (cell, from, to) in transitions {
        groups
            .entry((cell.resource, from, to))
            .or_default()
            .push((cell.mip, cell.layer));
    }
    let mut out = Vec::new();
    for ((resource, from, to), mut cells) in groups {
        cells.sort();
        let whole = Access::whole(resource);
        if cells.len() == compiler.cells(whole).len() {
            out.push(Barrier {
                subresource: whole,
                from,
                to,
            });
            continue;
        }
        let layers = layer_count(texture(compiler.resource(resource)));
        let mut mips: Vec<u32> = cells.iter().map(|(m, _)| *m).collect();
        mips.dedup();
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
                        ..whole
                    },
                    from,
                    to,
                });
            } else {
                out.extend(in_mip.into_iter().map(|layer| Barrier {
                    subresource: Access {
                        mip: Some(mip),
                        layer: Some(layer),
                        ..whole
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
    compile_located(graph, &|_| None)
}

/// [`compile`] for a graph a pack declares: findings about pass `i` point
/// at `locate(i)`.
pub fn compile_located(
    graph: &FrameGraph,
    locate: &dyn Fn(usize) -> Option<Span>,
) -> Result<CompiledGraph, Vec<Diagnostic>> {
    let mut c = Compiler {
        graph,
        diagnostics: Vec::new(),
        locate,
    };
    for r in &graph.resources {
        if let ResourceKind::Texture(d) = &r.kind
            && d.format == Format::Swapchain
        {
            c.error(
                "E0212",
                format!(
                    "texture `{}` has format `swapchain`, which only engine images have",
                    r.name
                ),
            );
        }
        if let Lifetime::Previous(of) = r.lifetime
            && !graph
                .resources
                .get(of.0 as usize)
                .is_some_and(|h| matches!(h.lifetime, Lifetime::History { .. }) && h.kind == r.kind)
        {
            c.error(
                "E0107",
                format!(
                    "`{}` is the last frame of a resource that keeps none like it",
                    r.name
                ),
            );
        }
    }
    let touches: Vec<Vec<Touch>> = (0..graph.passes.len()).map(|i| c.touches(i)).collect();
    let mut valid = c.diagnostics.is_empty();
    for (index, ts) in touches.iter().enumerate() {
        let before = c.diagnostics.len();
        valid &= c.check_accesses(index, ts);
        c.locate_since(before, index);
    }
    if valid {
        for (index, ts) in touches.iter().enumerate() {
            let before = c.diagnostics.len();
            c.check_overlaps(index, ts);
            c.check_sizes(index);
            c.locate_since(before, index);
        }
        c.check_initialization(&touches);
    }
    if !c.diagnostics.is_empty() {
        diagnostic::sort(&mut c.diagnostics);
        return Err(c.diagnostics);
    }

    let mut state: BTreeMap<Cell, Use> = BTreeMap::new();
    let mut passes = Vec::new();
    for (index, pass) in graph.passes.iter().enumerate() {
        let ts = &touches[index];
        // Whether a later pass reads `cell` before one writes all of it
        // again.
        let read_later = |cell: &Cell| {
            for later in &touches[index + 1..] {
                let mut overwritten = false;
                for t in later.iter().filter(|t| c.cells(t.access).contains(cell)) {
                    if t.read {
                        return true;
                    }
                    overwritten |= t.write;
                }
                if overwritten {
                    return false;
                }
            }
            false
        };
        let mut transitions = Vec::new();
        for t in ts {
            for cell in c.cells(t.access) {
                let from = state.get(&cell).copied().unwrap_or(Use::Undefined);
                if from != t.usage || from.writes() || t.usage.writes() {
                    transitions.push((cell, from, t.usage));
                }
                state.insert(cell, t.usage);
            }
        }
        let ops = |slot: Slot| -> Option<AttachmentOps> {
            let t = ts.iter().find(|t| t.slot == slot)?;
            let transient = c.resource(t.access.resource).lifetime == Lifetime::Transient;
            let store = if !transient || c.cells(t.access).iter().any(&read_later) {
                StoreOp::Store
            } else {
                StoreOp::Discard
            };
            Some(AttachmentOps {
                target: t.access,
                load: t.load.unwrap_or(LoadOp::Keep),
                store,
            })
        };
        passes.push(CompiledPass {
            pass: index,
            name: pass.name.clone(),
            barriers: merge(&c, transitions),
            color: (0..pass.color.len())
                .filter_map(|i| ops(Slot::Color(i)))
                .collect(),
            depth: ops(Slot::Depth),
        });
    }
    let mut final_uses = vec![Use::Undefined; graph.resources.len()];
    let mut final_cells = Vec::new();
    for (cell, usage) in state {
        if cell.mip == 0 && cell.layer == 0 {
            final_uses[cell.resource.0 as usize] = usage;
        }
        let access = Access {
            resource: cell.resource,
            mip: Some(cell.mip),
            layer: Some(cell.layer),
        };
        final_cells.push((access, usage));
    }
    Ok(CompiledGraph {
        passes,
        final_uses,
        final_cells,
    })
}
