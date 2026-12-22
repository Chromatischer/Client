//! The textures a pack's graph owns, sized from the frame. Every shape of
//! frame the pack draws joins the same graph, so they share one set, found
//! by place among the graph's own textures: a buffer that keeps its
//! contents has them whatever passes the last frame had.
//!
//! A history resource and its last frame are two textures of the same kind
//! that change places after every frame that records: what one frame wrote
//! as the resource, the next finds as its last frame. Every texture whose
//! contents outlive the frame is cleared once it is made, so nothing reads
//! what an evicted or resized one held.
//!
//! A texture outlives the frame even where its contents don't, so the first
//! barrier of each mip and layer in a frame leaves the use the last frame
//! left it in: that orders this frame's writes after the last frame's reads.
//! Only a texture just made starts from `Undefined`.

use pomme_shader::graph::{Use, exact_copy};
use pomme_shader::ir::{
    Access, ClearValue, Dimension, Format, FrameGraph, Lifetime, Mips, PassKind, ResourceId,
    ResourceKind, TextureDesc,
};

use super::plan::Plan;
use super::texture_use;
use crate::renderer::rhi::backend::{DeviceSpace, MemoryBudget};
use crate::renderer::rhi::{self, backend};

/// One texture.
struct Owned {
    texture: backend::Texture,
    format: backend::Format,
    size: [u32; 2],
    /// What it is cleared to once made, if it keeps its contents between
    /// frames.
    clear: Option<ClearValue>,
    /// Its layers if it is a 2D array, which may have one.
    array: Option<u32>,
    /// The use the last frame left each mip in, layer by layer.
    uses: Vec<Use>,
}

impl Owned {
    fn layers(&self) -> u32 {
        self.array.unwrap_or(1)
    }

    fn mips(&self) -> u32 {
        self.uses.len() as u32 / self.layers()
    }

    /// Where the use of `layer` of `mip` is among [`Self::uses`].
    fn slot(&self, mip: u32, layer: u32) -> Option<usize> {
        (mip < self.mips() && layer < self.layers()).then(|| (mip * self.layers() + layer) as usize)
    }
}

/// A view of a graph-owned texture.
#[derive(Clone, Copy)]
pub struct View {
    /// Every mip and layer, or the one asked for.
    pub texture: backend::TextureHandle,
    pub format: backend::Format,
    /// The size of its first mip.
    pub size: [u32; 2],
    pub mips: u32,
    pub layers: u32,
}

#[derive(Default)]
pub struct Textures {
    owned: Vec<Owned>,
    /// The places of each history resource and of its last frame, and of
    /// each pair of textures the graph exchanges.
    history: Vec<(usize, usize)>,
    /// Which of the two turns history resources take the next frame is.
    turn: usize,
    /// The render and output sizes they were made for.
    made_for: Option<([u32; 2], [u32; 2])>,
    /// How many times they were made. A view made again can have a destroyed
    /// one's handle, so what names a view is good for one generation only.
    generation: u64,
    /// How many times what they keep between frames was lost.
    epoch: u64,
    /// Whether they are refused, unmade, if the free GPU memory doesn't fit
    /// them.
    within_budget: bool,
}

impl Textures {
    /// Textures refused if the free GPU memory doesn't fit them. The
    /// default's are tried, and refused only if the driver can't make them.
    pub fn within_budget() -> Self {
        Self {
            within_budget: true,
            ..Self::default()
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// What tells one stretch of frames that find what the last one kept from
    /// the next, if the textures are made for render size `screen` and
    /// output size `output`.
    pub fn epoch(&self, screen: [u32; 2], output: [u32; 2]) -> Option<u64> {
        (self.made_for == Some((screen, output))).then_some(self.epoch)
    }

    /// [`Self::epoch`] once they are made.
    pub fn epoch_now(&self) -> Option<u64> {
        self.made_for.map(|_| self.epoch)
    }

    /// Which of its two textures each history resource is this frame, 0 or
    /// 1: what names a view is good for one turn only.
    pub fn turn(&self) -> usize {
        self.turn
    }

    /// The whole of texture `index`.
    pub fn view(&self, index: usize) -> Option<View> {
        let o = self.owned.get(index)?;
        Some(View {
            texture: o.texture.handle(),
            format: o.format,
            size: o.size,
            mips: o.mips(),
            layers: o.layers(),
        })
    }

    /// What an access to `mip` and `layer` of texture `index` binds: the
    /// whole of it where it names neither, one mip, or one layer of an
    /// array, which has one mip.
    pub fn part(&self, index: usize, mip: Option<u32>, layer: Option<u32>) -> Option<View> {
        let o = self.owned.get(index)?;
        o.slot(mip.unwrap_or(0), layer.unwrap_or(0))?;
        let whole = self.view(index)?;
        Some(match (o.array, mip, layer) {
            (Some(_), _, Some(layer)) => View {
                texture: o.texture.layer_handle(layer),
                layers: 1,
                ..whole
            },
            (None, Some(mip), _) => View {
                texture: o.texture.mip_handle(mip),
                size: mip_size(o.size, mip),
                mips: 1,
                ..whole
            },
            (Some(_), _, None) | (None, None, _) => whole,
        })
    }

    /// The use `layer` of `mip` of texture `index` is in when the frame
    /// starts.
    pub fn entry(&self, index: usize, mip: u32, layer: u32) -> Use {
        self.owned
            .get(index)
            .and_then(|o| Some(o.uses[o.slot(mip, layer)?]))
            .unwrap_or(Use::Undefined)
    }

    /// Makes the textures `graph` owns for render size `screen` and output
    /// size `output`, unless they are.
    pub fn prepare(
        &mut self,
        device: &backend::Device,
        graph: &FrameGraph,
        screen: [u32; 2],
        output: [u32; 2],
    ) -> Result<(), String> {
        if self.made_for == Some((screen, output)) {
            return Ok(());
        }
        if !self.owned.is_empty() {
            // Earlier frames may still use the old ones.
            device.wait_idle();
        }
        self.clear(device);
        self.check_budget(graph, screen, output, free_memory(device))?;
        for (index, resource) in graph.resources.iter().enumerate() {
            let ResourceKind::Texture(desc) = &resource.kind else {
                continue;
            };
            let (size, mips) = sized(device, &resource.name, desc, screen, output)?;
            supported(device, graph, index)?;
            let usage = usages(graph, ResourceId(index as u32));
            let format = texture_format(desc.format);
            let array = layers(desc);
            let texture = backend::Texture::try_new(
                device,
                &rhi::TextureDesc {
                    mip_levels: mips,
                    layers: array.unwrap_or(1),
                    dimension: match array {
                        Some(_) => rhi::TextureViewDimension::D2Array,
                        None => rhi::TextureViewDimension::D2,
                    },
                    ..rhi::TextureDesc::new(&resource.name, size[0], size[1], format, usage)
                },
            )?;
            self.owned.push(Owned {
                texture,
                format: backend::texture_format(format),
                size,
                clear: kept(graph, ResourceId(index as u32)),
                array,
                uses: vec![Use::Undefined; (mips * array.unwrap_or(1)) as usize],
            });
        }
        self.history = history(graph);
        self.made_for = Some((screen, output));
        Ok(())
    }

    /// Whether `graph`'s textures may be made with `memory` free. Checked
    /// ahead, since a texture past the budget may be made all the same and
    /// slow every frame down, or lose the device.
    pub(super) fn check_budget(
        &self,
        graph: &FrameGraph,
        screen: [u32; 2],
        output: [u32; 2],
        memory: Option<(MemoryBudget, DeviceSpace)>,
    ) -> Result<(), String> {
        if !self.within_budget {
            return Ok(());
        }
        let textures = texture_bytes(graph, screen, output);
        has_memory(textures, memory).map_err(|e| format!("its textures need {e}"))
    }

    /// Whether a frame of render size `screen` and output size `output` has
    /// `graph`'s textures to make, or `more` bytes, and the free GPU memory
    /// doesn't fit them.
    pub fn short_of_memory(
        &self,
        device: &backend::Device,
        graph: &FrameGraph,
        screen: [u32; 2],
        output: [u32; 2],
        more: Option<u64>,
    ) -> bool {
        let mut needed = Vec::from_iter(more);
        if self.made_for != Some((screen, output)) {
            needed.extend(texture_bytes(graph, screen, output));
        }
        !needed.is_empty() && has_memory(needed, free_memory(device)).is_err()
    }

    /// Whether no texture is made.
    pub fn is_empty(&self) -> bool {
        self.owned.is_empty()
    }

    /// Clears the textures just made whose contents the first frame may read
    /// as the last one's, as Iris clears every buffer it makes.
    pub fn clear_kept(&mut self, encoder: &backend::CommandEncoder) {
        for o in &mut self.owned {
            let Some(clear) = o.clear else {
                continue;
            };
            if o.uses.iter().any(|u| *u != Use::Undefined) {
                continue;
            }
            let range = rhi::TextureRange {
                mips: o.mips(),
                layers: o.layers(),
                ..rhi::TextureRange::BASE
            };
            let texture = o.texture.handle();
            let cleared = match clear {
                ClearValue::Depth(_) => Use::DepthCopyDst,
                ClearValue::Color(_) | ClearValue::EngineFog => Use::CopyDst,
            };
            encoder.transition_textures(&[backend::TextureTransition {
                range,
                ..backend::TextureTransition::color(
                    texture,
                    rhi::TextureUse::Undefined,
                    texture_use(cleared),
                )
            }]);
            match clear {
                ClearValue::Color(color) => encoder.clear_texture(texture, range, color),
                ClearValue::Depth(depth) => encoder.clear_depth_range(texture, range, depth),
                // No texture of a pack's is declared to clear to it.
                ClearValue::EngineFog => encoder.clear_texture(texture, range, [0.0; 4]),
            }
            o.uses.fill(cleared);
        }
    }

    /// The frame `plan` was made for recorded: the next one starts where it
    /// left the textures, and what this one wrote of a history resource is
    /// its last frame. `index` gives a resource's place among them.
    pub fn recorded(&mut self, plan: &Plan, index: &dyn Fn(ResourceId) -> Option<usize>) {
        for &(part, usage) in &plan.owned_final {
            let Some(owned) = index(part.resource).and_then(|i| self.owned.get_mut(i)) else {
                continue;
            };
            if let Some(slot) = owned.slot(part.mip.unwrap_or(0), part.layer.unwrap_or(0)) {
                owned.uses[slot] = usage;
            }
        }
        for &(current, last) in &self.history {
            self.owned.swap(current, last);
        }
        if !self.history.is_empty() {
            self.turn = 1 - self.turn;
        }
    }

    /// Forgets what the textures keep between frames: the next frame clears
    /// them as if just made. The GPU must be done with them.
    pub fn reset(&mut self) {
        for o in self.owned.iter_mut().filter(|o| o.clear.is_some()) {
            o.uses.fill(Use::Undefined);
        }
        self.epoch += 1;
    }

    /// Frees the textures, which the GPU must be done with, to be made again
    /// by the next frame.
    pub fn clear(&mut self, device: &backend::Device) {
        for owned in self.owned.drain(..) {
            owned.texture.destroy(device);
        }
        self.made_for = None;
        self.generation += 1;
        self.epoch += 1;
    }
}

pub fn texture_format(format: Format) -> rhi::TextureFormat {
    use rhi::TextureFormat as T;
    match format {
        Format::R8Unorm => T::R8Unorm,
        Format::Rg8Unorm => T::Rg8Unorm,
        Format::Rgba8Unorm => T::Rgba8Unorm,
        Format::Rgba16Unorm => T::Rgba16Unorm,
        Format::Rgb10a2Unorm => T::Rgb10a2Unorm,
        Format::R16Float => T::R16Float,
        Format::Rg16Float => T::Rg16Float,
        Format::Rgba16Float => T::Rgba16Float,
        Format::R32Float => T::R32Float,
        Format::Rg32Float => T::Rg32Float,
        Format::Rgba32Float => T::Rgba32Float,
        Format::Rg11b10Float => T::Rg11b10Float,
        Format::Depth32Float => T::Depth32Float,
        // The compiler refuses graph-owned textures in the swapchain's
        // format; engine images never come here.
        Format::Swapchain => T::Rgba8Unorm,
    }
}

/// What [`Textures::clear_kept`] clears texture `id` to once it is made, if
/// it keeps its contents between frames. Iris clears no depth one.
fn kept(graph: &FrameGraph, id: ResourceId) -> Option<ClearValue> {
    let resource = graph.resource(id);
    let depth = matches!(&resource.kind, ResourceKind::Texture(d) if d.format.is_depth());
    match resource.lifetime {
        Lifetime::Transient => None,
        Lifetime::External => (!depth).then_some(ClearValue::Color([0.0; 4])),
        Lifetime::History { clear } | Lifetime::Persistent { clear } => Some(clear),
        Lifetime::Previous(of) => match graph.resource(of).lifetime {
            Lifetime::History { clear } => Some(clear),
            // The compiler refuses the last frame of anything else.
            _ => None,
        },
    }
}

/// The places of `graph`'s history resources among its own textures, each
/// with its last frame's, and of the pairs it exchanges.
fn history(graph: &FrameGraph) -> Vec<(usize, usize)> {
    let places = super::owned_places(graph);
    let exchanged = (graph.exchanges.iter())
        .filter_map(|[a, b]| Some((places[a.0 as usize]?, places[b.0 as usize]?)));
    (graph.resources.iter().zip(&places))
        .filter_map(|(resource, last)| match resource.lifetime {
            Lifetime::Previous(of) => Some((places[of.0 as usize]?, (*last)?)),
            _ => None,
        })
        .chain(exchanged)
        .collect()
}

/// The resources texture `id` is in turn: itself, and as a history
/// resource, its last frame or one of an exchanged pair the other one.
fn roles(graph: &FrameGraph, id: ResourceId) -> impl Iterator<Item = ResourceId> {
    let other = match graph.resource(id).lifetime {
        Lifetime::Previous(of) => Some(of),
        _ => (0..graph.resources.len() as u32)
            .map(ResourceId)
            .find(|p| graph.resource(*p).lifetime == Lifetime::Previous(id))
            .or_else(|| {
                (graph.exchanges.iter()).find_map(|&[a, b]| match id {
                    _ if id == a => Some(b),
                    _ if id == b => Some(a),
                    _ => None,
                })
            }),
    };
    std::iter::once(id).chain(other)
}

/// The layers of a `desc` texture if it is a 2D array.
fn layers(desc: &TextureDesc) -> Option<u32> {
    (desc.dimension == Dimension::D2Array).then_some(desc.layers.max(1))
}

/// What texture `id` is used for: by `graph`'s passes in each of its roles,
/// and by the clear of one that keeps its contents. An array is always one
/// to draw into, which gives it a view per layer: a pass may sample a layer
/// of a kept one that none draws into.
fn usages(graph: &FrameGraph, id: ResourceId) -> rhi::TextureUsages {
    let mut usage = rhi::TextureUsages::TEXTURE_BINDING;
    if kept(graph, id).is_some() {
        usage = usage | rhi::TextureUsages::COPY_DST;
    }
    if matches!(&graph.resource(id).kind, ResourceKind::Texture(d) if layers(d).is_some()) {
        usage = usage | rhi::TextureUsages::RENDER_ATTACHMENT;
    }
    roles(graph, id).fold(usage, |usage, id| usage | pass_usages(graph, id))
}

/// What `graph`'s passes use resource `id` for.
fn pass_usages(graph: &FrameGraph, id: ResourceId) -> rhi::TextureUsages {
    let mut usage = rhi::TextureUsages::TEXTURE_BINDING;
    for pass in &graph.passes {
        let attached = pass
            .color
            .iter()
            .map(|c| c.target)
            .chain(pass.depth.as_ref().map(|d| d.target));
        if attached.into_iter().any(|a| a.resource == id) {
            usage = usage | rhi::TextureUsages::RENDER_ATTACHMENT;
        }
        if pass.writes.iter().any(|a| a.resource == id) {
            usage = usage | rhi::TextureUsages::STORAGE_BINDING;
        }
        if let PassKind::Copy { from, to } = pass.kind {
            if from.resource == id {
                usage = usage | rhi::TextureUsages::COPY_SRC;
            }
            if to.resource == id {
                usage = usage | rhi::TextureUsages::COPY_DST;
            }
        }
    }
    usage
}

/// Whether `graph` blits out of texture `id`, and into it, in any of its
/// roles: its copies that aren't exact.
fn blits(graph: &FrameGraph, id: ResourceId) -> (bool, bool) {
    graph
        .passes
        .iter()
        .filter_map(|p| match p.kind {
            PassKind::Copy { from, to } if exact_copy(graph, from, to) != Some(true) => {
                let is = |a: Access| roles(graph, id).any(|id| id == a.resource);
                Some((is(from), is(to)))
            }
            _ => None,
        })
        .fold((false, false), |(from, to), (f, t)| (from || f, to || t))
}

/// The mips a `size` texture has with `mips`: a full chain down to 1 × 1.
pub(super) fn mip_count(mips: Mips, size: [u32; 2]) -> u32 {
    let chain = 32 - size[0].max(size[1]).max(1).leading_zeros();
    match mips {
        Mips::Count(n) => n.max(1),
        Mips::Full => chain,
    }
}

/// The size of mip `mip` of a `size` texture.
pub fn mip_size(size: [u32; 2], mip: u32) -> [u32; 2] {
    size.map(|v| (v >> mip.min(31)).max(1))
}

/// The bytes of each texture `graph` owns at render size `screen` and output
/// size `output`, every mip and layer counted, without what the driver pads
/// them by.
fn texture_bytes(graph: &FrameGraph, screen: [u32; 2], output: [u32; 2]) -> Vec<u64> {
    let texture = |desc: &TextureDesc| {
        let size = desc.size.resolve(screen, output);
        let texels = (0..mip_count(desc.mips, size))
            .map(|mip| {
                let [w, h] = mip_size(size, mip);
                u64::from(w) * u64::from(h)
            })
            .fold(0, u64::saturating_add);
        texels
            .saturating_mul(u64::from(layers(desc).unwrap_or(1)))
            .saturating_mul(texel_bytes(desc.format))
    };
    graph
        .resources
        .iter()
        .filter_map(|r| match &r.kind {
            ResourceKind::Texture(desc) => Some(texture(desc)),
            ResourceKind::Engine { .. } => None,
        })
        .collect()
}

/// The new device memory `textures` of these sizes take where the allocator
/// has `space`. Largest first, each goes in the smallest free range that
/// holds it whole; one that fits none, or is too large to share a memory
/// block, takes new memory.
fn new_memory(mut textures: Vec<u64>, mut space: DeviceSpace) -> u64 {
    textures.sort_unstable_by_key(|bytes| std::cmp::Reverse(*bytes));
    let mut new = 0u64;
    for bytes in textures {
        let ranges = space.free.iter_mut().filter(|free| **free >= bytes);
        match ranges.min() {
            Some(free) if bytes <= space.largest => *free -= bytes,
            _ => new = new.saturating_add(bytes),
        }
    }
    new
}

/// The GPU memory budget now, and what the allocator holds of it unused;
/// `None` where the driver reports no budget.
fn free_memory(device: &backend::Device) -> Option<(MemoryBudget, DeviceSpace)> {
    let budget = device.memory_budget(rhi::MemoryLocation::Device)?;
    Some((budget, device.texture_space()))
}

/// Whether one more texture of `bytes` fits the free GPU memory; if not, how
/// much more it takes and what is free, as "8 MB more GPU memory, and ...".
pub fn check_memory(device: &backend::Device, bytes: u64) -> Result<(), String> {
    has_memory(vec![bytes], free_memory(device))
}

/// Whether `textures` of these bytes fit in `memory`; always where the
/// driver reports no budget. The error is [`check_memory`]'s.
fn has_memory(
    textures: Vec<u64>,
    memory: Option<(MemoryBudget, DeviceSpace)>,
) -> Result<(), String> {
    let Some((budget, space)) = memory else {
        return Ok(());
    };
    let bytes = new_memory(textures, space);
    fits_budget(bytes, budget.budget, budget.usage)
}

fn texel_bytes(format: Format) -> u64 {
    match format {
        Format::R8Unorm => 1,
        Format::Rg8Unorm | Format::R16Float => 2,
        Format::Rgba8Unorm
        | Format::Rgb10a2Unorm
        | Format::Rg16Float
        | Format::R32Float
        | Format::Rg11b10Float
        | Format::Depth32Float
        | Format::Swapchain => 4,
        Format::Rgba16Unorm | Format::Rgba16Float | Format::Rg32Float => 8,
        Format::Rgba32Float => 16,
    }
}

/// GPU memory a graph's textures leave free, for what the driver pads them
/// by and the rest of the game goes on to make: this much, or a 32nd of a
/// small GPU's budget.
const HEADROOM: u64 = 256 << 20;

/// Whether `bytes` of new device memory fit a GPU memory `budget` of which
/// `used` is in use.
fn fits_budget(bytes: u64, budget: u64, used: u64) -> Result<(), String> {
    let free = budget
        .saturating_sub(used)
        .saturating_sub(HEADROOM.min(budget / 32));
    if bytes <= free {
        return Ok(());
    }
    let mb = |bytes: u64| bytes.div_ceil(1 << 20);
    Err(format!(
        "{} MB more GPU memory, and {} MB are free",
        mb(bytes),
        free >> 20
    ))
}

/// The size and mips texture `name` has at render size `screen` and output
/// size `output`, or why the device can't make it.
fn sized(
    device: &backend::Device,
    name: &str,
    desc: &TextureDesc,
    screen: [u32; 2],
    output: [u32; 2],
) -> Result<([u32; 2], u32), String> {
    let size = desc.size.resolve(screen, output);
    let mips = mip_count(desc.mips, size);
    let chain = mip_count(Mips::Full, size);
    if mips > chain {
        return Err(format!(
            "texture `{name}` has {mips} mips, but at {}×{} it can have {chain}",
            size[0], size[1]
        ));
    }
    let most = device.max_texture_size_for(texture_format(desc.format));
    if size.into_iter().any(|v| v > most) {
        return Err(format!(
            "texture `{name}` is {}×{} at this frame size; this GPU makes at most {most}×{most}",
            size[0], size[1]
        ));
    }
    Ok((size, mips))
}

/// Whether the device can use graph-owned texture `index` as `graph`
/// does; an error names it otherwise.
fn supported(device: &backend::Device, graph: &FrameGraph, index: usize) -> Result<(), String> {
    let resource = &graph.resources[index];
    let ResourceKind::Texture(desc) = &resource.kind else {
        return Ok(());
    };
    let id = ResourceId(index as u32);
    let format = texture_format(desc.format);
    let (from, to) = blits(graph, id);
    if device.supports(format, usages(graph, id)) && device.blits(format, from, to) {
        Ok(())
    } else {
        Err(format!(
            "this GPU can't use `{}` ({}) as the pack does",
            resource.name,
            desc.format.name()
        ))
    }
}

/// Whether the device can use every texture `graph` owns as it does, so
/// render passes and pipelines for them can be made, and make those of a
/// fixed size.
pub fn check(device: &backend::Device, graph: &FrameGraph) -> Result<(), String> {
    for (index, resource) in graph.resources.iter().enumerate() {
        supported(device, graph, index)?;
        if let ResourceKind::Texture(desc) = &resource.kind
            && !desc.size.is_dynamic()
        {
            sized(device, &resource.name, desc, [1, 1], [1, 1])?;
        }
    }
    Ok(())
}

/// Whether every texture `graph` sizes by the frame can be made at render
/// size `screen` and output size `output`: a tiny window can leave too few
/// texels for a texture's mips. [`check`] refused a pack with a fixed-size
/// one that can't be, which no frame size changes.
pub fn fits(
    device: &backend::Device,
    graph: &FrameGraph,
    screen: [u32; 2],
    output: [u32; 2],
) -> bool {
    graph.resources.iter().all(|r| match &r.kind {
        ResourceKind::Texture(desc) if desc.size.is_dynamic() => {
            sized(device, &r.name, desc, screen, output).is_ok()
        }
        ResourceKind::Texture(_) | ResourceKind::Engine { .. } => true,
    })
}

#[cfg(test)]
mod tests {
    use pomme_shader::graph::{compile, layer_count, texture};
    use pomme_shader::ir::{ColorTarget, DepthTarget, Load, Pass, Resource, Size};

    use super::super::plan::{EngineMode, plan};
    use super::*;

    #[test]
    fn mips_shrink_to_one_texel() {
        assert_eq!(mip_count(Mips::Full, [1920, 1080]), 11);
        assert_eq!(mip_count(Mips::Count(3), [1920, 1080]), 3);
        assert_eq!(mip_size([1920, 1080], 10), [1, 1]);
        assert_eq!(mip_size([1920, 1080], 1), [960, 540]);
    }

    /// Depth and kept 32-bit float buffers copy exactly, so they need no
    /// format the device can blit or filter.
    #[test]
    fn only_scaled_copies_blit() {
        let texture = |format, mips| Resource {
            name: "t".to_owned(),
            kind: ResourceKind::Texture(TextureDesc {
                mips: Mips::Count(mips),
                ..TextureDesc::screen(format)
            }),
            lifetime: Lifetime::External,
        };
        let copy = |from, to, mip| Pass {
            kind: PassKind::Copy {
                from: Access::base(ResourceId(from)),
                to: Access {
                    mip: Some(mip),
                    ..Access::base(ResourceId(to))
                },
            },
            ..Pass::engine("copy")
        };
        let graph = FrameGraph {
            resources: vec![
                texture(Format::Depth32Float, 1),
                texture(Format::Depth32Float, 1),
                texture(Format::Rgba16Float, 1),
                texture(Format::Rgba16Float, 2),
            ],
            passes: vec![copy(0, 1, 0), copy(2, 3, 1)],
            ..FrameGraph::default()
        };
        let all: Vec<_> = (0..4).map(|i| blits(&graph, ResourceId(i))).collect();
        assert_eq!(
            all,
            [(false, false), (false, false), (true, false), (false, true)]
        );
        assert!(usages(&graph, ResourceId(1)).contains(rhi::TextureUsages::COPY_DST));
    }

    const ZERO: ClearValue = ClearValue::Color([0.0; 4]);

    fn resource(name: &str, format: Format, lifetime: Lifetime) -> Resource {
        Resource {
            name: name.to_owned(),
            kind: ResourceKind::Texture(TextureDesc::screen(format)),
            lifetime,
        }
    }

    /// A pass drawing into the history texture over its last frame and the
    /// persistent texture, after `first` engine images.
    fn accumulating(first: u32) -> FrameGraph {
        let id = |i| ResourceId(first + i);
        let draw = |name: &str, reads: &[u32], target| Pass {
            reads: reads.iter().map(|r| Access::whole(id(*r))).collect(),
            color: vec![ColorTarget {
                target: Access::base(id(target)),
                load: None,
                blends: false,
            }],
            ..Pass::engine(name)
        };
        let mut resources: Vec<_> = (0..first)
            .map(|i| Resource {
                name: format!("engine:{i}"),
                kind: ResourceKind::Engine {
                    name: i.to_string(),
                    desc: TextureDesc::screen(Format::Rgba8Unorm),
                },
                lifetime: Lifetime::External,
            })
            .collect();
        let color = Format::Rgba16Float;
        resources.extend([
            resource("light", color, Lifetime::History { clear: ZERO }),
            resource("light.previous", color, Lifetime::Previous(id(0))),
            resource("exposure", color, Lifetime::Persistent { clear: ZERO }),
        ]);
        FrameGraph {
            resources,
            passes: vec![
                draw("accumulate", &[1, 2], 0),
                draw("adapt", &[0], 2),
                // One more read, so the frame doesn't end in the first's use.
                draw("again", &[0], 2),
            ],
            ..FrameGraph::default()
        }
    }

    /// The set as [`Textures::prepare`] and [`Textures::clear_kept`] leave
    /// it for `graph`, without a GPU.
    fn made(graph: &FrameGraph) -> Textures {
        let owned = (0..graph.resources.len() as u32)
            .map(ResourceId)
            .filter(|id| matches!(graph.resource(*id).kind, ResourceKind::Texture(_)))
            .map(|id| Owned {
                texture: backend::Texture::default(),
                format: backend::Format::default(),
                size: [1, 1],
                clear: kept(graph, id),
                array: layers(texture(graph.resource(id))),
                uses: vec![Use::CopyDst; layer_count(texture(graph.resource(id))) as usize],
            });
        Textures {
            owned: owned.collect(),
            history: history(graph),
            ..Textures::default()
        }
    }

    /// Records a frame of `graph` over `textures`.
    fn record(textures: &mut Textures, graph: &FrameGraph) {
        let compiled = compile(graph).expect("the graph compiles");
        let plan = plan(graph, &compiled, &|_| Some(EngineMode::Render)).expect("it plans");
        let places = super::super::owned_places(graph);
        textures.recorded(&plan, &|id| places[id.0 as usize]);
    }

    /// Each frame reads the texture the frame before wrote, in the use that
    /// frame left it in, also when another shape's executor recorded it,
    /// whose graph numbers its resources differently.
    #[test]
    fn history_changes_places_across_executors() {
        let graphs = [accumulating(0), accumulating(2)];
        let mut textures = made(&graphs[0]);
        assert_eq!(textures.history, [(0, 1)]);
        assert!(textures.owned.iter().all(|o| o.clear == Some(ZERO)));
        let entries = |textures: &Textures| [0, 1, 2].map(|place| textures.entry(place, 0, 0));
        record(&mut textures, &graphs[0]);
        assert_eq!(textures.turn(), 1);
        // The next frame writes the texture this one read, and reads the one
        // it wrote and then sampled.
        assert_eq!(
            entries(&textures),
            [Use::ShaderRead, Use::ShaderRead, Use::ColorAttachment]
        );
        textures.owned[0].uses = vec![Use::CopyDst];
        record(&mut textures, &graphs[1]);
        assert_eq!(textures.turn(), 0);
        assert_eq!(
            entries(&textures),
            [Use::ShaderRead, Use::ShaderRead, Use::ColorAttachment]
        );
    }

    #[test]
    fn a_reset_clears_every_kept_texture_again() {
        let mut graph = accumulating(0);
        graph.resources.push(resource(
            "scratch",
            Format::Rgba16Float,
            Lifetime::Transient,
        ));
        let mut textures = made(&graph);
        textures.reset();
        let entries = [0, 1, 2, 3].map(|place| textures.entry(place, 0, 0));
        // The first three wait for a clear; the last has nothing to forget.
        let [undefined, copied] = [Use::Undefined, Use::CopyDst];
        assert_eq!(entries, [undefined, undefined, undefined, copied]);
    }

    /// Without a history texture the turn stays, so bind groups do too.
    #[test]
    fn a_persistent_texture_takes_no_turns() {
        let mut graph = accumulating(0);
        graph.passes.remove(0);
        graph.passes[0].reads.clear();
        graph.passes.truncate(1);
        graph.resources[0].lifetime = Lifetime::Transient;
        graph.resources[1].lifetime = Lifetime::Transient;
        let mut textures = made(&graph);
        assert_eq!(textures.owned[0].clear, None);
        record(&mut textures, &graph);
        assert_eq!(textures.turn(), 0);
        assert_eq!(textures.entry(2, 0, 0), Use::ColorAttachment);
    }

    /// Depth history changes places in the uses a depth texture has, starts
    /// from its own clear, and may be drawn into and read in either place.
    #[test]
    fn depth_history_changes_places() {
        let far = ClearValue::Depth(1.0);
        let depth = |name, lifetime| resource(name, Format::Depth32Float, lifetime);
        let graph = FrameGraph {
            resources: vec![
                depth("depth", Lifetime::History { clear: far }),
                depth("depth.previous", Lifetime::Previous(ResourceId(0))),
            ],
            passes: vec![Pass {
                reads: vec![Access::whole(ResourceId(1))],
                depth: Some(DepthTarget {
                    target: Access::base(ResourceId(0)),
                    test: true,
                    write: true,
                    load: Some(Load::Clear(far)),
                }),
                ..Pass::engine("draw")
            }],
            ..FrameGraph::default()
        };
        for id in [ResourceId(0), ResourceId(1)] {
            assert_eq!(kept(&graph, id), Some(far));
            let usage = usages(&graph, id);
            assert!(usage.contains(rhi::TextureUsages::RENDER_ATTACHMENT));
            assert!(usage.contains(rhi::TextureUsages::COPY_DST));
        }
        let mut textures = made(&graph);
        record(&mut textures, &graph);
        assert_eq!(textures.entry(1, 0, 0), Use::DepthAttachment);
        assert_eq!(textures.entry(0, 0, 0), Use::DepthRead);
    }

    /// The layers of a history array keep uses of their own as it changes
    /// places, are cleared together, and can each be drawn into and read in
    /// either place.
    #[test]
    fn layered_history_changes_places_layer_by_layer() {
        let far = ClearValue::Depth(1.0);
        let cascades = |name: &str, lifetime| Resource {
            name: name.to_owned(),
            kind: ResourceKind::Texture(TextureDesc {
                dimension: Dimension::D2Array,
                layers: 3,
                ..TextureDesc::screen(Format::Depth32Float)
            }),
            lifetime,
        };
        let layer = |resource, layer| Access {
            layer: Some(layer),
            ..Access::base(ResourceId(resource))
        };
        let graph = FrameGraph {
            resources: vec![
                cascades("cascades", Lifetime::History { clear: far }),
                cascades("cascades.previous", Lifetime::Previous(ResourceId(0))),
            ],
            // The middle layer is drawn, the first of the last frame's read.
            passes: vec![Pass {
                reads: vec![layer(1, 0)],
                depth: Some(DepthTarget {
                    target: layer(0, 1),
                    test: true,
                    write: true,
                    load: Some(Load::Clear(far)),
                }),
                ..Pass::engine("draw")
            }],
            ..FrameGraph::default()
        };
        let mut textures = made(&graph);
        for o in &mut textures.owned {
            o.uses.fill(Use::DepthCopyDst);
        }
        assert_eq!(textures.view(0).map(|v| (v.mips, v.layers)), Some((1, 3)));
        let entries = |t: &Textures, place| [0, 1, 2].map(|layer| t.entry(place, 0, layer));
        record(&mut textures, &graph);
        let cleared = Use::DepthCopyDst;
        assert_eq!(
            entries(&textures, 1),
            [cleared, Use::DepthAttachment, cleared]
        );
        assert_eq!(entries(&textures, 0), [Use::DepthRead, cleared, cleared]);
        textures.reset();
        assert_eq!(entries(&textures, 0), [Use::Undefined; 3]);
        // No layer or mip past the last is bound or tracked.
        assert!(textures.part(0, None, Some(3)).is_none());
        assert!(textures.part(0, Some(1), None).is_none());
        assert_eq!(textures.entry(0, 0, 3), Use::Undefined);
        // Its memory is each layer's, twice.
        assert_eq!(
            texture_bytes(&graph, [10, 10], [10, 10]),
            [3 * 10 * 10 * 4; 2]
        );
        // A view per layer comes with drawing into it.
        for id in [ResourceId(0), ResourceId(1)] {
            assert!(usages(&graph, id).contains(rhi::TextureUsages::RENDER_ATTACHMENT));
        }
    }

    /// The most layers of the largest texture count as what they are, not
    /// wrapped to something that fits.
    #[test]
    fn the_largest_arrays_are_refused_by_their_real_size() {
        let graph = FrameGraph {
            resources: vec![Resource {
                name: "cascades".to_owned(),
                kind: ResourceKind::Texture(TextureDesc {
                    dimension: Dimension::D2Array,
                    layers: 16,
                    size: Size::fixed(32768, 32768),
                    ..TextureDesc::screen(Format::Depth32Float)
                }),
                lifetime: Lifetime::Transient,
            }],
            ..FrameGraph::default()
        };
        let budget = MemoryBudget {
            budget: 12 << 30,
            usage: 0,
        };
        let memory = Some((budget, DeviceSpace::default()));
        let error = Textures::within_budget()
            .check_budget(&graph, [1, 1], [1, 1], memory)
            .expect_err("64 GB");
        assert!(error.contains("65536 MB"), "{error}");
    }

    /// A history resource's two textures both count towards the memory a
    /// pack needs.
    #[test]
    fn history_counts_twice() {
        let graph = accumulating(2);
        assert_eq!(
            texture_bytes(&graph, [10, 10], [10, 10]),
            [10 * 10 * 8; 3],
            "light, its last frame and exposure"
        );
    }

    #[test]
    fn a_graphs_textures_are_counted_mip_by_mip() {
        let texture = |format, size, mips| Resource {
            name: "t".to_owned(),
            kind: ResourceKind::Texture(TextureDesc {
                size,
                mips,
                ..TextureDesc::screen(format)
            }),
            lifetime: Lifetime::Transient,
        };
        let graph = FrameGraph {
            resources: vec![
                texture(Format::Rgba16Float, Size::screen(), Mips::Count(1)),
                texture(Format::R8Unorm, Size::fixed(4, 2), Mips::Full),
            ],
            ..FrameGraph::default()
        };
        // 100 × 50 at 8 bytes, and 4 × 2, 2 × 1 and 1 × 1 at one.
        assert_eq!(
            texture_bytes(&graph, [100, 50], [100, 50]),
            [40_000, 8 + 2 + 1]
        );
    }

    #[test]
    fn small_textures_fill_what_the_allocator_holds() {
        let space = |free: &[u64]| DeviceSpace {
            free: free.to_vec(),
            largest: 256,
        };
        assert_eq!(new_memory(vec![30, 40], space(&[100])), 0);
        assert_eq!(new_memory(vec![60, 256], space(&[100])), 256);
        // One past a memory block's size can't share one.
        assert_eq!(new_memory(vec![257, 40], space(&[300])), 257);
        assert_eq!(new_memory(vec![257, 40], DeviceSpace::default()), 297);
        assert_eq!(
            new_memory(vec![u64::MAX, u64::MAX], space(&[100])),
            u64::MAX
        );
    }

    #[test]
    fn a_texture_needs_one_free_range_that_holds_it_whole() {
        let space = |free: &[u64]| DeviceSpace {
            free: free.to_vec(),
            largest: 256,
        };
        // 120 free, but in holes none of which is large enough.
        assert_eq!(new_memory(vec![100], space(&[40, 40, 40])), 100);
        assert_eq!(new_memory(vec![30, 30, 30], space(&[40, 40])), 30);
        // Whatever their order, each finds the range it needs.
        assert_eq!(new_memory(vec![50, 90], space(&[100, 60])), 0);
        assert_eq!(new_memory(vec![50, 90], space(&[60, 100])), 0);
        assert_eq!(new_memory(vec![50, 90, 20], space(&[100, 60])), 20);
    }

    #[test]
    fn textures_must_leave_headroom_in_the_budget() {
        const MB: u64 = 1 << 20;
        assert!(fits_budget(700 * MB, 8192 * MB, 7000 * MB).is_ok());
        let refused = fits_budget(1000 * MB, 8192 * MB, 7000 * MB);
        assert_eq!(
            refused.err().as_deref(),
            Some("1000 MB more GPU memory, and 936 MB are free")
        );
        // A small budget keeps a 32nd, and one already spent has nothing.
        assert!(fits_budget(960 * MB, 1024 * MB, 0).is_ok());
        assert!(fits_budget(1000 * MB, 1024 * MB, 0).is_err());
        assert!(fits_budget(MB, 1024 * MB, 2048 * MB).is_err());
        assert!(fits_budget(0, 1024 * MB, 2048 * MB).is_ok());
    }
}
