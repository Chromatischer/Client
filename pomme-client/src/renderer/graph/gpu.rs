//! What the executor makes on the GPU for a graph: its graph-owned
//! textures, sized from the frame, the pipelines and bind groups of its
//! full-screen and compute passes, and a pipeline per class of its geometry
//! passes. A shader pack's worker makes the
//! pipelines ahead ([`Gpu::make_pipelines`]); everything else is made when
//! the first frame records, and textures again when the frame size changes.
//!
//! A graph-owned texture's contents don't outlive the frame, but the
//! texture does, so each mip's first barrier in a frame leaves the use the
//! previous frame left it in: that orders this frame's writes after the
//! last frame's reads. Only a texture just made starts from `Undefined`.

use std::sync::atomic::{AtomicBool, Ordering};

use pomme_shader::catalog;
use pomme_shader::classes::Class;
use pomme_shader::graph::Use;
use pomme_shader::ir::{
    Access, Dispatch, EngineBinding, Format, FrameGraph, Mips, PassKind, ResourceId, ResourceKind,
    ShaderModule, Stage,
};

use super::plan::Plan;
use crate::renderer::pipelines::shaderpack::PackBinding;
use crate::renderer::rhi::{self, backend};
use crate::renderer::{MAX_FRAMES_IN_FLIGHT, geometry, util};

/// What shader passes read about the frame.
#[derive(Clone, Copy, Debug)]
pub struct ShaderFrame {
    /// The frame in flight, whose uniform buffer this frame writes.
    pub in_flight: usize,
    /// Render and output size.
    pub screen: [u32; 2],
    pub output: [u32; 2],
    pub seconds: f32,
    pub delta: f32,
    pub index: u32,
    /// The camera geometry passes draw from.
    pub view: catalog::View,
}

/// A graph-owned texture.
struct Owned {
    texture: backend::Texture,
    format: backend::Format,
    size: [u32; 2],
    mips: u32,
}

/// A full-screen or compute pass's GPU objects.
struct ShaderPass {
    pipeline: Pipeline,
    layout: backend::PipelineLayout,
    /// Group 1: the pass's reads, then its writes.
    group_layout: backend::BindGroupLayout,
    group: Option<(Vec<backend::BindingResource>, backend::BindGroup)>,
    /// The color formats a full-screen pipeline was made for.
    formats: Vec<backend::Format>,
}

enum Pipeline {
    Render(backend::RenderPipeline),
    Compute(backend::ComputePipeline),
}

/// Group 0, the engine's values: the frame's and the view's uniform buffer
/// per frame in flight, and the catalog's samplers.
struct EngineGroup {
    buffers: Vec<backend::Buffer>,
    views: Vec<backend::Buffer>,
    groups: Vec<backend::BindGroup>,
    samplers: Vec<backend::Sampler>,
}
/// A geometry pass's GPU objects: group 1, its reads, and a pipeline per
/// class it draws.
struct GeometryPass {
    group_layout: backend::BindGroupLayout,
    group: Option<(Vec<backend::BindingResource>, backend::BindGroup)>,
    draws: Vec<ClassPipeline>,
    /// The color formats the pipelines were made for.
    formats: Vec<backend::Format>,
}

/// One class's pipeline, and the same with back faces culled for the
/// entity layers vanilla culls.
struct ClassPipeline {
    class: Class,
    pipeline: backend::RenderPipeline,
    variant: Option<backend::RenderPipeline>,
    layout: backend::PipelineLayout,
}

/// The bytes of push constants each block entity draw pushes: its model,
/// tint, overlay and texture parameters.
const BLOCK_ENTITY_PUSH: u32 = 112;

/// Groups 2 and 3 of geometry classes, laid out as the engine's draws bind
/// them: terrain's quad records and atlas as the chunk store and the chunk
/// pipeline make theirs, every other source's texture as
/// [`util::FRAGMENT_TEXTURE`].
struct SourceLayouts {
    empty: backend::BindGroupLayout,
    records: backend::BindGroupLayout,
    atlas: backend::BindGroupLayout,
    texture: backend::BindGroupLayout,
}

/// The GPU side of one graph.
#[derive(Default)]
pub struct Gpu {
    /// Per IR resource, the texture if the graph owns it.
    owned: Vec<Option<Owned>>,
    /// The render and output sizes the textures were made for.
    made_for: Option<([u32; 2], [u32; 2])>,
    /// Whether the textures were just made, so their mips start undefined.
    fresh: bool,
    /// Group 0's layout, which every shader pass's pipeline layout starts
    /// with.
    engine_layout: Option<backend::BindGroupLayout>,
    engine: Option<EngineGroup>,
    /// Per IR pass, its GPU objects if it runs a shader.
    passes: Vec<Option<ShaderPass>>,
    /// Per IR pass, its GPU objects if it is a geometry pass.
    geometry: Vec<Option<GeometryPass>>,
    sources: Option<SourceLayouts>,
    /// Group 2 of the classes that bind nothing there, over
    /// `SourceLayouts::empty`.
    empty_group: Option<backend::BindGroup>,
}

/// Whether `graph` needs a [`Gpu`]: it owns a texture or runs a shader.
pub fn needed(graph: &FrameGraph) -> bool {
    graph
        .resources
        .iter()
        .any(|r| matches!(r.kind, ResourceKind::Texture(_)))
        || !graph.shaders.is_empty()
}

fn texture_format(format: Format) -> rhi::TextureFormat {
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

/// What `graph`'s passes use texture `id` for.
fn usages(graph: &FrameGraph, id: ResourceId) -> rhi::TextureUsages {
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

/// The mips a `size` texture has with `mips`: a full chain down to 1 × 1.
fn mip_count(mips: Mips, size: [u32; 2]) -> u32 {
    let chain = 32 - size[0].max(size[1]).max(1).leading_zeros();
    match mips {
        Mips::Count(n) => n.max(1),
        Mips::Full => chain,
    }
}

/// The size of mip `mip` of a `size` texture.
fn mip_size(size: [u32; 2], mip: u32) -> [u32; 2] {
    size.map(|v| (v >> mip.min(31)).max(1))
}

fn stages(stage: Stage) -> rhi::ShaderStages {
    match stage {
        Stage::Compute => rhi::ShaderStages::COMPUTE,
        Stage::Vertex | Stage::Fragment => rhi::ShaderStages::FRAGMENT,
    }
}

impl Gpu {
    /// The texture graph `id` names, if the graph owns it and it is made.
    fn owned(&self, id: ResourceId) -> Option<&Owned> {
        self.owned.get(id.0 as usize)?.as_ref()
    }

    /// Mip `mip` of owned texture `id`: its view and size.
    pub fn mip(&self, id: ResourceId, mip: u32) -> Option<(backend::TextureHandle, [u32; 2])> {
        let owned = self.owned(id).filter(|o| mip < o.mips)?;
        Some((owned.texture.mip_handle(mip), mip_size(owned.size, mip)))
    }

    /// Owned texture `id`: its view of every mip, its format, size and mip
    /// count.
    pub fn texture(
        &self,
        id: ResourceId,
    ) -> Option<(backend::TextureHandle, backend::Format, [u32; 2], u32)> {
        self.owned(id)
            .map(|o| (o.texture.handle(), o.format, o.size, o.mips))
    }

    /// The use mip `mip` of owned texture `id` is in when the frame starts.
    pub fn entry(&self, plan: &Plan, id: ResourceId, mip: u32) -> Use {
        if self.fresh {
            return Use::Undefined;
        }
        plan.owned_final
            .iter()
            .find(|(r, m, _)| *r == id && *m == mip)
            .map_or(Use::Undefined, |(_, _, usage)| *usage)
    }

    /// The frame recorded: the next starts where it left the textures.
    pub fn recorded(&mut self) {
        self.fresh = false;
    }

    /// Makes the pipelines of the graph's shader passes that aren't made,
    /// through `cache`, for the formats `format` gives the engine's images.
    /// Makes only layouts and pipelines, so a shader pack's worker can call
    /// it while the render thread draws; it stops early once `cancel` is
    /// set.
    pub fn make_pipelines(
        &mut self,
        device: &backend::Device,
        cache: Option<&backend::PipelineCache>,
        graph: &FrameGraph,
        format: &dyn Fn(ResourceId) -> Option<backend::Format>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), String> {
        let engine = *self
            .engine_layout
            .get_or_insert_with(|| EngineGroup::layout(device));
        self.passes.resize_with(graph.passes.len(), || None);
        for (index, pass) in graph.passes.iter().enumerate() {
            if self.passes[index].is_some() {
                continue;
            }
            let Some(shaders) = shaders(graph, pass) else {
                continue;
            };
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("cancelled".to_owned());
            }
            let formats = pass_formats(graph, pass, format)?;
            let made = ShaderPass::new(device, cache, engine, pass, shaders, formats)
                .map_err(|e| format!("pass `{}`: {e}", pass.name))?;
            self.passes[index] = Some(made);
        }
        self.geometry.resize_with(graph.passes.len(), || None);
        for (index, pass) in graph.passes.iter().enumerate() {
            if self.geometry[index].is_some() || !matches!(pass.kind, PassKind::Geometry { .. }) {
                continue;
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("cancelled".to_owned());
            }
            let formats = pass_formats(graph, pass, format)?;
            let sources = self
                .sources
                .get_or_insert_with(|| SourceLayouts::new(device));
            let made =
                GeometryPass::new(device, cache, engine, sources, graph, pass, formats, cancel)
                    .map_err(|e| format!("pass `{}`: {e}", pass.name))?;
            self.geometry[index] = Some(made);
        }
        Ok(())
    }

    /// Makes what this frame needs: textures at the frame's size, the
    /// engine's group, each shader pass's pipeline for the formats its
    /// targets have if it isn't made for them, and its group over this
    /// frame's views. `view` gives an engine image's view and format.
    pub fn prepare(
        &mut self,
        device: &backend::Device,
        graph: &FrameGraph,
        frame: &ShaderFrame,
        view: &dyn Fn(ResourceId) -> Option<(backend::TextureHandle, backend::Format)>,
    ) -> Result<(), String> {
        if self.made_for != Some((frame.screen, frame.output)) {
            self.make_textures(device, graph, frame)?;
        }
        let engine_format = |id| view(id).map(|(_, format)| format);
        // A pipeline made for other formats, as a pack's worker makes them
        // for the swapchain's when the pack is selected, is made again.
        let mut stale = Vec::new();
        for (index, pass) in graph.passes.iter().enumerate() {
            let Some(Some(made)) = self.passes.get(index) else {
                continue;
            };
            if made.formats != pass_formats(graph, pass, &engine_format)? {
                stale.push(index);
            }
        }
        let mut stale_geometry = Vec::new();
        for (index, pass) in graph.passes.iter().enumerate() {
            let Some(Some(made)) = self.geometry.get(index) else {
                continue;
            };
            if made.formats != pass_formats(graph, pass, &engine_format)? {
                stale_geometry.push(index);
            }
        }
        // Replacing a pipeline or group waits for the GPU once a frame.
        let mut idle = !stale.is_empty() || !stale_geometry.is_empty();
        if idle {
            device.wait_idle();
            for index in stale {
                if let Some(old) = self.passes[index].take() {
                    old.destroy(device);
                }
            }
            for index in stale_geometry {
                if let Some(old) = self.geometry[index].take() {
                    old.destroy(device);
                }
            }
        }
        self.make_pipelines(device, None, graph, &engine_format, None)?;
        let engine = match &mut self.engine {
            Some(engine) => engine,
            None => self.engine.insert(EngineGroup::new(
                device,
                self.engine_layout.expect("made with the pipelines"),
            )?),
        };
        let values = catalog::Frame {
            screen: size_vector(frame.screen),
            output: size_vector(frame.output),
            seconds: frame.seconds,
            delta: frame.delta,
            index: frame.index,
        };
        engine.buffers[frame.in_flight].write(&values.to_bytes());
        engine.views[frame.in_flight].write(&frame.view.to_bytes());
        if let Some(sources) = &self.sources
            && self.empty_group.is_none()
        {
            self.empty_group = Some(device.create_bind_group(sources.empty, &[]));
        }

        for (index, pass) in graph.passes.iter().enumerate() {
            if let Some(counts) = dispatch_counts(graph, index, frame)
                && counts.iter().any(|c| *c > MAX_GROUPS)
            {
                return Err(format!(
                    "pass `{}` dispatches {counts:?} workgroups; at most {MAX_GROUPS} per axis",
                    pass.name
                ));
            }
            if matches!(pass.kind, PassKind::Geometry { .. }) {
                self.bind_geometry(device, pass, index, view, &mut idle)?;
                continue;
            }
            if shaders(graph, pass).is_none() {
                continue;
            }
            let resources = pass
                .reads
                .iter()
                .map(|a| self.view(*a, view).map(backend::BindingResource::Texture))
                .chain(pass.writes.iter().map(|a| {
                    self.view(*a, view)
                        .map(backend::BindingResource::StorageTexture)
                }))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| format!("pass `{}` reads an image the frame lacks", pass.name))?;
            let Some(shader_pass) = self.passes[index].as_mut() else {
                continue;
            };
            if shader_pass
                .group
                .as_ref()
                .is_none_or(|(r, _)| *r != resources)
            {
                if let Some((_, old)) = shader_pass.group.take() {
                    // The previous frames may still sample through it.
                    if !std::mem::replace(&mut idle, true) {
                        device.wait_idle();
                    }
                    old.destroy(device);
                }
                let bindings: Vec<(u32, backend::BindingResource)> =
                    (0..).zip(resources.iter().copied()).collect();
                let group = device.create_bind_group(shader_pass.group_layout, &bindings);
                shader_pass.group = Some((resources, group));
            }
        }
        Ok(())
    }

    /// Makes geometry pass `index`'s group 1 over this frame's views;
    /// replacing it waits for the GPU unless `idle` says the frame already
    /// has.
    fn bind_geometry(
        &mut self,
        device: &backend::Device,
        pass: &pomme_shader::ir::Pass,
        index: usize,
        view: &dyn Fn(ResourceId) -> Option<(backend::TextureHandle, backend::Format)>,
        idle: &mut bool,
    ) -> Result<(), String> {
        let resources = pass
            .reads
            .iter()
            .map(|a| self.view(*a, view).map(backend::BindingResource::Texture))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("pass `{}` reads an image the frame lacks", pass.name))?;
        let Some(Some(geometry)) = self.geometry.get_mut(index) else {
            return Ok(());
        };
        if geometry.group.as_ref().is_none_or(|(r, _)| *r != resources) {
            if let Some((_, old)) = geometry.group.take() {
                // The previous frames may still sample through it.
                if !std::mem::replace(idle, true) {
                    device.wait_idle();
                }
                old.destroy(device);
            }
            let bindings: Vec<(u32, backend::BindingResource)> =
                (0..).zip(resources.iter().copied()).collect();
            let group = device.create_bind_group(geometry.group_layout, &bindings);
            geometry.group = Some((resources, group));
        }
        Ok(())
    }

    /// Geometry pass `index`'s classes, each with its pipeline and groups 0
    /// to 2 for the engine to draw it with; nothing if the pass isn't made.
    pub fn geometry(&self, index: usize, in_flight: usize) -> Vec<(Class, PackBinding)> {
        let (Some(Some(pass)), Some(engine), Some(empty)) =
            (self.geometry.get(index), &self.engine, self.empty_group)
        else {
            return Vec::new();
        };
        let Some((_, group)) = &pass.group else {
            return Vec::new();
        };
        pass.draws
            .iter()
            .map(|d| {
                let binding = PackBinding {
                    pipeline: d.pipeline,
                    variant: d.variant,
                    sets: [engine.groups[in_flight], *group, empty],
                };
                (d.class, binding)
            })
            .collect()
    }

    /// The view `access` binds: one mip, or the whole texture.
    fn view(
        &self,
        access: Access,
        view: &dyn Fn(ResourceId) -> Option<(backend::TextureHandle, backend::Format)>,
    ) -> Option<backend::TextureHandle> {
        match (self.owned(access.resource), access.mip) {
            (Some(_), Some(mip)) => self.mip(access.resource, mip).map(|(h, _)| h),
            (Some(owned), None) => Some(owned.texture.handle()),
            (None, _) => view(access.resource).map(|(h, _)| h),
        }
    }

    fn make_textures(
        &mut self,
        device: &backend::Device,
        graph: &FrameGraph,
        frame: &ShaderFrame,
    ) -> Result<(), String> {
        let groups = self.passes.iter().flatten().any(|p| p.group.is_some())
            || self.geometry.iter().flatten().any(|p| p.group.is_some());
        if groups || self.owned.iter().any(Option::is_some) {
            // Earlier frames may still use the old textures.
            device.wait_idle();
        }
        self.forget_views(device, true);
        for (index, resource) in graph.resources.iter().enumerate() {
            let ResourceKind::Texture(desc) = &resource.kind else {
                self.owned.push(None);
                continue;
            };
            let (size, mips) = sized(device, &resource.name, desc, frame.screen, frame.output)?;
            let format = texture_format(desc.format);
            let usage = usages(graph, ResourceId(index as u32));
            supported(device, graph, index)?;
            let texture = backend::Texture::try_new(
                device,
                &rhi::TextureDesc {
                    mip_levels: mips,
                    ..rhi::TextureDesc::new(&resource.name, size[0], size[1], format, usage)
                },
            )?;
            self.owned.push(Some(Owned {
                texture,
                format: backend::texture_format(format),
                size,
                mips,
            }));
        }
        self.made_for = Some((frame.screen, frame.output));
        self.fresh = true;
        Ok(())
    }

    /// Drops every bind group, and the textures too if `textures`, after
    /// the swapchain or the frame size changed: a view made again can have
    /// a destroyed one's handle, so groups are never kept across that. The
    /// GPU must be done with them.
    pub fn forget_views(&mut self, device: &backend::Device, textures: bool) {
        for pass in self.passes.iter_mut().flatten() {
            if let Some((_, group)) = pass.group.take() {
                group.destroy(device);
            }
        }
        for pass in self.geometry.iter_mut().flatten() {
            if let Some((_, group)) = pass.group.take() {
                group.destroy(device);
            }
        }
        if textures {
            for owned in self.owned.drain(..).flatten() {
                owned.texture.destroy(device);
            }
            self.made_for = None;
        }
    }

    /// Draws full-screen pass `index` into the open render pass.
    pub fn draw(
        &self,
        render: &mut backend::RenderPassEncoder,
        index: usize,
        in_flight: usize,
        target: [u32; 2],
    ) {
        let (Some(pass), Some(engine)) = (self.shader_pass(index), &self.engine) else {
            return;
        };
        let (Pipeline::Render(pipeline), Some((_, group))) = (&pass.pipeline, &pass.group) else {
            return;
        };
        render.set_pipeline(pipeline);
        render.set_bind_groups(0, &[engine.groups[in_flight], *group]);
        render.set_push_constants(
            rhi::ShaderStages::FRAGMENT,
            0,
            &catalog::pass_constants(target),
        );
        render.draw(3, 1, 0, 0);
    }

    /// Dispatches compute pass `index`, sized by `dispatch`.
    pub fn dispatch(
        &self,
        encoder: &backend::CommandEncoder,
        graph: &FrameGraph,
        index: usize,
        frame: &ShaderFrame,
    ) {
        let (Some(pass), Some(engine)) = (self.shader_pass(index), &self.engine) else {
            return;
        };
        let (Pipeline::Compute(pipeline), Some((_, group))) = (&pass.pipeline, &pass.group) else {
            return;
        };
        let Some(counts) = dispatch_counts(graph, index, frame) else {
            return;
        };
        let target = graph.passes[index]
            .writes
            .first()
            .and_then(|a| self.mip(a.resource, a.mip.unwrap_or(0)))
            .map_or(frame.screen, |(_, size)| size);
        encoder.dispatch_groups(
            pipeline,
            &[engine.groups[frame.in_flight], *group],
            &catalog::pass_constants(target),
            counts,
        );
    }

    fn shader_pass(&self, index: usize) -> Option<&ShaderPass> {
        self.passes.get(index)?.as_ref()
    }

    pub fn destroy(&mut self, device: &backend::Device) {
        for owned in self.owned.drain(..).flatten() {
            owned.texture.destroy(device);
        }
        for pass in self.passes.drain(..).flatten() {
            pass.destroy(device);
        }
        for pass in self.geometry.drain(..).flatten() {
            pass.destroy(device);
        }
        if let Some(group) = self.empty_group.take() {
            group.destroy(device);
        }
        if let Some(sources) = self.sources.take() {
            sources.destroy(device);
        }
        if let Some(engine) = self.engine.take() {
            engine.destroy(device);
        }
        if let Some(layout) = self.engine_layout.take() {
            layout.destroy(device);
        }
        self.made_for = None;
    }
}

/// The size and mips texture `name` has at render size `screen` and output
/// size `output`, or why the device can't make it.
fn sized(
    device: &backend::Device,
    name: &str,
    desc: &pomme_shader::ir::TextureDesc,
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
    let usage = usages(graph, ResourceId(index as u32));
    // Copies are linear blits.
    let filter = usage.contains(rhi::TextureUsages::COPY_SRC);
    if device.supports(texture_format(desc.format), usage, filter) {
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
/// render passes and pipelines for them can be made.
pub fn check_formats(device: &backend::Device, graph: &FrameGraph) -> Result<(), String> {
    (0..graph.resources.len()).try_for_each(|index| supported(device, graph, index))
}

/// Whether every texture `graph` sizes by the frame can be made at render
/// size `screen` and output size `output`: a tiny window can leave too few
/// texels for a texture's mips. A fixed-size texture that can't be made
/// never will be, so it isn't deferred here: making it fails and the pack
/// unloads.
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

/// Workgroups a compute pass dispatches, the most every Vulkan device runs
/// per axis.
const MAX_GROUPS: u32 = 65_535;

/// How many workgroups compute pass `index` dispatches this frame.
fn dispatch_counts(graph: &FrameGraph, index: usize, frame: &ShaderFrame) -> Option<[u32; 3]> {
    let PassKind::Compute { shader, dispatch } = &graph.passes[index].kind else {
        return None;
    };
    let workgroup = graph.shader(*shader).workgroup_size;
    Some(match dispatch {
        Dispatch::Groups(groups) => *groups,
        Dispatch::Invocations(size) => {
            let [w, h] = size.resolve(frame.screen, frame.output);
            [
                w.div_ceil(workgroup[0].max(1)),
                h.div_ceil(workgroup[1].max(1)),
                1,
            ]
        }
    })
}

/// A shader pass's vertex and fragment stages, or `None` and its compute
/// stage; `None` for a pass that runs no shader of its own or, as a
/// geometry pass, one per class.
fn shaders<'a>(
    graph: &'a FrameGraph,
    pass: &pomme_shader::ir::Pass,
) -> Option<[Option<&'a ShaderModule>; 2]> {
    match pass.kind {
        PassKind::Fullscreen { vertex, fragment } => {
            Some([Some(graph.shader(vertex)), Some(graph.shader(fragment))])
        }
        PassKind::Compute { shader, .. } => Some([None, Some(graph.shader(shader))]),
        PassKind::Engine { .. } | PassKind::Copy { .. } | PassKind::Geometry { .. } => None,
    }
}

/// The formats of `pass`'s color targets: a graph-owned texture's own, an
/// engine image's as `engine` gives it.
fn pass_formats(
    graph: &FrameGraph,
    pass: &pomme_shader::ir::Pass,
    engine: &dyn Fn(ResourceId) -> Option<backend::Format>,
) -> Result<Vec<backend::Format>, String> {
    pass.color
        .iter()
        .map(|c| {
            let id = c.target.resource;
            match &graph.resources[id.0 as usize].kind {
                ResourceKind::Texture(desc) => {
                    Some(backend::texture_format(texture_format(desc.format)))
                }
                _ => engine(id),
            }
        })
        .collect::<Option<_>>()
        .ok_or_else(|| format!("pass `{}` draws into an image the frame lacks", pass.name))
}

fn size_vector([w, h]: [u32; 2]) -> [f32; 4] {
    let (w, h) = (w.max(1) as f32, h.max(1) as f32);
    [w, h, 1.0 / w, 1.0 / h]
}

impl EngineGroup {
    fn layout(device: &backend::Device) -> backend::BindGroupLayout {
        backend::create_bind_group_layout(device, &Self::entries())
    }

    fn entries() -> Vec<rhi::BindGroupLayoutEntry> {
        let all = rhi::ShaderStages::VERTEX_FRAGMENT | rhi::ShaderStages::COMPUTE;
        EngineBinding::ALL
            .iter()
            .map(|b| match b {
                EngineBinding::Frame | EngineBinding::View => {
                    rhi::BindGroupLayoutEntry::uniform(all)
                }
                _ => rhi::BindGroupLayoutEntry::sampler(all),
            })
            .collect()
    }

    /// The group over `layout`, [`Self::layout`]'s.
    fn new(device: &backend::Device, layout: backend::BindGroupLayout) -> Result<Self, String> {
        // Filled as it is made, so a failure frees what was made.
        let mut group = Self {
            buffers: Vec::new(),
            views: Vec::new(),
            groups: Vec::new(),
            samplers: Vec::new(),
        };
        match group.fill(device, layout) {
            Ok(()) => Ok(group),
            Err(e) => {
                group.destroy(device);
                Err(e)
            }
        }
    }

    fn fill(
        &mut self,
        device: &backend::Device,
        layout: backend::BindGroupLayout,
    ) -> Result<(), String> {
        for binding in &EngineBinding::ALL[1..5] {
            // Every mip a texture has: linear ones blend between them,
            // nearest ones take the nearest.
            let desc = match binding {
                EngineBinding::LinearClamp => rhi::SamplerDesc::LINEAR.with_mips(16),
                EngineBinding::LinearRepeat => rhi::SamplerDesc::LINEAR_REPEAT.with_mips(16),
                EngineBinding::NearestClamp => rhi::SamplerDesc {
                    lod_max_clamp: 16.0,
                    ..rhi::SamplerDesc::NEAREST
                },
                EngineBinding::NearestRepeat | EngineBinding::Frame | EngineBinding::View => {
                    rhi::SamplerDesc {
                        lod_max_clamp: 16.0,
                        ..rhi::SamplerDesc::NEAREST_REPEAT
                    }
                }
            };
            self.samplers
                .push(backend::try_create_sampler(device, &desc)?);
        }
        let uniform = |label, size: usize| {
            backend::Buffer::try_new(
                device,
                label,
                size as u64,
                rhi::BufferUsages::UNIFORM,
                rhi::MemoryLocation::Host,
            )
        };
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            self.buffers
                .push(uniform("pack frame", catalog::Frame::SIZE)?);
            self.views.push(uniform("pack view", catalog::View::SIZE)?);
            let (Some(buffer), Some(view)) = (self.buffers.last(), self.views.last()) else {
                continue;
            };
            let bindings: Vec<(u32, backend::BindingResource)> = std::iter::once(
                backend::BindingResource::uniform(buffer, catalog::Frame::SIZE as u64),
            )
            .chain(
                self.samplers
                    .iter()
                    .map(|s| backend::BindingResource::Sampler(*s)),
            )
            .chain([backend::BindingResource::uniform(
                view,
                catalog::View::SIZE as u64,
            )])
            .enumerate()
            .map(|(i, r)| (i as u32, r))
            .collect();
            self.groups
                .push(device.create_bind_group(layout, &bindings));
        }
        Ok(())
    }

    fn destroy(self, device: &backend::Device) {
        for group in self.groups {
            group.destroy(device);
        }
        for buffer in self.buffers.into_iter().chain(self.views) {
            buffer.destroy(device);
        }
        for sampler in self.samplers {
            sampler.destroy(device);
        }
    }
}

impl ShaderPass {
    /// `shaders` are the vertex and fragment stages of a full-screen pass,
    /// or `None` and the compute stage.
    fn new(
        device: &backend::Device,
        cache: Option<&backend::PipelineCache>,
        engine: backend::BindGroupLayout,
        pass: &pomme_shader::ir::Pass,
        shaders: [Option<&ShaderModule>; 2],
        formats: Vec<backend::Format>,
    ) -> Result<Self, String> {
        let [vertex, Some(main)] = shaders else {
            return Err("it has no shader".to_owned());
        };
        // The layout has the 16 bytes of `pomme::pass`, and no more.
        if vertex
            .into_iter()
            .chain([main])
            .any(|s| s.push_constants > 16)
        {
            return Err("its shader reads more push constants than `pomme::pass`".to_owned());
        }
        let visibility = stages(main.stage);
        let entries: Vec<rhi::BindGroupLayoutEntry> = pass
            .reads
            .iter()
            .map(|_| rhi::BindGroupLayoutEntry::texture(visibility))
            .chain(
                pass.writes
                    .iter()
                    .map(|_| rhi::BindGroupLayoutEntry::storage_texture(visibility)),
            )
            .collect();
        let group_layout = backend::create_bind_group_layout(device, &entries);
        let layout = backend::create_pipeline_layout(
            device,
            &[engine, group_layout],
            Some(rhi::PushConstants {
                visibility,
                size: 16,
            }),
        );
        let made = match vertex {
            Some(vertex) => {
                let mut targets = backend::PipelineTargets {
                    color: formats.first().copied(),
                    extra_colors: [None; rhi::MAX_COLOR_TARGETS - 1],
                    depth: false,
                };
                for (slot, format) in targets.extra_colors.iter_mut().zip(formats.iter().skip(1)) {
                    *slot = Some(*format);
                }
                let desc = rhi::RenderPipelineDesc::new(
                    &pass.name,
                    bytemuck::cast_slice(&vertex.spirv),
                    bytemuck::cast_slice(&main.spirv),
                    &[],
                );
                backend::try_create_render_pipeline(device, cache, targets, layout, &desc)
                    .map(Pipeline::Render)
            }
            None => backend::try_create_compute_pipeline(
                device,
                cache,
                layout,
                bytemuck::cast_slice(&main.spirv),
            )
            .map(Pipeline::Compute),
        };
        match made {
            Ok(pipeline) => Ok(Self {
                pipeline,
                layout,
                group_layout,
                group: None,
                formats,
            }),
            Err(e) => {
                layout.destroy(device);
                group_layout.destroy(device);
                Err(e)
            }
        }
    }

    fn destroy(self, device: &backend::Device) {
        match self.pipeline {
            Pipeline::Render(p) => p.destroy(device),
            Pipeline::Compute(p) => p.destroy(device),
        }
        if let Some((_, group)) = self.group {
            group.destroy(device);
        }
        self.layout.destroy(device);
        self.group_layout.destroy(device);
    }
}

impl SourceLayouts {
    fn new(device: &backend::Device) -> Self {
        let [records, atlas] = Self::entries(geometry::Source::Terrain);
        let [empty, texture] = Self::entries(geometry::Source::Entity);
        let make = |entries| backend::create_bind_group_layout(device, entries);
        Self {
            empty: make(empty),
            records: make(records),
            atlas: make(atlas),
            texture: make(texture),
        }
    }

    /// The entries of groups 2 and 3 of a pipeline drawing `source`: what
    /// the engine's own draws bind.
    fn entries(source: geometry::Source) -> [&'static [rhi::BindGroupLayoutEntry]; 2] {
        match source {
            geometry::Source::Terrain => [
                crate::renderer::chunk::buffer::RECORDS_LAYOUT,
                crate::renderer::pipelines::chunk::ATLAS_LAYOUT,
            ],
            _ => [&[], util::FRAGMENT_TEXTURE],
        }
    }

    /// Groups 2 and 3 of a pipeline drawing `source`.
    fn of(&self, source: geometry::Source) -> [backend::BindGroupLayout; 2] {
        match source {
            geometry::Source::Terrain => [self.records, self.atlas],
            _ => [self.empty, self.texture],
        }
    }

    fn destroy(self, device: &backend::Device) {
        for layout in [self.empty, self.records, self.atlas, self.texture] {
            layout.destroy(device);
        }
    }
}

/// How `class` rasterizes: as vanilla draws its geometry, with depth only
/// tested if the pass doesn't write its depth, and none without a depth
/// target. The variant culls back faces.
fn class_desc<'a>(
    class: Class,
    depth: Option<bool>,
    base: rhi::RenderPipelineDesc<'a>,
) -> (
    rhi::RenderPipelineDesc<'a>,
    Option<rhi::RenderPipelineDesc<'a>>,
) {
    use rhi::{BlendState, CullMode, DepthState};
    let particle = DepthState {
        compare: rhi::CompareFunction::Less,
        ..DepthState::WRITE
    };
    let (cull_mode, state, blend) = match class {
        Class::TerrainOpaque | Class::TerrainCutout => (CullMode::Back, DepthState::WRITE, None),
        Class::TerrainTranslucent => (
            CullMode::Back,
            DepthState::READ_ONLY,
            Some(BlendState::TRANSLUCENT),
        ),
        Class::BlockEntityCutout | Class::EntityCutout => (CullMode::None, DepthState::WRITE, None),
        Class::EntityTranslucent => (
            CullMode::None,
            DepthState::WRITE,
            Some(BlendState::TRANSLUCENT),
        ),
        Class::EntityEyes => (
            CullMode::None,
            DepthState::READ_ONLY,
            Some(BlendState::TRANSLUCENT),
        ),
        Class::EntityEnergy => (
            CullMode::None,
            DepthState::WRITE,
            Some(crate::renderer::pipelines::entity_renderer::SWIRL_BLEND),
        ),
        Class::ParticleCutout => (CullMode::None, particle, None),
        Class::ParticleTranslucent => (CullMode::None, particle, Some(BlendState::TRANSLUCENT)),
    };
    let desc = rhi::RenderPipelineDesc {
        cull_mode,
        depth: depth.map(|write| DepthState {
            write: state.write && write,
            ..state
        }),
        blend,
        ..base
    };
    let variant = matches!(class, Class::EntityCutout | Class::EntityTranslucent).then_some(
        rhi::RenderPipelineDesc {
            cull_mode: CullMode::Back,
            ..desc
        },
    );
    (desc, variant)
}

/// Group 1 of a geometry pass reading `reads` textures.
fn read_entries(reads: usize) -> Vec<rhi::BindGroupLayoutEntry> {
    vec![rhi::BindGroupLayoutEntry::texture(rhi::ShaderStages::VERTEX_FRAGMENT); reads]
}

impl GeometryPass {
    /// Makes only layouts and pipelines, through `cache`, as
    /// [`Gpu::make_pipelines`] does, stopping between classes once
    /// `cancel` is set.
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &backend::Device,
        cache: Option<&backend::PipelineCache>,
        engine: backend::BindGroupLayout,
        sources: &SourceLayouts,
        graph: &FrameGraph,
        pass: &pomme_shader::ir::Pass,
        formats: Vec<backend::Format>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self, String> {
        let PassKind::Geometry { draws } = &pass.kind else {
            return Err("it isn't a geometry pass".to_owned());
        };
        let entries = read_entries(pass.reads.len());
        let mut made = Self {
            group_layout: backend::create_bind_group_layout(device, &entries),
            group: None,
            draws: Vec::new(),
            formats,
        };
        let mut targets = backend::PipelineTargets {
            color: made.formats.first().copied(),
            extra_colors: [None; rhi::MAX_COLOR_TARGETS - 1],
            depth: pass.depth.is_some(),
        };
        for (slot, format) in targets
            .extra_colors
            .iter_mut()
            .zip(made.formats.iter().skip(1))
        {
            *slot = Some(*format);
        }
        let depth = pass.depth.as_ref().map(|d| d.write);
        for draw in draws {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                made.destroy(device);
                return Err("cancelled".to_owned());
            }
            let source = geometry::Source::from(draw.class.source());
            // Only the block entity decoder reads push constants: what
            // block entities push, to the vertex stage.
            let push_limit = if source == geometry::Source::BlockEntity {
                BLOCK_ENTITY_PUSH
            } else {
                0
            };
            if graph.shader(draw.vertex).push_constants > push_limit
                || graph.shader(draw.fragment).push_constants > 0
            {
                made.destroy(device);
                return Err(format!(
                    "class `{}` reads more push constants than its draws push",
                    draw.class.name()
                ));
            }
            let [records, texture] = sources.of(source);
            let push = (source == geometry::Source::BlockEntity).then_some(rhi::PushConstants {
                visibility: rhi::ShaderStages::VERTEX,
                size: BLOCK_ENTITY_PUSH,
            });
            let layout = backend::create_pipeline_layout(
                device,
                &[engine, made.group_layout, records, texture],
                push,
            );
            let label = format!("{}:{}", pass.name, draw.class.name());
            let base = rhi::RenderPipelineDesc::new(
                &label,
                bytemuck::cast_slice(&graph.shader(draw.vertex).spirv),
                bytemuck::cast_slice(&graph.shader(draw.fragment).spirv),
                source.vertex_buffers(),
            );
            let (desc, variant) = class_desc(draw.class, depth, base);
            let pipelines =
                backend::try_create_render_pipeline(device, cache, targets, layout, &desc)
                    .and_then(|pipeline| {
                        let variant = variant
                            .map(|v| {
                                backend::try_create_render_pipeline(
                                    device, cache, targets, layout, &v,
                                )
                            })
                            .transpose()
                            .inspect_err(|_| pipeline.destroy(device))?;
                        Ok((pipeline, variant))
                    });
            match pipelines {
                Ok((pipeline, variant)) => made.draws.push(ClassPipeline {
                    class: draw.class,
                    pipeline,
                    variant,
                    layout,
                }),
                Err(e) => {
                    layout.destroy(device);
                    made.destroy(device);
                    return Err(format!("class `{}`: {e}", draw.class.name()));
                }
            }
        }
        Ok(made)
    }

    fn destroy(self, device: &backend::Device) {
        for draw in self.draws {
            draw.pipeline.destroy(device);
            if let Some(variant) = draw.variant {
                variant.destroy(device);
            }
            draw.layout.destroy(device);
        }
        if let Some((_, group)) = self.group {
            group.destroy(device);
        }
        self.group_layout.destroy(device);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every class's pipeline binds the engine images `Class::engine_images`
    /// counts, and at the most reads the compiler allows for it stays
    /// within what every Vulkan device binds per stage; one more read
    /// doesn't.
    #[test]
    fn geometry_bindings_fit_the_guaranteed_limits() {
        use pomme_shader::ir::Stage;
        use pomme_shader::native::MAX_READS;
        use rhi::BindingType as B;
        // maxPerStageDescriptor{SampledImages, Samplers, StorageBuffers,
        // UniformBuffers, StorageImages}; maxPerStageResources is 128.
        let limits = [
            (B::Texture, 16),
            (B::Sampler, 16),
            (B::StorageBuffer, 4),
            (B::UniformBuffer, 12),
            (B::StorageTexture, 4),
        ];
        let stages = [
            (Stage::Vertex, rhi::ShaderStages::VERTEX),
            (Stage::Fragment, rhi::ShaderStages::FRAGMENT),
        ];
        for class in Class::ALL {
            let [records, texture] = SourceLayouts::entries(geometry::Source::from(class.source()));
            let seen = |entries: &[rhi::BindGroupLayoutEntry], stage| {
                entries
                    .iter()
                    .filter(|e| e.visibility.contains(stage))
                    .copied()
                    .collect::<Vec<_>>()
            };
            for (stage, flag) in stages {
                let own: Vec<_> = seen(records, flag)
                    .into_iter()
                    .chain(seen(texture, flag))
                    .collect();
                let images = own.iter().filter(|e| e.ty == B::Texture).count();
                assert_eq!(images, class.engine_images(stage), "{}", class.name());
            }
            let cap = stages
                .iter()
                .map(|(stage, _)| MAX_READS - class.engine_images(*stage))
                .min()
                .unwrap_or(MAX_READS);
            for reads in [cap, cap + 1] {
                let entries: Vec<_> = EngineGroup::entries()
                    .into_iter()
                    .chain(read_entries(reads))
                    .chain(records.iter().copied())
                    .chain(texture.iter().copied())
                    .collect();
                let fits = stages.iter().all(|(_, flag)| {
                    let seen = seen(&entries, *flag);
                    let count = |ty: B| seen.iter().filter(|e| e.ty == ty).count();
                    limits.iter().all(|(ty, max)| count(*ty) <= *max) && seen.len() <= 128
                });
                assert_eq!(fits, reads == cap, "{}, {reads} reads", class.name());
            }
        }
    }

    #[test]
    fn mips_shrink_to_one_texel() {
        assert_eq!(mip_count(Mips::Full, [1920, 1080]), 11);
        assert_eq!(mip_count(Mips::Count(3), [1920, 1080]), 3);
        assert_eq!(mip_size([1920, 1080], 10), [1, 1]);
        assert_eq!(mip_size([1920, 1080], 1), [960, 540]);
    }
}
