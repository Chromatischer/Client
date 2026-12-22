//! What the executor makes on the GPU for a graph's shader passes: the
//! pipelines and bind groups of its full-screen and compute passes, and a
//! pipeline per class of its geometry passes. A shader pack's worker makes
//! the pipelines ahead ([`Gpu::make_pipelines`]); everything else is made
//! when the first frame records. The textures the passes read and write are
//! [`Textures`]' or the engine's.

use std::sync::atomic::{AtomicBool, Ordering};

use pomme_shader::catalog;
use pomme_shader::classes::Class;
use pomme_shader::ir::{
    Access, Dispatch, EngineBinding, FrameGraph, PassKind, ResourceId, ResourceKind, ShaderModule,
    Stage,
};

use super::textures::{Textures, texture_format};
use crate::renderer::pipelines::shaderpack::PackBinding;
use crate::renderer::rhi::{self, backend};
use crate::renderer::voxels::{self, VoxelFrame};
use crate::renderer::{MAX_FRAMES_IN_FLIGHT, geometry, util};

/// What shader passes read about the frame.
#[derive(Clone, Copy)]
pub struct ShaderFrame {
    /// The frame in flight, whose uniform buffer this frame writes.
    pub in_flight: usize,
    /// Render and output size.
    pub screen: [u32; 2],
    pub output: [u32; 2],
    pub seconds: f32,
    pub delta: f32,
    pub index: u32,
    /// How far loaded and distant terrain draw, in blocks; 0 without the
    /// latter.
    pub render_distance: f32,
    pub distant_distance: f32,
    /// The camera geometry passes draw from.
    pub view: catalog::View,
    /// The voxel window, for a graph that asks for one.
    pub voxels: Option<VoxelFrame>,
}

impl ShaderFrame {
    /// Frame `in_flight` drawn at `size`, for a graph whose passes read
    /// nothing else of it.
    pub fn sized(in_flight: usize, size: [u32; 2], view: catalog::View) -> Self {
        Self {
            in_flight,
            screen: size,
            output: size,
            seconds: 0.0,
            delta: 0.0,
            index: 0,
            render_distance: 0.0,
            distant_distance: 0.0,
            view,
            voxels: None,
        }
    }
}

/// Group 1 of a pass, over the textures it reads and writes, for either of
/// the turns [`Textures`]'s history resources take.
#[derive(Default)]
struct PassGroup {
    turns: [Option<(Vec<backend::BindingResource>, backend::BindGroup)>; 2],
}

impl PassGroup {
    /// Makes the group of `turn` over `resources` if it isn't. Replacing
    /// one waits for the GPU unless `idle` says the frame already has.
    fn bind(
        &mut self,
        device: &backend::Device,
        layout: backend::BindGroupLayout,
        turn: usize,
        resources: Vec<backend::BindingResource>,
        idle: &mut bool,
    ) {
        let slot = &mut self.turns[turn];
        if slot.as_ref().is_some_and(|(r, _)| *r == resources) {
            return;
        }
        if let Some((_, old)) = slot.take() {
            // The previous frames may still sample through it.
            if !std::mem::replace(idle, true) {
                device.wait_idle();
            }
            old.destroy(device);
        }
        let bindings: Vec<(u32, backend::BindingResource)> =
            (0..).zip(resources.iter().copied()).collect();
        let group = device.create_bind_group(layout, &bindings);
        *slot = Some((resources, group));
    }

    fn get(&self, turn: usize) -> Option<backend::BindGroup> {
        self.turns[turn].as_ref().map(|(_, group)| *group)
    }

    fn destroy(&mut self, device: &backend::Device) {
        for (_, group) in self.turns.iter_mut().filter_map(Option::take) {
            group.destroy(device);
        }
    }
}

/// A full-screen or compute pass's GPU objects.
struct ShaderPass {
    pipeline: Pipeline,
    layout: backend::PipelineLayout,
    /// Group 1: the pass's reads, then its writes.
    group_layout: backend::BindGroupLayout,
    group: PassGroup,
    /// The color formats a full-screen pipeline was made for.
    formats: Vec<backend::Format>,
}

enum Pipeline {
    Render(backend::RenderPipeline),
    Compute(backend::ComputePipeline),
}

/// Group 0, the engine's values: per frame in flight, and the catalog's
/// samplers.
struct EngineGroup {
    layout: backend::BindGroupLayout,
    /// The layout geometry passes have instead, if any do.
    geometry_layout: Option<backend::BindGroupLayout>,
    frames: Vec<EngineFrame>,
    samplers: Vec<backend::Sampler>,
}

/// What group 0 has for one frame in flight: the uniform buffers of the
/// frame, the view and the voxel window if the graph has one, and the group
/// over them, made with the window's textures and buffers.
struct EngineFrame {
    frame: backend::Buffer,
    view: backend::Buffer,
    window: Option<backend::Buffer>,
    group: Option<(Option<voxels::Bindings>, backend::BindGroup)>,
    /// The group without the voxel window, for geometry passes, over
    /// [`EngineGroup::geometry_layout`].
    geometry: Option<backend::BindGroup>,
}

/// A geometry pass's GPU objects: group 1, its reads, and a pipeline per
/// class it draws.
struct GeometryPass {
    group_layout: backend::BindGroupLayout,
    group: PassGroup,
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
/// pipeline make theirs, distant terrain's buffers as its pipeline does,
/// every other source's texture as [`util::FRAGMENT_TEXTURE`].
struct SourceLayouts {
    distant: backend::BindGroupLayout,
    empty: backend::BindGroupLayout,
    records: backend::BindGroupLayout,
    atlas: backend::BindGroupLayout,
    texture: backend::BindGroupLayout,
}

/// The GPU side of one graph's shader passes.
#[derive(Default)]
pub struct Gpu {
    /// The [`Textures::generation`] the bind groups name views of.
    generation: u64,
    /// The [`Textures::turn`] this frame draws.
    turn: usize,
    /// Group 0's layout, which every shader pass's pipeline layout starts
    /// with.
    engine_layout: Option<backend::BindGroupLayout>,
    /// Geometry passes' in a graph with a voxel window. They can't import
    /// `pomme::voxels`, and with what the engine's draws bind, the window
    /// would be more storage buffers and textures than every Vulkan device
    /// binds.
    geometry_layout: Option<backend::BindGroupLayout>,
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

fn stages(stage: Stage) -> rhi::ShaderStages {
    match stage {
        Stage::Compute => rhi::ShaderStages::COMPUTE,
        Stage::Vertex | Stage::Fragment => rhi::ShaderStages::FRAGMENT,
    }
}

impl Gpu {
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
            .get_or_insert_with(|| EngineGroup::layout(device, graph.voxels.is_some()));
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
            let engine = if graph.voxels.is_some() {
                *self
                    .geometry_layout
                    .get_or_insert_with(|| EngineGroup::layout(device, false))
            } else {
                engine
            };
            let made =
                GeometryPass::new(device, cache, engine, sources, graph, pass, formats, cancel)
                    .map_err(|e| format!("pass `{}`: {e}", pass.name))?;
            self.geometry[index] = Some(made);
        }
        Ok(())
    }

    /// Makes what this frame needs: the engine's group, each shader pass's
    /// pipeline for the formats its targets have if it isn't made for them,
    /// and its group over this frame's views. `engine` gives an engine
    /// image's view and format, `owned` a graph-owned texture's place in
    /// `textures`.
    pub fn prepare(
        &mut self,
        device: &backend::Device,
        graph: &FrameGraph,
        frame: &ShaderFrame,
        textures: &Textures,
        owned: &dyn Fn(ResourceId) -> Option<usize>,
        view: &dyn Fn(ResourceId) -> Option<(backend::TextureHandle, backend::Format)>,
    ) -> Result<(), String> {
        if self.generation != textures.generation() {
            // No frame since the textures were made again, which waited for
            // the GPU, used these.
            self.forget_groups(device);
            self.generation = textures.generation();
        }
        self.turn = textures.turn();
        let engine_format = |id| view(id).map(|(_, format)| format);
        let view = |a: Access| match owned(a.resource) {
            Some(index) => textures.part(index, a.mip, a.layer).map(|v| v.texture),
            None => view(a.resource).map(|(texture, _)| texture),
        };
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
                self.geometry_layout,
                graph.voxels.is_some(),
            )?),
        };
        let values = catalog::Frame {
            screen: size_vector(frame.screen),
            output: size_vector(frame.output),
            seconds: frame.seconds,
            delta: frame.delta,
            index: frame.index,
            render_distance: frame.render_distance,
            distant_distance: frame.distant_distance,
        };
        engine.prepare(device, frame, &values)?;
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
                self.bind_geometry(device, pass, index, &view, &mut idle)?;
                continue;
            }
            if shaders(graph, pass).is_none() {
                continue;
            }
            let resources = pass
                .reads
                .iter()
                .map(|a| view(*a).map(backend::BindingResource::Texture))
                .chain(
                    pass.writes
                        .iter()
                        .map(|a| view(*a).map(backend::BindingResource::StorageTexture)),
                )
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| format!("pass `{}` reads an image the frame lacks", pass.name))?;
            let Some(shader_pass) = self.passes[index].as_mut() else {
                continue;
            };
            let layout = shader_pass.group_layout;
            let group = &mut shader_pass.group;
            group.bind(device, layout, self.turn, resources, &mut idle);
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
        view: &dyn Fn(Access) -> Option<backend::TextureHandle>,
        idle: &mut bool,
    ) -> Result<(), String> {
        let resources = pass
            .reads
            .iter()
            .map(|a| view(*a).map(backend::BindingResource::Texture))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("pass `{}` reads an image the frame lacks", pass.name))?;
        let Some(Some(geometry)) = self.geometry.get_mut(index) else {
            return Ok(());
        };
        let layout = geometry.group_layout;
        let group = &mut geometry.group;
        group.bind(device, layout, self.turn, resources, idle);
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
        let Some(group) = pass.group.get(self.turn) else {
            return Vec::new();
        };
        let Some(values) = engine.geometry_group(in_flight) else {
            return Vec::new();
        };
        pass.draws
            .iter()
            .map(|d| {
                let binding = PackBinding {
                    pipeline: d.pipeline,
                    variant: d.variant,
                    sets: [values, group, empty],
                };
                (d.class, binding)
            })
            .collect()
    }

    /// Drops every bind group, after the swapchain changed or the textures
    /// were made again: a view made again can have a destroyed one's
    /// handle, so groups are never kept across that. The GPU must be done
    /// with them.
    pub fn forget_groups(&mut self, device: &backend::Device) {
        for pass in self.passes.iter_mut().flatten() {
            pass.group.destroy(device);
        }
        for pass in self.geometry.iter_mut().flatten() {
            pass.group.destroy(device);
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
        let (Pipeline::Render(pipeline), Some(values), Some(group)) = (
            &pass.pipeline,
            engine.group(in_flight),
            pass.group.get(self.turn),
        ) else {
            return;
        };
        render.set_pipeline(pipeline);
        render.set_bind_groups(0, &[values, group]);
        render.set_push_constants(
            rhi::ShaderStages::FRAGMENT,
            0,
            &catalog::pass_constants(target),
        );
        render.draw(3, 1, 0, 0);
    }

    /// Dispatches compute pass `index`, whose first write is `target`
    /// texels.
    pub fn dispatch(
        &self,
        encoder: &backend::CommandEncoder,
        graph: &FrameGraph,
        index: usize,
        frame: &ShaderFrame,
        target: [u32; 2],
    ) {
        let (Some(pass), Some(engine)) = (self.shader_pass(index), &self.engine) else {
            return;
        };
        let (Pipeline::Compute(pipeline), Some(values), Some(group)) = (
            &pass.pipeline,
            engine.group(frame.in_flight),
            pass.group.get(self.turn),
        ) else {
            return;
        };
        let Some(counts) = dispatch_counts(graph, index, frame) else {
            return;
        };
        encoder.dispatch_groups(
            pipeline,
            &[values, group],
            &catalog::pass_constants(target),
            counts,
        );
    }

    fn shader_pass(&self, index: usize) -> Option<&ShaderPass> {
        self.passes.get(index)?.as_ref()
    }

    pub fn destroy(&mut self, device: &backend::Device) {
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
        for layout in [self.engine_layout.take(), self.geometry_layout.take()]
            .into_iter()
            .flatten()
        {
            layout.destroy(device);
        }
    }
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

/// Group 0's entries, [`EngineBinding`]s at their numbers, those of the
/// voxel window only if `voxels`: they are the last ones.
fn engine_entries(voxels: bool) -> Vec<rhi::BindGroupLayoutEntry> {
    use rhi::BindGroupLayoutEntry as Entry;
    let all = rhi::ShaderStages::VERTEX_FRAGMENT | rhi::ShaderStages::COMPUTE;
    // Geometry passes can't import `pomme::voxels`.
    let traced = rhi::ShaderStages::FRAGMENT | rhi::ShaderStages::COMPUTE;
    EngineBinding::ALL
        .iter()
        .filter(|b| voxels || !b.needs_voxels())
        .map(|b| match b {
            EngineBinding::Frame | EngineBinding::View => Entry::uniform(all),
            EngineBinding::LinearClamp
            | EngineBinding::NearestClamp
            | EngineBinding::LinearRepeat
            | EngineBinding::NearestRepeat => Entry::sampler(all),
            EngineBinding::Voxels | EngineBinding::BlocksAlbedo => Entry::texture(traced),
            EngineBinding::VoxelSlots | EngineBinding::VoxelMaterials | EngineBinding::Sprites => {
                Entry::storage(traced)
            }
            EngineBinding::VoxelWindow => Entry::uniform(traced),
        })
        .collect()
}

impl EngineGroup {
    fn layout(device: &backend::Device, voxels: bool) -> backend::BindGroupLayout {
        backend::create_bind_group_layout(device, &engine_entries(voxels))
    }

    /// The buffers and samplers of groups over `layout`, [`Self::layout`]'s
    /// for `voxels`, and over `geometry_layout`, that without them.
    fn new(
        device: &backend::Device,
        layout: backend::BindGroupLayout,
        geometry_layout: Option<backend::BindGroupLayout>,
        voxels: bool,
    ) -> Result<Self, String> {
        // Filled as it is made, so a failure frees what was made.
        let mut group = Self {
            layout,
            geometry_layout,
            frames: Vec::new(),
            samplers: Vec::new(),
        };
        match group.fill(device, voxels) {
            Ok(()) => Ok(group),
            Err(e) => {
                group.destroy(device);
                Err(e)
            }
        }
    }

    fn fill(&mut self, device: &backend::Device, voxels: bool) -> Result<(), String> {
        // Every mip a texture has: linear ones blend between them, nearest
        // ones take the nearest.
        let nearest = |desc| rhi::SamplerDesc {
            lod_max_clamp: 16.0,
            ..desc
        };
        // In `EngineBinding`'s order.
        for desc in [
            rhi::SamplerDesc::LINEAR.with_mips(16),
            nearest(rhi::SamplerDesc::NEAREST),
            rhi::SamplerDesc::LINEAR_REPEAT.with_mips(16),
            nearest(rhi::SamplerDesc::NEAREST_REPEAT),
        ] {
            self.samplers
                .push(backend::try_create_sampler(device, &desc)?);
        }
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            self.frames.push(EngineFrame::new(device, voxels)?);
        }
        Ok(())
    }

    /// Writes `frame`'s values, and makes its group if it isn't made over
    /// this voxel window. The frame's fence has been waited for, so nothing
    /// reads the group it replaces.
    fn prepare(
        &mut self,
        device: &backend::Device,
        frame: &ShaderFrame,
        values: &catalog::Frame,
    ) -> Result<(), String> {
        let slot = &mut self.frames[frame.in_flight];
        slot.frame.write(&values.to_bytes());
        slot.view.write(&frame.view.to_bytes());
        if let Some(window) = &mut slot.window {
            let Some(voxels) = &frame.voxels else {
                return Err("the frame has no voxel window".to_owned());
            };
            window.write(&voxels.window.to_bytes());
        }
        let voxels = slot.window.as_ref().and(frame.voxels).map(|v| v.bindings);
        if slot.group.as_ref().is_some_and(|(over, _)| *over == voxels) {
            return Ok(());
        }
        if let Some((_, old)) = slot.group.take() {
            old.destroy(device);
        }
        use backend::BindingResource as R;
        let [linear_clamp, nearest_clamp, linear_repeat, nearest_repeat] =
            std::array::from_fn(|i| R::Sampler(self.samplers[i]));
        // In `EngineBinding`'s order.
        let mut resources = vec![
            R::uniform(&slot.frame, catalog::Frame::SIZE as u64),
            linear_clamp,
            nearest_clamp,
            linear_repeat,
            nearest_repeat,
            R::uniform(&slot.view, catalog::View::SIZE as u64),
        ];
        if let Some(layout) = self.geometry_layout
            && slot.geometry.is_none()
        {
            let bindings: Vec<(u32, R)> = (0..).zip(resources.iter().copied()).collect();
            slot.geometry = Some(device.create_bind_group(layout, &bindings));
        }
        if let (Some(v), Some(window)) = (voxels, &slot.window) {
            resources.extend([
                v.voxels,
                v.slots,
                v.materials,
                R::uniform(window, catalog::VoxelWindow::SIZE as u64),
                v.blocks_albedo,
                v.sprites,
            ]);
        }
        let bindings: Vec<(u32, R)> = (0..).zip(resources).collect();
        slot.group = Some((voxels, device.create_bind_group(self.layout, &bindings)));
        Ok(())
    }

    /// The group frame `in_flight` last prepared.
    fn group(&self, in_flight: usize) -> Option<backend::BindGroup> {
        self.frames[in_flight].group.map(|(_, group)| group)
    }

    /// The same for geometry passes.
    fn geometry_group(&self, in_flight: usize) -> Option<backend::BindGroup> {
        match self.geometry_layout {
            Some(_) => self.frames[in_flight].geometry,
            None => self.group(in_flight),
        }
    }

    fn destroy(self, device: &backend::Device) {
        for frame in self.frames {
            frame.destroy(device);
        }
        for sampler in self.samplers {
            sampler.destroy(device);
        }
    }
}

impl EngineFrame {
    fn new(device: &backend::Device, voxels: bool) -> Result<Self, String> {
        let uniform = |label, size: usize| {
            backend::Buffer::try_new(
                device,
                label,
                size as u64,
                rhi::BufferUsages::UNIFORM,
                rhi::MemoryLocation::Host,
            )
        };
        let mut made = Vec::new();
        for (label, size) in [
            ("pack frame", catalog::Frame::SIZE),
            ("pack view", catalog::View::SIZE),
            ("pack voxel window", catalog::VoxelWindow::SIZE),
        ]
        .into_iter()
        .take(if voxels { 3 } else { 2 })
        {
            match uniform(label, size) {
                Ok(buffer) => made.push(buffer),
                Err(e) => {
                    for buffer in made {
                        buffer.destroy(device);
                    }
                    return Err(e);
                }
            }
        }
        let window = made.drain(2..).next();
        let view = made.remove(1);
        Ok(Self {
            frame: made.remove(0),
            view,
            window,
            group: None,
            geometry: None,
        })
    }

    fn destroy(self, device: &backend::Device) {
        for group in [self.group.map(|(_, group)| group), self.geometry]
            .into_iter()
            .flatten()
        {
            group.destroy(device);
        }
        for buffer in [Some(self.frame), Some(self.view), self.window]
            .into_iter()
            .flatten()
        {
            buffer.destroy(device);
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
                group: PassGroup::default(),
                formats,
            }),
            Err(e) => {
                layout.destroy(device);
                group_layout.destroy(device);
                Err(e)
            }
        }
    }

    fn destroy(mut self, device: &backend::Device) {
        match self.pipeline {
            Pipeline::Render(p) => p.destroy(device),
            Pipeline::Compute(p) => p.destroy(device),
        }
        self.group.destroy(device);
        self.layout.destroy(device);
        self.group_layout.destroy(device);
    }
}

impl SourceLayouts {
    fn new(device: &backend::Device) -> Self {
        let [records, atlas] = Self::entries(geometry::Source::Terrain);
        let [empty, texture] = Self::entries(geometry::Source::Entity);
        let [distant, _] = Self::entries(geometry::Source::Distant);
        let make = |entries| backend::create_bind_group_layout(device, entries);
        Self {
            distant: make(distant),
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
            geometry::Source::Distant => [
                crate::renderer::pipelines::distant::NATIVE_LAYOUT,
                util::FRAGMENT_TEXTURE,
            ],
            _ => [&[], util::FRAGMENT_TEXTURE],
        }
    }

    /// Groups 2 and 3 of a pipeline drawing `source`.
    fn of(&self, source: geometry::Source) -> [backend::BindGroupLayout; 2] {
        match source {
            geometry::Source::Terrain => [self.records, self.atlas],
            geometry::Source::Distant => [self.distant, self.texture],
            _ => [self.empty, self.texture],
        }
    }

    fn destroy(self, device: &backend::Device) {
        for layout in [
            self.distant,
            self.empty,
            self.records,
            self.atlas,
            self.texture,
        ] {
            layout.destroy(device);
        }
    }
}

/// Brings distant terrain nearer where a pass tests `pomme:depth`, whose
/// distant depth the composite reprojected from the distant projection
/// (`distant_blit.frag`): it is up to a few of the format's steps off what
/// the same quad has in the camera's, and without this a fifth of the
/// pixels fail the test. No larger than that takes: a step is blocks long
/// far away, and surfaces behind by less than the bias pass too.
const DISTANT_TEST_BIAS: rhi::DepthBias = rhi::DepthBias {
    constant: -4,
    slope: 0.0,
};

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
        Class::DistantOpaque => (CullMode::None, DepthState::WRITE, None),
        Class::DistantTranslucent => (
            CullMode::None,
            DepthState::WRITE,
            Some(BlendState::TRANSLUCENT),
        ),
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
    let distant = matches!(class, Class::DistantOpaque | Class::DistantTranslucent);
    let desc = rhi::RenderPipelineDesc {
        cull_mode,
        depth: depth.map(|write| DepthState {
            write: state.write && write,
            bias: (distant && !write).then_some(DISTANT_TEST_BIAS),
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
            group: PassGroup::default(),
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

    fn destroy(mut self, device: &backend::Device) {
        for draw in self.draws {
            draw.pipeline.destroy(device);
            if let Some(variant) = draw.variant {
                variant.destroy(device);
            }
            draw.layout.destroy(device);
        }
        self.group.destroy(device);
        self.group_layout.destroy(device);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What every Vulkan device binds per stage at least:
    /// maxPerStageDescriptor{SampledImages, Samplers, StorageBuffers,
    /// UniformBuffers, StorageImages}; maxPerStageResources is 128.
    fn fit(entries: &[rhi::BindGroupLayoutEntry], stage: rhi::ShaderStages) -> bool {
        use rhi::BindingType as B;
        let seen = entries.iter().filter(|e| e.visibility.contains(stage));
        let count = |ty: B| seen.clone().filter(|e| e.ty == ty).count();
        let limits = [
            (B::Texture, 16),
            (B::Sampler, 16),
            (B::StorageBuffer, 4),
            (B::UniformBuffer, 12),
            (B::StorageTexture, 4),
        ];
        limits.iter().all(|(ty, max)| count(*ty) <= *max) && seen.clone().count() <= 128
    }

    /// The same for full-screen and compute passes, whose group 0 has the
    /// images [`EngineBinding::images`] counts, with a voxel window and
    /// without.
    #[test]
    fn engine_bindings_fit_the_guaranteed_limits() {
        for voxels in [false, true] {
            let engine = engine_entries(voxels);
            let images = engine.iter().filter(|e| e.ty == rhi::BindingType::Texture);
            assert_eq!(images.count(), EngineBinding::images(voxels));
            let cap = pomme_shader::native::MAX_READS - EngineBinding::images(voxels);
            for stage in [rhi::ShaderStages::FRAGMENT, rhi::ShaderStages::COMPUTE] {
                for reads in [cap, cap + 1] {
                    let reading = vec![rhi::BindGroupLayoutEntry::texture(stage); reads];
                    let entries = [&engine[..], &reading].concat();
                    assert_eq!(fit(&entries, stage), reads == cap, "{reads} reads");
                }
            }
        }
    }

    /// Every class's pipeline binds the engine images `Class::engine_images`
    /// counts, and at the most reads the compiler allows for it stays
    /// within what every Vulkan device binds per stage; one more read
    /// doesn't.
    #[test]
    fn geometry_bindings_fit_the_guaranteed_limits() {
        use pomme_shader::ir::Stage;
        use pomme_shader::native::MAX_READS;
        use rhi::BindingType as B;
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
                // Without the voxel window, also in a pack that has one.
                let entries: Vec<_> = engine_entries(false)
                    .into_iter()
                    .chain(read_entries(reads))
                    .chain(records.iter().copied())
                    .chain(texture.iter().copied())
                    .collect();
                let fits = stages.iter().all(|(_, flag)| fit(&entries, *flag));
                assert_eq!(fits, reads == cap, "{}, {reads} reads", class.name());
            }
        }
    }

    /// Only distant terrain that tests a depth it doesn't write is brought
    /// nearer: in the pack's own depth every class rasterizes alike.
    #[test]
    fn only_tested_distant_terrain_is_biased() {
        for class in Class::ALL {
            let bias = |depth| {
                let base = rhi::RenderPipelineDesc::new("", &[], &[], &[]);
                let (desc, _) = class_desc(class, depth, base);
                desc.depth.and_then(|d| d.bias).is_some()
            };
            let distant = class.source() == pomme_shader::classes::Source::Distant;
            assert_eq!(bias(Some(false)), distant, "{}", class.name());
            assert!(!bias(Some(true)) && !bias(None), "{}", class.name());
        }
    }
}
