//! What an Iris pack's engine passes draw with: each program's pipelines,
//! uniform blocks and texture bindings, as `pomme_shader::iris::lower` lists
//! them. The frame graph's executor owns the pack's textures and records the
//! clears, copies, barriers and render passes; [`PackRenderer`] binds a
//! program into the one it opened.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use glam::{DVec3, IVec2, IVec3, Mat4, Vec3, Vec4};
use pomme_shader::graph::texture;
use pomme_shader::ir::{FrameGraph, PassKind, ResourceId, ResourceKind};

use crate::renderer::camera::Camera;
use crate::renderer::chunk::atlas::TextureAtlas;
use crate::renderer::chunk::casters::{self, Casters};
use crate::renderer::chunk::rock_light::Light;
use crate::renderer::geometry::Source;
use crate::renderer::graph::owned_places;
use crate::renderer::graph::textures::{Textures, texture_format};
use crate::renderer::pipelines::entity_renderer::{PackShadow, SWIRL_BLEND};
use crate::renderer::pipelines::lightmap::Lightmap;
use crate::renderer::pipelines::sky::{SKY_PUSH_SIZE, SkyDraw, SkyPipeline, celestial_pose};
use crate::renderer::rhi::{self, TextureTransition, TextureUse};
use crate::renderer::{MAX_FRAMES_IN_FLIGHT, util};
use crate::shaderpack::block_ids::PackBlockIds;
use crate::shaderpack::directives::ShadowSettings;
use crate::shaderpack::expr::Value;
use crate::shaderpack::glsl::translate::{SamplerKind, Translated, Uniform, UniformType};
use crate::shaderpack::lower::{Draw, Lowered, PassProgram};
use crate::shaderpack::noise::NoiseTexture;
use crate::shaderpack::programs::Gbuffers;
use crate::shaderpack::uniforms::CustomUniforms;
use crate::shaderpack::{CompiledProgram, ShaderPack};
use crate::world::block::model::CardinalLightType;

/// What a build stopped by a newer selection reports.
pub const CANCELLED: &str = "the build was cancelled";

/// The set a terrain program reads the quad records at, which
/// [`crate::renderer::geometry::Terrain::draw`] binds per buffer it draws.
pub const TERRAIN_RECORDS_SET: u32 = 2;

/// The geometry `draw` draws from.
fn source(draw: Draw) -> Source {
    match draw.cast() {
        Draw::Sky => Source::Sky,
        Draw::Terrain | Draw::Water => Source::Terrain,
        Draw::Entities | Draw::EntitiesTranslucent | Draw::EntityEyes | Draw::EntitiesSwirl => {
            Source::Entity
        }
        Draw::BlockEntities => Source::BlockEntity,
        Draw::Particles | Draw::ParticlesTranslucent => Source::Particle,
        Draw::ShadowTerrain
        | Draw::ShadowEntities
        | Draw::ShadowBlockEntities
        | Draw::ShadowWater => unreachable!("shadow draws cast camera ones"),
    }
}

/// `ProgramId.SpiderEyes`'s default blend override: the eyes add their
/// color and keep the target's alpha.
const SPIDER_EYES_BLEND: rhi::BlendState = rhi::BlendState {
    color: rhi::BlendComponent {
        src: rhi::BlendFactor::SrcAlpha,
        dst: rhi::BlendFactor::One,
    },
    alpha: rhi::BlendComponent {
        src: rhi::BlendFactor::Zero,
        dst: rhi::BlendFactor::One,
    },
};

/// Which entities a pack's shadow pass draws: `shaders.properties`'s
/// `shadowEntities` and `shadowPlayer`, with Iris's defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowCasters {
    entities: bool,
    player: bool,
}

impl ShadowCasters {
    fn read(pack: &ShaderPack) -> Self {
        Self {
            entities: pack.property_bool("shadowEntities", true),
            player: pack.property_bool("shadowPlayer", false),
        }
    }

    /// Whether an entity that is `role` to the pass casts a shadow.
    pub fn casts(self, role: PackShadow) -> bool {
        match role {
            PackShadow::Entity => self.entities,
            PackShadow::Player | PackShadow::FirstPersonPlayer => self.entities || self.player,
            PackShadow::Spectator => false,
        }
    }
}

/// A geometry program's pipeline and the groups it binds at sets 0-2; the
/// caller binds the albedo texture at set 3. Terrain binds its own sets 2
/// and 3.
#[derive(Clone, Copy)]
pub struct PackBinding {
    pub pipeline: rhi::backend::RenderPipeline,
    /// The program's second pipeline state, if it has one.
    pub variant: Option<rhi::backend::RenderPipeline>,
    pub sets: [rhi::backend::BindGroup; 3],
}

/// The world state a frame's uniforms are read from.
pub struct PackFrame {
    /// The frame's size.
    pub extent: rhi::Extent,
    /// `gbufferModelView`: rotation and view bob, eye-relative.
    pub view: Mat4,
    /// `gbufferProjection`, in OpenGL's clip conventions.
    pub projection: Mat4,
    /// The eye, in world space.
    pub camera: DVec3,
    /// The eye relative to the render anchor, and the anchor.
    pub eye: Vec3,
    pub anchor: IVec3,
    pub day_time: u64,
    pub sun_angle_degrees: f32,
    pub moon_phase: u8,
    pub rain: f32,
    pub fog_color: Vec3,
    pub sky_color: Vec3,
    /// The clouds' bottom: the attribute's default, 192.33, in a dimension
    /// that sets none, clouds or not.
    pub cloud_height: f32,
    pub fog: [f32; 2],
    pub near: f32,
    pub far: f32,
    /// The planes around what shadow maps drawn this frame are for: the
    /// camera's frustum, wider if later frames may read them too.
    pub shadowed: [[f32; 4]; 6],
    /// `eyeBrightness`: the eye's block and sky light, 0..240.
    pub eye_light: [f32; 2],
    pub eye_in_water: bool,
    pub screen_brightness: f32,
    /// The block atlas's width and height, in texels.
    pub atlas_size: u32,
    pub world: PackWorld,
}

/// The player's surroundings as Iris reports them, from the game state.
#[derive(Clone, Default)]
pub struct PackWorld {
    /// The biome's registry id at the feet.
    pub biome: i32,
    /// Every biome's name, by registry id, for the `BIOME_*` constants.
    pub biome_names: Arc<[String]>,
    /// `PPT_NONE`, `PPT_RAIN` or `PPT_SNOW` at the feet.
    pub precipitation: i32,
    pub temperature: f32,
    pub rainfall: f32,
    pub blindness: f32,
    /// The dimension's face shades. With directional shading off, as Iris
    /// gives a pack without `oldLighting`, every block face takes the up one.
    pub cardinal_light: CardinalLightType,
}

/// `PommeFrame` in the preludes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    view: [f32; 16],
    view_inverse: [f32; 16],
    projection: [f32; 16],
    projection_inverse: [f32; 16],
    view_projection: [f32; 16],
    eye: [f32; 4],
    anchor: [i32; 4],
    atlas_size: [f32; 4],
    fog: [f32; 4],
    fog_color: [f32; 4],
    /// x: the face shade of a block's quads with directional shading off;
    /// y: the states `block_ids` has an id for.
    terrain: [f32; 4],
}

/// A graph-owned texture as a program samples it.
#[derive(Clone, Copy)]
struct Sampled {
    /// Its place in the pack's [`Textures`].
    place: usize,
    nearest: bool,
}

/// One compiled program on the GPU, as one pass draws with it.
struct Program {
    pipeline: rhi::backend::RenderPipeline,
    /// A second pipeline state: the sky's additive one for the sun, moon and
    /// stars, `gbuffers_entities_translucent`'s back-face culled one for
    /// `entityTranslucentCull`, or terrain's for its cutout layer.
    variant: Option<rhi::backend::RenderPipeline>,
    layout: rhi::backend::PipelineLayout,
    uniform_layout: rhi::backend::BindGroupLayout,
    sampler_layout: rhi::backend::BindGroupLayout,
    uniform_sets: Vec<rhi::backend::BindGroup>,
    /// What names the pack's textures, for each [`Textures::turn`], over the
    /// generation of them [`PackRenderer::bind_textures`] last saw.
    bound: [Option<Bound>; 2],
    compiled: Arc<CompiledProgram>,
    /// The `gbuffers_*` programs of its pass it stands for.
    fills: Vec<Gbuffers>,
    /// The places of what its outputs draw into, and of its depth.
    color: Vec<usize>,
    depth: Option<usize>,
    /// What each of the interface's samplers reads of the graph, in its
    /// order.
    samplers: Vec<Option<Sampled>>,
}

/// A program's bindings that name the pack's textures.
struct Bound {
    samplers: rhi::backend::BindGroup,
    /// The render pass a sky program's runs of draws open, over its own
    /// targets.
    own_pass: Option<OwnPass>,
}

struct OwnPass {
    color: Vec<rhi::backend::ColorAttachment>,
    depth: rhi::backend::DepthAttachment,
    extent: rhi::Extent,
}

impl OwnPass {
    /// Over `program`'s targets, keeping what they hold; `None` if
    /// `textures` lacks one.
    fn new(program: &Program, textures: &Textures) -> Option<Self> {
        let color = program
            .color
            .iter()
            .map(|&place| {
                let view = textures.part(place, Some(0), None)?;
                Some(rhi::backend::ColorAttachment {
                    texture: view.texture,
                    format: view.format,
                    load: rhi::LoadOp::Load,
                    store: rhi::StoreOp::Store,
                })
            })
            .collect::<Option<_>>()?;
        let depth = textures.part(program.depth?, Some(0), None)?;
        let [width, height] = depth.size;
        Some(Self {
            color,
            depth: rhi::backend::DepthAttachment {
                texture: depth.texture,
                load: rhi::LoadOp::Load,
                store: rhi::StoreOp::Store,
            },
            extent: rhi::Extent { width, height },
        })
    }

    fn begin(
        &self,
        device: &rhi::backend::Device,
        encoder: &rhi::backend::CommandEncoder,
    ) -> rhi::backend::RenderPassEncoder {
        let mut colors = self.color.iter().copied();
        encoder.begin_render_pass(
            device,
            &rhi::backend::RenderPassDesc {
                color: colors.next(),
                extra_colors: colors.collect(),
                depth: Some(self.depth),
                extent: self.extent,
            },
        )
    }
}

/// An engine pass's programs: one, or up to two for the sky.
struct Pass {
    draw: Option<Draw>,
    programs: Vec<Program>,
}

/// The pack's engine passes that draw, by name.
type Passes = BTreeMap<String, Pass>;

fn destroy_passes(device: &rhi::backend::Device, passes: &mut Passes) {
    for pass in std::mem::take(passes).into_values() {
        for program in pass.programs {
            program.destroy(device);
        }
    }
}

impl Program {
    /// Makes the program's uniform sets over `block`'s buffers and
    /// `frame_buffers`, one per frame in flight.
    fn bind_uniforms(
        &mut self,
        device: &rhi::backend::Device,
        block: &Block,
        frame_buffers: &[rhi::backend::Buffer],
    ) {
        self.uniform_sets = (0..MAX_FRAMES_IN_FLIGHT)
            .map(|frame| {
                device.create_bind_group(
                    self.uniform_layout,
                    &[
                        (
                            0,
                            rhi::backend::BindingResource::uniform(
                                &block.buffers[frame],
                                u64::from(self.compiled.interface.uniform_size),
                            ),
                        ),
                        (
                            1,
                            rhi::backend::BindingResource::uniform(
                                &frame_buffers[frame],
                                size_of::<FrameUniform>() as u64,
                            ),
                        ),
                    ],
                )
            })
            .collect();
    }

    fn own_pass(&self, turn: usize) -> Option<&OwnPass> {
        self.bound[turn].as_ref()?.own_pass.as_ref()
    }

    /// Drops what names the pack's textures, which the GPU must be done with.
    fn unbind(&mut self, device: &rhi::backend::Device) {
        let bound = self.bound.iter_mut().filter_map(Option::take);
        util::destroy_bind_groups(device, bound.map(|b| b.samplers));
    }

    fn destroy(mut self, device: &rhi::backend::Device) {
        self.pipeline.destroy(device);
        if let Some(variant) = self.variant {
            variant.destroy(device);
        }
        self.layout.destroy(device);
        util::destroy_bind_groups(device, self.uniform_sets.drain(..));
        self.unbind(device);
        self.uniform_layout.destroy(device);
        self.sampler_layout.destroy(device);
    }
}

/// The samplers a program's textures are read through, and what stands in
/// for what the graph doesn't have.
struct StandIns {
    /// `noisetex`, if a program samples it.
    noise: Option<rhi::backend::Texture>,
    /// 1×1: white color, and depth at the far plane for shadow maps.
    white: rhi::backend::Texture,
    far_depth: rhi::backend::Texture,
    nearest: rhi::backend::Sampler,
    linear: rhi::backend::Sampler,
    linear_repeat: rhi::backend::Sampler,
    /// `linear` and `nearest` comparing, for `sampler2DShadow`s.
    shadow: rhi::backend::Sampler,
    shadow_nearest: rhi::backend::Sampler,
    lightmap: (rhi::backend::TextureHandle, rhi::backend::Sampler),
}

impl StandIns {
    fn new(
        device: &rhi::backend::Device,
        lightmap: &Lightmap,
        noise: Option<&NoiseTexture>,
    ) -> Self {
        let compare = |desc| {
            rhi::backend::create_sampler(
                device,
                &rhi::SamplerDesc {
                    compare: Some(rhi::CompareFunction::LessEqual),
                    ..desc
                },
            )
        };
        Self {
            noise: noise.map(|n| {
                util::create_sampled_texture(device, "pack_noise", &n.pixels, n.width, n.height)
            }),
            white: create_white(device),
            far_depth: create_far_depth(device),
            nearest: rhi::backend::create_sampler(device, &rhi::SamplerDesc::NEAREST),
            linear: rhi::backend::create_sampler(device, &rhi::SamplerDesc::LINEAR),
            linear_repeat: rhi::backend::create_sampler(device, &rhi::SamplerDesc::LINEAR_REPEAT),
            shadow: compare(rhi::SamplerDesc::LINEAR),
            shadow_nearest: compare(rhi::SamplerDesc::NEAREST),
            lightmap: lightmap.texture(),
        }
    }

    /// What each of `program`'s samplers reads: the graph's texture, or by
    /// Iris's names what the engine binds. `None` if `textures` lacks one.
    fn bindings(
        &self,
        device: &rhi::backend::Device,
        program: &Program,
        textures: &Textures,
    ) -> Option<Vec<(u32, rhi::backend::BindingResource)>> {
        use rhi::backend::BindingResource as R;
        let mut bindings = Vec::new();
        let interface = &program.compiled.interface.samplers;
        for (s, sampled) in interface.iter().zip(&program.samplers) {
            let (texture, sampler) = match (sampled, s.name.as_str()) {
                (Some(sampled), _) => {
                    let view = textures.view(sampled.place)?;
                    // Not every device filters 32-bit float textures and
                    // depth, but a comparing sampler always can.
                    let filters = s.kind == SamplerKind::Tex2DShadow || device.filters(view.format);
                    let sampler = if sampled.nearest || !filters {
                        self.nearest
                    } else {
                        self.linear
                    };
                    (view.texture, sampler)
                }
                (None, "lightmap") => self.lightmap,
                (None, "noisetex") => {
                    let noise = self.noise.as_ref().unwrap_or(&self.white);
                    (noise.handle(), self.linear_repeat)
                }
                (None, _) if s.kind == SamplerKind::Tex2DShadow => {
                    (self.far_depth.handle(), self.shadow)
                }
                // TODO: normals/specular atlases and custom textures; they
                // read white until then.
                (None, _) => (self.white.handle(), self.nearest),
            };
            // A `sampler2DShadow` always compares, as Vulkan needs, keeping
            // its filter; Iris compares only with `shadowHardwareFiltering`
            // and leaves the read without it to the driver.
            let sampler = match s.kind {
                SamplerKind::Tex2DShadow if sampler == self.nearest => self.shadow_nearest,
                SamplerKind::Tex2DShadow => self.shadow,
                _ => sampler,
            };
            bindings.push((s.binding, R::Texture(texture)));
            bindings.push((s.binding + 1, R::Sampler(sampler)));
        }
        Some(bindings)
    }

    fn destroy(&mut self, device: &rhi::backend::Device) {
        let noise = self.noise.as_mut();
        for texture in [&mut self.white, &mut self.far_depth]
            .into_iter()
            .chain(noise)
        {
            std::mem::take(texture).destroy(device);
        }
        for sampler in [
            self.nearest,
            self.linear,
            self.linear_repeat,
            self.shadow,
            self.shadow_nearest,
        ] {
            sampler.destroy(device);
        }
    }
}

/// An Iris pack drawing: its programs, and the uniforms and textures they
/// read.
pub struct PackRenderer {
    passes: Passes,
    uniforms: Uniforms,
    stand_ins: StandIns,
    /// The [`Textures::generation`] the programs' sampler sets name.
    generation: Option<u64>,
    /// The [`Textures::turn`] this frame draws in.
    turn: usize,
    frame_buffers: Vec<rhi::backend::Buffer>,
    /// `PommeFrame` seen from the sun or moon, if the pack has a shadow
    /// pass.
    shadow_frame_buffers: Vec<rhi::backend::Buffer>,
    empty_layout: rhi::backend::BindGroupLayout,
    empty_group: rhi::backend::BindGroup,
    /// Terrain's set 3: the atlas, its sprite rectangles, and `block_ids`.
    terrain_layout: rhi::backend::BindGroupLayout,
    terrain_group: rhi::backend::BindGroup,
    /// The `mc_Entity` of each block state, as [`PackBlockIds`] packs it.
    block_ids: rhi::backend::Buffer,
    block_id_count: usize,
    albedo_layout: rhi::backend::BindGroupLayout,
    /// The atlas as a set-3 albedo group.
    atlas_group: rhi::backend::BindGroup,
    shadow_settings: ShadowSettings,
    pub shadow_casters: ShadowCasters,
    /// Iris's `sky` directive: whether the sky starts with the horizon.
    pub horizon: bool,
    /// How the shadow maps were last drawn.
    drawn_shadows: Option<DrawnShadows>,
    /// The [`Textures::epoch`] of this frame.
    epoch: Option<u64>,
    previous: Option<Previous>,
    frame_counter: u32,
    started: std::time::Instant,
    last_prepare: Option<std::time::Instant>,
    custom: CustomUniforms,
    /// What [`crate::renderer::graph::Hooks::pass_recorded`] calls the last
    /// pass of the pack's frame.
    pub last_step: String,
    /// `eyeBrightnessSmooth`, eased toward `eyeBrightness`.
    eye_brightness_smooth: Option<[f32; 2]>,
}

/// The layouts a program's pipeline layout is made of, besides its own.
#[derive(Clone, Copy)]
struct Layouts {
    /// The chunk store's quad records, terrain's set 2; not the pack's.
    records: rhi::backend::BindGroupLayout,
    empty: rhi::backend::BindGroupLayout,
    /// Terrain's set 3: the atlas, its sprite rectangles, and the block ids.
    terrain: rhi::backend::BindGroupLayout,
    albedo: rhi::backend::BindGroupLayout,
}

impl Layouts {
    fn new(device: &rhi::backend::Device, records: rhi::backend::BindGroupLayout) -> Self {
        Self {
            records,
            empty: rhi::backend::create_bind_group_layout(device, &[]),
            terrain: rhi::backend::create_bind_group_layout(
                device,
                &[
                    util::FRAGMENT_TEXTURE[0],
                    util::FRAGMENT_TEXTURE[1],
                    rhi::BindGroupLayoutEntry::storage(rhi::ShaderStages::VERTEX),
                    rhi::BindGroupLayoutEntry::storage(rhi::ShaderStages::VERTEX),
                ],
            ),
            albedo: rhi::backend::create_bind_group_layout(device, util::FRAGMENT_TEXTURE),
        }
    }

    /// Frees the pack's own layouts.
    fn destroy(self, device: &rhi::backend::Device) {
        self.empty.destroy(device);
        self.terrain.destroy(device);
        self.albedo.destroy(device);
    }
}

/// What a worker makes of a pack lowered for one dimension: its programs'
/// pipelines. It holds no memory and no bind groups, which
/// [`PackRenderer::new`] makes on the render thread.
pub struct PackPrograms {
    swapchain_targets: rhi::backend::PipelineTargets,
    layouts: Layouts,
    shadow_settings: ShadowSettings,
    shadow_casters: ShadowCasters,
    horizon: bool,
    custom: CustomUniforms,
    noise: Option<NoiseTexture>,
    last_step: String,
    /// Programs without their uniform buffers and sets yet.
    passes: Passes,
}

impl PackPrograms {
    /// Makes the pipelines of `lowered`, `pack`'s frame, through `cache`,
    /// until `cancel` is set. Terrain programs read the quad records in
    /// `records_layout`'s groups, and `final` draws into the color of
    /// `swapchain_targets`. Safe on a worker thread while the render thread
    /// draws: it only makes shader modules, layouts and pipelines.
    pub fn build(
        device: &rhi::backend::Device,
        cache: Option<&rhi::backend::PipelineCache>,
        pack: &ShaderPack,
        lowered: &Lowered,
        swapchain_targets: rhi::backend::PipelineTargets,
        records_layout: rhi::backend::BindGroupLayout,
        cancel: &AtomicBool,
    ) -> Result<Self, String> {
        let mut this = Self {
            swapchain_targets,
            layouts: Layouts::new(device, records_layout),
            shadow_settings: lowered.shadow.clone(),
            shadow_casters: ShadowCasters::read(pack),
            horizon: pack.property_bool("sky", true),
            custom: pack.custom_uniforms.clone(),
            noise: lowered.noise.clone(),
            last_step: last_step(&lowered.graph),
            passes: BTreeMap::new(),
        };
        match this.build_passes(device, cache, lowered, cancel) {
            Ok(()) => Ok(this),
            Err(e) => {
                this.destroy(device);
                Err(e)
            }
        }
    }

    fn build_passes(
        &mut self,
        device: &rhi::backend::Device,
        cache: Option<&rhi::backend::PipelineCache>,
        lowered: &Lowered,
        cancel: &AtomicBool,
    ) -> Result<(), String> {
        let graph = &lowered.graph;
        let places = owned_places(graph);
        let format = |id: ResourceId| match graph.resource(id).kind {
            ResourceKind::Texture(_) => {
                let format = texture(graph.resource(id)).format;
                Some(rhi::backend::texture_format(texture_format(format)))
            }
            ResourceKind::Engine { .. } => self.swapchain_targets.color,
        };
        for pass in &lowered.passes {
            for program in &pass.programs {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CANCELLED.to_owned());
                }
                let formats: Vec<_> = program.color.iter().filter_map(|id| format(*id)).collect();
                let built = build(
                    device,
                    cache,
                    &self.layouts,
                    program,
                    pass.draw,
                    &formats,
                    &places,
                )?;
                self.passes
                    .entry(pass.engine.clone())
                    .or_insert_with(|| Pass {
                        draw: pass.draw,
                        programs: Vec::new(),
                    })
                    .programs
                    .push(built);
            }
        }
        Ok(())
    }

    /// The swapchain the final pass was made to draw into.
    pub fn swapchain_targets(&self) -> rhi::backend::PipelineTargets {
        self.swapchain_targets
    }

    /// Frees what the build made, which no frame drew with.
    pub fn destroy(&mut self, device: &rhi::backend::Device) {
        destroy_passes(device, &mut self.passes);
        self.layouts.destroy(device);
    }
}

/// The name `graph`'s last pass records under: `final`'s engine pass, or a
/// copy that takes a flipped buffer back after it.
fn last_step(graph: &FrameGraph) -> String {
    graph
        .passes
        .last()
        .map_or_else(String::new, |p| match &p.kind {
            PassKind::Engine { name } => name.clone(),
            _ => p.name.clone(),
        })
}

/// `program`'s pipelines and layouts for a pass that draws `draw`, or one
/// full-screen triangle, into `formats`, without its uniform buffers and
/// sets, which [`Program::bind_uniforms`] adds. `places` says where the
/// graph's resources are in [`Textures`].
fn build(
    device: &rhi::backend::Device,
    cache: Option<&rhi::backend::PipelineCache>,
    layouts: &Layouts,
    program: &PassProgram,
    draw: Option<Draw>,
    formats: &[rhi::backend::Format],
    places: &[Option<usize>],
) -> Result<Program, String> {
    let compiled = &program.compiled;
    let mut targets = match formats.split_first() {
        Some((&first, _)) => rhi::backend::PipelineTargets::new(first, draw.is_some()),
        // Iris draws a shadow program that writes no buffers into depth
        // alone.
        None if draw.is_some_and(Draw::shadow) => rhi::backend::PipelineTargets::depth_only(),
        None => return Err(format!("{}: writes no buffers", compiled.path)),
    };
    for (slot, format) in targets.extra_colors.iter_mut().zip(formats.iter().skip(1)) {
        *slot = Some(*format);
    }
    let uniform_layout = rhi::backend::create_bind_group_layout(
        device,
        &[
            rhi::BindGroupLayoutEntry::uniform(rhi::ShaderStages::VERTEX_FRAGMENT),
            rhi::BindGroupLayoutEntry::uniform(rhi::ShaderStages::VERTEX_FRAGMENT),
        ],
    );
    let sampler_entries: Vec<_> = compiled
        .interface
        .samplers
        .iter()
        .flat_map(|_| {
            [
                rhi::BindGroupLayoutEntry::texture(rhi::ShaderStages::VERTEX_FRAGMENT),
                rhi::BindGroupLayoutEntry::sampler(rhi::ShaderStages::VERTEX_FRAGMENT),
            ]
        })
        .collect();
    let sampler_layout = rhi::backend::create_bind_group_layout(device, &sampler_entries);
    let source = draw.map(source);
    let [resources, albedo] = if source == Some(Source::Terrain) {
        [layouts.records, layouts.terrain]
    } else {
        [layouts.empty, layouts.albedo]
    };
    let push_constants = match source {
        // The block-entity push block: model, tint, overlay, uv params.
        Some(Source::BlockEntity) => Some(rhi::PushConstants {
            visibility: rhi::ShaderStages::VERTEX,
            size: 112,
        }),
        Some(Source::Sky) => Some(rhi::PushConstants {
            visibility: rhi::ShaderStages::VERTEX_FRAGMENT,
            size: SKY_PUSH_SIZE,
        }),
        _ => None,
    };
    let layout = rhi::backend::create_pipeline_layout(
        device,
        &[uniform_layout, sampler_layout, resources, albedo],
        push_constants,
    );
    let vertex = bytemuck::cast_slice(&compiled.vertex);
    let fragment = bytemuck::cast_slice(&compiled.fragment);
    let vertex_buffers = source.map_or(&[][..], Source::vertex_buffers);
    let desc = rhi::RenderPipelineDesc {
        // The pack draws in OpenGL's orientation, which Vulkan flips:
        // front faces wind the other way round. Iris draws the shadow
        // pass unculled, and `gbuffers_water` drops its own back faces.
        cull_mode: match draw {
            Some(Draw::Terrain) => rhi::CullMode::Back,
            _ => rhi::CullMode::None,
        },
        front_face: rhi::FrontFace::Cw,
        depth: draw.map(|d| {
            if d.writes_depth() {
                rhi::DepthState::WRITE
            } else {
                rhi::DepthState::READ_ONLY
            }
        }),
        blend: match draw {
            Some(Draw::EntityEyes) => Some(SPIDER_EYES_BLEND),
            Some(Draw::EntitiesSwirl) => Some(SWIRL_BLEND),
            Some(d) if d.blends() => Some(rhi::BlendState::TRANSLUCENT),
            _ => None,
        },
        // As the normal sky does, so the disc has no cracks.
        depth_clamp: draw == Some(Draw::Sky),
        ..rhi::RenderPipelineDesc::new(&compiled.path, vertex, fragment, vertex_buffers)
    };
    let cutout = program
        .cutout
        .as_ref()
        .map(|c| bytemuck::cast_slice(&c.fragment));
    let variant = match draw {
        Some(Draw::Sky) => Some(rhi::RenderPipelineDesc {
            blend: Some(rhi::BlendState::OVERLAY),
            ..desc
        }),
        Some(Draw::EntitiesTranslucent) => Some(rhi::RenderPipelineDesc {
            cull_mode: rhi::CullMode::Back,
            ..desc
        }),
        _ => cutout.map(|fragment_shader| rhi::RenderPipelineDesc {
            fragment_shader,
            ..desc
        }),
    };
    let pipelines = rhi::backend::try_create_render_pipeline(device, cache, targets, layout, &desc)
        .and_then(|pipeline| {
            let variant = variant
                .map(|desc| {
                    rhi::backend::try_create_render_pipeline(device, cache, targets, layout, &desc)
                })
                .transpose()
                .inspect_err(|_| pipeline.destroy(device))?;
            Ok((pipeline, variant))
        });
    let (pipeline, variant) = match pipelines {
        Ok(pipelines) => pipelines,
        Err(e) => {
            layout.destroy(device);
            uniform_layout.destroy(device);
            sampler_layout.destroy(device);
            return Err(format!("{}: {e}", compiled.path));
        }
    };
    let place = |id: ResourceId| places.get(id.0 as usize).copied().flatten();
    Ok(Program {
        pipeline,
        variant,
        layout,
        uniform_layout,
        sampler_layout,
        uniform_sets: Vec::new(),
        bound: [None, None],
        compiled: Arc::clone(compiled),
        fills: program.fills.clone(),
        color: program.color.iter().filter_map(|id| place(*id)).collect(),
        depth: program.depth.and_then(place),
        samplers: program
            .samplers
            .iter()
            .map(|s| {
                let s = s.as_ref()?;
                Some(Sampled {
                    place: place(s.resource)?,
                    nearest: s.nearest,
                })
            })
            .collect(),
    })
}

impl PackRenderer {
    /// Makes the buffers and groups `programs` draw with, on the render
    /// thread: an Iris pack ready to draw. Terrain programs read
    /// `block_ids`, which were built from the pack's `block.properties`.
    pub fn new(
        device: &rhi::backend::Device,
        programs: PackPrograms,
        atlas: &TextureAtlas,
        lightmap: &Lightmap,
        block_ids: &PackBlockIds,
    ) -> Self {
        let PackPrograms {
            swapchain_targets: _,
            layouts,
            shadow_settings,
            shadow_casters,
            horizon,
            custom,
            noise,
            last_step,
            mut passes,
        } = programs;
        let empty_group = device.create_bind_group(layouts.empty, &[]);
        let states = block_ids.states();
        let block_id_count = states.len();
        let block_ids = rhi::backend::Buffer::with_data(
            device,
            "pack_block_ids",
            bytemuck::cast_slice(if states.is_empty() { &[0] } else { states }),
            rhi::BufferUsages::STORAGE,
        );
        let [texture, sampler] = util::texture_binding(atlas.texture.handle(), atlas.sampler);
        let terrain_group = device.create_bind_group(
            layouts.terrain,
            &[
                texture,
                sampler,
                (
                    2,
                    rhi::backend::BindingResource::storage(
                        &atlas.sprite_rects,
                        atlas.sprite_rects_bytes(),
                    ),
                ),
                (
                    3,
                    rhi::backend::BindingResource::storage(&block_ids, block_ids.size()),
                ),
            ],
        );
        let atlas_group = util::create_texture_group(
            device,
            layouts.albedo,
            atlas.texture.handle(),
            atlas.sampler,
        );
        let frame_buffers = create_frame_buffers(device);
        let shadow = |pass: &Pass| pass.draw.is_some_and(Draw::shadow);
        let shadow_frame_buffers = if passes.values().any(shadow) {
            create_frame_buffers(device)
        } else {
            Vec::new()
        };
        let mut uniforms = Uniforms::default();
        for pass in passes.values_mut() {
            // A shadow program reads `PommeFrame` as the sun or moon sees it.
            let frames = if shadow(pass) {
                &shadow_frame_buffers
            } else {
                &frame_buffers
            };
            for program in &mut pass.programs {
                let block = uniforms.block(device, &program.compiled.interface, &custom);
                program.bind_uniforms(device, block, frames);
            }
        }
        Self {
            passes,
            uniforms,
            stand_ins: StandIns::new(device, lightmap, noise.as_ref()),
            generation: None,
            turn: 0,
            frame_buffers,
            shadow_frame_buffers,
            empty_layout: layouts.empty,
            empty_group,
            terrain_layout: layouts.terrain,
            terrain_group,
            block_ids,
            block_id_count,
            albedo_layout: layouts.albedo,
            atlas_group,
            shadow_settings,
            shadow_casters,
            horizon,
            drawn_shadows: None,
            epoch: None,
            previous: None,
            frame_counter: 0,
            started: std::time::Instant::now(),
            last_prepare: None,
            custom,
            last_step,
            eye_brightness_smooth: None,
        }
    }

    /// Makes every program's sampler set over `textures` for their turn
    /// before the frame records, unless they are made: again only once the
    /// textures are, as after a resize, which also starts the `previous*`
    /// uniforms anew. The GPU is then done with the old sets, as the
    /// textures' remaking waited for it.
    pub fn bind_textures(
        &mut self,
        device: &rhi::backend::Device,
        textures: &Textures,
    ) -> Result<(), String> {
        self.turn = textures.turn();
        self.epoch = textures.epoch_now();
        if self.generation != Some(textures.generation()) {
            for program in self.passes.values_mut().flat_map(|p| &mut p.programs) {
                program.unbind(device);
            }
            self.generation = Some(textures.generation());
            self.previous = None;
        }
        for (name, pass) in &mut self.passes {
            for program in &mut pass.programs {
                if program.bound[self.turn].is_some() {
                    continue;
                }
                let lacks = || format!("pass `{name}` names a texture the graph lacks");
                let bindings = self
                    .stand_ins
                    .bindings(device, program, textures)
                    .ok_or_else(lacks)?;
                let own_pass = match pass.draw {
                    Some(Draw::Sky) => Some(OwnPass::new(program, textures).ok_or_else(lacks)?),
                    _ => None,
                };
                program.bound[self.turn] = Some(Bound {
                    samplers: device.create_bind_group(program.sampler_layout, &bindings),
                    own_pass,
                });
            }
        }
        Ok(())
    }

    /// Whether the next frame, over textures of [`Textures::epoch`] `epoch`
    /// with the eye at `eye` and its frustum's edges along `edges`, may read
    /// the shadow maps as they are.
    pub fn keeps_shadows(&self, epoch: Option<u64>, eye: DVec3, edges: [Vec3; 4]) -> bool {
        let Some(drawn) = (self.drawn_shadows).filter(|d| epoch.is_some() && d.epoch == epoch)
        else {
            return false;
        };
        drawn.at.elapsed() + self.since_last_frame() / 2 < SHADOW_INTERVAL
            && drawn.shadow_what_is_seen(eye, edges)
    }

    /// Whether the frame after this one is likely to be soon enough to read
    /// the shadow maps this one draws.
    pub fn may_keep_shadows(&self) -> bool {
        self.since_last_frame() * 3 / 2 < SHADOW_INTERVAL
    }

    fn since_last_frame(&self) -> Duration {
        self.last_prepare
            .map_or(Duration::ZERO, |last| last.elapsed())
    }

    /// `sunPathRotation`, which tilts the sky's sun and moon too.
    pub fn sun_path_rotation(&self) -> f32 {
        self.shadow_settings.sun_path_rotation
    }

    /// The light the last shadow pass drew from, `None` if the pack has no
    /// shadow pass.
    pub fn shadow_light(&self) -> Option<Light> {
        let drawn = self
            .drawn_shadows
            .filter(|_| !self.shadow_frame_buffers.is_empty())?;
        let ShadowMatrices {
            model_view,
            projection,
        } = drawn.matrices;
        Some(Light {
            // The shadow view looks away from the light.
            toward: model_view.row(2).truncate().normalize(),
            planes: Camera::planes_from_view_projection(projection * model_view),
            eye: drawn.camera,
        })
    }

    /// Fills the frame's uniforms for every program. A frame that reads the
    /// shadow maps an earlier one drew has `kept_shadows`.
    pub fn prepare(&mut self, frame: usize, data: &PackFrame, kept_shadows: bool) {
        let now = std::time::Instant::now();
        let current = Previous {
            view: data.view,
            projection: data.projection,
            camera: data.camera,
        };
        // As a unorm8, as the terrain's other shades are.
        let flat_shade = (data.world.cardinal_light.table().up * 255.0).round() / 255.0;
        let frame_uniform = |view: Mat4, projection: Mat4| FrameUniform {
            view: view.to_cols_array(),
            view_inverse: view.inverse().to_cols_array(),
            projection: projection.to_cols_array(),
            projection_inverse: projection.inverse().to_cols_array(),
            view_projection: (projection * view).to_cols_array(),
            eye: data.eye.extend(0.0).to_array(),
            anchor: data.anchor.extend(0).to_array(),
            atlas_size: [data.atlas_size as f32, data.atlas_size as f32, 0.0, 0.0],
            fog: [data.fog[0], data.fog[1], 0.0, 0.0],
            fog_color: data.fog_color.extend(1.0).to_array(),
            terrain: [flat_shade, self.block_id_count as f32, 0.0, 0.0],
        };
        self.frame_buffers[frame].write(bytemuck::bytes_of(&frame_uniform(
            data.view,
            data.projection,
        )));
        let shadow = match self.drawn_shadows {
            Some(drawn) if kept_shadows => drawn.seen_from(data.camera),
            _ => {
                let matrices = shadow_matrices(
                    &self.shadow_settings,
                    shadow_angle(data.sun_angle_degrees),
                    data.camera,
                );
                self.drawn_shadows = Some(DrawnShadows {
                    matrices,
                    camera: data.camera,
                    shadowed: data.shadowed,
                    at: now,
                    epoch: self.epoch,
                });
                matrices
            }
        };
        if let Some(buffer) = self.shadow_frame_buffers.get_mut(frame) {
            buffer.write(bytemuck::bytes_of(&frame_uniform(
                shadow.model_view,
                shadow.projection,
            )));
        }

        let frame_time = self
            .last_prepare
            .map_or(1.0 / 60.0, |last| (now - last).as_secs_f32());
        self.last_prepare = Some(now);
        // Iris's default `eyeBrightnessHalfLife`: a second each way.
        let eased = 0.5f32.powf(frame_time);
        let eye_brightness_smooth = match self.eye_brightness_smooth {
            Some(smooth) => {
                std::array::from_fn(|i| data.eye_light[i] + (smooth[i] - data.eye_light[i]) * eased)
            }
            None => data.eye_light,
        };
        self.eye_brightness_smooth = Some(eye_brightness_smooth);
        let values = UniformValues::new(
            data,
            self.previous.unwrap_or(current),
            shadow,
            self.sun_path_rotation(),
            data.extent,
            Timing {
                frame_counter: self.frame_counter,
                time_counter: self.started.elapsed().as_secs_f32() % 3600.0,
                frame_time,
            },
            eye_brightness_smooth,
        );
        self.uniforms.name_biomes(&data.world.biome_names);
        let biomes = &self.uniforms.biomes;
        let builtin = |name: &str| values.get(name).or_else(|| constant(name, biomes));
        self.custom.evaluate(&builtin, frame_time);
        self.uniforms.write(frame, &self.custom, &values);
        self.previous = Some(current);
        self.frame_counter = self.frame_counter.wrapping_add(1);
    }

    /// `program`'s pipelines and sets, unless its textures aren't bound.
    fn binding(&self, program: &Program, frame: usize) -> Option<PackBinding> {
        Some(PackBinding {
            pipeline: program.pipeline,
            variant: program.variant,
            sets: [
                program.uniform_sets[frame],
                program.bound[self.turn].as_ref()?.samplers,
                self.empty_group,
            ],
        })
    }

    /// Binds the program of geometry pass `name` into the render pass the
    /// executor opened for it.
    // TODO: Iris draws a geometry with no program, even through the fallback
    // chain, with its built-in fallback shader into colortex0.
    pub fn bind(
        &self,
        render: &mut rhi::backend::RenderPassEncoder,
        name: &str,
        frame: usize,
    ) -> Option<PackBinding> {
        let pass = self.passes.get(name)?;
        let binding = self.binding(pass.programs.first()?, frame)?;
        render.set_pipeline(&binding.pipeline);
        if pass.draw.map(source) == Some(Source::Terrain) {
            // Set 2, the quad records, goes with each buffer terrain draws.
            render.set_bind_groups(0, &binding.sets[..2]);
            render.set_bind_group(3, self.terrain_group);
        } else {
            render.set_bind_groups(0, &binding.sets);
        }
        Some(binding)
    }

    /// Draws `draws` through `gbuffers_skybasic` and `gbuffers_skytextured`,
    /// a render pass for each run of draws one program takes, over that
    /// program's targets alone. They are in their attachment uses, and what
    /// both programs sample is readable.
    pub fn draw_sky(
        &self,
        device: &rhi::backend::Device,
        encoder: &rhi::backend::CommandEncoder,
        frame: usize,
        sky: &SkyPipeline,
        draws: &[SkyDraw],
    ) {
        let Some(pass) = self.passes.get(Draw::Sky.name()) else {
            return;
        };
        for run in draws.chunk_by(|a, b| a.stage.textured() == b.stage.textured()) {
            let gbuffers = if run[0].stage.textured() {
                Gbuffers::SkyTextured
            } else {
                Gbuffers::SkyBasic
            };
            let program = pass.programs.iter().find(|p| p.fills.contains(&gbuffers));
            let Some((own_pass, binding)) =
                program.and_then(|p| Some((p.own_pass(self.turn)?, self.binding(p, frame)?)))
            else {
                continue;
            };
            let mut render = own_pass.begin(device, encoder);
            render.set_pipeline(&binding.pipeline);
            render.set_bind_groups(0, &binding.sets);
            for draw in run {
                let pipeline = binding.variant.filter(|_| draw.stage.overlay());
                render.set_pipeline(&pipeline.unwrap_or(binding.pipeline));
                sky.record(&render, draw, 3);
            }
            render.end();
        }
    }

    /// Draws full-screen pass `name` into the render pass the executor
    /// opened for it.
    pub fn draw_full_screen(
        &self,
        render: &mut rhi::backend::RenderPassEncoder,
        name: &str,
        frame: usize,
    ) {
        let program = self.passes.get(name).and_then(|p| p.programs.first());
        let Some(binding) = program.and_then(|p| self.binding(p, frame)) else {
            return;
        };
        let [uniforms, samplers, empty] = binding.sets;
        render.set_pipeline(&binding.pipeline);
        render.set_bind_groups(0, &[uniforms, samplers, empty, self.atlas_group]);
        render.draw(3, 1, 0, 0);
    }

    pub fn destroy(&mut self, device: &rhi::backend::Device) {
        destroy_passes(device, &mut self.passes);
        self.uniforms.destroy(device);
        self.stand_ins.destroy(device);
        util::destroy_buffers(device, &mut self.frame_buffers);
        util::destroy_buffers(device, &mut self.shadow_frame_buffers);
        self.empty_group.destroy(device);
        self.terrain_group.destroy(device);
        self.atlas_group.destroy(device);
        std::mem::take(&mut self.block_ids).destroy(device);
        self.empty_layout.destroy(device);
        self.terrain_layout.destroy(device);
        self.albedo_layout.destroy(device);
    }
}

/// `PommeFrame`'s buffer for each frame in flight.
fn create_frame_buffers(device: &rhi::backend::Device) -> Vec<rhi::backend::Buffer> {
    util::create_per_frame_host_buffers(
        device,
        size_of::<FrameUniform>() as u64,
        rhi::BufferUsages::UNIFORM,
        "pack_frame",
    )
}

/// The shadow pass's matrices.
#[derive(Clone, Copy)]
struct ShadowMatrices {
    model_view: Mat4,
    projection: Mat4,
}

/// How often the shadow maps are drawn again, at most: a frame sooner after
/// the last drawing reads them as they are. The sun turns a two-hundredth of
/// a degree in it, and what else moves casts its shadow a frame of a 60 Hz
/// screen late at worst.
const SHADOW_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 60);
/// How far the eye may be from where the shadow maps were drawn, in blocks,
/// for a frame to read them.
const KEPT_SHADOWS_REACH: f64 = 2.0;
/// How far around the camera's view the shadow maps have everything, in
/// blocks: [`KEPT_SHADOWS_REACH`], and what a pack may look up beside the
/// point it shades, to soften a shadow's edge or keep one off its caster.
const SHADOW_MARGIN: f32 = 6.0;
/// How far around the light's beam through the eye they have everything, in
/// blocks, seen or not. A pack may read the middle of the maps for the light
/// around the player: Complementary's light shafts do, 24 blocks out. Iris
/// has the like for `shadow.culling = reversed`, `voxelDistance` around the
/// player, 32 where a pack sets it.
const SHADOWS_AROUND_EYE: f32 = 32.0;

/// What a shadow pass has to draw from `light` for a camera that sees inside
/// the planes `view`.
pub fn shadow_casters(light: &Light, view: &[[f32; 4]; 6]) -> Casters {
    Casters {
        toward: light.toward,
        view: light.planes,
        beams: casters::beams(view, light.toward, SHADOW_MARGIN),
        around_eye: SHADOWS_AROUND_EYE,
    }
}

/// The shadow maps as a frame drew them.
#[derive(Clone, Copy)]
struct DrawnShadows {
    matrices: ShadowMatrices,
    /// The eye the matrices and `shadowed` are relative to.
    camera: DVec3,
    /// [`PackFrame::shadowed`].
    shadowed: [[f32; 4]; 6],
    at: std::time::Instant,
    /// The [`Textures::epoch`] they were drawn in.
    epoch: Option<u64>,
}

impl DrawnShadows {
    /// Whether the maps have the shadows in the view from `eye` of a frustum
    /// with its edges along `edges`.
    fn shadow_what_is_seen(&self, eye: DVec3, edges: [Vec3; 4]) -> bool {
        eye.distance_squared(self.camera) < KEPT_SHADOWS_REACH * KEPT_SHADOWS_REACH
            && self.shadowed.iter().all(|&[x, y, z, w]| {
                // The near and far planes bound no direction.
                w.abs() > 1e-3 || edges.iter().all(|e| e.dot(Vec3::new(x, y, z)) >= -1e-4)
            })
    }

    /// The matrices that take a point relative to `camera` to where the maps
    /// have it.
    fn seen_from(&self, camera: DVec3) -> ShadowMatrices {
        let moved = Mat4::from_translation((camera - self.camera).as_vec3());
        ShadowMatrices {
            model_view: self.matrices.model_view * moved,
            projection: self.matrices.projection,
        }
    }
}

/// Iris's `shadowAngle`: the sun's angle by day, the moon's by night, as a
/// fraction of a turn from sunrise.
fn shadow_angle(sun_angle_degrees: f32) -> f32 {
    let sun_angle = (sun_angle_degrees / 360.0 + 0.25).fract();
    if sun_angle <= 0.5 {
        sun_angle
    } else {
        sun_angle - 0.5
    }
}

/// Iris's `ShadowMatrices`: the world seen from the sun or moon, eye-relative,
/// snapped to `interval` blocks so the shadows don't crawl as the eye moves,
/// through an orthographic box `distance` blocks across each way.
fn shadow_matrices(settings: &ShadowSettings, shadow_angle: f32, camera: DVec3) -> ShadowMatrices {
    let sky = if shadow_angle < 0.25 {
        shadow_angle + 0.75
    } else {
        shadow_angle - 0.25
    };
    let mut model_view = Mat4::from_rotation_x(90f32.to_radians())
        * Mat4::from_rotation_z((-360.0 * sky).to_radians())
        * Mat4::from_rotation_x(settings.sun_path_rotation.to_radians());
    let interval = settings.interval;
    if interval != 0.0 {
        // Java's float `%`, which keeps the camera coordinate's sign.
        let offset = camera.as_vec3().map(|c| c % interval - interval / 2.0);
        model_view *= Mat4::from_translation(offset);
    }
    let d = settings.distance;
    // Iris's `ShadowMatrices.NEAR` and `FAR`.
    let projection = glam::camera::rh::proj::opengl::orthographic(-d, d, -d, d, -100.05, 156.0);
    ShadowMatrices {
        model_view,
        projection,
    }
}

/// A depth texture at the far plane, standing in for shadow maps: every
/// comparison passes, so nothing is in shadow.
fn create_far_depth(device: &rhi::backend::Device) -> rhi::backend::Texture {
    let texture = rhi::backend::Texture::new(
        device,
        &rhi::TextureDesc::new(
            "pack_far_depth",
            1,
            1,
            rhi::TextureFormat::Depth32Float,
            rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::COPY_DST,
        ),
    );
    let handle = texture.handle();
    device.submit(|encoder| {
        encoder.transition_textures(&[TextureTransition::color(
            handle,
            TextureUse::Undefined,
            TextureUse::DepthCopyDst,
        )]);
        encoder.clear_depth(handle, 1.0);
        encoder.transition_textures(&[TextureTransition::color(
            handle,
            TextureUse::DepthCopyDst,
            TextureUse::DepthRead,
        )]);
    });
    texture
}

fn create_white(device: &rhi::backend::Device) -> rhi::backend::Texture {
    util::create_sampled_texture(device, "pack_white", &[255; 4], 1, 1)
}

/// The frame counters the time uniforms read.
struct Timing {
    frame_counter: u32,
    /// `frameTimeCounter`: seconds since the pack loaded, wrapping hourly.
    time_counter: f32,
    /// Seconds since the last frame.
    frame_time: f32,
}

/// Last frame's camera, for the `previous*` uniforms.
#[derive(Clone, Copy)]
struct Previous {
    view: Mat4,
    projection: Mat4,
    camera: DVec3,
}

/// A frame's values for Iris's uniforms, by name.
struct UniformValues(BTreeMap<&'static str, Value>);

/// The uniform blocks of a pack's programs. What a program declares is
/// looked up once, when the pack loads, and programs that declare the same
/// share a block: one include with every uniform makes them all alike.
#[derive(Default)]
struct Uniforms {
    /// Every uniform some program declares, once.
    named: Vec<Named>,
    blocks: Vec<Block>,
    /// Each biome's id by the upper-case path of its name, for `BIOME_*`,
    /// and the names they came from.
    biomes: HashMap<String, i32>,
    biome_names: Arc<[String]>,
    /// Scratch for a block's bytes.
    bytes: Vec<u8>,
}

struct Named {
    name: String,
    /// Its place among the pack's custom uniforms, which come before the
    /// built-in ones.
    custom: Option<usize>,
    value: Option<Value>,
}

/// One std140 layout of uniforms and its buffer for each frame in flight.
struct Block {
    layout: Vec<Uniform>,
    size: u32,
    /// The place in [`Uniforms::named`] of each of `layout`.
    named: Vec<usize>,
    buffers: Vec<rhi::backend::Buffer>,
}

impl Uniforms {
    /// The block of `interface`'s uniforms, made if no program had it.
    fn block(
        &mut self,
        device: &rhi::backend::Device,
        interface: &Translated,
        custom: &CustomUniforms,
    ) -> &Block {
        let (layout, size) = (&interface.uniforms, interface.uniform_size);
        let known = self
            .blocks
            .iter()
            .position(|b| b.size == size && b.layout == *layout);
        let index = known.unwrap_or_else(|| {
            let named = layout.iter().map(|u| self.name(&u.name, custom)).collect();
            self.blocks.push(Block {
                layout: layout.clone(),
                size,
                named,
                buffers: util::create_per_frame_host_buffers(
                    device,
                    u64::from(size),
                    rhi::BufferUsages::UNIFORM,
                    "pack_uniforms",
                ),
            });
            self.blocks.len() - 1
        });
        &self.blocks[index]
    }

    /// The place of uniform `name` in [`Self::named`].
    fn name(&mut self, name: &str, custom: &CustomUniforms) -> usize {
        let known = self.named.iter().position(|n| n.name == name);
        known.unwrap_or_else(|| {
            self.named.push(Named {
                name: name.to_owned(),
                custom: custom.place(name),
                value: None,
            });
            self.named.len() - 1
        })
    }

    fn name_biomes(&mut self, names: &Arc<[String]>) {
        if Arc::ptr_eq(&self.biome_names, names) {
            return;
        }
        self.biomes.clear();
        for (id, name) in names.iter().enumerate() {
            let path = name.rsplit(':').next().unwrap_or(name);
            // The first of two namespaces' same path.
            self.biomes
                .entry(path.to_ascii_uppercase())
                .or_insert(id as i32);
        }
        self.biome_names = Arc::clone(names);
    }

    /// Writes every block for `frame`: the pack's custom uniforms, then
    /// the built-in `values`. A uniform neither has reads zero.
    fn write(&mut self, frame: usize, custom: &CustomUniforms, values: &UniformValues) {
        for named in &mut self.named {
            named.value = match named.custom {
                Some(place) => custom.value(place),
                None => values
                    .get(&named.name)
                    .or_else(|| constant(&named.name, &self.biomes)),
            };
        }
        for block in &mut self.blocks {
            self.bytes.clear();
            self.bytes.resize(block.size as usize, 0);
            for (uniform, &named) in block.layout.iter().zip(&block.named) {
                if let Some(value) = self.named[named].value {
                    write_uniform(&mut self.bytes, uniform, value);
                }
            }
            block.buffers[frame].write(&self.bytes);
        }
    }

    fn destroy(&mut self, device: &rhi::backend::Device) {
        for block in &mut self.blocks {
            util::destroy_buffers(device, &mut block.buffers);
        }
    }
}

/// Writes `value` where `uniform` is in the std140 block `bytes`, unless
/// their types don't fit.
fn write_uniform(bytes: &mut [u8], uniform: &Uniform, value: Value) {
    let mut put = |data: &[u8]| {
        let at = uniform.offset as usize;
        let end = (at + data.len()).min(bytes.len());
        bytes[at..end].copy_from_slice(&data[..end - at]);
    };
    if let (UniformType::Mat4, Value::Mat4(m)) = (uniform.ty, value) {
        put(bytemuck::cast_slice(&m.to_cols_array()));
        return;
    }
    let Some((components, _)) = value.components() else {
        return;
    };
    let floats = components.to_array();
    let ints = floats.map(|v| v as i32);
    match uniform.ty {
        UniformType::Float => put(&value.as_f32().to_le_bytes()),
        UniformType::Int | UniformType::UInt | UniformType::Bool => {
            put(&value.as_i32().to_le_bytes());
        }
        UniformType::Vec2 => put(bytemuck::cast_slice(&floats[..2])),
        UniformType::Vec3 => put(bytemuck::cast_slice(&floats[..3])),
        UniformType::Vec4 => put(bytemuck::cast_slice(&floats)),
        UniformType::IVec2 => put(bytemuck::cast_slice(&ints[..2])),
        UniformType::IVec3 => put(bytemuck::cast_slice(&ints[..3])),
        UniformType::IVec4 => put(bytemuck::cast_slice(&ints)),
        UniformType::Mat2 | UniformType::Mat3 | UniformType::Mat4 => {}
    }
}

/// One of Iris's named constants: a biome's id in `biomes`, a precipitation
/// or a biome category.
fn constant(name: &str, biomes: &HashMap<String, i32>) -> Option<Value> {
    if let Some(biome) = name.strip_prefix("BIOME_") {
        return biomes.get(biome).copied().map(Value::Int);
    }
    CONSTANTS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| Value::Int(*v))
}

/// Iris's precipitation and biome-category constants.
const CONSTANTS: &[(&str, i32)] = &[
    ("PPT_NONE", 0),
    ("PPT_RAIN", 1),
    ("PPT_SNOW", 2),
    ("CAT_NONE", 0),
    ("CAT_TAIGA", 1),
    ("CAT_EXTREME_HILLS", 2),
    ("CAT_JUNGLE", 3),
    ("CAT_MESA", 4),
    ("CAT_PLAINS", 5),
    ("CAT_SAVANNA", 6),
    ("CAT_ICY", 7),
    ("CAT_THE_END", 8),
    ("CAT_BEACH", 9),
    ("CAT_FOREST", 10),
    ("CAT_OCEAN", 11),
    ("CAT_DESERT", 12),
    ("CAT_RIVER", 13),
    ("CAT_SWAMP", 14),
    ("CAT_MUSHROOM", 15),
    ("CAT_NETHER", 16),
    ("CAT_MOUNTAIN", 17),
    ("CAT_UNDERGROUND", 18),
];

impl UniformValues {
    fn new(
        data: &PackFrame,
        previous: Previous,
        shadow: ShadowMatrices,
        sun_path_rotation: f32,
        extent: rhi::Extent,
        timing: Timing,
        eye_brightness_smooth: [f32; 2],
    ) -> Self {
        let sky_angle = data.sun_angle_degrees / 360.0;
        // Iris's `CelestialUniforms`: the sun 100 blocks up the celestial
        // rotation, in view space.
        let celestial = celestial_pose(data.sun_angle_degrees, sun_path_rotation);
        let sun = (data.view * celestial * Vec4::new(0.0, 100.0, 0.0, 0.0)).truncate();
        let moon = (data.view * celestial * Vec4::new(0.0, -100.0, 0.0, 0.0)).truncate();
        let up = (data.view * Vec4::new(0.0, 100.0, 0.0, 0.0)).truncate();
        let sun_angle = (sky_angle + 0.25).fract();
        let day = sun_angle <= 0.5;
        let camera = data.camera;
        let camera_fract = (camera - camera.floor()).as_vec3();
        let previous_fract = (previous.camera - previous.camera.floor()).as_vec3();
        let (w, h) = (extent.width as f32, extent.height as f32);
        let mut values = BTreeMap::new();
        let mut set = |name: &'static str, value| {
            values.insert(name, value);
        };
        set("gbufferModelView", Value::Mat4(data.view));
        set("gbufferModelViewInverse", Value::Mat4(data.view.inverse()));
        set("gbufferProjection", Value::Mat4(data.projection));
        set(
            "gbufferProjectionInverse",
            Value::Mat4(data.projection.inverse()),
        );
        set("gbufferPreviousModelView", Value::Mat4(previous.view));
        set(
            "gbufferPreviousProjection",
            Value::Mat4(previous.projection),
        );
        set("cameraPosition", Value::Vec3(camera.as_vec3()));
        set("cameraPositionFract", Value::Vec3(camera_fract));
        set("cameraPositionInt", Value::Vec3(camera.floor().as_vec3()));
        set(
            "previousCameraPosition",
            Value::Vec3(previous.camera.as_vec3()),
        );
        set("previousCameraPositionFract", Value::Vec3(previous_fract));
        set("sunPosition", Value::Vec3(sun));
        set("moonPosition", Value::Vec3(moon));
        set(
            "shadowLightPosition",
            Value::Vec3(if day { sun } else { moon }),
        );
        set("upPosition", Value::Vec3(up));
        set("sunAngle", Value::Float(sun_angle));
        set(
            "shadowAngle",
            Value::Float(shadow_angle(data.sun_angle_degrees)),
        );
        set("worldTime", Value::Int((data.day_time % 24000) as i32));
        set("worldDay", Value::Int((data.day_time / 24000) as i32));
        set("moonPhase", Value::Int(i32::from(data.moon_phase)));
        set(
            "frameCounter",
            Value::Int((timing.frame_counter % 720_720) as i32),
        );
        set("frameTimeCounter", Value::Float(timing.time_counter));
        set("frameTime", Value::Float(timing.frame_time));
        set("rainStrength", Value::Float(data.rain));
        set("wetness", Value::Float(data.rain));
        set("viewWidth", Value::Float(w));
        set("viewHeight", Value::Float(h));
        set("aspectRatio", Value::Float(w / h.max(1.0)));
        set("near", Value::Float(data.near));
        set("far", Value::Float(data.far));
        set("fogColor", Value::Vec3(data.fog_color));
        set("skyColor", Value::Vec3(data.sky_color));
        set("cloudHeight", Value::Float(data.cloud_height));
        set("fogStart", Value::Float(data.fog[0]));
        set("fogEnd", Value::Float(data.fog[1]));
        set(
            "eyeBrightness",
            Value::IVec2(IVec2::from_array(data.eye_light.map(|l| l as i32))),
        );
        set(
            "eyeBrightnessSmooth",
            Value::IVec2(IVec2::from_array(
                eye_brightness_smooth.map(|l| l.round() as i32),
            )),
        );
        set("isEyeInWater", Value::Int(i32::from(data.eye_in_water)));
        set("blindness", Value::Float(data.world.blindness));
        set("eyeAltitude", Value::Float(camera.y as f32));
        set("biome", Value::Int(data.world.biome));
        // TODO: Iris's biome categories, from the biome tags.
        set("biome_category", Value::Int(0));
        set("biome_precipitation", Value::Int(data.world.precipitation));
        set("temperature", Value::Float(data.world.temperature));
        set("rainfall", Value::Float(data.world.rainfall));
        set("darknessFactor", Value::Float(0.0));
        set("nightVision", Value::Float(0.0));
        set("screenBrightness", Value::Float(data.screen_brightness));
        set("heldBlockLightValue", Value::Int(0));
        set("heldBlockLightValue2", Value::Int(0));
        set(
            "atlasSize",
            Value::IVec2(IVec2::splat(data.atlas_size as i32)),
        );
        set("gtexture", Value::Int(0));
        set("shadowModelView", Value::Mat4(shadow.model_view));
        set(
            "shadowModelViewInverse",
            Value::Mat4(shadow.model_view.inverse()),
        );
        set("shadowProjection", Value::Mat4(shadow.projection));
        set(
            "shadowProjectionInverse",
            Value::Mat4(shadow.projection.inverse()),
        );
        Self(values)
    }

    /// A built-in uniform, by name.
    fn get(&self, name: &str) -> Option<Value> {
        self.0.get(name).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::environment::EnvAttributes;

    fn close(a: Vec3, b: Vec3) {
        assert!(a.abs_diff_eq(b, 1e-4), "{a} != {b}");
    }

    #[test]
    fn shadow_casters_follow_the_properties() {
        let casters = |properties| ShadowCasters::read(&ShaderPack::for_test(&[], properties));
        let iris = casters(&[]);
        assert!(iris.casts(PackShadow::Entity) && iris.casts(PackShadow::FirstPersonPlayer));
        assert!(!iris.casts(PackShadow::Spectator));

        let player = casters(&[("shadowEntities", "false"), ("shadowPlayer", "true")]);
        assert!(!player.casts(PackShadow::Entity) && player.casts(PackShadow::Player));
        let none = casters(&[("shadowEntities", "false")]);
        assert!(!none.casts(PackShadow::Entity) && !none.casts(PackShadow::Player));
    }

    #[test]
    fn kept_shadows_find_each_point_where_it_was_drawn() {
        let settings = ShadowSettings::default();
        let camera = DVec3::new(1031.3, 71.62, -88.9);
        let drawn = DrawnShadows {
            matrices: shadow_matrices(&settings, 0.1, camera),
            camera,
            shadowed: [[0.0; 4]; 6],
            at: std::time::Instant::now(),
            epoch: Some(0),
        };
        let point = camera + DVec3::new(12.0, -3.0, 40.0);
        let place = |m: ShadowMatrices, eye: DVec3| {
            (m.projection * m.model_view).project_point3((point - eye).as_vec3())
        };
        let moved = camera + DVec3::new(0.4, -0.1, 3.0);
        close(
            place(drawn.seen_from(moved), moved),
            place(drawn.matrices, camera),
        );
    }

    #[test]
    fn shadow_maps_are_kept_for_what_they_were_drawn_for() {
        let seen = |fov: f32, yaw: f32| {
            glam::camera::rh::proj::directx::perspective(fov, 1.6, 0.05, 500.0)
                * Mat4::from_rotation_y(yaw)
        };
        let camera = DVec3::new(1031.3, 71.62, -88.9);
        let drawn = DrawnShadows {
            matrices: shadow_matrices(&ShadowSettings::default(), 0.1, camera),
            camera,
            shadowed: Camera::planes_from_view_projection(seen(1.4, 0.0)),
            at: std::time::Instant::now(),
            epoch: Some(0),
        };
        let edges = |yaw: f32| {
            let to_world = seen(1.2, yaw).inverse();
            [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
                .map(|(x, y)| to_world.project_point3(Vec3::new(x, y, 1.0)).normalize())
        };
        assert!(drawn.shadow_what_is_seen(camera, edges(0.0)));
        assert!(drawn.shadow_what_is_seen(camera + DVec3::X, edges(0.05)));
        assert!(!drawn.shadow_what_is_seen(camera, edges(0.3)));
        assert!(!drawn.shadow_what_is_seen(camera + DVec3::X * 3.0, edges(0.0)));
    }

    #[test]
    fn cloud_height_is_the_dimensions() {
        let cloud_height = |attributes: EnvAttributes| {
            let data = PackFrame {
                extent: rhi::Extent {
                    width: 1,
                    height: 1,
                },
                view: Mat4::IDENTITY,
                projection: Mat4::IDENTITY,
                camera: DVec3::ZERO,
                eye: Vec3::ZERO,
                anchor: IVec3::ZERO,
                day_time: 0,
                sun_angle_degrees: 0.0,
                moon_phase: 0,
                rain: 0.0,
                fog_color: Vec3::ZERO,
                sky_color: Vec3::ZERO,
                cloud_height: attributes.cloud_height,
                fog: [0.0, 1.0],
                near: 0.05,
                far: 256.0,
                shadowed: [[0.0; 4]; 6],
                eye_light: [0.0; 2],
                eye_in_water: false,
                screen_brightness: 0.5,
                atlas_size: 1,
                world: PackWorld::default(),
            };
            let previous = Previous {
                view: data.view,
                projection: data.projection,
                camera: data.camera,
            };
            let shadow = shadow_matrices(&ShadowSettings::default(), 0.25, data.camera);
            let timing = Timing {
                frame_counter: 0,
                time_counter: 0.0,
                frame_time: 0.0,
            };
            UniformValues::new(&data, previous, shadow, 0.0, data.extent, timing, [0.0; 2])
                .get("cloudHeight")
        };
        let default = EnvAttributes::default();
        assert_eq!(cloud_height(default), Some(Value::Float(192.33)));
        let raised = EnvAttributes {
            cloud_height: 256.0,
            ..default
        };
        assert_eq!(cloud_height(raised), Some(Value::Float(256.0)));
    }

    #[test]
    fn noon_shadows_look_straight_down() {
        let settings = ShadowSettings {
            interval: 0.0,
            ..ShadowSettings::default()
        };
        let noon = shadow_angle(0.0);
        assert_eq!(noon, 0.25);
        let m = shadow_matrices(&settings, noon, DVec3::ZERO);
        // Up faces the light, along the view's +z.
        close(m.model_view.transform_vector3(Vec3::Y), Vec3::Z);
        close(
            m.projection
                .project_point3(Vec3::new(settings.distance, 0.0, 0.0)),
            Vec3::new(1.0, 0.0, m.projection.project_point3(Vec3::ZERO).z),
        );
        // Night swaps in the moon, half a turn round.
        assert_eq!(shadow_angle(180.0), 0.25);
    }

    #[test]
    fn shadows_snap_to_the_interval() {
        let settings = ShadowSettings::default();
        let m = shadow_matrices(&settings, 0.25, DVec3::new(5.3, 0.0, -0.5));
        // Java's `%` keeps the sign: (5.3 % 2 - 1, 0 % 2 - 1, -0.5 % 2 - 1).
        let offset = Vec3::new(0.3, -1.0, -1.5);
        close(
            m.model_view.transform_point3(Vec3::ZERO),
            Mat4::from_rotation_x(90f32.to_radians()).transform_point3(offset),
        );
    }
}
