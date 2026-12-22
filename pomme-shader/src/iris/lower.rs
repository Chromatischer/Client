//! An Iris pack's world frame lowered into the frame graph IR, so the graph
//! compiler checks its pass order, resource lifetimes and barriers as it
//! does the vanilla frame's and native packs'.
//!
//! The client joins the graph to its world frame and its executor runs it.
//! [`Lowered::passes`] says what each engine pass draws with, for the
//! engine to build pipelines and bind textures from:
//!
//! - Each `colortex` buffer the programs use is two textures, `colortexN` and
//!   `colortexN.alt`. A full-screen pass reads the copy that is current and
//!   writes the other, then the two flip; geometry passes draw into the current
//!   one. The flips are worked out here, so every frame starts from
//!   `colortexN`, and a buffer that keeps its contents (`colortexNClear =
//!   false`) and ends the frame flipped is copied back.
//! - `depthtex0` is what the geometry passes draw into; `depthtex1` is its copy
//!   before translucent geometry. The shadow pass has `shadowtex0`,
//!   `shadowtex1` and its `shadowcolor` buffers.
//! - Buffers are cleared at the start of each frame, both copies, unless the
//!   pack keeps them, in passes that draw nothing (`iris:clear`). `colortex0`
//!   clears to the engine's fog color by default. [`super::optimize`] then
//!   takes out the clears and copies no pixel depends on.
//! - Geometry programs, the full-screen programs and `final` are engine passes
//!   (`iris:terrain`, `iris:composite1`...) with the accesses their samplers
//!   and draw buffers make. The engine binds what else they sample (the atlas,
//!   lightmap, noise and white stand-ins), which never changes within a frame.
//! - A geometry program that samples a texture its pass draws into reads a copy
//!   taken just before the pass (W1310): Vulkan forbids the loop.
//!
//! Iris features the renderer doesn't draw yet are warnings (W1503), so a
//! pack's report says what of it is honored.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

use regex::Regex;

use super::alpha_test::AlphaTest;
use super::directives::{
    BufferSettings, ShadowSettings, TargetSettings, buffer_index, shadow_buffer_index,
};
use super::glsl::compile::CompileError;
use super::glsl::translate::TranslateError;
use super::include::IncludeError;
use super::noise::{DEFAULT_SIDE, NoiseTexture};
use super::optimize::{self, CLEAR};
use super::prelude::Geometry;
use super::programs::{Gbuffers, Stage};
use super::{CompiledProgram, PackError, ProgramText, ShaderPack};
use crate::diagnostic::{self, Diagnostic, Span};
use crate::graph::{self, CompiledGraph};
use crate::ir::*;

/// The engine image `final` draws into, as the vanilla graph names it.
pub const SWAPCHAIN: &str = "swapchain";

/// The `colortex` buffers the renderer has: `colortex0` to `colortex31`.
const BUFFERS: u32 = 32;
/// The `shadowcolor` buffers Iris has: `shadowcolor0` to `shadowcolor7`.
const SHADOW_BUFFERS: u32 = 8;
/// The most buffers one program draws into, as OpenGL guarantees.
const MAX_DRAW_BUFFERS: usize = 8;

/// An Iris pack's frame, lowered and compiled.
#[derive(Clone, Debug)]
pub struct Lowered {
    pub graph: FrameGraph,
    pub compiled: CompiledGraph,
    /// [`Self::graph`] for a frame that reads the shadow maps an earlier one
    /// drew, if the pack has any.
    pub kept_shadows: Option<FrameGraph>,
    /// What the renderer ignores of the pack, and the copies it reads.
    pub warnings: Vec<Diagnostic>,
    /// The engine passes that draw, in order: every one but `iris:clear`.
    pub passes: Vec<ProgramPass>,
    /// The pack's shadow settings, with a shadow pass or not: the sun's path
    /// tilts by one.
    pub shadow: ShadowSettings,
    /// What `noisetex` reads, if a program samples it.
    pub noise: Option<NoiseTexture>,
}

/// What one engine pass of the graph draws with.
#[derive(Clone, Debug)]
pub struct ProgramPass {
    /// The engine pass's name, such as `iris:terrain`, which no other pass
    /// has.
    pub engine: String,
    /// The geometry it draws; `None` for one full-screen triangle.
    pub draw: Option<Draw>,
    /// One program; the sky has up to two.
    pub programs: Vec<PassProgram>,
}

/// A program and what of the graph it touches in one pass.
#[derive(Clone, Debug)]
pub struct PassProgram {
    /// Shared by the passes that draw with the same program.
    pub compiled: Arc<CompiledProgram>,
    /// The program with the alpha test of terrain's cutout layer, unless the
    /// solid layer's, in `compiled`, is the same.
    pub cutout: Option<Arc<CompiledProgram>>,
    /// The `gbuffers_*` programs of its pass it stands for: both of the
    /// sky's if the pack has one program for them.
    pub fills: Vec<Gbuffers>,
    /// What its outputs draw into, in output order.
    pub color: Vec<ResourceId>,
    pub depth: Option<ResourceId>,
    /// What each of the interface's samplers reads, in its order; `None` for
    /// one no stage samples, or that reads something of the engine's.
    pub samplers: Vec<Option<SampledResource>>,
}

/// A graph resource as a sampler reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampledResource {
    pub resource: ResourceId,
    /// Without filtering.
    pub nearest: bool,
}

/// What the device a pack is lowered for can do.
#[derive(Clone, Copy)]
pub struct Limits<'a> {
    /// The widest texture of a format; shadow maps shrink to it.
    pub texture_size: &'a dyn Fn(Format) -> u32,
    /// The most samplers a program can have.
    pub samplers: u32,
}

impl Limits<'static> {
    pub const NONE: Self = Self {
        texture_size: &|_| u32::MAX,
        samplers: u32::MAX,
    };
}

/// The final pass, whatever its program's path.
pub const FINAL: &str = "iris:final";

/// Lowers `pack`'s frame in `dimension` (e.g. `minecraft:overworld`), or says
/// everything wrong with it, warnings included, sorted by place in the pack.
pub fn lower(pack: &ShaderPack, dimension: &str) -> Result<Lowered, Vec<Diagnostic>> {
    lower_for(pack, dimension, Limits::NONE, &AtomicBool::new(false))
}

/// [`lower`] for a device with `limits`. It stops early, with no findings
/// that mean anything, once `cancel` is set.
pub fn lower_for(
    pack: &ShaderPack,
    dimension: &str,
    limits: Limits<'_>,
    cancel: &AtomicBool,
) -> Result<Lowered, Vec<Diagnostic>> {
    let mut l = Lowering::new(pack, dimension, limits, cancel);
    let programs = l.programs();
    if l.cancelled() {
        return Err(Vec::new());
    }
    l.warn_ignored(&programs);
    l.resources(&programs);
    let noise = l.noise(&programs);
    l.frame(&programs);
    let mut spans = std::mem::take(&mut l.spans);
    optimize::optimize(&mut l.graph, &mut l.passes, &mut spans);
    let kept_shadows = optimize::keep_shadows(&mut l.graph);
    let compiled = graph::compile_located(&l.graph, &|i| spans.get(i).cloned().flatten());
    let mut findings = l.diagnostics;
    let compiled = match compiled {
        Ok(compiled) => Some(compiled),
        Err(mut errors) => {
            findings.append(&mut errors);
            None
        }
    };
    diagnostic::sort(&mut findings);
    match compiled {
        Some(compiled) if findings.iter().all(Diagnostic::is_warning) => Ok(Lowered {
            graph: l.graph,
            compiled,
            kept_shadows,
            warnings: findings,
            passes: l.passes,
            shadow: l.settings.shadow,
            noise,
        }),
        _ => Err(findings),
    }
}

/// The rustc-style form of `diagnostics`, quoting the pack's lines.
pub fn render(diagnostics: &[Diagnostic], pack: &ShaderPack) -> String {
    let files: BTreeMap<String, String> = diagnostics
        .iter()
        .flat_map(|d| {
            d.span
                .as_deref()
                .into_iter()
                .chain(d.notes.iter().filter_map(|n| n.span.as_ref()))
        })
        .filter_map(|s| {
            let text = pack.read(s.file.strip_prefix("shaders/")?)?;
            Some((s.file.clone(), text))
        })
        .collect();
    diagnostics
        .iter()
        .map(|d| d.render(&files))
        .collect::<Vec<_>>()
        .join("\n")
}

/// What one engine pass of the world draws, in the renderer's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    /// The `shadow` program over solid and cutout terrain.
    ShadowTerrain,
    /// `shadow_entities`, or `shadow`.
    ShadowEntities,
    /// `shadow_block`, or `shadow`.
    ShadowBlockEntities,
    /// The `shadow` program over translucent terrain.
    ShadowWater,
    /// The sky: runs of `gbuffers_skybasic` and `gbuffers_skytextured`
    /// draws, interleaved as the sky's layers come. The pass declares both
    /// programs' targets and reads, so the executor must record it on the
    /// command encoder, each run in a render pass over its own program's
    /// buffers, not as one render pass over them all.
    Sky,
    Terrain,
    Entities,
    BlockEntities,
    /// The translucent entity layers.
    EntitiesTranslucent,
    /// Emissive eye layers.
    EntityEyes,
    /// Swirling entity layers, through `gbuffers_entities`.
    EntitiesSwirl,
    Particles,
    Water,
    ParticlesTranslucent,
}

impl Draw {
    /// Every draw, in the renderer's order.
    pub const ALL: [Self; 14] = [
        Self::ShadowTerrain,
        Self::ShadowEntities,
        Self::ShadowBlockEntities,
        Self::ShadowWater,
        Self::Sky,
        Self::Terrain,
        Self::Entities,
        Self::BlockEntities,
        Self::EntitiesTranslucent,
        Self::EntityEyes,
        Self::EntitiesSwirl,
        Self::Particles,
        Self::Water,
        Self::ParticlesTranslucent,
    ];

    /// The engine pass's name.
    pub fn name(self) -> &'static str {
        match self {
            Self::ShadowTerrain => "iris:shadow_terrain",
            Self::ShadowEntities => "iris:shadow_entities",
            Self::ShadowBlockEntities => "iris:shadow_block_entities",
            Self::ShadowWater => "iris:shadow_water",
            Self::Sky => "iris:sky",
            Self::Terrain => "iris:terrain",
            Self::Entities => "iris:entities",
            Self::BlockEntities => "iris:block_entities",
            Self::EntitiesTranslucent => "iris:entities_translucent",
            Self::EntityEyes => "iris:entity_eyes",
            Self::EntitiesSwirl => "iris:entities_swirl",
            Self::Particles => "iris:particles",
            Self::Water => "iris:water",
            Self::ParticlesTranslucent => "iris:particles_translucent",
        }
    }

    /// Whether it draws into the shadow maps.
    pub fn shadow(self) -> bool {
        self != self.cast()
    }

    /// What a shadow draw casts: the camera's draw of the same geometry.
    pub fn cast(self) -> Self {
        match self {
            Self::ShadowTerrain => Self::Terrain,
            Self::ShadowEntities => Self::Entities,
            Self::ShadowBlockEntities => Self::BlockEntities,
            Self::ShadowWater => Self::Water,
            other => other,
        }
    }

    /// The camera draw's programs, before their fallbacks.
    fn gbuffers(self) -> &'static [Gbuffers] {
        match self.cast() {
            Self::Sky => &[Gbuffers::SkyBasic, Gbuffers::SkyTextured],
            Self::Terrain => &[Gbuffers::Terrain],
            Self::Entities | Self::EntitiesSwirl => &[Gbuffers::Entities],
            Self::BlockEntities => &[Gbuffers::Block],
            Self::EntitiesTranslucent => &[Gbuffers::EntitiesTrans],
            Self::EntityEyes => &[Gbuffers::SpiderEyes],
            Self::Particles => &[Gbuffers::Particles],
            Self::Water => &[Gbuffers::Water],
            Self::ParticlesTranslucent => &[Gbuffers::ParticlesTrans],
            _ => unreachable!("shadow draws cast camera ones"),
        }
    }

    /// Iris's alpha test (`ShaderKey`) for the vanilla render type it draws,
    /// the solid layer's for terrain.
    fn alpha_test(self) -> AlphaTest {
        match self {
            Self::ShadowTerrain | Self::Terrain | Self::Sky => AlphaTest::OFF,
            Self::EntityEyes | Self::Water => AlphaTest::NON_ZERO,
            _ => AlphaTest::ONE_TENTH,
        }
    }

    /// [`Draw::alpha_test`] for terrain's cutout layer, a program of its own
    /// so that the solid layer keeps its early depth writes.
    fn cutout_alpha_test(self) -> Option<AlphaTest> {
        (self.cast() == Self::Terrain).then_some(AlphaTest::HALF)
    }

    /// Whether it writes the depth it tests: the sky and eyes don't.
    pub fn writes_depth(self) -> bool {
        !matches!(self, Self::Sky | Self::EntityEyes)
    }

    /// Whether it blends onto its targets.
    pub fn blends(self) -> bool {
        matches!(
            self,
            Self::Sky
                | Self::Water
                | Self::ShadowWater
                | Self::EntitiesTranslucent
                | Self::EntityEyes
                | Self::EntitiesSwirl
                | Self::ParticlesTranslucent
        )
    }
}

/// A program compiled as the renderer compiles it, and where its findings
/// point.
struct Program {
    compiled: Arc<CompiledProgram>,
    cutout: Option<Arc<CompiledProgram>>,
    fills: Vec<Gbuffers>,
    span: Span,
    /// Its draw buffers, checked: the directive's, else one per
    /// `gl_FragData` output.
    buffers: Vec<u8>,
}

impl Program {
    fn path(&self) -> &str {
        &self.compiled.path
    }
}

/// What a program's draw buffers name.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Targets {
    Colortex,
    Shadowcolor,
    /// `final`, which draws into the swapchain image whatever it names.
    Swapchain,
}

/// Every program the renderer draws with in one dimension.
#[derive(Default)]
struct Programs {
    /// Geometry draws in order, each with its programs.
    geometry: Vec<(Draw, Vec<Program>)>,
    /// `prepare*`, `deferred*` and `composite*`, by [`Stage`].
    full_screen: [Vec<Program>; 3],
    last: Option<Program>,
}

impl Programs {
    fn all(&self) -> impl Iterator<Item = (Option<Draw>, &Program)> {
        let geometry = self
            .geometry
            .iter()
            .flat_map(|(d, ps)| ps.iter().map(move |p| (Some(*d), p)));
        let full_screen = self
            .full_screen
            .iter()
            .flatten()
            .chain(&self.last)
            .map(|p| (None, p));
        geometry.chain(full_screen)
    }

    fn shadow(&self) -> bool {
        self.geometry.iter().any(|(d, _)| d.shadow())
    }
}

/// What a buffer holds when a frame starts.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Clear {
    /// Last frame's contents.
    Keep,
    /// The fog color: Iris's default for `colortex0`.
    Fog,
    Color([f32; 4]),
}

impl Clear {
    /// `index`'s clear in `settings`, `default` unless they keep or color it.
    fn of(settings: &BufferSettings, index: u8, default: Self) -> Self {
        if settings.no_clear.contains(&index) {
            Self::Keep
        } else {
            settings
                .clear_colors
                .get(&index)
                .map_or(default, |&c| Self::Color(c))
        }
    }

    fn lifetime(self) -> Lifetime {
        match self {
            Self::Keep => Lifetime::External,
            _ => Lifetime::Transient,
        }
    }
}

/// A colortex buffer's two copies.
#[derive(Clone, Copy)]
struct Pair {
    main: ResourceId,
    alt: ResourceId,
}

type CompiledKey = (String, Geometry, AlphaTest, Option<Arc<CompiledProgram>>);

struct Lowering<'a> {
    pack: &'a ShaderPack,
    dimension: &'a str,
    limits: Limits<'a>,
    cancel: &'a AtomicBool,
    diagnostics: Vec<Diagnostic>,
    graph: FrameGraph,
    passes: Vec<ProgramPass>,
    /// The programs compiled so far, or failed to, by path, geometry and
    /// alpha test: one fallback program can fill several slots.
    compiled: Vec<CompiledKey>,
    /// Where each pass is declared, by index.
    spans: Vec<Option<Span>>,
    settings: TargetSettings,
    colortex: BTreeMap<u8, Pair>,
    shadowcolor: BTreeMap<u8, ResourceId>,
    /// `depthtex0` and `depthtex1`.
    depth: [ResourceId; 2],
    /// `shadowtex0` and `shadowtex1`, with a shadow pass.
    shadow_depth: Option<[ResourceId; 2]>,
    swapchain: ResourceId,
    /// The colortex buffers whose current copy is `.alt`.
    flipped: BTreeSet<u8>,
    snapshots: BTreeMap<ResourceId, ResourceId>,
    /// Findings given once, by key.
    once: BTreeSet<String>,
    /// The programs the renderer reads, compiled or not, by path.
    read: BTreeSet<String>,
}

impl<'a> Lowering<'a> {
    fn new(
        pack: &'a ShaderPack,
        dimension: &'a str,
        limits: Limits<'a>,
        cancel: &'a AtomicBool,
    ) -> Self {
        Self {
            pack,
            dimension,
            limits,
            cancel,
            diagnostics: Vec::new(),
            passes: Vec::new(),
            compiled: Vec::new(),
            graph: FrameGraph {
                label: format!("iris {} {dimension}", pack.name),
                ..FrameGraph::default()
            },
            spans: Vec::new(),
            settings: TargetSettings::default(),
            colortex: BTreeMap::new(),
            shadowcolor: BTreeMap::new(),
            depth: [ResourceId(0); 2],
            shadow_depth: None,
            swapchain: ResourceId(0),
            flipped: BTreeSet::new(),
            snapshots: BTreeMap::new(),
            once: BTreeSet::new(),
            read: BTreeSet::new(),
        }
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    // --- programs --------------------------------------------------------

    /// Reads and compiles every program the renderer draws with, each
    /// failure a finding.
    fn programs(&mut self) -> Programs {
        let mut programs = Programs::default();
        let pack = self.pack;
        let casters = (
            pack.property_bool("shadowEntities", true) || pack.property_bool("shadowPlayer", false),
            pack.property_bool("shadowBlockEntities", true),
        );
        let draws = Draw::ALL.into_iter().filter(|d| match d {
            Draw::ShadowEntities => casters.0,
            // TODO: `shadowLightBlockEntities`, which keeps the
            // light-emitting ones with this off.
            Draw::ShadowBlockEntities => casters.1,
            _ => true,
        });
        for draw in draws {
            let mut list = Vec::new();
            for &gbuffers in draw.gbuffers() {
                let text = if draw.shadow() {
                    self.shadow_source(draw)
                } else {
                    self.found(pack.gbuffers(self.dimension, gbuffers))
                };
                let geometry = match draw {
                    Draw::ShadowWater => Geometry::ShadowWater,
                    _ => super::gbuffers_geometry(gbuffers),
                };
                let targets = if draw.shadow() {
                    Targets::Shadowcolor
                } else {
                    Targets::Colortex
                };
                let Some(text) = text else {
                    continue;
                };
                let cutout = draw
                    .cutout_alpha_test()
                    .and_then(|alpha| self.compiled(&text, geometry, alpha));
                let Some(mut p) = self.compile(text, geometry, draw.alpha_test(), targets) else {
                    continue;
                };
                p.cutout = cutout.filter(|c| !Arc::ptr_eq(c, &p.compiled));
                match list
                    .iter_mut()
                    .find(|q: &&mut Program| q.path() == p.path())
                {
                    Some(q) => q.fills.push(gbuffers),
                    None => {
                        p.fills.push(gbuffers);
                        list.push(p);
                    }
                }
            }
            if !list.is_empty() {
                programs.geometry.push((draw, list));
            }
        }
        for stage in Stage::ALL {
            for name in stage.names() {
                let text = self.found(pack.program(self.dimension, &name));
                if let Some(p) = text.and_then(|t| {
                    self.compile(t, Geometry::FullScreen, AlphaTest::OFF, Targets::Colortex)
                }) {
                    programs.full_screen[stage as usize].push(p);
                }
            }
        }
        let last = match pack.program(self.dimension, "final") {
            Ok(Some(text)) => Some(text),
            // Iris's own `final`, which shows colortex0.
            Ok(None) => Some(super::copy_program()),
            Err(e) => {
                self.pack_error(e);
                None
            }
        };
        programs.last =
            last.and_then(|t| self.compile(t, Geometry::Final, AlphaTest::OFF, Targets::Swapchain));
        programs
    }

    /// A shadow draw's program: its own, else `shadow`.
    fn shadow_source(&mut self, draw: Draw) -> Option<ProgramText> {
        let own = match draw {
            Draw::ShadowEntities => Some("shadow_entities"),
            Draw::ShadowBlockEntities => Some("shadow_block"),
            _ => None,
        };
        if let Some(name) = own
            && let Some(text) = self.found(self.pack.program(self.dimension, name))
        {
            return Some(text);
        }
        self.found(self.pack.program(self.dimension, "shadow"))
    }

    /// The program `result` read, its failure a finding.
    fn found(&mut self, result: Result<Option<ProgramText>, PackError>) -> Option<ProgramText> {
        result.unwrap_or_else(|e| {
            self.pack_error(e);
            None
        })
    }

    fn compile(
        &mut self,
        text: ProgramText,
        geometry: Geometry,
        alpha: AlphaTest,
        targets: Targets,
    ) -> Option<Program> {
        let span = file_start(&format!("shaders/{}.fsh", text.path));
        let compiled = self.compiled(&text, geometry, alpha)?;
        let buffers = self.checked_buffers(&compiled, &span, targets);
        self.check_samplers(&compiled, &span);
        Some(Program {
            compiled,
            cutout: None,
            fills: Vec::new(),
            span,
            buffers,
        })
    }

    /// `text` compiled, once however many passes draw with it; `None` if it
    /// failed, which is a finding, or the lowering is cancelled.
    fn compiled(
        &mut self,
        text: &ProgramText,
        geometry: Geometry,
        alpha: AlphaTest,
    ) -> Option<Arc<CompiledProgram>> {
        let alpha = text.alpha_test.unwrap_or(alpha);
        let known = self
            .compiled
            .iter()
            .find(|(path, g, a, _)| *path == text.path && *g == geometry && *a == alpha);
        if let Some((.., compiled)) = known {
            return compiled.clone();
        }
        if self.cancelled() {
            return None;
        }
        self.read.insert(text.path.clone());
        let compiled = match super::compile(text, geometry, alpha) {
            Ok(compiled) => Some(Arc::new(compiled)),
            Err(e) => {
                self.pack_error(e);
                None
            }
        };
        let key = (text.path.clone(), geometry, alpha, compiled.clone());
        self.compiled.push(key);
        compiled
    }

    /// `compiled`'s draw buffers, E1302 for more than eight, for one named
    /// twice, and for one past the buffers there are; those are dropped.
    fn checked_buffers(
        &mut self,
        compiled: &CompiledProgram,
        span: &Span,
        targets: Targets,
    ) -> Vec<u8> {
        let listed: Vec<u32> = match &compiled.draw_buffers {
            Some(list) => list.iter().map(|&b| u32::from(b)).collect(),
            None => (0..compiled
                .interface
                .outputs
                .clamp(1, MAX_DRAW_BUFFERS as u32 + 1))
                .collect(),
        };
        let path = compiled.path.clone();
        let (family, limit) = match targets {
            Targets::Shadowcolor => ("shadowcolor", SHADOW_BUFFERS),
            Targets::Colortex | Targets::Swapchain => ("colortex", BUFFERS),
        };
        let error = |l: &mut Self, key: String, message: String| {
            if targets != Targets::Swapchain {
                let d = Diagnostic::new("E1302", message).at(span.clone());
                l.once(format!("E1302 {path} {key}"), d);
            }
        };
        if listed.len() > MAX_DRAW_BUFFERS {
            error(
                self,
                "count".to_owned(),
                format!(
                    "`{path}` draws into {} buffers; a program draws into at most {MAX_DRAW_BUFFERS}",
                    listed.len()
                ),
            );
        }
        let mut out: Vec<u8> = Vec::new();
        for b in listed.into_iter().take(MAX_DRAW_BUFFERS) {
            if b >= limit {
                let last = limit - 1;
                error(
                    self,
                    format!("{b}"),
                    format!(
                        "`{path}` draws into {family}{b}; buffers are {family}0 to {family}{last}"
                    ),
                );
            } else if out.contains(&(b as u8)) {
                error(
                    self,
                    format!("twice {b}"),
                    format!("`{path}` draws into {family}{b} twice"),
                );
            } else {
                out.push(b as u8);
            }
        }
        out
    }

    /// E1303 for more samplers than the device binds, sampled or only
    /// declared: the program's bind group has them all.
    fn check_samplers(&mut self, compiled: &CompiledProgram, span: &Span) {
        let (count, most) = (compiled.interface.samplers.len(), self.limits.samplers);
        if count as u64 > u64::from(most) {
            let path = &compiled.path;
            let d = Diagnostic::new(
                "E1303",
                format!("`{path}` has {count} samplers; this GPU binds at most {most}"),
            )
            .at(span.clone());
            self.once(format!("E1303 {path}"), d);
        }
    }

    /// A program that doesn't read, translate or compile, once per program
    /// and message: one fallback program can fill several slots.
    fn pack_error(&mut self, error: PackError) {
        let path = match &error {
            PackError::Source(_) => String::new(),
            PackError::Include { program, .. }
            | PackError::Translate { program, .. }
            | PackError::Compile { program, .. } => program.clone(),
        };
        self.read.insert(path.clone());
        let stage_file = |vertex: bool| {
            let ext = if vertex { "vsh" } else { "fsh" };
            file_start(&format!("shaders/{path}.{ext}"))
        };
        let (code, message, span) = match &error {
            PackError::Source(e) => ("E1000", e.to_string(), None),
            PackError::Include { error, .. } => {
                let code = match error {
                    IncludeError::Missing { .. } => "E1101",
                    _ => "E1102",
                };
                (code, error.to_string(), self.include_span(error))
            }
            PackError::Translate { error, .. } => match error {
                TranslateError::Parse { stage, message } => (
                    "E1201",
                    message.clone(),
                    Some(stage_file(
                        *stage == super::glsl::compile::ShaderStage::Vertex,
                    )),
                ),
                TranslateError::Unsupported(message) => ("E1203", message.clone(), None),
            },
            PackError::Compile { error, .. } => {
                let (code, stage, message) = match error {
                    CompileError::Parse { stage, message } => ("E1601", stage, message),
                    CompileError::Validate { stage, message } => ("E1602", stage, message),
                    CompileError::Output { stage, message } => ("E1603", stage, message),
                };
                let vertex = *stage == super::glsl::compile::ShaderStage::Vertex;
                (code, message.clone(), Some(stage_file(vertex)))
            }
        };
        let mut lines = message.lines().filter(|l| !l.trim().is_empty());
        let first = lines.next().unwrap_or("failed").trim().to_owned();
        let mut d = Diagnostic::new(code, format!("`{path}`: {first}"))
            .at(span.unwrap_or_else(|| stage_file(false)));
        let rest: Vec<&str> = lines.collect();
        if !rest.is_empty() {
            d = d.note(rest.join("\n"));
        }
        self.once(format!("{code} {path} {message}"), d);
    }

    /// Where an include fails: the `#include` line naming the missing file,
    /// or the file that nests too deep.
    fn include_span(&self, error: &IncludeError) -> Option<Span> {
        let (file, missing) = match error {
            IncludeError::Missing { from, path } => (from.as_str(), Some(path.as_str())),
            IncludeError::TooDeep(file) | IncludeError::TooLarge(file) => (file.as_str(), None),
        };
        let text = self.pack.read(file)?;
        let name = missing.and_then(|p| p.rsplit('/').next());
        let line = text
            .lines()
            .position(|l| l.contains("include") && name.is_some_and(|n| l.contains(n)))
            .unwrap_or(0);
        let mut span = file_start(&format!("shaders/{file}"));
        span.line = line as u32 + 1;
        span.end_line = span.line;
        Some(span)
    }

    // --- what the renderer ignores ----------------------------------------

    /// Adds `d` unless a finding with `key` was added.
    fn once(&mut self, key: String, d: Diagnostic) {
        if self.once.insert(key) {
            self.diagnostics.push(d);
        }
    }

    /// W1503 for the programs, stages and settings of the pack the renderer
    /// doesn't draw yet.
    fn warn_ignored(&mut self, programs: &Programs) {
        let folder = self.pack.program_folder(self.dimension);
        let prefix = folder.as_ref().map(|f| format!("{f}/")).unwrap_or_default();
        for file in self.pack.files() {
            let Some(rest) = file.strip_prefix(&prefix) else {
                continue;
            };
            let Some((name, ext)) = rest.rsplit_once('.') else {
                continue;
            };
            if name.contains('/') || !is_program_name(name) {
                continue;
            }
            let path = format!("{prefix}{name}");
            let what = match ext {
                "csh" if !self.pack.disabled(&path) => {
                    format!("the compute program `{path}` isn't run yet")
                }
                "gsh" | "tcs" | "tes" if self.read.contains(&path) => {
                    format!("`{path}.{ext}`, a geometry or tessellation stage, is ignored")
                }
                "vsh" | "fsh" if !self.read.contains(&path) && !self.pack.disabled(&path) => {
                    format!("`{path}` isn't drawn yet")
                }
                _ => continue,
            };
            let key = match ext {
                "vsh" | "fsh" => path.clone(),
                _ => file.clone(),
            };
            let span = file_start(&format!("shaders/{file}"));
            self.once(key, Diagnostic::new("W1503", what).at(span));
        }
        let ignored: Vec<String> = self
            .pack
            .properties()
            .map(|(k, _)| k)
            .filter(|&k| {
                let ignored = |(prefix, _): &(&str, _)| k.starts_with(prefix);
                k != NOISE_PROPERTY && IGNORED_PROPERTIES.iter().any(ignored)
            })
            .map(str::to_owned)
            .collect();
        let lines = self.property_lines();
        for key in ignored {
            let what = IGNORED_PROPERTIES
                .iter()
                .find(|(prefix, _)| key.starts_with(prefix))
                .map_or("", |(_, what)| what);
            let span = lines.get(&key).cloned();
            self.once(
                key.clone(),
                Diagnostic::new("W1503", format!("`{key}` is ignored: {what}")).at(span),
            );
        }
        static MIPMAPS: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"const\s+bool\s+(\w+)MipmapEnabled\s*=\s*true\s*;").expect("static regex")
        });
        let mipmapped: Vec<(String, Span)> = programs
            .all()
            .flat_map(|(_, p)| {
                MIPMAPS
                    .captures_iter(&p.compiled.text)
                    .map(|c| (c[1].to_owned(), p.span.clone()))
            })
            .collect();
        for (buffer, span) in mipmapped {
            self.once(
                format!("mipmaps {buffer}"),
                Diagnostic::new(
                    "W1503",
                    format!("`{buffer}MipmapEnabled` is ignored: buffers have no mips yet"),
                )
                .at(span),
            );
        }
    }

    /// The line of `shaders.properties` that first sets each key.
    fn property_lines(&self) -> BTreeMap<String, Span> {
        let mut out = BTreeMap::new();
        let Some(text) = self.pack.read("shaders.properties") else {
            return out;
        };
        for (i, line) in text.lines().enumerate() {
            let Some(at) = line.find(['=', ':']) else {
                continue;
            };
            let key = line[..at].trim();
            if key.is_empty() || key.starts_with('#') || out.contains_key(key) {
                continue;
            }
            let line_no = i as u32 + 1;
            let span = Span {
                file: "shaders/shaders.properties".to_owned(),
                line: line_no,
                column: 1,
                end_line: line_no,
                end_column: line.chars().count() as u32 + 1,
            };
            out.insert(key.to_owned(), span);
        }
        out
    }

    // --- resources -------------------------------------------------------

    fn texture(
        &mut self,
        name: &str,
        format: Format,
        size: Size,
        lifetime: Lifetime,
    ) -> ResourceId {
        self.graph.resources.push(Resource {
            name: name.to_owned(),
            kind: ResourceKind::Texture(TextureDesc {
                size,
                ..TextureDesc::screen(format)
            }),
            lifetime,
        });
        ResourceId(self.graph.resources.len() as u32 - 1)
    }

    /// The buffers the programs use, with the `const` settings of them all.
    fn resources(&mut self, programs: &Programs) {
        let mut used: BTreeSet<u8> = BTreeSet::new();
        let mut used_shadow: BTreeSet<u8> = BTreeSet::new();
        for (draw, p) in programs.all() {
            self.settings.read(&p.compiled.text);
            if draw.is_some_and(Draw::shadow) {
                used_shadow.extend(&p.buffers);
            } else {
                used.extend(&p.buffers);
            }
            for s in &p.compiled.interface.samplers {
                used.extend(buffer_index(&s.name).filter(|&i| u32::from(i) < BUFFERS));
                used_shadow.extend(shadow_buffer_index(&s.name));
            }
        }

        let settings = self.settings.clone();
        for i in used {
            let name = format!("colortex{i}");
            let format = self.format(settings.colortex.formats.get(&i), &name);
            let default = match i {
                0 => Clear::Fog,
                1 => Clear::Color([1.0; 4]),
                _ => Clear::Color([0.0; 4]),
            };
            let lifetime = Clear::of(&settings.colortex, i, default).lifetime();
            let main = self.texture(&name, format, Size::screen(), lifetime);
            let alt = self.texture(&format!("{name}.alt"), format, Size::screen(), lifetime);
            self.colortex.insert(i, Pair { main, alt });
        }
        self.depth = ["depthtex0", "depthtex1"]
            .map(|n| self.texture(n, Format::Depth32Float, Size::screen(), Lifetime::Transient));
        if programs.shadow() {
            let colors: Vec<(u8, String, Format)> = used_shadow
                .into_iter()
                .map(|i| {
                    let name = format!("shadowcolor{i}");
                    let format = self.format(settings.shadowcolor.formats.get(&i), &name);
                    (i, name, format)
                })
                .collect();
            // One pass draws into them all, so the format whose textures
            // are the smallest bounds the rest.
            let widest = colors
                .iter()
                .map(|(.., format)| (self.limits.texture_size)(*format))
                .fold((self.limits.texture_size)(Format::Depth32Float), u32::min);
            let side = settings.shadow.resolution.clamp(1, widest.max(1));
            let size = Size::fixed(side, side);
            self.shadow_depth =
                Some(["shadowtex0", "shadowtex1"].map(|n| {
                    self.texture(n, Format::Depth32Float, size.clone(), Lifetime::Transient)
                }));
            for (i, name, format) in colors {
                let lifetime =
                    Clear::of(&settings.shadowcolor, i, Clear::Color([1.0; 4])).lifetime();
                let id = self.texture(&name, format, size.clone(), lifetime);
                self.shadowcolor.insert(i, id);
            }
        }
        self.graph.resources.push(Resource {
            name: SWAPCHAIN.to_owned(),
            kind: ResourceKind::Engine {
                name: SWAPCHAIN.to_owned(),
                desc: TextureDesc::screen(Format::Swapchain),
            },
            lifetime: Lifetime::External,
        });
        self.swapchain = ResourceId(self.graph.resources.len() as u32 - 1);
    }

    /// What `noisetex` reads, if a program samples it: the pack's image, or
    /// random texels, with W1504 for an image that can't be used.
    fn noise(&mut self, programs: &Programs) -> Option<NoiseTexture> {
        programs.all().find(|(_, p)| {
            let samplers = &p.compiled.interface.samplers;
            samplers
                .iter()
                .any(|s| s.name == "noisetex" && p.compiled.sampled.contains(&s.binding))
        })?;
        if let Some(path) = self.pack.property(NOISE_PROPERTY) {
            match self.noise_image(path) {
                Ok(noise) => return Some(noise),
                Err(error) => {
                    let span = self.property_lines().remove(NOISE_PROPERTY);
                    let message = format!("`{NOISE_PROPERTY}` is random texels instead: {error}");
                    self.diagnostics
                        .push(Diagnostic::new("W1504", message).at(span));
                }
            }
        }
        let side = self.settings.noise_resolution.unwrap_or(DEFAULT_SIDE);
        Some(NoiseTexture::random(side))
    }

    fn noise_image(&self, path: &str) -> Result<NoiseTexture, String> {
        // Iris takes the pack's `shaders/` as the root of a leading slash.
        let path = path.strip_prefix('/').unwrap_or(path);
        let bytes = self
            .pack
            .read_binary(path)
            .ok_or_else(|| format!("the pack has no file `{path}` it can read"))?;
        NoiseTexture::decode(&bytes).map_err(|e| format!("`{path}`: {e}"))
    }

    /// The format of Iris's `<buffer>Format = name`, as the renderer makes
    /// it: signed formats as float ones of their channels, and W1503 for
    /// what falls back to `rgba8unorm`.
    fn format(&mut self, name: Option<&String>, buffer: &str) -> Format {
        let Some(name) = name else {
            return Format::Rgba8Unorm;
        };
        match name.as_str() {
            "R8" => Format::R8Unorm,
            "RG8" => Format::Rg8Unorm,
            "RGBA8" | "RGB8" | "RGBA" | "RGB" => Format::Rgba8Unorm,
            "RGBA16" | "RGB16" | "RGBA12" | "RGB12" | "RG16" | "R16" => Format::Rgba16Unorm,
            "RGB10_A2" => Format::Rgb10a2Unorm,
            "R16F" | "R8_SNORM" | "R16_SNORM" => Format::R16Float,
            "RG16F" | "RG8_SNORM" | "RG16_SNORM" => Format::Rg16Float,
            "RGBA16F" | "RGB16F" | "RGBA8_SNORM" | "RGB8_SNORM" | "RGBA16_SNORM"
            | "RGB16_SNORM" => Format::Rgba16Float,
            "R32F" => Format::R32Float,
            "RG32F" => Format::Rg32Float,
            "RGBA32F" | "RGB32F" => Format::Rgba32Float,
            "R11F_G11F_B10F" => Format::Rg11b10Float,
            other => {
                self.once(
                    format!("format {buffer}"),
                    Diagnostic::new(
                        "W1503",
                        format!(
                            "`{buffer}Format = {other}` is ignored: `{buffer}` is `rgba8unorm`"
                        ),
                    ),
                );
                Format::Rgba8Unorm
            }
        }
    }

    // --- passes ----------------------------------------------------------

    fn push(&mut self, pass: Pass, span: Option<Span>) {
        self.graph.passes.push(pass);
        self.spans.push(span);
    }

    /// The frame, in the renderer's order.
    fn frame(&mut self, programs: &Programs) {
        self.clears();
        let geometry = |draw: Draw| {
            programs
                .geometry
                .iter()
                .find(|(d, _)| *d == draw)
                .map(|(_, ps)| ps)
        };
        let draw = |l: &mut Self, d: Draw| {
            if let Some(ps) = geometry(d) {
                l.geometry_pass(d, ps);
            }
        };
        if let Some([shadowtex0, shadowtex1]) = self.shadow_depth {
            for d in [
                Draw::ShadowTerrain,
                Draw::ShadowEntities,
                Draw::ShadowBlockEntities,
            ] {
                draw(self, d);
            }
            self.copy("copy shadowtex1", shadowtex0, shadowtex1);
            draw(self, Draw::ShadowWater);
        }
        self.full_screen_stage(&programs.full_screen[Stage::Prepare as usize]);
        for d in [
            Draw::Sky,
            Draw::Terrain,
            Draw::Entities,
            Draw::BlockEntities,
            Draw::EntitiesTranslucent,
            Draw::EntityEyes,
            Draw::EntitiesSwirl,
            Draw::Particles,
        ] {
            draw(self, d);
        }
        let [depthtex0, depthtex1] = self.depth;
        self.copy("copy depthtex1", depthtex0, depthtex1);
        self.full_screen_stage(&programs.full_screen[Stage::Deferred as usize]);
        draw(self, Draw::Water);
        draw(self, Draw::ParticlesTranslucent);
        self.full_screen_stage(&programs.full_screen[Stage::Composite as usize]);
        if let Some(p) = &programs.last {
            self.full_screen_pass(p, true);
        }
        // The next frame starts from `colortexN` again: a buffer that keeps
        // its contents and ends the frame in `.alt` is copied back.
        let keep = self.settings.colortex.no_clear.clone();
        for i in std::mem::take(&mut self.flipped) {
            if let (true, Some(pair)) = (keep.contains(&i), self.colortex.get(&i).copied()) {
                self.copy(&format!("swap colortex{i}"), pair.alt, pair.main);
            }
        }
    }

    /// Clears every buffer that doesn't keep its contents, both copies.
    fn clears(&mut self) {
        let settings = self.settings.clone();
        let colortex: Vec<(u8, Pair)> = self.colortex.iter().map(|(i, p)| (*i, *p)).collect();
        for (i, pair) in colortex {
            let default = match i {
                0 => Clear::Fog,
                1 => Clear::Color([1.0; 4]),
                _ => Clear::Color([0.0; 4]),
            };
            let clear = Clear::of(&settings.colortex, i, default);
            for id in [pair.main, pair.alt] {
                self.clear(id, clear);
            }
        }
        let shadowcolor: Vec<(u8, ResourceId)> =
            self.shadowcolor.iter().map(|(i, id)| (*i, *id)).collect();
        for (i, id) in shadowcolor {
            self.clear(
                id,
                Clear::of(&settings.shadowcolor, i, Clear::Color([1.0; 4])),
            );
        }
        let depths: Vec<ResourceId> = self
            .depth
            .into_iter()
            .chain(self.shadow_depth.into_iter().flatten())
            .collect();
        for id in depths {
            let name = format!("clear {}", self.graph.resource(id).name);
            self.push(
                Pass {
                    depth: Some(DepthTarget {
                        target: Access::base(id),
                        test: false,
                        write: true,
                        load: Some(Load::Clear(ClearValue::Depth(1.0))),
                    }),
                    ..named(&name, CLEAR)
                },
                None,
            );
        }
    }

    fn clear(&mut self, id: ResourceId, clear: Clear) {
        let value = match clear {
            Clear::Keep => return,
            Clear::Fog => ClearValue::EngineFog,
            Clear::Color(c) => ClearValue::Color(c),
        };
        let name = format!("clear {}", self.graph.resource(id).name);
        self.push(
            Pass {
                color: vec![ColorTarget {
                    target: Access::base(id),
                    load: Some(Load::Clear(value)),
                    blends: false,
                }],
                ..named(&name, CLEAR)
            },
            None,
        );
    }

    fn copy(&mut self, name: &str, from: ResourceId, to: ResourceId) {
        self.push(
            Pass {
                kind: PassKind::Copy {
                    from: Access::base(from),
                    to: Access::base(to),
                },
                ..Pass::engine(name)
            },
            None,
        );
    }

    /// The copy of colortex `i` that is current.
    fn current(&self, i: u8) -> Option<ResourceId> {
        let pair = self.colortex.get(&i)?;
        Some(if self.flipped.contains(&i) {
            pair.alt
        } else {
            pair.main
        })
    }

    /// What the sampler `name` of a program reads, as the renderer binds it;
    /// `None` for what the engine binds outside the graph.
    fn sampled(&self, name: &str, full_screen: bool, watershadow: bool) -> Option<ResourceId> {
        let colortex =
            buffer_index(name).or((full_screen && matches!(name, "tex" | "texture")).then_some(0));
        if let Some(id) = colortex.and_then(|i| self.current(i)) {
            return Some(id);
        }
        if let Some([shadowtex0, shadowtex1]) = self.shadow_depth {
            match name {
                "shadowtex0" | "watershadow" | "shadowtex0HW" => return Some(shadowtex0),
                "shadowtex1" | "shadowtex1HW" => return Some(shadowtex1),
                "shadow" => return Some(if watershadow { shadowtex1 } else { shadowtex0 }),
                _ => {
                    if let Some(id) =
                        shadow_buffer_index(name).and_then(|i| self.shadowcolor.get(&i))
                    {
                        return Some(*id);
                    }
                }
            }
        }
        let [depthtex0, depthtex1] = self.depth;
        match name {
            // Geometry passes draw into `depthtex0`, so they read the copy.
            "depthtex0" | "gdepthtex" if full_screen => Some(depthtex0),
            "depthtex0" | "gdepthtex" | "depthtex1" | "depthtex2" => Some(depthtex1),
            _ => None,
        }
    }

    /// What each of `p`'s samplers reads, in its interface's order.
    fn samplers(&self, p: &Program, full_screen: bool) -> Vec<Option<SampledResource>> {
        let samplers = &p.compiled.interface.samplers;
        let watershadow = samplers.iter().any(|s| s.name == "watershadow");
        samplers
            .iter()
            .map(|s| {
                // What a stage only declares, through a shared include,
                // isn't read.
                if !p.compiled.sampled.contains(&s.binding) {
                    return None;
                }
                let resource = self.sampled(&s.name, full_screen, watershadow)?;
                Some(SampledResource {
                    resource,
                    nearest: self.nearest(resource),
                })
            })
            .collect()
    }

    /// Whether Iris samples `id` without filtering: the screen's depth, and
    /// the shadow maps the pack says so of.
    fn nearest(&self, id: ResourceId) -> bool {
        let settings = &self.settings.shadow;
        let shadow = self.shadow_depth.iter().flatten().position(|d| *d == id);
        let color = self.shadowcolor.iter().find(|(_, c)| **c == id);
        match (shadow, color) {
            (Some(i), _) => settings.depth_nearest[i],
            (_, Some((i, _))) => settings.color_nearest.get(usize::from(*i)) == Some(&true),
            _ => self.depth.contains(&id),
        }
    }

    /// A geometry draw: its programs' buffers and depth, and what they
    /// sample, copies of what the pass draws into.
    fn geometry_pass(&mut self, draw: Draw, programs: &[Program]) {
        let shadow = draw.shadow();
        let mut buffers: Vec<u8> = Vec::new();
        for p in programs {
            for &b in &p.buffers {
                if !buffers.contains(&b) {
                    buffers.push(b);
                }
            }
        }
        let target = |l: &Self, b: u8| {
            if shadow {
                l.shadowcolor.get(&b).copied()
            } else {
                l.current(b)
            }
        };
        let color: Vec<ColorTarget> = buffers
            .iter()
            .filter_map(|&b| target(self, b))
            .map(|id| ColorTarget {
                target: Access::base(id),
                load: None,
                blends: draw.blends(),
            })
            .collect();
        let depth = if shadow {
            self.shadow_depth.map(|[d, _]| d)
        } else {
            Some(self.depth[0])
        };
        let depth = depth.map(|id| DepthTarget {
            target: Access::base(id),
            test: true,
            write: draw.writes_depth(),
            load: None,
        });
        let paths: Vec<&str> = programs.iter().map(Program::path).collect();
        let name = format!("{} ({})", &draw.name()["iris:".len()..], paths.join(", "));
        let span = programs.first().map(|p| p.span.clone());
        let written: Vec<ResourceId> = color
            .iter()
            .map(|c| c.target.resource)
            .chain(depth.as_ref().map(|d| d.target.resource))
            .collect();
        // Each program's samples of what the pass draws into, the sky's
        // other program's targets included, read one copy taken before it.
        let mut reads = Vec::new();
        let mut drawn = Vec::new();
        for p in programs {
            let mut samplers = self.samplers(p, false);
            for s in samplers.iter_mut().flatten() {
                if written.contains(&s.resource) {
                    s.resource = self.snapshot(s.resource, p, &reads);
                }
                if !reads.contains(&s.resource) {
                    reads.push(s.resource);
                }
            }
            drawn.push(PassProgram {
                compiled: Arc::clone(&p.compiled),
                cutout: p.cutout.clone(),
                fills: p.fills.clone(),
                color: p.buffers.iter().filter_map(|&b| target(self, b)).collect(),
                depth: depth.as_ref().map(|d| d.target.resource),
                samplers,
            });
        }
        self.passes.push(ProgramPass {
            engine: draw.name().to_owned(),
            draw: Some(draw),
            programs: drawn,
        });
        self.push(
            Pass {
                reads: reads.into_iter().map(Access::whole).collect(),
                color,
                depth,
                ..named(&name, draw.name())
            },
            span,
        );
    }

    /// `<resource>.snapshot`, which `program` samples while its pass draws
    /// into `resource` (W1310), filled by a copy just before the pass unless
    /// the pass already `reads` it.
    fn snapshot(&mut self, id: ResourceId, program: &Program, reads: &[ResourceId]) -> ResourceId {
        let resource = self.graph.resource(id).clone();
        let snapshot = match self.snapshots.get(&id) {
            Some(&s) => s,
            None => {
                let ResourceKind::Texture(desc) = resource.kind.clone() else {
                    unreachable!("passes draw into the pack's own textures")
                };
                let s = self.texture(
                    &format!("{}.snapshot", resource.name),
                    desc.format,
                    desc.size,
                    Lifetime::Transient,
                );
                self.snapshots.insert(id, s);
                s
            }
        };
        let path = program.path();
        if !reads.contains(&snapshot) {
            self.graph.passes.push(Pass {
                kind: PassKind::Copy {
                    from: Access::base(id),
                    to: Access::base(snapshot),
                },
                ..Pass::engine(&format!("copy {} for {path}", resource.name))
            });
            self.spans.push(Some(program.span.clone()));
        }
        self.once(
            format!("W1310 {path} {}", resource.name),
            Diagnostic::new(
                "W1310",
                format!(
                    "`{path}` samples `{}`, which its pass draws into; it reads a copy taken right before the pass",
                    resource.name
                ),
            )
            .at(program.span.clone()),
        );
        snapshot
    }

    fn full_screen_stage(&mut self, programs: &[Program]) {
        for p in programs {
            self.full_screen_pass(p, false);
        }
    }

    /// A full-screen program: it reads the current copies and writes the
    /// others, which then flip; `final` draws into the swapchain image.
    fn full_screen_pass(&mut self, p: &Program, last: bool) {
        let samplers = self.samplers(p, true);
        let mut reads: Vec<ResourceId> = Vec::new();
        for s in samplers.iter().flatten() {
            if !reads.contains(&s.resource) {
                reads.push(s.resource);
            }
        }
        let buffers = p.buffers.clone();
        let color = if last {
            vec![ColorTarget {
                target: Access::base(self.swapchain),
                load: Some(Load::Clear(ClearValue::Color([0.0, 0.0, 0.0, 1.0]))),
                blends: false,
            }]
        } else {
            buffers
                .iter()
                .filter_map(|b| {
                    let pair = self.colortex.get(b)?;
                    Some(if self.flipped.contains(b) {
                        pair.main
                    } else {
                        pair.alt
                    })
                })
                .map(|id| ColorTarget {
                    target: Access::base(id),
                    load: None,
                    blends: false,
                })
                .collect()
        };
        let engine = if last {
            FINAL.to_owned()
        } else {
            format!("iris:{}", p.path())
        };
        self.passes.push(ProgramPass {
            engine: engine.clone(),
            draw: None,
            programs: vec![PassProgram {
                compiled: Arc::clone(&p.compiled),
                cutout: None,
                fills: Vec::new(),
                color: color.iter().map(|c| c.target.resource).collect(),
                depth: None,
                samplers,
            }],
        });
        self.push(
            Pass {
                reads: reads.into_iter().map(Access::whole).collect(),
                color,
                ..named(p.path(), &engine)
            },
            Some(p.span.clone()),
        );
        if !last {
            for b in buffers
                .into_iter()
                .filter(|b| self.colortex.contains_key(b))
            {
                if !self.flipped.remove(&b) {
                    self.flipped.insert(b);
                }
            }
        }
    }
}

/// An engine pass named `name` that runs `engine`.
fn named(name: &str, engine: &str) -> Pass {
    Pass {
        name: name.to_owned(),
        ..Pass::engine(engine)
    }
}

/// Line 1 of `file`.
fn file_start(file: &str) -> Span {
    Span {
        file: file.to_owned(),
        line: 1,
        column: 1,
        end_line: 1,
        end_column: 1,
    }
}

/// Whether `name` is one of Iris's program names.
fn is_program_name(name: &str) -> bool {
    [
        "gbuffers_",
        "shadow",
        "composite",
        "deferred",
        "prepare",
        "begin",
        "setup",
        "final",
        "dh_",
    ]
    .iter()
    .any(|p| name.starts_with(p))
}

/// `shaders.properties` keys the renderer doesn't read yet, by prefix, and
/// what follows from that.
const NOISE_PROPERTY: &str = "texture.noise";

const IGNORED_PROPERTIES: [(&str, &str); 7] = [
    ("texture.", "custom textures read white"),
    ("flip.", "buffers flip only when a pass writes them"),
    ("image.", "custom images aren't made"),
    ("bufferObject.", "buffer objects aren't made"),
    ("size.buffer.", "buffers are the size of the screen"),
    ("scale.", "passes draw the whole screen"),
    ("blend.", "programs blend as their geometry does"),
];
