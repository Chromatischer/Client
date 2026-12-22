//! The frame graph IR: plain data naming the resources one frame touches and
//! its passes in execution order, with what each pass reads and draws into.
//! [`crate::graph`] compiles it; the renderer's executor records the result.
//!
//! A resource is either the engine's own image, which it binds every frame,
//! or a texture the graph owns, which the executor allocates; its
//! [`Lifetime`] says whether its contents outlive the frame, and a history
//! texture's last frame is a resource of its own. A pass is
//! engine work run by name, which the engine records and the graph only
//! knows the accesses of, or a shader pass, a copy, that the executor
//! records itself from the graph's [`ShaderModule`]s. A geometry pass draws
//! the engine's geometry with the graph's shaders: the executor binds each
//! class's pipeline and the engine draws the class.

/// Index into [`FrameGraph::resources`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId(pub u32);

/// A whole frame: what it touches and what runs, in order.
#[derive(Clone, Debug, Default)]
pub struct FrameGraph {
    /// What the graph is, such as `vanilla`, for messages.
    pub label: String,
    pub resources: Vec<Resource>,
    pub passes: Vec<Pass>,
    /// What full-screen, compute and geometry passes run.
    pub shaders: Vec<ShaderModule>,
    /// The voxels along each axis of the window around the eye that
    /// `pomme::voxels` gives its shaders, if it asks for one.
    pub voxels: Option<[u32; 3]>,
    /// Pairs of like [`Lifetime::External`] textures that change places
    /// after every frame, so the next one finds each one's contents in the
    /// other.
    pub exchanges: Vec<[ResourceId; 2]>,
}

impl FrameGraph {
    pub fn resource(&self, id: ResourceId) -> &Resource {
        &self.resources[id.0 as usize]
    }

    pub fn shader(&self, id: ShaderId) -> &ShaderModule {
        &self.shaders[id.0 as usize]
    }
}

#[derive(Clone, Debug)]
pub struct Resource {
    pub name: String,
    pub kind: ResourceKind,
    pub lifetime: Lifetime,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ResourceKind {
    /// Allocated by whoever runs the graph.
    Texture(TextureDesc),
    /// Owned and bound by the engine, such as the swapchain image, described
    /// so the compiler can check formats and sizes.
    Engine { name: String, desc: TextureDesc },
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextureDesc {
    pub format: Format,
    pub dimension: Dimension,
    pub size: Size,
    /// Array layers; 1 unless `dimension` is `D2Array` or `Cube`.
    pub layers: u32,
    pub mips: Mips,
}

impl TextureDesc {
    /// One 2D mip and layer the size of the render resolution.
    pub fn screen(format: Format) -> Self {
        Self {
            format,
            dimension: Dimension::D2,
            size: Size::screen(),
            layers: 1,
            mips: Mips::Count(1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dimension {
    D2,
    D2Array,
    Cube,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mips {
    Count(u32),
    /// Down to 1 × 1.
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    R8Unorm,
    Rg8Unorm,
    Rgba8Unorm,
    Rgba16Unorm,
    Rgb10a2Unorm,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R32Float,
    Rg32Float,
    Rgba32Float,
    Rg11b10Float,
    Depth32Float,
    /// Whatever 8-bit color format the swapchain was made with, which the
    /// engine picks per surface; only engine images have it.
    Swapchain,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Self::R8Unorm => "r8unorm",
            Self::Rg8Unorm => "rg8unorm",
            Self::Rgba8Unorm => "rgba8unorm",
            Self::Rgba16Unorm => "rgba16unorm",
            Self::Rgb10a2Unorm => "rgb10a2unorm",
            Self::R16Float => "r16float",
            Self::Rg16Float => "rg16float",
            Self::Rgba16Float => "rgba16float",
            Self::R32Float => "r32float",
            Self::Rg32Float => "rg32float",
            Self::Rgba32Float => "rgba32float",
            Self::Rg11b10Float => "rg11b10float",
            Self::Depth32Float => "depth32float",
            Self::Swapchain => "swapchain",
        }
    }

    pub fn is_depth(self) -> bool {
        self == Self::Depth32Float
    }

    /// Every format a graph-owned texture may have.
    pub const OWNED: [Self; 13] = [
        Self::R8Unorm,
        Self::Rg8Unorm,
        Self::Rgba8Unorm,
        Self::Rgba16Unorm,
        Self::Rgb10a2Unorm,
        Self::R16Float,
        Self::Rg16Float,
        Self::Rgba16Float,
        Self::R32Float,
        Self::Rg32Float,
        Self::Rgba32Float,
        Self::Rg11b10Float,
        Self::Depth32Float,
    ];

    /// The format named `name`, if a graph-owned texture may have it.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::OWNED.into_iter().find(|f| f.name() == name)
    }

    /// Channels a shader reads or writes.
    pub fn components(self) -> u32 {
        match self {
            Self::R8Unorm | Self::R16Float | Self::R32Float | Self::Depth32Float => 1,
            Self::Rg8Unorm | Self::Rg16Float | Self::Rg32Float => 2,
            Self::Rg11b10Float => 3,
            _ => 4,
        }
    }

    /// Whether some Vulkan devices can't filter it linearly: the 32-bit
    /// float formats.
    pub fn unfilterable(self) -> bool {
        matches!(self, Self::R32Float | Self::Rg32Float | Self::Rgba32Float)
    }

    /// Whether every Vulkan device can write it from a compute shader
    /// without the extended storage formats.
    pub fn storage(self) -> bool {
        matches!(
            self,
            Self::Rgba8Unorm
                | Self::Rgba16Float
                | Self::R32Float
                | Self::Rg32Float
                | Self::Rgba32Float
        )
    }
}

/// A texture's extent as expressions over the frame size, evaluated again
/// whenever the frame size changes.
#[derive(Clone, Debug, PartialEq)]
pub struct Size {
    pub width: SizeExpr,
    pub height: SizeExpr,
}

impl Size {
    pub fn fixed(width: u32, height: u32) -> Self {
        Self {
            width: SizeExpr::Const(f64::from(width)),
            height: SizeExpr::Const(f64::from(height)),
        }
    }

    /// The render resolution.
    pub fn screen() -> Self {
        Self {
            width: SizeExpr::ScreenWidth,
            height: SizeExpr::ScreenHeight,
        }
    }

    /// Texels per axis for a frame of `screen` render and `output` swapchain
    /// size: each axis rounded up and at least 1.
    pub fn resolve(&self, screen: [u32; 2], output: [u32; 2]) -> [u32; 2] {
        let axis = |e: &SizeExpr| {
            let v = e.eval(screen, output).ceil();
            if v.is_finite() && v >= 1.0 {
                v.min(f64::from(u32::MAX)) as u32
            } else {
                1
            }
        };
        [axis(&self.width), axis(&self.height)]
    }

    /// Whether the extent follows the frame size.
    pub fn is_dynamic(&self) -> bool {
        self.width.is_dynamic() || self.height.is_dynamic()
    }
}

/// One axis of a [`Size`].
#[derive(Clone, Debug, PartialEq)]
pub enum SizeExpr {
    Const(f64),
    ScreenWidth,
    ScreenHeight,
    OutputWidth,
    OutputHeight,
    Mul(Box<SizeExpr>, Box<SizeExpr>),
    Div(Box<SizeExpr>, Box<SizeExpr>),
}

impl SizeExpr {
    pub fn eval(&self, screen: [u32; 2], output: [u32; 2]) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::ScreenWidth => f64::from(screen[0]),
            Self::ScreenHeight => f64::from(screen[1]),
            Self::OutputWidth => f64::from(output[0]),
            Self::OutputHeight => f64::from(output[1]),
            Self::Mul(a, b) => a.eval(screen, output) * b.eval(screen, output),
            Self::Div(a, b) => a.eval(screen, output) / b.eval(screen, output),
        }
    }

    pub fn is_dynamic(&self) -> bool {
        match self {
            Self::Const(_) => false,
            Self::ScreenWidth | Self::ScreenHeight | Self::OutputWidth | Self::OutputHeight => true,
            Self::Mul(a, b) | Self::Div(a, b) => a.is_dynamic() || b.is_dynamic(),
        }
    }
}

/// Whether a resource's contents outlive the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lifetime {
    /// Undefined until a pass writes it this frame, and kept only while a
    /// later pass reads it, such as the frame's depth.
    Transient,
    /// Kept after every pass that writes it: the engine uses it after the
    /// frame, as it presents the swapchain image.
    External,
    /// Undefined until a pass writes it this frame, as [`Self::Transient`],
    /// and kept for the next frame, which reads it as the resource's
    /// [`Self::Previous`]. `clear` is what the frame before the first holds.
    History { clear: ClearValue },
    /// What the frame before left in this [`Self::History`] resource, which
    /// has the same description. Passes only read it.
    Previous(ResourceId),
    /// One texture every frame reads and writes, `clear` before the first.
    Persistent { clear: ClearValue },
}

impl Lifetime {
    /// Whether each frame starts without contents, so a pass writes before
    /// any reads and the first write replaces everything.
    pub fn starts_undefined(self) -> bool {
        matches!(self, Self::Transient | Self::History { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearValue {
    Color([f32; 4]),
    /// A color only the engine knows, which changes every frame: the fog's.
    EngineFog,
    Depth(f32),
}

#[derive(Clone, Debug)]
pub struct Pass {
    pub name: String,
    pub kind: PassKind,
    /// Sampled by the pass.
    pub reads: Vec<Access>,
    /// Written by a compute pass as storage textures, each one mip.
    pub writes: Vec<Access>,
    pub color: Vec<ColorTarget>,
    pub depth: Option<DepthTarget>,
}

impl Pass {
    /// Engine pass `name`, touching nothing yet.
    pub fn engine(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            kind: PassKind::Engine {
                name: name.to_owned(),
            },
            reads: Vec::new(),
            writes: Vec::new(),
            color: Vec::new(),
            depth: None,
        }
    }

    /// Everything the pass touches: its reads, a copy's source and
    /// destination, its storage writes and its targets.
    pub fn accesses(&self) -> impl Iterator<Item = Access> + '_ {
        let copy = match &self.kind {
            PassKind::Copy { from, to } => vec![*from, *to],
            _ => Vec::new(),
        };
        self.reads
            .iter()
            .copied()
            .chain(copy)
            .chain(self.writes.iter().copied())
            .chain(self.color.iter().map(|c| c.target))
            .chain(self.depth.as_ref().map(|d| d.target))
    }
}

#[derive(Clone, Debug)]
pub enum PassKind {
    /// Work the engine records by name. Whether it records inside the render
    /// pass over its targets or on the command encoder is the engine's to
    /// say.
    Engine { name: String },
    /// One triangle over the color targets: the engine's full-screen
    /// `vertex` stage, then `fragment`, with one output per target.
    Fullscreen {
        vertex: ShaderId,
        fragment: ShaderId,
    },
    /// `shader` dispatched outside any render pass.
    Compute {
        shader: ShaderId,
        dispatch: Dispatch,
    },
    /// A filtered blit of one color mip into another, scaled to fit. A copy
    /// into a mip of the same format and size is exact, which depth and the
    /// unfilterable formats need.
    Copy { from: Access, to: Access },
    /// The engine's geometry of each class in `draws`, in order, through
    /// the class's stages, into the color targets over the depth target.
    Geometry { draws: Vec<GeometryDraw> },
}

/// One class a geometry pass draws, and the stages it draws with.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryDraw {
    pub class: crate::classes::Class,
    pub vertex: ShaderId,
    pub fragment: ShaderId,
}

/// Index into [`FrameGraph::shaders`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderId(pub u32);

/// How many workgroups a compute pass runs.
#[derive(Clone, Debug, PartialEq)]
pub enum Dispatch {
    Groups([u32; 3]),
    /// At least one invocation per texel of `size`: the executor divides
    /// by the shader's workgroup size, rounding up.
    Invocations(Size),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
}

/// One entry point compiled to SPIR-V, named `main`, with the bindings it
/// uses.
#[derive(Clone, Debug)]
pub struct ShaderModule {
    /// The pass and function it came from, for messages.
    pub label: String,
    pub stage: Stage,
    /// Shared by the copies of the graph the engine makes per frame shape.
    pub spirv: std::sync::Arc<[u32]>,
    /// Sorted by group, then binding.
    pub bindings: Vec<Binding>,
    /// Bytes of push constants the stage reads: the pass's constants, or
    /// none.
    pub push_constants: u32,
    /// A compute stage's workgroup size.
    pub workgroup_size: [u32; 3],
}

/// One `@group(g) @binding(b)` of a shader. Group 0 holds the engine's
/// values ([`EngineBinding`]), group 1 the pass's resources, and groups 2
/// and 3 of a geometry class what the engine binds per draw
/// ([`DrawBinding`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub group: u32,
    pub binding: u32,
    pub source: BindingSource,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BindingSource {
    Engine(EngineBinding),
    /// One of the pass's reads, sampled.
    Sampled(Access),
    /// One of a compute pass's writes.
    Storage(Access),
    /// What the engine binds with the geometry it draws.
    Draw(DrawBinding),
}

/// What a geometry class's groups 2 and 3 bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawBinding {
    /// Group 2: terrain's quad records.
    Records,
    /// Group 2: distant terrain's buffers, uniform and depth bound, by
    /// their binding.
    Distant(u32),
    /// Group 3: the draw's texture and its sampler.
    Texture,
    Sampler,
    /// Group 3: the block atlas's sprite rectangles, for terrain.
    Sprites,
}

impl DrawBinding {
    /// How many bindings [`Self::Distant`] has: the quads, models, tints,
    /// draw positions, scene uniform and depth bound.
    pub const DISTANT: u32 = 6;
}

/// What group 0 binds, at its index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineBinding {
    /// `pomme::frame::frame`.
    Frame,
    LinearClamp,
    NearestClamp,
    LinearRepeat,
    NearestRepeat,
    /// `pomme::view::view`.
    View,
    /// `pomme::voxels`' window texture, its sections, the block states'
    /// materials and where the window is. These and what follows are bound
    /// only for a graph that asks for [`FrameGraph::voxels`].
    Voxels,
    VoxelSlots,
    VoxelMaterials,
    VoxelWindow,
    /// `pomme::textures`' block atlas and its sprites' rectangles.
    BlocksAlbedo,
    Sprites,
}

impl EngineBinding {
    /// Every engine binding, at its binding number.
    pub const ALL: [Self; 12] = [
        Self::Frame,
        Self::LinearClamp,
        Self::NearestClamp,
        Self::LinearRepeat,
        Self::NearestRepeat,
        Self::View,
        Self::Voxels,
        Self::VoxelSlots,
        Self::VoxelMaterials,
        Self::VoxelWindow,
        Self::BlocksAlbedo,
        Self::Sprites,
    ];

    /// Whether it is bound only for a graph with [`FrameGraph::voxels`].
    pub fn needs_voxels(self) -> bool {
        match self {
            Self::Frame
            | Self::LinearClamp
            | Self::NearestClamp
            | Self::LinearRepeat
            | Self::NearestRepeat
            | Self::View => false,
            Self::Voxels
            | Self::VoxelSlots
            | Self::VoxelMaterials
            | Self::VoxelWindow
            | Self::BlocksAlbedo
            | Self::Sprites => true,
        }
    }

    /// The engine's sampled images the stages of a full-screen or compute
    /// pass bind, besides the pass's reads, in a graph with
    /// [`FrameGraph::voxels`] if `voxels`: what
    /// [`crate::classes::Class::engine_images`] is for a geometry pass's.
    pub fn images(voxels: bool) -> usize {
        Self::ALL
            .iter()
            .filter(|b| voxels || !b.needs_voxels())
            .filter(|b| matches!(b, Self::Voxels | Self::BlocksAlbedo))
            .count()
    }
}

/// A resource, or part of one, as a pass touches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Access {
    pub resource: ResourceId,
    /// One mip, or every mip if `None`.
    pub mip: Option<u32>,
    /// One layer, or every layer if `None`.
    pub layer: Option<u32>,
}

impl Access {
    /// All of `resource`.
    pub fn whole(resource: ResourceId) -> Self {
        Self {
            resource,
            mip: None,
            layer: None,
        }
    }

    /// Mip 0 of layer 0, as an attachment of a 2D texture.
    pub fn base(resource: ResourceId) -> Self {
        Self {
            mip: Some(0),
            layer: Some(0),
            ..Self::whole(resource)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColorTarget {
    /// `mip` and `layer` are always set.
    pub target: Access,
    /// `None` lets the compiler decide: the first write of a resource that
    /// [starts undefined](Lifetime::starts_undefined) discards, later ones
    /// keep.
    pub load: Option<Load>,
    /// The pass blends onto what is there, so it reads the target.
    pub blends: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DepthTarget {
    /// `mip` and `layer` are always set.
    pub target: Access,
    pub test: bool,
    /// Without writes, the pass keeps the depth attached read-only.
    pub write: bool,
    pub load: Option<Load>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load {
    Keep,
    Clear(ClearValue),
}
