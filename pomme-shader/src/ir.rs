//! The frame graph IR: plain data naming the resources one frame touches and
//! its passes in execution order, with what each pass reads and draws into.
//! [`crate::graph`] compiles it; the renderer's executor records the result.
//!
//! A resource is either the engine's own image, which it binds every frame,
//! or a texture the graph owns; its [`Lifetime`] says whether its contents
//! outlive the frame. A pass is engine work run by name; the engine records
//! it, the graph only knows its accesses.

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
}

impl FrameGraph {
    pub fn resource(&self, id: ResourceId) -> &Resource {
        &self.resources[id.0 as usize]
    }
}

#[derive(Clone, Debug)]
pub struct Resource {
    pub name: String,
    pub kind: ResourceKind,
    pub lifetime: Lifetime,
}

#[derive(Clone, Debug)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    /// Undefined until a pass writes it this frame, and kept only while a
    /// later pass reads it, such as the frame's depth.
    Transient,
    /// Kept after every pass that writes it: the engine uses it after the
    /// frame, as it presents the swapchain image.
    External,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearValue {
    Color([f32; 4]),
    Depth(f32),
}

#[derive(Clone, Debug)]
pub struct Pass {
    pub name: String,
    pub kind: PassKind,
    /// Sampled by the pass.
    pub reads: Vec<Access>,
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
            color: Vec::new(),
            depth: None,
        }
    }
}

impl Pass {
    /// Everything the pass touches: its reads, then its targets.
    pub fn accesses(&self) -> impl Iterator<Item = Access> + '_ {
        self.reads
            .iter()
            .copied()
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
    /// `None` lets the compiler decide: a transient's first write discards,
    /// later ones keep.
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
