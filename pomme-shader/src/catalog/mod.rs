//! The catalog: the `pomme::*` WGSL modules pack shaders import, and the
//! engine's side of what they declare.
//!
//! This catalog is the part of catalog 1.0 that full-screen, compute and
//! geometry passes need. Geometry programs import `pomme::geometry`, and the
//! engine wraps them in the stages of each class it draws
//! ([`source_module`]).

use crate::classes::{Class, Source};

/// The catalog version a pack's `catalog` must name.
pub const VERSION: &str = "1.0";

/// The modules packs may import.
const MODULES: [(&str, &str); 9] = [
    ("pomme::frame", include_str!("frame.wgsl")),
    ("pomme::samplers", include_str!("samplers.wgsl")),
    ("pomme::color", include_str!("color.wgsl")),
    ("pomme::fullscreen", include_str!("fullscreen.wgsl")),
    ("pomme::pass", include_str!("pass.wgsl")),
    ("pomme::view", include_str!("view.wgsl")),
    ("pomme::geometry", include_str!("geometry.wgsl")),
    ("pomme::voxels", include_str!("voxels.wgsl")),
    ("pomme::textures", include_str!("textures.wgsl")),
];

/// Whether a shader of a geometry pass, or of another pass if not
/// `geometry`, may import catalog module `name`: the full-screen input and
/// the pass constants belong to full-screen and compute passes, as does the
/// voxel window, and the geometry classes' types and bindings to geometry
/// passes.
pub fn available(name: &str, geometry: bool) -> bool {
    match name {
        "pomme::fullscreen" | "pomme::pass" | "pomme::voxels" | "pomme::textures" => !geometry,
        "pomme::geometry" => geometry,
        _ => true,
    }
}

/// Whether catalog module `name` is only there for packs that ask for the
/// voxel window.
pub fn needs_voxels(name: &str) -> bool {
    matches!(name, "pomme::voxels" | "pomme::textures")
}

/// The source of catalog module `name`.
pub fn module(name: &str) -> Option<&'static str> {
    MODULES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, source)| *source)
}

/// The names of the modules packs may import.
pub fn names() -> impl Iterator<Item = &'static str> {
    MODULES.iter().map(|(n, _)| *n)
}

/// The vertex stage of full-screen passes: one triangle, writing
/// `pomme::fullscreen::Input`.
pub fn fullscreen_vertex_source() -> &'static str {
    include_str!("fullscreen_vertex.wgsl")
}

/// How the client's mesher packs terrain vertices, which the terrain
/// decoder unpacks.
pub mod terrain {
    /// Section-local positions are `unorm16 * POS_RANGE - POS_BIAS`.
    pub const POS_RANGE: f32 = 24.0;
    pub const POS_BIAS: f32 = 4.0;
    /// Sprite-relative UVs, `UV_BITS` per axis, over `UV_SCALE`.
    pub const UV_SCALE: f32 = 4095.0;
    pub const UV_BITS: u32 = 12;
    /// Bits of a vertex's sprite that hold the sprite id; the face is above.
    pub const SPRITE_BITS: u32 = 13;
}

/// How the client lays out distant terrain's models, which the distant
/// decoder reads.
pub mod distant {
    /// The model atlas's tiles, a model each, in columns and rows.
    pub const ATLAS_COLUMNS: u32 = 64;
    pub const ATLAS_ROWS: u32 = 32;
    /// Texels of a tile: its model's six faces, three by two.
    pub const TILE_SIZE: [u32; 2] = [48, 32];
    pub const FACE_SIZE: u32 = 16;
    /// Biomes of a tint kind.
    pub const TINT_BIOMES: u32 = 512;
    /// A bit per face whose quads wind clockwise seen from outside: opposite
    /// faces share their corners' order.
    pub const REVERSED_FACES: u32 = 0b10_1001;
}

/// `pomme::geometry` as `class`'s programs import it, where it isn't the
/// catalog's own: distant quads repeat their tile, so their texture is
/// sampled with the gradients its source gives, and opaque ones are opaque
/// however their mips smear the alpha.
pub fn geometry_module(class: Class) -> Option<String> {
    let alpha = match class {
        Class::DistantOpaque => "vec4f(color.rgb, 1.0)",
        Class::DistantTranslucent => "color",
        _ => return None,
    };
    Some(include_str!("geometry.wgsl").replace(
        ALBEDO,
        &format!(
            "/// How the draw's texture coordinate moves per pixel, in x and y.\n\
             var<private> albedo_gradient: vec4f;\n\n\
             /// The draw's texture at `s.uv`.\n\
             fn sample_albedo(s: Surface) -> vec4f {{\n\
             \x20   let color = textureSampleGrad(draw_texture, draw_sampler, s.uv, albedo_gradient.xy, albedo_gradient.zw);\n\
             \x20   return {alpha};\n\
             }}\n"
        ),
    ))
}

/// `pomme::geometry`'s `sample_albedo`, which [`geometry_module`] replaces.
const ALBEDO: &str = "/// The draw's texture at `s.uv`.
fn sample_albedo(s: Surface) -> vec4f {
    return textureSample(draw_texture, draw_sampler, s.uv);
}
";

/// The engine module that draws `class`: its vertex input, the decoder that
/// fills a `pomme::geometry::Vertex` from it, the varyings, and the
/// `Surface` the fragment stage builds. It exports `Input`, `Varyings`,
/// `decode`, and the two functions [`stage_functions`] names.
pub fn source_module(class: Class) -> String {
    let decoder = match class.source() {
        Source::Terrain => include_str!("sources/terrain.wgsl"),
        Source::Distant => {
            use distant::*;
            let [width, height] = TILE_SIZE;
            return format!(
                "{}\nconst CLASS: u32 = {}u;\nconst TRANSLUCENT: bool = {};\n\
                 const ATLAS_COLUMNS: u32 = {ATLAS_COLUMNS}u;\n\
                 const ATLAS_ROWS: u32 = {ATLAS_ROWS}u;\n\
                 const TILE_SIZE: vec2f = vec2f({width}.0, {height}.0);\n\
                 const FACE_SIZE: f32 = {FACE_SIZE}.0;\n\
                 const TINT_BIOMES: u32 = {TINT_BIOMES}u;\n\
                 const REVERSED_FACES: u32 = {REVERSED_FACES}u;\n\n{}",
                include_str!("sources/draw.wgsl"),
                class.id(),
                class == Class::DistantTranslucent,
                include_str!("sources/distant.wgsl"),
            );
        }
        Source::Entity => include_str!("sources/entity.wgsl"),
        Source::BlockEntity => include_str!("sources/block_entity.wgsl"),
        Source::Particle => include_str!("sources/particle.wgsl"),
    };
    // Vanilla's discard thresholds; entities carry their own.
    let cutoff: f32 = match class {
        Class::TerrainCutout => 0.5,
        Class::TerrainTranslucent | Class::ParticleCutout | Class::ParticleTranslucent => 0.1,
        _ => 0.0,
    };
    use terrain::*;
    format!(
        "{}\nconst CLASS: u32 = {}u;\nconst CUTOFF: f32 = {cutoff:?};\n\
         const POS_RANGE: f32 = {POS_RANGE:?};\nconst POS_BIAS: f32 = {POS_BIAS:?};\n\
         const UV_SCALE: f32 = {UV_SCALE:?};\nconst UV_BITS: u32 = {UV_BITS}u;\n\
         const SPRITE_BITS: u32 = {SPRITE_BITS}u;\n\n{decoder}",
        include_str!("sources/draw.wgsl"),
        class.id(),
    )
}

/// The functions of [`source_module`] that turn a `Vertex` and its `Input`
/// into the `Varyings`, and those into a `Surface`.
pub fn stage_functions(source: Source) -> [&'static str; 2] {
    match source {
        Source::Distant => ["distant_varyings", "distant_surface"],
        _ => ["varyings", "surface"],
    }
}

/// `pomme::view::View` as the engine fills its uniform buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct View {
    /// Column-major, as WGSL's `mat4x4f`.
    pub view_projection: [f32; 16],
    pub inverse_view_projection: [f32; 16],
    pub eye: [f32; 3],
    pub near: f32,
    pub origin: [i32; 3],
    pub far: f32,
    /// [`Self::follow`] sets this and `motion`.
    pub previous_view_projection: [f32; 16],
    pub motion: [f32; 3],
}

impl View {
    /// Fills in how the camera moved since `last`, the view of the last
    /// frame drawn, or that it didn't if there is none.
    pub fn follow(&mut self, last: Option<&Self>) {
        let last = last.copied().unwrap_or(*self);
        // Whole blocks first: `f32` can't hold far coordinates exactly.
        self.motion = std::array::from_fn(|i| {
            (i64::from(self.origin[i]) - i64::from(last.origin[i])) as f32
                + (self.eye[i] - last.eye[i])
        });
        // The last matrix after a translation by `motion`, which takes
        // positions relative to this eye to the last one's.
        let m = last.view_projection;
        self.previous_view_projection = m;
        for row in 0..4 {
            self.previous_view_projection[12 + row] = m[row] * self.motion[0]
                + m[4 + row] * self.motion[1]
                + m[8 + row] * self.motion[2]
                + m[12 + row];
        }
    }

    /// Bytes of the uniform block.
    pub const SIZE: usize = 240;

    /// The uniform block's bytes.
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0; Self::SIZE];
        let words = self
            .view_projection
            .iter()
            .chain(&self.inverse_view_projection)
            .chain(&self.eye)
            .chain([&self.near])
            .map(|f| f.to_bits())
            .chain(self.origin.iter().map(|i| *i as u32))
            .chain([self.far.to_bits()])
            .chain(self.previous_view_projection.map(f32::to_bits))
            .chain(self.motion.map(f32::to_bits));
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        out
    }
}

/// `pomme::frame::Frame` as the engine fills its uniform buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    pub screen: [f32; 4],
    pub output: [f32; 4],
    pub seconds: f32,
    pub delta: f32,
    pub index: u32,
    /// In blocks.
    pub render_distance: f32,
    pub distant_distance: f32,
}

impl Frame {
    /// Bytes of the uniform block.
    pub const SIZE: usize = 64;

    /// The uniform block's bytes.
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0; Self::SIZE];
        let words = self
            .screen
            .iter()
            .chain(&self.output)
            .chain([&self.seconds, &self.delta])
            .map(|f| f.to_bits())
            .chain([
                self.index,
                self.render_distance.to_bits(),
                self.distant_distance.to_bits(),
            ]);
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        out
    }
}

/// `pomme::voxels::VoxelWindow` as the engine fills its uniform buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoxelWindow {
    pub origin: [i32; 3],
    pub pending: u32,
}

impl VoxelWindow {
    /// Bytes of the uniform block.
    pub const SIZE: usize = 16;

    /// The uniform block's bytes.
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let [x, y, z] = self.origin.map(|v| v as u32);
        let mut out = [0; Self::SIZE];
        let words = [x, y, z, self.pending];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        out
    }
}

/// `pomme::pass::PassConstants`' bytes for a target of `size` texels.
pub fn pass_constants(size: [u32; 2]) -> [u8; 16] {
    let [w, h] = size.map(|v| v.max(1) as f32);
    let mut out = [0; 16];
    let values = [w, h, 1.0 / w, 1.0 / h];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *chunk = v.to_le_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The members of WGSL struct `name` in `source` and their offsets, and
    /// its size.
    fn layout(source: &str, name: &str) -> (Vec<(String, u32)>, usize) {
        let module = naga::front::wgsl::parse_str(source).expect("it parses");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("it lays out");
        let (ty, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .expect("the struct is declared");
        let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner else {
            panic!("{name} is a struct");
        };
        let offsets = members
            .iter()
            .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
            .collect();
        (offsets, layouter[ty].size as usize)
    }

    /// The engine writes `View` where naga lays the WGSL struct out.
    #[test]
    fn the_view_block_matches_its_wgsl() {
        let (offsets, size) = layout(include_str!("view.wgsl"), "View");
        assert_eq!(size, View::SIZE);
        let offsets: Vec<(&str, u32)> = offsets.iter().map(|(n, o)| (n.as_str(), *o)).collect();
        assert_eq!(
            offsets,
            [
                ("view_projection", 0),
                ("inverse_view_projection", 64),
                ("eye", 128),
                ("near", 140),
                ("origin", 144),
                ("far", 156),
                ("previous_view_projection", 160),
                ("motion", 224)
            ]
        );
        let bytes = View {
            origin: [-3, 0, 0],
            far: 2.0,
            motion: [0.0, 0.0, 3.0],
            ..View::default()
        }
        .to_bytes();
        assert_eq!(bytes[144..148], (-3i32).to_le_bytes());
        assert_eq!(bytes[156..160], 2.0f32.to_le_bytes());
        assert_eq!(bytes[232..236], 3.0f32.to_le_bytes());
    }

    /// The engine writes `VoxelWindow` where naga lays the WGSL struct out.
    #[test]
    fn the_voxel_window_block_matches_its_wgsl() {
        let source = include_str!("voxels.wgsl")
            .replace("#import pomme::view::view", include_str!("view.wgsl"));
        let (offsets, size) = layout(&source, "VoxelWindow");
        assert_eq!(size, VoxelWindow::SIZE);
        assert_eq!(
            offsets,
            [("origin".to_owned(), 0), ("pending".to_owned(), 12)]
        );
    }

    /// A still point keeps its place in the last frame while the eye moves,
    /// however far it is from the world's origin.
    #[test]
    fn the_last_view_follows_the_eye() {
        // Clip space is eye space scaled, so clip positions are readable.
        let mut m = [0.0; 16];
        (m[0], m[5], m[10], m[15]) = (0.5, 0.25, 1.0, 1.0);
        let last = View {
            view_projection: m,
            eye: [15.5, 0.0, 0.0],
            origin: [30_000_000, 64, 0],
            ..View::default()
        };
        let mut view = View {
            eye: [0.25, 1.0, 0.0],
            origin: [30_000_016, 64, 0],
            ..last
        };
        view.follow(Some(&last));
        assert_eq!(view.motion, [0.75, 1.0, 0.0]);
        // The block 2 east of this eye was 2.75 east of the last.
        let clip = |p: [f32; 3]| {
            let m = view.previous_view_projection;
            [0, 1].map(|row| m[row] * p[0] + m[4 + row] * p[1] + m[8 + row] * p[2] + m[12 + row])
        };
        assert_eq!(clip([2.0, -1.0, 0.0]), [2.75 * 0.5, 0.0]);

        view.follow(None);
        assert_eq!(view.motion, [0.0; 3]);
        assert_eq!(view.previous_view_projection, view.view_projection);
    }

    /// `pomme::geometry`'s class constants are the classes' ids.
    #[test]
    fn the_class_constants_match_the_classes() {
        let module = naga::front::wgsl::parse_str(
            include_str!("geometry.wgsl")
                .replace("#import pomme::view::view", include_str!("view.wgsl"))
                .as_str(),
        )
        .expect("it parses");
        for class in Class::ALL {
            let (_, constant) = module
                .constants
                .iter()
                .find(|(_, c)| c.name.as_deref() == Some(class.constant().as_str()))
                .unwrap_or_else(|| panic!("{} is declared", class.constant()));
            let value = &module.global_expressions[constant.init];
            assert!(
                matches!(value, naga::Expression::Literal(naga::Literal::U32(v)) if *v == class.id()),
                "{} is {}",
                class.constant(),
                class.id()
            );
        }
    }

    /// The engine writes `Frame` where naga lays the WGSL struct out.
    #[test]
    fn the_frame_block_matches_its_wgsl() {
        let module = naga::front::wgsl::parse_str(include_str!("frame.wgsl")).expect("it parses");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("it lays out");
        let (ty, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Frame"))
            .expect("Frame is declared");
        assert_eq!(layouter[ty].size as usize, Frame::SIZE);
        let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner else {
            panic!("Frame is a struct");
        };
        let offsets: Vec<(&str, u32)> = members
            .iter()
            .map(|m| (m.name.as_deref().unwrap_or(""), m.offset))
            .collect();
        assert_eq!(
            offsets,
            [
                ("screen", 0),
                ("output", 16),
                ("seconds", 32),
                ("delta", 36),
                ("index", 40),
                ("render_distance", 44),
                ("distant_distance", 48)
            ]
        );
        let bytes = Frame {
            index: 7,
            distant_distance: 2.0,
            ..Frame::default()
        }
        .to_bytes();
        assert_eq!(bytes[40..44], 7u32.to_le_bytes());
        assert_eq!(bytes[48..52], 2.0f32.to_le_bytes());
    }

    /// Distant classes get their own `sample_albedo`, and no other class
    /// another module.
    #[test]
    fn distant_geometry_samples_with_gradients() {
        for class in Class::ALL {
            let module = geometry_module(class);
            assert_eq!(module.is_some(), class.source() == Source::Distant);
            if let Some(module) = module {
                assert!(module.contains("textureSampleGrad(draw_texture"));
                assert!(!module.contains(ALBEDO));
            }
        }
    }

    /// The client's scene uniform puts these fields at these offsets.
    #[test]
    fn the_distant_scene_block_matches_its_wgsl() {
        let source = include_str!("sources/distant.wgsl");
        let start = source.find("struct Scene {").expect("it is declared");
        let end = start + source[start..].find('}').expect("it ends") + 1;
        let (offsets, size) = layout(&source[start..end], "Scene");
        assert_eq!(size, 336);
        for (name, offset) in [
            ("view_projection", 0),
            ("camera_sub_pos", 80),
            ("face_shade", 304),
        ] {
            assert!(offsets.contains(&(name.to_owned(), offset)), "{offsets:?}");
        }
    }
}
