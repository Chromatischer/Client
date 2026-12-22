#import pomme::view::view

/// The `class_id` of each geometry class.
const CLASS_TERRAIN_OPAQUE: u32 = 0u;
const CLASS_TERRAIN_CUTOUT: u32 = 1u;
const CLASS_DISTANT_OPAQUE: u32 = 2u;
const CLASS_DISTANT_TRANSLUCENT: u32 = 3u;
const CLASS_TERRAIN_TRANSLUCENT: u32 = 4u;
const CLASS_BLOCK_ENTITY_CUTOUT: u32 = 5u;
const CLASS_ENTITY_CUTOUT: u32 = 6u;
const CLASS_ENTITY_TRANSLUCENT: u32 = 7u;
const CLASS_ENTITY_EYES: u32 = 8u;
const CLASS_ENTITY_ENERGY: u32 = 9u;
const CLASS_PARTICLE_CUTOUT: u32 = 10u;
const CLASS_PARTICLE_TRANSLUCENT: u32 = 11u;

/// `flags`: a fluid's surface.
const FLAG_FLUID: u32 = 1u;

/// `state` of geometry that isn't terrain.
const STATE_NONE: u32 = 0xffffffffu;
/// `sprite` of geometry that isn't terrain or distant terrain.
const SPRITE_NONE: u32 = 0xffffffffu;

/// A corner of a primitive, as the engine decodes it for every class. A
/// program's `vertex` function may change it; fields a class doesn't
/// supply hold the default given.
struct Vertex {
    /// Eye-relative world space (`pomme::view`).
    position: vec3f,
    /// The clip position the engine rasterizes: `project(position)` before
    /// the vertex function runs, which must update it if it moves
    /// `position`.
    clip: vec4f,
    /// World space, unit length. A particle's faces the eye.
    normal: vec3f,
    /// The texture coordinate. Terrain's runs 0 to 1 across the quad's
    /// sprite, which the engine maps into the block atlas; distant
    /// terrain's counts the voxels its quad spans, each showing the
    /// quad's tile of the model atlas; every other class's is in its
    /// draw's texture.
    uv: vec2f,
    /// The vertex tint as vanilla gives it, display-encoded: terrain's and
    /// distant terrain's biome tint before shading, an entity's tint, a
    /// particle's color.
    color: vec4f,
    /// Block and sky light, 0 to 1; both 1 for emissive layers.
    light: vec2f,
    /// Terrain's ambient occlusion at the corner; 1 elsewhere.
    ao: f32,
    /// Terrain's and distant terrain's directional face shade; 1 elsewhere.
    shade: f32,
    /// An entity's hurt or creeper flash, `a` its strength; 0 elsewhere.
    overlay: vec4f,
    /// The `CLASS_*` value of the class drawn.
    class_id: u32,
    /// A terrain quad's block state id; `STATE_NONE` elsewhere.
    state: u32,
    /// A terrain quad's sprite in the block atlas, or a distant quad's tile
    /// in the model atlas; `SPRITE_NONE` elsewhere.
    sprite: u32,
    /// `FLAG_*` bits.
    flags: u32,
}

/// What a program's `surface` function sees of a fragment.
struct Surface {
    /// Framebuffer position: pixel centre in xy, depth in z.
    frag: vec4f,
    front_facing: bool,
    /// The fields of `Vertex`, interpolated across the primitive.
    position: vec3f,
    normal: vec3f,
    /// The coordinate in the draw's texture, which `sample_albedo` reads;
    /// for terrain, in the block atlas. It jumps where a distant quad's tile
    /// repeats, so its derivatives there are no measure of its size.
    uv: vec2f,
    color: vec4f,
    light: vec2f,
    ao: f32,
    shade: f32,
    overlay: vec4f,
    class_id: u32,
    state: u32,
    sprite: u32,
    flags: u32,
    /// The alpha below which vanilla discards this geometry, which
    /// `cutout` uses; 0 if it never does.
    cutoff: f32,
}

/// The draw's texture, display-encoded: the block atlas, distant terrain's
/// model atlas, an entity's skin, the particle atlas.
@group(3) @binding(0) var draw_texture: texture_2d<f32>;
@group(3) @binding(1) var draw_sampler: sampler;

/// Eye-relative world space to clip space, as the engine projects
/// `Vertex.position` into `Vertex.clip`.
fn project(position: vec3f) -> vec4f {
    return view.view_projection * vec4f(position, 1.0);
}

/// The draw's texture at `s.uv`.
fn sample_albedo(s: Surface) -> vec4f {
    return textureSample(draw_texture, draw_sampler, s.uv);
}

/// Discards the fragment if `alpha` is below the class's cutoff.
fn cutout(s: Surface, alpha: f32) {
    if (alpha < s.cutoff) {
        discard;
    }
}
