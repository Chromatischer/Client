// Terrain: `PackedVertex`, the section's origin and fade per instance, and
// the quad's `QuadRecord`. `CUTOFF` comes before it.

struct Input {
    @builtin(vertex_index) index: u32,
    @location(0) pos_xy: vec2f,
    @location(1) pos_z: f32,
    @location(2) uv: u32,
    @location(3) sprite: u32,
    @location(4) light_tint: vec4f,
    @location(5) origin: vec3<i32>,
    @location(6) visibility: f32,
}

/// Three words a quad: its block, its tint unshaded and face shade, and its
/// corners' ambient occlusion. A vertex's quad is `index / 4`.
@group(2) @binding(0) var<storage, read> quads: array<u32>;
/// Level-0 sprite rectangles in atlas texels: x, y, width, height.
@group(3) @binding(2) var<storage, read> sprites: array<vec4<u32>>;

/// `Direction` order (down, up, north, south, west, east) after 0, none.
const FACE_NORMALS = array<vec3f, 7>(
    vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, -1.0, 0.0),
    vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 0.0, -1.0),
    vec3f(0.0, 0.0, 1.0),
    vec3f(-1.0, 0.0, 0.0),
    vec3f(1.0, 0.0, 0.0),
);

fn decode(input: Input) -> Vertex {
    let local = vec3f(input.pos_xy, input.pos_z) * POS_RANGE - POS_BIAS;
    let position = vec3f(input.origin - view.origin) - view.eye + local;
    var v = defaults(position);
    let quad = input.index >> 2u;
    let block = quads[quad * 3u];
    let tint_shade = unpack4x8unorm(quads[quad * 3u + 1u]);
    v.normal = FACE_NORMALS[min(input.sprite >> SPRITE_BITS, 6u)];
    let mask = (1u << UV_BITS) - 1u;
    v.uv = vec2f(f32(input.uv & mask), f32((input.uv >> UV_BITS) & mask)) / UV_SCALE;
    v.color = vec4f(tint_shade.rgb, 1.0);
    v.light = vec2f(round(input.light_tint.r * 255.0), f32(input.uv >> 24u)) / 240.0;
    v.ao = unpack4x8unorm(quads[quad * 3u + 2u])[input.index & 3u];
    v.shade = tint_shade.a;
    v.state = block & 0x7fffffffu;
    v.sprite = input.sprite & ((1u << SPRITE_BITS) - 1u);
    v.flags = select(0u, FLAG_FLUID, (block >> 31u) != 0u);
    return v;
}

fn cutoff(input: Input) -> f32 {
    return CUTOFF;
}

/// The sprite-relative `uv` in the block atlas.
fn texture_uv(uv: vec2f, sprite: u32) -> vec2f {
    let rect = vec4f(sprites[sprite]);
    return (rect.xy + uv * rect.zw) / vec2f(textureDimensions(draw_texture));
}
