// Distant terrain: sections of merged quads, eight bytes a quad, whose
// corners come from their model's faces, as `distant.vert` places them for
// vanilla. `TRANSLUCENT` and the atlas's layout come before it.
#import pomme::geometry::{draw_sampler, albedo_gradient}

struct Input {
    @builtin(vertex_index) index: u32,
    @builtin(instance_index) instance: u32,
}

/// Per face: the drawn texels' min x, max x, min y, max y in 4 bits each,
/// the inset from its side in 64ths from bit 16, cutout at 22 and
/// cutout-once-merged at 23, where the tint goes from 24: 1 only on grey
/// texels, 2 everywhere.
struct Model {
    faces: array<u32, 6>,
    flags: u32,
    /// The tint, or its kind with `MODEL_BIOME_TINT`.
    tint: u32,
}

const MODEL_BIOME_TINT: u32 = 2u;
const MODEL_SHADED: u32 = 8u;
const MODEL_FLUID: u32 = 16u;

/// The distant renderer's scene uniform, of which this reads the
/// projection, the camera within its section and the shade per face.
struct Scene {
    /// From the corner of the camera's 32-block section.
    view_projection: mat4x4f,
    camera_section: vec4<i32>,
    camera_sub_pos: vec3f,
    occlusion_skipped: u32,
    traversal: vec4<u32>,
    frustums: array<vec4f, 12>,
    face_shade: array<vec4f, 2>,
}

@group(2) @binding(0) var<storage, read> quads: array<vec2<u32>>;
@group(2) @binding(1) var<storage, read> models: array<Model>;
/// Biome tints by kind, then biome.
@group(2) @binding(2) var<storage, read> tints: array<u32>;
/// Per draw, its section's packed key: the level from bit 28 of the first
/// word, then y in 8 bits, z and x in 24 each.
@group(2) @binding(3) var<storage, read> positions: array<vec2<u32>>;
@group(2) @binding(4) var<uniform> scene: Scene;
/// The far side of the drawn chunks' boxes, in `scene.view_projection`'s
/// depth.
@group(2) @binding(5) var depth_bound: texture_depth_2d;

/// The bits of `ids.w` above the vertex's own flags that say how to texture
/// the quad: its size less one in 4 bits an axis, whether it is cut out,
/// and where its tint goes.
const QUAD_SHIFT: u32 = 20u;
const QUAD_CUTOUT: u32 = 256u;

/// A plane's two axes and its depth put on the axes the face's normal
/// leaves free.
fn swizzle(axis: u32, data: vec3f) -> vec3f {
    if (axis == 0u) {
        return data.xzy;
    }
    return select(data.zxy, data, axis == 1u);
}

fn quad_size(quad: vec2<u32>) -> vec2<u32> {
    return (vec2<u32>(quad.x) >> vec2<u32>(3u, 7u)) & vec2<u32>(15u);
}

fn quad_model(quad: vec2<u32>) -> u32 {
    return (quad.x >> 26u) | ((quad.y & 0x3fffu) << 6u);
}

fn decode(input: Input) -> Vertex {
    let key = positions[input.instance];
    let level = key.x >> 28u;
    let section = vec3<i32>(
        bitcast<i32>(key.y << 4u) >> 8u,
        bitcast<i32>(key.x << 4u) >> 24u,
        bitcast<i32>((key.x << 12u) | ((key.y >> 28u) << 8u)) >> 8u,
    );
    let origin = vec3f((section << vec3<u32>(5u + level)) - view.origin) - view.eye;

    let quad = quads[input.index >> 2u];
    let corner = vec2f(vec2<u32>(input.index >> 1u, input.index) & vec2<u32>(1u));
    let face = quad.x & 7u;
    let axis = face >> 1u;
    let far_side = (face & 1u) != 0u;
    let id = quad_model(quad);
    let model = models[id];
    let data = model.faces[face];

    // The drawn texels' span, grown a hair so quads meet.
    let texels = vec4f((vec4<u32>(data) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) / 16.0;
    let low = texels.xz - 0.00005;
    let high = texels.yw + 1.0 / 16.0 + vec2f(quad_size(quad));
    let inset = (data >> 16u) & 63u;
    let depth = select(f32(inset) / 64.0, 1.0, inset == 63u);
    let cell = vec3f((vec3<u32>(quad.x) >> vec3<u32>(21u, 16u, 11u)) & vec3<u32>(31u));
    let uv = mix(low, high, corner);
    let point = cell + swizzle(axis, vec3f(uv, select(depth, 1.0 - depth, far_side)));

    var v = defaults(origin + point * f32(1u << level));
    v.normal = swizzle(axis, vec3f(0.0, 0.0, select(-1.0, 1.0, far_side)));
    v.uv = uv;
    if (((data >> 24u) & 3u) != 0u) {
        var tint = model.tint;
        if ((model.flags & MODEL_BIOME_TINT) != 0u) {
            tint = tints[tint * TINT_BIOMES + ((quad.y >> 14u) & 511u)];
        }
        v.color = vec4f(unpack4x8unorm(tint).rgb, 1.0);
    }
    v.light = vec2f((vec2<u32>(quad.y) >> vec2<u32>(27u, 23u)) & vec2<u32>(15u)) / 15.0;
    // Models without directional shade take an up face's.
    let shade_face = select(1u, face, (model.flags & MODEL_SHADED) != 0u);
    v.shade = scene.face_shade[shade_face >> 2u][shade_face & 3u];
    v.sprite = id * 6u + face;
    v.flags = select(0u, FLAG_FLUID, (model.flags & MODEL_FLUID) != 0u);
    return v;
}

/// The engine cuts distant quads out itself, by their unmipped alpha.
fn cutoff(input: Input) -> f32 {
    return 0.0;
}

fn texture_uv(uv: vec2f, sprite: u32) -> vec2f {
    return uv;
}

fn distant_varyings(v: Vertex, input: Input) -> Varyings {
    let quad = quads[input.index >> 2u];
    let data = models[quad_model(quad)].faces[quad.x & 7u];
    let size = quad_size(quad);
    // A face short of its side cuts out once a quad spans more than one
    // voxel.
    let merged = any(size > vec2<u32>(0u)) && (data & (1u << 23u)) != 0u;
    let cut = merged || (data & (1u << 22u)) != 0u;
    let bits = size.x | (size.y << 4u) | select(0u, QUAD_CUTOUT, cut) | (((data >> 24u) & 3u) << 9u);
    var out = varyings(v, input);
    out.ids.w = (v.flags & ((1u << QUAD_SHIFT) - 1u)) | (bits << QUAD_SHIFT);
    return out;
}

/// Whether the chunks draw at or beyond eye-relative `position`: whether it
/// is nearer than the far side of their boxes, where the camera sees it.
fn within_chunks(position: vec3f) -> bool {
    let clip = scene.view_projection * vec4f(position + scene.camera_sub_pos, 1.0);
    if (clip.w <= 0.0 || any(abs(clip.xy) >= vec2f(clip.w))) {
        return false;
    }
    let size = vec2f(textureDimensions(depth_bound));
    let pixel = min((clip.xy / clip.w * 0.5 + 0.5) * size, size - 1.0);
    return max(clip.z / clip.w, 0.0) < textureLoad(depth_bound, vec2<i32>(pixel), 0);
}

/// The quad's tile repeated per voxel, cut out by its unmipped alpha, and
/// tinted where its model says; nothing nearer than the drawn chunks' far
/// side.
fn distant_surface(input: Varyings, front_facing: bool) -> Surface {
    var s = surface(input, front_facing);
    let bits = input.ids.w >> QUAD_SHIFT;
    s.flags = input.ids.w & ((1u << QUAD_SHIFT) - 1u);
    let atlas = TILE_SIZE * vec2f(vec2<u32>(ATLAS_COLUMNS, ATLAS_ROWS));
    // Mipped by how fast the unwrapped coordinate moves, taken before any
    // fragment leaves.
    let unwrapped = input.uv * FACE_SIZE / atlas;
    albedo_gradient = vec4f(dpdx(unwrapped), dpdy(unwrapped));
    let tile = trunc(input.uv);
    let size = vec2f((vec2<u32>(bits) >> vec2<u32>(0u, 4u)) & vec2<u32>(15u));
    if (any(clamp(tile, vec2f(0.0), size) != tile) || within_chunks(input.position)) {
        discard;
    }
    let model = s.sprite / 6u;
    let face = s.sprite % 6u;
    // Front is a face's outside, as the chunks'; a plant's quads show their
    // backs too.
    s.front_facing = front_facing != ((REVERSED_FACES & (1u << face)) != 0u);
    let origin = vec2f(vec2<u32>(model % ATLAS_COLUMNS, model / ATLAS_COLUMNS)) * TILE_SIZE
        + vec2f(vec2<u32>(face >> 1u, face & 1u)) * FACE_SIZE;
    s.uv = (origin + (input.uv - tile) * FACE_SIZE) / atlas;
    let texel = textureSampleLevel(draw_texture, draw_sampler, s.uv, 0.0);
    if (TRANSLUCENT) {
        if (texel.a == 0.0) {
            discard;
        }
    } else if ((bits & QUAD_CUTOUT) != 0u && texel.a <= 0.1) {
        discard;
    }
    // A grass block's side takes its tint only where its texture is grey.
    let colored = abs(texel.r - texel.g) >= 0.02 || abs(texel.g - texel.b) >= 0.02;
    if (((bits >> 9u) & 3u) == 1u && colored) {
        s.color = vec4f(1.0, 1.0, 1.0, s.color.a);
    }
    return s;
}
