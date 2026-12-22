// The engine's half of a geometry class's stages, ahead of its source's
// decoder: the varyings between them, and the `Vertex` and `Surface` they
// fill. `CLASS` comes before it.
#import pomme::geometry::{Vertex, Surface, project, draw_texture, STATE_NONE, SPRITE_NONE, FLAG_FLUID}
#import pomme::view::view

struct Varyings {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) light: vec2f,
    @location(5) ao_shade: vec2f,
    @location(6) overlay: vec4f,
    @location(7) @interpolate(flat) ids: vec4<u32>,
    @location(8) @interpolate(flat) cutoff: f32,
}

/// A vertex at eye-relative `position` with every other field defaulted.
fn defaults(position: vec3f) -> Vertex {
    var v: Vertex;
    v.position = position;
    v.clip = project(position);
    v.normal = vec3f(0.0, 1.0, 0.0);
    v.uv = vec2f(0.0);
    v.color = vec4f(1.0);
    v.light = vec2f(1.0);
    v.ao = 1.0;
    v.shade = 1.0;
    v.overlay = vec4f(0.0);
    v.class_id = CLASS;
    v.state = STATE_NONE;
    v.sprite = SPRITE_NONE;
    v.flags = 0u;
    return v;
}

/// What the vertex stage of a source passes on of `v`, decoded from `input`.
fn varyings(v: Vertex, input: Input) -> Varyings {
    return Varyings(
        v.clip,
        v.position,
        v.normal,
        v.uv,
        v.color,
        v.light,
        vec2f(v.ao, v.shade),
        v.overlay,
        vec4<u32>(v.class_id, v.state, v.sprite, v.flags),
        cutoff(input),
    );
}

fn surface(input: Varyings, front_facing: bool) -> Surface {
    var s: Surface;
    s.frag = input.clip;
    s.front_facing = front_facing;
    s.position = input.position;
    s.normal = direction(input.normal);
    s.uv = texture_uv(input.uv, input.ids.z);
    s.color = input.color;
    s.light = input.light;
    s.ao = input.ao_shade.x;
    s.shade = input.ao_shade.y;
    s.overlay = input.overlay;
    s.class_id = input.ids.x;
    s.state = input.ids.y;
    s.sprite = input.ids.z;
    s.flags = input.ids.w;
    s.cutoff = input.cutoff;
    return s;
}

/// A light lane (`LightLevels::lane`): block + sky * 256, each 0..240, plus
/// 65536 where directional shading is off; negative for emissive layers.
fn lane_light(lane: f32) -> vec2f {
    if (lane < 0.0) {
        return vec2f(1.0);
    }
    let l = lane % 65536.0;
    return vec2f(l % 256.0, floor(l / 256.0)) / 240.0;
}

/// What turns `model`'s normals: the inverse transpose of its upper 3x3,
/// up to a positive scale (its cofactors, flipped if it mirrors).
fn normal_matrix(model: mat4x4f) -> mat3x3f {
    let a = model[0].xyz;
    let b = model[1].xyz;
    let c = model[2].xyz;
    let bc = cross(b, c);
    return mat3x3f(bc, cross(c, a), cross(a, b)) * sign(dot(a, bc));
}

/// The unit direction of `v`, or up if it has none.
fn direction(v: vec3f) -> vec3f {
    let size = length(v);
    return select(vec3f(0.0, 1.0, 0.0), v / size, size > 0.0);
}
