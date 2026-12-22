#import pomme::view::{view, unproject}
#import pomme::voxels::{voxel_box, voxel_exit, voxel_face_sprite, voxel_face_uv, voxel_inside, voxel_material, voxel_state, VOXEL_CUTOUT, VOXEL_EMPTY, VOXEL_OPAQUE, VOXEL_PARTIAL, VOXEL_WATER}
#import pomme::textures::sprite_color

/// No face: the ray hit nothing.
const MISS: u32 = 7u;

struct Hit {
    distance: f32,
    /// The face it entered by, or `MISS`.
    face: u32,
    state: u32,
}

/// The direction the pixel at `uv` looks along.
fn pixel_ray(uv: vec2f) -> vec3f {
    return normalize(unproject(uv, 0.5));
}

fn face_normal(face: u32) -> vec3f {
    let axis = array<u32, 3>(1u, 2u, 0u)[min(face / 2u, 2u)];
    var normal = vec3f(0.0);
    normal[axis] = f32(face & 1u) * 2.0 - 1.0;
    return normal;
}

/// The face a ray along `direction` enters a block by when it crosses a side
/// on `axis`.
fn entered(axis: u32, direction: vec3f) -> u32 {
    let pair = array<u32, 3>(2u, 0u, 1u)[axis];
    return pair * 2u + select(1u, 0u, direction[axis] > 0.0);
}

/// Where the ray meets the solid octants of voxel `v` from `distance` on: how
/// far and on which axis; 3 if it passes them.
fn octants(solid: u32, v: vec3<i32>, start: vec3f, direction: vec3f, distance: f32, axis: u32) -> vec2f {
    let d = select(direction, vec3f(1e-20), abs(direction) < vec3f(1e-20));
    var t = distance;
    var side = axis;
    for (var i = 0u; i < 4u; i++) {
        let p = floor((start + d * (t + 1e-4) - vec3f(v)) * 2.0);
        if (any(p < vec3f(0.0)) || any(p > vec3f(1.0))) {
            break;
        }
        let c = vec3<u32>(p);
        if (((solid >> (c.x | c.y << 1u | c.z << 2u)) & 1u) != 0u) {
            return vec2f(t, f32(side));
        }
        let ends = (vec3f(v) + (p + vec3f(d > vec3f(0.0))) * 0.5 - start) / d;
        side = select(select(2u, 1u, ends.y <= ends.z), 0u, ends.x <= ends.y && ends.x <= ends.z);
        t = ends[side];
    }
    return vec2f(t, 3.0);
}

/// The first block a ray from window position `start` meets within `limit`
/// blocks, not counting the one it starts in. With `skip` it crosses empty
/// boxes whole, otherwise it visits every voxel.
fn march(start: vec3f, direction: vec3f, limit: f32, skip: bool) -> Hit {
    var v = vec3<i32>(floor(start));
    var distance = 0.0;
    var axis = 3u;
    for (var i = 0u; i < 900u; i++) {
        if (!voxel_inside(v) || distance > limit) {
            break;
        }
        var box = voxel_box(v);
        if (box.occupied && axis < 3u) {
            let state = voxel_state(v);
            let m = voxel_material(state);
            let face = entered(axis, direction);
            if (m.kind == VOXEL_OPAQUE || m.kind == VOXEL_WATER) {
                return Hit(distance, face, state);
            }
            if (m.kind == VOXEL_CUTOUT) {
                let uv = voxel_face_uv(face, start + direction * distance - vec3f(v));
                if (sprite_color(voxel_face_sprite(state, face), uv).a >= 0.5) {
                    return Hit(distance, face, state);
                }
            }
            if (m.kind == VOXEL_PARTIAL) {
                let hit = octants(m.octants, v, start, direction, distance, axis);
                if (hit.y < 3.0) {
                    return Hit(hit.x, entered(u32(hit.y), direction), state);
                }
            }
        }
        if (!skip) {
            box.low = v;
            box.high = v + 1;
        }
        let exit = voxel_exit(box, start, direction);
        v = exit.voxel;
        distance = exit.distance;
        axis = exit.axis;
    }
    return Hit(distance, MISS, 0u);
}
