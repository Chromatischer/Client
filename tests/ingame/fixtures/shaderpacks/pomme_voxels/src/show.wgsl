#import pomme::color::{linear_to_srgb, srgb_to_linear}
#import pomme::fullscreen::Input
#import pomme::textures::sprite_color
#import pomme::view::unproject
#import pomme::voxels::{voxel_face_sprite, voxel_face_uv, voxel_material, voxel_position, voxel_size, voxel_window}
#import pack::march::{pixel_ray, MISS}
#import pack::pass::{depth, hits, light, scene}

@fragment
fn show(input: Input) -> @location(0) vec4f {
    let texel = vec2u(input.frag.xy);
    let size = vec2f(textureDimensions(hits));
    let hit = textureLoad(hits, texel, 0);
    let face = u32(hit.y);
    if (input.frag.y > size.y - 8.0) {
        let slots = voxel_size() / 16;
        let held = 1.0 - f32(voxel_window.pending) / f32(slots.x * slots.y * slots.z);
        return select(vec4f(0.1, 0.1, 0.3, 1.0), vec4f(0.1, 0.9, 0.2, 1.0), input.uv.x < held);
    }
    if (input.uv.x < 1.0 / 3.0) {
        return textureLoad(scene, texel, 0);
    }
    if (input.uv.x < 2.0 / 3.0) {
        if (face == MISS) {
            return vec4f(0.6, 0.75, 1.0, 1.0);
        }
        let p = voxel_position(pixel_ray(input.uv) * hit.x);
        let state = u32(hit.z);
        let m = voxel_material(state);
        var color = srgb_to_linear(sprite_color(voxel_face_sprite(state, face), voxel_face_uv(face, fract(p))).rgb);
        color *= select(vec3f(1.0), m.tint, ((m.tinted_faces >> face) & 1u) != 0u);
        let lit = textureLoad(light, texel, 0).rgb + m.emission_color * f32(m.emission) / 15.0 + 0.03;
        return vec4f(linear_to_srgb(min(color * lit * 1.3, vec3f(1.0))), 1.0);
    }
    if (hit.w == 0.0) {
        return vec4f(1.0, 0.0, 1.0, 1.0);
    }
    let z = textureLoad(depth, texel, 0);
    let drawn = z < 1.0;
    let far = length(unproject(input.uv, z));
    if (face == MISS) {
        return select(vec4f(0.2, 0.4, 0.9, 1.0), vec4f(0.9, 0.8, 0.1, 1.0), drawn);
    }
    let agree = drawn && abs(far - hit.x) < 0.1 + hit.x * 0.01;
    let nearer = drawn && far < hit.x;
    return select(select(vec4f(0.9, 0.1, 0.1, 1.0), vec4f(0.9, 0.8, 0.1, 1.0), nearer), vec4f(0.1, 0.6, 0.2, 1.0), agree);
}
