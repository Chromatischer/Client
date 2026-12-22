#import pomme::fullscreen::Input
#import pomme::color::{srgb_to_linear, linear_to_srgb}
#import pomme::view::unproject
#import pack::pass::{albedo, normal, solid_depth, terrain_depth, marks, scene, depth}

const SUN = vec3f(0.36, 0.86, 0.36);

@fragment fn light(input: Input) -> @location(0) vec4f {
    let pixel = vec2i(input.frag.xy);
    let own = textureLoad(solid_depth, pixel, 0);
    let vanilla = textureLoad(depth, pixel, 0);
    if (input.uv.y > 0.9 && input.uv.x > 0.75) {
        // The solid terrain's distance, white from 64 blocks.
        let terrain = textureLoad(terrain_depth, pixel, 0);
        return vec4f(vec3f(min(length(unproject(input.uv, terrain)) / 64.0, 1.0)), 1.0);
    }
    if (input.uv.y > 0.9) {
        // Black where the pack's depth is vanilla's.
        return vec4f(vec3f(clamp(abs(own - vanilla) * 2000.0, 0.0, 1.0)), 1.0);
    }
    let g = textureLoad(normal, pixel, 0);
    if (input.uv.x > 0.75) {
        return vec4f(g.xyz * 0.5 + 0.5, 1.0);
    }
    var color = srgb_to_linear(textureLoad(scene, pixel, 0).rgb);
    if (own < 1.0) {
        // A blue haze with distance, from the position the depth gives.
        let distance = length(unproject(input.uv, own));
        let base = srgb_to_linear(textureLoad(albedo, pixel, 0).rgb);
        let lit = base * (0.25 + 0.75 * g.w * (0.4 + 0.6 * max(dot(g.xyz, SUN), 0.0)));
        color = mix(lit, vec3f(0.35, 0.45, 0.7), clamp(distance / 400.0, 0.0, 0.5));
    }
    if (textureLoad(marks, pixel, 0).r > 0.5) {
        color = mix(color, vec3f(1.0, 0.05, 0.05), 0.5);
    }
    return vec4f(linear_to_srgb(color), 1.0);
}
