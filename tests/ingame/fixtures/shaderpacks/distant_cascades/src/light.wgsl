#import pomme::fullscreen::Input
#import pomme::color::{srgb_to_linear, linear_to_srgb}
#import pomme::frame::frame
#import pack::cascades::{SUN, HALF_SIDES, HALF_DEPTH, cascade_clip}
#import pack::pass::{albedo, normal, position, shadow, scene}

/// How much of the sun reaches eye-relative `p`, whose surface faces `n`:
/// nine taps of the smallest cascade that holds them.
fn sunlight(p: vec3f, n: vec3f) -> f32 {
    let size = f32(textureDimensions(shadow).x);
    for (var i = 0; i < 3; i++) {
        let texel = 2.0 * HALF_SIDES[i] / size;
        let clip = cascade_clip(p + n * texel * 2.0, i);
        if (max(abs(clip.x), abs(clip.y)) > 1.0 - 4.0 / size) {
            continue;
        }
        let center = vec2i((clip.xy * 0.5 + 0.5) * size);
        let depth = clip.z - texel / HALF_DEPTH;
        var lit = 0.0;
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                lit += f32(textureLoad(shadow, center + vec2i(x, y), i, 0) >= depth);
            }
        }
        return lit / 9.0;
    }
    return 1.0;
}

@fragment fn light(input: Input) -> @location(0) vec4f {
    let pixel = vec2i(input.frag.xy);
    let sky = textureLoad(scene, pixel, 0).rgb;
    let p = textureLoad(position, pixel, 0);
    if (p.w == 0.0) {
        return vec4f(sky, 1.0);
    }
    let n = textureLoad(normal, pixel, 0);
    let sun = max(dot(n.xyz, SUN), 0.0) * sunlight(p.xyz, n.xyz);
    let base = srgb_to_linear(textureLoad(albedo, pixel, 0).rgb);
    let color = linear_to_srgb(base * n.w * (0.25 + 1.1 * sun));
    // Into what vanilla drew over the last tenth of the distant terrain.
    let far = max(frame.distant_distance, frame.render_distance);
    let fade = smoothstep(0.9 * far, far, length(p.xz)) * f32(frame.distant_distance > 0.0);
    return vec4f(mix(color, sky, fade), 1.0);
}
