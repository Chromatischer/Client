#import pomme::fullscreen::Input
#import pomme::samplers::linear_clamp
#import pomme::color::{srgb_to_linear, linear_to_srgb, luminance}
#import pack::pass::{scene, depth, blurred}

@fragment fn combine(input: Input) -> @location(0) vec4f {
    let pixel = vec2i(input.frag.xy);
    let color = srgb_to_linear(textureLoad(scene, pixel, 0).rgb);
    if (input.uv.x < 0.5) {
        return vec4f(linear_to_srgb(vec3f(luminance(color))), 1.0);
    }
    if (input.uv.y > 0.9) {
        // Near black, far and sky white.
        return vec4f(vec3f(pow(textureLoad(depth, pixel, 0), 256.0)), 1.0);
    }
    let glow = textureSampleLevel(blurred, linear_clamp, input.uv, 0.0).rgb;
    return vec4f(linear_to_srgb(color + glow), 1.0);
}
