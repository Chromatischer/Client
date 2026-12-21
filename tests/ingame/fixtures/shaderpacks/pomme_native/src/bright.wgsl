#import pomme::fullscreen::Input
#import pomme::samplers::linear_clamp
#import pomme::color::{srgb_to_linear, luminance}
#import pack::pass::scene

/// The scene's bright parts, linear.
@fragment fn bright(input: Input) -> @location(0) vec4f {
    let color = srgb_to_linear(textureSampleLevel(scene, linear_clamp, input.uv, 0.0).rgb);
    return vec4f(color * smoothstep(0.25, 0.75, luminance(color)), 1.0);
}
