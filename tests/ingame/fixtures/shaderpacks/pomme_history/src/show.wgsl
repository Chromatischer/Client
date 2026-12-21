#import pomme::fullscreen::Input
#import pomme::color::linear_to_srgb
#import pomme::frame::frame
#import pomme::samplers::nearest_clamp
#import pack::pass::{noisy, average, strip}

@fragment fn show(input: Input) -> @location(0) vec4f {
    let pixel = vec2i(input.frag.xy);
    if (input.frag.y > frame.screen.y - 16.0) {
        return textureSampleLevel(strip, nearest_clamp, vec2f(input.uv.x, 0.5), 0.0);
    }
    let mean = textureLoad(average, pixel, 0);
    if (input.uv.x < 0.25) {
        return vec4f(linear_to_srgb(textureLoad(noisy, pixel, 0).rgb), 1.0);
    }
    if (input.uv.x > 0.75) {
        return vec4f(vec3f(mean.a / 64.0), 1.0);
    }
    return vec4f(linear_to_srgb(mean.rgb), 1.0);
}
