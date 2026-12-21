#import pomme::fullscreen::Input
#import pomme::color::srgb_to_linear
#import pomme::frame::frame
#import pack::pass::scene

/// PCG, a hash whose bits are all usable.
fn pcg(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

/// The scene, linear, each pixel scaled by a random 0 to 2 that averages 1.
@fragment fn noise(input: Input) -> @location(0) vec4f {
    let pixel = vec2u(input.frag.xy);
    let random = pcg(pixel.x + pcg(pixel.y + pcg(frame.index)));
    let color = srgb_to_linear(textureLoad(scene, pixel, 0).rgb);
    return vec4f(color * f32(random >> 16u) / 32767.5, 1.0);
}
