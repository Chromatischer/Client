#import pomme::fullscreen::Input
#import pomme::samplers::linear_clamp
#import pack::pass::scene

@fragment fn main(input: Input) -> @location(0) vec4f {
    if (input.uv.x > 0.5) {
        return textureSample(scene, linear_clamp, input.uv);
    }
    return vec4f(0.0);
}
