#import pomme::fullscreen::Input
#import pack::pass::shadow

@fragment fn main(input: Input) -> @location(0) vec4f {
    return vec4f(textureLoad(shadow, vec2i(input.frag.xy), 0, 0));
}
