#import pomme::fullscreen::Input
#import pack::pass::light

@fragment fn main(input: Input) -> @location(0) vec4f {
    return textureLoad(light, vec2i(input.frag.xy), 0);
}
