#import pomme::fullscreen::Input
#import pack::pass::light_previous

@fragment fn main(input: Input) -> @location(0) vec4f {
    return textureLoad(light_previous, vec2i(input.frag.xy), 0);
}
