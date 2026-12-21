#import pomme::fullscreen::Input
#import pack::pass::output

@fragment fn feedback(input: Input) -> @location(0) vec4f {
    return textureLoad(output, vec2i(input.frag.xy), 0) * 0.5;
}
