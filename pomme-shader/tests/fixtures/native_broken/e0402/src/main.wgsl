#import pomme::fullscreen::Input

@fragment fn main(input: Input) -> @location(0) vec4f {
    return textureLoad(scene, vec2i(input.frag.xy), 0);
}
