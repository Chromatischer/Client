#import pomme::fullscreen::Input
#import pack::pass::shadow

/// The middle cascade, bound alone, at a quarter of its size.
@fragment fn copy_middle(input: Input) -> @location(0) f32 {
    return textureLoad(shadow, vec2i(input.uv * vec2f(textureDimensions(shadow))), 0);
}
