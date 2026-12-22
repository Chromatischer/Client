#import pomme::fullscreen::Input
#import pomme::frame::frame
#import pack::pass::{lit, shadow, middle}

/// The lit frame, with four squares a fifth of its height at the bottom
/// left: the array's layers, then the middle one from its copy. Nearer the
/// sun is darker, white where nothing casts.
@fragment fn show(input: Input) -> @location(0) vec4f {
    let side = frame.screen.y * 0.2;
    let square = vec2f(input.frag.x, input.frag.y - (frame.screen.y - side)) / side;
    if (square.y < 0.0 || square.x >= 4.0) {
        return textureLoad(lit, vec2i(input.frag.xy), 0);
    }
    let index = i32(square.x);
    let at = vec2f(fract(square.x), square.y);
    if (at.x < 0.01 || at.y < 0.01) {
        return vec4f(1.0, 0.8, 0.0, 1.0);
    }
    var depth = 0.0;
    if (index < 3) {
        depth = textureLoad(shadow, vec2i(at * vec2f(textureDimensions(shadow))), index, 0);
    } else {
        depth = textureLoad(middle, vec2i(at * vec2f(textureDimensions(middle))), 0).r;
    }
    if (depth == 1.0) {
        return vec4f(1.0);
    }
    // 160 blocks around the eye along the light, of the boxes' 4096.
    return vec4f(vec3f(clamp((depth - 0.5) * 25.6 + 0.5, 0.0, 0.9)), 1.0);
}
