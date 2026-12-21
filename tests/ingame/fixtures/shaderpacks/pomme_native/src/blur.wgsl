#import pack::pass::{bright, blurred}

/// A 9 × 9 box blur of `bright`.
@compute @workgroup_size(8, 8, 1)
fn blur(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(blurred);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    var sum = vec3f(0.0);
    for (var y = -4; y <= 4; y++) {
        for (var x = -4; x <= 4; x++) {
            let p = clamp(vec2i(id.xy) + vec2i(x, y), vec2i(0), vec2i(size) - 1);
            sum += textureLoad(bright, p, 0).rgb;
        }
    }
    textureStore(blurred, id.xy, vec4f(sum / 81.0, 1.0));
}
