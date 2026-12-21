#import pomme::fullscreen::Input
#import pomme::samplers::{linear_clamp, nearest_clamp}
#import pomme::view::{view, unproject, reproject}
#import pack::pass::{depth, noisy, average_previous, distance_previous}

struct Out {
    /// The average, and the frames in it.
    @location(0) average: vec4f,
    @location(1) distance: vec4f,
}

@fragment fn accumulate(input: Input) -> Out {
    let pixel = vec2i(input.frag.xy);
    let position = unproject(input.uv, textureLoad(depth, pixel, 0));
    let distance = length(position);
    let last = reproject(position);
    var history = vec4f(0.0);
    if (all(last.xy >= vec2f(0.0)) && all(last.xy <= vec2f(1.0))) {
        // What was there is the same surface if it was as far from where
        // the eye was. The clear is -1, which nothing is.
        let expected = length(position + view.motion);
        let found = textureSampleLevel(distance_previous, nearest_clamp, last.xy, 0.0).r;
        if (abs(found - expected) < 0.05 * expected) {
            history = textureSampleLevel(average_previous, linear_clamp, last.xy, 0.0);
        }
    }
    let count = min(history.a + 1.0, 64.0);
    let color = mix(history.rgb, textureLoad(noisy, pixel, 0).rgb, 1.0 / count);
    return Out(vec4f(color, count), vec4f(distance));
}
