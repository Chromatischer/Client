/// Toward the sun, unit length.
const SUN = vec3f(0.4242641, 0.7071068, 0.5656854);
/// Half the side of each cascade's box around the eye, in blocks.
const HALF_SIDES = array<f32, 3>(40.0, 220.0, 1600.0);
/// Half the boxes' depth along the light.
const HALF_DEPTH = 2048.0;

/// Eye-relative `position` in cascade `index`'s clip space, 0 nearest the
/// sun.
fn cascade_clip(position: vec3f, index: i32) -> vec3f {
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), SUN));
    let up = cross(SUN, right);
    let side = HALF_SIDES[index];
    return vec3f(
        dot(position, right) / side,
        -dot(position, up) / side,
        0.5 - dot(position, SUN) / (2.0 * HALF_DEPTH),
    );
}
