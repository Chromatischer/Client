/// sRGB-encoded color to linear.
fn srgb_to_linear(c: vec3f) -> vec3f {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3f(2.4));
    return select(high, low, c <= vec3f(0.04045));
}

/// Linear color to sRGB encoding.
fn linear_to_srgb(c: vec3f) -> vec3f {
    let x = max(c, vec3f(0.0));
    let low = x * 12.92;
    let high = 1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055;
    return select(high, low, x <= vec3f(0.0031308));
}

/// Relative luminance of a linear color (Rec. 709 primaries).
fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}
