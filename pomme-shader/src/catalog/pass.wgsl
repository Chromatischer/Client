/// Per-pass engine values, as push constants.
struct PassConstants {
    /// The pass's target size: width, height, 1 / width, 1 / height. A
    /// compute pass's is its first write's.
    target_size: vec4f,
}

var<immediate> pass_constants: PassConstants;

/// The running pass's target size: width, height, 1 / width, 1 / height.
fn target_size() -> vec4f {
    return pass_constants.target_size;
}
