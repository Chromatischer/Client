/// The camera geometry passes draw from, this frame.
///
/// Geometry is placed relative to the eye: `Vertex.position` and
/// `Surface.position` are world space minus the eye. A point's world
/// position is `vec3f(view.origin) + view.eye + position`.
struct View {
    /// Eye-relative world space to clip space: x and y -1..1, y down, and
    /// depth 0 at the near plane to 1 at the far plane, as `pomme:depth`.
    view_projection: mat4x4f,
    /// Clip space back to eye-relative world space.
    inverse_view_projection: mat4x4f,
    /// The eye relative to `origin`.
    eye: vec3f,
    /// The near plane's distance, in blocks.
    near: f32,
    /// A block near the eye that the engine places geometry from.
    origin: vec3<i32>,
    /// The far plane's distance, in blocks.
    far: f32,
}

@group(0) @binding(5) var<uniform> view: View;

/// The eye-relative world position of a pixel at `uv` ((0, 0) at the top
/// left) with depth `depth`, as `pomme:depth` or a geometry pass's depth
/// holds it.
fn unproject(uv: vec2f, depth: f32) -> vec3f {
    let clip = vec4f(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, depth, 1.0);
    let position = view.inverse_view_projection * clip;
    return position.xyz / position.w;
}
