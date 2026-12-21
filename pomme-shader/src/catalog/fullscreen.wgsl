/// The input of a full-screen pass's fragment entry point.
struct Input {
    /// Framebuffer position: pixel centre in xy.
    @builtin(position) frag: vec4f,
    /// Texture coordinate, (0, 0) at the top left.
    @location(0) uv: vec2f,
}
