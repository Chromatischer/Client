/// Per-frame engine values, the same in every pass and stage.
struct Frame {
    /// Render size: width, height, 1 / width, 1 / height.
    screen: vec4f,
    /// Output size, the same as `screen` while the frame renders at the
    /// output's size.
    output: vec4f,
    /// Wall seconds since the pack activated, wrapping to 0 every 3600 s.
    seconds: f32,
    /// Seconds since the last frame.
    delta: f32,
    /// Frames since the pack activated.
    index: u32,
    /// Loaded terrain's distance, in blocks.
    render_distance: f32,
    /// Distant terrain's distance, in blocks; 0 while it doesn't draw.
    distant_distance: f32,
}

@group(0) @binding(0) var<uniform> frame: Frame;
