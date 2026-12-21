struct Output {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> Output {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Output(vec4f(uv * 2.0 - 1.0, 0.0, 1.0), uv);
}
