// Block entities: `EntityVertex`, placed by the draw's push constants.

struct Input {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    @location(2) normal: vec4f,
}

struct Draw {
    model: mat4x4f,
    tint: vec4f,
    overlay: vec4f,
    /// The texture's scroll in xy, the alpha cutoff, the light lane.
    params: vec4f,
}

var<immediate> draw: Draw;

fn decode(input: Input) -> Vertex {
    var v = defaults((draw.model * vec4f(input.position, 1.0)).xyz - view.eye);
    v.normal = direction(normal_matrix(draw.model) * input.normal.xyz);
    v.uv = input.uv + draw.params.xy;
    v.color = draw.tint;
    v.light = lane_light(draw.params.w);
    // The engine keeps how much of the color stays, as vanilla does.
    v.overlay = vec4f(draw.overlay.rgb, 1.0 - draw.overlay.a);
    return v;
}

fn cutoff(input: Input) -> f32 {
    return draw.params.z;
}

fn texture_uv(uv: vec2f, sprite: u32) -> vec2f {
    return uv;
}
