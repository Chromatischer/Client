// Entities: `EntityVertex` and the entity renderer's instance per model
// part.

struct Input {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    @location(2) normal: vec4f,
    @location(3) model_0: vec4f,
    @location(4) model_1: vec4f,
    @location(5) model_2: vec4f,
    @location(6) model_3: vec4f,
    @location(7) tint: vec4f,
    @location(8) overlay: vec4f,
    /// The texture's scroll in xy, the alpha cutoff, the light lane.
    @location(9) params: vec4f,
}

fn decode(input: Input) -> Vertex {
    let model = mat4x4f(input.model_0, input.model_1, input.model_2, input.model_3);
    var v = defaults((model * vec4f(input.position, 1.0)).xyz - view.eye);
    v.normal = direction(normal_matrix(model) * input.normal.xyz);
    v.uv = input.uv + input.params.xy;
    v.color = input.tint;
    v.light = lane_light(input.params.w);
    // The engine keeps how much of the color stays, as vanilla does.
    v.overlay = vec4f(input.overlay.rgb, 1.0 - input.overlay.a);
    return v;
}

fn cutoff(input: Input) -> f32 {
    return input.params.z;
}

fn texture_uv(uv: vec2f, sprite: u32) -> vec2f {
    return uv;
}
