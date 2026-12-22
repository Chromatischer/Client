// Particles: `ParticleVertex`, billboard corners relative to the anchor.
// `CUTOFF` comes before it.

struct Input {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
    @location(3) light: f32,
}

fn decode(input: Input) -> Vertex {
    var v = defaults(input.position - view.eye);
    v.normal = direction(view.eye - input.position);
    v.uv = input.uv;
    v.color = input.color;
    v.light = lane_light(input.light);
    return v;
}

fn cutoff(input: Input) -> f32 {
    return CUTOFF;
}

fn texture_uv(uv: vec2f, sprite: u32) -> vec2f {
    return uv;
}
