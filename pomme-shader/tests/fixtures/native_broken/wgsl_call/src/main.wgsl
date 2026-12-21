fn shade(color: vec4f) -> vec4f { return color * 0.5; }
@fragment fn main() -> @location(0) vec4f { return shade(1u); }
