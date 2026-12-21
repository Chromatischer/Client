struct Out {
    @location(0) full: vec4f,
    @location(1) half: vec4f,
}

@fragment fn main() -> Out {
    return Out(vec4f(1.0), vec4f(0.5));
}
