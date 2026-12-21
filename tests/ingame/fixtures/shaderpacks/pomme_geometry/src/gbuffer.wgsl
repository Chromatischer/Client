#import pomme::geometry::{Surface, sample_albedo, cutout}

struct GBuffer {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
}

fn surface(s: Surface) -> GBuffer {
    let albedo = sample_albedo(s) * s.color;
    cutout(s, albedo.a);
    let color = albedo.rgb * s.ao * s.shade;
    return GBuffer(vec4f(color, 1.0), vec4f(s.normal, max(s.light.y, s.light.x * 0.8)));
}
