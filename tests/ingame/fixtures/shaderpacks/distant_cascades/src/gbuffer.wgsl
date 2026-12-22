#import pomme::geometry::{Surface, sample_albedo, cutout, CLASS_DISTANT_OPAQUE}

struct GBuffer {
    @location(0) albedo: vec4f,
    /// The light level in `w`.
    @location(1) normal: vec4f,
    /// 1 in `w` where something drew.
    @location(2) position: vec4f,
}

fn surface(s: Surface) -> GBuffer {
    let albedo = sample_albedo(s) * s.color;
    cutout(s, albedo.a);
    var color = albedo.rgb * s.ao;
    if (s.class_id == CLASS_DISTANT_OPAQUE) {
        color *= vec3f(1.0, 0.55, 0.75);
    }
    let light = max(s.light.y, s.light.x * 0.8);
    return GBuffer(vec4f(color, 1.0), vec4f(s.normal, light), vec4f(s.position, 1.0));
}
