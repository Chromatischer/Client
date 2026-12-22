#import pomme::geometry::{Surface, sample_albedo, cutout}

fn surface(s: Surface) -> vec4f {
    let albedo = sample_albedo(s) * s.color;
    cutout(s, albedo.a);
    let light = 0.3 + 0.7 * max(s.light.y, s.light.x * 0.8);
    return vec4f(albedo.rgb * s.ao * s.shade * light, albedo.a);
}
