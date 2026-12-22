#import pomme::geometry::{Surface, sample_albedo, cutout, CLASS_DISTANT_TRANSLUCENT, FLAG_FLUID}
#import pomme::frame::frame

fn surface(s: Surface) -> vec4f {
    let albedo = sample_albedo(s) * s.color;
    cutout(s, albedo.a);
    var color = albedo.rgb * s.shade * (0.3 + 0.7 * max(s.light.y, s.light.x * 0.8));
    if (s.class_id == CLASS_DISTANT_TRANSLUCENT) {
        color *= vec3f(1.0, 0.55, 0.75);
        // Faded with the terrain under it.
        let far = frame.distant_distance;
        let fade = 1.0 - smoothstep(0.9 * far, far, length(s.position.xz));
        return vec4f(color, albedo.a * fade);
    }
    // Still water reflects a little sky.
    if ((s.flags & FLAG_FLUID) != 0u && s.normal.y > 0.5) {
        color = mix(color, vec3f(0.6, 0.75, 1.0), 0.15);
    }
    return vec4f(color, albedo.a);
}
