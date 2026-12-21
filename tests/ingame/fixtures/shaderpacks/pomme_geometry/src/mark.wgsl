#import pomme::geometry::{Vertex, Surface, project, sample_albedo, cutout}
#import pack::pass::terrain_depth

/// Toward the eye, so the entities pass vanilla's depth test where vanilla
/// drew them.
fn nudge(v: ptr<function, Vertex>) {
    (*v).position *= 0.995;
    (*v).clip = project((*v).position);
}

fn surface(s: Surface) -> vec4f {
    cutout(s, sample_albedo(s).a);
    // Behind the solid terrain: hidden.
    if (s.frag.z > textureLoad(terrain_depth, vec2i(s.frag.xy), 0)) {
        discard;
    }
    return vec4f(1.0);
}
