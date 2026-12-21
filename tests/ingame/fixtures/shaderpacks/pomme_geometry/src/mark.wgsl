#import pomme::geometry::{Vertex, Surface, project, sample_albedo, cutout}

/// Toward the eye, so the entities pass vanilla's depth test where vanilla
/// drew them.
fn nudge(v: ptr<function, Vertex>) {
    (*v).position *= 0.995;
    (*v).clip = project((*v).position);
}

fn surface(s: Surface) -> vec4f {
    cutout(s, sample_albedo(s).a);
    return vec4f(1.0);
}
