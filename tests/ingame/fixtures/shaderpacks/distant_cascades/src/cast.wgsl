#import pomme::geometry::{Vertex, Surface, sample_albedo, cutout}
#import pack::cascades::cascade_clip

fn near(v: ptr<function, Vertex>) {
    (*v).clip = vec4f(cascade_clip((*v).position, 0), 1.0);
}

fn middle(v: ptr<function, Vertex>) {
    (*v).clip = vec4f(cascade_clip((*v).position, 1), 1.0);
}

fn far(v: ptr<function, Vertex>) {
    (*v).clip = vec4f(cascade_clip((*v).position, 2), 1.0);
}

fn caster(s: Surface) {
    cutout(s, sample_albedo(s).a);
}
