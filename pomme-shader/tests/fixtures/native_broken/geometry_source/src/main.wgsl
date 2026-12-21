#import pomme::geometry::{Vertex, Surface}
#import pomme::source::decode

fn sway(v: ptr<function, Vertex>) {
}

fn surface(s: Surface) -> vec4f {
    return s.color;
}
