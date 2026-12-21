#import pomme::geometry::{Vertex, Surface, sample_albedo}

fn lift(v: Vertex) -> Vertex {
    var out = v;
    out.position.y += 1.0;
    return out;
}

fn surface(s: Surface) -> vec4f {
    return sample_albedo(s);
}
