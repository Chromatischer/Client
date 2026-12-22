#import pomme::geometry::{Vertex, Surface, draw_texture, draw_sampler}

fn sway(v: ptr<function, Vertex>) {
    (*v).position.y += textureSampleLevel(draw_texture, draw_sampler, vec2f(0.0), 0.0).r;
}

fn surface(s: Surface) -> vec4f {
    return s.color;
}
