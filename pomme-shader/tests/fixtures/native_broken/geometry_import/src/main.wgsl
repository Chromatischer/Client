#import pomme::pass::target_size
#import pomme::geometry::{Surface, sample_albedo}

fn surface(s: Surface) -> vec4f {
    return sample_albedo(s);
}
