#import pomme::geometry::{Surface, sample_albedo, cutout}

fn surface(s: Surface) {
    cutout(s, sample_albedo(s).a);
}
