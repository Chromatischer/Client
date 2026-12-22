//! The class view: a native pack of the engine's own that draws every
//! geometry class in a color of its own over the vanilla scene in dark
//! grey, so what a pack's `draw` selectors would name can be seen. What no
//! class draws yet, such as items and the sky, stays grey.

use std::collections::BTreeMap;

use pomme_shader::classes::{Class, Layer};
use pomme_shader::source::MemorySource;

use super::native::NativePack;

/// `class`'s color, 0 to 1, in the view and its legend.
pub fn color(class: Class) -> [f32; 3] {
    let rgb: u32 = match class {
        Class::TerrainOpaque => 0x3F9A5F,
        Class::TerrainCutout => 0xA8DB57,
        Class::TerrainTranslucent => 0x3C8EF0,
        Class::DistantOpaque => 0x8A6A3A,
        Class::DistantTranslucent => 0x1F3F8F,
        Class::BlockEntityCutout => 0xF29B38,
        Class::EntityCutout => 0xE2483F,
        Class::EntityTranslucent => 0xF58CC6,
        Class::EntityEyes => 0xFFFFFF,
        Class::EntityEnergy => 0x9A5BE8,
        Class::ParticleCutout => 0xF8E24A,
        Class::ParticleTranslucent => 0x33D1C4,
    };
    [16, 8, 0].map(|shift| (rgb >> shift & 0xFF) as f32 / 255.0)
}

const MANIFEST: &str = r#"
format = 1
id = "class_view"
name = "Class view"
version = "1.0"
catalog = "1.0"

[resources.classes]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[resources.class_depth]
kind = "texture"
format = "depth32float"
size = "screen"

[resources.final]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[programs.classes]
module = "src/classes.wgsl"
surface = "surface"

[[pass]]
name = "classes"
kind = "geometry"
program = "classes"
draw = ["*.opaque", "*.cutout", "*.translucent", "*.additive"]
color = ["classes"]
depth = "class_depth"

[[pass]]
name = "lay"
kind = "fullscreen"
module = "src/lay.wgsl"
entry = "lay"
reads = ["classes", "pomme:scene"]
color = ["final"]

[[pass]]
kind = "present"
source = "final"
"#;

/// Shaded by its normal, so the shapes stay readable. The colors, from
/// [`color`], and which classes blend are appended.
const CLASSES: &str = "
#import pomme::geometry::{Surface, sample_albedo, cutout}

fn surface(s: Surface) -> vec4f {
    let alpha = sample_albedo(s).a * s.color.a;
    cutout(s, alpha);
    let shade = 0.6 + 0.4 * abs(dot(s.normal, vec3f(0.36, 0.89, 0.27)));
    // What blends keeps its alpha, but at least half, to be seen.
    let cover = select(1.0, max(alpha, 0.5), BLENDS[s.class_id]);
    return vec4f(COLORS[s.class_id] * shade, cover);
}
";

const LAY: &str = "
#import pomme::fullscreen::Input
#import pomme::color::luminance
#import pack::pass::{classes, scene}

@fragment fn lay(input: Input) -> @location(0) vec4f {
    let pixel = vec2i(input.frag.xy);
    let grey = luminance(textureLoad(scene, pixel, 0).rgb) * 0.4;
    let drawn = textureLoad(classes, pixel, 0);
    return vec4f(vec3f(grey) * (1.0 - drawn.a) + drawn.rgb, 1.0);
}
";

fn source() -> MemorySource {
    let colors: Vec<String> = Class::ALL
        .into_iter()
        .map(|class| {
            let [r, g, b] = color(class);
            format!("vec3f({r:?}, {g:?}, {b:?})")
        })
        .collect();
    let blends = Class::ALL.map(|class| match class.layer() {
        Layer::Opaque | Layer::Cutout => "false",
        Layer::Translucent | Layer::Additive => "true",
    });
    let count = Class::ALL.len();
    let classes = format!(
        "{CLASSES}\nvar<private> COLORS: array<vec3f, {count}> = array({});\n\
         var<private> BLENDS: array<bool, {count}> = array({});\n",
        colors.join(", "),
        blends.join(", ")
    );
    let files = [
        (pomme_shader::native::MANIFEST, MANIFEST.to_owned()),
        ("src/classes.wgsl", classes),
        ("src/lay.wgsl", LAY.to_owned()),
    ];
    let files = files.map(|(path, text)| (path.to_owned(), text.into_bytes()));
    MemorySource::new(BTreeMap::from(files)).expect("the paths lie inside the pack")
}

/// Builds the view's pack; its pipelines are made as any native pack's.
pub fn load() -> Result<NativePack, String> {
    NativePack::from_source(&source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_class_view_builds_and_no_two_classes_look_alike() {
        if let Err(e) = load() {
            panic!("{e}");
        }
        for (i, a) in Class::ALL.into_iter().enumerate() {
            for b in Class::ALL.into_iter().skip(i + 1) {
                let distance: f32 = color(a)
                    .iter()
                    .zip(color(b))
                    .map(|(a, b)| (a - b).powi(2))
                    .sum();
                assert!(
                    distance.sqrt() > 0.25,
                    "{} looks like {}",
                    a.name(),
                    b.name()
                );
            }
        }
    }
}
