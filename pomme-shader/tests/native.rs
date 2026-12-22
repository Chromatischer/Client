use std::collections::BTreeMap;
use std::path::Path;

use pomme_shader::graph::{LoadOp, StoreOp, Use, compile};
use pomme_shader::ir::*;
use pomme_shader::native::{self, ENGINE_DEPTH, ENGINE_FRAME, SCENE};
use pomme_shader::source::{FolderSource, MemorySource};

fn memory(files: &[(&str, &str)]) -> MemorySource {
    MemorySource::new(
        files
            .iter()
            .map(|(path, text)| ((*path).to_owned(), text.as_bytes().to_vec()))
            .collect(),
    )
    .expect("the paths are fine")
}

const HEADER: &str = r#"format = 1
id = "test"
name = "Test"
version = "0.1.0"
catalog = "1.0"
"#;

fn built(files: &[(&str, &str)]) -> native::Pack {
    let source = memory(files);
    native::build(&source).unwrap_or_else(|d| panic!("{}", native::render(&d, &source)))
}

fn pass<'a>(graph: &'a FrameGraph, name: &str) -> &'a Pass {
    graph
        .passes
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no pass `{name}`"))
}

/// The in-game fixture pack: a full-screen pass over the scene, a compute
/// pass, a full-screen pass over the scene, the depth and the compute
/// pass's output, then the present pass.
#[test]
fn the_fixture_pack_builds() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/ingame/fixtures/shaderpacks/pomme_native");
    let source = FolderSource::open(&path).expect("the fixture opens");
    let pack = native::build(&source).unwrap_or_else(|d| panic!("{}", native::render(&d, &source)));
    assert_eq!(pack.id, "pomme_native");
    let graph = &pack.graph;
    let names: Vec<&str> = graph.passes.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, [SCENE, "bright", "blur", "combine", "present"]);
    let blur = pass(graph, "blur");
    let PassKind::Compute { shader, dispatch } = &blur.kind else {
        panic!("blur is a compute pass");
    };
    assert_eq!(graph.shader(*shader).workgroup_size, [8, 8, 1]);
    assert!(matches!(dispatch, Dispatch::Invocations(_)));
    let combine = graph.shader(match pass(graph, "combine").kind {
        PassKind::Fullscreen { fragment, .. } => fragment,
        _ => panic!("combine is full-screen"),
    });
    let sources: Vec<&BindingSource> = combine.bindings.iter().map(|b| &b.source).collect();
    assert!(sources.contains(&&BindingSource::Engine(EngineBinding::LinearClamp)));
    assert_eq!(
        combine.bindings.iter().filter(|b| b.group == 1).count(),
        3,
        "scene, depth and blurred"
    );
    let engine: Vec<&str> = graph
        .resources
        .iter()
        .filter_map(|r| match &r.kind {
            ResourceKind::Engine { name, .. } => Some(name.as_str()),
            ResourceKind::Texture(_) => None,
        })
        .collect();
    assert_eq!(engine, [ENGINE_FRAME, ENGINE_DEPTH]);
    // The SPIR-V entry point is `main`, as the RHI expects.
    let spirv = &graph.shader(*shader).spirv;
    let words: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(words.windows(5).any(|w| w == b"main\0"));
}

/// The scene copy is the first pass, the present pass clears the frame and
/// is last, and a transient written whole by a compute pass discards.
#[test]
fn the_compiled_pack_copies_the_scene_and_presents_last() {
    let pack = built(&[
        (
            "pomme-shader.toml",
            &format!(
                "{HEADER}{}",
                r#"
[resources.a]
kind = "texture"
format = "rgba16float"
size = "screen"
mips = 2

[resources.b]
kind = "texture"
format = "rgba16float"
size = ["screen / 2", "screen / 2"]

[[pass]]
name = "seed"
kind = "fullscreen"
module = "src/main.wgsl"
entry = "seed"
reads = ["pomme:scene"]
color = ["a"]

[[pass]]
name = "shrink"
kind = "copy"
from = "a"
to = { resource = "a", mip = 1 }

[[pass]]
name = "grow"
kind = "compute"
module = "src/grow.wgsl"
entry = "grow"
reads = [{ resource = "a", mip = 1 }]
writes = ["b"]
dispatch = [60, 34, 1]

[[pass]]
kind = "present"
source = "b"
encoding = "linear"
"#
            ),
        ),
        (
            "src/main.wgsl",
            r#"#import pomme::fullscreen::Input
#import pomme::frame::frame
#import pomme::pass::target_size
#import pack::pass::scene

@fragment fn seed(input: Input) -> @location(0) vec4f {
    return textureLoad(scene, vec2i(input.frag.xy), 0) * f32(frame.index % 2u) * target_size().x;
}
"#,
        ),
        (
            "src/grow.wgsl",
            r#"#import pack::pass::{a, b}

@compute @workgroup_size(16, 16, 1)
fn grow(@builtin(global_invocation_id) id: vec3u) {
    textureStore(b, id.xy, textureLoad(a, vec2i(id.xy), 0));
}
"#,
        ),
    ]);
    let graph = &pack.graph;
    let names: Vec<&str> = graph.passes.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, [SCENE, "seed", "shrink", "grow", "present"]);
    let seed = match pass(graph, "seed").kind {
        PassKind::Fullscreen { fragment, .. } => graph.shader(fragment),
        _ => panic!("seed is full-screen"),
    };
    assert_eq!(seed.push_constants, 16);
    assert!(
        seed.bindings
            .iter()
            .any(|b| b.source == BindingSource::Engine(EngineBinding::Frame))
    );
    let compiled = compile(graph).expect("the pack's graph compiles");
    let present = compiled.passes.last().expect("a pass");
    assert!(matches!(present.color[0].load, LoadOp::Clear(_)));
    assert_eq!(present.color[0].store, StoreOp::Store);
    // The copy reads mip 0, which the seed pass stored for it.
    assert_eq!(compiled.passes[1].color[0].store, StoreOp::Store);
    let grow = &compiled.passes[3];
    assert!(
        grow.barriers
            .iter()
            .any(|b| b.from == Use::CopyDst && b.to == Use::ComputeRead)
    );
    assert!(
        grow.barriers
            .iter()
            .any(|b| b.from == Use::Undefined && b.to == Use::StorageWrite)
    );
}

/// Each broken pack reports exactly its one expected code, at the place
/// `diagnostic.txt` shows. `UPDATE_SHADER_GOLDENS=1` rewrites the goldens.
#[test]
fn broken_packs_explain_themselves() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/native_broken");
    let mut paths: Vec<_> = std::fs::read_dir(&root)
        .expect("the fixtures are there")
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.is_dir())
        .collect();
    paths.sort();
    assert!(paths.len() >= 20);
    let mut failures = Vec::new();
    for path in paths {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let expected = std::fs::read_to_string(path.join("expected-code")).expect("expected-code");
        let source = FolderSource::open(&path).expect("the pack opens");
        let diagnostics = match native::build(&source) {
            Ok(_) => {
                failures.push(format!("{name}: built"));
                continue;
            }
            Err(d) => d,
        };
        let rendered = native::render(&diagnostics, &source);
        let codes: Vec<&str> = diagnostics.iter().map(|d| d.code).collect();
        if codes != [expected.trim()] {
            failures.push(format!(
                "{name}: expected {}, got {codes:?}\n{rendered}",
                expected.trim()
            ));
            continue;
        }
        let golden = path.join("diagnostic.txt");
        if std::env::var_os("UPDATE_SHADER_GOLDENS").is_some() {
            std::fs::write(&golden, &rendered).expect("the golden is written");
        }
        let want = std::fs::read_to_string(&golden).unwrap_or_default();
        if rendered != want {
            failures.push(format!("{name}: the diagnostic changed:\n{rendered}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// A pack's own resources can't use the engine's names, and only the
/// present pass writes the frame.
#[test]
fn engine_images_are_read_only() {
    let source = memory(&[(
        "pomme-shader.toml",
        &format!(
            "{HEADER}{}",
            r#"
[[pass]]
name = "copy"
kind = "copy"
from = "pomme:depth"
to = "pomme:scene"

[[pass]]
kind = "present"
source = "pomme:scene"
"#
        ),
    )]);
    let diagnostics = native::build(&source).expect_err("it writes an engine image");
    let codes: Vec<&str> = diagnostics.iter().map(|d| d.code).collect();
    assert_eq!(codes, ["E0212"]);
    let span = diagnostics[0].span.as_ref().expect("a place");
    assert_eq!((span.file.as_str(), span.line), ("pomme-shader.toml", 11));
}

/// The graph copies depth for Iris packs, but a native pack's copies stay
/// color: the executor blits.
#[test]
fn native_copies_are_of_color() {
    let source = memory(&[(
        "pomme-shader.toml",
        &format!(
            "{HEADER}{}",
            r#"
[resources.depth_copy]
kind = "texture"
format = "depth32float"
size = "screen"

[[pass]]
name = "copy"
kind = "copy"
from = "pomme:depth"
to = "depth_copy"

[[pass]]
kind = "present"
source = "pomme:scene"
"#
        ),
    )]);
    let diagnostics = native::build(&source).expect_err("it copies depth");
    let codes: Vec<&str> = diagnostics.iter().map(|d| d.code).collect();
    assert_eq!(
        codes,
        ["E0212"],
        "{}",
        native::render(&diagnostics, &source)
    );
    assert!(diagnostics[0].message.contains("copies are of color"));

    // Nor do they copy what not every device can filter, even exactly.
    let source = memory(&[(
        "pomme-shader.toml",
        &format!(
            "{HEADER}{}",
            r#"
[resources.a]
kind = "texture"
format = "rgba32float"
size = "screen"

[resources.b]
kind = "texture"
format = "rgba32float"
size = "screen"

[[pass]]
name = "copy"
kind = "copy"
from = "a"
to = "b"

[[pass]]
kind = "present"
source = "pomme:scene"
"#
        ),
    )]);
    let diagnostics = native::build(&source).expect_err("it copies rgba32float");
    let codes: Vec<&str> = diagnostics.iter().map(|d| d.code).collect();
    assert_eq!(
        codes,
        ["E0212"],
        "{}",
        native::render(&diagnostics, &source)
    );
    assert!(diagnostics[0].message.contains("filter"));
}

/// What `render` prints: the code, the message, the line with carets, and
/// the help.
#[test]
fn diagnostics_render_like_rustc() {
    let source = memory(&[("pomme-shader.toml", "format = 1\nid = \"x\"\n")]);
    let diagnostics = native::build(&source).expect_err("much is missing");
    let rendered = native::render(&diagnostics, &source);
    assert!(
        rendered.contains("error[E0103]: the manifest needs `catalog`"),
        "{rendered}"
    );
    let files: BTreeMap<String, String> = BTreeMap::new();
    assert!(
        diagnostics
            .iter()
            .all(|d| d.render(&files).starts_with("error[E01"))
    );
}

/// The codes a pack with `manifest` (after the header) and `src/main.wgsl`
/// reports, or none if it builds.
fn codes(manifest: &str, wgsl: &str) -> Vec<&'static str> {
    let source = memory(&[
        ("pomme-shader.toml", &format!("{HEADER}{manifest}")),
        ("src/main.wgsl", wgsl),
    ]);
    match native::build(&source) {
        Ok(_) => Vec::new(),
        Err(d) => {
            eprintln!("{}", native::render(&d, &source));
            d.iter().map(|d| d.code).collect()
        }
    }
}

/// One full-screen pass into `output`, then the present pass.
const DRAW: &str = r#"
[resources.output]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[[pass]]
name = "draw"
kind = "fullscreen"
module = "src/main.wgsl"
entry = "main"
color = ["output"]

[[pass]]
kind = "present"
source = "output"
"#;

/// Targets whose sizes agree at common resolutions and not at 3840 × 2160
/// can't share a pass; two written the same can.
#[test]
fn targets_that_only_nearly_match_in_size_are_refused() {
    let manifest = |size: &str| {
        DRAW.replace(r#"color = ["output"]"#, r#"color = ["output", "nearly"]"#)
            + &format!(
                r#"
[resources.nearly]
kind = "texture"
format = "rgba8unorm"
size = "{size}"
"#
            )
    };
    let wgsl = r"
struct Out {
    @location(0) a: vec4f,
    @location(1) b: vec4f,
}

@fragment
fn main() -> Out {
    return Out(vec4f(1.0), vec4f(1.0));
}
";
    assert_eq!(codes(&manifest("screen"), wgsl), [""; 0]);
    assert_eq!(codes(&manifest("screen * 0.9997"), wgsl), ["E0215"]);
}

/// `let` chains that double their uses, and calls that fan out like a
/// diamond, are explained in linear time: a pack can't hang the client.
#[test]
fn uniformity_checks_are_linear() {
    let mut doubling = String::from(
        "#import pomme::frame::frame\n@fragment fn main() -> @location(0) vec4f {\n    let x0 = frame.seconds;\n",
    );
    for i in 1..=48 {
        doubling.push_str(&format!("    let x{i} = x{} + x{};\n", i - 1, i - 1));
    }
    doubling.push_str(
        "    if (x48 > 0.0) {\n        return vec4f(1.0);\n    }\n    return vec4f(0.0);\n}\n",
    );
    assert_eq!(codes(DRAW, &doubling), Vec::<&str>::new());

    let mut diamond = String::from("fn g48() -> f32 {\n    return 1.0;\n}\n");
    for i in (0..48).rev() {
        diamond.push_str(&format!(
            "fn g{i}() -> f32 {{\n    return g{}() + g{}();\n}}\n",
            i + 1,
            i + 1
        ));
    }
    diamond.push_str("@fragment fn main() -> @location(0) vec4f {\n    return vec4f(g0());\n}\n");
    assert_eq!(codes(DRAW, &diamond), Vec::<&str>::new());
}

/// Calls whose argument uniformity doubles at each level would give 2^28
/// patterns; past a budget the check stays bounded and still sound.
#[test]
fn uniformity_argument_patterns_are_bounded() {
    const LEVELS: usize = 28;
    let chain = |bottom: &str| {
        let params: Vec<_> = (0..LEVELS).map(|i| format!("p{i}: f32")).collect();
        let params = params.join(", ");
        let mut wgsl = String::from(
            "#import pomme::fullscreen::Input\n#import pomme::samplers::linear_clamp\n#import pack::pass::scene\n",
        );
        wgsl.push_str(&format!(
            "fn g{LEVELS}({params}) -> f32 {{\n{bottom}    return 1.0;\n}}\n"
        ));
        for level in (0..LEVELS).rev() {
            let pass = |uniform: bool| {
                let args: Vec<_> = (0..LEVELS)
                    .map(|i| {
                        if uniform && i == level {
                            "0.0".to_owned()
                        } else {
                            format!("p{i}")
                        }
                    })
                    .collect();
                format!("g{}({})", level + 1, args.join(", "))
            };
            wgsl.push_str(&format!(
                "fn g{level}({params}) -> f32 {{\n    return {} + {};\n}}\n",
                pass(true),
                pass(false)
            ));
        }
        let varying = vec!["input.uv.x"; LEVELS].join(", ");
        wgsl.push_str(&format!(
            "@fragment fn main(input: Input) -> @location(0) vec4f {{\n    return vec4f(g0({varying}));\n}}\n"
        ));
        wgsl
    };
    let reads = DRAW.replace(
        "color = [\"output\"]",
        "reads = [\"pomme:scene\"]\ncolor = [\"output\"]",
    );
    assert_eq!(codes(&reads, &chain("")), Vec::<&str>::new());
    // The last argument is never made uniform, so this sample always diverges.
    let last = LEVELS - 1;
    let sample = format!(
        "    if (p{last} > 0.5) {{\n        let s = textureSample(scene, linear_clamp, vec2f(0.5));\n    }}\n"
    );
    assert_eq!(codes(&reads, &chain(&sample)), ["E0302"]);
}

/// Push constants are the engine's.
#[test]
fn pack_push_constants_are_refused() {
    let wgsl = "var<immediate> mine: array<vec4f, 64>;\n@fragment fn main() -> @location(0) vec4f {\n    return mine[0];\n}\n";
    assert_eq!(codes(DRAW, wgsl), ["E0405"]);
}

const OK: &str = "@fragment fn main() -> @location(0) vec4f {\n    return vec4f(1.0);\n}\n";

#[test]
fn manifest_limits_and_ranges_are_checked() {
    // A mip past what any texture has, which once wrapped around.
    let far = DRAW.replace(
        "color = [\"output\"]",
        "color = [{ resource = \"output\", mip = 4294967296 }]",
    );
    assert_eq!(codes(&far, OK), ["E0214"]);
    // A full chain on a texture sized by the frame.
    let full = DRAW.replace("size = \"screen\"", "size = \"screen\"\nmips = \"full\"");
    assert_eq!(codes(&full, OK), ["E0106"]);
    // `present` names the present pass.
    let named = DRAW.replace("name = \"draw\"", "name = \"present\"");
    assert_eq!(codes(&named, OK), ["E0106"]);
    // An invalid target is reported once, not also as missing.
    let invalid = DRAW.replace("color = [\"output\"]", "color = [123]");
    assert_eq!(codes(&invalid, OK), ["E0106"]);
    // Too many reads for one pass.
    let reads: Vec<String> = (0..17).map(|_| "\"pomme:scene\"".to_owned()).collect();
    let many = DRAW.replace(
        "color = [\"output\"]",
        &format!("reads = [{}]\ncolor = [\"output\"]", reads.join(", ")),
    );
    assert_eq!(codes(&many, OK), ["E0703"]);
    // Too many reads and no targets are both reported.
    let both = DRAW.replace(
        "color = [\"output\"]",
        &format!("reads = [{}]", reads.join(", ")),
    );
    let mut found = codes(&both, OK);
    found.sort_unstable();
    assert_eq!(found, ["E0103", "E0703"]);
}

/// The history fixture pack: each history texture is two resources, the
/// last frame's read under `<name>_previous`, its first write clears it, and
/// the persistent texture keeps what a pass doesn't write.
#[test]
fn the_history_fixture_pack_builds() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/ingame/fixtures/shaderpacks/pomme_history");
    let source = FolderSource::open(&path).expect("the fixture opens");
    let pack = native::build(&source).unwrap_or_else(|d| panic!("{}", native::render(&d, &source)));
    let graph = &pack.graph;
    let resource = |name: &str| {
        let index = graph.resources.iter().position(|r| r.name == name);
        ResourceId(index.unwrap_or_else(|| panic!("no `{name}`")) as u32)
    };
    let distance = resource("distance");
    let far = ClearValue::Color([-1.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        graph.resource(distance).lifetime,
        Lifetime::History { clear: far }
    );
    let previous = resource("distance.previous");
    assert_eq!(
        graph.resource(previous).lifetime,
        Lifetime::Previous(distance)
    );
    let accumulate = pass(graph, "accumulate");
    assert_eq!(accumulate.reads[3], Access::whole(previous));
    assert_eq!(accumulate.color[0].load, None);
    assert_eq!(accumulate.color[1].load, Some(Load::Clear(far)));
    assert!(matches!(
        graph.resource(resource("strip")).lifetime,
        Lifetime::Persistent { .. }
    ));
}

/// Names that end in `.previous` but aren't a last frame say why: each case
/// is an access, whether it writes, and its code, message and help.
#[test]
fn last_frames_that_do_not_exist_are_explained() {
    let texture = |name: &str, keys: &str| {
        format!(
            "[resources.{name}]\nkind = \"texture\"\nformat = \"rgba8unorm\"\nsize = \"screen\"\n{keys}\n"
        )
    };
    let resources = texture("light", "history = true") + &texture("plain", "");
    for (name, write, code, message, help) in [
        (
            "light.previous.previous",
            false,
            "E0107",
            "pass `draw` reads `light.previous.previous`, but `light` keeps only one last frame",
            "read `light.previous`,",
        ),
        (
            "pomme:scene.previous",
            false,
            "E0107",
            "pass `draw` reads `pomme:scene.previous`, but the engine's images keep no last frame",
            "copy `pomme:scene` into",
        ),
        (
            "plain.previous",
            false,
            "E0107",
            "pass `draw` reads `plain.previous`, but `plain` keeps no last frame",
            "set `history = true` in `[resources.plain]`",
        ),
        (
            "plain.previous",
            true,
            "E0212",
            "pass `draw` writes `plain.previous`, but a last frame is only read",
            "write `plain`",
        ),
        (
            "light.previous.previous",
            true,
            "E0212",
            "pass `draw` writes `light.previous.previous`, but a last frame is only read",
            "write `light`",
        ),
    ] {
        let color = "color = [\"output\"]";
        // The first read makes the scene a resource of the graph.
        let accesses = if write {
            format!("color = [\"{name}\"]")
        } else {
            format!("reads = [\"pomme:scene\", \"{name}\"]\n{color}")
        };
        let manifest = format!("{HEADER}{resources}{}", DRAW.replace(color, &accesses));
        let source = memory(&[("pomme-shader.toml", &manifest), ("src/main.wgsl", OK)]);
        let found = native::build(&source).expect_err(name);
        assert_eq!(found[0].code, code, "{name}");
        assert_eq!(found[0].message, message);
        let rendered = native::render(&found, &source);
        assert!(rendered.contains(&format!("help: {help}")), "{rendered}");
    }
}

/// `pack::pass` has one item per name, last frames included.
#[test]
fn a_last_frame_shares_no_name() {
    let texture = |name: &str, keys: &str| {
        format!(
            "[resources.{name}]\nkind = \"texture\"\nformat = \"rgba8unorm\"\nsize = \"screen\"\n{keys}\n"
        )
    };
    let other = texture("light_previous", "");
    let kept = texture("light", "history = true");
    assert_eq!(codes(&format!("{kept}{other}{DRAW}"), OK), ["E0108"]);
    assert_eq!(codes(&format!("{other}{kept}{DRAW}"), OK), ["E0108"]);
    // Without history there is no such item.
    let plain = texture("light", "");
    assert_eq!(codes(&format!("{plain}{other}{DRAW}"), OK), [""; 0]);
}

/// A history resource counts as the two textures it is.
#[test]
fn history_resources_count_twice() {
    let many: String = (0..64)
        .map(|i| {
            format!(
                "[resources.h{i}]\nkind = \"texture\"\nformat = \"r8unorm\"\nsize = [1, 1]\nhistory = true\n"
            )
        })
        .collect();
    assert_eq!(codes(&format!("{many}{DRAW}"), OK), ["E0703"]);
}

/// The voxel fixture pack: compute and full-screen passes that read the
/// window, the block materials and the atlas, and history textures.
#[test]
fn the_voxel_fixture_pack_builds() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/ingame/fixtures/shaderpacks/pomme_voxels");
    let source = FolderSource::open(&path).expect("the fixture opens");
    let pack = native::build(&source).unwrap_or_else(|d| panic!("{}", native::render(&d, &source)));
    let graph = &pack.graph;
    assert_eq!(graph.voxels, Some([256, 256, 256]));
    let PassKind::Compute { shader, .. } = pass(graph, "trace").kind else {
        panic!("trace is a compute pass");
    };
    let engine: Vec<EngineBinding> = graph
        .shader(shader)
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            BindingSource::Engine(engine) => Some(engine),
            _ => None,
        })
        .collect();
    use EngineBinding::*;
    assert_eq!(
        engine,
        [
            View,
            Voxels,
            VoxelSlots,
            VoxelMaterials,
            VoxelWindow,
            BlocksAlbedo,
            Sprites
        ]
    );
}

/// The window's size is three multiples of 64 up to 512, holding at most
/// 64 Mi voxels, and leaves two fewer textures for passes to read.
#[test]
fn voxel_window_limits_are_checked() {
    let engine = |voxels: &str| codes(&format!("[engine]\nvoxels = {voxels}\n{DRAW}"), OK);
    for good in ["[64, 64, 64]", "[512, 256, 512]"] {
        assert_eq!(engine(good), [""; 0], "{good}");
    }
    for bad in [
        "256",
        "[256, 256]",
        "[256, 256, 256, 256]",
        "[256, 256, \"256\"]",
        "[0, 64, 64]",
        "[-64, 64, 64]",
        "[96, 64, 64]",
        "[576, 64, 64]",
        "[9223372036854775807, 64, 64]",
    ] {
        assert_eq!(engine(bad), ["E0106"], "{bad}");
    }
    assert_eq!(engine("[512, 512, 512]"), ["E0703"]);
    let reading = |reads: usize| {
        let names: Vec<String> = (0..reads).map(|i| format!("t{i}")).collect();
        let textures: String = names
            .iter()
            .map(|n| {
                format!(
                    "[resources.{n}]\nkind = \"texture\"\nformat = \"r8unorm\"\nsize = [1, 1]\npersistent = true\n"
                )
            })
            .collect();
        let color = "color = [\"output\"]";
        let draw = DRAW.replace(color, &format!("reads = {names:?}\n{color}"));
        codes(
            &format!("[engine]\nvoxels = [64, 64, 64]\n{textures}{draw}"),
            OK,
        )
    };
    assert_eq!(reading(14), [""; 0]);
    assert_eq!(reading(15), ["E0703"]);
    assert_eq!(reading(17), ["E0703"]);
    assert_eq!(
        codes(&format!("[engine]\nshadows = 1\n{DRAW}"), OK),
        ["E0102"]
    );
}

/// `pomme::textures` needs the window as `pomme::voxels` does, and geometry
/// passes have neither, which is what they are told with or without one.
#[test]
fn voxel_modules_are_for_packs_and_passes_that_have_them() {
    let imports = |module: &str| format!("#import {module}\n{OK}");
    let refused = |manifest: &str, wgsl: &str| {
        let source = memory(&[
            ("pomme-shader.toml", &format!("{HEADER}{manifest}")),
            ("src/main.wgsl", wgsl),
        ]);
        let found = native::build(&source).expect_err("it is refused");
        assert_eq!(found.iter().map(|d| d.code).collect::<Vec<_>>(), ["E0303"]);
        native::render(&found, &source)
    };
    let text = refused(DRAW, &imports("pomme::textures::sprite_color"));
    assert!(text.contains("voxels = [256, 256, 256]"), "{text}");

    let geometry = r#"
[resources.output]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[programs.solid]
module = "src/main.wgsl"
surface = "surface"

[[pass]]
name = "draw"
kind = "geometry"
program = "solid"
draw = ["terrain.opaque"]
color = ["output"]

[[pass]]
kind = "present"
source = "output"
"#;
    let surface = "#import pomme::geometry::Surface\n#import pomme::voxels::voxel_kind\n\
        fn surface(s: Surface) -> @location(0) vec4f { return vec4f(f32(voxel_kind(0u))); }\n";
    for engine in ["", "[engine]\nvoxels = [64, 64, 64]\n"] {
        let text = refused(&format!("{engine}{geometry}"), surface);
        assert!(text.contains("not geometry passes"), "{text}");
        assert!(!text.contains("help"), "{text}");
    }
}

/// The geometry fixture pack: a depth-only geometry pass, geometry passes
/// into a G-buffer, over the pack's depth and over `pomme:depth`, sampling
/// the first's depth, then a full-screen pass over the results.
#[test]
fn the_geometry_fixture_pack_builds() {
    use pomme_shader::classes::Class;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/ingame/fixtures/shaderpacks/pomme_geometry");
    let source = FolderSource::open(&path).expect("the fixture opens");
    let pack = native::build(&source).unwrap_or_else(|d| panic!("{}", native::render(&d, &source)));
    let graph = &pack.graph;
    let names: Vec<&str> = graph.passes.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        [
            SCENE,
            "terrain_depth",
            "gbuffer",
            "translucent",
            "mark",
            "light",
            "present"
        ]
    );
    let draws = |name: &str| match &pass(graph, name).kind {
        PassKind::Geometry { draws } => draws.clone(),
        _ => panic!("{name} is a geometry pass"),
    };
    let classes = |name: &str| -> Vec<Class> { draws(name).iter().map(|d| d.class).collect() };
    assert_eq!(
        classes("gbuffer"),
        [
            Class::TerrainOpaque,
            Class::DistantOpaque,
            Class::TerrainCutout,
            Class::BlockEntityCutout,
            Class::EntityCutout,
            Class::ParticleCutout
        ]
    );
    assert_eq!(classes("translucent").len(), 6);
    assert_eq!(classes("mark"), [Class::EntityCutout]);

    // Terrain's stages read the quad records and the atlas's sprites, and
    // every class's the view.
    let terrain = &draws("gbuffer")[0];
    let sources = |id: ShaderId| -> Vec<BindingSource> {
        graph
            .shader(id)
            .bindings
            .iter()
            .map(|b| b.source.clone())
            .collect()
    };
    assert!(sources(terrain.vertex).contains(&BindingSource::Draw(DrawBinding::Records)));
    assert!(sources(terrain.vertex).contains(&BindingSource::Engine(EngineBinding::View)));
    assert!(sources(terrain.fragment).contains(&BindingSource::Draw(DrawBinding::Sprites)));
    assert!(sources(terrain.fragment).contains(&BindingSource::Draw(DrawBinding::Texture)));
    // Block entities are placed by push constants.
    let block_entity = &draws("gbuffer")[3];
    assert_eq!(graph.shader(block_entity.vertex).push_constants, 112);

    // The G-buffer's first write clears it; the pack's depth to the far
    // plane, `normal` to its `clear`, the targets without one to zero.
    let gbuffer = pass(graph, "gbuffer");
    let depth = gbuffer.depth.as_ref().expect("a depth target");
    assert!(depth.write && depth.load == Some(Load::Clear(ClearValue::Depth(1.0))));
    assert_eq!(
        gbuffer.color[0].load,
        Some(Load::Clear(ClearValue::Color([0.0; 4])))
    );
    assert_eq!(pass(graph, "translucent").color[0].load, None);
    // `pomme:depth` is only tested.
    let mark = pass(graph, "mark").depth.as_ref().expect("a depth target");
    assert!(!mark.write && mark.load == Some(Load::Keep));
    assert_eq!(graph.resource(mark.target.resource).name, ENGINE_DEPTH);

    // A depth-only pass, which the mark pass samples.
    let prepass = pass(graph, "terrain_depth");
    assert!(prepass.color.is_empty() && prepass.depth.as_ref().is_some_and(|d| d.write));
    let prepass_depth = prepass.depth.as_ref().map(|d| d.target.resource);
    assert_eq!(
        pass(graph, "mark").reads.first().map(|a| a.resource),
        prepass_depth
    );

    let compiled = compile(graph).expect("the pack's graph compiles");
    let translucent = &compiled.passes[3];
    assert_eq!(translucent.color[0].load, LoadOp::Keep);
    assert_eq!(translucent.depth.map(|d| d.load), Some(LoadOp::Keep));
}

/// The distant terrain fixture pack: three geometry passes into the layers
/// of one depth array, one of which a pass samples alone before the last is
/// drawn, then passes that sample the whole array.
#[test]
fn the_distant_fixture_pack_builds() {
    use pomme_shader::classes::Class;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/ingame/fixtures/shaderpacks/distant_cascades");
    let source = FolderSource::open(&path).expect("the fixture opens");
    let pack = native::build(&source).unwrap_or_else(|d| panic!("{}", native::render(&d, &source)));
    let graph = &pack.graph;
    let cascades = ["shadow_near", "shadow_middle", "shadow_far"];
    for (layer, name) in (0..).zip(cascades) {
        let pass = pass(graph, name);
        let depth = pass.depth.as_ref().expect("a depth target");
        assert_eq!(depth.target.layer, Some(layer), "{name}");
        // Each layer has a first write of its own to clear it.
        assert_eq!(depth.load, Some(Load::Clear(ClearValue::Depth(1.0))));
        let PassKind::Geometry { draws } = &pass.kind else {
            panic!("{name} is a geometry pass");
        };
        assert!(draws.iter().any(|d| d.class == Class::DistantOpaque));
    }
    let read = |name: &str| {
        let access = pass(graph, name)
            .reads
            .iter()
            .find(|a| graph.resource(a.resource).name == "shadow");
        access.expect("it samples the array").layer
    };
    assert_eq!(read("copy_middle"), Some(1));
    assert_eq!(read("light"), None);
    assert_eq!(read("show"), None);
    compile(graph).expect("the pack's graph compiles");
}

/// A pass over a layered depth array, which `lines` declare and `pass`
/// draws and samples.
fn layered(lines: &str, layer: &str, read: &str) -> String {
    format!(
        r#"
[resources.shadow]
kind = "texture"
format = "depth32float"
size = 64
{lines}

[resources.output]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[programs.cast]
module = "src/main.wgsl"
surface = "caster"

[[pass]]
name = "cast"
kind = "geometry"
program = "cast"
draw = ["*.opaque"]
depth = {{ resource = "shadow"{layer} }}

[[pass]]
name = "draw"
kind = "fullscreen"
module = "src/draw.wgsl"
entry = "main"
reads = [{read}]
color = ["output"]

[[pass]]
kind = "present"
source = "output"
"#
    )
}

fn layered_codes(manifest: &str, sample: &str) -> Vec<&'static str> {
    let read = if sample.contains("shadow_previous") {
        "shadow_previous"
    } else {
        "shadow"
    };
    let draw = format!(
        "#import pack::pass::{read}\n@fragment fn main() -> @location(0) vec4f {{\n    return vec4f({sample});\n}}\n"
    );
    let source = memory(&[
        ("pomme-shader.toml", &format!("{HEADER}{manifest}")),
        (
            "src/main.wgsl",
            "#import pomme::geometry::Surface\nfn caster(s: Surface) {}\n",
        ),
        ("src/draw.wgsl", &draw),
    ]);
    match native::build(&source) {
        Ok(_) => Vec::new(),
        Err(d) => {
            eprintln!("{}", native::render(&d, &source));
            d.iter().map(|d| d.code).collect()
        }
    }
}

/// A read of a whole array is a `texture_depth_2d_array`, one of a layer a
/// `texture_depth_2d`; layers are declared, bounded and written before
/// they're read.
#[test]
fn depth_layers_are_declared_and_checked() {
    const ARRAY: &str = "dimension = \"2d_array\"\nlayers = 2";
    const WHOLE: &str = "\"shadow\"";
    const ONE: &str = "{ resource = \"shadow\", layer = 1 }";
    const LOAD_ARRAY: &str = "textureLoad(shadow, vec2i(0), 1, 0)";
    const LOAD: &str = "textureLoad(shadow, vec2i(0), 0)";
    let check = |lines: &str, layer: &str, read: &str, sample: &str| {
        layered_codes(&layered(lines, layer, read), sample)
    };
    let none: [&str; 0] = [];
    assert_eq!(check(ARRAY, ", layer = 1", ONE, LOAD), none);
    let single = "dimension = \"2d_array\"";
    assert_eq!(check(single, "", WHOLE, LOAD_ARRAY), none);
    // One layer drawn while another is sampled, but not while it is.
    let both = |drawn: &str| {
        let next = format!(
            "[[pass]]\nname = \"next\"\nkind = \"geometry\"\nprogram = \"cast\"\ndraw = [\"*.cutout\"]\nreads = [{{ resource = \"shadow\", layer = 0 }}]\ndepth = {{ resource = \"shadow\", layer = {drawn} }}\n\n[[pass]]\nname = \"draw\""
        );
        layered(ARRAY, "", WHOLE).replace("[[pass]]\nname = \"draw\"", &next)
    };
    assert_eq!(layered_codes(&both("1"), LOAD_ARRAY), none);
    // Then nothing writes layer 1, which is a second finding.
    assert_eq!(layered_codes(&both("0"), LOAD_ARRAY), ["E0211", "E0207"]);
    // The wrong kind of texture for the read.
    assert_eq!(check(single, "", WHOLE, LOAD), ["E0301"]);
    // The whole array, or a layer, that no pass drew.
    assert_eq!(check(ARRAY, ", layer = 1", WHOLE, LOAD_ARRAY), ["E0207"]);
    assert_eq!(check(ARRAY, "", ONE, LOAD), ["E0207"]);
    // Layers past the array's, or of a texture without any.
    assert_eq!(check(ARRAY, ", layer = 2", WHOLE, LOAD_ARRAY), ["E0214"]);
    assert_eq!(check("", ", layer = 1", WHOLE, LOAD), ["E0214"]);
    assert_eq!(check(ARRAY, ", layer = -1", WHOLE, LOAD_ARRAY), ["E0214"]);
    // What an array may be.
    for (lines, code) in [
        ("layers = 2", "E0106"),
        ("dimension = \"2d_array\"\nlayers = 0", "E0106"),
        ("dimension = \"2d_array\"\nlayers = 17", "E0703"),
        ("dimension = \"2d_array\"\nlayers = 4294967298", "E0106"),
        ("dimension = \"2d_array\"\nlayers = 2\nmips = 2", "E0106"),
        ("dimension = \"cube\"", "E0106"),
    ] {
        assert_eq!(check(lines, "", WHOLE, LOAD_ARRAY), [code], "{lines}");
    }
    let color = layered(ARRAY, "", WHOLE).replace("depth32float", "r32float");
    assert_eq!(layered_codes(&color, LOAD_ARRAY), ["E0106"]);
}

/// A layered depth texture is kept between frames as any other: its last
/// frame has the same layers, read whole or one at a time, and a layer that
/// no pass drew this frame may be read of what is kept.
#[test]
fn depth_layers_are_kept_between_frames() {
    let kept = |key: &str| format!("dimension = \"2d_array\"\nlayers = 2\n{key} = true");
    let previous = |layer: &str, sample: &str| {
        let read = format!("{{ resource = \"shadow.previous\"{layer} }}");
        layered_codes(
            &layered(&kept("history"), ", layer = 1", &read),
            &sample.replace("shadow", "shadow_previous"),
        )
    };
    let none: [&str; 0] = [];
    let whole = "textureLoad(shadow, vec2i(0), 1, 0)";
    let one = "textureLoad(shadow, vec2i(0), 0)";
    assert_eq!(previous("", whole), none);
    assert_eq!(previous(", layer = 0", one), none);
    assert_eq!(previous(", layer = 2", one), ["E0214"]);
    // This frame's own layers are still written before they're read.
    let codes = |key: &str| layered_codes(&layered(&kept(key), "", "\"shadow\""), whole);
    assert_eq!(codes("history"), ["E0207"]);
    assert_eq!(codes("persistent"), none);
}

/// Distant terrain's stages read its quads, models and lights, never the
/// loaded terrain's, and `sample_albedo` samples its atlas; a program
/// tells it apart with a class key.
#[test]
fn distant_terrain_lowers_to_its_own_source() {
    let manifest = format!(
        "{HEADER}{}",
        r#"
[resources.color]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[programs.main]
module = "src/main.wgsl"
surface = "near"

[programs.main.classes."distant.opaque"]
surface = "far"

[[pass]]
name = "world"
kind = "geometry"
program = "main"
draw = ["terrain.opaque", "distant.*"]
color = ["color"]

[[pass]]
kind = "present"
source = "color"
"#
    );
    let main = r#"#import pomme::geometry::{Surface, sample_albedo}

fn near(s: Surface) -> vec4f {
    return sample_albedo(s);
}

fn far(s: Surface) -> vec4f {
    return vec4f(s.normal * s.light.y, 1.0);
}
"#;
    let pack = built(&[("pomme-shader.toml", &manifest), ("src/main.wgsl", main)]);
    let PassKind::Geometry { draws } = &pass(&pack.graph, "world").kind else {
        panic!("a geometry pass");
    };
    let draw_bindings = |id: ShaderId| -> Vec<DrawBinding> {
        let bindings = &pack.graph.shader(id).bindings;
        let draw = bindings.iter().filter_map(|b| match b.source {
            BindingSource::Draw(d) => Some(d),
            _ => None,
        });
        draw.collect()
    };
    let distant =
        |b: &DrawBinding| matches!(b, DrawBinding::Distant(n) if *n < DrawBinding::DISTANT);
    assert_eq!(draws.len(), 3);
    let [terrain, opaque, translucent] = &draws[..] else {
        unreachable!();
    };
    assert!(!draw_bindings(terrain.vertex).iter().any(distant));
    assert!(!draw_bindings(terrain.fragment).iter().any(distant));
    for draw in [opaque, translucent] {
        let vertex = draw_bindings(draw.vertex);
        assert!(
            !vertex.is_empty() && vertex.iter().all(distant),
            "{vertex:?}"
        );
        assert!(!draw_bindings(draw.fragment).contains(&DrawBinding::Sprites));
    }
    assert!(draw_bindings(translucent.fragment).contains(&DrawBinding::Texture));
    // The records are the vertex stage's, the chunks' far side the fragment
    // stage's, as the client's layout shows them.
    for draw in [opaque, translucent] {
        assert!(!draw_bindings(draw.vertex).contains(&DrawBinding::Distant(5)));
        let fragment = draw_bindings(draw.fragment);
        assert!(fragment.contains(&DrawBinding::Distant(5)));
        assert!(!(0..4).any(|i| fragment.contains(&DrawBinding::Distant(i))));
    }
}

/// A program's class keys put other functions in place of its own for
/// that class, and a geometry program can't import the full-screen input.
#[test]
fn programs_override_functions_per_class() {
    let manifest = format!(
        "{HEADER}{}",
        r#"
[resources.color]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[programs.main]
module = "src/main.wgsl"
surface = "plain"

[programs.main.classes."terrain.cutout"]
vertex = "sway"
surface = "leaves"

[[pass]]
name = "world"
kind = "geometry"
program = "main"
draw = ["terrain.*"]
color = ["color"]

[[pass]]
kind = "present"
source = "color"
"#
    );
    let main = r#"#import pomme::geometry::{Vertex, Surface, project, sample_albedo}

fn sway(v: ptr<function, Vertex>) {
    (*v).position.x += 0.1;
    (*v).clip = project((*v).position);
}

fn plain(s: Surface) -> vec4f {
    return sample_albedo(s);
}

fn leaves(s: Surface) -> vec4f {
    return vec4f(0.0, 1.0, 0.0, 1.0);
}
"#;
    let pack = built(&[("pomme-shader.toml", &manifest), ("src/main.wgsl", main)]);
    let PassKind::Geometry { draws } = &pass(&pack.graph, "world").kind else {
        panic!("a geometry pass");
    };
    assert_eq!(draws.len(), 3);
    // Only the cutout class samples nothing, so binds no sampler.
    let sampled: Vec<bool> = draws
        .iter()
        .map(|d| {
            pack.graph
                .shader(d.fragment)
                .bindings
                .iter()
                .any(|b| b.source == BindingSource::Draw(DrawBinding::Sampler))
        })
        .collect();
    assert_eq!(sampled, [true, false, true]);

    let fullscreen = main.replace(
        "#import pomme::geometry",
        "#import pomme::fullscreen::Input\n#import pomme::geometry",
    );
    let source = memory(&[
        ("pomme-shader.toml", &manifest),
        ("src/main.wgsl", &fullscreen),
    ]);
    let diagnostics = native::build(&source).expect_err("it imports the full-screen input");
    let codes: Vec<&str> = diagnostics.iter().map(|d| d.code).collect();
    assert_eq!(codes, ["E0303"]);
}

/// The interface ids of each `OpEntryPoint` in `spirv`.
fn entry_interfaces(spirv: &[u32]) -> Vec<usize> {
    let mut interfaces = Vec::new();
    let mut at = 5;
    while at < spirv.len() {
        let (count, opcode) = ((spirv[at] >> 16) as usize, spirv[at] & 0xffff);
        if opcode == 15 {
            // Model, function, then the name, nul-terminated in whole words.
            let name = spirv[at + 3..at + count]
                .iter()
                .position(|w| w >> 24 == 0)
                .expect("a terminated name");
            interfaces.push(count - 4 - name);
        }
        at += count;
    }
    interfaces
}

/// A pack's own `main` entry points don't stand in for the stages the
/// engine wraps around its functions.
#[test]
fn the_wrapped_stages_are_emitted_beside_a_packs_main() {
    let manifest = format!(
        "{HEADER}{}",
        r#"
[resources.color]
kind = "texture"
format = "rgba8unorm"
size = "screen"

[programs.main]
module = "src/main.wgsl"
surface = "plain"

[[pass]]
name = "world"
kind = "geometry"
program = "main"
draw = ["terrain.opaque"]
color = ["color"]

[[pass]]
kind = "present"
source = "color"
"#
    );
    let main = r#"#import pomme::geometry::{Surface, sample_albedo}

fn plain(s: Surface) -> vec4f {
    return sample_albedo(s);
}
"#;
    // The wrappers read the terrain's vertex inputs and the surface's
    // varyings; the pack's `main`s have one output each.
    for (stage, own) in [
        (
            "vertex",
            "@vertex fn main() -> @builtin(position) vec4f {\n    return vec4f(0.0);\n}\n",
        ),
        (
            "fragment",
            "@fragment fn main() -> @location(0) vec4f {\n    return vec4f(1.0);\n}\n",
        ),
    ] {
        let text = format!("{main}\n{own}");
        let pack = built(&[("pomme-shader.toml", &manifest), ("src/main.wgsl", &text)]);
        let PassKind::Geometry { draws } = &pass(&pack.graph, "world").kind else {
            panic!("a geometry pass");
        };
        let id = if stage == "vertex" {
            draws[0].vertex
        } else {
            draws[0].fragment
        };
        let interfaces = entry_interfaces(&pack.graph.shader(id).spirv);
        assert_eq!(interfaces.len(), 1, "{stage}");
        assert!(interfaces[0] > 2, "{stage}: {interfaces:?}");
    }
}

/// The engine images are reachable only as `pomme:scene` and `pomme:depth`,
/// read-only: not by the names the compiler keeps them under, even once a
/// pass has read them.
#[test]
fn engine_images_have_no_other_names() {
    let read = |what: &str, then: &str| {
        DRAW.replace(
            "color = [\"output\"]",
            &format!("reads = [\"{what}\"]\ncolor = [\"output\"]\n\n[[pass]]\nname = \"again\"\nkind = \"fullscreen\"\nmodule = \"src/main.wgsl\"\nentry = \"main\"\n{then}"),
        )
    };
    for (what, then) in [
        ("pomme:depth", "color = [\"engine:depth\"]"),
        ("pomme:scene", "color = [\"engine:swapchain\"]"),
        (
            "pomme:scene",
            "reads = [\"engine:swapchain\"]\ncolor = [\"output\"]",
        ),
    ] {
        assert_eq!(codes(&read(what, then), OK), ["E0107"], "{then}");
    }
}

/// A geometry pass's reads and the textures its classes sample themselves
/// fit one stage's sampled images.
#[test]
fn geometry_reads_leave_room_for_the_classes_images() {
    use pomme_shader::classes::Class;
    use pomme_shader::ir::Stage;
    let manifest = |class: Class, reads: usize| {
        let mut text = String::from(
            "[resources.color]\nkind = \"texture\"\nformat = \"rgba8unorm\"\nsize = \"screen\"\n",
        );
        for i in 0..reads {
            text += &format!(
                "\n[resources.r{i}]\nkind = \"texture\"\nformat = \"rgba8unorm\"\nsize = \"screen\"\n"
            );
        }
        let names: Vec<String> = (0..reads).map(|i| format!("\"r{i}\"")).collect();
        text += &format!(
            r#"
[programs.main]
module = "src/main.wgsl"
surface = "plain"

[[pass]]
name = "world"
kind = "geometry"
program = "main"
draw = ["terrain.opaque", "{}"]
reads = [{}]
color = ["color"]

[[pass]]
kind = "present"
source = "color"
"#,
            class.name(),
            names.join(", ")
        );
        text
    };
    let main = "#import pomme::geometry::{Surface, sample_albedo}\n\nfn plain(s: Surface) -> vec4f {\n    return sample_albedo(s);\n}\n";
    // At the cap only the unwritten reads are refused.
    for (class, own) in [(Class::TerrainCutout, 1), (Class::DistantOpaque, 2)] {
        assert_eq!(class.engine_images(Stage::Fragment), own);
        let cap = native::MAX_READS - own;
        let at_cap = codes(&manifest(class, cap), main);
        assert!(!at_cap.is_empty() && at_cap.iter().all(|c| *c == "E0207"));
        assert_eq!(codes(&manifest(class, cap + 1), main), ["E0703"]);
    }
}
