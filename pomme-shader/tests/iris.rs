use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pomme_shader::describe::describe;
use pomme_shader::graph::{LoadOp, StoreOp, Use};
use pomme_shader::ir::*;
use pomme_shader::iris::ShaderPack;
use pomme_shader::iris::lower::{Lowered, lower, render};

const OVERWORLD: &str = "minecraft:overworld";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../tests/ingame/fixtures/shaderpacks/{name}"))
}

/// A pack folder in the temp directory with `files` below `shaders/`.
fn pack(name: &str, files: &[(&str, &str)]) -> ShaderPack {
    let root = std::env::temp_dir().join(format!("pomme-iris-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for (path, text) in files {
        let path = root.join("shaders").join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    ShaderPack::open(&root).expect("a pack")
}

fn lowered(pack: &ShaderPack) -> Lowered {
    lower(pack, OVERWORLD).unwrap_or_else(|d| panic!("{}", render(&d, pack)))
}

fn pass<'a>(graph: &'a FrameGraph, name: &str) -> &'a Pass {
    graph
        .passes
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no pass `{name}`"))
}

fn names(graph: &FrameGraph, accesses: &[Access]) -> Vec<String> {
    accesses
        .iter()
        .map(|a| graph.resource(a.resource).name.clone())
        .collect()
}

fn targets(graph: &FrameGraph, pass: &Pass) -> Vec<String> {
    let color: Vec<Access> = pass.color.iter().map(|c| c.target).collect();
    names(graph, &color)
}

const VERTEX: &str = "#version 120
varying vec2 texcoord;
void main() {
    gl_Position = ftransform();
    texcoord = gl_MultiTexCoord0.xy;
}
";

/// A full-screen program that samples `samplers` and writes `buffers`.
fn full_screen(samplers: &[&str], buffers: &str) -> String {
    let uniforms: String = samplers
        .iter()
        .map(|s| format!("uniform sampler2D {s};\n"))
        .collect();
    let sum = samplers
        .iter()
        .map(|s| format!("texture2D({s}, texcoord)"))
        .chain(["vec4(0.0)".to_owned()])
        .collect::<Vec<_>>()
        .join(" + ");
    format!(
        "#version 120\n{uniforms}varying vec2 texcoord;\n/* DRAWBUFFERS:{buffers} */\n\
         void main() {{\n    gl_FragData[0] = {sum};\n}}\n"
    )
}

/// The in-game fixture's frame, golden: `UPDATE_SHADER_GOLDENS=1` rewrites
/// it.
#[test]
fn the_fixture_pack_lowers_to_its_golden_graph() {
    let root = fixture("pomme_test");
    let pack = ShaderPack::open(&root).expect("the fixture");
    let lowered = lowered(&pack);
    let mut text = describe(&lowered.graph, &lowered.compiled);
    text.push_str("\nwarnings\n");
    for w in &lowered.warnings {
        text.push_str(&format!("{w}\n"));
    }
    let golden = root.join("expected-graph.txt");
    if std::env::var_os("UPDATE_SHADER_GOLDENS").is_some() {
        std::fs::write(&golden, &text).unwrap();
    }
    let expected = std::fs::read_to_string(&golden).expect("the golden graph");
    assert!(text == expected, "the graph changed:\n{text}");
}

/// The fixture's frame as the renderer draws it: shadows, the sky, geometry
/// through `gbuffers_textured_lit`, `composite` and `final`.
#[test]
fn the_fixture_pack_follows_the_renderer() {
    let pack = ShaderPack::open(&fixture("pomme_test")).expect("the fixture");
    let lowered = lowered(&pack);
    let graph = &lowered.graph;
    let order: Vec<&str> = graph
        .passes
        .iter()
        .map(|p| p.name.as_str())
        .filter(|n| !n.starts_with("clear "))
        .collect();
    assert_eq!(
        order,
        [
            "shadow_terrain (shadow)",
            "shadow_entities (shadow)",
            "shadow_block_entities (shadow)",
            "copy shadowtex1",
            "shadow_water (shadow)",
            "sky (gbuffers_skybasic, gbuffers_skytextured)",
            "terrain (gbuffers_textured_lit)",
            "entities (gbuffers_textured_lit)",
            "block_entities (gbuffers_textured_lit)",
            "entities_translucent (gbuffers_textured_lit)",
            "entity_eyes (gbuffers_spidereyes)",
            "entities_swirl (gbuffers_textured_lit)",
            "particles (gbuffers_particles)",
            "copy depthtex1",
            "water (gbuffers_textured_lit)",
            "particles_translucent (gbuffers_particles_translucent)",
            "composite",
            "final",
        ]
    );
    // `composite` reads colortex0 and writes its other copy, which `final`
    // reads.
    let composite = pass(graph, "composite");
    assert_eq!(targets(graph, composite), ["colortex0.alt"]);
    assert!(names(graph, &composite.reads).contains(&"colortex0".to_owned()));
    assert!(names(graph, &composite.reads).contains(&"shadowtex0".to_owned()));
    let last = pass(graph, "final");
    assert_eq!(names(graph, &last.reads), ["colortex0.alt"]);
    assert_eq!(targets(graph, last), ["swapchain"]);
    // colortex0 clears to the fog, which the engine draws.
    let clear = pass(graph, "clear colortex0");
    assert_eq!(
        clear.kind_name(),
        Some("iris:clear_fog"),
        "the fog clear is the engine's"
    );
    let compiled = &lowered.compiled;
    let at = |name| {
        compiled
            .passes
            .iter()
            .find(|p| graph.passes[p.pass].name == name)
            .unwrap()
    };
    assert_eq!(at("clear colortex0").color[0].load, LoadOp::Discard);
    assert_eq!(at("final").color[0].store, StoreOp::Store);
    // `depthtex1` is copied from what the opaque geometry drew.
    let copy = at("copy depthtex1");
    assert!(
        copy.barriers.iter().any(
            |b| graph.resource(b.subresource.resource).name == "depthtex0"
                && b.from == Use::DepthAttachment
                && b.to == Use::CopySrc
        )
    );
}

trait KindName {
    fn kind_name(&self) -> Option<&str>;
}

impl KindName for Pass {
    fn kind_name(&self) -> Option<&str> {
        match &self.kind {
            PassKind::Engine { name } => Some(name),
            _ => None,
        }
    }
}

#[test]
fn prepare_runs_before_the_sky_and_a_missing_final_shows_colortex0() {
    let pack = ShaderPack::open(&fixture("pomme_prepare")).expect("the fixture");
    let graph = lowered(&pack).graph;
    let index = |name: &str| graph.passes.iter().position(|p| p.name.starts_with(name));
    assert!(index("prepare").unwrap() < index("sky").unwrap());

    let pack = ShaderPack::open(&fixture("pomme_nofinal")).expect("the fixture");
    let graph = lowered(&pack).graph;
    let last = pass(&graph, "final (built in)");
    assert_eq!(targets(&graph, last), ["swapchain"]);
}

/// Each full-screen pass writes the copies it doesn't read; a buffer that
/// keeps its contents and ends the frame flipped is copied back.
#[test]
fn full_screen_passes_flip_their_buffers() {
    let pack = pack(
        "flips",
        &[
            ("composite.vsh", VERTEX),
            (
                "composite.fsh",
                &full_screen(&["colortex0", "colortex3"], "03"),
            ),
            ("composite1.vsh", VERTEX),
            ("composite1.fsh", &full_screen(&["colortex0"], "0")),
            ("final.vsh", VERTEX),
            ("final.fsh", &full_screen(&["colortex0", "colortex3"], "0")),
            ("deferred.vsh", VERTEX),
            (
                "deferred.fsh",
                &format!(
                    "/*\nconst bool colortex3Clear = false;\n*/\n{}",
                    full_screen(&[], "3")
                ),
            ),
        ],
    );
    let graph = &lowered(&pack).graph;
    assert_eq!(targets(graph, pass(graph, "deferred")), ["colortex3.alt"]);
    assert_eq!(
        targets(graph, pass(graph, "composite")),
        ["colortex0.alt", "colortex3"]
    );
    assert_eq!(
        names(graph, &pass(graph, "composite").reads),
        ["colortex0", "colortex3.alt"]
    );
    assert_eq!(targets(graph, pass(graph, "composite1")), ["colortex0"]);
    assert_eq!(
        names(graph, &pass(graph, "final").reads),
        ["colortex0", "colortex3"]
    );
    // colortex3 flipped twice and colortex0 twice: nothing to copy back.
    assert!(graph.passes.iter().all(|p| !p.name.starts_with("swap")));
    // colortex3 keeps its contents, so it isn't cleared and outlives the
    // frame.
    assert!(
        graph
            .passes
            .iter()
            .all(|p| !p.name.starts_with("clear colortex3"))
    );
    let colortex3 = graph
        .resources
        .iter()
        .find(|r| r.name == "colortex3")
        .unwrap();
    assert_eq!(colortex3.lifetime, Lifetime::External);

    let pack = pack_with_odd_flip();
    let graph = lowered(&pack).graph;
    let swap = pass(&graph, "swap colortex3");
    let PassKind::Copy { from, to } = swap.kind else {
        panic!("a copy");
    };
    assert_eq!(names(&graph, &[from, to]), ["colortex3.alt", "colortex3"]);
}

fn pack_with_odd_flip() -> ShaderPack {
    pack(
        "odd-flip",
        &[
            ("composite.vsh", VERTEX),
            (
                "composite.fsh",
                &format!(
                    "/*\nconst bool colortex3Clear = false;\n*/\n{}",
                    full_screen(&["colortex3"], "3")
                ),
            ),
            ("final.vsh", VERTEX),
            ("final.fsh", &full_screen(&["colortex3"], "0")),
        ],
    )
}

/// A gbuffers program that samples what it draws into reads a copy.
#[test]
fn geometry_sampling_its_target_reads_a_snapshot() {
    let pack = pack(
        "snapshot",
        &[
            ("gbuffers_terrain.vsh", VERTEX),
            ("gbuffers_terrain.fsh", &full_screen(&["colortex0"], "0")),
        ],
    );
    let lowered = lowered(&pack);
    let graph = &lowered.graph;
    let terrain = pass(graph, "terrain (gbuffers_terrain)");
    assert_eq!(names(graph, &terrain.reads), ["colortex0.snapshot"]);
    let copy = pass(graph, "copy colortex0 for gbuffers_terrain");
    let PassKind::Copy { from, to } = copy.kind else {
        panic!("a copy");
    };
    assert_eq!(
        names(graph, &[from, to]),
        ["colortex0", "colortex0.snapshot"]
    );
    let codes: Vec<&str> = lowered.warnings.iter().map(|w| w.code).collect();
    assert!(codes.contains(&"W1310"), "{codes:?}");
}

#[test]
fn findings_are_coded_and_placed() {
    let pack = pack(
        "findings",
        &[
            ("composite.vsh", VERTEX),
            (
                "composite.fsh",
                &full_screen(&[], "0").replace("DRAWBUFFERS:0", "RENDERTARGETS: 40"),
            ),
            ("composite1.vsh", VERTEX),
            (
                "composite1.fsh",
                "#version 120\nvoid main() { gl_FragData[0] = vec4(oops); }\n",
            ),
            ("composite2.csh", "#version 430\nvoid main() {}\n"),
            (
                "shaders.properties",
                "texture.composite.colortex5 = noise.png\n",
            ),
        ],
    );
    let findings = lower(&pack, OVERWORLD).expect_err("it doesn't compile");
    let mut codes: Vec<&str> = findings.iter().map(|d| d.code).collect();
    codes.sort_unstable();
    assert_eq!(
        codes,
        ["E1302", "E1601", "W1503", "W1503"],
        "{}",
        render(&findings, &pack)
    );
    let at = |code| {
        let d = findings.iter().find(|d| d.code == code).unwrap();
        let span = d.span.as_ref().unwrap();
        (span.file.clone(), span.line)
    };
    assert_eq!(at("E1302"), ("shaders/composite.fsh".to_owned(), 1));
    assert_eq!(at("E1601"), ("shaders/composite1.fsh".to_owned(), 1));
    let rendered = render(&findings, &pack);
    assert!(rendered.contains("warning[W1503]: `texture.composite.colortex5` is ignored"));
    assert!(rendered.contains("1 | texture.composite.colortex5 = noise.png"));
}

/// The graph compiler checks a lowered pack like any other graph: copying
/// a float32 buffer back at the end of the frame needs a filter not every
/// device has.
#[test]
fn graph_errors_reach_the_pack() {
    let pack = pack(
        "graph-error",
        &[
            ("composite.vsh", VERTEX),
            (
                "composite.fsh",
                &format!(
                    "/*\nconst int colortex3Format = RGBA32F;\nconst bool colortex3Clear = false;\n*/\n{}",
                    full_screen(&["colortex3"], "3")
                ),
            ),
        ],
    );
    let findings = lower(&pack, OVERWORLD).expect_err("the copy back can't filter");
    let codes: Vec<&str> = findings.iter().map(|d| d.code).collect();
    assert_eq!(codes, ["E0212"]);
    assert!(findings[0].message.contains("swap colortex3"));
}

/// Lowers every pack in `POMME_IRIS_PACKS` in each dimension and counts the
/// findings by code: `cargo test -p pomme-shader --test iris -- --ignored
/// --nocapture`.
#[test]
#[ignore = "needs POMME_IRIS_PACKS"]
fn lower_local_packs() {
    let Ok(dir) = std::env::var("POMME_IRIS_PACKS") else {
        return;
    };
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .expect("a folder")
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for path in entries {
        let Ok(pack) = ShaderPack::open(&path) else {
            continue;
        };
        for dimension in [OVERWORLD, "minecraft:the_nether", "minecraft:the_end"] {
            let (result, findings) = match lower(&pack, dimension) {
                Ok(l) => (format!("ok, {} passes", l.graph.passes.len()), l.warnings),
                Err(f) => ("rejected".to_owned(), f),
            };
            let mut codes: BTreeMap<&str, usize> = BTreeMap::new();
            for d in &findings {
                *codes.entry(d.code).or_default() += 1;
            }
            println!("{} {dimension}: {result} {codes:?}", pack.name);
            if std::env::var_os("POMME_IRIS_VERBOSE").is_some() {
                for d in &findings {
                    println!("    {}", d.to_string().replace('\n', "\n    "));
                }
            }
        }
    }
}
