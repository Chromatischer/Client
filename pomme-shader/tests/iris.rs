use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use pomme_shader::describe::describe;
use pomme_shader::graph::{LoadOp, StoreOp, Use};
use pomme_shader::ir::*;
use pomme_shader::iris::lower::{Draw, FINAL, Limits, Lowered, lower, lower_for, render};
use pomme_shader::iris::programs::Gbuffers;
use pomme_shader::iris::{CompiledProgram, ShaderPack};

const OVERWORLD: &str = "minecraft:overworld";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../tests/ingame/fixtures/shaderpacks/{name}"))
}

/// A pack folder in the temp directory, removed when dropped.
struct TempPack {
    root: PathBuf,
    pack: ShaderPack,
}

impl std::ops::Deref for TempPack {
    type Target = ShaderPack;

    fn deref(&self) -> &ShaderPack {
        &self.pack
    }
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// A pack folder in the temp directory with `files` below `shaders/`.
fn pack(name: &str, files: &[(&str, &str)]) -> TempPack {
    let root = std::env::temp_dir().join(format!("pomme-iris-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for (path, text) in files {
        let path = root.join("shaders").join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let pack = ShaderPack::open(&root).expect("a pack");
    TempPack { root, pack }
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
            "shadow_water (shadow)",
            "sky (gbuffers_skybasic, gbuffers_skytextured)",
            "terrain (gbuffers_textured_lit)",
            "entities (gbuffers_textured_lit)",
            "block_entities (gbuffers_textured_lit)",
            "entities_translucent (gbuffers_textured_lit)",
            "entity_eyes (gbuffers_spidereyes)",
            "entities_swirl (gbuffers_textured_lit)",
            "particles (gbuffers_particles)",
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
    // colortex0 clears to the fog, whose color the engine knows.
    let clear = pass(graph, "clear colortex0, depthtex0");
    assert_eq!(clear.kind_name(), Some("iris:clear"));
    let compiled = &lowered.compiled;
    let at = |name| {
        compiled
            .passes
            .iter()
            .find(|p| graph.passes[p.pass].name == name)
            .unwrap()
    };
    assert_eq!(
        at("clear colortex0, depthtex0").color[0].load,
        LoadOp::Clear(ClearValue::EngineFog)
    );
    assert_eq!(at("final").color[0].store, StoreOp::Store);
}

/// `depthtex1` is copied from what the opaque geometry drew, for a pack that
/// samples it.
#[test]
fn depthtex1_is_the_opaque_depth() {
    let pack = pack(
        "depthtex1",
        &[
            ("gbuffers_textured_lit.vsh", VERTEX),
            ("gbuffers_textured_lit.fsh", &full_screen(&[], "0")),
            ("final.vsh", VERTEX),
            ("final.fsh", &full_screen(&["colortex0", "depthtex1"], "0")),
        ],
    );
    let lowered = lowered(&pack);
    let graph = &lowered.graph;
    let order: Vec<&str> = graph.passes.iter().map(|p| p.name.as_str()).collect();
    let at = |name: &str| order.iter().position(|n| n.starts_with(name)).unwrap();
    assert!(at("particles ") < at("copy depthtex1"), "{order:?}");
    assert!(at("copy depthtex1") < at("water "), "{order:?}");
    let copy = &lowered.compiled.passes[at("copy depthtex1")];
    assert!(
        copy.barriers.iter().any(
            |b| graph.resource(b.subresource.resource).name == "depthtex0"
                && b.from == Use::DepthAttachment
                && b.to == Use::DepthCopySrc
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

/// What the engine draws each pass with, in the graph's order: the programs,
/// compiled once however many passes use them, the textures their outputs
/// and samplers name, and nothing for what the engine binds itself.
#[test]
fn passes_say_what_the_engine_draws_with() {
    let pack = ShaderPack::open(&fixture("pomme_test")).expect("the fixture");
    let lowered = lowered(&pack);
    let graph = &lowered.graph;
    let engine: Vec<&str> = graph
        .passes
        .iter()
        .filter_map(KindName::kind_name)
        .filter(|n| *n != "iris:clear")
        .collect();
    let listed: Vec<&str> = lowered.passes.iter().map(|p| p.engine.as_str()).collect();
    assert_eq!(listed, engine);
    let unique: std::collections::BTreeSet<&str> = listed.iter().copied().collect();
    assert_eq!(unique.len(), listed.len(), "{listed:?}");
    let find = |name: &str| lowered.passes.iter().find(|p| p.engine == name).unwrap();

    let sky = find("iris:sky");
    assert_eq!(sky.draw, Some(Draw::Sky));
    let fills: Vec<&[Gbuffers]> = sky.programs.iter().map(|p| p.fills.as_slice()).collect();
    assert_eq!(fills, [[Gbuffers::SkyBasic], [Gbuffers::SkyTextured]]);
    let (entities, swirl) = (find("iris:entities"), find("iris:entities_swirl"));
    assert!(Arc::ptr_eq(
        &entities.programs[0].compiled,
        &swirl.programs[0].compiled
    ));

    for (pass, listed) in graph
        .passes
        .iter()
        .filter(|p| p.kind_name().is_some_and(|n| n != "iris:clear"))
        .zip(&lowered.passes)
    {
        for p in &listed.programs {
            assert_eq!(p.samplers.len(), p.compiled.interface.samplers.len());
            for s in p.samplers.iter().flatten() {
                assert!(pass.reads.iter().any(|r| r.resource == s.resource));
            }
            for id in &p.color {
                assert!(pass.color.iter().any(|c| c.target.resource == *id));
            }
            assert_eq!(p.depth, pass.depth.as_ref().map(|d| d.target.resource));
        }
    }
    let last = lowered.passes.last().unwrap();
    assert_eq!((last.engine.as_str(), last.draw), (FINAL, None));
}

/// A pack with one program for both of the sky's draws has it once.
#[test]
fn one_program_can_fill_both_skies() {
    let pack = pack(
        "one-sky",
        &[
            ("gbuffers_basic.vsh", VERTEX),
            ("gbuffers_basic.fsh", &full_screen(&[], "0")),
        ],
    );
    let lowered = lowered(&pack);
    let sky = lowered.passes.iter().find(|p| p.engine == "iris:sky");
    let programs = &sky.unwrap().programs;
    assert_eq!(programs.len(), 1);
    assert_eq!(
        programs[0].fills,
        [Gbuffers::SkyBasic, Gbuffers::SkyTextured]
    );
}

/// Water's top is a quad each way and its sides one, so each is shaded once
/// from either side; the shadow pass culls nothing.
#[test]
fn water_drops_its_back_faces_but_for_fluid_sides() {
    let pack = pack(
        "water",
        &[
            ("gbuffers_water.vsh", VERTEX),
            ("gbuffers_water.fsh", &full_screen(&[], "0")),
            ("gbuffers_terrain.vsh", VERTEX),
            ("gbuffers_terrain.fsh", &full_screen(&[], "0")),
            ("shadow.vsh", VERTEX),
            ("shadow.fsh", &full_screen(&[], "0")),
            ("final.vsh", VERTEX),
            ("final.fsh", &full_screen(&["colortex0", "shadowtex0"], "0")),
        ],
    );
    let lowered = lowered(&pack);
    let program = |draw: Draw| {
        let pass = lowered.passes.iter().find(|p| p.draw == Some(draw));
        &pass.unwrap().programs[0].compiled.interface
    };
    let water = program(Draw::Water);
    assert!(water.vertex.contains("flat out int pomme_two_sided;"));
    assert!(
        water
            .vertex
            .contains("pomme_two_sided = int(pomme_fluid && ")
    );
    let main = water.fragment.rsplit("void main()").next().unwrap();
    let discard = main.find("if (pomme_two_sided == 0 && !gl_FrontFacing) discard;");
    assert!(discard.unwrap() < main.find("pack_main();").unwrap());
    for draw in [Draw::Terrain, Draw::ShadowTerrain, Draw::ShadowWater] {
        let other = program(draw);
        assert!(!other.vertex.contains("pomme_two_sided"), "{draw:?}");
        assert!(!other.fragment.contains("gl_FrontFacing"), "{draw:?}");
    }
}

/// Terrain's cutout layer has holes, its solid layer no `discard`, and a
/// pack's own alpha test is both layers'.
#[test]
fn terrain_layers_are_alpha_tested_apart() {
    const FRAGMENT: &str = "#version 120\nvoid main() { gl_FragData[0] = vec4(1.0); }\n";
    let last = full_screen(&["colortex0", "shadowtex0"], "0");
    let files = |properties| {
        [
            ("gbuffers_water.vsh", VERTEX),
            ("gbuffers_water.fsh", FRAGMENT),
            ("gbuffers_terrain.vsh", VERTEX),
            ("gbuffers_terrain.fsh", FRAGMENT),
            ("shadow.vsh", VERTEX),
            ("shadow.fsh", FRAGMENT),
            ("final.vsh", VERTEX),
            ("final.fsh", last.as_str()),
            ("shaders.properties", properties),
        ]
    };
    let tests = |pack: &ShaderPack, draw: Draw| -> (String, Option<String>) {
        let lowered = lowered(pack);
        let pass = lowered.passes.iter().find(|p| p.draw == Some(draw));
        let program = &pass.unwrap().programs[0];
        let test = |c: &CompiledProgram| {
            let (_, test) = c
                .interface
                .fragment
                .split_once("pomme_alpha_test() {")
                .unwrap();
            test.split_once('}').unwrap().0.trim().to_owned()
        };
        if let Some(cutout) = &program.cutout {
            assert_eq!(cutout.vertex, program.compiled.vertex);
            assert_eq!(cutout.sampled, program.compiled.sampled);
        }
        (test(&program.compiled), program.cutout.as_deref().map(test))
    };
    let greater = |alpha: &str| format!("if (!(pomme_FragData0.a > {alpha})) discard;");

    let defaults = pack("alpha-defaults", &files(""));
    for draw in [Draw::Terrain, Draw::ShadowTerrain] {
        assert_eq!(
            tests(&defaults, draw),
            (String::new(), Some(greater("0.5"))),
            "{draw:?}"
        );
    }
    assert_eq!(tests(&defaults, Draw::Water), (greater("0.0001"), None));
    assert_eq!(tests(&defaults, Draw::ShadowWater), (greater("0.1"), None));

    let own = pack(
        "alpha-own",
        &files("alphaTest.gbuffers_terrain = GREATER 0.3\nalphaTest.shadow = off\n"),
    );
    assert_eq!(tests(&own, Draw::Terrain), (greater("0.3"), None));
    assert_eq!(tests(&own, Draw::ShadowTerrain), (String::new(), None));
}

/// Entities and block entities cast through their own shadow programs, or
/// `shadow`, unless the pack turns their shadows off; shadow maps are no
/// wider than the device's textures, and sampled as the pack says.
#[test]
fn shadow_casters_and_maps_follow_the_pack() {
    const FRAGMENT: &str = "#version 120\nvoid main() { gl_FragData[0] = vec4(1.0); }\n";
    let final_fragment = format!(
        "/*\nconst int shadowMapResolution = 4096;\nconst bool shadowtex1Nearest = true;\n*/\n{}",
        full_screen(&["shadowtex0", "shadowtex1", "depthtex0", "colortex0"], "0")
    );
    let files = |properties| {
        [
            ("shadow.vsh", VERTEX),
            ("shadow.fsh", FRAGMENT),
            ("shadow_block.vsh", VERTEX),
            ("shadow_block.fsh", FRAGMENT),
            ("final.vsh", VERTEX),
            ("final.fsh", final_fragment.as_str()),
            ("shaders.properties", properties),
        ]
    };
    let cast = |lowered: &Lowered| -> Vec<(String, String)> {
        lowered
            .passes
            .iter()
            .filter(|p| p.draw.is_some_and(Draw::shadow))
            .map(|p| (p.engine.clone(), p.programs[0].compiled.path.clone()))
            .collect()
    };
    let expect = |list: &[(&str, &str)]| -> Vec<(String, String)> {
        list.iter()
            .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
            .collect()
    };
    let all = pack("casters", &files(""));
    // The smallest of the shadow maps' formats bounds them all.
    let limits = Limits {
        texture_size: &|f| match f {
            Format::Depth32Float => 8192,
            _ => 2048,
        },
        ..Limits::NONE
    };
    let limited = lower_for(&all, OVERWORLD, limits, &AtomicBool::new(false))
        .unwrap_or_else(|d| panic!("{}", render(&d, &all)));
    assert_eq!(
        cast(&limited),
        expect(&[
            ("iris:shadow_terrain", "shadow"),
            ("iris:shadow_entities", "shadow"),
            ("iris:shadow_block_entities", "shadow_block"),
            ("iris:shadow_water", "shadow"),
        ])
    );
    let shadowtex0 = limited
        .graph
        .resources
        .iter()
        .find(|r| r.name == "shadowtex0");
    let ResourceKind::Texture(desc) = &shadowtex0.unwrap().kind else {
        panic!("a texture");
    };
    assert_eq!(desc.size, Size::fixed(2048, 2048));
    let last = &limited.passes.last().unwrap().programs[0];
    let read: Vec<(String, bool)> = last
        .samplers
        .iter()
        .flatten()
        .map(|s| {
            let name = limited.graph.resource(s.resource).name.clone();
            (name, s.nearest)
        })
        .collect();
    assert_eq!(
        read,
        [
            ("colortex0".to_owned(), false),
            ("depthtex0".to_owned(), true),
            ("shadowtex0".to_owned(), false),
            ("shadowtex1".to_owned(), true),
        ]
    );

    let none = pack(
        "no-casters",
        &files("shadowEntities = false\nshadowBlockEntities = false\n"),
    );
    assert_eq!(
        cast(&lowered(&none)),
        expect(&[
            ("iris:shadow_terrain", "shadow"),
            ("iris:shadow_water", "shadow"),
        ])
    );
    assert!(lower_for(&all, OVERWORLD, limits, &AtomicBool::new(true)).is_err());
}

/// Each full-screen pass writes the copies it doesn't read; a buffer that
/// keeps its contents and ends the frame flipped changes places with its
/// other copy.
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
    assert!(graph.passes.iter().all(|p| !p.name.starts_with("swap")));
    let exchanged = graph.exchanges[0].map(Access::whole);
    assert_eq!(names(&graph, &exchanged), ["colortex3.alt", "colortex3"]);
}

fn pack_with_odd_flip() -> TempPack {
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
            ("composite3.csh", "#version 430\nvoid main() {}\n"),
            (
                "shaders.properties",
                "texture.composite.colortex5 = noise.png\nprogram.composite3.enabled = false\n",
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

/// `noisetex` is the pack's image at its size, else random texels at
/// `noiseTextureResolution`; an image that can't be used is W1504.
#[test]
fn noise_comes_from_the_pack() {
    let noise = |name: &str, fragment: String, path: &str, files: &[(&str, &[u8])]| {
        let properties = format!("texture.noise = {path}\n");
        let pack = pack(
            name,
            &[
                ("composite.vsh", VERTEX),
                ("composite.fsh", &fragment),
                (
                    "shaders.properties",
                    if path.is_empty() { "" } else { &properties },
                ),
            ],
        );
        for (path, bytes) in files {
            std::fs::write(pack.root.join("shaders").join(path), bytes).unwrap();
        }
        let lowered = lowered(&pack);
        let codes: Vec<&str> = lowered.warnings.iter().map(|w| w.code).collect();
        (lowered.noise, codes)
    };
    let sampling = || full_screen(&["noisetex"], "0");
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbaImage::from_pixel(3, 2, image::Rgba([1, 2, 3, 4]))
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let png: &[u8] = &png.into_inner();

    for path in ["noise.png", "/noise.png"] {
        let (own, codes) = noise("noise-own", sampling(), path, &[("noise.png", png)]);
        let own = own.unwrap();
        assert_eq!((own.width, own.height), (3, 2));
        assert_eq!(own.pixels[..4], [1, 2, 3, 4]);
        assert_eq!(codes, [""; 0]);
    }

    let resolution = format!("{}const int noiseTextureResolution = 64;\n", sampling());
    let (random, codes) = noise("noise-random", resolution, "", &[]);
    assert_eq!(random.unwrap().width, 64);
    assert_eq!(codes, [""; 0]);

    for path in ["missing.png", "../../secret.png", "broken.png"] {
        let files: &[(&str, &[u8])] = &[("broken.png", &png[..20])];
        let (random, codes) = noise("noise-bad", sampling(), path, files);
        assert_eq!(random.unwrap().width, 256, "{path}");
        assert_eq!(codes, ["W1504"], "{path}");
    }

    let (unread, codes) = noise("noise-unread", full_screen(&[], "0"), "missing.png", &[]);
    assert_eq!(unread, None);
    assert_eq!(codes, [""; 0]);
}

/// A kept buffer left flipped by a program that may discard is copied back,
/// as what it leaves alone shows through; a 32-bit float one exactly, which
/// needs no filtering.
#[test]
fn kept_float_buffers_copy_back_exactly() {
    let pack = pack(
        "float-swap",
        &[
            ("composite.vsh", VERTEX),
            (
                "composite.fsh",
                &format!(
                    "/*\nconst int colortex3Format = RGBA32F;\nconst bool colortex3Clear = false;\n*/\n{}",
                    full_screen(&["colortex3"], "3").replace(
                        "void main() {",
                        "void main() {\n    if (texcoord.x < 0.5) discard;"
                    )
                ),
            ),
            ("final.vsh", VERTEX),
            ("final.fsh", &full_screen(&["colortex3"], "0")),
        ],
    );
    let graph = lowered(&pack).graph;
    let PassKind::Copy { from, to } = pass(&graph, "swap colortex3").kind else {
        panic!("a copy");
    };
    assert_eq!(names(&graph, &[from, to]), ["colortex3.alt", "colortex3"]);
}

/// A sampler a shared include declares but the stage never reads is no read,
/// so a program drawing into it needs no copy.
#[test]
fn declared_but_unused_samplers_are_no_reads() {
    let fragment = "#version 120\nuniform sampler2D colortex0;\nuniform sampler2D colortex2;\n\
                    varying vec2 texcoord;\n/* DRAWBUFFERS:0 */\n\
                    void main() {\n    gl_FragData[0] = texture2D(colortex2, texcoord);\n}\n";
    let pack = pack(
        "unused-sampler",
        &[
            ("gbuffers_terrain.vsh", VERTEX),
            ("gbuffers_terrain.fsh", fragment),
        ],
    );
    let lowered = lowered(&pack);
    let graph = &lowered.graph;
    let terrain = pass(graph, "terrain (gbuffers_terrain)");
    assert_eq!(names(graph, &terrain.reads), ["colortex2"]);
    assert!(lowered.warnings.iter().all(|w| w.code != "W1310"));
}

/// A dimension's folder replaces the root, and `dimension.properties` can
/// name other folders.
#[test]
fn dimensions_read_their_folders() {
    let composite = full_screen(&["colortex0"], "0");
    let pack = pack(
        "dimensions",
        &[
            ("composite.vsh", VERTEX),
            ("composite.fsh", &composite),
            ("world-1/composite.vsh", VERTEX),
            ("world-1/composite.fsh", &composite),
            ("world-1/composite1.vsh", VERTEX),
            ("world-1/composite1.fsh", &composite),
            ("sky/composite.vsh", VERTEX),
            ("sky/composite.fsh", &composite),
            (
                "dimension.properties",
                "dimension.sky = minecraft:the_end\n",
            ),
        ],
    );
    let programs = |dimension| {
        let graph = lower(&pack, dimension)
            .unwrap_or_else(|d| panic!("{}", render(&d, &pack)))
            .graph;
        graph
            .passes
            .iter()
            .filter(|p| p.name.contains("composite"))
            .map(|p| p.name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(programs(OVERWORLD), ["composite"]);
    assert_eq!(
        programs("minecraft:the_nether"),
        ["world-1/composite", "world-1/composite1"]
    );
    assert_eq!(programs("minecraft:the_end"), ["sky/composite"]);
}

/// A missing include is one finding at the `#include`, however many slots
/// fall back to the program, and the program counts as drawn.
#[test]
fn a_missing_include_is_one_finding_at_its_line() {
    let pack = pack(
        "include",
        &[
            (
                "gbuffers_textured_lit.vsh",
                &VERTEX.replace("void main", "#include \"/lib/missing.glsl\"\nvoid main"),
            ),
            ("gbuffers_textured_lit.fsh", &full_screen(&[], "0")),
        ],
    );
    let findings = lower(&pack, OVERWORLD).expect_err("the include is missing");
    let codes: Vec<&str> = findings.iter().map(|d| d.code).collect();
    assert_eq!(codes, ["E1101"], "{}", render(&findings, &pack));
    let span = findings[0].span.as_ref().unwrap();
    assert_eq!(
        (span.file.as_str(), span.line),
        ("shaders/gbuffers_textured_lit.vsh", 3)
    );
}

/// Draw buffers past what a program or the pack can have are E1302, and
/// dropped before they reach the graph.
#[test]
fn draw_buffers_are_bounded() {
    let pack = pack(
        "draw-buffers",
        &[
            ("composite.vsh", VERTEX),
            ("composite.fsh", &full_screen(&[], &"0".repeat(5000))),
            ("shadow.vsh", VERTEX),
            ("shadow.fsh", &full_screen(&[], "9")),
        ],
    );
    let findings = lower(&pack, OVERWORLD).expect_err("too many buffers");
    let mut messages: Vec<String> = findings
        .iter()
        .map(|d| format!("{}: {}", d.code, d.message))
        .collect();
    messages.sort();
    assert_eq!(
        messages,
        [
            "E1302: `composite` draws into 5000 buffers; a program draws into at most 8",
            "E1302: `composite` draws into colortex0 twice",
            "E1302: `shadow` draws into shadowcolor9; buffers are shadowcolor0 to shadowcolor7",
        ],
        "{}",
        render(&findings, &pack)
    );
}

/// A program with more samplers than the device binds is E1303, declared
/// ones counted.
#[test]
fn samplers_are_bounded_by_the_device() {
    let names: Vec<String> = (0..20).map(|i| format!("extra{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let pack = pack(
        "samplers",
        &[
            ("composite.vsh", VERTEX),
            ("composite.fsh", &full_screen(&names, "0")),
        ],
    );
    let lower = |samplers| {
        let limits = Limits {
            samplers,
            ..Limits::NONE
        };
        lower_for(&pack, OVERWORLD, limits, &AtomicBool::new(false))
    };
    lower(20).unwrap_or_else(|d| panic!("{}", render(&d, &pack)));
    let findings = lower(19).expect_err("too many samplers");
    let messages: Vec<String> = findings
        .iter()
        .map(|d| format!("{}: {}", d.code, d.message))
        .collect();
    assert_eq!(
        messages,
        ["E1303: `composite` has 20 samplers; this GPU binds at most 19"]
    );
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
