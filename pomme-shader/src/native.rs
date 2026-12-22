//! Native shader packs: a `pomme-shader.toml` manifest and WGSL modules,
//! read into a frame graph of geometry, full-screen, compute and copy passes
//! that run after the vanilla world and present their final image.
//!
//! [`build`] reads the manifest strictly, every value with its place in the
//! file, compiles each pass's shader with naga, and checks the resulting
//! graph with [`crate::graph`], so every finding is a coded
//! [`Diagnostic`] pointing into the pack. `docs/shaders/NATIVE.md`
//! describes the format.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::Range;

use toml_edit::Document;

use crate::classes::{self, Class, Source};
use crate::diagnostic::{self, Diagnostic, SourceText, Span};
use crate::ir::*;
use crate::read::{Node, Reader, Spanned, Tbl};
use crate::shader::{self, Context};
use crate::source::PackSource;
use crate::wgsl::{Composer, Library};
use crate::{catalog, graph};

/// The manifest's file name in the pack.
pub const MANIFEST: &str = "pomme-shader.toml";

/// The manifest format this engine reads.
pub const FORMAT: i64 = 1;

/// What the vanilla world drew this frame, display-encoded `rgba8unorm`
/// at the render size; a pack reads it by this name.
pub const SCENE: &str = "pomme:scene";
/// The vanilla world's depth: 0 at the near plane, 1 at the far plane and
/// where nothing was drawn.
pub const DEPTH: &str = "pomme:depth";

/// The engine images a pack's graph names, as the vanilla graph names them:
/// the frame's color, which the present pass writes, and its depth.
pub const ENGINE_FRAME: &str = "swapchain";
pub const ENGINE_DEPTH: &str = "depth";

/// The most color targets a full-screen pass may have.
const MAX_COLOR: usize = 8;
/// The most passes, resources and geometry programs a pack may declare.
const MAX_PASSES: usize = 128;
const MAX_RESOURCES: usize = 128;
const MAX_PROGRAMS: usize = 128;
/// The most `draw` selectors a geometry pass may list, and class draws a
/// pack's geometry passes may compile in all: each is a pipeline.
const MAX_SELECTORS: usize = 32;
const MAX_DRAWS: usize = 256;
/// The most textures a pass may sample and write: the sampled images and
/// storage images every Vulkan device binds per stage. The engine's own
/// images in the stage count too: a geometry pass's classes'
/// ([`Class::engine_images`]), and the voxel window's in other passes
/// ([`EngineBinding::images`]).
pub const MAX_READS: usize = 16;
const MAX_WRITES: usize = 4;
/// The voxel window's size along an axis is a multiple of `VOXEL_STEP`,
/// four sections, and at most `MAX_VOXEL_AXIS`; all of it holds at most
/// `MAX_VOXELS`, which take 256 MiB.
const VOXEL_STEP: i64 = 64;
const MAX_VOXEL_AXIS: i64 = 512;
const MAX_VOXELS: u32 = 64 << 20;
/// The most layers a depth texture array may have; every Vulkan device makes
/// at least 256.
const MAX_LAYERS: u32 = 16;
/// Tokens in one size expression. This bounds the expression tree's depth,
/// nested parentheses or a long flat product alike, so parsing, evaluating
/// or dropping it can't overflow the stack.
const MAX_SIZE_TOKENS: usize = 64;

/// A pack read and compiled into its graph.
#[derive(Clone, Debug)]
pub struct Pack {
    pub id: String,
    pub name: String,
    pub version: String,
    /// The pack's passes over the engine images [`ENGINE_FRAME`] and
    /// [`ENGINE_DEPTH`], ending in the present pass. It compiles on its
    /// own; the engine runs it after the vanilla world's passes.
    pub graph: FrameGraph,
}

/// Reads and compiles the pack in `source`, or says everything wrong with
/// it, sorted by place in the pack.
pub fn build(source: &dyn PackSource) -> Result<Pack, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let pack = read(source, &mut diagnostics);
    if diagnostics.is_empty()
        && let Some(pack) = pack
    {
        return Ok(pack);
    }
    diagnostic::sort(&mut diagnostics);
    Err(diagnostics)
}

/// The rustc-style form of `diagnostics`, quoting the pack's lines.
pub fn render(diagnostics: &[Diagnostic], source: &dyn PackSource) -> String {
    let files: BTreeMap<String, String> = diagnostics
        .iter()
        .flat_map(|d| {
            d.span
                .as_deref()
                .into_iter()
                .chain(d.notes.iter().filter_map(|n| n.span.as_ref()))
        })
        .filter_map(|s| Some((s.file.clone(), source.read_text(&s.file).ok()?)))
        .collect();
    diagnostics
        .iter()
        .map(|d| d.render(&files))
        .collect::<Vec<_>>()
        .join("\n")
}

fn read(source: &dyn PackSource, diagnostics: &mut Vec<Diagnostic>) -> Option<Pack> {
    let text = match source.read_text(MANIFEST) {
        Ok(text) => text,
        Err(e) => {
            diagnostics.push(e.diagnostic(MANIFEST, None));
            return None;
        }
    };
    let text = SourceText::new(MANIFEST, text);
    let document = match Document::parse(text.text.as_str()) {
        Ok(document) => document,
        Err(e) => {
            let at = e.span().map(|r| text.span(r));
            diagnostics.push(
                Diagnostic::new(
                    "E0100",
                    format!("`{MANIFEST}` is not valid TOML: {}", e.message()),
                )
                .at(at),
            );
            return None;
        }
    };
    let mut reader = Reader::new(&text);
    let manifest = Manifest::read(&mut reader, &document);
    diagnostics.append(&mut reader.diagnostics);
    let manifest = manifest?;
    if !diagnostics.is_empty() {
        return None;
    }
    let mut lowering = Lowering {
        source,
        text: &text,
        manifest: &manifest,
        graph: FrameGraph {
            label: manifest.id.value.clone(),
            voxels: manifest.voxels,
            ..FrameGraph::default()
        },
        ids: BTreeMap::new(),
        internal: BTreeMap::new(),
        locations: Vec::new(),
        vertex: None,
        written: BTreeSet::new(),
        diagnostics: Vec::new(),
    };
    lowering.lower();
    diagnostics.append(&mut lowering.diagnostics);
    if !diagnostics.is_empty() {
        return None;
    }
    let Lowering {
        graph, locations, ..
    } = lowering;
    if let Err(mut found) = graph::compile_located(&graph, &|i| locations.get(i).cloned().flatten())
    {
        diagnostics.append(&mut found);
        return None;
    }
    Some(Pack {
        id: manifest.id.value,
        name: manifest.name.value,
        version: manifest.version.value,
        graph,
    })
}

/// A resource reference: a name, or a table naming one mip or layer.
#[derive(Clone, Debug)]
struct AccessDecl {
    resource: Spanned<String>,
    mip: Option<Spanned<i64>>,
    layer: Option<Spanned<i64>>,
    span: Range<usize>,
}

#[derive(Clone, Debug)]
struct ResourceDecl {
    name: Spanned<String>,
    format: Spanned<Format>,
    size: Spanned<Size>,
    dimension: Dimension,
    layers: u32,
    mips: Mips,
    /// What the first pass to draw into it each frame clears it to; for a
    /// carried texture, also what it holds before the first frame.
    clear: Option<ClearValue>,
    carry: Carry,
}

/// What a resource keeps from frame to frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carry {
    Nothing,
    /// `history = true`: the last frame's contents, read as `<name>.previous`.
    History,
    /// `persistent = true`: one texture every frame goes on with.
    Persistent,
}

/// A geometry program: the functions a geometry pass draws its classes
/// with, and those it draws particular classes with.
#[derive(Clone, Debug)]
struct ProgramDecl {
    name: Spanned<String>,
    span: Range<usize>,
    module: Spanned<String>,
    vertex: Option<Spanned<String>>,
    surface: Spanned<String>,
    classes: Vec<(Class, ClassOverride)>,
}

/// A program's functions for one class, in place of its own.
#[derive(Clone, Debug, Default)]
struct ClassOverride {
    vertex: Option<Spanned<String>>,
    surface: Option<Spanned<String>>,
}

impl ProgramDecl {
    /// The vertex and surface functions `class` draws with.
    fn functions(&self, class: Class) -> (Option<&Spanned<String>>, &Spanned<String>) {
        let over = self
            .classes
            .iter()
            .find(|(c, _)| *c == class)
            .map(|(_, o)| o);
        (
            over.and_then(|o| o.vertex.as_ref())
                .or(self.vertex.as_ref()),
            over.and_then(|o| o.surface.as_ref())
                .unwrap_or(&self.surface),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassKindDecl {
    Geometry,
    Fullscreen,
    Compute,
    Copy,
    Present,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    /// The source holds sRGB-encoded values, as `pomme:scene` does.
    Srgb,
    /// The source holds linear values; the present pass encodes them.
    Linear,
}

#[derive(Clone, Debug)]
enum DispatchDecl {
    Groups([u32; 3]),
    Invocations(Size),
    /// The size of a texture the pack names.
    Texture(Spanned<String>),
}

#[derive(Clone, Debug)]
struct PassDecl {
    span: Range<usize>,
    name: Option<Spanned<String>>,
    kind: Spanned<PassKindDecl>,
    module: Option<Spanned<String>>,
    entry: Option<Spanned<String>>,
    reads: Vec<AccessDecl>,
    writes: Vec<AccessDecl>,
    color: Vec<AccessDecl>,
    dispatch: Option<DispatchDecl>,
    from: Option<AccessDecl>,
    to: Option<AccessDecl>,
    source: Option<AccessDecl>,
    encoding: Encoding,
    program: Option<Spanned<String>>,
    draw: Vec<Spanned<String>>,
    depth: Option<AccessDecl>,
}

impl PassDecl {
    fn label(&self) -> &str {
        self.name.as_ref().map_or("present", |n| n.value.as_str())
    }
}

struct Manifest {
    id: Spanned<String>,
    name: Spanned<String>,
    version: Spanned<String>,
    /// `[engine] voxels`: the voxel window's size.
    voxels: Option<[u32; 3]>,
    resources: Vec<ResourceDecl>,
    programs: Vec<ProgramDecl>,
    passes: Vec<PassDecl>,
}

/// Keys of the native format this engine doesn't read yet, with what
/// brings them.
const LATER: [(&str, &str); 11] = [
    ("options", "pack options"),
    ("ui", "pack options"),
    ("views", "shadow views"),
    ("undrawn", "warnings for undrawn geometry"),
    ("materials", "material tables"),
    ("blend", "blend overrides"),
    ("features", "device features"),
    ("dimensions", "pack options"),
    ("extension_points", "mod extensions"),
    ("base", "pack variants"),
    ("description", "pack selection"),
];

/// WGSL's keywords and the reserved words a pack might pick as a name.
const RESERVED: [&str; 34] = [
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "false",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "requires",
    "return",
    "struct",
    "switch",
    "true",
    "var",
    "while",
    "array",
    "bool",
    "f32",
    "i32",
    "u32",
    "sampler",
    "texture_2d",
    "main",
];

fn identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && name != "_"
        && !name.starts_with("__")
        && !RESERVED.contains(&name)
}

impl Manifest {
    fn read(r: &mut Reader, document: &Document<&str>) -> Option<Self> {
        let all = 0..r.text.text.len();
        let root = Tbl {
            like: document.as_table(),
            span: all.clone(),
            name: "the manifest".to_owned(),
        };
        let top = [
            "format",
            "id",
            "name",
            "version",
            "catalog",
            "engine",
            "resources",
            "programs",
            "pass",
        ];
        later_keys(r, &root, &top);

        let format = r
            .required(&root, "format")
            .and_then(|n| r.integer(n, &all, "format"));
        if let Some(format) = &format
            && format.value != FORMAT
        {
            r.push(
                Diagnostic::new(
                    "E0101",
                    format!(
                        "manifest format {} is not supported; this engine reads format {FORMAT}",
                        format.value
                    ),
                )
                .at(r.span(format.span.clone())),
            );
        }
        let catalog = r
            .required(&root, "catalog")
            .and_then(|n| r.string(n, &all, "catalog"));
        if let Some(catalog) = &catalog
            && catalog.value != catalog::VERSION
        {
            r.push(
                Diagnostic::new(
                    "E0101",
                    format!(
                        "catalog `{}` is not supported; this engine provides catalog `{}`",
                        catalog.value,
                        catalog::VERSION
                    ),
                )
                .at(r.span(catalog.span.clone())),
            );
        }
        let text =
            |r: &mut Reader, key: &str| r.required(&root, key).and_then(|n| r.string(n, &all, key));
        let id = text(r, "id");
        let name = text(r, "name");
        let version = text(r, "version");
        if let Some(id) = &id
            && (id.value.is_empty()
                || !id
                    .value
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "_-.".contains(c)))
        {
            r.invalid(
                &id.span,
                "`id` must be lowercase letters, digits, `_`, `-` and `.`",
            );
        }

        let voxels = root
            .get("engine")
            .and_then(|node| r.table(node, "`engine`", &all))
            .and_then(|t| {
                later_keys(r, &t, &["voxels"]);
                read_voxels(r, t.get("voxels")?, &t.span)
            });
        let resources = match root.get("resources") {
            Some(node) => r
                .table(node, "`resources`", &all)
                .map(|t| read_resources(r, &t))
                .unwrap_or_default(),
            None => Vec::new(),
        };
        r.unique(resources.iter().map(|d| &d.name), "resources");
        // Their last frames are items of `pack::pass` too.
        for history in resources.iter().filter(|d| d.carry == Carry::History) {
            let last = previous(&history.name.value);
            if let Some(taken) = resources.iter().find(|d| d.name.value == item(&last)) {
                r.push(
                    Diagnostic::new(
                        "E0108",
                        format!(
                            "resource `{0}` and `{last}`, the last frame of `{1}`, are both `{0}` in `pack::pass`",
                            taken.name.value, history.name.value
                        ),
                    )
                    .at(r.span(taken.name.span.clone()))
                    .help(format!("rename `{}`", taken.name.value)),
                );
            }
        }
        let programs = match root.get("programs") {
            Some(node) => r
                .table(node, "`programs`", &all)
                .map(|t| read_programs(r, &t))
                .unwrap_or_default(),
            None => Vec::new(),
        };
        let passes: Vec<PassDecl> = match r.required(&root, "pass") {
            Some(node) => r
                .array(node, &all, "pass")
                .into_iter()
                .enumerate()
                .filter_map(|(i, n)| {
                    let t = r.table(n, format!("pass {}", i + 1), &all)?;
                    let t = Tbl {
                        name: match t.get("name").and_then(|n| n.as_str()) {
                            Some(name) => format!("pass `{name}`"),
                            None => t.name.clone(),
                        },
                        ..t
                    };
                    read_pass(r, &t)
                })
                .collect(),
            None => Vec::new(),
        };
        r.unique(passes.iter().filter_map(|p| p.name.as_ref()), "passes");
        // A history resource is two textures.
        let textures = resources
            .iter()
            .map(|d| 1 + usize::from(d.carry == Carry::History))
            .sum();
        for (count, most, what) in [
            (textures, MAX_RESOURCES, "resources"),
            (passes.len(), MAX_PASSES, "passes"),
            (programs.len(), MAX_PROGRAMS, "programs"),
        ] {
            if count > most {
                r.push(
                    Diagnostic::new(
                        "E0703",
                        format!("the pack declares {count} {what}; at most {most} are allowed"),
                    )
                    .at(r.span(0..0)),
                );
            }
        }
        Some(Self {
            id: id?,
            name: name?,
            version: version?,
            voxels,
            resources,
            programs,
            passes,
        })
    }
}

/// E0102 for keys outside `allowed`, saying which part of the engine
/// brings the native format's keys this engine doesn't read yet.
fn later_keys(r: &mut Reader, table: &Tbl, allowed: &[&str]) {
    for (key, _) in table.entries() {
        if allowed.contains(&key.value.as_str()) {
            continue;
        }
        let later = LATER.iter().find(|(k, _)| *k == key.value);
        let mut d = Diagnostic::new(
            "E0102",
            format!("unknown key `{}` in {}", key.value, table.name),
        )
        .at(r.span(key.span.clone()));
        d = match later {
            Some((_, what)) => d.note(format!(
                "`{}` is part of the native format, but this engine doesn't read it until it supports {what}",
                key.value
            )),
            None => d.help(format!(
                "valid keys: {}",
                allowed
                    .iter()
                    .map(|k| format!("`{k}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        };
        r.push(d);
    }
}

/// `[engine] voxels`: the voxel window's size in blocks.
fn read_voxels(r: &mut Reader, node: Node, fallback: &Range<usize>) -> Option<[u32; 3]> {
    let at = r.range(node, fallback);
    let axes: Vec<Option<i64>> = node
        .as_array()
        .unwrap_or_default()
        .into_iter()
        .map(Node::as_integer)
        .collect();
    let fits = |v: i64| v % VOXEL_STEP == 0 && (VOXEL_STEP..=MAX_VOXEL_AXIS).contains(&v);
    let [Some(x), Some(y), Some(z)] = axes[..] else {
        r.invalid(
            &at,
            "`voxels` must be the voxel window's size in blocks, such as `[256, 256, 256]`",
        );
        return None;
    };
    if ![x, y, z].into_iter().all(fits) {
        r.invalid(
            &at,
            &format!(
                "each size in `voxels` must be a multiple of {VOXEL_STEP} from {VOXEL_STEP} to {MAX_VOXEL_AXIS}"
            ),
        );
        return None;
    }
    // In range: the axes fit `u32` and their product, at most 2^27, too.
    let size = [x, y, z].map(|v| v as u32);
    let count: u32 = size.iter().product();
    if count > MAX_VOXELS {
        r.push(
            Diagnostic::new(
                "E0703",
                format!("a voxel window of {x} × {y} × {z} blocks holds {count} voxels; at most {MAX_VOXELS} are allowed"),
            )
            .at(r.span(at)),
        );
        return None;
    }
    Some(size)
}

fn read_resources(r: &mut Reader, table: &Tbl) -> Vec<ResourceDecl> {
    let mut out = Vec::new();
    for (name, node) in table.entries() {
        let Some(t) = r.table(node, format!("resource `{}`", name.value), &name.span) else {
            continue;
        };
        if !identifier(&name.value) || name.value.starts_with("pomme") {
            r.push(
                Diagnostic::new(
                    "E0105",
                    format!("resource name `{}` is not a usable WGSL identifier", name.value),
                )
                .at(r.span(name.span.clone()))
                .help("use letters, digits and `_`, not starting with a digit, `__` or `pomme`, and not a WGSL keyword"),
            );
        }
        later_keys(
            r,
            &t,
            &[
                "kind",
                "dimension",
                "format",
                "size",
                "layers",
                "mips",
                "clear",
                "history",
                "persistent",
            ],
        );
        if let Some(kind) = r
            .required(&t, "kind")
            .and_then(|n| r.choice(n, &t.span, "kind", &[("texture", true), ("buffer", false)]))
            && !kind.value
        {
            r.invalid(
                &kind.span,
                "buffers are part of the native format, but this engine doesn't read them yet",
            );
        }
        let format = r.required(&t, "format").and_then(|n| {
            let s = r.string(n, &t.span, "format")?;
            match Format::from_name(&s.value) {
                Some(f) => Some(Spanned::new(f, s.span)),
                None => {
                    let names: Vec<_> = Format::OWNED
                        .iter()
                        .map(|f| format!("`{}`", f.name()))
                        .collect();
                    r.invalid(
                        &s.span,
                        &format!(
                            "`format` must be one of {}, not `{}`",
                            names.join(", "),
                            s.value
                        ),
                    );
                    None
                }
            }
        });
        let size = r
            .required(&t, "size")
            .and_then(|n| read_size(r, n, &t.span));
        let mips = match t.get("mips") {
            None => Some(Mips::Count(1)),
            Some(n) if n.as_str() == Some("full") => match &size {
                Some(size) if size.value.is_dynamic() => {
                    let at = r.range(n, &t.span);
                    r.invalid(
                        &at,
                        "`mips = \"full\"` on a texture sized by the frame needs `mips` passes, which this engine doesn't run yet; give a count",
                    );
                    None
                }
                _ => Some(Mips::Full),
            },
            Some(n) => r.integer(n, &t.span, "mips").and_then(|m| {
                if (1..=16).contains(&m.value) {
                    Some(Mips::Count(m.value as u32))
                } else {
                    r.invalid(&m.span, "`mips` must be 1 to 16, or `\"full\"`");
                    None
                }
            }),
        };
        let shape = read_layers(r, &t, format.as_ref().map(|f| f.value), mips);
        let clear = match (t.get("clear"), &format) {
            (Some(n), Some(format)) => read_clear(r, n, &t.span, format.value).map(Some),
            _ => Some(None),
        };
        let mut flag = |key: &str| t.get(key).and_then(|n| r.boolean(n, &t.span, key));
        let carry = match (flag("history"), flag("persistent")) {
            (Some(h), Some(p)) if h.value && p.value => {
                r.invalid(
                    &p.span,
                    "a resource is `history` or `persistent`, not both: a history texture already keeps the last frame's contents",
                );
                Carry::Nothing
            }
            (Some(h), _) if h.value => Carry::History,
            (_, Some(p)) if p.value => Carry::Persistent,
            _ => Carry::Nothing,
        };
        if let (Some(format), Some(size), Some((dimension, layers)), Some(mips), Some(clear)) =
            (format, size, shape, mips, clear)
        {
            out.push(ResourceDecl {
                name,
                format,
                size,
                dimension,
                layers,
                mips,
                clear,
                carry,
            });
        }
    }
    out
}

/// A resource's `dimension` and `layers`: a 2D texture, or a `2d_array` of
/// depth layers with one mip.
fn read_layers(
    r: &mut Reader,
    t: &Tbl,
    format: Option<Format>,
    mips: Option<Mips>,
) -> Option<(Dimension, u32)> {
    let dimension = match t.get("dimension") {
        Some(n) => r.choice(
            n,
            &t.span,
            "dimension",
            &[("2d", Dimension::D2), ("2d_array", Dimension::D2Array)],
        )?,
        None => Spanned::new(Dimension::D2, t.span.clone()),
    };
    let layers = match t.get("layers") {
        Some(n) => Some(r.integer(n, &t.span, "layers")?),
        None => None,
    };
    if dimension.value == Dimension::D2 {
        return match layers {
            None => Some((Dimension::D2, 1)),
            Some(layers) => {
                r.invalid(
                    &layers.span,
                    "`layers` applies to `dimension = \"2d_array\"`",
                );
                None
            }
        };
    }
    if format.is_some_and(|f| !f.is_depth()) {
        r.invalid(
            &dimension.span,
            "a `2d_array` needs `format = \"depth32float\"`; this engine doesn't make color arrays yet",
        );
        return None;
    }
    if mips.is_some_and(|m| m != Mips::Count(1)) {
        r.invalid(&dimension.span, "a `2d_array` has one mip");
        return None;
    }
    let Some(layers) = layers else {
        return Some((Dimension::D2Array, 1));
    };
    match u32::try_from(layers.value) {
        Ok(count @ 1..=MAX_LAYERS) => Some((Dimension::D2Array, count)),
        Ok(count) if count > 0 => {
            r.push(
                Diagnostic::new(
                    "E0703",
                    format!(
                        "{} has {count} layers; at most {MAX_LAYERS} are allowed",
                        t.name
                    ),
                )
                .at(r.span(layers.span)),
            );
            None
        }
        _ => {
            r.invalid(&layers.span, &format!("`layers` must be 1 to {MAX_LAYERS}"));
            None
        }
    }
}

/// A resource's `clear`: `[r, g, b, a]` for a color format, a depth for
/// `depth32float`.
fn read_clear(
    r: &mut Reader,
    node: Node,
    fallback: &Range<usize>,
    format: Format,
) -> Option<ClearValue> {
    let span = r.range(node, fallback);
    if format.is_depth() {
        return match node.as_number() {
            Some(d) if (0.0..=1.0).contains(&d) => Some(ClearValue::Depth(d as f32)),
            _ => {
                r.invalid(&span, "a depth texture's `clear` is a depth from 0 to 1");
                None
            }
        };
    }
    let values: Option<Vec<f32>> = node
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|n| n.as_number().map(|v| v as f32))
                .collect()
        })
        .unwrap_or(None);
    match values
        .and_then(|v| <[f32; 4]>::try_from(v).ok())
        .filter(|c| c.iter().all(|v| v.is_finite()))
    {
        Some(color) => Some(ClearValue::Color(color)),
        None => {
            r.invalid(
                &span,
                "a color texture's `clear` is `[r, g, b, a]`, four finite numbers",
            );
            None
        }
    }
}

/// `[programs.<name>]`: `module`, `surface`, an optional `vertex`, and
/// `[programs.<name>.classes."<class>"]` with either in place of the
/// program's for one class.
fn read_programs(r: &mut Reader, table: &Tbl) -> Vec<ProgramDecl> {
    let mut out = Vec::new();
    for (name, node) in table.entries() {
        let Some(t) = r.table(node, format!("program `{}`", name.value), &name.span) else {
            continue;
        };
        later_keys(r, &t, &["module", "vertex", "surface", "classes"]);
        let string = |r: &mut Reader, key: &str| t.get(key).and_then(|n| r.string(n, &t.span, key));
        let module = r
            .required(&t, "module")
            .and_then(|n| r.string(n, &t.span, "module"));
        let surface = r
            .required(&t, "surface")
            .and_then(|n| r.string(n, &t.span, "surface"));
        let vertex = string(r, "vertex");
        let mut classes = Vec::new();
        if let Some(node) = t.get("classes")
            && let Some(ct) = r.table(node, format!("`programs.{}.classes`", name.value), &t.span)
        {
            for (key, node) in ct.entries() {
                let Some(class) = class_name(r, &key) else {
                    continue;
                };
                let Some(ot) = r.table(node, format!("class `{}`", key.value), &key.span) else {
                    continue;
                };
                later_keys(r, &ot, &["vertex", "surface"]);
                let get =
                    |r: &mut Reader, k: &str| ot.get(k).and_then(|n| r.string(n, &ot.span, k));
                let over = ClassOverride {
                    vertex: get(r, "vertex"),
                    surface: get(r, "surface"),
                };
                classes.push((class, over));
            }
        }
        if let (Some(module), Some(surface)) = (module, surface) {
            out.push(ProgramDecl {
                name,
                span: t.span.clone(),
                module,
                vertex,
                surface,
                classes,
            });
        }
    }
    out
}

/// The class `name` names exactly, or E0107.
fn class_name(r: &mut Reader, name: &Spanned<String>) -> Option<Class> {
    if let Some(class) = Class::from_name(&name.value) {
        return Some(class);
    }
    let mut d = Diagnostic::new(
        "E0107",
        format!("there is no geometry class `{}`", name.value),
    )
    .at(r.span(name.span.clone()));
    d = if classes::LATER.contains(&name.value.as_str()) {
        d.note(format!(
            "`{}` is part of the catalog, but this engine doesn't draw it yet",
            name.value
        ))
    } else {
        d.help(format!("classes: {}", class_list()))
    };
    r.push(d);
    None
}

/// Every class this engine draws, for messages.
fn class_list() -> String {
    Class::ALL
        .iter()
        .map(|c| format!("`{}`", c.name()))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `"screen"`, `"output"`, an expression over them such as `"screen / 2"`,
/// or `[width, height]` of numbers or expressions.
fn read_size(r: &mut Reader, node: Node, fallback: &Range<usize>) -> Option<Spanned<Size>> {
    let span = r.range(node, fallback);
    let axis = |node: Node, axis: usize| -> Result<SizeExpr, String> {
        if let Some(n) = node.as_number() {
            return if n >= 1.0 && n.is_finite() {
                Ok(SizeExpr::Const(n))
            } else {
                Err("a size must be at least 1".to_owned())
            };
        }
        match node.as_str() {
            Some(s) => size_expr(s, axis),
            None => Err(format!("a size can't be {}", node.type_name())),
        }
    };
    let size = if let Some(items) = node.as_array() {
        if items.len() != 2 {
            Err("`size` takes `[width, height]`".to_owned())
        } else {
            axis(items[0], 0).and_then(|width| {
                Ok(Size {
                    width,
                    height: axis(items[1], 1)?,
                })
            })
        }
    } else {
        axis(node, 0).and_then(|width| {
            Ok(Size {
                width,
                height: axis(node, 1)?,
            })
        })
    };
    match size {
        Ok(size) => Some(Spanned::new(size, span)),
        Err(why) => {
            r.invalid(
                &span,
                &format!("{why}; write `\"screen\"`, `\"screen / 2\"` or `[width, height]`"),
            );
            None
        }
    }
}

/// One axis of a size expression: numbers, `screen` and `output` (that axis
/// of the render or output size), `*`, `/` and parentheses.
fn size_expr(text: &str, axis: usize) -> Result<SizeExpr, String> {
    struct Parser<'a> {
        tokens: Vec<&'a str>,
        at: usize,
        axis: usize,
    }
    impl Parser<'_> {
        fn product(&mut self) -> Result<SizeExpr, String> {
            let mut left = self.atom()?;
            while let Some(op) = self
                .tokens
                .get(self.at)
                .copied()
                .filter(|t| matches!(*t, "*" | "/"))
            {
                self.at += 1;
                let right = self.atom()?;
                left = if op == "*" {
                    SizeExpr::Mul(Box::new(left), Box::new(right))
                } else {
                    SizeExpr::Div(Box::new(left), Box::new(right))
                };
            }
            Ok(left)
        }

        fn atom(&mut self) -> Result<SizeExpr, String> {
            let token = self
                .tokens
                .get(self.at)
                .copied()
                .ok_or("the size ends early")?;
            self.at += 1;
            Ok(match token {
                "(" => {
                    let inner = self.product()?;
                    if self.tokens.get(self.at) != Some(&")") {
                        return Err("`(` without `)`".to_owned());
                    }
                    self.at += 1;
                    inner
                }
                "screen" if self.axis == 0 => SizeExpr::ScreenWidth,
                "screen" => SizeExpr::ScreenHeight,
                "output" if self.axis == 0 => SizeExpr::OutputWidth,
                "output" => SizeExpr::OutputHeight,
                number => match number.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => SizeExpr::Const(v),
                    _ => {
                        return Err(format!(
                            "`{number}` is not `screen`, `output` or a positive number"
                        ));
                    }
                },
            })
        }
    }
    let mut tokens = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let len = match rest.chars().next() {
            Some('*' | '/' | '(' | ')') => 1,
            _ => rest
                .find(|c: char| c.is_whitespace() || "*/()".contains(c))
                .unwrap_or(rest.len()),
        };
        if tokens.len() == MAX_SIZE_TOKENS {
            return Err(format!(
                "the size has more than {MAX_SIZE_TOKENS} numbers, names and operators"
            ));
        }
        tokens.push(&rest[..len]);
        rest = rest[len..].trim_start();
    }
    let mut parser = Parser {
        tokens,
        at: 0,
        axis,
    };
    let expr = parser.product()?;
    match parser.tokens.get(parser.at) {
        None => Ok(expr),
        Some(t) => Err(format!("unexpected `{t}` in the size")),
    }
}

fn read_access(
    r: &mut Reader,
    node: Node,
    fallback: &Range<usize>,
    what: &str,
) -> Option<AccessDecl> {
    let span = r.range(node, fallback);
    if node.as_str().is_some() {
        let resource = r.string(node, fallback, what)?;
        return Some(AccessDecl {
            resource,
            mip: None,
            layer: None,
            span,
        });
    }
    let t = r.table(node, format!("an entry of `{what}`"), fallback)?;
    later_keys(r, &t, &["resource", "mip", "layer"]);
    let resource = r
        .required(&t, "resource")
        .and_then(|n| r.string(n, &span, "resource"))?;
    let mut index = |key: &str, most: i64| -> Option<Option<Spanned<i64>>> {
        let Some(value) = t.get(key).and_then(|n| r.integer(n, &span, key)) else {
            return Some(None);
        };
        if !(0..most).contains(&value.value) {
            r.push(
                Diagnostic::new(
                    "E0214",
                    format!(
                        "{key} {} is out of range: a texture has at most {most}",
                        value.value
                    ),
                )
                .at(r.span(value.span.clone())),
            );
            return None;
        }
        Some(Some(value))
    };
    let (mip, layer) = (index("mip", 16)?, index("layer", i64::from(MAX_LAYERS))?);
    Some(AccessDecl {
        resource,
        mip,
        layer,
        span,
    })
}

fn read_accesses(r: &mut Reader, t: &Tbl, key: &str) -> Vec<AccessDecl> {
    let Some(node) = t.get(key) else {
        return Vec::new();
    };
    let span = r.range(node, &t.span);
    r.array(node, &t.span, key)
        .into_iter()
        .filter_map(|n| read_access(r, n, &span, key))
        .collect()
}

fn read_pass(r: &mut Reader, t: &Tbl) -> Option<PassDecl> {
    let kind = r.required(t, "kind").and_then(|n| {
        let s = r.string(n, &t.span, "kind")?;
        let kind = match s.value.as_str() {
            "geometry" => PassKindDecl::Geometry,
            "fullscreen" => PassKindDecl::Fullscreen,
            "compute" => PassKindDecl::Compute,
            "copy" => PassKindDecl::Copy,
            "present" => PassKindDecl::Present,
            later @ ("mips" | "clear") => {
                r.invalid(
                    &s.span,
                    &format!("`{later}` passes are part of the native format, but this engine doesn't run them yet"),
                );
                return None;
            }
            other => {
                r.invalid(
                    &s.span,
                    &format!("`kind` must be `geometry`, `fullscreen`, `compute`, `copy` or `present`, not `{other}`"),
                );
                return None;
            }
        };
        Some(Spanned::new(kind, s.span))
    })?;
    let keys: &[&str] = match kind.value {
        PassKindDecl::Geometry => &[
            "name", "kind", "view", "program", "draw", "reads", "color", "depth",
        ],
        PassKindDecl::Fullscreen => &["name", "kind", "module", "entry", "reads", "color"],
        PassKindDecl::Compute => &[
            "name", "kind", "module", "entry", "reads", "writes", "dispatch",
        ],
        PassKindDecl::Copy => &["name", "kind", "from", "to"],
        PassKindDecl::Present => &["kind", "source", "encoding"],
    };
    later_keys(r, t, keys);
    let name = if kind.value == PassKindDecl::Present {
        None
    } else {
        let name = r
            .required(t, "name")
            .and_then(|n| r.string(n, &t.span, "name"))?;
        if name.value.is_empty() || name.value.starts_with("pomme") || name.value == "present" {
            r.invalid(
                &name.span,
                "a pass name can't be empty, `present` or start with `pomme`",
            );
        }
        Some(name)
    };
    let shader = matches!(kind.value, PassKindDecl::Fullscreen | PassKindDecl::Compute);
    let string = |r: &mut Reader, key: &str| {
        if shader {
            r.required(t, key).and_then(|n| r.string(n, &t.span, key))
        } else {
            None
        }
    };
    let module = string(r, "module");
    let entry = string(r, "entry");
    let reads = read_accesses(r, t, "reads");
    let writes = read_accesses(r, t, "writes");
    let color = read_accesses(r, t, "color");
    // Entries, valid or not, so an invalid one isn't also reported missing.
    let declared = |key: &str| {
        t.get(key)
            .and_then(|n| n.as_array())
            .map_or(0, |items| items.len())
    };
    let label = name
        .as_ref()
        .map_or("present", |n| n.value.as_str())
        .to_owned();
    let geometry = kind.value == PassKindDecl::Geometry;
    let depth = if geometry {
        t.get("depth")
            .and_then(|n| read_access(r, n, &t.span, "depth"))
    } else {
        None
    };
    let program = if geometry {
        r.required(t, "program")
            .and_then(|n| r.string(n, &t.span, "program"))
    } else {
        None
    };
    let draw = match t.get("draw") {
        Some(n) if geometry => r.strings(n, &t.span, "draw"),
        _ => Vec::new(),
    };
    if geometry {
        if let Some(view) = t.get("view").and_then(|n| r.string(n, &t.span, "view"))
            && view.value != "camera"
        {
            r.invalid(
                &view.span,
                &format!(
                    "`view` must be `camera`; `{}` is part of the native format, but this engine draws only the camera's view yet",
                    view.value
                ),
            );
        }
        if declared("draw") == 0 {
            r.push(
                Diagnostic::new(
                    "E0103",
                    format!("geometry pass `{label}` needs classes to `draw`"),
                )
                .at(r.span(t.span.clone()))
                .help("list classes or selectors such as `\"terrain.*\"` or `\"*.cutout\"`"),
            );
        }
        if declared("draw") > MAX_SELECTORS {
            r.push(
                Diagnostic::new(
                    "E0703",
                    format!(
                        "geometry pass `{label}` has more than {MAX_SELECTORS} `draw` selectors"
                    ),
                )
                .at(r.span(t.span.clone())),
            );
        }
        if declared("color") > MAX_COLOR || declared("color") == 0 && t.get("depth").is_none() {
            r.push(
                Diagnostic::new(
                    "E0103",
                    format!(
                        "geometry pass `{label}` needs up to {MAX_COLOR} `color` targets, a `depth` target, or both"
                    ),
                )
                .at(r.span(t.span.clone())),
            );
        }
    }
    match kind.value {
        PassKindDecl::Fullscreen if declared("color") == 0 || declared("color") > MAX_COLOR => {
            r.push(
                Diagnostic::new(
                    "E0103",
                    format!("full-screen pass `{label}` needs 1 to {MAX_COLOR} `color` targets"),
                )
                .at(r.span(t.span.clone())),
            );
        }
        PassKindDecl::Compute if declared("writes") == 0 => {
            r.push(
                Diagnostic::new("E0103", format!("compute pass `{label}` needs `writes`"))
                    .at(r.span(t.span.clone())),
            );
        }
        _ => {}
    }
    if reads.len() > MAX_READS || writes.len() > MAX_WRITES {
        r.push(
            Diagnostic::new(
                "E0703",
                format!("pass `{label}` reads {} and writes {} textures; at most {MAX_READS} and {MAX_WRITES} are allowed", reads.len(), writes.len()),
            )
            .at(r.span(t.span.clone())),
        );
    }
    let dispatch = if kind.value == PassKindDecl::Compute {
        r.required(t, "dispatch")
            .and_then(|n| read_dispatch(r, n, &t.span))
    } else {
        None
    };
    let access = |r: &mut Reader, key: &str, needed: bool| {
        if !needed {
            return None;
        }
        r.required(t, key)
            .and_then(|n| read_access(r, n, &t.span, key))
    };
    let copy = kind.value == PassKindDecl::Copy;
    let from = access(r, "from", copy);
    let to = access(r, "to", copy);
    let source = access(r, "source", kind.value == PassKindDecl::Present);
    let encoding = match t.get("encoding") {
        Some(n) => r
            .choice(
                n,
                &t.span,
                "encoding",
                &[("srgb", Encoding::Srgb), ("linear", Encoding::Linear)],
            )
            .map_or(Encoding::Srgb, |e| e.value),
        None => Encoding::Srgb,
    };
    Some(PassDecl {
        span: t.span.clone(),
        name,
        kind,
        module,
        entry,
        reads,
        writes,
        color,
        dispatch,
        from,
        to,
        source,
        encoding,
        program,
        draw,
        depth,
    })
}

fn read_dispatch(r: &mut Reader, node: Node, fallback: &Range<usize>) -> Option<DispatchDecl> {
    let span = r.range(node, fallback);
    let shape = "`dispatch` must be `[x, y, z]` or `{ invocations = <texture or size> }`";
    if let Some(items) = node.as_array() {
        let counts: Vec<u32> = items
            .iter()
            .filter_map(|n| n.as_integer())
            .filter_map(|v| u32::try_from(v).ok().filter(|v| (1..=65_535).contains(v)))
            .collect();
        return match <[u32; 3]>::try_from(counts) {
            Ok(groups) => Some(DispatchDecl::Groups(groups)),
            Err(_) => {
                r.invalid(
                    &span,
                    "`dispatch = [x, y, z]` takes three workgroup counts from 1 to 65535",
                );
                None
            }
        };
    }
    let Some(t) = node.as_table().map(|like| Tbl {
        like,
        span: span.clone(),
        name: "`dispatch`".to_owned(),
    }) else {
        r.invalid(&span, shape);
        return None;
    };
    later_keys(r, &t, &["invocations"]);
    let invocations = r.required(&t, "invocations")?;
    if let Some(name) = invocations.as_str()
        && identifier(name)
        && !matches!(name, "screen" | "output")
    {
        return Some(DispatchDecl::Texture(Spanned::new(
            name.to_owned(),
            r.range(invocations, &span),
        )));
    }
    read_size(r, invocations, &span).map(|s| DispatchDecl::Invocations(s.value))
}

/// Turns the manifest into the graph, compiling each pass's shader.
struct Lowering<'a> {
    source: &'a dyn PackSource,
    text: &'a SourceText,
    manifest: &'a Manifest,
    graph: FrameGraph,
    /// The pack's resources by name: all a pack's names can reach.
    ids: BTreeMap<String, ResourceId>,
    /// The engine images and `pomme:scene`, once a pass reads them; kept
    /// apart so no name in the manifest reaches them but the `pomme:` ones
    /// `resolve` knows.
    internal: BTreeMap<String, ResourceId>,
    /// Where each graph pass is declared.
    locations: Vec<Option<Span>>,
    /// The full-screen vertex stage, compiled once.
    vertex: Option<ShaderId>,
    /// The mips and layers passes so far write, for the first write's clear.
    written: BTreeSet<(ResourceId, u32, u32)>,
    diagnostics: Vec<Diagnostic>,
}

/// How a pass's shader sees one of its accesses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Sampled,
    Storage,
}

impl Lowering<'_> {
    fn span(&self, range: &Range<usize>) -> Span {
        self.text.span(range.clone())
    }

    fn err(&mut self, code: &'static str, message: impl Into<String>, at: &Range<usize>) {
        let d = Diagnostic::new(code, message).at(self.span(at));
        self.diagnostics.push(d);
    }

    fn lower(&mut self) {
        for r in &self.manifest.resources {
            let kind = ResourceKind::Texture(TextureDesc {
                format: r.format.value,
                dimension: r.dimension,
                size: r.size.value.clone(),
                layers: r.layers,
                mips: r.mips,
            });
            let name = r.name.value.clone();
            let clear = r.clear.unwrap_or(empty(r.format.value));
            let lifetime = match r.carry {
                Carry::Nothing => Lifetime::Transient,
                Carry::History => Lifetime::History { clear },
                Carry::Persistent => Lifetime::Persistent { clear },
            };
            let id = self.declare(name.clone(), kind.clone(), lifetime);
            if r.carry == Carry::History {
                self.declare(previous(&name), kind, Lifetime::Previous(id));
            }
        }
        let passes = &self.manifest.passes;
        match passes
            .iter()
            .position(|p| p.kind.value == PassKindDecl::Present)
        {
            // The first pass after the present pass, which may be another.
            Some(i) if i + 1 != passes.len() => {
                let extra = &passes[i + 1].span;
                self.err(
                    "E0220",
                    "the present pass must be the last pass, and the only one",
                    extra,
                );
            }
            Some(_) => {}
            None => {
                let at = passes.last().map_or(0..0, |p| p.span.clone());
                let d = Diagnostic::new("E0220", "the pack has no present pass")
                    .at(self.span(&at))
                    .help("end with `[[pass]] kind = \"present\"` and `source` naming the final image");
                self.diagnostics.push(d);
            }
        }
        for pass in passes {
            self.pass(pass);
        }
    }

    /// Adds a texture of the pack under `name`.
    fn declare(&mut self, name: String, kind: ResourceKind, lifetime: Lifetime) -> ResourceId {
        let id = ResourceId(self.graph.resources.len() as u32);
        self.ids.insert(name.clone(), id);
        self.graph.resources.push(Resource {
            name,
            kind,
            lifetime,
        });
        id
    }

    /// The graph resource `access` names. `write` refuses the engine's
    /// images and the last frame's textures, which packs only read.
    fn resolve(&mut self, access: &AccessDecl, pass: &PassDecl, write: bool) -> Option<Access> {
        let name = access.resource.value.as_str();
        let resource = match name {
            SCENE | DEPTH if write => {
                self.err(
                    "E0212",
                    format!(
                        "pass `{}` writes engine image `{name}`, which packs only read",
                        pass.label()
                    ),
                    &access.resource.span,
                );
                return None;
            }
            SCENE => self.scene(&access.span),
            DEPTH => self.engine(ENGINE_DEPTH, Format::Depth32Float),
            _ => match self.ids.get(name) {
                Some(id)
                    if write
                        && matches!(self.graph.resource(*id).lifetime, Lifetime::Previous(_)) =>
                {
                    let current = name.trim_end_matches(PREVIOUS);
                    let d = Diagnostic::new(
                        "E0212",
                        format!(
                            "pass `{}` writes `{name}`, the last frame's, which packs only read",
                            pass.label()
                        ),
                    )
                    .at(self.span(&access.resource.span))
                    .help(format!(
                        "write `{current}`; the next frame reads it as `{name}`"
                    ));
                    self.diagnostics.push(d);
                    return None;
                }
                Some(id) => *id,
                None => {
                    if let Some(d) = self.no_last_frame(name, pass.label(), write) {
                        let d = d.at(self.span(&access.resource.span));
                        self.diagnostics.push(d);
                        return None;
                    }
                    let mut known: Vec<&str> = self.ids.keys().map(String::as_str).collect();
                    known.extend([SCENE, DEPTH]);
                    let d = Diagnostic::new(
                        "E0107",
                        format!(
                            "pass `{}` uses `{name}`, which the pack doesn't declare",
                            pass.label()
                        ),
                    )
                    .at(self.span(&access.resource.span))
                    .help(format!(
                        "declare it under `[resources.{name}]`, or use one of {}",
                        known
                            .iter()
                            .map(|k| format!("`{k}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                    self.diagnostics.push(d);
                    return None;
                }
            },
        };
        let mip = match &access.mip {
            Some(m) => Some(m.value as u32),
            None if write => Some(0),
            None => None,
        };
        let array =
            texture(&self.graph.resources[resource.0 as usize]).dimension == Dimension::D2Array;
        let layer = match &access.layer {
            Some(l) => Some(l.value as u32),
            None if write || mip.is_some() && !array => Some(0),
            None => None,
        };
        Some(Access {
            resource,
            mip,
            layer,
        })
    }

    /// What is wrong with a pass naming `name`, the last frame of an image
    /// that exists but not of one that keeps it. `None` for other names.
    fn no_last_frame(&self, name: &str, pass: &str, write: bool) -> Option<Diagnostic> {
        let current = name.trim_end_matches(PREVIOUS);
        if current == name {
            return None;
        }
        let engine = [SCENE, DEPTH].contains(&current);
        let declared = self
            .manifest
            .resources
            .iter()
            .find(|r| r.name.value == current);
        if !engine && declared.is_none() {
            return None;
        }
        let history = declared.is_some_and(|r| r.carry == Carry::History);
        if write {
            let d = Diagnostic::new(
                "E0212",
                format!("pass `{pass}` writes `{name}`, but a last frame is only read"),
            );
            return Some(if engine {
                d.help("write a texture of the pack")
            } else {
                d.help(format!("write `{current}`"))
            });
        }
        let (why, help) = if engine {
            (
                "the engine's images keep no last frame".to_owned(),
                format!(
                    "copy `{current}` into a texture with `history = true`, and read that one's last frame"
                ),
            )
        } else if history {
            (
                format!("`{current}` keeps only one last frame"),
                format!(
                    "read `{}`, or copy it into another texture with `history = true`",
                    previous(current)
                ),
            )
        } else {
            (
                format!("`{current}` keeps no last frame"),
                format!("set `history = true` in `[resources.{current}]`"),
            )
        };
        Some(
            Diagnostic::new("E0107", format!("pass `{pass}` reads `{name}`, but {why}")).help(help),
        )
    }

    /// Engine image `name`, added the first time.
    fn engine(&mut self, name: &str, format: Format) -> ResourceId {
        let key = format!("engine:{name}");
        if let Some(id) = self.internal.get(&key) {
            return *id;
        }
        let id = ResourceId(self.graph.resources.len() as u32);
        self.graph.resources.push(Resource {
            name: name.to_owned(),
            kind: ResourceKind::Engine {
                name: name.to_owned(),
                desc: TextureDesc::screen(format),
            },
            // It holds what the vanilla passes drew before the pack's.
            lifetime: Lifetime::External,
        });
        self.internal.insert(key, id);
        id
    }

    /// `pomme:scene`: a copy of the frame so far, made the first time a
    /// pass reads it, before the pack's passes.
    fn scene(&mut self, at: &Range<usize>) -> ResourceId {
        if let Some(id) = self.internal.get(SCENE) {
            return *id;
        }
        let frame = self.engine(ENGINE_FRAME, Format::Swapchain);
        let id = ResourceId(self.graph.resources.len() as u32);
        self.graph.resources.push(Resource {
            name: SCENE.to_owned(),
            kind: ResourceKind::Texture(TextureDesc::screen(Format::Rgba8Unorm)),
            lifetime: Lifetime::Transient,
        });
        self.internal.insert(SCENE.to_owned(), id);
        self.graph.passes.insert(
            0,
            Pass {
                kind: PassKind::Copy {
                    from: Access::base(frame),
                    to: Access::base(id),
                },
                ..Pass::engine(SCENE)
            },
        );
        self.locations.insert(0, Some(self.span(at)));
        id
    }

    fn pass(&mut self, decl: &PassDecl) {
        let label = decl.label().to_owned();
        let reads: Vec<Option<Access>> = decl
            .reads
            .iter()
            .map(|a| self.resolve(a, decl, false))
            .collect();
        let writes: Vec<Option<Access>> = decl
            .writes
            .iter()
            .map(|a| self.resolve(a, decl, true))
            .collect();
        let color: Vec<Option<Access>> = decl
            .color
            .iter()
            .map(|a| self.resolve(a, decl, true))
            .collect();
        let pass = match decl.kind.value {
            PassKindDecl::Copy => {
                let (Some(from), Some(to)) = (&decl.from, &decl.to) else {
                    return;
                };
                let from = self.resolve(from, decl, false).map(|a| Access {
                    mip: a.mip.or(Some(0)),
                    layer: a.layer.or(Some(0)),
                    ..a
                });
                let (Some(from), Some(to)) = (from, self.resolve(to, decl, true)) else {
                    return;
                };
                // A native pack's copies are blits, which scale and filter;
                // the exact copies of depth and 32-bit float textures the
                // graph also allows are Iris packs'.
                let format =
                    |a: &Access| texture(&self.graph.resources[a.resource.0 as usize]).format;
                let refused = if let Some(depth) =
                    [from, to].into_iter().find(|a| format(a).is_depth())
                {
                    let name = &self.graph.resources[depth.resource.0 as usize].name;
                    Some(format!(
                        "pass `{label}` copies depth texture `{name}`; copies are of color"
                    ))
                } else if format(&from).unfilterable() {
                    let name = &self.graph.resources[from.resource.0 as usize].name;
                    Some(format!(
                        "pass `{label}` copies `{name}` ({}), which not every device can filter; copies filter linearly",
                        format(&from).name()
                    ))
                } else {
                    None
                };
                if let Some(message) = refused {
                    self.err("E0212", message, &decl.span);
                    return;
                }
                self.first_write(to);
                Pass {
                    kind: PassKind::Copy { from, to },
                    ..Pass::engine(&label)
                }
            }
            PassKindDecl::Present => {
                let Some(source) = decl
                    .source
                    .as_ref()
                    .and_then(|s| self.resolve(s, decl, false))
                else {
                    return;
                };
                let source = Access {
                    mip: source.mip.or(Some(0)),
                    layer: source.layer.or(Some(0)),
                    ..source
                };
                if texture(&self.graph.resources[source.resource.0 as usize])
                    .format
                    .is_depth()
                {
                    let at = decl
                        .source
                        .as_ref()
                        .map_or(decl.span.clone(), |s| s.span.clone());
                    self.err(
                        "E0212",
                        "the present pass's `source` must be a color texture",
                        &at,
                    );
                    return;
                }
                let frame = self.engine(ENGINE_FRAME, Format::Swapchain);
                let Some(fragment) = self.present_shader(decl, source) else {
                    return;
                };
                let vertex = self.vertex_shader();
                Pass {
                    kind: PassKind::Fullscreen { vertex, fragment },
                    reads: vec![source],
                    color: vec![ColorTarget {
                        target: Access::base(frame),
                        load: Some(Load::Clear(ClearValue::Color([0.0, 0.0, 0.0, 1.0]))),
                        blends: false,
                    }],
                    ..Pass::engine("present")
                }
            }
            PassKindDecl::Fullscreen | PassKindDecl::Compute => {
                let complete = |v: &[Option<Access>]| v.iter().copied().collect::<Option<Vec<_>>>();
                let (Some(reads), Some(writes), Some(color)) =
                    (complete(&reads), complete(&writes), complete(&color))
                else {
                    return;
                };
                let own = EngineBinding::images(self.manifest.voxels.is_some());
                if !self.images_fit(decl, own, || "the voxel window".to_owned()) {
                    return;
                }
                let bindings = self.bindings(decl, &reads, &writes);
                let Some((module, bindings)) = bindings else {
                    return;
                };
                let compute = decl.kind.value == PassKindDecl::Compute;
                let targets: Vec<(String, Format)> = color
                    .iter()
                    .map(|a| {
                        let r = &self.graph.resources[a.resource.0 as usize];
                        (r.name.clone(), texture(r).format)
                    })
                    .collect();
                let stage = if compute {
                    Stage::Compute
                } else {
                    Stage::Fragment
                };
                let Some(shader) = self.entry(decl, module, &bindings, stage, &targets) else {
                    return;
                };
                let kind = if compute {
                    let Some(dispatch) = self.dispatch(decl) else {
                        return;
                    };
                    PassKind::Compute { shader, dispatch }
                } else {
                    PassKind::Fullscreen {
                        vertex: self.vertex_shader(),
                        fragment: shader,
                    }
                };
                for w in &writes {
                    self.first_write(*w);
                }
                Pass {
                    kind,
                    reads,
                    writes,
                    color: color
                        .into_iter()
                        .map(|target| ColorTarget {
                            target,
                            load: self.load(target, false, false),
                            blends: false,
                        })
                        .collect(),
                    ..Pass::engine(&label)
                }
            }
            PassKindDecl::Geometry => {
                let complete = |v: &[Option<Access>]| v.iter().copied().collect::<Option<Vec<_>>>();
                let (Some(reads), Some(color)) = (complete(&reads), complete(&color)) else {
                    return;
                };
                let depth = match &decl.depth {
                    Some(d) => match self.depth_target(d, decl) {
                        Some(depth) => Some(depth),
                        None => return,
                    },
                    None => None,
                };
                let Some((module, bindings)) = self.bindings(decl, &reads, &[]) else {
                    return;
                };
                let targets: Vec<(String, Format)> = color
                    .iter()
                    .map(|a| {
                        let r = &self.graph.resources[a.resource.0 as usize];
                        (r.name.clone(), texture(r).format)
                    })
                    .collect();
                let Some(draws) = self.geometry(decl, module, &bindings, &targets) else {
                    return;
                };
                let blends = draws.iter().any(|d| {
                    !matches!(
                        d.class.layer(),
                        classes::Layer::Opaque | classes::Layer::Cutout
                    )
                });
                Pass {
                    kind: PassKind::Geometry { draws },
                    reads,
                    color: color
                        .into_iter()
                        .map(|target| ColorTarget {
                            target,
                            load: self.load(target, true, false),
                            blends,
                        })
                        .collect(),
                    depth,
                    ..Pass::engine(&label)
                }
            }
        };
        self.graph.passes.push(Pass {
            name: label,
            ..pass
        });
        self.locations.push(Some(self.span(&decl.span)));
    }

    /// Marks a write of `access`'s mip and layer, saying whether it is the
    /// first this frame.
    fn first_write(&mut self, access: Access) -> bool {
        self.written.insert((
            access.resource,
            access.mip.unwrap_or(0),
            access.layer.unwrap_or(0),
        ))
    }

    /// What attachment `target` holds when its pass begins: the first write
    /// clears it to the resource's `clear`, or for a geometry pass, which
    /// may not cover it, to [`empty`]. The compiler decides for a persistent
    /// texture, which goes on from the last frame, for a later write, and
    /// for a depth texture in a color slot or the other way round, which it
    /// refuses.
    fn load(&mut self, target: Access, geometry: bool, depth_slot: bool) -> Option<Load> {
        if !self.first_write(target) {
            return None;
        }
        let declared = self
            .manifest
            .resources
            .iter()
            .find(|r| self.ids.get(&r.name.value) == Some(&target.resource));
        // A persistent texture goes on from what the last frame left.
        if declared.is_some_and(|r| r.carry == Carry::Persistent) {
            return None;
        }
        let declared = declared.and_then(|r| r.clear);
        let format = texture(&self.graph.resources[target.resource.0 as usize]).format;
        if format.is_depth() != depth_slot {
            return None;
        }
        match declared {
            Some(clear) => Some(Load::Clear(clear)),
            None if geometry => Some(Load::Clear(empty(format))),
            None => None,
        }
    }

    /// A geometry pass's `depth`: a depth texture of the pack, which its
    /// classes test and write, or `pomme:depth`, which they only test.
    fn depth_target(&mut self, d: &AccessDecl, decl: &PassDecl) -> Option<DepthTarget> {
        let part = [(&d.mip, "mip"), (&d.layer, "layer")]
            .into_iter()
            .find_map(|(part, what)| Some((part.as_ref().filter(|p| p.value != 0)?, what)));
        match (d.resource.value.as_str(), part) {
            (DEPTH, Some((part, what))) => {
                self.err(
                    "E0214",
                    format!(
                        "`{DEPTH}` has one {what}; pass `{}` tests {what} 0",
                        decl.label()
                    ),
                    &part.span,
                );
                None
            }
            (DEPTH, None) => Some(DepthTarget {
                target: Access::base(self.engine(ENGINE_DEPTH, Format::Depth32Float)),
                test: true,
                write: false,
                load: Some(Load::Keep),
            }),
            _ => {
                let target = self.resolve(d, decl, true)?;
                Some(DepthTarget {
                    target,
                    test: true,
                    write: true,
                    load: self.load(target, true, true),
                })
            }
        }
    }

    /// The classes `decl` draws, in the order its selectors name them.
    fn classes(&mut self, decl: &PassDecl) -> Option<Vec<Class>> {
        let mut out = Vec::new();
        let mut ok = true;
        for selector in &decl.draw {
            let matched: Vec<Class> = Class::ALL
                .into_iter()
                .filter(|c| c.matches(&selector.value))
                .collect();
            if matched.is_empty() {
                let mut d = Diagnostic::new(
                    "E0107",
                    format!(
                        "pass `{}` draws `{}`, which names no geometry class",
                        decl.label(),
                        selector.value
                    ),
                )
                .at(self.span(&selector.span));
                d = if classes::later(&selector.value) {
                    d.note(format!(
                        "`{}` is part of the catalog, but this engine doesn't draw it yet",
                        selector.value
                    ))
                } else {
                    d.help(format!(
                        "a selector is a class, `<source>.*`, `*.<layer>` or `*`; classes: {}",
                        class_list()
                    ))
                };
                self.diagnostics.push(d);
                ok = false;
            }
            for class in matched {
                if !out.contains(&class) {
                    out.push(class);
                }
            }
        }
        for &class in &out {
            for (stage, name) in [(Stage::Vertex, "vertex"), (Stage::Fragment, "fragment")] {
                let whose = || format!("the {name} stage of class `{}`", class.name());
                if !self.images_fit(decl, class.engine_images(stage), whose) {
                    return None;
                }
            }
        }
        let drawn: usize = self
            .graph
            .passes
            .iter()
            .map(|p| match &p.kind {
                PassKind::Geometry { draws } => draws.len(),
                _ => 0,
            })
            .sum();
        if drawn + out.len() > MAX_DRAWS {
            self.diagnostics.push(
                Diagnostic::new(
                    "E0703",
                    format!(
                        "pass `{}` takes the pack's geometry passes past {MAX_DRAWS} class draws in all",
                        decl.label()
                    ),
                )
                .at(self.span(&decl.span)),
            );
            return None;
        }
        ok.then_some(out)
    }

    /// Whether a stage of pass `decl` can sample the pass's reads and `own`
    /// images of the engine's, which `whose` samples; E0703 if not.
    fn images_fit(&mut self, decl: &PassDecl, own: usize, whose: impl Fn() -> String) -> bool {
        let reads = decl.reads.len();
        let fit = reads + own <= MAX_READS;
        if !fit {
            let message = format!(
                "pass `{}` reads {reads} textures, and {} samples {own} of its own; a stage samples at most {MAX_READS}",
                decl.label(),
                whose()
            );
            self.err("E0703", message, &decl.span);
        }
        fit
    }

    /// The stages of each class geometry pass `decl` draws: the engine's
    /// decoder of the class's source around the program's `vertex` and
    /// `surface` functions, checked (E0407, E0408) and compiled.
    fn geometry(
        &mut self,
        decl: &PassDecl,
        pass_module: String,
        pass_bindings: &[Binding],
        targets: &[(String, Format)],
    ) -> Option<Vec<GeometryDraw>> {
        let name = decl.program.as_ref()?;
        let Some(program) = self
            .manifest
            .programs
            .iter()
            .find(|p| p.name.value == name.value)
        else {
            let known: Vec<String> = self
                .manifest
                .programs
                .iter()
                .map(|p| format!("`{}`", p.name.value))
                .collect();
            let d = Diagnostic::new(
                "E0107",
                format!(
                    "pass `{}` draws with program `{}`, which the pack doesn't declare",
                    decl.label(),
                    name.value
                ),
            )
            .at(self.span(&name.span));
            self.diagnostics.push(if known.is_empty() {
                d.help(format!("declare it under `[programs.{}]`", name.value))
            } else {
                d.help(format!("programs: {}", known.join(", ")))
            });
            return None;
        };
        let classes = self.classes(decl)?;
        let mut draws = Vec::new();
        for class in classes {
            match self.class_stages(decl, program, class, &pass_module, pass_bindings, targets) {
                Ok(draw) => draws.push(draw),
                Err(d) => {
                    // The program's own errors would repeat for every class.
                    self.diagnostics.push(d);
                    return None;
                }
            }
        }
        Some(draws)
    }

    /// `class` drawn with `program` in pass `decl`.
    fn class_stages(
        &mut self,
        decl: &PassDecl,
        program: &ProgramDecl,
        class: Class,
        pass_module: &str,
        pass_bindings: &[Binding],
        targets: &[(String, Format)],
    ) -> Result<GeometryDraw, Diagnostic> {
        let at = Some(self.span(&program.span));
        let module_at = Some(self.span(&program.module.span));
        let mut generated = BTreeMap::from([
            ("pack::pass".to_owned(), pass_module.to_owned()),
            ("pomme::source".to_owned(), catalog::source_module(class)),
        ]);
        if let Some(geometry) = catalog::geometry_module(class) {
            generated.insert("pomme::geometry".to_owned(), geometry);
        }
        let resources = self.resource_names();
        let library = Library {
            source: self.source,
            generated: &generated,
            pass: decl.label(),
            resources: &resources,
            geometry: true,
            voxels: self.manifest.voxels.is_some(),
        };
        let mut composer = Composer::new(&library, at.clone());
        composer.root(&program.module.value, module_at)?;
        let mut item = |module: &str, item: &str| composer.require(module, item);
        let vertex_type = item("pomme::geometry", "Vertex")?;
        let surface_type = item("pomme::geometry", "Surface")?;
        let [to_varyings, to_surface] = catalog::stage_functions(class.source());
        let [input, varyings_type, decode, varyings, surface_of] =
            ["Input", "Varyings", "decode", to_varyings, to_surface]
                .map(|name| item("pomme::source", name));
        let (input, varyings_type, decode, varyings, surface_of) =
            (input?, varyings_type?, decode?, varyings?, surface_of?);
        let composed = composer.finish();
        let context = Context {
            pass: decl.label(),
            resources: &resources,
        };
        // The program's functions are checked on the parsed module, so a
        // wrong signature isn't reported as a type error in the stages
        // around them; the stages are validated once, with the program.
        let parsed = shader::parse(&composed, &context)?;
        let m = &parsed;
        let (vertex, surface) = program.functions(class);
        let vertex_hook_span = vertex.map_or_else(|| program.span.clone(), |v| v.span.clone());
        let function = |name: &Spanned<String>, what: &str| {
            let found = m
                .functions
                .iter()
                .find(|(_, f)| f.name.as_deref() == Some(name.value.as_str()))
                .map(|(_, f)| f);
            found.ok_or_else(|| {
                let why = if m.entry_points.iter().any(|e| e.name == name.value) {
                    "is an entry point; a program's functions have no stage attribute"
                } else {
                    "does not exist"
                };
                Diagnostic::new(
                    "E0407",
                    format!(
                        "`{}` in `{}` {why}; program `{}` needs it as its {what} function",
                        name.value, program.module.value, program.name.value
                    ),
                )
                .at(self.span(&name.span))
            })
        };
        let named =
            |ty: naga::Handle<naga::Type>, name: &str| m.types[ty].name.as_deref() == Some(name);
        let surface_fn = function(surface, "surface")?;
        let takes_surface =
            surface_fn.arguments.len() == 1 && named(surface_fn.arguments[0].ty, &surface_type);
        if !takes_surface {
            return Err(Diagnostic::new(
                "E0407",
                format!(
                    "`{}` must take one `Surface`: `fn {}(s: Surface) -> Out`",
                    surface.value, surface.value
                ),
            )
            .at(self.span(&surface.span)));
        }
        let output = match &surface_fn.result {
            None => None,
            Some(result) => match &m.types[result.ty].inner {
                naga::TypeInner::Struct { members, .. } => {
                    if members.iter().any(|mb| mb.binding.is_none()) {
                        return Err(Diagnostic::new(
                            "E0407",
                            format!(
                                "every field of the struct `{}` returns needs `@location(n)`, one per color target",
                                surface.value
                            ),
                        )
                        .at(self.span(&surface.span)));
                    }
                    Some(m.types[result.ty].name.clone().unwrap_or_default())
                }
                naga::TypeInner::Scalar(_) | naga::TypeInner::Vector { .. } => Some(format!(
                    "@location(0) {}",
                    crate::shader_diagnostic::type_name(m, result.ty)
                )),
                _ => {
                    return Err(Diagnostic::new(
                        "E0408",
                        format!(
                            "`{}` returns `{}`; a surface function returns a vector, or a struct of them, per color target",
                            surface.value,
                            crate::shader_diagnostic::type_name(m, result.ty)
                        ),
                    )
                    .at(self.span(&surface.span)));
                }
            },
        };
        let hook = match vertex {
            Some(name) => {
                let f = function(name, "vertex")?;
                let fits = f.result.is_none()
                    && f.arguments.len() == 1
                    && matches!(
                        m.types[f.arguments[0].ty].inner,
                        naga::TypeInner::Pointer { base, space: naga::AddressSpace::Function }
                            if named(base, &vertex_type)
                    );
                if !fits {
                    return Err(Diagnostic::new(
                        "E0407",
                        format!(
                            "`{}` must take a pointer to a `Vertex` and return nothing: `fn {}(v: ptr<function, Vertex>)`",
                            name.value, name.value
                        ),
                    )
                    .at(self.span(&name.span)));
                }
                format!("    {}(&pomme_v);\n", name.value)
            }
            None => String::new(),
        };
        let (result, body) = match output {
            None => (
                String::new(),
                format!(
                    "    {}({surface_of}(pomme_input, pomme_front_facing));\n",
                    surface.value
                ),
            ),
            Some(output) => (
                format!(" -> {output}"),
                format!(
                    "    return {}({surface_of}(pomme_input, pomme_front_facing));\n",
                    surface.value
                ),
            ),
        };
        let code = format!(
            "\n@vertex fn pomme_vertex(pomme_input: {input}) -> {varyings_type} {{\n    var pomme_v = {decode}(pomme_input);\n{hook}    return {varyings}(pomme_v, pomme_input);\n}}\n\n@fragment fn pomme_fragment(pomme_input: {varyings_type}, @builtin(front_facing) pomme_front_facing: bool){result} {{\n{body}}}\n"
        );
        let composed = composed.extend(&code, at.clone());
        let validated = shader::validate(&composed, &context)?;
        let m = &validated.module;
        let index = |stage| {
            let name = if stage == Stage::Vertex {
                "pomme_vertex"
            } else {
                "pomme_fragment"
            };
            shader::entry_index(m, name, stage)
                .ok_or_else(|| Diagnostic::new("E0407", format!("no `{name}`")).at(at.clone()))
        };
        let (vertex_index, fragment_index) = (index(Stage::Vertex)?, index(Stage::Fragment)?);
        let problems = shader::check_outputs(
            m,
            m.entry_points[fragment_index].function.result.as_ref(),
            targets,
        );
        if !problems.is_empty() {
            let mut d = Diagnostic::new(
                "E0408",
                format!(
                    "the outputs of `{}` do not match the color targets of pass `{}`",
                    surface.value,
                    decl.label()
                ),
            )
            .at(self.span(&surface.span));
            for p in problems {
                d = d.note(p);
            }
            return Err(d);
        }
        let mut bindings = pass_bindings.to_vec();
        bindings.extend(draw_bindings(class.source()));
        let label = format!("{}:{}", decl.label(), class.name());
        let vertex = shader::emit(
            &composed,
            &validated,
            vertex_index,
            &bindings,
            format!("{label}:vertex"),
            at.clone(),
        )?;
        let fragment = shader::emit(
            &composed,
            &validated,
            fragment_index,
            &bindings,
            format!("{label}:surface"),
            at,
        )?;
        // The source's records and the draw's immediates are bound to the
        // vertex stage, the draw's texture, sampler and sprites to the
        // fragment stage.
        let unseen = |module: &ShaderModule, wrong: &[DrawBinding]| {
            module.bindings.iter().find_map(|b| match &b.source {
                BindingSource::Draw(d) if wrong.contains(d) => Some(match d {
                    DrawBinding::Records | DrawBinding::Distant(_) => "the source's records",
                    DrawBinding::Texture => "`draw_texture`",
                    DrawBinding::Sampler => "`draw_sampler`",
                    DrawBinding::Sprites => "the atlas's sprites",
                }),
                _ => None,
            })
        };
        let wrong_stage = match (
            unseen(
                &vertex,
                &[
                    DrawBinding::Texture,
                    DrawBinding::Sampler,
                    DrawBinding::Sprites,
                ],
            ),
            unseen(&fragment, &[DrawBinding::Records]),
        ) {
            (Some(name), _) => Some((name, "vertex", vertex_hook_span)),
            (None, Some(name)) => Some((name, "fragment", surface.span.clone())),
            (None, None) if fragment.push_constants > 0 => {
                Some(("the draw's immediates", "fragment", surface.span.clone()))
            }
            (None, None) => None,
        };
        if let Some((name, stage, span)) = wrong_stage {
            return Err(Diagnostic::new(
                "E0409",
                format!(
                    "class `{}` of program `{}` uses {name} in its {stage} stage, which can't see it",
                    class.name(),
                    program.name.value
                ),
            )
            .at(self.span(&span)));
        }
        Ok(GeometryDraw {
            class,
            vertex: self.add_shader(vertex),
            fragment: self.add_shader(fragment),
        })
    }

    fn dispatch(&mut self, decl: &PassDecl) -> Option<Dispatch> {
        Some(match decl.dispatch.clone()? {
            DispatchDecl::Groups(groups) => Dispatch::Groups(groups),
            DispatchDecl::Invocations(size) => Dispatch::Invocations(size),
            DispatchDecl::Texture(name) => match self.ids.get(&name.value) {
                Some(id) => Dispatch::Invocations(
                    texture(&self.graph.resources[id.0 as usize]).size.clone(),
                ),
                None => {
                    self.err(
                        "E0107",
                        format!(
                            "`invocations` names `{}`, which the pack doesn't declare",
                            name.value
                        ),
                        &name.span,
                    );
                    return None;
                }
            },
        })
    }

    /// `pack::pass` of `decl`: an item per read, then per write, numbered
    /// in that order in group 1, and the bindings they are.
    fn bindings(
        &mut self,
        decl: &PassDecl,
        reads: &[Access],
        writes: &[Access],
    ) -> Option<(String, Vec<Binding>)> {
        let mut text = String::new();
        let mut bindings = Vec::new();
        let mut seen = BTreeSet::new();
        let accesses = reads
            .iter()
            .zip(&decl.reads)
            .map(|(a, d)| (a, d, Mode::Sampled))
            .chain(
                writes
                    .iter()
                    .zip(&decl.writes)
                    .map(|(a, d)| (a, d, Mode::Storage)),
            );
        let mut ok = true;
        for (index, (access, d, mode)) in accesses.enumerate() {
            let r = &self.graph.resources[access.resource.0 as usize];
            let item = item(&d.resource.value);
            if !seen.insert(item.clone()) {
                self.err(
                    "E0108",
                    format!("pass `{}` declares `{item}` more than once", decl.label()),
                    &d.span,
                );
                ok = false;
                continue;
            }
            let desc = texture(r);
            let format = desc.format;
            let array = desc.dimension == Dimension::D2Array && access.layer.is_none();
            let ty = match (mode, format) {
                (Mode::Sampled, Format::Depth32Float) if array => {
                    "texture_depth_2d_array".to_owned()
                }
                (Mode::Sampled, Format::Depth32Float) => "texture_depth_2d".to_owned(),
                (Mode::Sampled, _) => "texture_2d<f32>".to_owned(),
                (Mode::Storage, f) if f.storage() => {
                    format!("texture_storage_2d<{}, write>", f.name())
                }
                (Mode::Storage, f) => {
                    self.err(
                        "E0212",
                        format!(
                            "pass `{}` writes `{item}` ({}) from a compute shader, which needs `rgba8unorm`, `rgba16float`, `r32float`, `rg32float` or `rgba32float`",
                            decl.label(),
                            f.name()
                        ),
                        &d.span,
                    );
                    ok = false;
                    continue;
                }
            };
            let _ = writeln!(text, "@group(1) @binding({index}) var {item}: {ty};");
            bindings.push(Binding {
                group: 1,
                binding: index as u32,
                source: match mode {
                    Mode::Sampled => BindingSource::Sampled(*access),
                    Mode::Storage => BindingSource::Storage(*access),
                },
            });
        }
        ok.then_some((text, bindings))
    }

    /// Every name a pack shader could take from `pack::pass`, with the
    /// name the manifest gives it, for E0402.
    fn resource_names(&self) -> BTreeMap<String, String> {
        [("scene", SCENE), ("depth", DEPTH)]
            .into_iter()
            .map(|(item, name)| (item.to_owned(), name.to_owned()))
            .chain(self.manifest.resources.iter().flat_map(|r| {
                let name = r.name.value.clone();
                let last = (r.carry == Carry::History).then(|| previous(&name));
                [Some(name), last]
                    .into_iter()
                    .flatten()
                    .map(|n| (item(&n), n))
            }))
            .collect()
    }

    /// The full-screen or compute entry point of `decl`, checked against
    /// the pass (E0407, E0408) and compiled.
    fn entry(
        &mut self,
        decl: &PassDecl,
        pass_module: String,
        bindings: &[Binding],
        stage: Stage,
        targets: &[(String, Format)],
    ) -> Option<ShaderId> {
        let (module, entry) = (decl.module.as_ref()?, decl.entry.as_ref()?);
        let at = Some(self.span(&decl.span));
        let generated = BTreeMap::from([("pack::pass".to_owned(), pass_module)]);
        let resources = self.resource_names();
        let library = Library {
            source: self.source,
            generated: &generated,
            pass: decl.label(),
            resources: &resources,
            geometry: false,
            voxels: self.manifest.voxels.is_some(),
        };
        let mut composer = Composer::new(&library, at.clone());
        let module_at = Some(self.span(&module.span));
        let entry_at = Some(self.span(&entry.span));
        let result = composer
            .root(&module.value, module_at)
            .map(|()| composer.finish())
            .and_then(|composed| {
                let context = Context {
                    pass: decl.label(),
                    resources: &resources,
                };
                let validated = shader::validate(&composed, &context)?;
                Ok((composed, validated))
            });
        let (composed, validated) = match result {
            Ok(done) => done,
            Err(d) => {
                self.diagnostics.push(d);
                return None;
            }
        };
        let m = &validated.module;
        let attribute = match stage {
            Stage::Compute => "@compute",
            _ => "@fragment",
        };
        let Some(index) = shader::entry_index(m, &entry.value, stage) else {
            let what = if m.entry_points.iter().any(|e| e.name == entry.value) {
                "is an entry point of another stage"
            } else if m
                .functions
                .iter()
                .any(|(_, f)| f.name.as_deref() == Some(entry.value.as_str()))
            {
                "is a function without an entry point attribute"
            } else {
                "does not exist"
            };
            self.diagnostics.push(
                Diagnostic::new(
                    "E0407",
                    format!(
                        "`{}` in `{}` {what}; pass `{}` needs a {attribute} function",
                        entry.value,
                        module.value,
                        decl.label()
                    ),
                )
                .at(entry_at),
            );
            return None;
        };
        let point = &m.entry_points[index];
        if stage == Stage::Fragment {
            if let Some(problem) = fullscreen_inputs(m, point) {
                self.diagnostics.push(
                    Diagnostic::new("E0407", format!("`{}` {problem}", entry.value)).at(entry_at),
                );
                return None;
            }
            let problems = shader::check_outputs(m, point.function.result.as_ref(), targets);
            if !problems.is_empty() {
                let at = point
                    .function
                    .expressions
                    .iter()
                    .rev()
                    .filter_map(|(h, _)| point.function.expressions.get_span(h).to_range())
                    .find_map(|r| composed.span(r))
                    .or(entry_at);
                let mut d = Diagnostic::new(
                    "E0408",
                    format!(
                        "the outputs of `{}` do not match the color targets of pass `{}`",
                        entry.value,
                        decl.label()
                    ),
                )
                .at(at);
                for p in problems {
                    d = d.note(p);
                }
                self.diagnostics.push(d);
                return None;
            }
        }
        let label = format!("{}:{}", decl.label(), entry.value);
        match shader::emit(&composed, &validated, index, bindings, label, at) {
            Ok(module) => Some(self.add_shader(module)),
            Err(d) => {
                self.diagnostics.push(d);
                None
            }
        }
    }

    fn add_shader(&mut self, module: ShaderModule) -> ShaderId {
        self.graph.shaders.push(module);
        ShaderId(self.graph.shaders.len() as u32 - 1)
    }

    /// The engine's full-screen vertex stage.
    fn vertex_shader(&mut self) -> ShaderId {
        if let Some(id) = self.vertex {
            return id;
        }
        let module = engine_shader(
            catalog::fullscreen_vertex_source(),
            "fullscreen",
            Stage::Vertex,
            &[],
            "fullscreen vertex".to_owned(),
        );
        let id = self.add_shader(module);
        self.vertex = Some(id);
        id
    }

    /// The present pass's fragment stage: `source` sampled over the frame,
    /// encoded to sRGB if it is linear.
    fn present_shader(&mut self, decl: &PassDecl, source: Access) -> Option<ShaderId> {
        let encode = match decl.encoding {
            Encoding::Srgb => "color.rgb",
            Encoding::Linear => "linear_to_srgb(color.rgb)",
        };
        // 32-bit float textures aren't filterable on every device.
        let format = texture(&self.graph.resources[source.resource.0 as usize]).format;
        let sampler = match format {
            Format::R32Float | Format::Rg32Float | Format::Rgba32Float => "nearest_clamp",
            _ => "linear_clamp",
        };
        let text = format!(
            "#import pomme::fullscreen::Input\n\
             #import pomme::color::linear_to_srgb\n\
             #import pomme::samplers::{sampler}\n\
             @group(1) @binding(0) var source: texture_2d<f32>;\n\
             @fragment fn present(input: Input) -> @location(0) vec4f {{\n\
             \x20   let color = textureSampleLevel(source, {sampler}, input.uv, 0.0);\n\
             \x20   return vec4f({encode}, 1.0);\n\
             }}\n"
        );
        let bindings = [Binding {
            group: 1,
            binding: 0,
            source: BindingSource::Sampled(source),
        }];
        let module = engine_shader(
            &text,
            "present",
            Stage::Fragment,
            &bindings,
            "present".to_owned(),
        );
        Some(self.add_shader(module))
    }
}

/// Compiles WGSL the engine wrote, over the catalog. It is always valid,
/// which `tests/native.rs` checks by building packs that use it.
fn engine_shader(
    text: &str,
    entry: &str,
    stage: Stage,
    bindings: &[Binding],
    label: String,
) -> ShaderModule {
    let source = crate::source::MemorySource::new(BTreeMap::new()).expect("no files");
    let generated = BTreeMap::new();
    let resources = BTreeMap::new();
    let library = Library {
        source: &source,
        generated: &generated,
        pass: &label,
        resources: &resources,
        geometry: false,
        voxels: false,
    };
    let mut composer = Composer::new(&library, None);
    let compiled = composer
        .root_generated("pomme::engine", text.to_owned())
        .and_then(|()| {
            let composed = composer.finish();
            let context = Context {
                pass: &label,
                resources: &resources,
            };
            let validated = shader::validate(&composed, &context)?;
            let index = shader::entry_index(&validated.module, entry, stage)
                .ok_or_else(|| Diagnostic::new("E0407", format!("no `{entry}`")))?;
            shader::emit(&composed, &validated, index, bindings, label.clone(), None)
        });
    compiled.unwrap_or_else(|d| panic!("engine shader `{label}` doesn't compile: {d}"))
}

/// What the engine binds in groups 2 and 3 for geometry from `source`.
fn draw_bindings(source: Source) -> Vec<Binding> {
    let binding = |group, binding, source| Binding {
        group,
        binding,
        source: BindingSource::Draw(source),
    };
    let mut out = vec![
        binding(3, 0, DrawBinding::Texture),
        binding(3, 1, DrawBinding::Sampler),
    ];
    if source == Source::Terrain {
        out.push(binding(2, 0, DrawBinding::Records));
        out.push(binding(3, 2, DrawBinding::Sprites));
    }
    if source == Source::Distant {
        out.extend((0..DrawBinding::DISTANT).map(|i| binding(2, i, DrawBinding::Distant(i))));
    }
    out
}

/// Why a full-screen fragment entry point takes inputs the engine's vertex
/// stage doesn't give, if it does.
fn fullscreen_inputs(m: &naga::Module, point: &naga::EntryPoint) -> Option<&'static str> {
    let mut inputs = Vec::new();
    for a in &point.function.arguments {
        match (&a.binding, &m.types[a.ty].inner) {
            (Some(b), _) => inputs.push((b.clone(), a.ty)),
            (None, naga::TypeInner::Struct { members, .. }) => inputs.extend(
                members
                    .iter()
                    .filter_map(|mb| Some((mb.binding.clone()?, mb.ty))),
            ),
            _ => {}
        }
    }
    let fits = |(binding, ty): &(naga::Binding, naga::Handle<naga::Type>)| match binding {
        naga::Binding::Location { location: 0, .. } => matches!(
            m.types[*ty].inner,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Bi,
                scalar: naga::Scalar::F32
            }
        ),
        naga::Binding::Location { .. } => false,
        naga::Binding::BuiltIn(_) => true,
    };
    (!inputs.iter().all(fits)).then_some(
        "takes inputs that the full-screen vertex stage does not provide; take `pomme::fullscreen::Input`",
    )
}

/// What follows a history resource's name to name its last frame.
const PREVIOUS: &str = ".previous";

/// The name of the last frame of history resource `name`.
fn previous(name: &str) -> String {
    format!("{name}{PREVIOUS}")
}

/// The `pack::pass` item of the resource an access calls `name`: `scene`
/// for `pomme:scene`, `lit_previous` for `lit.previous`.
fn item(name: &str) -> String {
    name.trim_start_matches("pomme:").replace('.', "_")
}

/// What a texture without a `clear` holds where nothing was drawn: zero, or
/// the far plane.
fn empty(format: Format) -> ClearValue {
    if format.is_depth() {
        ClearValue::Depth(1.0)
    } else {
        ClearValue::Color([0.0; 4])
    }
}

fn texture(r: &Resource) -> &TextureDesc {
    graph::texture(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse_per_axis() {
        let half = size_expr("screen / 2", 0).expect("it parses");
        assert_eq!(half.eval([1920, 1080], [1920, 1080]), 960.0);
        let tall = size_expr("(output * 3) / 4", 1).expect("it parses");
        assert_eq!(tall.eval([1, 1], [100, 200]), 150.0);
        assert!(size_expr("screen +", 0).is_err());
        assert!(size_expr("screen screen", 0).is_err());
        assert!(size_expr("-1", 0).is_err());
    }

    /// Deep parentheses and long flat products are refused before they
    /// build a tree deep enough to overflow the stack.
    #[test]
    fn size_length_is_capped() {
        let deep = format!("{}screen{}", "(".repeat(10_000), ")".repeat(10_000));
        let long = vec!["1"; 100_000].join(" * ");
        for size in [deep, long] {
            let error = size_expr(&size, 0).expect_err("too long");
            assert!(error.contains("more than 64"), "{error}");
        }
        let nested = format!("{}screen{}", "(".repeat(8), ")".repeat(8));
        assert!(size_expr(&nested, 0).is_ok());
        assert!(size_expr(&vec!["1"; 32].join(" * "), 0).is_ok());
    }

    #[test]
    fn identifiers_are_wgsl_names() {
        assert!(identifier("bloom_1"));
        assert!(!identifier("1bloom"));
        assert!(!identifier("fn"));
        assert!(!identifier("__x"));
        assert!(!identifier("a-b"));
    }
}
