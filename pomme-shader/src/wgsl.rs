//! WGSL modules and imports: composes a pack module, the modules
//! it imports and generated code into one WGSL source, and maps positions in
//! that source back to pack files.
//!
//! Each imported module's module-scope names are prefixed with
//! `pomme<index>_`, so names never leak between modules; the root module
//! keeps its names. Renaming is scope-aware: struct members, member
//! accesses, attribute names and local declarations are left alone.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

use crate::catalog;
use crate::diagnostic::{Diagnostic, SourceText, Span};
use crate::source::{PackSource, ReadError};

const MAX_MODULES: usize = 512;
const MAX_DEPTH: usize = 32;

const NO_VOXELS: &str =
    "add `[engine]` with `voxels = [256, 256, 256]`, its size in blocks, to the manifest";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Ident,
    Number,
    Punct,
    Directive,
}

#[derive(Clone, Copy, Debug)]
struct Tok {
    kind: Kind,
    start: usize,
    end: usize,
}

fn lex(text: &str) -> Vec<Tok> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut line_start = true;
    while i < bytes.len() {
        let c = bytes[i];
        let start = i;
        if c == b'\n' {
            line_start = true;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i..].starts_with(b"/*") {
            let mut depth = 0;
            while i < bytes.len() {
                if bytes[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if c == b'#' && line_start {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            if text[start..i].contains('{') && !text[start..i].contains('}') {
                while i < bytes.len() && bytes[i] != b'}' {
                    i += 1;
                }
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            out.push(Tok {
                kind: Kind::Directive,
                start,
                end: i,
            });
            continue;
        }
        line_start = false;
        let kind = if c.is_ascii_digit()
            || (c == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let hex = bytes[i..].starts_with(b"0x") || bytes[i..].starts_with(b"0X");
            i += 1;
            while i < bytes.len() {
                let d = bytes[i];
                let exponent = matches!(bytes[i - 1], b'e' | b'E') && !hex
                    || matches!(bytes[i - 1], b'p' | b'P') && hex;
                if d.is_ascii_alphanumeric() || d == b'.' || (exponent && matches!(d, b'+' | b'-'))
                {
                    i += 1;
                } else {
                    break;
                }
            }
            Kind::Number
        } else if c.is_ascii_alphabetic() || c == b'_' || c >= 0x80 {
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] >= 0x80)
            {
                i += 1;
            }
            Kind::Ident
        } else {
            i += 1;
            Kind::Punct
        };
        out.push(Tok {
            kind,
            start,
            end: i,
        });
    }
    out
}

/// One `#import` directive.
#[derive(Clone, Debug)]
struct Import {
    module: String,
    /// (item, alias, byte range of the item in the file).
    items: Vec<(String, String, Range<usize>)>,
    range: Range<usize>,
}

fn parse_import(text: &str, range: Range<usize>) -> Result<Import, String> {
    let directive = &text[range.clone()];
    let body = directive
        .strip_prefix("#import")
        .filter(|rest| rest.starts_with(char::is_whitespace))
        .ok_or_else(|| "expected `#import <module>::<item>`".to_owned())?;
    let offset = range.start + directive.len() - body.len();
    let body_trimmed = body.trim_end().trim_end_matches(';');
    // The item as a whole word after the module path.
    let items_start = body.find("::{").or_else(|| body.rfind("::")).unwrap_or(0);
    let item_range = |item: &str| -> Range<usize> {
        let word = |at: &usize| {
            let before = body[..*at].chars().next_back();
            let after = body[at + item.len()..].chars().next();
            let ident = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
            !ident(before) && !ident(after)
        };
        let at = body[items_start..]
            .match_indices(item)
            .map(|(i, _)| items_start + i)
            .find(word)
            .unwrap_or(items_start);
        offset + at..offset + at + item.len()
    };
    let (module, list) = if let Some((module, rest)) = body_trimmed.split_once("::{") {
        let list = rest
            .trim_end()
            .strip_suffix('}')
            .ok_or_else(|| "`{` without `}`".to_owned())?;
        (
            module.trim(),
            list.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>(),
        )
    } else {
        let (path, alias) = match body_trimmed.trim().split_once(" as ") {
            Some((p, a)) => (p.trim(), Some(a.trim())),
            None => (body_trimmed.trim(), None),
        };
        let (module, item) = path
            .rsplit_once("::")
            .ok_or_else(|| "expected `<module>::<item>`".to_owned())?;
        let entry = match alias {
            Some(alias) => vec![format!("{item} as {alias}")],
            None => vec![item.to_owned()],
        };
        return finish_import(
            module.trim(),
            entry.iter().map(String::as_str).collect(),
            item_range,
            range,
        );
    };
    finish_import(module, list, item_range, range)
}

fn finish_import(
    module: &str,
    list: Vec<&str>,
    item_range: impl Fn(&str) -> Range<usize>,
    range: Range<usize>,
) -> Result<Import, String> {
    let ident = |s: &str| {
        s.chars()
            .next()
            .is_some_and(|c| c.is_alphabetic() || c == '_')
            && s.chars().all(|c| c.is_alphanumeric() || c == '_')
    };
    if !module.split("::").all(ident) {
        return Err(format!("`{module}` is not a module path"));
    }
    let mut items = Vec::new();
    for entry in list {
        let (item, alias) = match entry.split_once(" as ") {
            Some((i, a)) => (i.trim(), a.trim()),
            None => (entry, entry),
        };
        if item == "*" {
            return Err("wildcard imports are not allowed; name each item".to_owned());
        }
        if !ident(item) || !ident(alias) {
            return Err(format!("`{entry}` is not an item name"));
        }
        items.push((item.to_owned(), alias.to_owned(), item_range(item)));
    }
    if items.is_empty() {
        return Err("the import names no item".to_owned());
    }
    Ok(Import {
        module: module.to_owned(),
        items,
        range,
    })
}

/// Where a module's text comes from.
#[derive(Clone, Debug)]
enum Text {
    /// A pack file.
    File(Arc<SourceText>),
    /// Catalog or generated code.
    Generated(String),
}

impl Text {
    fn text(&self) -> &str {
        match self {
            Self::File(f) => &f.text,
            Self::Generated(s) => s,
        }
    }
}

/// The inputs of one composition: the pack and the generated `pack::*`
/// modules.
pub struct Library<'a> {
    pub source: &'a dyn PackSource,
    /// `pack::pass`.
    pub generated: &'a BTreeMap<String, String>,
    /// The pass being compiled, for E0402.
    pub pass: &'a str,
    /// Every resource the manifest declares, for E0402.
    /// `pack::pass` item names with the name the manifest gives each.
    pub resources: &'a BTreeMap<String, String>,
    /// Whether the shader is a geometry pass's, which changes the catalog
    /// modules it may import ([`catalog::available`]).
    pub geometry: bool,
    /// Whether the pack asks for the voxel window
    /// ([`catalog::needs_voxels`]).
    pub voxels: bool,
}

#[derive(Clone, Debug)]
struct Module {
    text: Text,
    /// Where it was first imported; for generated modules, where diagnostics
    /// point instead.
    origin: Option<Span>,
    exports: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    out: usize,
    module: usize,
    src: usize,
    len: usize,
    exact: bool,
}

/// One composed WGSL source and its map back to pack files.
#[derive(Clone, Debug)]
pub struct Composed {
    pub text: String,
    modules: Vec<Module>,
    segments: Vec<Segment>,
}

impl Composed {
    /// The pack location of bytes `range` of the composed text; generated
    /// code maps to the place that imported or caused it.
    pub fn span(&self, range: Range<usize>) -> Option<Span> {
        let index = self
            .segments
            .partition_point(|s| s.out <= range.start)
            .checked_sub(1)?;
        let segment = self.segments[index];
        let module = &self.modules[segment.module];
        match &module.text {
            Text::File(file) => {
                let start = if segment.exact {
                    segment.src + (range.start - segment.out).min(segment.len)
                } else {
                    segment.src
                };
                let end = if segment.exact {
                    (start + range.len().max(1)).min(segment.src + segment.len.max(1))
                } else {
                    segment.src + segment.len
                };
                Some(file.span(start..end))
            }
            Text::Generated(_) => module.origin.clone(),
        }
    }

    /// A copy with generated `code` appended, which may name items that
    /// [`Composer::require`] returned and the root module's names.
    /// Diagnostics in it point at `origin`.
    pub fn extend(&self, code: &str, origin: Option<Span>) -> Composed {
        let mut out = self.clone();
        out.segments.push(Segment {
            out: out.text.len(),
            module: out.modules.len(),
            src: 0,
            len: code.len(),
            exact: true,
        });
        out.modules.push(Module {
            text: Text::Generated(code.to_owned()),
            origin,
            exports: BTreeMap::new(),
        });
        out.text.push_str(code);
        out
    }

    /// `text` with module prefixes removed from names.
    pub fn unmangle(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(at) = rest.find("pomme") {
            out.push_str(&rest[..at]);
            let after = &rest[at + 5..];
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && after[digits..].starts_with('_') {
                rest = &after[digits + 1..];
            } else {
                out.push_str("pomme");
                rest = after;
            }
        }
        out.push_str(rest);
        out
    }

    /// The pack files the composition read, by path.
    pub fn files(&self) -> impl Iterator<Item = (&str, &str)> {
        self.modules.iter().filter_map(|m| match &m.text {
            Text::File(f) => Some((f.file.as_str(), f.text.as_str())),
            Text::Generated(_) => None,
        })
    }
}

/// Builds one composition: the root module, then modules generated code
/// requires, then appended generated code.
pub struct Composer<'a> {
    lib: &'a Library<'a>,
    modules: Vec<Module>,
    loaded: BTreeMap<String, usize>,
    stack: Vec<(String, Option<Span>)>,
    out: String,
    header: BTreeSet<String>,
    segments: Vec<Segment>,
    origin: Option<Span>,
}

/// The module name of pack file `path`: `src/a/b.wgsl` is `pack::a::b`.
pub fn module_name(path: &str) -> Option<String> {
    let inner = path.strip_prefix("src/")?.strip_suffix(".wgsl")?;
    Some(format!("pack::{}", inner.replace('/', "::")))
}

impl<'a> Composer<'a> {
    /// `origin` is where diagnostics about generated code point.
    pub fn new(lib: &'a Library<'a>, origin: Option<Span>) -> Self {
        Self {
            lib,
            modules: Vec::new(),
            loaded: BTreeMap::new(),
            stack: Vec::new(),
            out: String::new(),
            header: BTreeSet::new(),
            segments: Vec::new(),
            origin,
        }
    }

    /// Loads pack file `path` as the root module, whose names stay as written.
    pub fn root(&mut self, path: &str, at: Option<Span>) -> Result<(), Diagnostic> {
        let text = self
            .lib
            .source
            .read_text(path)
            .map_err(|e| e.diagnostic(path, at.clone()))?;
        let name = module_name(path).unwrap_or_else(|| path.to_owned());
        self.load(
            name,
            Text::File(Arc::new(SourceText::new(path, text))),
            at,
            true,
        )
        .map(|_| ())
    }

    /// Loads engine-generated `text` as the root module `name`; diagnostics
    /// in it point at the composer's origin.
    pub fn root_generated(&mut self, name: &str, text: String) -> Result<(), Diagnostic> {
        self.load(name.to_owned(), Text::Generated(text), None, true)
            .map(|_| ())
    }

    /// The composed name of `item` of `module`, loading the module if needed.
    pub fn require(&mut self, module: &str, item: &str) -> Result<String, Diagnostic> {
        let index = self.import(module, None)?;
        self.modules[index]
            .exports
            .get(item)
            .cloned()
            .ok_or_else(|| {
                Diagnostic::new("E0303", format!("`{module}` has no item `{item}`"))
                    .at(self.origin.clone())
            })
    }

    /// Finish the composition and its pack source map.
    pub fn finish(self) -> Composed {
        let mut header: String = self.header.into_iter().map(|h| h + "\n").collect();
        let shift = header.len();
        header.push_str(&self.out);
        Composed {
            text: header,
            modules: self.modules,
            segments: self
                .segments
                .into_iter()
                .map(|s| Segment {
                    out: s.out + shift,
                    ..s
                })
                .collect(),
        }
    }

    /// Resolves an import of `module` from `at`.
    fn import(&mut self, module: &str, at: Option<Span>) -> Result<usize, Diagnostic> {
        if let Some(position) = self.stack.iter().position(|(n, _)| n == module) {
            let mut diagnostic = Diagnostic::new(
                "E0311",
                format!("`{module}` imports itself through other modules"),
            )
            .at(at);
            for (name, span) in &self.stack[position + 1..] {
                diagnostic = diagnostic.note_at(format!("imported by `{name}`"), span.clone());
            }
            return Err(diagnostic);
        }
        if let Some(index) = self.loaded.get(module) {
            return Ok(*index);
        }
        // Where the module isn't available, that is what's wrong.
        if catalog::needs_voxels(module)
            && !self.lib.voxels
            && catalog::available(module, self.lib.geometry)
        {
            return Err(Diagnostic::new(
                "E0303",
                format!("`{module}` needs the voxel window, which the pack doesn't ask for"),
            )
            .at(at)
            .help(NO_VOXELS));
        }
        let text =
            if let Some(generated) = self.lib.generated.get(module) {
                Text::Generated(generated.clone())
            } else if let Some(catalog) = catalog::module(module) {
                if !catalog::available(module, self.lib.geometry) {
                    let (kind, other) = if self.lib.geometry {
                        ("geometry", "full-screen and compute")
                    } else {
                        ("full-screen and compute", "geometry")
                    };
                    return Err(Diagnostic::new(
                        "E0303",
                        format!("`{module}` is for {other} passes, not {kind} passes"),
                    )
                    .at(at));
                }
                Text::Generated(catalog.to_owned())
            } else if let Some(path) = module
                .strip_prefix("pack::")
                .map(|p| format!("src/{}.wgsl", p.replace("::", "/")))
            {
                match self.lib.source.read_text(&path) {
                    Ok(text) => Text::File(Arc::new(SourceText::new(path, text))),
                    Err(ReadError::Missing) => {
                        return Err(Diagnostic::new(
                            "E0303",
                            format!("there is no module `{module}`: the pack has no file `{path}`"),
                        )
                        .at(at));
                    }
                    Err(e) => return Err(e.diagnostic(&path, at)),
                }
            } else {
                return Err(Diagnostic::new("E0303", format!("there is no module `{module}`"))
                .at(at)
                .help("catalog modules are `pomme::*`; pack modules are `pack::*`, from `src/`"));
            };
        self.load(module.to_owned(), text, at, false)
    }

    fn load(
        &mut self,
        name: String,
        text: Text,
        at: Option<Span>,
        root: bool,
    ) -> Result<usize, Diagnostic> {
        if self.modules.len() >= MAX_MODULES || self.stack.len() >= MAX_DEPTH {
            return Err(Diagnostic::new(
                "E0703",
                format!("the shader sources exceed {MAX_MODULES} modules or an import depth of {MAX_DEPTH}"),
            )
            .at(at));
        }
        self.stack.push((name.clone(), at.clone()));
        let result = self.compose_module(name.clone(), text, at, root);
        self.stack.pop();
        let index = result?;
        self.loaded.insert(name, index);
        Ok(index)
    }

    fn file_span(text: &Text, range: Range<usize>, fallback: &Option<Span>) -> Option<Span> {
        match text {
            Text::File(f) => Some(f.span(range)),
            Text::Generated(_) => fallback.clone(),
        }
    }

    fn compose_module(
        &mut self,
        _name: String,
        text: Text,
        at: Option<Span>,
        root: bool,
    ) -> Result<usize, Diagnostic> {
        let source = text.text().to_owned();
        let tokens = lex(&source);
        let pack_file = matches!(text, Text::File(_));
        let origin = if pack_file {
            at.clone()
        } else {
            at.clone().or_else(|| self.origin.clone())
        };

        let mut imports: BTreeMap<String, String> = BTreeMap::new();
        for tok in tokens.iter().filter(|t| t.kind == Kind::Directive) {
            let directive = &source[tok.start..tok.end];
            let span = Self::file_span(&text, tok.start..tok.end, &origin);
            if !directive.starts_with("#import") {
                let word: String = directive
                    .chars()
                    .take_while(|c| !c.is_whitespace())
                    .collect();
                return Err(Diagnostic::new(
                    "E0310",
                    format!("`{word}` is not supported; the only directive is `#import`"),
                )
                .at(span)
                .help("WGSL `const` declarations and `if` statements cover what `#define` would"));
            }
            let import = parse_import(&source, tok.start..tok.end).map_err(|why| {
                Diagnostic::new("E0303", format!("malformed `#import`: {why}")).at(span.clone())
            })?;
            // Engine-generated `pomme::*` modules, as a geometry class's
            // source, are for the engine's own code.
            if pack_file
                && import.module.starts_with("pomme::")
                && self.lib.generated.contains_key(&import.module)
                && catalog::module(&import.module).is_none()
            {
                return Err(Diagnostic::new(
                    "E0303",
                    format!("there is no module `{}`", import.module),
                )
                .at(span)
                .help("catalog modules are `pomme::*`; pack modules are `pack::*`, from `src/`"));
            }
            let index = self.import(&import.module, span.clone())?;
            for (item, alias, range) in &import.items {
                let Some(target) = self.modules[index].exports.get(item) else {
                    let at = Self::file_span(&text, range.clone(), &origin);
                    return Err(self.missing_item(&import.module, item, index, at));
                };
                if imports.insert(alias.clone(), target.clone()).is_some() {
                    return Err(
                        Diagnostic::new("E0303", format!("`{alias}` is imported twice"))
                            .at(Self::file_span(&text, range.clone(), &origin)),
                    );
                }
            }
            let _ = &import.range;
        }

        let index = self.modules.len();
        let globals = declarations(&source, &tokens);
        let mut exports = BTreeMap::new();
        for (global, range) in &globals {
            // The engine's composed and generated names start with `pomme`.
            if pack_file && global.starts_with("pomme") {
                return Err(Diagnostic::new(
                    "E0405",
                    format!("`{global}`: names starting with `pomme` are the engine's"),
                )
                .at(Self::file_span(&text, range.clone(), &origin)));
            }
            if imports.contains_key(global) {
                return Err(Diagnostic::new(
                    "E0303",
                    format!("`{global}` is both imported and declared"),
                )
                .at(Self::file_span(&text, range.clone(), &origin)));
            }
            let composed = if root {
                global.clone()
            } else {
                format!("pomme{index}_{global}")
            };
            exports.insert(global.clone(), composed);
        }
        if pack_file
            && let Some(pair) = tokens.windows(2).find(|w| {
                &source[w[0].start..w[0].end] == "@"
                    && matches!(&source[w[1].start..w[1].end], "group" | "binding")
            })
        {
            return Err(Diagnostic::new(
                "E0405",
                "pack shaders must not declare `@group` or `@binding`",
            )
            .at(Self::file_span(&text, pair[0].start..pair[1].end, &origin))
            .help("import engine inputs from `pomme::*` and pass resources from `pack::pass`"));
        }
        // Push constants are the engine's: `pomme::pass` declares them.
        if pack_file
            && let Some(pair) = tokens.windows(3).find(|w| {
                &source[w[0].start..w[0].end] == "var"
                    && &source[w[1].start..w[1].end] == "<"
                    && matches!(&source[w[2].start..w[2].end], "immediate" | "push_constant")
            })
        {
            return Err(
                Diagnostic::new("E0405", "pack shaders must not declare `var<immediate>`")
                    .at(Self::file_span(&text, pair[0].start..pair[2].end, &origin))
                    .help("import the pass's values from `pomme::pass`"),
            );
        }
        let mut names = exports.clone();
        names.extend(imports);
        self.modules.push(Module {
            text,
            origin,
            exports,
        });
        self.emit(index, &source, &tokens, &names);
        Ok(index)
    }

    fn missing_item(&self, module: &str, item: &str, index: usize, at: Option<Span>) -> Diagnostic {
        if module == "pack::pass" {
            let pass = self.lib.pass;
            return if let Some(declared) = self.lib.resources.get(item) {
                Diagnostic::new("E0402", format!("pass `{pass}` does not declare `{item}`"))
                    .at(at)
                    .help(format!(
                        "add `\"{declared}\"` to `reads` (or `writes`) of pass `{pass}`"
                    ))
            } else {
                Diagnostic::new("E0303", format!("`pack::pass` of pass `{pass}` has no `{item}`, and the pack declares no resource `{item}`"))
                    .at(at)
            };
        }
        let mut available: Vec<&str> = self.modules[index]
            .exports
            .keys()
            .map(String::as_str)
            .collect();
        available.truncate(12);
        Diagnostic::new("E0303", format!("`{module}` has no item `{item}`"))
            .at(at)
            .help(format!(
                "`{module}` declares {}",
                available
                    .iter()
                    .map(|a| format!("`{a}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
    }

    /// Writes the module's text with names replaced through `names`, and
    /// hoists `enable`, `requires` and `diagnostic` directives.
    fn emit(
        &mut self,
        module: usize,
        source: &str,
        tokens: &[Tok],
        names: &BTreeMap<String, String>,
    ) {
        let renames = renames(source, tokens, names);
        let hoisted = global_directives(source, tokens);
        let mut cursor = 0;
        let copy = |this: &mut Self, from: usize, to: usize| {
            if to > from {
                this.segments.push(Segment {
                    out: this.out.len(),
                    module,
                    src: from,
                    len: to - from,
                    exact: true,
                });
                this.out.push_str(&source[from..to]);
            }
        };
        let mut cuts: Vec<(Range<usize>, Option<String>)> = tokens
            .iter()
            .filter(|t| t.kind == Kind::Directive)
            .map(|t| (t.start..t.end, None))
            .chain(hoisted.iter().map(|r| (r.clone(), None)))
            .chain(renames.into_iter().map(|(r, n)| (r, Some(n))))
            .collect();
        cuts.sort_by_key(|(r, _)| r.start);
        for range in &hoisted {
            self.header.insert(source[range.clone()].to_owned());
        }
        for (range, replacement) in cuts {
            if range.start < cursor {
                continue;
            }
            copy(self, cursor, range.start);
            if let Some(name) = replacement {
                self.segments.push(Segment {
                    out: self.out.len(),
                    module,
                    src: range.start,
                    len: range.len(),
                    exact: false,
                });
                self.out.push_str(&name);
            }
            cursor = range.end;
        }
        copy(self, cursor, source.len());
        self.out.push('\n');
    }
}

/// Module-scope declarations: (name, range of the name).
fn declarations(source: &str, tokens: &[Tok]) -> Vec<(String, Range<usize>)> {
    let text = |t: &Tok| &source[t.start..t.end];
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut parens = 0i32;
    let mut i = 0;
    while i < tokens.len() {
        let t = &tokens[i];
        match text(t) {
            "{" => depth += 1,
            "}" => depth -= 1,
            "(" => parens += 1,
            ")" => parens -= 1,
            "fn" | "struct" | "const" | "override" | "alias" | "var"
                if depth == 0 && parens == 0 && t.kind == Kind::Ident =>
            {
                let mut j = i + 1;
                if tokens.get(j).is_some_and(|n| text(n) == "<") {
                    let mut angle = 0;
                    while j < tokens.len() {
                        match text(&tokens[j]) {
                            "<" => angle += 1,
                            ">" => angle -= 1,
                            _ => {}
                        }
                        j += 1;
                        if angle == 0 {
                            break;
                        }
                    }
                }
                if let Some(name) = tokens.get(j).filter(|n| n.kind == Kind::Ident) {
                    out.push((text(name).to_owned(), name.start..name.end));
                }
                i = j;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// `enable ...;`, `requires ...;` and `diagnostic(...);` at module scope.
fn global_directives(source: &str, tokens: &[Tok]) -> Vec<Range<usize>> {
    let text = |t: &Tok| &source[t.start..t.end];
    let mut out = Vec::new();
    let mut depth = 0;
    let mut i = 0;
    while i < tokens.len() {
        let t = &tokens[i];
        match text(t) {
            "{" => depth += 1,
            "}" => depth -= 1,
            "enable" | "requires" | "diagnostic"
                if depth == 0
                    && t.kind == Kind::Ident
                    && (i == 0 || text(&tokens[i - 1]) != "@") =>
            {
                let end = tokens[i..]
                    .iter()
                    .position(|t| text(t) == ";")
                    .map_or(tokens.len() - 1, |p| i + p);
                out.push(t.start..tokens[end].end);
                i = end;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Brace {
    Struct,
    Block,
}

/// The identifier tokens to replace, with their replacements.
fn renames(
    source: &str,
    tokens: &[Tok],
    names: &BTreeMap<String, String>,
) -> Vec<(Range<usize>, String)> {
    let text = |t: &Tok| &source[t.start..t.end];
    let tokens: Vec<Tok> = tokens
        .iter()
        .copied()
        .filter(|t| t.kind != Kind::Directive)
        .collect();
    let mut out = Vec::new();
    let mut braces: Vec<Brace> = Vec::new();
    let mut scopes: Vec<BTreeSet<&str>> = Vec::new();
    // Names declared before the block they belong to opens: function
    // parameters and `for` header variables.
    let mut pending: BTreeSet<&str> = BTreeSet::new();
    let mut next_brace = Brace::Block;
    let mut skip_until: Option<i32> = None;
    let mut parens = 0i32;
    let mut params = false;
    let mut for_header: Option<i32> = None;
    let mut expect_for = false;
    let mut declaring = false;
    let mut template = 0i32;
    for (i, t) in tokens.iter().enumerate() {
        let word = text(t);
        let prev = i.checked_sub(1).map(|p| text(&tokens[p]));
        let next = tokens.get(i + 1).map(text);
        match word {
            "(" => {
                if expect_for {
                    for_header = Some(parens);
                    expect_for = false;
                }
                parens += 1;
                if skip_until.is_none()
                    && prev.is_some_and(|p| matches!(p, "builtin" | "interpolate" | "diagnostic"))
                {
                    skip_until = Some(parens - 1);
                }
                continue;
            }
            ")" => {
                parens -= 1;
                if skip_until == Some(parens) {
                    skip_until = None;
                }
                if for_header == Some(parens) {
                    for_header = None;
                }
                if parens == 0 {
                    params = false;
                }
                continue;
            }
            "{" => {
                braces.push(next_brace);
                if next_brace == Brace::Block {
                    scopes.push(std::mem::take(&mut pending));
                }
                next_brace = Brace::Block;
                continue;
            }
            "}" => {
                if braces.pop() == Some(Brace::Block) {
                    scopes.pop();
                }
                continue;
            }
            "<" if declaring => template += 1,
            ">" if declaring && template > 0 => template -= 1,
            _ => {}
        }
        if t.kind != Kind::Ident || skip_until.is_some() || matches!(prev, Some(".") | Some("@")) {
            continue;
        }
        let in_struct = braces.last() == Some(&Brace::Struct);
        if in_struct && next == Some(":") {
            continue;
        }
        if braces.is_empty() {
            match word {
                "struct" => next_brace = Brace::Struct,
                "fn" => {
                    params = true;
                    pending.clear();
                }
                _ if params && parens == 1 && next == Some(":") => {
                    pending.insert(word);
                    continue;
                }
                _ => {}
            }
        } else if !in_struct {
            if word == "for" {
                expect_for = true;
                continue;
            }
            if declaring && template == 0 {
                declaring = false;
                if for_header.is_some() {
                    pending.insert(word);
                } else if let Some(scope) = scopes.last_mut() {
                    scope.insert(word);
                }
                continue;
            }
            if matches!(word, "let" | "const" | "var") {
                declaring = true;
                template = 0;
                continue;
            }
        }
        let local = scopes.iter().any(|s| s.contains(word))
            || (for_header.is_some() && pending.contains(word));
        if local {
            continue;
        }
        if let Some(replacement) = names.get(word)
            && replacement != word
        {
            out.push((t.start..t.end, replacement.clone()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rename(source: &str, pairs: &[(&str, &str)]) -> String {
        let tokens = lex(source);
        let names = pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        let mut out = source.to_owned();
        for (range, name) in renames(source, &tokens, &names).into_iter().rev() {
            out.replace_range(range, &name);
        }
        out
    }

    #[test]
    fn renaming_respects_scopes_members_and_attributes() {
        let source = "struct color { color: vec3f, @location(0) albedo: f32 }\n\
                      fn albedo(color: color) -> f32 { let x = color.color; for (var albedo = 0; albedo < 1; albedo++) {} return albedo(x); }\n\
                      @fragment fn main(@builtin(position) position: vec4f) -> @location(0) vec4f { var<function> color = 1.0; return vec4f(color); }";
        let renamed = rename(
            source,
            &[
                ("color", "m_color"),
                ("albedo", "m_albedo"),
                ("position", "m_position"),
            ],
        );
        assert_eq!(
            renamed,
            "struct m_color { color: vec3f, @location(0) albedo: f32 }\n\
             fn m_albedo(color: m_color) -> f32 { let x = color.color; for (var albedo = 0; albedo < 1; albedo++) {} return m_albedo(x); }\n\
             @fragment fn main(@builtin(position) position: vec4f) -> @location(0) vec4f { var<function> color = 1.0; return vec4f(color); }"
        );
    }
}
