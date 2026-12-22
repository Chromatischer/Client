//! Why a graph or a pack is rejected: a stable code, a sentence naming the
//! passes, resources and files involved, where in the pack, and how to fix
//! it.
//!
//! Codes are grouped by area and leave room for the codes later front ends
//! add, so they aren't contiguous:
//!
//! | Code | Meaning |
//! |---|---|
//! | E0100 | the manifest is not valid TOML |
//! | E0101 | the manifest's `format` or `catalog` is not supported |
//! | E0102 | an unknown key |
//! | E0103 | a required key is missing |
//! | E0104 | a path differs from a pack file only by case |
//! | E0105 | a name is not a usable WGSL identifier |
//! | E0106 | an invalid value, or a feature this engine doesn't have yet |
//! | E0107 | a name the pack or graph lacks |
//! | E0108 | a duplicate name |
//! | E0109 | a file is missing or unreadable |
//! | E0112 | a path leaves the pack |
//! | E0207 | a resource is read before any pass writes it this frame |
//! | E0211 | a pass reads and writes the same subresource |
//! | E0212 | a resource is used in a way its kind or format does not allow |
//! | E0214 | a mip or layer is out of range |
//! | E0215 | the attachments of one pass differ in size at some frame size |
//! | E0217 | a pass samples the depth it tests |
//! | E0220 | the present pass is missing or not last |
//! | E0301 | WGSL doesn't parse |
//! | E0302 | WGSL doesn't validate |
//! | E0303 | an `#import` can't be resolved |
//! | E0310 | a preprocessor directive other than `#import` |
//! | E0311 | modules import each other in a cycle |
//! | E0402 | a shader uses a resource its pass doesn't declare |
//! | E0405 | a pack shader declares `@group`, `@binding` or `var<immediate>` |
//! | E0407 | an entry point is missing or has the wrong signature |
//! | E0408 | a full-screen shader's outputs don't match its targets |
//! | E0703 | a pack exceeds a loading limit |
//! | E1000 | an Iris pack has no `shaders/` folder or can't be read |
//! | E1101 | an Iris program's `#include` can't be found |
//! | E1102 | an Iris program's includes nest too deep or grow too large |
//! | E1201 | an Iris program's GLSL doesn't parse |
//! | E1203 | an Iris program uses GLSL Pomme can't translate |
//! | E1302 | an Iris program draws into a buffer Pomme doesn't have |
//! | E1303 | an Iris program has more samplers than the device binds |
//! | W1310 | an Iris program samples a texture its pass draws into |
//! | W1503 | an Iris feature the renderer doesn't draw yet is ignored |
//! | W1504 | an Iris pack's image can't be read, or leaves the pack |
//! | E1601 | naga rejects an Iris program's translated GLSL |
//! | E1602 | an Iris program's translated GLSL doesn't validate |
//! | E1603 | an Iris program's SPIR-V can't be written |
//!
//! E01xx are the manifest, E02xx the graph, E03xx WGSL modules, E04xx shaders
//! against their passes and E07xx limits. `docs/shaders/NATIVE.md` explains
//! each for pack authors. E1xxx are Iris packs (`crate::iris::lower`): E10xx
//! loading, E11xx includes, E12xx GLSL, E13xx targets and samplers, E15xx
//! features and E16xx naga. `W` codes are warnings, which don't reject a pack.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::ops::Range;

/// A range in a pack file; lines and columns count from 1, columns in
/// characters.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub file: String,
    pub line: u32,
    pub column: u32,
    pub end_line: u32,
    pub end_column: u32,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}", self.file, self.line, self.column)
    }
}

/// A pack file's text, for turning byte ranges into [`Span`]s.
#[derive(Clone, Debug)]
pub struct SourceText {
    pub file: String,
    pub text: String,
    line_starts: Vec<usize>,
}

impl SourceText {
    pub fn new(file: impl Into<String>, text: impl Into<String>) -> Self {
        let text = text.into();
        let line_starts = std::iter::once(0)
            .chain(text.match_indices('\n').map(|(i, _)| i + 1))
            .collect();
        Self {
            file: file.into(),
            text,
            line_starts,
        }
    }

    /// The line and column of byte `offset`.
    pub fn position(&self, offset: usize) -> (u32, u32) {
        let offset = offset.min(self.text.len());
        let line = self.line_starts.partition_point(|&s| s <= offset) - 1;
        let start = self.line_starts[line];
        let column = self
            .text
            .get(start..offset)
            .map_or(0, |prefix| prefix.chars().count());
        (line as u32 + 1, column as u32 + 1)
    }

    /// The span of a byte range; an empty range covers one character.
    pub fn span(&self, range: Range<usize>) -> Span {
        let (line, column) = self.position(range.start);
        let (end_line, end_column) = if range.end > range.start {
            self.position(range.end)
        } else {
            (line, column + 1)
        };
        Span {
            file: self.file.clone(),
            line,
            column,
            end_line,
            end_column,
        }
    }
}

/// Context for a finding, optionally at another place in the pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Note {
    pub message: String,
    pub span: Option<Span>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub message: String,
    /// Where in the pack; `None` for graphs no pack describes.
    pub span: Option<Box<Span>>,
    pub notes: Vec<Note>,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            span: None,
            notes: Vec::new(),
            help: None,
        }
    }

    /// Places the finding in the pack.
    pub fn at(mut self, span: impl Into<Option<Span>>) -> Self {
        self.span = span.into().map(Box::new);
        self
    }

    pub fn note(self, note: impl Into<String>) -> Self {
        self.note_at(note, None)
    }

    /// A note about another place in the pack.
    pub fn note_at(mut self, note: impl Into<String>, span: impl Into<Option<Span>>) -> Self {
        self.notes.push(Note {
            message: note.into(),
            span: span.into(),
        });
        self
    }

    pub fn help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    /// Whether the finding is a warning, a `W` code, which doesn't reject
    /// the pack.
    pub fn is_warning(&self) -> bool {
        self.code.starts_with('W')
    }

    /// The rustc-style form, quoting the pack lines `files` holds by path.
    pub fn render(&self, files: &BTreeMap<String, String>) -> String {
        let level = if self.is_warning() {
            "warning"
        } else {
            "error"
        };
        let mut out = format!("{level}[{}]: {}\n", self.code, self.message);
        if let Some(span) = &self.span {
            excerpt(&mut out, span, files);
        }
        for note in &self.notes {
            let _ = writeln!(out, "note: {}", note.message);
            if let Some(span) = &note.span {
                let _ = writeln!(out, "  --> {span}");
            }
        }
        if let Some(help) = &self.help {
            let _ = writeln!(out, "help: {}", help.replace('\n', "\n      "));
        }
        out
    }
}

/// `code: message`, where in the pack, then the notes and help on lines of
/// their own.
impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)?;
        if let Some(span) = &self.span {
            write!(f, "\n  --> {span}")?;
        }
        for note in &self.notes {
            write!(f, "\n  note: {}", note.message)?;
            if let Some(span) = &note.span {
                write!(f, " ({span})")?;
            }
        }
        if let Some(help) = &self.help {
            write!(f, "\n  help: {help}")?;
        }
        Ok(())
    }
}

/// `--> file:line:column` and the quoted line with carets under the span.
fn excerpt(out: &mut String, span: &Span, files: &BTreeMap<String, String>) {
    let gutter = span.line.to_string().len();
    let pad = " ".repeat(gutter);
    let _ = writeln!(out, "{pad}--> {span}");
    let Some(line) = files
        .get(&span.file)
        .and_then(|text| text.lines().nth((span.line as usize).saturating_sub(1)))
    else {
        return;
    };
    let line = line.replace('\t', " ");
    let length = line.chars().count() as u32;
    let start = span.column.min(length + 1);
    let end = if span.end_line == span.line {
        span.end_column.max(start + 1)
    } else {
        length + 1
    };
    let carets = (end - start).max(1) as usize;
    let _ = writeln!(out, "{pad} |");
    let _ = writeln!(out, "{} | {line}", span.line);
    let _ = writeln!(
        out,
        "{pad} | {}{}",
        " ".repeat((start as usize).saturating_sub(1)),
        "^".repeat(carets)
    );
}

/// Orders findings by place in the pack, then code and message, with those
/// without a place last, and drops exact duplicates.
pub fn sort(diagnostics: &mut Vec<Diagnostic>) {
    diagnostics.sort_by(|a, b| {
        let key = |d: &Diagnostic| (d.span.is_none(), d.span.clone(), d.code, d.message.clone());
        key(a).cmp(&key(b))
    });
    diagnostics.dedup();
}
