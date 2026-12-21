//! Why the compiler rejects a graph: a stable code, a sentence naming
//! the passes and resources involved, and how to fix it.
//!
//! | Code | Meaning |
//! |---|---|
//! | E0107 | a pass names a resource the graph lacks |
//! | E0207 | a transient resource is read before any pass writes it |
//! | E0211 | a pass reads and writes the same subresource |
//! | E0212 | a resource is used in a way its kind or format does not allow |
//! | E0214 | a mip or layer is out of range |
//! | E0215 | the attachments of one pass differ in size |
//! | E0217 | a pass samples the depth it tests |
//!
//! Codes are grouped by area (E01xx names, E02xx accesses) and leave room
//! for the codes shader pack front ends will add, so they aren't
//! contiguous.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub message: String,
    pub notes: Vec<String>,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            notes: Vec::new(),
            help: None,
        }
    }

    pub fn note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }
}

/// `code: message`, then the notes and help on lines of their own.
impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)?;
        for note in &self.notes {
            write!(f, "\n  note: {note}")?;
        }
        if let Some(help) = &self.help {
            write!(f, "\n  help: {help}")?;
        }
        Ok(())
    }
}

/// Orders findings by code, then message, and drops exact duplicates.
pub fn sort(diagnostics: &mut Vec<Diagnostic>) {
    diagnostics.sort_by(|a, b| (a.code, &a.message).cmp(&(b.code, &b.message)));
    diagnostics.dedup();
}
