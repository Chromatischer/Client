//! Typed reading of TOML documents that keeps a byte span for every value and
//! reports unknown keys, missing keys and wrong types as coded diagnostics.

use std::collections::BTreeSet;
use std::ops::Range;

use toml_edit::{Item, Table, TableLike, Value};

use crate::diagnostic::{Diagnostic, SourceText, Span};

/// A value and the bytes of the TOML file it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Spanned<T> {
    pub value: T,
    pub span: Range<usize>,
}

impl<T> Spanned<T> {
    /// Pair a value with its source byte range.
    pub fn new(value: T, span: Range<usize>) -> Self {
        Self { value, span }
    }
}

/// One TOML node: a header table, an inline value or an element of an array
/// of tables.
#[derive(Clone, Copy)]
pub enum Node<'a> {
    Item(&'a Item),
    Value(&'a Value),
    Table(&'a Table),
}

impl<'a> Node<'a> {
    /// The source byte range of this TOML node.
    pub fn span(self) -> Option<Range<usize>> {
        match self {
            Self::Item(item) => item.span(),
            Self::Value(value) => value.span(),
            Self::Table(table) => table.span(),
        }
    }

    fn value(self) -> Option<&'a Value> {
        match self {
            Self::Item(item) => item.as_value(),
            Self::Value(value) => Some(value),
            Self::Table(_) => None,
        }
    }

    /// The string value, when this node is a TOML string.
    pub fn as_str(self) -> Option<&'a str> {
        self.value().and_then(Value::as_str)
    }

    /// The integer value, when this node is a TOML integer.
    pub fn as_integer(self) -> Option<i64> {
        self.value().and_then(Value::as_integer)
    }

    /// A float or an integer.
    pub fn as_number(self) -> Option<f64> {
        let value = self.value()?;
        value
            .as_float()
            .or_else(|| value.as_integer().map(|i| i as f64))
    }

    /// The boolean value, when this node is a TOML boolean.
    pub fn as_bool(self) -> Option<bool> {
        self.value().and_then(Value::as_bool)
    }

    /// The elements of an array or an array of tables.
    pub fn as_array(self) -> Option<Vec<Node<'a>>> {
        match self {
            Self::Item(Item::ArrayOfTables(tables)) => {
                Some(tables.iter().map(Node::Table).collect())
            }
            _ => self
                .value()
                .and_then(Value::as_array)
                .map(|array| array.iter().map(Node::Value).collect()),
        }
    }

    /// The table represented by this node.
    pub fn as_table(self) -> Option<&'a dyn TableLike> {
        match self {
            Self::Item(item) => item.as_table_like(),
            Self::Value(value) => value.as_inline_table().map(|t| t as &dyn TableLike),
            Self::Table(table) => Some(table as &dyn TableLike),
        }
    }

    /// Whether this node represents a TOML table.
    pub fn is_table(self) -> bool {
        self.as_table().is_some()
    }

    /// The TOML type, for messages.
    pub fn type_name(self) -> &'static str {
        match self {
            Self::Item(Item::ArrayOfTables(_)) => "array of tables",
            Self::Item(item) => item.type_name(),
            Self::Value(value) => value.type_name(),
            Self::Table(_) => "table",
        }
    }
}

/// A table being read: its entries, its span and the name messages use.
#[derive(Clone)]
pub struct Tbl<'a> {
    pub like: &'a dyn TableLike,
    pub span: Range<usize>,
    pub name: String,
}

impl<'a> Tbl<'a> {
    /// Look up a table member.
    pub fn get(&self, key: &str) -> Option<Node<'a>> {
        self.like.get(key).map(Node::Item)
    }

    /// The span of `key` itself, or the table's.
    pub fn key_span(&self, key: &str) -> Range<usize> {
        self.like
            .key(key)
            .and_then(toml_edit::Key::span)
            .unwrap_or_else(|| self.span.clone())
    }

    /// Entries in file order, with key spans.
    pub fn entries(&self) -> Vec<(Spanned<String>, Node<'a>)> {
        self.like
            .iter()
            .map(|(key, item)| {
                (
                    Spanned::new(key.to_owned(), self.key_span(key)),
                    Node::Item(item),
                )
            })
            .collect()
    }
}

/// Collects diagnostics while reading one file.
pub struct Reader<'a> {
    pub text: &'a SourceText,
    pub diagnostics: Vec<Diagnostic>,
}

impl<'a> Reader<'a> {
    /// Create a diagnostic reader for one source file.
    pub fn new(text: &'a SourceText) -> Self {
        Self {
            text,
            diagnostics: Vec::new(),
        }
    }

    /// Resolve a byte range in the source.
    pub fn span(&self, range: Range<usize>) -> Span {
        self.text.span(range)
    }

    /// Record a finding from a contextual validator.
    pub fn push(&mut self, diagnostic: Diagnostic) {
        self.diagnostics.push(diagnostic);
    }

    /// The span of `node`, or `fallback` for nodes without one.
    pub fn range(&self, node: Node, fallback: &Range<usize>) -> Range<usize> {
        node.span().unwrap_or_else(|| fallback.clone())
    }

    /// `node` as a table, or E0106.
    pub fn table<'n>(
        &mut self,
        node: Node<'n>,
        name: impl Into<String>,
        fallback: &Range<usize>,
    ) -> Option<Tbl<'n>> {
        let span = self.range(node, fallback);
        let name = name.into();
        match node.as_table() {
            Some(like) => Some(Tbl { like, span, name }),
            None => {
                self.invalid(
                    &span,
                    &format!("{name} must be a table, not {}", node.type_name()),
                );
                None
            }
        }
    }

    /// `key`, or E0103 at the table.
    pub fn required<'n>(&mut self, table: &Tbl<'n>, key: &str) -> Option<Node<'n>> {
        let node = table.get(key);
        if node.is_none() {
            self.push(
                Diagnostic::new("E0103", format!("{} needs `{key}`", table.name))
                    .at(self.span(table.span.clone())),
            );
        }
        node
    }

    /// Report an invalid value at its declaration.
    pub fn invalid(&mut self, span: &Range<usize>, message: &str) {
        self.push(Diagnostic::new("E0106", message).at(self.span(span.clone())));
    }

    fn wrong(&mut self, node: Node, fallback: &Range<usize>, what: &str, expected: &str) {
        let span = self.range(node, fallback);
        self.invalid(
            &span,
            &format!("`{what}` must be {expected}, not {}", node.type_name()),
        );
    }

    /// Read a string or report its incompatible TOML type.
    pub fn string(
        &mut self,
        node: Node,
        fallback: &Range<usize>,
        what: &str,
    ) -> Option<Spanned<String>> {
        match node.as_str() {
            Some(s) => Some(Spanned::new(s.to_owned(), self.range(node, fallback))),
            None => {
                self.wrong(node, fallback, what, "a string");
                None
            }
        }
    }

    /// Read an integer or report its incompatible TOML type.
    pub fn integer(
        &mut self,
        node: Node,
        fallback: &Range<usize>,
        what: &str,
    ) -> Option<Spanned<i64>> {
        match node.as_integer() {
            Some(i) => Some(Spanned::new(i, self.range(node, fallback))),
            None => {
                self.wrong(node, fallback, what, "an integer");
                None
            }
        }
    }

    /// Read a number or report its incompatible TOML type.
    pub fn number(
        &mut self,
        node: Node,
        fallback: &Range<usize>,
        what: &str,
    ) -> Option<Spanned<f64>> {
        match node.as_number() {
            Some(f) => Some(Spanned::new(f, self.range(node, fallback))),
            None => {
                self.wrong(node, fallback, what, "a number");
                None
            }
        }
    }

    /// Read a boolean or report its incompatible TOML type.
    pub fn boolean(
        &mut self,
        node: Node,
        fallback: &Range<usize>,
        what: &str,
    ) -> Option<Spanned<bool>> {
        match node.as_bool() {
            Some(b) => Some(Spanned::new(b, self.range(node, fallback))),
            None => {
                self.wrong(node, fallback, what, "`true` or `false`");
                None
            }
        }
    }

    /// Read array elements or report their incompatible TOML type.
    pub fn array<'n>(
        &mut self,
        node: Node<'n>,
        fallback: &Range<usize>,
        what: &str,
    ) -> Vec<Node<'n>> {
        match node.as_array() {
            Some(items) => items,
            None => {
                self.wrong(node, fallback, what, "an array");
                Vec::new()
            }
        }
    }

    /// Read and validate an array of strings.
    pub fn strings(
        &mut self,
        node: Node,
        fallback: &Range<usize>,
        what: &str,
    ) -> Vec<Spanned<String>> {
        let span = self.range(node, fallback);
        self.array(node, fallback, what)
            .into_iter()
            .filter_map(|n| self.string(n, &span, what))
            .collect()
    }

    /// A string that must be one of `choices`.
    pub fn choice<T: Copy>(
        &mut self,
        node: Node,
        fallback: &Range<usize>,
        what: &str,
        choices: &[(&str, T)],
    ) -> Option<Spanned<T>> {
        let s = self.string(node, fallback, what)?;
        match choices.iter().find(|(name, _)| *name == s.value) {
            Some((_, value)) => Some(Spanned::new(*value, s.span)),
            None => {
                self.invalid(
                    &s.span,
                    &format!(
                        "`{what}` must be one of {}, not `{}`",
                        choices
                            .iter()
                            .map(|(n, _)| format!("`{n}`"))
                            .collect::<Vec<_>>()
                            .join(", "),
                        s.value
                    ),
                );
                None
            }
        }
    }

    /// Reports names that occur twice in `names` with E0108.
    pub fn unique<'n>(&mut self, names: impl IntoIterator<Item = &'n Spanned<String>>, what: &str) {
        let mut seen = BTreeSet::new();
        for name in names {
            if !seen.insert(name.value.as_str()) {
                self.push(
                    Diagnostic::new("E0108", format!("two {what} are named `{}`", name.value))
                        .at(self.span(name.span.clone())),
                );
            }
        }
    }
}
