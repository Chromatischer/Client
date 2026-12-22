//! The shader pack debug tools in the world: a panel to turn them on and
//! off with F3 held, and, whether or not it is open, what is on: the
//! resource shown, the class view's legend, a stopped clock or bypassed
//! passes, and the findings of an edit that didn't build.

use std::collections::BTreeSet;

use winit::keyboard::KeyCode;

use crate::renderer::Renderer;
use crate::renderer::pipelines::menu_overlay::MenuElement;
use crate::renderer::shader_tools::{
    Channel, DEPTH_WHITE, Failure, PackReport, ToolsState, ViewRequest, class_legend,
};
use crate::ui::common::{self, TextWidthFn};
use crate::ui::text::{TextSpan, wrap_plain};

const TEXT: u32 = 0xE0E0E0;
const SELECTED: u32 = 0xFFFF55;
const ERROR: u32 = 0xFF7A70;
const BACKDROP: [f32; 4] = [32.0 / 255.0, 32.0 / 255.0, 32.0 / 255.0, 176.0 / 255.0];
/// The rows of the panel's list shown at once.
const ROWS: usize = 14;
/// The lines of a report shown; the log has all.
const REPORT_LINES: usize = 14;
/// The longest line, in GUI pixels.
const MAX_WIDTH: f32 = 400.0;
/// The lines a label or finding takes at most.
const WRAPPED: usize = 3;

/// A key the panel takes while F3 is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    Enter,
    PageUp,
    PageDown,
}

impl Key {
    pub fn from_code(code: KeyCode) -> Option<Self> {
        Some(match code {
            KeyCode::ArrowUp => Self::Up,
            KeyCode::ArrowDown => Self::Down,
            KeyCode::ArrowLeft => Self::Left,
            KeyCode::ArrowRight => Self::Right,
            KeyCode::Enter | KeyCode::NumpadEnter => Self::Enter,
            KeyCode::PageUp => Self::PageUp,
            KeyCode::PageDown => Self::PageDown,
            _ => return None,
        })
    }
}

/// One line of the panel's list.
#[derive(Clone, Debug, PartialEq)]
enum Row {
    Reload,
    ClassView,
    Clock,
    Pass(String),
    Resource { name: String, mips: u32 },
}

/// A change a key asks the renderer for.
#[derive(Clone, Debug, PartialEq)]
enum Change {
    Reload,
    ClassView(bool),
    Freeze(bool),
    Bypass(BTreeSet<String>),
    View(Option<ViewRequest>),
}

#[derive(Default)]
pub struct Panel {
    open: bool,
    selected: usize,
    /// Keys pressed since the last frame, which has the renderer to act on
    /// them.
    keys: Vec<Key>,
}

fn rows(tools: &ToolsState) -> Vec<Row> {
    let mut rows = vec![Row::Reload, Row::ClassView, Row::Clock];
    if let Some(pack) = &tools.pack {
        rows.extend(pack.passes.iter().cloned().map(Row::Pass));
        rows.extend(pack.resources.iter().map(|r| Row::Resource {
            name: r.name.clone(),
            mips: r.mips,
        }));
    }
    rows
}

impl Panel {
    pub fn toggle(&mut self) {
        self.open = !self.open;
        self.keys.clear();
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Takes `code`, pressed with F3 held, if the panel is open and uses
    /// it.
    pub fn press(&mut self, code: KeyCode) -> bool {
        let key = Key::from_code(code).filter(|_| self.open);
        self.keys.extend(key);
        key.is_some()
    }

    /// Acts on the keys pressed since the last frame.
    pub fn update(&mut self, renderer: &mut Renderer) {
        for key in std::mem::take(&mut self.keys) {
            match self.act(key, &renderer.shader_tools()) {
                Some(Change::Reload) => renderer.reload_shader_pack(),
                Some(Change::ClassView(on)) => renderer.set_class_view(on),
                Some(Change::Freeze(on)) => renderer.freeze_shader_clock(on),
                Some(Change::Bypass(names)) => renderer.set_shader_bypass(names),
                Some(Change::View(view)) => renderer.set_resource_view(view),
                None => {}
            }
        }
    }

    fn act(&mut self, key: Key, tools: &ToolsState) -> Option<Change> {
        let rows = rows(tools);
        self.selected = self.selected.min(rows.len() - 1);
        let step = |forward: bool, at: usize, count: usize| {
            (at + if forward { 1 } else { count - 1 }) % count
        };
        match key {
            Key::Up | Key::Down => {
                self.selected = step(key == Key::Down, self.selected, rows.len());
                return None;
            }
            Key::PageUp | Key::PageDown => {
                let mut view = tools.view.clone()?;
                let at = Channel::ALL.iter().position(|c| *c == view.channel)?;
                view.channel = Channel::ALL[step(key == Key::PageDown, at, Channel::ALL.len())];
                return Some(Change::View(Some(view)));
            }
            Key::Left | Key::Right | Key::Enter => {}
        }
        match (&rows[self.selected], key) {
            (Row::Reload, Key::Enter) => Some(Change::Reload),
            (Row::ClassView, Key::Enter) => Some(Change::ClassView(!tools.class_view)),
            (Row::Clock, Key::Enter) => Some(Change::Freeze(!tools.frozen)),
            (Row::Pass(name), Key::Enter) => {
                let mut bypass = tools.bypass.clone();
                if !bypass.remove(name) {
                    bypass.insert(name.clone());
                }
                Some(Change::Bypass(bypass))
            }
            // Where in the frame the view looks.
            (Row::Pass(name), _) => {
                let after = (key == Key::Right).then(|| name.clone());
                let view = tools.view.clone()?;
                Some(Change::View(Some(ViewRequest { after, ..view })))
            }
            (Row::Resource { name, .. }, Key::Enter) => {
                let shown = tools.view.as_ref();
                let view = match shown {
                    Some(view) if view.resource == *name => None,
                    _ => Some(ViewRequest {
                        resource: name.clone(),
                        mip: 0,
                        channel: shown.map(|v| v.channel).unwrap_or_default(),
                        after: shown.and_then(|v| v.after.clone()),
                    }),
                };
                Some(Change::View(view))
            }
            (Row::Resource { name, mips }, _) => {
                let view = tools.view.clone().filter(|v| v.resource == *name)?;
                let mip = step(
                    key == Key::Right,
                    view.mip.min(mips - 1) as usize,
                    *mips as usize,
                );
                Some(Change::View(Some(ViewRequest {
                    mip: mip as u32,
                    ..view
                })))
            }
            _ => None,
        }
    }

    /// The panel's lines, each with whether it is the selected row.
    fn lines(&self, tools: &ToolsState) -> Vec<(String, bool)> {
        let rows = rows(tools);
        let selected = self.selected.min(rows.len() - 1);
        let first = selected
            .saturating_sub(ROWS / 2)
            .min(rows.len().saturating_sub(ROWS));
        let title = match &tools.pack {
            Some(pack) => format!("Shader tools: {}", pack.name),
            None if tools.iris => "Shader tools: not for Iris packs yet".to_owned(),
            None => "Shader tools: no native pack draws".to_owned(),
        };
        let mut lines = vec![(title, false)];
        if first > 0 {
            lines.push((format!("  {first} above"), false));
        }
        for (i, row) in rows.iter().enumerate().skip(first).take(ROWS) {
            let marker = if i == selected { "> " } else { "  " };
            lines.push((format!("{marker}{}", row_text(row, tools)), i == selected));
        }
        let below = rows.len().saturating_sub(first + ROWS);
        if below > 0 {
            lines.push((format!("  {below} below"), false));
        }
        let help = match &rows[selected] {
            Row::Pass(_) => "Enter: bypass, Right: view after it, Left: view the end",
            Row::Resource { .. } => "Enter: view, Left/Right: mip, Page Up/Down: channel",
            _ => "Enter: toggle",
        };
        lines.push((format!("F3 + Up/Down: select, {help}"), false));
        lines
    }
}

fn row_text(row: &Row, tools: &ToolsState) -> String {
    let on = |on: bool| if on { "on" } else { "off" };
    match row {
        Row::Reload if tools.building => "Build the pack again (building)".to_owned(),
        Row::Reload => "Build the pack again".to_owned(),
        Row::ClassView if tools.iris => {
            format!(
                "Class view: {}, without the Iris pack",
                on(tools.class_view)
            )
        }
        Row::ClassView => format!("Class view: {}", on(tools.class_view)),
        Row::Clock => format!(
            "Shader clock: {}",
            if tools.frozen { "frozen" } else { "running" }
        ),
        Row::Pass(name) => {
            let state = if tools.bypass.contains(name) {
                "bypassed"
            } else {
                "runs"
            };
            format!("Pass {name}: {state}")
        }
        Row::Resource { name, mips } => {
            let shown = tools.view.as_ref().filter(|v| v.resource == *name);
            let mips = if *mips == 1 {
                String::new()
            } else {
                format!(", {mips} mips")
            };
            format!(
                "Resource {name}{mips}{}",
                if shown.is_some() { ": shown" } else { "" }
            )
        }
    }
}

/// What the resource view shows, in one line, and whether it can't.
pub fn view_label(tools: &ToolsState) -> Option<(String, bool)> {
    let view = tools.view.as_ref()?;
    let shown = match tools.shown.as_ref()? {
        Ok(shown) => shown,
        Err(e) => return Some((format!("{}: {e}", view.resource), true)),
    };
    let [w, h] = shown.size;
    let mut label = format!("{}: {} {w}×{h}", view.resource, shown.format);
    if shown.mips > 1 {
        label += &format!(", mip {} of {}", view.mip, shown.mips);
    }
    if shown.depth {
        label += &format!(", distance, white from {DEPTH_WHITE} blocks");
    } else {
        label += &format!(", {}", view.channel.name());
    }
    if let Some(after) = &shown.after {
        label += &format!(", after pass {after}");
    }
    Some((label, false))
}

/// The lines that say which tools change the picture, whether or not the
/// panel is open, each with whether it is an error.
fn active(tools: &ToolsState, class_view: bool) -> Vec<(String, bool)> {
    let mut lines = Vec::new();
    if !class_view {
        lines.extend(view_label(tools));
        if !tools.bypass.is_empty() {
            let names: Vec<&str> = tools.bypass.iter().map(String::as_str).collect();
            lines.push((format!("Bypassed: {}", names.join(", ")), false));
        }
    }
    if tools.frozen {
        lines.push(("Shader clock frozen".to_owned(), false));
    }
    lines
}

/// The report's lines worth the screen: the rows of carets, which only
/// line up in the log's fixed-width text, are left out.
fn report_lines(report: &PackReport) -> Vec<String> {
    let head = match (report.failure, report.kept) {
        (Failure::Build, true) => {
            "The shader pack didn't build again; its last build keeps drawing"
        }
        (Failure::Draw, true) => {
            "The shader pack's new build can't draw; its last build keeps drawing"
        }
        (Failure::Build, false) => "The shader pack didn't build",
        (Failure::Draw, false) => "The shader pack can't draw",
    };
    let carets = |line: &str| line.chars().all(|c| matches!(c, ' ' | '|' | '^'));
    let found: Vec<&str> = report.text.lines().filter(|l| !carets(l)).collect();
    let mut lines = vec![head.to_owned()];
    lines.extend(found.iter().take(REPORT_LINES).map(|l| (*l).to_owned()));
    if found.len() > REPORT_LINES {
        lines.push(format!(
            "{} more lines in the log",
            found.len() - REPORT_LINES
        ));
    }
    lines
}

/// Draws lines of text on backdrops down the left edge.
struct Painter<'a> {
    elements: &'a mut Vec<MenuElement>,
    gs: f32,
    y: f32,
    bottom: f32,
    width: TextWidthFn<'a>,
}

impl Painter<'_> {
    fn rect(&mut self, x: f32, w: f32, color: [f32; 4]) {
        self.elements.push(MenuElement::Rect {
            x,
            y: self.y - self.gs,
            w,
            h: common::LINE_HEIGHT as f32 * self.gs,
            corner_radius: 0.0,
            color,
        });
    }

    /// `text` cut to [`MAX_WIDTH`], after a swatch of `swatch`'s color if
    /// any; nothing once the screen is full.
    fn line(&mut self, text: &str, color: u32, swatch: Option<[f32; 3]>) {
        let gs = self.gs;
        if self.y + common::LINE_HEIGHT as f32 * gs > self.bottom {
            return;
        }
        let size = common::FONT_SIZE * gs;
        let char_width = |ch: char| (self.width)(ch.encode_utf8(&mut [0; 4]), size);
        // Pack names and findings can be any length.
        let mut lines = wrap_plain(text, MAX_WIDTH * gs, char_width);
        let text = if lines.len() > 1 {
            format!("{}…", lines.swap_remove(0))
        } else {
            text.to_owned()
        };
        let x = 2.0 * gs;
        let indent = if swatch.is_some() { 10.0 * gs } else { 0.0 };
        let width = (self.width)(&text, size);
        self.rect(x - gs, width + indent + 2.0 * gs, BACKDROP);
        if let Some([r, g, b]) = swatch {
            self.rect(x, 8.0 * gs, [r, g, b, 1.0]);
        }
        self.elements.push(MenuElement::McText {
            x: x + indent,
            y: self.y,
            spans: vec![TextSpan::new(text, common::rgb(color))],
            scale: size,
            centered: false,
            shadow: false,
        });
        self.y += common::LINE_HEIGHT as f32 * gs;
    }

    /// `text` wrapped to [`MAX_WIDTH`] over at most [`WRAPPED`] lines.
    fn wrapped(&mut self, text: &str, color: u32) {
        let size = common::FONT_SIZE * self.gs;
        let char_width = |ch: char| (self.width)(ch.encode_utf8(&mut [0; 4]), size);
        let mut lines = wrap_plain(text, MAX_WIDTH * self.gs, char_width);
        if lines.len() > WRAPPED {
            // Too wide for one line, which cuts it off with an ellipsis.
            let rest = lines.split_off(WRAPPED - 1).join(" ");
            lines.push(rest);
        }
        for line in lines {
            self.line(&line, color, None);
        }
    }

    fn gap(&mut self) {
        self.y += common::LINE_HEIGHT as f32 * self.gs / 2.0;
    }
}

/// Draws the panel if it is open, and what the tools do, from `top` down
/// the left edge of a screen `screen_h` high.
pub fn push(
    elements: &mut Vec<MenuElement>,
    panel: &Panel,
    renderer: &Renderer,
    top: f32,
    screen_h: f32,
    gs: f32,
) {
    let tools = renderer.shader_tools();
    let mut p = Painter {
        elements,
        gs,
        y: top,
        bottom: screen_h,
        width: &|t, s| renderer.menu_text_width(t, s),
    };
    if panel.open {
        for (line, selected) in panel.lines(&tools) {
            p.line(&line, if selected { SELECTED } else { TEXT }, None);
        }
        p.gap();
    }
    let class_view = renderer.class_view_draws();
    for (line, error) in active(&tools, class_view) {
        p.wrapped(&line, if error { ERROR } else { TEXT });
    }
    if class_view {
        for (name, color) in class_legend() {
            p.line(name, TEXT, Some(color));
        }
    }
    // A pack that never drew is reported by the log and here only on
    // request, as before there were tools.
    if let Some(report) = renderer.shader_report()
        && (report.kept || panel.open)
    {
        p.gap();
        for (i, line) in report_lines(&report).iter().enumerate() {
            p.wrapped(line, if i == 0 { ERROR } else { TEXT });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::graph::tools::{Shown, Viewable};
    use crate::renderer::shader_tools::PackTools;

    fn tools() -> ToolsState {
        ToolsState {
            iris: false,
            pack: Some(PackTools {
                name: "Test 1.0".to_owned(),
                passes: vec!["bright".to_owned(), "blur".to_owned()],
                resources: vec![Viewable {
                    name: "chain".to_owned(),
                    mips: 3,
                }],
            }),
            building: false,
            class_view: false,
            frozen: false,
            bypass: BTreeSet::new(),
            view: None,
            shown: None,
        }
    }

    fn view(mip: u32, after: Option<&str>) -> ViewRequest {
        ViewRequest {
            resource: "chain".to_owned(),
            mip,
            channel: Channel::Rgb,
            after: after.map(str::to_owned),
        }
    }

    #[test]
    fn the_keys_reach_every_tool() {
        let mut state = tools();
        let mut panel = Panel::default();
        assert_eq!(panel.act(Key::Enter, &state), Some(Change::Reload));
        assert_eq!(panel.act(Key::Down, &state), None);
        assert_eq!(panel.act(Key::Enter, &state), Some(Change::ClassView(true)));
        panel.act(Key::Down, &state);
        assert_eq!(panel.act(Key::Enter, &state), Some(Change::Freeze(true)));
        panel.act(Key::Down, &state);
        let bright = BTreeSet::from(["bright".to_owned()]);
        assert_eq!(
            panel.act(Key::Enter, &state),
            Some(Change::Bypass(bright.clone()))
        );
        state.bypass = bright;
        assert_eq!(
            panel.act(Key::Enter, &state),
            Some(Change::Bypass(BTreeSet::new()))
        );
        assert_eq!(panel.act(Key::Right, &state), None, "no view to move");
        // Up wraps from the first row to the last.
        for _ in 0..4 {
            panel.act(Key::Up, &state);
        }
        assert_eq!(panel.act(Key::Right, &state), None, "not shown yet");
        assert_eq!(
            panel.act(Key::Enter, &state),
            Some(Change::View(Some(view(0, None))))
        );
        state.view = Some(view(2, None));
        assert_eq!(
            panel.act(Key::Right, &state),
            Some(Change::View(Some(view(0, None))))
        );
        assert_eq!(
            panel.act(Key::Left, &state),
            Some(Change::View(Some(view(1, None))))
        );
        let Some(Change::View(Some(red))) = panel.act(Key::PageDown, &state) else {
            panic!("Page Down changes the channel");
        };
        assert_eq!(red.channel, Channel::R);
        assert_eq!(panel.act(Key::Enter, &state), Some(Change::View(None)));
        panel.act(Key::Up, &state);
        assert_eq!(
            panel.act(Key::Right, &state),
            Some(Change::View(Some(view(2, Some("blur")))))
        );
    }

    #[test]
    fn a_selection_past_the_rows_an_edit_left_moves_to_the_last() {
        let mut panel = Panel {
            selected: 5,
            ..Panel::default()
        };
        let none = ToolsState {
            pack: None,
            ..tools()
        };
        assert_eq!(panel.lines(&none).len(), 5);
        assert_eq!(panel.act(Key::Enter, &none), Some(Change::Freeze(true)));
    }

    #[test]
    fn keys_wait_for_an_open_panel() {
        let mut panel = Panel::default();
        assert!(!panel.press(KeyCode::ArrowUp));
        panel.toggle();
        assert!(panel.press(KeyCode::ArrowUp));
        assert!(!panel.press(KeyCode::KeyA));
        assert_eq!(panel.keys, [Key::Up]);
    }

    #[test]
    fn a_long_list_shows_a_window_around_the_selection() {
        let mut state = tools();
        if let Some(pack) = &mut state.pack {
            pack.passes = (0..100).map(|i| format!("p{i}")).collect();
        }
        let panel = Panel {
            selected: 50,
            ..Panel::default()
        };
        let lines = panel.lines(&state);
        assert_eq!(lines.len(), ROWS + 4);
        assert_eq!(lines[1].0, "  43 above");
        let selected: Vec<_> = lines.iter().filter(|l| l.1).collect();
        assert_eq!(selected, [&("> Pass p47: runs".to_owned(), true)]);
    }

    #[test]
    fn the_label_says_what_is_shown() {
        let mut state = tools();
        assert_eq!(view_label(&state), None);
        state.view = Some(view(1, Some("blur")));
        state.shown = Some(Ok(Shown {
            format: "rgba16float",
            size: [480, 270],
            mips: 3,
            depth: false,
            after: Some("blur".to_owned()),
        }));
        assert_eq!(
            view_label(&state),
            Some((
                "chain: rgba16float 480×270, mip 1 of 3, rgb, after pass blur".to_owned(),
                false
            ))
        );
        state.shown = Some(Err("gone".to_owned()));
        assert_eq!(view_label(&state), Some(("chain: gone".to_owned(), true)));
    }

    #[test]
    fn a_report_is_cut_to_the_screen_without_carets() {
        let text = "error[E0301]: expected `;`\n --> src/a.wgsl:3:5\n  |\n3 | let a = 1\n  |     ^\nhelp: add it\n";
        let report = |failure, kept| PackReport {
            failure,
            text,
            kept,
        };
        let lines = report_lines(&report(Failure::Build, true));
        assert_eq!(lines.len(), 5);
        assert!(lines[0].contains("didn't build again; its last build keeps drawing"));
        let head = |failure, kept| report_lines(&report(failure, kept)).swap_remove(0);
        assert!(head(Failure::Draw, true).contains("can't draw; its last build keeps drawing"));
        assert_eq!(head(Failure::Build, false), "The shader pack didn't build");
        assert_eq!(head(Failure::Draw, false), "The shader pack can't draw");
        assert_eq!(lines[3], "3 | let a = 1");
        let long = "error\n".repeat(40);
        let lines = report_lines(&PackReport {
            failure: Failure::Build,
            text: &long,
            kept: false,
        });
        assert_eq!(lines.len(), REPORT_LINES + 2);
        assert_eq!(lines[REPORT_LINES + 1], "26 more lines in the log");
    }
}
