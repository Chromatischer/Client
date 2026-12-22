//! The renderer's side of the shader pack debug tools, for the in-game
//! panel (`ui::shader_tools`) and the debug screen: what they show and what
//! they can change.

use std::collections::BTreeSet;

pub use super::graph::tools::{Channel, DEPTH_WHITE, ViewRequest};
use super::graph::tools::{Shown, Viewable};
pub use super::packs::Failure;
use super::pass_times::PassTime;
use super::{Renderer, class_view, packs};

/// What the panel shows of the tools.
pub struct ToolsState {
    /// Whether an Iris pack draws, which the class view can't replace.
    pub iris: bool,
    /// The native pack drawing, whose passes and resources the tools name.
    pub pack: Option<PackTools>,
    pub building: bool,
    pub class_view: bool,
    pub frozen: bool,
    pub bypass: BTreeSet<String>,
    pub view: Option<ViewRequest>,
    /// What the view showed last frame, or why it showed nothing.
    pub shown: Option<Result<Shown, String>>,
}

pub struct PackTools {
    pub name: String,
    pub passes: Vec<String>,
    pub resources: Vec<Viewable>,
}

/// Why the selected native pack's last build or frame failed.
pub struct PackReport<'a> {
    pub failure: Failure,
    pub text: &'a str,
    /// Whether the build before it keeps drawing.
    pub kept: bool,
}

impl Renderer {
    pub fn shader_tools(&self) -> ToolsState {
        let active = self.packs.active();
        let iris = matches!(active, Some(packs::Active::Iris(_)));
        // An Iris pack's frame has no tools, whatever was asked for.
        let (bypass, shown) = if iris {
            let refused = || Err("an Iris pack's resources can't be shown yet".to_owned());
            (BTreeSet::new(), self.tools.view().map(|_| refused()))
        } else {
            (self.tools.bypass().clone(), self.tools.shown().cloned())
        };
        ToolsState {
            iris,
            pack: match active {
                Some(packs::Active::Native(pack)) => Some(PackTools {
                    name: pack.name.clone(),
                    passes: pack.bypassable(),
                    resources: pack.viewable(),
                }),
                _ => None,
            },
            building: self.packs.building(),
            class_view: self.packs.class_view(),
            frozen: self.packs.clock.frozen(),
            bypass,
            view: self.tools.view().cloned(),
            shown,
        }
    }

    /// The selected native pack's findings, if its last build failed.
    pub fn shader_report(&self) -> Option<PackReport<'_>> {
        let (failure, text, kept) = self.packs.report()?;
        Some(PackReport {
            failure,
            text,
            kept,
        })
    }

    /// Whether the class view draws this frame's world.
    pub fn class_view_draws(&self) -> bool {
        self.packs.class_view_draws()
    }

    /// Builds the selected native pack again, as an edit to it does.
    pub fn reload_shader_pack(&mut self) {
        self.packs.reload();
    }

    /// Draws each geometry class in a color of its own instead of the
    /// native pack or vanilla.
    pub fn set_class_view(&mut self, on: bool) {
        self.packs
            .set_class_view(on, &self.ctx.device, self.swapchain.format.format);
    }

    /// Stops the time a native pack's shaders read, or lets it run on.
    pub fn freeze_shader_clock(&mut self, frozen: bool) {
        self.packs.clock.set_frozen(frozen);
    }

    /// Stops the time a native pack's shaders read at `seconds`.
    #[cfg(feature = "test-harness")]
    pub fn freeze_shader_clock_at(&mut self, seconds: f32) {
        self.packs.clock.freeze_at(seconds);
    }

    /// Skips the native pack's passes `names`, and only those.
    pub fn set_shader_bypass(&mut self, names: BTreeSet<String>) {
        self.tools.set_bypass(names);
    }

    /// Shows a resource of the native pack in place of its frame, or its
    /// frame again with `None`.
    pub fn set_resource_view(&mut self, view: Option<ViewRequest>) {
        self.tools.set_view(&self.ctx.device, view);
    }

    /// Times each of a native pack's passes, and averages every pass's
    /// times, while something shows them.
    pub fn set_time_passes(&mut self, on: bool) {
        self.time_passes = on;
        if !on {
            self.pass_times.clear();
        }
    }

    /// Each pass's times, averaged, while [`Self::set_time_passes`] is on.
    pub fn pass_times(&self) -> &[PassTime] {
        self.pass_times.shown()
    }
}

/// The class view's legend: each class with its color, 0 to 1.
pub fn class_legend() -> impl Iterator<Item = (&'static str, [f32; 3])> {
    pomme_shader::classes::Class::ALL
        .into_iter()
        .map(|class| (class.name(), class_view::color(class)))
}
