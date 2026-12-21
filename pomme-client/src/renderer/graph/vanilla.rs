//! The vanilla frame as a graph of engine passes: the passes along the
//! frame's render pass boundaries, over the engine's own images, with the
//! accesses each makes, so the compiler derives the transitions and load and
//! store operations the frame needs. Optional passes change the graph's
//! shape; each shape is built once.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use pomme_shader::ir::{
    Access, ClearValue, ColorTarget, DepthTarget, Format, FrameGraph, Lifetime, Load, Pass,
    Resource, ResourceId, ResourceKind, TextureDesc,
};

use super::{EngineMode, Executor};

/// The swapchain image the frame draws into.
pub const SWAPCHAIN: &str = "swapchain";
/// The frame's depth buffer.
pub const DEPTH: &str = "depth";
/// Distant terrain's image and its depth, which its composite lays into the
/// frame.
pub const DISTANT_COLOR: &str = "distant_color";
pub const DISTANT_DEPTH: &str = "distant_depth";

/// Which optional passes a vanilla frame has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Shape {
    /// A world frame; the main menu otherwise.
    pub world: bool,
    /// A shader pack draws the world.
    pub pack: bool,
    pub distant: bool,
    /// Glowing entities' outlines.
    pub outline: bool,
    /// A post effect: a spectated creeper's, spider's or enderman's view.
    pub post: bool,
    /// The GUI blurs what's below a menu.
    pub blur: bool,
}

/// The vanilla frame's engine passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VanillaPass {
    /// Atlas animation, distant terrain, lightmap and glyph uploads.
    Uploads,
    /// The chunks' GPU cull.
    Cull,
    /// GUI item icons baked into their atlas.
    GuiItems,
    /// A shader pack's own passes.
    Pack,
    /// The pack's `final` into the frame.
    PackFinal,
    Sky,
    /// Solid and cutout chunks.
    Terrain,
    /// Distant terrain into its image.
    Distant,
    DistantComposite,
    /// Entities, block entities, items, particles, the breaking overlay and
    /// the block outline.
    Entities,
    /// Entity water masks and translucent chunks.
    Translucent,
    /// Clouds, weather, chunk borders, world text and the world border.
    Clouds,
    Hand,
    /// Glowing outlines into their own image.
    Outline,
    OutlineComposite,
    Post,
    PostComposite,
    /// The title screen's panorama.
    Panorama,
    /// The GUI below the blur.
    GuiBack,
    Blur,
    Gui,
}

impl VanillaPass {
    const ALL: [Self; 21] = [
        Self::Uploads,
        Self::Cull,
        Self::GuiItems,
        Self::Pack,
        Self::PackFinal,
        Self::Sky,
        Self::Terrain,
        Self::Distant,
        Self::DistantComposite,
        Self::Entities,
        Self::Translucent,
        Self::Clouds,
        Self::Hand,
        Self::Outline,
        Self::OutlineComposite,
        Self::Post,
        Self::PostComposite,
        Self::Panorama,
        Self::GuiBack,
        Self::Blur,
        Self::Gui,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Uploads => "uploads",
            Self::Cull => "cull",
            Self::GuiItems => "gui_items",
            Self::Pack => "pack",
            Self::PackFinal => "pack_final",
            Self::Sky => "sky",
            Self::Terrain => "terrain",
            Self::Distant => "distant",
            Self::DistantComposite => "distant_composite",
            Self::Entities => "entities",
            Self::Translucent => "translucent",
            Self::Clouds => "clouds",
            Self::Hand => "hand",
            Self::Outline => "outline",
            Self::OutlineComposite => "outline_composite",
            Self::Post => "post",
            Self::PostComposite => "post_composite",
            Self::Panorama => "panorama",
            Self::GuiBack => "gui_back",
            Self::Blur => "blur",
            Self::Gui => "gui",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    /// Passes that record render passes of their own, or none, run on the
    /// encoder; the rest draw into the frame's render pass.
    pub fn mode(self) -> EngineMode {
        match self {
            Self::Uploads
            | Self::Cull
            | Self::GuiItems
            | Self::Pack
            | Self::Distant
            | Self::Outline
            | Self::Post
            | Self::Blur => EngineMode::Commands,
            _ => EngineMode::Render,
        }
    }
}

/// How the vanilla graph's engine passes record.
pub fn mode(name: &str) -> Option<EngineMode> {
    VanillaPass::from_name(name).map(VanillaPass::mode)
}

const CLEAR_COLOR: Option<Load> = Some(Load::Clear(ClearValue::Color([0.0, 0.0, 0.0, 1.0])));
const CLEAR_DEPTH: Option<Load> = Some(Load::Clear(ClearValue::Depth(1.0)));
const KEEP: Option<Load> = Some(Load::Keep);

#[derive(Default)]
struct Builder {
    graph: FrameGraph,
}

impl Builder {
    /// Engine image `name`, added the first time.
    fn image(&mut self, name: &str, format: Format) -> ResourceId {
        if let Some(i) = self.graph.resources.iter().position(|r| r.name == name) {
            return ResourceId(i as u32);
        }
        self.graph.resources.push(Resource {
            name: name.to_owned(),
            kind: ResourceKind::Engine {
                name: name.to_owned(),
                desc: Some(TextureDesc::screen(format)),
            },
            lifetime: Lifetime::External,
        });
        ResourceId(self.graph.resources.len() as u32 - 1)
    }

    fn pass(&mut self, pass: VanillaPass) -> &mut Pass {
        self.graph.passes.push(Pass::engine(pass.name()));
        let last = self.graph.passes.len() - 1;
        &mut self.graph.passes[last]
    }

    /// A pass drawing into the swapchain image over the frame's depth.
    fn draw(&mut self, pass: VanillaPass, color: Option<Load>, depth: Option<Load>) -> &mut Pass {
        let swapchain = self.image(SWAPCHAIN, Format::Bgra8UnormSrgb);
        let frame_depth = self.image(DEPTH, Format::Depth32Float);
        let pass = self.pass(pass);
        pass.color = vec![target(swapchain, color)];
        pass.depth = Some(depth_target(frame_depth, depth));
        pass
    }

    /// A pass that copies the frame out and works on its copy. The swapchain
    /// image can't be sampled, so the pass keeps it in its attachment use
    /// around the copy, and the graph sees it as an attachment kept.
    fn copies_frame(&mut self, pass: VanillaPass) {
        let swapchain = self.image(SWAPCHAIN, Format::Bgra8UnormSrgb);
        self.pass(pass).color = vec![target(swapchain, KEEP)];
    }
}

fn target(resource: ResourceId, load: Option<Load>) -> ColorTarget {
    ColorTarget {
        target: Access::base(resource),
        load,
        blends: false,
    }
}

fn depth_target(resource: ResourceId, load: Option<Load>) -> DepthTarget {
    DepthTarget {
        target: Access::base(resource),
        test: true,
        write: true,
        load,
    }
}

/// The vanilla frame of `shape`. The frame's color clears to the color the
/// swapchain's binding gives, the fog color in a world.
pub fn graph(shape: Shape) -> FrameGraph {
    use VanillaPass as P;
    let mut b = Builder::default();
    b.graph.label = "vanilla".to_owned();
    b.pass(P::Uploads);
    if shape.world {
        b.pass(P::Cull);
    }
    b.pass(P::GuiItems);
    if shape.world {
        if shape.pack {
            b.pass(P::Pack);
            b.draw(P::PackFinal, CLEAR_COLOR, CLEAR_DEPTH);
        } else {
            b.draw(P::Sky, CLEAR_COLOR, CLEAR_DEPTH);
            b.draw(P::Terrain, KEEP, KEEP);
            if shape.distant {
                let frame_depth = b.image(DEPTH, Format::Depth32Float);
                let color = b.image(DISTANT_COLOR, Format::Rgba8Unorm);
                let depth = b.image(DISTANT_DEPTH, Format::Depth32Float);
                // Its own passes clear the image and its depth.
                let distant = b.pass(P::Distant);
                distant.reads = vec![Access::whole(frame_depth)];
                distant.color = vec![target(color, KEEP)];
                distant.depth = Some(depth_target(depth, KEEP));
                b.draw(P::DistantComposite, KEEP, KEEP).reads =
                    vec![Access::whole(color), Access::whole(depth)];
            }
            b.draw(P::Entities, KEEP, KEEP);
            b.draw(P::Translucent, KEEP, KEEP);
            b.draw(P::Clouds, KEEP, KEEP);
        }
        b.draw(P::Hand, KEEP, KEEP);
        // Passes after one of their own open the frame again with its depth
        // cleared, as reopening the frame always has.
        if shape.outline {
            b.pass(P::Outline);
            b.draw(P::OutlineComposite, KEEP, CLEAR_DEPTH);
        }
        if shape.post {
            b.copies_frame(P::Post);
            b.draw(P::PostComposite, KEEP, CLEAR_DEPTH);
        }
    } else {
        b.draw(P::Panorama, CLEAR_COLOR, CLEAR_DEPTH);
    }
    if shape.blur {
        b.draw(P::GuiBack, KEEP, KEEP);
        b.copies_frame(P::Blur);
        b.draw(P::Gui, KEEP, CLEAR_DEPTH);
    } else {
        b.draw(P::Gui, KEEP, KEEP);
    }
    b.graph
}

/// The executors of the vanilla shapes drawn so far.
#[derive(Default)]
pub struct VanillaGraphs {
    built: HashMap<Shape, Executor>,
}

impl VanillaGraphs {
    /// The executor of `shape`, built the first time it's drawn.
    pub fn get(&mut self, shape: Shape) -> Result<&mut Executor, String> {
        Ok(match self.built.entry(shape) {
            Entry::Occupied(built) => built.into_mut(),
            Entry::Vacant(slot) => slot.insert(Executor::new(graph(shape), &mode)?),
        })
    }
}

#[cfg(test)]
mod tests {
    use pomme_shader::graph::{LoadOp, StoreOp, Use, compile};

    use super::super::plan::{From, Plan, Transition, plan};
    use super::*;

    fn planned(shape: Shape) -> (FrameGraph, Plan) {
        let graph = graph(shape);
        let compiled =
            compile(&graph).unwrap_or_else(|d| panic!("{shape:?} doesn't compile: {d:?}"));
        let plan = plan(&graph, &compiled, &mode).expect("the vanilla passes are known");
        (graph, plan)
    }

    fn id(graph: &FrameGraph, name: &str) -> ResourceId {
        ResourceId(
            graph
                .resources
                .iter()
                .position(|r| r.name == name)
                .expect("the graph has it") as u32,
        )
    }

    /// The passes that begin a render pass, or draw in one they don't begin.
    fn names(graph: &FrameGraph, plan: &Plan, opens: bool) -> Vec<String> {
        plan.passes
            .iter()
            .filter(|p| p.opens == opens && p.mode == EngineMode::Render)
            .map(|p| graph.passes[p.compiled].name.clone())
            .collect()
    }

    #[test]
    fn every_shape_builds() {
        for bits in 0..64u32 {
            let bit = |n: u32| bits & (1 << n) != 0;
            let shape = Shape {
                world: bit(0),
                pack: bit(1),
                distant: bit(2),
                outline: bit(3),
                post: bit(4),
                blur: bit(5),
            };
            let (graph, plan) = planned(shape);
            assert_eq!(plan.passes.len(), graph.passes.len(), "{shape:?}");
            Executor::new(graph, &mode).expect("the vanilla graph is engine work only");
        }
    }

    /// Without distant terrain, outlines, post effects or a blur, the whole
    /// world frame is one render pass, cleared once and stored, with no
    /// barrier inside it.
    #[test]
    fn a_plain_world_frame_is_one_render_pass() {
        let (graph, plan) = planned(Shape {
            world: true,
            ..Shape::default()
        });
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(names(&graph, &plan, true), ["sky"]);
        let group = &plan.groups[0];
        assert!(matches!(group.color[0].load, LoadOp::Clear(_)));
        assert_eq!(
            group.depth.map(|d| d.load),
            Some(LoadOp::Clear(ClearValue::Depth(1.0)))
        );
        assert_eq!(group.color[0].store, StoreOp::Store);
        let sky = plan
            .passes
            .iter()
            .position(|p| p.opens)
            .expect("sky opens it");
        assert!(
            plan.passes[sky + 1..]
                .iter()
                .all(|p| p.transitions.is_empty())
        );
        assert!(
            plan.engine_final
                .contains(&(id(&graph, SWAPCHAIN), Use::ColorAttachment))
        );
    }

    /// Distant terrain ends the frame's render pass, samples the depth, and
    /// the composite reopens it keeping both color and depth.
    #[test]
    fn distant_terrain_samples_the_depth_between_two_render_passes() {
        let (graph, plan) = planned(Shape {
            world: true,
            distant: true,
            ..Shape::default()
        });
        assert_eq!(names(&graph, &plan, true), ["sky", "distant_composite"]);
        let depth = id(&graph, DEPTH);
        let at = |name: &str| {
            plan.passes
                .iter()
                .find(|p| graph.passes[p.compiled].name == name)
                .expect("the pass runs")
        };
        assert!(at("distant").transitions.contains(&Transition {
            access: Access::whole(depth),
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
        let composite = at("distant_composite");
        assert!(composite.transitions.contains(&Transition {
            access: Access::whole(depth),
            from: From::Use(Use::DepthRead),
            to: Use::DepthAttachment,
        }));
        assert!(composite.transitions.contains(&Transition {
            access: Access::whole(id(&graph, DISTANT_COLOR)),
            from: From::Use(Use::ColorAttachment),
            to: Use::ShaderRead,
        }));
        let group = &plan.groups[composite.group.expect("it draws")];
        assert_eq!(group.color[0].load, LoadOp::Keep);
        assert_eq!(group.depth.map(|d| d.load), Some(LoadOp::Keep));
    }

    /// A post effect ends the frame's render pass and copies the frame in
    /// its attachment use, with no transition around it; the composite
    /// reopens the frame with its depth cleared.
    #[test]
    fn post_effects_work_between_render_passes() {
        let (graph, plan) = planned(Shape {
            world: true,
            post: true,
            ..Shape::default()
        });
        let post = plan
            .passes
            .iter()
            .find(|p| graph.passes[p.compiled].name == "post")
            .expect("the effect runs");
        assert_eq!(post.mode, EngineMode::Commands);
        assert!(post.transitions.is_empty(), "{:?}", post.transitions);
        assert_eq!(names(&graph, &plan, true), ["sky", "post_composite"]);
        let composite = &plan.groups[1];
        assert_eq!(composite.color[0].load, LoadOp::Keep);
        assert!(matches!(
            composite.depth.map(|d| d.load),
            Some(LoadOp::Clear(ClearValue::Depth(_)))
        ));
    }

    /// A shader pack draws its passes outside the frame's render pass, which
    /// its `final` then opens.
    #[test]
    fn a_shader_pack_replaces_the_world_passes() {
        let (graph, plan) = planned(Shape {
            world: true,
            pack: true,
            ..Shape::default()
        });
        assert_eq!(names(&graph, &plan, true), ["pack_final"]);
        assert_eq!(names(&graph, &plan, false), ["hand", "gui"]);
    }

    #[test]
    fn the_menu_blur_splits_the_gui() {
        let (graph, plan) = planned(Shape {
            blur: true,
            ..Shape::default()
        });
        assert_eq!(names(&graph, &plan, true), ["panorama", "gui"]);
        assert_eq!(names(&graph, &plan, false), ["gui_back"]);
    }
}
