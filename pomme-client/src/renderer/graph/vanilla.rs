//! The vanilla frame as a graph of engine passes: the passes along the
//! frame's render pass boundaries, over the engine's own images, with the
//! accesses each makes, so the compiler derives the transitions and load and
//! store operations the frame needs. Optional passes change the graph's
//! shape; each shape is built once. A native shader pack's passes join the
//! world frame after the clouds ([`NativeGraphs`]).

use std::collections::HashMap;

use pomme_shader::ir::{
    Access, Binding, BindingSource, ClearValue, ColorTarget, DepthTarget, Format, FrameGraph,
    GeometryDraw, Lifetime, Load, Pass, PassKind, Resource, ResourceId, ResourceKind, ShaderId,
    ShaderModule, TextureDesc,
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
    /// A native shader pack's passes run after the world's.
    pub native: bool,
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
        Some(match name {
            "uploads" => Self::Uploads,
            "cull" => Self::Cull,
            "gui_items" => Self::GuiItems,
            "pack" => Self::Pack,
            "pack_final" => Self::PackFinal,
            "sky" => Self::Sky,
            "terrain" => Self::Terrain,
            "distant" => Self::Distant,
            "distant_composite" => Self::DistantComposite,
            "entities" => Self::Entities,
            "translucent" => Self::Translucent,
            "clouds" => Self::Clouds,
            "hand" => Self::Hand,
            "outline" => Self::Outline,
            "outline_composite" => Self::OutlineComposite,
            "post" => Self::Post,
            "post_composite" => Self::PostComposite,
            "panorama" => Self::Panorama,
            "gui_back" => Self::GuiBack,
            "blur" => Self::Blur,
            "gui" => Self::Gui,
            _ => return None,
        })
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
    /// Engine image `name`, added the first time. Only the frame's depth
    /// is the frame's alone: the swapchain image is presented, and distant
    /// terrain's image and depth keep what its passes drew for its composite.
    fn image(&mut self, name: &str, format: Format) -> ResourceId {
        if let Some(i) = self.graph.resources.iter().position(|r| r.name == name) {
            return ResourceId(i as u32);
        }
        self.graph.resources.push(Resource {
            name: name.to_owned(),
            kind: ResourceKind::Engine {
                name: name.to_owned(),
                desc: TextureDesc::screen(format),
            },
            lifetime: if name == DEPTH {
                Lifetime::Transient
            } else {
                Lifetime::External
            },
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
        let swapchain = self.image(SWAPCHAIN, Format::Swapchain);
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
        let swapchain = self.image(SWAPCHAIN, Format::Swapchain);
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

/// Appends a native pack's graph: its textures, shaders and passes, with
/// its engine images joined to the frame's of the same name.
fn append(b: &mut Builder, pack: &FrameGraph) -> Result<(), String> {
    let mut ids = Vec::new();
    for resource in &pack.resources {
        let id = match &resource.kind {
            ResourceKind::Engine { name, desc } if [SWAPCHAIN, DEPTH].contains(&name.as_str()) => {
                b.image(name, desc.format)
            }
            ResourceKind::Engine { name, .. } => {
                return Err(format!(
                    "the pack names engine image `{name}`, which the frame lacks"
                ));
            }
            ResourceKind::Texture(_) => {
                b.graph.resources.push(resource.clone());
                ResourceId(b.graph.resources.len() as u32 - 1)
            }
        };
        ids.push(id);
    }
    let shader = |id: ShaderId| ShaderId(id.0 + b.graph.shaders.len() as u32);
    let access = |a: Access| Access {
        resource: ids[a.resource.0 as usize],
        ..a
    };
    let passes: Vec<Pass> = pack
        .passes
        .iter()
        .map(|p| Pass {
            name: p.name.clone(),
            kind: match &p.kind {
                PassKind::Engine { name } => PassKind::Engine { name: name.clone() },
                PassKind::Fullscreen { vertex, fragment } => PassKind::Fullscreen {
                    vertex: shader(*vertex),
                    fragment: shader(*fragment),
                },
                PassKind::Compute {
                    shader: s,
                    dispatch,
                } => PassKind::Compute {
                    shader: shader(*s),
                    dispatch: dispatch.clone(),
                },
                PassKind::Copy { from, to } => PassKind::Copy {
                    from: access(*from),
                    to: access(*to),
                },
                PassKind::Geometry { draws } => PassKind::Geometry {
                    draws: draws
                        .iter()
                        .map(|d| GeometryDraw {
                            vertex: shader(d.vertex),
                            fragment: shader(d.fragment),
                            ..d.clone()
                        })
                        .collect(),
                },
            },
            reads: p.reads.iter().copied().map(access).collect(),
            writes: p.writes.iter().copied().map(access).collect(),
            color: p
                .color
                .iter()
                .map(|c| ColorTarget {
                    target: access(c.target),
                    ..c.clone()
                })
                .collect(),
            depth: p.depth.as_ref().map(|d| DepthTarget {
                target: access(d.target),
                ..d.clone()
            }),
        })
        .collect();
    // The shaders' bindings name the pack's resources too.
    let shaders: Vec<ShaderModule> = pack
        .shaders
        .iter()
        .map(|shader| ShaderModule {
            bindings: shader
                .bindings
                .iter()
                .map(|binding| Binding {
                    source: match &binding.source {
                        BindingSource::Sampled(a) => BindingSource::Sampled(access(*a)),
                        BindingSource::Storage(a) => BindingSource::Storage(access(*a)),
                        engine @ (BindingSource::Engine(_) | BindingSource::Draw(_)) => {
                            engine.clone()
                        }
                    },
                    ..binding.clone()
                })
                .collect(),
            ..shader.clone()
        })
        .collect();
    b.graph.shaders.extend(shaders);
    b.graph.passes.extend(passes);
    Ok(())
}

/// The vanilla frame of `shape`. The frame's color clears to the color the
/// swapchain's binding gives, the fog color in a world.
pub fn graph(shape: Shape) -> FrameGraph {
    with_native(shape, None).expect("only a pack's graph fails to join")
}

/// The vanilla frame of `shape` with `native`'s passes after the world's
/// if `shape.native`.
fn with_native(shape: Shape, native: Option<&FrameGraph>) -> Result<FrameGraph, String> {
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
            if shape.native
                && let Some(pack) = native
            {
                append(&mut b, pack)?;
                b.graph.label = format!("vanilla with {}", pack.label);
            }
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
    Ok(b.graph)
}

/// Every shape the vanilla frame can take, with world-only passes only in a
/// world.
fn shapes() -> impl Iterator<Item = Shape> {
    (0..64u32).filter_map(|bits| {
        let bit = |n: u32| bits & (1 << n) != 0;
        let shape = Shape {
            world: bit(0),
            pack: bit(1),
            distant: bit(2),
            outline: bit(3),
            post: bit(4),
            blur: bit(5),
            native: false,
        };
        let world_only = shape.pack || shape.distant || shape.outline || shape.post;
        (shape.world || !world_only).then_some(shape)
    })
}

/// The executor of every vanilla shape, built before any frame records.
#[derive(Default)]
pub struct VanillaGraphs {
    built: HashMap<Shape, Executor>,
}

impl VanillaGraphs {
    pub fn new() -> Result<Self, String> {
        let built = shapes()
            .map(|shape| {
                Executor::new(graph(shape), &mode)
                    .map(|executor| (shape, executor))
                    .map_err(|e| format!("vanilla frame {shape:?}: {e}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { built })
    }

    /// The executor of `shape`; a main menu frame ignores the world-only
    /// passes.
    pub fn get(&mut self, shape: Shape) -> Option<&mut Executor> {
        if shape.native {
            return None;
        }
        let shape = if shape.world {
            shape
        } else {
            Shape {
                blur: shape.blur,
                ..Shape::default()
            }
        };
        self.built.get_mut(&shape)
    }
}

/// The world frame of every shape with a native pack's passes, built when
/// the pack is activated. Each executor makes its GPU objects the first
/// time its shape draws.
pub struct NativeGraphs {
    built: HashMap<Shape, Executor>,
}

impl NativeGraphs {
    pub fn new(pack: &FrameGraph) -> Result<Self, String> {
        let built = shapes()
            .filter(|s| s.world && !s.pack)
            .map(|shape| {
                let shape = Shape {
                    native: true,
                    ..shape
                };
                let graph = with_native(shape, Some(pack))?;
                Executor::new(graph, &mode)
                    .map(|executor| (shape, executor))
                    .map_err(|e| format!("frame {shape:?} with the pack: {e}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { built })
    }

    pub fn get(&mut self, shape: Shape) -> Option<&mut Executor> {
        self.built.get_mut(&shape)
    }

    /// Drops every executor's bind groups, and its textures if `textures`.
    /// The GPU must be done with them.
    pub fn forget_views(&mut self, device: &crate::renderer::rhi::backend::Device, textures: bool) {
        for executor in self.built.values_mut() {
            executor.forget_views(device, textures);
        }
    }

    /// Makes every shape's pipelines ahead of its first frame (see
    /// [`Executor::make_pipelines`]).
    pub fn make_pipelines(
        &mut self,
        device: &crate::renderer::rhi::backend::Device,
        cache: Option<&crate::renderer::rhi::backend::PipelineCache>,
        engine: &dyn Fn(&str) -> Option<crate::renderer::rhi::backend::Format>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<(), String> {
        for (shape, executor) in &mut self.built {
            executor
                .make_pipelines(device, cache, engine, cancel)
                .map_err(|e| format!("frame {shape:?} with the pack: {e}"))?;
        }
        Ok(())
    }

    /// Frees every executor's GPU objects, which the GPU must be done with.
    pub fn destroy(&mut self, device: &crate::renderer::rhi::backend::Device) {
        for executor in self.built.values_mut() {
            executor.destroy(device);
        }
    }
}

#[cfg(test)]
mod tests {
    use pomme_shader::graph::{StoreOp, Use, compile};

    use super::super::plan::{From, Load, Plan, Transition, plan};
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
    fn names(plan: &Plan, opens: bool) -> Vec<&str> {
        plan.passes
            .iter()
            .filter(|p| p.group.is_some_and(|(_, o)| o == opens))
            .map(|p| p.name.as_str())
            .collect()
    }

    fn pass<'a>(plan: &'a Plan, name: &str) -> &'a super::super::plan::PassPlan {
        plan.passes
            .iter()
            .find(|p| p.name == name)
            .expect("the pass runs")
    }

    #[test]
    fn every_shape_builds() {
        let graphs = VanillaGraphs::new().expect("every vanilla shape builds");
        assert_eq!(graphs.built.len(), 34);
        for shape in shapes() {
            let (graph, plan) = planned(shape);
            assert_eq!(plan.passes.len(), graph.passes.len(), "{shape:?}");
        }
    }

    /// Without distant terrain, outlines, post effects or a blur, the whole
    /// world frame is one render pass, cleared once, with no barrier inside
    /// it. The depth isn't stored: nothing reads it after.
    #[test]
    fn a_plain_world_frame_is_one_render_pass() {
        let (graph, plan) = planned(Shape {
            world: true,
            ..Shape::default()
        });
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(names(&plan, true), ["sky"]);
        let group = &plan.groups[0];
        assert!(matches!(group.color[0].load, Load::Clear(_)));
        assert_eq!(group.depth.map(|d| d.load), Some(Load::Clear(1.0)));
        assert_eq!(group.color[0].store, StoreOp::Store);
        assert_eq!(group.depth.map(|d| d.store), Some(StoreOp::Discard));
        let sky = plan
            .passes
            .iter()
            .position(|p| p.name == "sky")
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

    /// Distant terrain ends the frame's render pass, which stores the depth
    /// for it to sample, and the composite reopens it keeping both color and
    /// depth.
    #[test]
    fn distant_terrain_samples_the_depth_between_two_render_passes() {
        let (graph, plan) = planned(Shape {
            world: true,
            distant: true,
            ..Shape::default()
        });
        assert_eq!(names(&plan, true), ["sky", "distant_composite"]);
        assert_eq!(plan.groups[0].depth.map(|d| d.store), Some(StoreOp::Store));
        let depth = id(&graph, DEPTH);
        assert!(pass(&plan, "distant").transitions.contains(&Transition {
            image: depth,
            mip: None,
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
        let composite = pass(&plan, "distant_composite");
        assert!(composite.transitions.contains(&Transition {
            image: depth,
            mip: None,
            from: From::Use(Use::DepthRead),
            to: Use::DepthAttachment,
        }));
        assert!(composite.transitions.contains(&Transition {
            image: id(&graph, DISTANT_COLOR),
            mip: None,
            from: From::Use(Use::ColorAttachment),
            to: Use::ShaderRead,
        }));
        assert!(composite.transitions.contains(&Transition {
            image: id(&graph, DISTANT_DEPTH),
            mip: None,
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
        let group = &plan.groups[composite.group.expect("it draws").0];
        assert_eq!(group.color[0].load, Load::Keep);
        assert_eq!(group.depth.map(|d| d.load), Some(Load::Keep));
    }

    /// Glowing outlines draw into their own image between the frame's render
    /// passes; their composite reopens the frame with its depth cleared.
    #[test]
    fn outlines_work_between_render_passes() {
        let (_, plan) = planned(Shape {
            world: true,
            outline: true,
            ..Shape::default()
        });
        assert_eq!(pass(&plan, "outline").mode, EngineMode::Commands);
        assert!(pass(&plan, "outline").transitions.is_empty());
        assert_eq!(names(&plan, true), ["sky", "outline_composite"]);
        let composite = &plan.groups[1];
        assert_eq!(composite.color[0].load, Load::Keep);
        assert_eq!(composite.depth.map(|d| d.load), Some(Load::Clear(1.0)));
    }

    /// A post effect ends the frame's render pass and copies the frame in
    /// its attachment use, with no transition around it; the composite
    /// reopens the frame with its depth cleared.
    #[test]
    fn post_effects_work_between_render_passes() {
        let (_, plan) = planned(Shape {
            world: true,
            post: true,
            ..Shape::default()
        });
        let post = pass(&plan, "post");
        assert_eq!(post.mode, EngineMode::Commands);
        assert!(post.transitions.is_empty(), "{:?}", post.transitions);
        assert_eq!(names(&plan, true), ["sky", "post_composite"]);
        let composite = &plan.groups[1];
        assert_eq!(composite.color[0].load, Load::Keep);
        assert_eq!(composite.depth.map(|d| d.load), Some(Load::Clear(1.0)));
    }

    /// A shader pack draws its passes outside the frame's render pass, which
    /// its `final` then opens.
    #[test]
    fn a_shader_pack_replaces_the_world_passes() {
        let (_, plan) = planned(Shape {
            world: true,
            pack: true,
            ..Shape::default()
        });
        assert_eq!(names(&plan, true), ["pack_final"]);
        assert_eq!(names(&plan, false), ["hand", "gui"]);
    }

    #[test]
    fn the_menu_blur_splits_the_gui() {
        let (_, plan) = planned(Shape {
            blur: true,
            ..Shape::default()
        });
        assert_eq!(names(&plan, true), ["panorama", "gui"]);
        assert_eq!(names(&plan, false), ["gui_back"]);
    }

    /// The fixture pack's passes run after the clouds: the world's render
    /// pass stores the depth they sample, the scene copy reads the frame,
    /// the present pass clears it, and the hand reopens it over the depth.
    #[test]
    fn a_native_pack_runs_after_the_world() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/ingame/fixtures/shaderpacks/pomme_native");
        let source = pomme_shader::source::FolderSource::open(&path).expect("the fixture opens");
        let pack = pomme_shader::native::build(&source).expect("the fixture builds");
        let mut graphs = NativeGraphs::new(&pack.graph).expect("every shape builds");
        assert_eq!(graphs.built.len(), 16);
        let shape = Shape {
            world: true,
            native: true,
            ..Shape::default()
        };
        assert!(graphs.get(shape).is_some());
        let graph = with_native(shape, Some(&pack.graph)).expect("the pack joins");
        let compiled = compile(&graph).expect("the frame compiles");
        let plan = plan(&graph, &compiled, &mode).expect("the frame plans");
        let order: Vec<&str> = plan.passes.iter().map(|p| p.name.as_str()).collect();
        let clouds = order.iter().position(|n| *n == "clouds").expect("clouds");
        assert_eq!(
            order[clouds + 1..clouds + 6],
            ["pomme:scene", "bright", "blur", "combine", "present"]
        );
        assert_eq!(plan.groups[0].depth.map(|d| d.store), Some(StoreOp::Store));
        let swapchain = id(&graph, SWAPCHAIN);
        assert!(
            pass(&plan, "pomme:scene")
                .transitions
                .contains(&Transition {
                    image: swapchain,
                    mip: None,
                    from: From::Use(Use::ColorAttachment),
                    to: Use::CopySrc,
                })
        );
        let present = &plan.groups[pass(&plan, "present").group.expect("it draws").0];
        assert!(matches!(present.color[0].load, Load::Clear(_)));
        assert!(pass(&plan, "hand").transitions.contains(&Transition {
            image: id(&graph, DEPTH),
            mip: None,
            from: From::Use(Use::DepthRead),
            to: Use::DepthAttachment,
        }));
        assert_eq!(names(&plan, true).last(), Some(&"hand"));
        // The shaders' bindings name the joined graph's resources.
        let present = graph
            .passes
            .iter()
            .find(|p| p.name == "present")
            .expect("present");
        let PassKind::Fullscreen { fragment, .. } = present.kind else {
            panic!("present is full-screen");
        };
        assert_eq!(
            graph.shader(fragment).bindings[1].source,
            BindingSource::Sampled(present.reads[0])
        );
    }

    /// The geometry fixture's passes draw in render passes of their own
    /// after the clouds; the one over `pomme:depth` reopens the stored
    /// depth as an attachment it only tests.
    #[test]
    fn native_geometry_passes_draw_after_the_world() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/ingame/fixtures/shaderpacks/pomme_geometry");
        let source = pomme_shader::source::FolderSource::open(&path).expect("the fixture opens");
        let pack = pomme_shader::native::build(&source).expect("the fixture builds");
        NativeGraphs::new(&pack.graph).expect("every shape builds");
        let shape = Shape {
            world: true,
            native: true,
            ..Shape::default()
        };
        let graph = with_native(shape, Some(&pack.graph)).expect("the pack joins");
        let compiled = compile(&graph).expect("the frame compiles");
        let plan = plan(&graph, &compiled, &mode).expect("the frame plans");
        let opens = names(&plan, true);
        for geometry in ["gbuffer", "mark"] {
            assert!(opens.contains(&geometry), "{geometry} opens {opens:?}");
            assert_eq!(pass(&plan, geometry).mode, EngineMode::Render);
        }
        // It draws into fewer targets than the G-buffer pass.
        assert!(opens.contains(&"translucent"));
        assert_eq!(plan.groups[0].depth.map(|d| d.store), Some(StoreOp::Store));
        let mark = &plan.groups[pass(&plan, "mark").group.expect("it draws").0];
        let depth = mark.depth.expect("it tests the depth");
        assert_eq!(depth.image, id(&graph, DEPTH));
        assert_eq!(depth.load, Load::Keep);
        assert!(pass(&plan, "light").transitions.contains(&Transition {
            image: id(&graph, DEPTH),
            mip: None,
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
    }

    #[test]
    fn pass_names_round_trip() {
        for shape in shapes() {
            for pass in graph(shape).passes {
                let parsed = VanillaPass::from_name(&pass.name).expect("a vanilla pass");
                assert_eq!(parsed.name(), pass.name);
            }
        }
    }
}
