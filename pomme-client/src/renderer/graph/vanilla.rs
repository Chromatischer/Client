//! The vanilla frame as a graph of engine passes: the passes along the
//! frame's render pass boundaries, over the engine's own images, with the
//! accesses each makes, so the compiler derives the transitions and load and
//! store operations the frame needs. Optional passes change the graph's
//! shape; each shape is built once. A native shader pack's passes join the
//! world frame after the clouds, and an Iris pack's take the place of the
//! world's ([`PackGraphs`]).

use std::collections::HashMap;

use pomme_shader::ir::{
    Access, Binding, BindingSource, ClearValue, ColorTarget, DepthTarget, Format, FrameGraph,
    GeometryDraw, Lifetime, Load, Pass, PassKind, Resource, ResourceId, ResourceKind, ShaderId,
    ShaderModule, TextureDesc,
};

use super::textures::{self, Textures};
use super::{EngineMode, Executor};
use crate::renderer::rhi::backend;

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
    /// An Iris pack draws the world.
    pub iris: bool,
    /// The Iris pack's shadow maps are an earlier frame's.
    pub kept_shadows: bool,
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
            | Self::Distant
            | Self::Outline
            | Self::Post
            | Self::Blur => EngineMode::Commands,
            _ => EngineMode::Render,
        }
    }
}

/// The engine passes of an Iris pack's graph are named `iris:...`.
pub const IRIS: &str = "iris:";

/// How the frame's engine passes record. An Iris pack's draw into the
/// render pass the executor opens, but for the sky: its pass names what two
/// programs draw into and read, and each run of draws one program takes is
/// a render pass over that program's buffers alone.
pub fn mode(name: &str) -> Option<EngineMode> {
    match name.strip_prefix(IRIS) {
        Some("sky") => Some(EngineMode::Commands),
        Some(_) => Some(EngineMode::Render),
        None => VanillaPass::from_name(name).map(VanillaPass::mode),
    }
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

/// Appends a pack's graph: its textures, shaders and passes, with
/// its engine images joined to the frame's of the same name.
fn append(b: &mut Builder, pack: &FrameGraph) -> Result<(), String> {
    b.graph.voxels = pack.voxels;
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
                let mut resource = resource.clone();
                // The history it is the last frame of came before it.
                if let Lifetime::Previous(of) = &mut resource.lifetime {
                    *of = *ids
                        .get(of.0 as usize)
                        .ok_or_else(|| format!("`{}` has no history", resource.name))?;
                }
                b.graph.resources.push(resource);
                ResourceId(b.graph.resources.len() as u32 - 1)
            }
        };
        ids.push(id);
    }
    b.graph.exchanges = (pack.exchanges.iter())
        .map(|pair| pair.map(|id| ids[id.0 as usize]))
        .collect();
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
    with_pack(shape, None).expect("only a pack's graph fails to join")
}

/// The vanilla frame of `shape` with `pack`'s passes in the place of the
/// world's if `shape.iris`, or after them if `shape.native`.
fn with_pack(shape: Shape, pack: Option<&FrameGraph>) -> Result<FrameGraph, String> {
    use VanillaPass as P;
    let mut b = Builder::default();
    b.graph.label = match pack {
        Some(pack) => format!("vanilla with {}", pack.label),
        None => "vanilla".to_owned(),
    };
    b.pass(P::Uploads);
    if shape.world {
        b.pass(P::Cull);
    }
    b.pass(P::GuiItems);
    if shape.world {
        // Nothing before the hand draws the frame's depth under an Iris
        // pack, which has its own.
        let mut hand_depth = KEEP;
        if let Some(pack) = pack.filter(|_| shape.iris) {
            append(&mut b, pack)?;
            hand_depth = CLEAR_DEPTH;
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
            if let Some(pack) = pack.filter(|_| shape.native) {
                append(&mut b, pack)?;
            }
        }
        b.draw(P::Hand, KEEP, hand_depth);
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
    (0..32u32).filter_map(|bits| {
        let bit = |n: u32| bits & (1 << n) != 0;
        let shape = Shape {
            world: bit(0),
            distant: bit(1),
            outline: bit(2),
            post: bit(3),
            blur: bit(4),
            ..Shape::default()
        };
        let world_only = shape.distant || shape.outline || shape.post;
        (shape.world || !world_only).then_some(shape)
    })
}

/// The executor of every vanilla shape, built before any frame records.
#[derive(Default)]
pub struct VanillaGraphs {
    built: HashMap<Shape, Executor>,
    /// The vanilla graphs own none.
    textures: Textures,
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
        Ok(Self {
            built,
            textures: Textures::default(),
        })
    }

    /// The executor of `shape`, and the textures it records over; a main
    /// menu frame ignores the world-only passes.
    pub fn get(&mut self, shape: Shape) -> Option<(&mut Executor, &mut Textures)> {
        let shape = if shape.world {
            shape
        } else {
            Shape {
                blur: shape.blur,
                ..Shape::default()
            }
        };
        let executor = self.built.get_mut(&shape)?;
        Some((executor, &mut self.textures))
    }
}

/// The executor of each of `shapes` with `pack`'s passes.
fn executors(
    pack: &FrameGraph,
    shapes: impl Iterator<Item = Shape>,
) -> Result<HashMap<Shape, Executor>, String> {
    shapes
        .map(|shape| {
            let graph = with_pack(shape, Some(pack))?;
            Executor::new(graph, &mode)
                .map(|executor| (shape, executor))
                .map_err(|e| format!("frame {shape:?} with the pack: {e}"))
        })
        .collect()
}

/// The world frame of every shape with a pack's passes, built when the pack
/// is activated, over one set of the pack's textures. Each executor makes
/// its GPU objects the first time its shape draws.
pub struct PackGraphs {
    /// The pack's own graph, before it joins the frame.
    pack: FrameGraph,
    built: HashMap<Shape, Executor>,
    textures: Textures,
}

impl PackGraphs {
    /// The frames of a native pack, whose passes run after the world's. Its
    /// textures are refused if the free GPU memory doesn't fit them.
    pub fn native(pack: FrameGraph) -> Result<Self, String> {
        let shapes = shapes().filter(|s| s.world).map(|shape| Shape {
            native: true,
            ..shape
        });
        Self::new(pack, shapes, Textures::within_budget())
    }

    /// The frames of an Iris pack, which draws the world itself, with no
    /// distant terrain, and those that keep its shadow maps as an earlier
    /// one drew them, `kept_shadows`. Its textures are tried whatever the
    /// memory budget says, which counts other programs' memory the driver may
    /// move out.
    pub fn iris(pack: FrameGraph, kept_shadows: Option<&FrameGraph>) -> Result<Self, String> {
        let shapes = || {
            shapes()
                .filter(|s| s.world && !s.distant)
                .map(|shape| Shape {
                    iris: true,
                    ..shape
                })
        };
        let mut this = Self::new(pack, shapes(), Textures::default())?;
        if let Some(kept) = kept_shadows {
            let shapes = shapes().map(|shape| Shape {
                kept_shadows: true,
                ..shape
            });
            this.built.extend(executors(kept, shapes)?);
        }
        Ok(this)
    }

    fn new(
        pack: FrameGraph,
        shapes: impl Iterator<Item = Shape>,
        textures: Textures,
    ) -> Result<Self, String> {
        Ok(Self {
            built: executors(&pack, shapes)?,
            pack,
            textures,
        })
    }

    /// The [`Textures::epoch`] of the pack's textures, if they are made for
    /// frame size `size` and a frame may keep the shadow maps among them.
    pub fn shadow_epoch(&self, size: [u32; 2]) -> Option<u64> {
        let keeps = self.built.keys().any(|shape| shape.kept_shadows);
        keeps.then(|| self.textures.epoch(size, size)).flatten()
    }

    /// The pack's own graph, before it joins the frame.
    pub fn pack(&self) -> &FrameGraph {
        &self.pack
    }

    /// The executor of `shape`, and the textures it records over.
    pub fn get(&mut self, shape: Shape) -> Option<(&mut Executor, &mut Textures)> {
        let executor = self.built.get_mut(&shape)?;
        Some((executor, &mut self.textures))
    }

    /// Whether the device can use the pack's textures as the pack does, and
    /// make its fixed-size ones. Check it before making pipelines that draw
    /// into them, which would fail outright.
    pub fn check_textures(&self, device: &backend::Device) -> Result<(), String> {
        textures::check(device, &self.pack)
    }

    /// Whether the pack's textures can be made at frame size `size`.
    pub fn fits(&self, device: &backend::Device, size: [u32; 2]) -> bool {
        textures::fits(device, &self.pack, size, size)
    }

    /// The swapchain was made again, its depth with it, and `resized`: drops
    /// what names the old views, and the textures of the old size. The GPU
    /// must be done with them.
    pub fn swapchain_recreated(&mut self, device: &backend::Device, resized: bool) {
        for executor in self.built.values_mut() {
            executor.forget_groups(device);
        }
        if resized {
            self.textures.clear(device);
        }
    }

    /// Whether a frame of size `size` has the pack's textures to make, or
    /// `window` bytes of its voxel window, and the free GPU memory doesn't
    /// fit them.
    pub fn short_of_memory(
        &self,
        device: &backend::Device,
        size: [u32; 2],
        window: Option<u64>,
    ) -> bool {
        self.textures
            .short_of_memory(device, &self.pack, size, size, window)
    }

    /// Forgets what the pack's textures keep between frames, which the GPU
    /// must be done with.
    pub fn reset(&mut self) {
        self.textures.reset();
    }

    pub fn has_textures(&self) -> bool {
        !self.textures.is_empty()
    }

    /// Frees the pack's textures, which the GPU must be done with; its next
    /// frame makes them again, their contents lost.
    pub fn free_textures(&mut self, device: &backend::Device) {
        for executor in self.built.values_mut() {
            executor.forget_groups(device);
        }
        self.textures.clear(device);
    }

    /// Makes every shape's pipelines ahead of its first frame (see
    /// [`Executor::make_pipelines`]).
    pub fn make_pipelines(
        &mut self,
        device: &backend::Device,
        cache: Option<&backend::PipelineCache>,
        engine: &dyn Fn(&str) -> Option<backend::Format>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<(), String> {
        for (shape, executor) in &mut self.built {
            executor
                .make_pipelines(device, cache, engine, cancel)
                .map_err(|e| format!("frame {shape:?} with the pack: {e}"))?;
        }
        Ok(())
    }

    /// Frees the pack's GPU objects, which the GPU must be done with.
    pub fn destroy(&mut self, device: &backend::Device) {
        for executor in self.built.values_mut() {
            executor.destroy(device);
        }
        self.textures.clear(device);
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
        assert_eq!(graphs.built.len(), 18);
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
            layer: None,
            from: From::Use(Use::DepthAttachment),
            to: Use::DepthRead,
        }));
        let composite = pass(&plan, "distant_composite");
        assert!(composite.transitions.contains(&Transition {
            image: depth,
            mip: None,
            layer: None,
            from: From::Use(Use::DepthRead),
            to: Use::DepthAttachment,
        }));
        assert!(composite.transitions.contains(&Transition {
            image: id(&graph, DISTANT_COLOR),
            mip: None,
            layer: None,
            from: From::Use(Use::ColorAttachment),
            to: Use::ShaderRead,
        }));
        assert!(composite.transitions.contains(&Transition {
            image: id(&graph, DISTANT_DEPTH),
            mip: None,
            layer: None,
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

    fn iris_fixture() -> FrameGraph {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/ingame/fixtures/shaderpacks/pomme_test");
        let pack = pomme_shader::iris::ShaderPack::open(&path).expect("the fixture opens");
        pomme_shader::iris::lower::lower(&pack, "minecraft:overworld")
            .unwrap_or_else(|d| panic!("{d:?}"))
            .graph
    }

    /// Past the memory budget, a native pack is refused and an Iris pack
    /// still tried.
    #[test]
    fn only_a_native_pack_is_refused_over_the_memory_budget() {
        let pack = iris_fixture();
        let checked = |graphs: Result<PackGraphs, String>| {
            let graphs = graphs.expect("every shape builds");
            let spent = backend::MemoryBudget {
                budget: 1 << 30,
                usage: 1 << 30,
            };
            let memory = Some((spent, backend::DeviceSpace::default()));
            let size = [1920, 1080];
            graphs
                .textures
                .check_budget(&graphs.pack, size, size, memory)
        };
        assert_eq!(checked(PackGraphs::iris(pack.clone(), None)), Ok(()));
        // The same textures, so they are past the budget.
        let refused = checked(PackGraphs::native(pack)).expect_err("they don't fit");
        assert!(refused.contains("0 MB are free"), "{refused}");
    }

    /// An Iris pack's passes take the world's place in every shape: its
    /// `final` clears and draws the frame, and the hand opens it again over
    /// a depth nothing drew. The sky records its own render passes.
    #[test]
    fn an_iris_pack_draws_the_world() {
        let pack = iris_fixture();
        let graphs = PackGraphs::iris(pack.clone(), None).expect("every shape builds");
        assert_eq!(graphs.built.len(), 8);
        let shape = Shape {
            world: true,
            iris: true,
            ..Shape::default()
        };
        let graph = with_pack(shape, Some(&pack)).expect("the pack joins");
        let compiled = compile(&graph).expect("the frame compiles");
        let plan = plan(&graph, &compiled, &mode).expect("the frame plans");
        let order: Vec<&str> = plan.passes.iter().map(|p| p.name.as_str()).collect();
        let first: Vec<&str> = order.iter().copied().take(4).collect();
        let clear = "clear colortex0, depthtex0";
        assert_eq!(first, ["uploads", "cull", "gui_items", clear]);
        assert_eq!(order[order.len() - 3..], ["final", "hand", "gui"]);

        let sky = pass(&plan, "sky (gbuffers_skybasic, gbuffers_skytextured)");
        assert_eq!(sky.mode, EngineMode::Commands);
        let targets: Vec<Use> = sky.transitions.iter().map(|t| t.to).collect();
        assert!(targets.iter().all(|u| *u != Use::Undefined), "{targets:?}");
        assert!(!order.contains(&"copy depthtex1"), "nothing reads it");
        let last = &plan.groups[pass(&plan, "final").group.expect("it draws").0];
        assert!(matches!(last.color[0].load, Load::Clear(_)));
        assert_eq!(last.depth, None);
        let hand = &plan.groups[pass(&plan, "hand").group.expect("it draws").0];
        assert_eq!(hand.color[0].load, Load::Keep);
        assert_eq!(hand.depth.map(|d| d.load), Some(Load::Clear(1.0)));
    }

    /// The history fixture's last frames follow their history textures into
    /// every shape, whose graphs number resources differently, and are read
    /// from whatever use the frame before left them in.
    #[test]
    fn history_joins_every_shape() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/ingame/fixtures/shaderpacks/pomme_history");
        let source = pomme_shader::source::FolderSource::open(&path).expect("the fixture opens");
        let pack = pomme_shader::native::build(&source)
            .expect("the fixture builds")
            .graph;
        PackGraphs::native(pack.clone()).expect("every shape builds");
        for distant in [false, true] {
            let shape = Shape {
                world: true,
                native: true,
                distant,
                ..Shape::default()
            };
            let graph = with_pack(shape, Some(&pack)).expect("the pack joins");
            let previous = id(&graph, "average.previous");
            assert_eq!(
                graph.resource(previous).lifetime,
                Lifetime::Previous(id(&graph, "average"))
            );
            let compiled = compile(&graph).expect("the frame compiles");
            let plan = plan(&graph, &compiled, &mode).expect("the frame plans");
            assert!(pass(&plan, "accumulate").transitions.contains(&Transition {
                image: previous,
                mip: None,
                layer: None,
                from: From::Entry,
                to: Use::ShaderRead,
            }));
            // The strip keeps the columns this frame doesn't write.
            let strip = id(&graph, "strip");
            assert!(
                plan.owned_final
                    .iter()
                    .any(|(part, usage)| (part.resource, *usage) == (strip, Use::ShaderRead))
            );
        }
    }

    /// Every shape a pack draws keeps the pack's textures at the same
    /// places, so they share them.
    #[test]
    fn a_packs_textures_have_one_place_in_every_shape() {
        let pack = iris_fixture();
        let names = |graph: &FrameGraph| -> Vec<String> {
            graph
                .resources
                .iter()
                .zip(super::super::owned_places(graph))
                .filter_map(|(r, place)| place.map(|_| r.name.clone()))
                .collect()
        };
        for shape in shapes().filter(|s| s.world) {
            let shape = Shape {
                iris: true,
                ..shape
            };
            let graph = with_pack(shape, Some(&pack)).expect("the pack joins");
            assert_eq!(names(&graph), names(&pack), "{shape:?}");
        }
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
        let mut graphs = PackGraphs::native(pack.graph.clone()).expect("every shape builds");
        assert_eq!(graphs.built.len(), 16);
        let shape = Shape {
            world: true,
            native: true,
            ..Shape::default()
        };
        assert!(graphs.get(shape).is_some());
        let graph = with_pack(shape, Some(&pack.graph)).expect("the pack joins");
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
                    layer: None,
                    from: From::Use(Use::ColorAttachment),
                    to: Use::CopySrc,
                })
        );
        let present = &plan.groups[pass(&plan, "present").group.expect("it draws").0];
        assert!(matches!(present.color[0].load, Load::Clear(_)));
        assert!(pass(&plan, "hand").transitions.contains(&Transition {
            image: id(&graph, DEPTH),
            mip: None,
            layer: None,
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
        PackGraphs::native(pack.graph.clone()).expect("every shape builds");
        let shape = Shape {
            world: true,
            native: true,
            ..Shape::default()
        };
        let graph = with_pack(shape, Some(&pack.graph)).expect("the pack joins");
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
            layer: None,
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
