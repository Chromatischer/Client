//! Debug tools on a native pack's frame: passes bypassed, and one resource
//! shown in place of what the pack presents, as it stands before the
//! present pass or after a pass asked for.
//!
//! A bypassed pass draws, dispatches or copies nothing; its transitions and
//! clears still happen, so the graph stays valid: a texture it draws into
//! holds its clear or what earlier passes drew, one it writes or copies
//! into holds what it last held. The view copies the resource into an
//! image of its own between two passes, moving the one mip it samples out
//! of the use the plan left it in and back, and draws that image where the
//! present pass would draw the pack's. It samples a 2D texture, so an array
//! isn't shown.

use std::collections::BTreeSet;

use pomme_shader::graph::Use;
use pomme_shader::ir::{Dimension, FrameGraph, Resource, ResourceId, ResourceKind};

use super::gpu::ShaderFrame;
use super::plan::{Plan, Step};
use super::textures::{Textures, mip_count};
use super::vanilla::DEPTH;
use super::{Image, texture_use};
use crate::renderer::rhi::{self, backend};
use crate::renderer::{MAX_FRAMES_IN_FLIGHT, shader};

/// The pass that ends a native pack, which the view draws in place of.
pub const PRESENT: &str = "present";
/// The name the view's own copy is timed under.
pub const VIEW: &str = "pomme:view";
/// The distance a depth shows white at, in blocks.
pub const DEPTH_WHITE: f32 = 64.0;

/// The part of a color a view shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "test-harness",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum Channel {
    #[default]
    Rgb,
    R,
    G,
    B,
    A,
}

impl Channel {
    pub const ALL: [Self; 5] = [Self::Rgb, Self::R, Self::G, Self::B, Self::A];

    pub fn name(self) -> &'static str {
        match self {
            Self::Rgb => "rgb",
            Self::R => "r",
            Self::G => "g",
            Self::B => "b",
            Self::A => "a",
        }
    }
}

/// A resource view as asked for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViewRequest {
    /// The resource, by its name in the pack; `pomme:depth` for vanilla's
    /// depth.
    pub resource: String,
    pub mip: u32,
    pub channel: Channel,
    /// The pass after which it is shown; `None` shows what the present pass
    /// would find.
    pub after: Option<String>,
}

/// What the view showed last frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Shown {
    pub format: &'static str,
    /// The mip's size, and how many the texture has.
    pub size: [u32; 2],
    pub mips: u32,
    pub depth: bool,
    /// The pass it stands after, if one was asked for: that one, or the
    /// last that shares its render pass.
    pub after: Option<String>,
}

/// A resource a view can show.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Viewable {
    pub name: String,
    pub mips: u32,
}

/// The tools' settings and the view's GPU objects.
#[derive(Default)]
pub struct Tools {
    /// The passes bypassed, by name; names the pack lacks do nothing, so
    /// the set outlives an edit that removes one for a while.
    bypass: BTreeSet<String>,
    view: Option<ViewRequest>,
    shown: Option<Result<Shown, String>>,
    gpu: Option<ViewGpu>,
}

/// This frame's view, resolved before the frame records.
pub(super) struct Target {
    /// The planned pass it is copied after.
    pub after: usize,
    transition: Option<backend::TextureTransition>,
    source: backend::BindGroup,
    copy: backend::BindGroup,
    push: Push,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    output: [f32; 2],
    channel: u32,
    white: f32,
    near: f32,
    far: f32,
}

const PUSH: rhi::PushConstants = rhi::PushConstants {
    visibility: rhi::ShaderStages::FRAGMENT,
    size: size_of::<Push>() as u32,
};

const IMAGE_FORMAT: rhi::TextureFormat = rhi::TextureFormat::Rgba8Unorm;

impl Tools {
    pub fn bypass(&self) -> &BTreeSet<String> {
        &self.bypass
    }

    pub fn set_bypass(&mut self, bypass: BTreeSet<String>) {
        self.bypass = bypass;
    }

    pub fn view(&self) -> Option<&ViewRequest> {
        self.view.as_ref()
    }

    /// Shows a resource, or the pack's own frame with `None`, which waits
    /// for the GPU and frees what the view used.
    pub fn set_view(&mut self, device: &backend::Device, view: Option<ViewRequest>) {
        self.request(view);
        if self.view.is_none()
            && let Some(gpu) = self.gpu.take()
        {
            device.wait_idle();
            gpu.destroy(device);
        }
    }

    /// What was shown of another view says nothing about `view`.
    fn request(&mut self, view: Option<ViewRequest>) {
        if self.view != view {
            self.shown = None;
            self.view = view;
        }
    }

    /// What the view showed last frame, or why it showed nothing.
    pub fn shown(&self) -> Option<&Result<Shown, String>> {
        self.shown.as_ref()
    }

    /// Whether a view is on, so render passes keep what the graph would
    /// discard.
    pub(super) fn keeps(&self) -> bool {
        self.view.is_some()
    }

    pub(super) fn skips(&self, name: &str, step: &Step) -> bool {
        !matches!(step, Step::Engine(_)) && can_bypass(name) && self.bypass.contains(name)
    }

    /// Finds what this frame's view copies and makes what it needs, before
    /// the frame records; a view that can't be shown leaves its reason in
    /// [`Self::shown`] and the frame as the pack draws it.
    pub(super) fn prepare(
        &mut self,
        device: &backend::Device,
        graph: &FrameGraph,
        plan: &Plan,
        images: &[Image],
        textures: &Textures,
        frame: &ShaderFrame,
    ) -> Option<Target> {
        let request = self.view.clone()?;
        let entry = |image: ResourceId, mip| {
            let (place, ..) = images[image.0 as usize].owned?;
            Some(textures.entry(place, mip, 0))
        };
        let target = resolve(graph, plan, &request, images, &entry).and_then(|found| {
            let swapchain = swapchain_format(graph, images)?;
            let view = match &mut self.gpu {
                Some(view) => view,
                None => self.gpu.insert(ViewGpu::new(device)),
            };
            view.target(device, images, textures, frame, swapchain, &request, found)
        });
        match target {
            Ok((target, shown)) => {
                self.shown = Some(Ok(shown));
                Some(target)
            }
            Err(e) => {
                self.shown = Some(Err(e));
                None
            }
        }
    }

    /// Copies the resource into the view's image; no render pass is open.
    pub(super) fn copy(
        &mut self,
        device: &backend::Device,
        encoder: &backend::CommandEncoder,
        target: &Target,
    ) {
        if let Some(gpu) = &mut self.gpu {
            gpu.copy(device, encoder, target);
        }
    }

    /// Draws the view's image into the open render pass, the present
    /// pass's.
    pub(super) fn present(&self, render: &mut backend::RenderPassEncoder, target: &Target) {
        if let Some(gpu) = &self.gpu
            && let Some((_, pipeline)) = &gpu.present
        {
            let push = Push {
                channel: 0,
                white: 0.0,
                ..target.push
            };
            render.set_pipeline(pipeline);
            render.set_bind_group(0, target.copy);
            render.set_push_constants(PUSH.visibility, 0, bytemuck::bytes_of(&push));
            render.draw(3, 1, 0, 0);
        }
    }

    /// Turns every tool off and frees what they made, which the GPU must be
    /// done with.
    pub fn destroy(&mut self, device: &backend::Device) {
        if let Some(gpu) = std::mem::take(self).gpu {
            gpu.destroy(device);
        }
    }
}

/// Whether the tools can bypass pass `name`: the engine's own part of a
/// pack's frame and the present pass always run.
fn can_bypass(name: &str) -> bool {
    name != PRESENT && !name.starts_with("pomme")
}

/// The passes of `pack`, a pack's own graph, that can be bypassed.
pub fn bypassable(pack: &FrameGraph) -> Vec<String> {
    let names = pack.passes.iter().map(|p| &p.name);
    names.filter(|name| can_bypass(name)).cloned().collect()
}

/// The resources of `pack`, a pack's own graph, that a view can show.
pub fn viewable(pack: &FrameGraph) -> Vec<Viewable> {
    let owned = pack.resources.iter().filter_map(|r| match &r.kind {
        ResourceKind::Texture(desc) if desc.dimension == Dimension::D2 => Some(Viewable {
            name: r.name.clone(),
            // A full chain has a fixed size, whatever the frame's.
            mips: mip_count(desc.mips, desc.size.resolve([1, 1], [1, 1])),
        }),
        ResourceKind::Texture(_) | ResourceKind::Engine { .. } => None,
    });
    let depth = Viewable {
        name: pomme_shader::native::DEPTH.to_owned(),
        mips: 1,
    };
    owned.chain([depth]).collect()
}

/// The name a view knows `resource` by: its own if the graph owns it, the
/// catalog's for vanilla's depth. The frame's image can't be sampled, and
/// distant terrain's belong to its own passes.
fn view_name(resource: &Resource) -> Option<&str> {
    match &resource.kind {
        ResourceKind::Texture(_) => Some(&resource.name),
        ResourceKind::Engine { name, .. } if name == DEPTH => Some(pomme_shader::native::DEPTH),
        ResourceKind::Engine { .. } => None,
    }
}

/// A view found in a frame's graph.
#[derive(Debug, PartialEq)]
struct Found {
    image: ResourceId,
    mip: u32,
    /// The planned pass to copy it after, and the use it is in there.
    after: usize,
    current: Use,
    shown: Shown,
}

/// Finds what `request` shows; `entry` gives the use a mip of a graph-owned
/// texture starts the frame in.
fn resolve(
    graph: &FrameGraph,
    plan: &Plan,
    request: &ViewRequest,
    images: &[Image],
    entry: &dyn Fn(ResourceId, u32) -> Option<Use>,
) -> Result<Found, String> {
    let name = &request.resource;
    let index = graph
        .resources
        .iter()
        .position(|r| view_name(r) == Some(name))
        .ok_or_else(|| format!("the frame has no resource `{name}`"))?;
    let image = ResourceId(index as u32);
    let (ResourceKind::Texture(desc) | ResourceKind::Engine { desc, .. }) =
        &graph.resources[index].kind;
    if desc.dimension != Dimension::D2 {
        return Err(format!(
            "`{name}` has layers, which the view can't show; draw one with a pass that reads it"
        ));
    }
    // An engine image has one.
    let mips = images[index].owned.map_or(1, |(_, mips, _)| mips);
    if request.mip >= mips {
        return Err(format!(
            "`{name}` has no mip {}; it has {mips}",
            request.mip
        ));
    }
    let after = copy_after(plan, request.after.as_deref())?;
    let current = use_after(plan, after, image, request.mip)
        .or_else(|| {
            // It holds the last frame's contents before any pass uses it.
            let kept = !graph.resources[index].lifetime.starts_undefined();
            kept.then(|| entry(image, request.mip)).flatten()
        })
        .ok_or_else(|| {
            format!(
                "nothing has written `{name}` yet after pass `{}`",
                plan.passes[after].name
            )
        })?;
    Ok(Found {
        image,
        mip: request.mip,
        after,
        current,
        shown: Shown {
            format: desc.format.name(),
            size: super::mip_extent(images, image, request.mip),
            mips,
            depth: desc.format.is_depth(),
            after: request
                .after
                .is_some()
                .then(|| plan.passes[after].name.clone()),
        },
    })
}

/// The planned pass a view is copied after: the last that shares pass
/// `name`'s render pass, which can't be left before it ends, or the last
/// before the present pass.
fn copy_after(plan: &Plan, name: Option<&str>) -> Result<usize, String> {
    let present = plan
        .passes
        .iter()
        .position(|p| p.name == PRESENT && !matches!(p.step, Step::Engine(_)))
        .filter(|at| *at > 0)
        .ok_or("the frame has no present pass")?;
    let Some(name) = name else {
        return Ok(present - 1);
    };
    let before = &plan.passes[..present];
    // A pack's pass may be named as one of the engine's.
    let at = before
        .iter()
        .position(|p| p.name == name && !matches!(p.step, Step::Engine(_)))
        .or_else(|| before.iter().position(|p| p.name == name))
        .ok_or_else(|| format!("no pass `{name}` runs before the present pass"))?;
    let shares = |p: &&super::plan::PassPlan| {
        let group = |p: &super::plan::PassPlan| p.group.map(|(group, _)| group);
        group(p).is_some() && group(p) == group(&before[at])
    };
    Ok(at + before[at + 1..].iter().take_while(shares).count())
}

/// The use mip `mip` of `image` is in after planned pass `last`, if any
/// pass up to there used it.
fn use_after(plan: &Plan, last: usize, image: ResourceId, mip: u32) -> Option<Use> {
    plan.passes[..=last]
        .iter()
        .flat_map(|p| &p.transitions)
        .rfind(|t| t.image == image && t.mip.is_none_or(|m| m == mip))
        .map(|t| t.to)
}

fn swapchain_format(graph: &FrameGraph, images: &[Image]) -> Result<backend::Format, String> {
    graph
        .resources
        .iter()
        .position(|r| matches!(&r.kind, ResourceKind::Engine { name, .. } if name == super::vanilla::SWAPCHAIN))
        .map(|index| images[index].format)
        .ok_or_else(|| "the frame has no swapchain image".to_owned())
}

/// The view's pipelines and the image it copies into.
struct ViewGpu {
    layout: backend::BindGroupLayout,
    pipeline_layout: backend::PipelineLayout,
    sampler: backend::Sampler,
    copy: backend::RenderPipeline,
    /// Draws into the swapchain image, made for its format.
    present: Option<(backend::Format, backend::RenderPipeline)>,
    image: Option<ViewImage>,
    /// Each frame in flight's groups over the resource and the image, made
    /// anew every frame: a texture made again can have a freed one's
    /// handle.
    groups: [Option<[backend::BindGroup; 2]>; MAX_FRAMES_IN_FLIGHT],
}

struct ViewImage {
    texture: backend::Texture,
    size: [u32; 2],
    /// Whether a frame has drawn into it, and left it sampled.
    drawn: bool,
}

impl ViewGpu {
    fn new(device: &backend::Device) -> Self {
        let layout = backend::create_bind_group_layout(
            device,
            &[
                rhi::BindGroupLayoutEntry::texture(rhi::ShaderStages::FRAGMENT),
                rhi::BindGroupLayoutEntry::sampler(rhi::ShaderStages::FRAGMENT),
            ],
        );
        let pipeline_layout = backend::create_pipeline_layout(device, &[layout], Some(PUSH));
        Self {
            layout,
            pipeline_layout,
            sampler: backend::create_sampler(device, &rhi::SamplerDesc::NEAREST),
            copy: pipeline(
                device,
                pipeline_layout,
                backend::texture_format(IMAGE_FORMAT),
            ),
            present: None,
            image: None,
            groups: Default::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn target(
        &mut self,
        device: &backend::Device,
        images: &[Image],
        textures: &Textures,
        frame: &ShaderFrame,
        swapchain: backend::Format,
        request: &ViewRequest,
        found: Found,
    ) -> Result<(Target, Shown), String> {
        if self.present.as_ref().is_none_or(|(f, _)| *f != swapchain) {
            if let Some((_, old)) = self.present.take() {
                device.wait_idle();
                old.destroy(device);
            }
            let made = pipeline(device, self.pipeline_layout, swapchain);
            self.present = Some((swapchain, made));
        }
        if self.image.as_ref().is_none_or(|i| i.size != frame.output) {
            if let Some(old) = self.image.take() {
                device.wait_idle();
                old.texture.destroy(device);
            }
            let [width, height] = frame.output;
            let usage = rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::RENDER_ATTACHMENT;
            let texture = backend::Texture::try_new(
                device,
                &rhi::TextureDesc::new("resource view", width, height, IMAGE_FORMAT, usage),
            )?;
            self.image = Some(ViewImage {
                texture,
                size: frame.output,
                drawn: false,
            });
        }
        let image = self.image.as_ref().expect("just made");
        let group = |texture| {
            device.create_bind_group(
                self.layout,
                &[
                    (0, backend::BindingResource::Texture(texture)),
                    (1, backend::BindingResource::Sampler(self.sampler)),
                ],
            )
        };
        let view = super::part_view(images, textures, found.image, found.mip, 0);
        let groups = [group(view), group(image.texture.handle())];
        // The frame that used the slot's last groups is done.
        let old = self.groups[frame.in_flight].replace(groups);
        for group in old.into_iter().flatten() {
            group.destroy(device);
        }
        let sampled = if found.shown.depth {
            Use::DepthRead
        } else {
            Use::ShaderRead
        };
        let transition = (found.current != sampled).then(|| backend::TextureTransition {
            range: rhi::TextureRange {
                first_mip: found.mip,
                ..rhi::TextureRange::BASE
            },
            ..backend::TextureTransition::color(
                images[found.image.0 as usize].texture,
                texture_use(found.current),
                texture_use(sampled),
            )
        });
        let target = Target {
            after: found.after,
            transition,
            source: groups[0],
            copy: groups[1],
            push: Push {
                output: frame.output.map(|v| v as f32),
                channel: request.channel as u32,
                white: if found.shown.depth { DEPTH_WHITE } else { 0.0 },
                near: frame.view.near,
                far: frame.view.far,
            },
        };
        Ok((target, found.shown))
    }

    fn copy(
        &mut self,
        device: &backend::Device,
        encoder: &backend::CommandEncoder,
        target: &Target,
    ) {
        let Some(image) = &mut self.image else {
            return;
        };
        let handle = image.texture.handle();
        let entry = if std::mem::replace(&mut image.drawn, true) {
            rhi::TextureUse::ShaderRead
        } else {
            rhi::TextureUse::Undefined
        };
        let into = rhi::TextureUse::ColorAttachment;
        let mut before = vec![backend::TextureTransition::color(handle, entry, into)];
        before.extend(target.transition);
        encoder.transition_textures(&before);
        let mut render = encoder.begin_render_pass(
            device,
            &backend::RenderPassDesc {
                color: Some(backend::ColorAttachment {
                    texture: handle,
                    format: backend::texture_format(IMAGE_FORMAT),
                    load: rhi::LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store: rhi::StoreOp::Store,
                }),
                extra_colors: Vec::new(),
                depth: None,
                extent: rhi::Extent {
                    width: image.size[0],
                    height: image.size[1],
                },
            },
        );
        render.set_pipeline(&self.copy);
        render.set_bind_group(0, target.source);
        render.set_push_constants(PUSH.visibility, 0, bytemuck::bytes_of(&target.push));
        render.draw(3, 1, 0, 0);
        render.end();
        let mut after = vec![backend::TextureTransition::color(
            handle,
            into,
            rhi::TextureUse::ShaderRead,
        )];
        after.extend(target.transition.map(|t| backend::TextureTransition {
            from: t.to,
            to: t.from,
            ..t
        }));
        encoder.transition_textures(&after);
    }

    fn destroy(self, device: &backend::Device) {
        for group in self.groups.into_iter().flatten().flatten() {
            group.destroy(device);
        }
        if let Some(image) = self.image {
            image.texture.destroy(device);
        }
        if let Some((_, present)) = self.present {
            present.destroy(device);
        }
        self.copy.destroy(device);
        self.sampler.destroy(device);
        self.pipeline_layout.destroy(device);
        self.layout.destroy(device);
    }
}

fn pipeline(
    device: &backend::Device,
    layout: backend::PipelineLayout,
    format: backend::Format,
) -> backend::RenderPipeline {
    backend::create_render_pipeline(
        device,
        backend::PipelineTargets::new(format, false),
        layout,
        &rhi::RenderPipelineDesc::new(
            "resource view",
            shader::include_shader!("blur.vert"),
            shader::include_shader!("graph_view.frag"),
            &[],
        ),
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use pomme_shader::source::FolderSource;

    use super::super::vanilla::{PackGraphs, Shape};
    use super::super::{Executor, owned_places};
    use super::*;

    fn pack(name: &str) -> FrameGraph {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/ingame/fixtures/shaderpacks")
            .join(name);
        let source = FolderSource::open(&path).expect("the fixture opens");
        pomme_shader::native::build(&source)
            .expect("the fixture builds")
            .graph
    }

    const SHAPE: Shape = Shape {
        world: true,
        native: true,
        iris: false,
        kept_shadows: false,
        distant: false,
        outline: false,
        post: false,
        blur: false,
    };

    /// Runs `test` on the world frame with fixture `name`'s passes and its
    /// images at 640 × 360.
    fn with_frame(name: &str, test: impl Fn(&Executor, &[Image])) {
        let mut graphs = PackGraphs::native(pack(name)).expect("the pack joins the frame");
        let (frame, _) = graphs.get(SHAPE).expect("the shape is built");
        let images: Vec<Image> = frame
            .graph
            .resources
            .iter()
            .zip(owned_places(&frame.graph))
            .map(|(r, place)| {
                let (ResourceKind::Texture(desc) | ResourceKind::Engine { desc, .. }) = &r.kind;
                let [width, height] = desc.size.resolve([640, 360], [640, 360]);
                Image {
                    texture: Default::default(),
                    format: Default::default(),
                    extent: rhi::Extent { width, height },
                    current: Use::Undefined,
                    exit: None,
                    clear: None,
                    owned: place.map(|p| (p, mip_count(desc.mips, [width, height]), desc.layers)),
                }
            })
            .collect();
        test(frame, &images);
    }

    /// No texture kept from the frame before.
    const NONE: fn(ResourceId, u32) -> Option<Use> = |_, _| None;

    fn request(resource: &str, after: Option<&str>) -> ViewRequest {
        ViewRequest {
            resource: resource.to_owned(),
            after: after.map(str::to_owned),
            ..ViewRequest::default()
        }
    }

    #[test]
    fn a_packs_own_passes_and_resources_are_offered() {
        let pack = pack("pomme_native");
        assert_eq!(bypassable(&pack), ["bright", "blur", "combine"]);
        let names: Vec<String> = viewable(&pack).into_iter().map(|v| v.name).collect();
        for name in ["bright", "blurred", "final", "pomme:scene", "pomme:depth"] {
            assert!(names.iter().any(|n| n == name), "{name} in {names:?}");
        }
        assert!(!names.iter().any(|n| n == "swapchain"));
    }

    /// The view has no layers; what a pass copies out of one shows.
    #[test]
    fn a_depth_array_isnt_shown() {
        let names = viewable(&pack("distant_cascades"));
        assert!(names.iter().any(|v| v.name == "middle"));
        assert!(!names.iter().any(|v| v.name == "shadow"));
        with_frame("distant_cascades", |frame, images| {
            let find = |request| resolve(&frame.graph, &frame.plan, &request, images, &NONE);
            let refused = find(request("shadow", None)).expect_err("it has layers");
            assert!(refused.starts_with("`shadow` has layers"), "{refused}");
            assert!(find(request("middle", None)).is_ok());
        });
    }

    #[test]
    fn only_a_packs_passes_are_skipped() {
        with_frame("pomme_native", |frame, _| {
            let mut tools = Tools::default();
            let skipped = |tools: &Tools| {
                let passes = frame.plan.passes.iter();
                let skipped = passes.filter(|p| tools.skips(&p.name, &p.step));
                skipped.map(|p| p.name.clone()).collect::<Vec<_>>()
            };
            assert!(skipped(&tools).is_empty());
            let names = [
                "blur",
                "terrain",
                "hand",
                "present",
                "pomme:scene",
                "no_such_pass",
            ];
            tools.set_bypass(names.map(str::to_owned).into());
            assert_eq!(skipped(&tools), ["blur"]);
        });
    }

    #[test]
    fn a_view_finds_the_use_its_resource_is_in() {
        with_frame("pomme_native", |frame, images| {
            let find =
                |request: &ViewRequest| resolve(&frame.graph, &frame.plan, request, images, &NONE);
            let name = |at: usize| frame.plan.passes[at].name.as_str();
            // At the end `combine` has sampled the blur and drawn `final`.
            let blurred = find(&request("blurred", None)).expect("shown");
            assert_eq!(name(blurred.after), "combine");
            assert_eq!(blurred.current, Use::ShaderRead);
            assert_eq!(blurred.shown.size, [320, 180]);
            assert_eq!(blurred.shown.format, "rgba16float");
            assert_eq!(blurred.shown.after, None);
            let last = find(&request("final", None)).expect("shown");
            assert_eq!(last.current, Use::ColorAttachment);
            // Right after the pass that wrote it.
            let written = find(&request("blurred", Some("blur"))).expect("shown");
            assert_eq!(name(written.after), "blur");
            assert_eq!(written.current, Use::StorageWrite);
            assert_eq!(written.shown.after.as_deref(), Some("blur"));
            let depth = find(&request("pomme:depth", None)).expect("shown");
            assert!(depth.shown.depth);
            assert_eq!(depth.current, Use::DepthRead);
        });
    }

    /// What outlives the frame shows before any pass uses it, in the use the
    /// last frame left it in; this frame's history texture doesn't, whatever
    /// is still in it.
    #[test]
    fn kept_contents_show_from_the_frames_start() {
        with_frame("pomme_history", |frame, images| {
            let entry = |_, _| Some(Use::ColorAttachment);
            let find = |resource: &str| {
                let request = request(resource, Some("noise"));
                resolve(&frame.graph, &frame.plan, &request, images, &entry)
            };
            for name in ["average.previous", "strip"] {
                let found = find(name).expect("shown");
                assert_eq!(found.current, Use::ColorAttachment, "{name}");
            }
            assert!(find("average").is_err());
        });
    }

    #[test]
    fn a_view_after_a_shared_render_pass_waits_for_its_end() {
        with_frame("pomme_native", |frame, images| {
            let depth = request("pomme:depth", Some("sky"));
            let depth = resolve(&frame.graph, &frame.plan, &depth, images, &NONE).expect("shown");
            let after = &frame.plan.passes[depth.after];
            let group = |p: &super::super::plan::PassPlan| p.group.map(|(g, _)| g);
            let sky = frame.plan.passes.iter().find(|p| p.name == "sky");
            assert_eq!(group(after), sky.and_then(group));
            assert_eq!(depth.shown.after.as_ref(), Some(&after.name));
            assert_eq!(depth.current, Use::DepthAttachment);
            let next = &frame.plan.passes[depth.after + 1];
            assert_ne!(group(after), group(next));
        });
    }

    #[test]
    fn a_new_view_forgets_what_the_last_one_showed() {
        let mut tools = Tools::default();
        let shown = Some(Err("not made".to_owned()));
        tools.request(Some(request("blurred", None)));
        tools.shown = shown.clone();
        tools.request(Some(request("blurred", None)));
        assert_eq!(tools.shown, shown, "the same view");
        tools.request(Some(request("bright", None)));
        assert_eq!(tools.shown, None);
        tools.shown = shown;
        tools.request(None);
        assert_eq!(tools.shown, None);
    }

    #[test]
    fn a_view_that_cant_show_says_why() {
        with_frame("pomme_native", |frame, images| {
            let refused = |request: ViewRequest| match resolve(
                &frame.graph,
                &frame.plan,
                &request,
                images,
                &NONE,
            ) {
                Ok(_) => panic!("{request:?} shows"),
                Err(e) => e,
            };
            assert_eq!(
                refused(request("no_such", None)),
                "the frame has no resource `no_such`"
            );
            assert_eq!(
                refused(request("swapchain", None)),
                "the frame has no resource `swapchain`"
            );
            assert_eq!(
                refused(ViewRequest {
                    mip: 1,
                    ..request("bright", None)
                }),
                "`bright` has no mip 1; it has 1"
            );
            assert_eq!(
                refused(request("bright", Some("hand"))),
                "no pass `hand` runs before the present pass"
            );
            assert_eq!(
                refused(request("blurred", Some("bright"))),
                "nothing has written `blurred` yet after pass `bright`"
            );
        });
    }
}
