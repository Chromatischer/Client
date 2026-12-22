//! The engine side of an Iris pack's frame: the uniforms and culling its
//! passes need, and what each `iris:*` engine pass of its graph
//! ([`crate::shaderpack::lower`]) draws. The executor has cleared, copied
//! and opened render passes by then; the sky alone opens its own.

use super::chunk::casters::Casters;
use super::frame::VanillaFrame;
use super::graph::Target;
use super::pipelines::entity_renderer::{DrawTarget, PackLayer};
use super::pipelines::shaderpack::{PackFrame, PackRenderer, TERRAIN_RECORDS_SET, shadow_casters};
use super::{Layer, RenderMode, View, entity_cull_distance, rhi};
use crate::shaderpack::lower::Draw;
use crate::shaderpack::optimize::CLEAR;

const OPAQUE: &[Layer] = &[Layer::Solid, Layer::Cutout];
const TRANSLUCENT: &[Layer] = &[Layer::Translucent];

/// How far the camera may turn, in radians, before a frame can't read shadow
/// maps drawn earlier: a full turn a second, over the 60th of one they are
/// kept.
const KEPT_SHADOWS_TURN: f32 = std::f32::consts::TAU / 60.0;

/// An Iris pack drawing the frame.
pub(super) struct IrisFrame<'a> {
    pub pack: &'a mut PackRenderer,
    /// Whether the frame reads the shadow maps an earlier one drew.
    kept_shadows: bool,
    /// What the shadow pass draws, once [`VanillaFrame::prepare_iris`] culled
    /// the chunks for it, if the frame draws shadow maps.
    casters: Option<Casters>,
}

impl<'a> IrisFrame<'a> {
    pub fn new(pack: &'a mut PackRenderer, kept_shadows: bool) -> Self {
        Self {
            pack,
            kept_shadows,
            casters: None,
        }
    }
}

impl VanillaFrame<'_, '_> {
    /// Fills the pack's uniforms, uploads the blocks pistons move, and culls
    /// the chunks for its shadow pass, before any of its passes.
    pub(super) fn prepare_iris(&mut self, encoder: &rhi::backend::CommandEncoder) {
        let RenderMode::World {
            sky,
            moving_blocks,
            hand_light,
            eyes_in_water,
            ..
        } = self.mode
        else {
            return;
        };
        let Some(iris) = &mut self.iris else {
            return;
        };
        let r = &mut *self.renderer;
        let (view, projection) = r.camera.pack_matrices();
        let (near, far) = r.camera.planes();
        let anchor = r.camera.anchor();
        let eye = r.camera_render_position();
        let attributes = &sky.attributes;
        let turn = if iris.pack.may_keep_shadows() {
            KEPT_SHADOWS_TURN
        } else {
            0.0
        };
        let shadowed = r.camera.frustum_planes_dilated(2.0 * turn);
        iris.pack.prepare(
            self.frame,
            &PackFrame {
                extent: r.swapchain.extent,
                view,
                projection,
                camera: eye,
                eye: r.camera.eye_from_anchor(),
                anchor: anchor.as_ivec3(),
                day_time: sky.day_time,
                sun_angle_degrees: attributes.sun_angle,
                moon_phase: attributes.moon_phase,
                rain: sky.rain(),
                fog_color: sky.fog_color,
                sky_color: attributes.sky_color,
                cloud_height: attributes.cloud_height,
                fog: [attributes.fog_start_distance, attributes.fog_end_distance],
                near,
                far,
                shadowed,
                eye_light: [
                    f32::from(hand_light.block()) * 16.0,
                    f32::from(hand_light.sky()) * 16.0,
                ],
                eye_in_water: *eyes_in_water,
                screen_brightness: r.lightmap.brightness(),
                atlas_size: r.atlas.size,
                world: r.pack_world.clone(),
            },
            iris.kept_shadows,
        );
        r.moving_block_buffers
            .upload(&r.ctx.device, self.frame, moving_blocks);
        let light = iris.pack.shadow_light().filter(|_| !iris.kept_shadows);
        iris.casters = light.map(|light| {
            let casters = shadow_casters(&light, &shadowed);
            r.chunk_buffers.dispatch_shadow_cull(
                &r.ctx.device,
                encoder,
                self.frame,
                &casters,
                anchor,
                eye,
            );
            casters
        });
    }

    /// Records the pack's engine pass `name`.
    pub(super) fn iris_pass(&mut self, name: &str, target: Target<'_>) {
        let draw = Draw::ALL.into_iter().find(|d| d.name() == name);
        match (target, draw) {
            (Target::Commands(encoder), Some(Draw::Sky)) => self.iris_sky(encoder),
            (Target::Render(render), Some(draw)) => self.iris_geometry(render, name, draw),
            // The executor's clears draw nothing more.
            (Target::Render(_), None) if name == CLEAR => {}
            (Target::Render(render), None) => {
                if let Some(iris) = &self.iris {
                    iris.pack.draw_full_screen(render, name, self.frame);
                }
            }
            (Target::Commands(_), _) => debug_assert!(false, "`{name}` draws in a render pass"),
        }
    }

    /// The sky, underwater too, as Iris draws it; the pack fogs it.
    // TODO: skipped in lava and powder snow, or under an effect that blocks
    // the sky (`LevelRenderer.addSkyPass`).
    fn iris_sky(&mut self, encoder: &rhi::backend::CommandEncoder) {
        let (
            RenderMode::World {
                sky,
                render_distance,
                ..
            },
            Some(iris),
        ) = (self.mode, &self.iris)
        else {
            return;
        };
        let (r, pack) = (&*self.renderer, &*iris.pack);
        let draws: Vec<_> = r
            .sky_pipeline
            .horizon(sky, *render_distance)
            .filter(|_| pack.horizon)
            .into_iter()
            .chain(
                r.sky_pipeline
                    .draws(&r.camera, sky, pack.sun_path_rotation()),
            )
            .collect();
        pack.draw_sky(&r.ctx.device, encoder, self.frame, &r.sky_pipeline, &draws);
    }

    /// The world's geometry through the pass's program.
    // TODO: `shadowDistanceRenderMul` and `entityShadowDistanceMul`;
    // `separateEntityDraws`, which draws the translucent entity layers after
    // translucent terrain; weather, clouds, dropped items, thrown items, item
    // frames, paintings, XP orbs, a burning entity's flames, the block-break
    // overlay and entity shadows through their `gbuffers_*` programs; the
    // block outline (`gbuffers_line`) and chunk borders over the pack's
    // depth; name tags and sign text through `gbuffers_entities_translucent`
    // (Iris's `TEXT` and `TEXT_BG`), which needs the glyph atlas as an RGBA
    // 2D texture.
    fn iris_geometry(
        &mut self,
        render: &mut rhi::backend::RenderPassEncoder,
        name: &str,
        draw: Draw,
    ) {
        let (
            RenderMode::World {
                entities,
                block_entities,
                render_distance,
                ..
            },
            Some(iris),
        ) = (self.mode, &self.iris)
        else {
            return;
        };
        let frame = self.frame;
        let r = &mut *self.renderer;
        let layers = PackLayer::of(draw);
        let nothing = match draw {
            Draw::EntitiesTranslucent | Draw::EntityEyes | Draw::EntitiesSwirl => {
                !layers.iter().any(|l| r.entity_renderer.has_pack_layer(*l))
            }
            Draw::Particles => !r.particle_pipeline.has_layer(false),
            Draw::ParticlesTranslucent => !r.particle_pipeline.has_layer(true),
            _ => false,
        };
        if nothing {
            return;
        }
        let Some(binding) = iris.pack.bind(render, name, frame) else {
            return;
        };
        let anchor = r.camera.anchor();
        let view = if draw.shadow() {
            View::Shadow
        } else {
            View::Camera
        };
        match draw {
            Draw::ShadowTerrain | Draw::Terrain | Draw::ShadowWater | Draw::Water => {
                let layers = match draw.cast() {
                    Draw::Water => TRANSLUCENT,
                    _ => OPAQUE,
                };
                for &layer in layers {
                    if layer == Layer::Cutout
                        && let Some(cutout) = &binding.variant
                    {
                        render.set_pipeline(cutout);
                    }
                    r.terrain()
                        .draw(render, frame, layer, view, Some(TERRAIN_RECORDS_SET));
                }
            }
            Draw::ShadowEntities => {
                let Some(casters) = &iris.casters else {
                    return;
                };
                let eye = r.camera_render_position();
                r.entity_renderer.pack_binding = Some(binding);
                r.entity_renderer.draw(
                    render,
                    frame,
                    entities,
                    &casters.view,
                    anchor,
                    eye,
                    entity_cull_distance(*render_distance),
                    DrawTarget::Shadow(iris.pack.shadow_casters),
                );
                r.entity_renderer.pack_binding = None;
            }
            // Prepared before the frame.
            Draw::Entities => {
                r.entity_renderer.pack_binding = Some(binding);
                r.entity_renderer.draw_prepared(render, frame);
                r.entity_renderer.pack_binding = None;
            }
            Draw::EntitiesTranslucent | Draw::EntityEyes | Draw::EntitiesSwirl => {
                r.entity_renderer.pack_binding = Some(binding);
                for &layer in layers {
                    r.entity_renderer.draw_pack_layer(render, frame, layer);
                }
                r.entity_renderer.pack_binding = None;
            }
            Draw::ShadowBlockEntities | Draw::BlockEntities => {
                let items = if draw.shadow() {
                    block_entities.items
                } else {
                    block_entities.camera()
                };
                r.block_entity_pipeline.pack_binding = Some(binding);
                r.block_entity_pipeline.draw(render, frame, anchor, items);
                r.block_entity_pipeline.pack_binding = None;
            }
            // Iris draws opaque particles before deferred and translucent
            // ones after water, where vanilla submits each layer.
            Draw::Particles => r.particle_pipeline.draw_pack(render, frame, false),
            Draw::ParticlesTranslucent => r.particle_pipeline.draw_pack(render, frame, true),
            Draw::Sky => debug_assert!(false, "the sky opens its own render passes"),
        }
    }
}
