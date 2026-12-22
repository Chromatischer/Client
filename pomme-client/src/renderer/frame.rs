//! The engine side of the vanilla frame graph ([`graph::vanilla`]): each
//! engine pass's recording and the engine images the graph names.

use pomme_shader::classes::{Class, Source};
use pomme_shader::graph::Use;

use super::graph::textures::Textures;
use super::graph::vanilla::{self, VanillaPass};
use super::graph::{EngineTexture, Hooks, ShaderFrame, Target, tools};
use super::iris_frame::IrisFrame;
use super::pass_times::PassName;
use super::pipelines::gui_item_atlas::Slot;
use super::pipelines::menu_overlay::MenuMesh;
use super::pipelines::shaderpack::{PackBinding, TERRAIN_RECORDS_SET};
use super::{
    HEAD_SKIN_ITEM_PREFIX, HeldHand, HumanoidArmPose, Layer, PlayerModelPart, PreparedMenu,
    PreviewHand, RenderMode, Renderer, UseAnim, View, camera, gui_view_proj, preview_box_rect, rhi,
};

/// A GUI item icon baked into its atlas slot this frame.
pub(super) struct BakeJob {
    pub slot: Slot,
    pub name: String,
    pub item_tints: Vec<u32>,
    pub display: crate::world::block::model::DisplayTransform,
    pub needs_clear: bool,
}

/// One frame of the vanilla graph, recorded pass by pass.
pub(super) struct VanillaFrame<'a, 'm> {
    pub renderer: &'a mut Renderer,
    pub mode: &'a RenderMode<'m>,
    pub frame: usize,
    pub image_index: u32,
    pub clear_color: [f32; 4],
    pub bake: Vec<BakeJob>,
    menu: Option<PreparedMenu>,
    blurred_in_place: bool,
    /// Distant terrain's image and depth, made before the frame.
    pub distant_targets: Option<[rhi::backend::TextureHandle; 2]>,
    /// What a pack's graph sizes its textures by, and a native pack's
    /// shaders read, this frame.
    pub shader_frame: Option<ShaderFrame>,
    /// The Iris pack drawing the world, if one does.
    pub iris: Option<IrisFrame<'a>>,
    /// Whether a native pack draws distant terrain itself.
    pub pack_draws_distant: bool,
    /// The CPU time the chunks' draws took to record.
    pub cull_ms: f32,
    /// Whether each of a pack's passes is timed, not their sum.
    pub time_pack_passes: bool,
    /// The CPU time to record what precedes each stamp.
    pub cpu: Vec<(PassName, f32)>,
    last_stamp: std::time::Instant,
    /// The GUI's next vertex.
    vbase: u32,
}

impl<'a, 'm> VanillaFrame<'a, 'm> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        renderer: &'a mut Renderer,
        mode: &'a RenderMode<'m>,
        frame: usize,
        image_index: u32,
        clear_color: [f32; 4],
        bake: Vec<BakeJob>,
        menu: PreparedMenu,
        distant_targets: Option<[rhi::backend::TextureHandle; 2]>,
    ) -> Self {
        Self {
            renderer,
            mode,
            frame,
            image_index,
            clear_color,
            bake,
            menu: Some(menu),
            blurred_in_place: false,
            distant_targets,
            shader_frame: None,
            iris: None,
            pack_draws_distant: false,
            cull_ms: 0.0,
            time_pack_passes: false,
            cpu: Vec::new(),
            last_stamp: std::time::Instant::now(),
            vbase: 0,
        }
    }

    /// The CPU time since the last stamp, in milliseconds, and stamps now.
    fn since_last_stamp(&mut self) -> f32 {
        let now = std::time::Instant::now();
        let last = std::mem::replace(&mut self.last_stamp, now);
        now.duration_since(last).as_secs_f32() * 1000.0
    }

    fn commands(&mut self, pass: VanillaPass, encoder: &rhi::backend::CommandEncoder) {
        let frame = self.frame;
        let r = &mut *self.renderer;
        match pass {
            VanillaPass::Uploads => {
                r.atlas.record_animation_upload(encoder, frame);
                if let Some(distant) = &mut r.distant {
                    distant.buffers.record_model_upload(encoder, frame);
                    distant.buffers.record_uploads(encoder, frame);
                }
                r.lightmap.record(&r.ctx.device, encoder);
                if r.menu_pipeline
                    .flush_glyph_uploads(&r.ctx.device, encoder, frame)
                {
                    r.world_text_pipeline.rebind_font(
                        &r.ctx.device,
                        r.menu_pipeline.mc_font_texture(),
                        r.menu_pipeline.mc_font_color_texture(),
                        r.menu_pipeline.mc_font_sampler(),
                    );
                }
            }
            VanillaPass::Cull => {
                let frustum = r.camera.frustum_planes();
                // The eye (including the third-person offset) is the origin
                // the chunk vertex shader renders relative to, so the cull
                // must use it too.
                let eye = r.camera_render_position();
                r.chunk_buffers
                    .dispatch_cull(encoder, frame, &frustum, r.camera.anchor(), eye);
                r.last_timings.sections = r.chunk_buffers.sections_drawn();
                r.last_timings.triangles = r.chunk_buffers.triangles_drawn();
                self.prepare_iris(encoder);
            }
            VanillaPass::GuiItems => self.bake_items(encoder),
            VanillaPass::Distant => {
                let RenderMode::World {
                    sky,
                    render_distance,
                    ..
                } = self.mode
                else {
                    return;
                };
                let eye = r.camera_render_position();
                // Vanilla leaves distant terrain to draw under the chunks past
                // the render distance, as it keeps to the pixels they leave
                // free; a pack only has the bound to keep off them.
                let bound_distance = if self.pack_draws_distant {
                    EVERY_CHUNK
                } else {
                    (render_distance * 16) as f32
                };
                if let Some(distant) = &mut r.distant {
                    distant.pipeline.render(
                        &r.ctx.device,
                        encoder,
                        frame,
                        &mut distant.buffers,
                        &r.camera,
                        eye,
                        bound_distance,
                        r.swapchain.depth.handle(),
                        r.swapchain.extent,
                        sky.cardinal_light.table(),
                    );
                }
            }
            VanillaPass::Outline => {
                let mut outline = r.entity_outline.begin(&r.ctx.device, encoder);
                r.entity_renderer.draw_outlines(&mut outline, frame);
                r.item_entity_pipeline.draw_outlines(&mut outline, frame);
                r.entity_outline.finish(&r.ctx.device, encoder, outline);
            }
            VanillaPass::Post => {
                let image = r.swapchain.image(self.image_index);
                r.post_effects.apply(&r.ctx.device, encoder, image);
            }
            VanillaPass::Blur => {
                let image = r.swapchain.image(self.image_index);
                r.post_effects
                    .blur(&r.ctx.device, encoder, image, r.menu_blur_radius);
            }
            VanillaPass::Sky
            | VanillaPass::Terrain
            | VanillaPass::DistantComposite
            | VanillaPass::Entities
            | VanillaPass::Translucent
            | VanillaPass::Clouds
            | VanillaPass::Hand
            | VanillaPass::OutlineComposite
            | VanillaPass::PostComposite
            | VanillaPass::Panorama
            | VanillaPass::GuiBack
            | VanillaPass::Gui => debug_assert!(false, "{pass:?} draws in a render pass"),
        }
    }

    /// Bakes the icons the GUI draws this frame that aren't in the atlas.
    fn bake_items(&mut self, encoder: &rhi::backend::CommandEncoder) {
        if self.bake.is_empty() {
            return;
        }
        let frame = self.frame;
        let r = &mut *self.renderer;
        let mut bake = r.gui_item_atlas.begin_bake_pass(&r.ctx.device, encoder);
        let required_tint_colors = self.bake.iter().map(|job| job.item_tints.len()).sum();
        r.gui_item_pipeline.bind_for_bake_pass(
            &r.ctx.device,
            &mut bake,
            frame,
            self.bake.len(),
            required_tint_colors,
        );
        for job in &self.bake {
            if job.needs_clear {
                r.gui_item_atlas.clear_slot_color(&bake, &job.slot);
            }
            bake.set_scissor_rect(r.gui_item_atlas.scissor_rect(&job.slot));
            let (sx, sy) = r.gui_item_atlas.slot_origin_pixels(&job.slot);
            if let Some(key) = job.name.strip_prefix(HEAD_SKIN_ITEM_PREFIX) {
                r.gui_item_pipeline.bake_head_to_slot(
                    &bake,
                    frame,
                    &r.item_entity_pipeline,
                    sx,
                    sy,
                    r.gui_item_atlas.slot_px(),
                    key,
                    job.display,
                );
            } else {
                r.gui_item_pipeline.bake_to_slot(
                    &bake,
                    frame,
                    &r.item_entity_pipeline,
                    sx,
                    sy,
                    r.gui_item_atlas.slot_px(),
                    &job.name,
                    job.display,
                    &job.item_tints,
                );
            }
        }
        r.gui_item_atlas.end_bake_pass(encoder, bake);
    }

    fn render(&mut self, pass: VanillaPass, render: &mut rhi::backend::RenderPassEncoder) {
        match pass {
            VanillaPass::Panorama => {
                let RenderMode::MainMenu { scroll, .. } = self.mode else {
                    return;
                };
                let r = &mut *self.renderer;
                let extent = r.swapchain.extent;
                let aspect = extent.width as f32 / (extent.height as f32).max(1.0);
                r.panorama_pipeline
                    .draw(render, self.frame, *scroll, aspect, 0.0);
            }
            VanillaPass::GuiBack => {
                self.portal(render);
                let Some(menu) = self.menu.as_mut() else {
                    return;
                };
                if let Some((mesh, in_place)) = menu.pre_blur.take() {
                    self.blurred_in_place = in_place;
                    self.vbase = self.menu(render, mesh, 0);
                }
            }
            VanillaPass::Gui => self.gui(render),
            pass => self.world(pass, render),
        }
    }

    /// A world GUI's leading end portal background, drawn once before the
    /// rest of the GUI.
    fn portal(&mut self, render: &mut rhi::backend::RenderPassEncoder) {
        let Some(menu) = self.menu.as_mut() else {
            return;
        };
        if std::mem::take(&mut menu.portal) && matches!(self.mode, RenderMode::World { .. }) {
            self.renderer
                .custom_geometry_pipeline
                .draw_screen_portal(render);
        }
    }

    /// Draws `mesh` from vertex `vbase`, returning the next.
    fn menu(
        &mut self,
        render: &mut rhi::backend::RenderPassEncoder,
        mesh: MenuMesh,
        vbase: u32,
    ) -> u32 {
        let r = &mut *self.renderer;
        let extent = r.swapchain.extent;
        r.menu_pipeline.draw_prepared(
            &r.ctx.device,
            render,
            self.frame,
            extent.width as f32,
            extent.height as f32,
            mesh,
            vbase,
        )
    }

    /// The world's passes up to the GUI.
    fn world(&mut self, pass: VanillaPass, render: &mut rhi::backend::RenderPassEncoder) {
        let RenderMode::World {
            block_render,
            swing_progress,
            use_anim,
            held_items,
            hands_held,
            main_hand_right,
            hand_light,
            shown_hands,
            render_first_person_hand,
            destroy_info,
            block_outline,
            show_chunk_borders,
            sky,
            shadows,
            moving_blocks,
            item_entities,
            block_entities,
            weather,
            world_border,
            cloud_mode,
            render_distance,
            distant_terrain,
            eyes_in_water,
            ..
        } = self.mode
        else {
            return;
        };
        let frame = self.frame;
        let r = &mut *self.renderer;
        let anchor = r.camera.anchor();
        match pass {
            VanillaPass::Sky => {
                // Vanilla water fog hides the sky dome and clouds; the
                // framebuffer is cleared to the water fog color, so skipping
                // them tints the view when looking up out of geometry.
                let (fog_distance, _) = r.distant_fog(*render_distance, *distant_terrain);
                if !*eyes_in_water {
                    r.sky_pipeline
                        .update_and_draw(render, frame, &r.camera, sky, fog_distance);
                }
            }
            VanillaPass::Terrain => {
                let t_cull = std::time::Instant::now();
                // Solid (no discard) first so it lays down depth and
                // early-Z lets the front-to-back order reject occluded
                // fragments; cutout after.
                r.moving_block_buffers
                    .upload(&r.ctx.device, frame, moving_blocks);
                for (cutout, layer) in [(false, Layer::Solid), (true, Layer::Cutout)] {
                    r.chunk_pipeline.bind(render, frame, cutout);
                    r.terrain().draw(render, frame, layer, View::Camera, None);
                }
                self.cull_ms = t_cull.elapsed().as_secs_f32() * 1000.0;
            }
            VanillaPass::DistantComposite => {
                if let Some(distant) = &r.distant {
                    distant.pipeline.composite(
                        render,
                        frame,
                        &r.camera,
                        (*render_distance * 16) as f32,
                        (*distant_terrain * 16) as f32,
                    );
                }
            }
            VanillaPass::Entities => {
                let eye = r.camera_render_position();
                if let Some((block_pos, stage, state)) = destroy_info {
                    r.block_overlay_pipeline.draw(
                        render,
                        frame,
                        *block_render,
                        *state,
                        block_pos,
                        anchor,
                        *stage,
                    );
                }
                r.entity_shadow_pipeline
                    .draw(render, frame, shadows, anchor, eye);
                // Prepared before the frame, which needed to know whether
                // any glowing outline draws.
                r.entity_renderer.draw_prepared(render, frame);
                r.block_entity_pipeline
                    .draw(render, frame, anchor, block_entities.camera());
                r.item_entity_pipeline
                    .draw(&r.ctx.device, render, frame, item_entities);
                r.custom_geometry_pipeline.draw(render, frame);
                // Break particles draw after entities but before translucent
                // water: they write depth, and pomme's water doesn't, so this
                // lets water blend over particles behind it (vanilla draws
                // particles after all translucents into a depth-sharing
                // target).
                r.particle_pipeline.draw(render, frame);
                // After entities, block entities and particles, as
                // `LevelRenderer.submitFeatures` submits it.
                if let Some((origin, boxes)) = block_outline {
                    let origin = (*origin - anchor).as_vec3();
                    let screen = [r.screen_width() as f32, r.screen_height() as f32];
                    r.block_outline_pipeline
                        .draw(render, frame, boxes, origin, screen);
                }
            }
            VanillaPass::Translucent => {
                r.entity_renderer.draw_water_masks(render, frame);
                // Translucent terrain draws after opaque terrain and entities
                // so it blends over them; depth-tested (occluded by geometry
                // in front) but doesn't write depth.
                // TODO: vanilla writes depth here and sorts its translucent
                // quads back to front.
                r.chunk_pipeline.bind_translucent(render, frame);
                r.terrain()
                    .draw(render, frame, Layer::Translucent, View::Camera, None);
            }
            VanillaPass::Clouds => {
                // Clouds draw after opaque world geometry (so terrain
                // occludes them) and before weather, depth-tested against
                // the scene.
                if !*eyes_in_water {
                    r.cloud_pipeline
                        .update_and_draw(render, frame, &r.camera, sky, *cloud_mode);
                }
                // Weather draws after opaque world geometry (depth-tested
                // against terrain) but before the depth clear for the hand
                // pass.
                r.weather_pipeline
                    .update_and_draw(render, frame, &r.camera, sky, weather);
                if *show_chunk_borders {
                    r.chunk_border_pipeline.draw(render, frame);
                }
                r.world_text_pipeline.draw(render, frame);
                // Last in the pass, as in vanilla: the walls write depth,
                // which would cut off anything drawn behind them after.
                r.world_border_pipeline.update_and_draw(
                    render,
                    frame,
                    &r.camera,
                    world_border,
                    *render_distance as f32 * 16.0,
                );
            }
            VanillaPass::Hand => {
                render.clear_depth(rhi::Rect::covering(r.swapchain.extent));
                if !(*render_first_person_hand
                    && r.camera.mode == camera::CameraMode::FirstPerson
                    && r.camera.top_down().is_none())
                {
                    return;
                }
                let extent = r.swapchain.extent;
                let aspect = extent.width as f32 / (extent.height as f32).max(1.0);
                let hud_fov = r.camera.hud_fov_radians();
                // Vanilla applies bobHurt (death + hurt) and bobView to the
                // first-person arm/item pose stack as well as the world.
                let view_effect = r.camera.view_effect_matrix();
                let hand_pose = r.camera.hand_pose();
                // Vanilla submitArmWithItem draws the bare arm only for an
                // empty main hand; held items render alone, and an empty
                // offhand draws nothing. The main arm is the options' one,
                // which the server echoes back as `getMainArm`.
                // TODO: map (`renderOneHandedMap`/`renderTwoHandedMap`)
                // and the crossbow loading pose, once crossbow use is
                // tracked.
                if shown_hands.main && !hands_held[0] {
                    r.hand_pipeline.update_and_draw(
                        render,
                        frame,
                        aspect,
                        hud_fov,
                        swing_progress[0],
                        *main_hand_right,
                        // `FirstPersonHandsAndItemsRenderer`: the sleeve of
                        // the arm drawn.
                        if *main_hand_right {
                            PlayerModelPart::RightSleeve
                        } else {
                            PlayerModelPart::LeftSleeve
                        }
                        .shown_in(r.skin_parts),
                        view_effect,
                        hand_pose,
                        *hand_light,
                        sky.cardinal_light,
                    );
                }
                let shown = [shown_hands.main, shown_hands.off];
                let hands: Vec<_> = (0..2)
                    .filter(|&i| shown[i])
                    .filter_map(|i| {
                        Some(HeldHand {
                            item: held_items[i].as_ref()?,
                            main_hand: i == 0,
                            right_arm: *main_hand_right == (i == 0),
                            swing_progress: swing_progress[i],
                            use_anim: use_anim[i],
                        })
                    })
                    .collect();
                if !hands.is_empty() {
                    r.held_item_pipeline.update_and_draw(
                        &r.ctx.device,
                        render,
                        frame,
                        aspect,
                        hud_fov,
                        &hands,
                        &r.item_entity_pipeline,
                        view_effect,
                        hand_pose,
                        *hand_light,
                        sky.cardinal_light,
                    );
                }
            }
            VanillaPass::OutlineComposite => r.entity_outline.composite(render),
            VanillaPass::PostComposite => r.post_effects.finish(render),
            VanillaPass::Uploads
            | VanillaPass::Cull
            | VanillaPass::GuiItems
            | VanillaPass::Distant
            | VanillaPass::Outline
            | VanillaPass::Post
            | VanillaPass::Blur
            | VanillaPass::Panorama
            | VanillaPass::GuiBack
            | VanillaPass::Gui => debug_assert!(false, "{pass:?} isn't a world pass"),
        }
    }

    /// The GUI above the blur, or all of it: vanilla `GuiRenderer.draw`,
    /// with the 3D previews drawn where the elements place them.
    fn gui(&mut self, render: &mut rhi::backend::RenderPassEncoder) {
        self.portal(render);
        let Some(PreparedMenu {
            pre_blur,
            below,
            above,
            ..
        }) = self.menu.take()
        else {
            return;
        };
        if self.blurred_in_place {
            self.renderer.post_effects.finish(render);
        }
        let vbase = match pre_blur {
            Some((mesh, _)) => self.menu(render, mesh, 0),
            None => self.vbase,
        };
        let frame = self.frame;
        match self.mode {
            RenderMode::World {
                preview_items,
                hands_held,
                entity_preview,
                use_anim,
                main_hand_right,
                player_preview,
                book_preview,
                ..
            } => {
                let vbase = self.menu(render, below, vbase);
                let r = &mut *self.renderer;
                let extent = r.swapchain.extent;
                let (sw, sh) = (extent.width as f32, extent.height as f32);
                let scissor = rhi::Rect::covering(extent);
                // Each preview box gets its depth cleared and its own scissor
                // while the 3D content draws.
                if let Some(p) = player_preview
                    && let Some(rect) = preview_box_rect(p.rect, extent)
                {
                    render.clear_depth(rect);
                    render.set_scissor_rect(rect);
                    // Hands are main then off; arms are right then left.
                    let arm_hand = |arm: usize| usize::from(*main_hand_right != (arm == 0));
                    let arm_poses = [0, 1].map(|arm| {
                        let hand = arm_hand(arm);
                        HumanoidArmPose::for_hand(
                            hands_held[hand],
                            matches!(use_anim[hand], Some(UseAnim::Block)),
                        )
                    });
                    let preview = r.skin_preview.draw_in_box(
                        render,
                        frame,
                        p,
                        sw,
                        sh,
                        &r.entity_renderer,
                        arm_poses,
                    );
                    let hands: Vec<_> = (0..2)
                        .filter_map(|arm| {
                            let hand = arm_hand(arm);
                            Some(PreviewHand {
                                item: preview_items.as_ref()?[hand].as_ref()?,
                                right_arm: arm == 0,
                                hand: preview.hands[arm],
                            })
                        })
                        .collect();
                    if !hands.is_empty() {
                        r.held_item_pipeline.draw_preview(
                            &r.ctx.device,
                            render,
                            frame,
                            preview.view_proj,
                            preview.normal_basis,
                            &hands,
                            &r.item_entity_pipeline,
                        );
                    }
                    render.set_scissor_rect(scissor);
                }
                if let Some(p) = book_preview
                    && let Some(rect) = preview_box_rect(p.rect, extent)
                {
                    render.clear_depth(rect);
                    render.set_scissor_rect(rect);
                    r.book_preview.draw_in_box(render, frame, *p, sw, sh);
                    render.set_scissor_rect(scissor);
                }
                if let Some(draw) = entity_preview
                    && let Some(rect) = preview_box_rect(draw.preview.rect, extent)
                {
                    render.clear_depth(rect);
                    render.set_scissor_rect(rect);
                    let view_proj = gui_view_proj(sw, sh);
                    r.entity_renderer
                        .draw_in_gui(render, frame, &draw.preview.info, view_proj);
                    let hands: Vec<_> = draw
                        .hands
                        .iter()
                        .map(|(item, right_arm, hand)| PreviewHand {
                            item,
                            right_arm: *right_arm,
                            hand: *hand,
                        })
                        .collect();
                    if !hands.is_empty() {
                        // Already in the box's view space, where its items
                        // are lit.
                        r.held_item_pipeline.draw_preview(
                            &r.ctx.device,
                            render,
                            frame,
                            view_proj,
                            glam::Mat3::IDENTITY,
                            &hands,
                            &r.item_entity_pipeline,
                        );
                    }
                    render.set_scissor_rect(scissor);
                }
                self.menu(render, above, vbase);
            }
            RenderMode::MainMenu { cursor, skin, .. } => {
                if let Some(skin) = *skin {
                    let r = &mut *self.renderer;
                    let extent = r.swapchain.extent;
                    let (sw, sh) = (extent.width as f32, extent.height as f32);
                    let aspect = sw / sh.max(1.0);
                    r.skin_preview.draw(
                        render, frame, aspect, skin.at.0, skin.at.1, skin.scale, cursor.0,
                        cursor.1, sw, sh,
                    );
                }
                let vbase = self.menu(render, below, vbase);
                self.menu(render, above, vbase);
            }
        }
    }
}

/// A distance past every chunk, in blocks.
const EVERY_CHUNK: f32 = 1e9;

/// The GPU timer stamp that ends `pass`, named as the frame always named
/// them; passes without one count toward the next.
fn stamp(pass: VanillaPass) -> Option<&'static str> {
    Some(match pass {
        VanillaPass::Uploads => "uploads",
        VanillaPass::Cull => "cull",
        VanillaPass::Sky => "sky",
        VanillaPass::Terrain => "terrain",
        VanillaPass::DistantComposite => "distant",
        VanillaPass::Entities => "entities",
        VanillaPass::Translucent => "translucent",
        VanillaPass::Clouds => "clouds",
        VanillaPass::Hand => "hand",
        VanillaPass::OutlineComposite => "outline",
        VanillaPass::PostComposite => "post",
        VanillaPass::Gui => "hud",
        _ => return None,
    })
}

impl Hooks for VanillaFrame<'_, '_> {
    fn device(&self) -> &rhi::backend::Device {
        &self.renderer.ctx.device
    }

    /// The vanilla frame's images start each frame in a use known ahead:
    /// the swapchain image and depth undefined, as the frame's first render
    /// pass clears them, and distant terrain's image and depth sampled, as
    /// the composite leaves them.
    fn engine_texture(&mut self, name: &str) -> Option<EngineTexture> {
        let r = &*self.renderer;
        let format = engine_format(name, r.swapchain.format.format)?;
        let screen = |texture, current, exit| EngineTexture {
            texture,
            format,
            extent: r.swapchain.extent,
            current,
            exit,
            clear: None,
        };
        Some(match name {
            vanilla::SWAPCHAIN => EngineTexture {
                clear: Some(self.clear_color),
                ..screen(
                    r.swapchain.image(self.image_index),
                    Use::Undefined,
                    Some(Use::Present),
                )
            },
            vanilla::DEPTH => screen(r.swapchain.depth.handle(), Use::Undefined, None),
            vanilla::DISTANT_COLOR => screen(
                self.distant_targets?[0],
                Use::ShaderRead,
                Some(Use::ShaderRead),
            ),
            vanilla::DISTANT_DEPTH => screen(
                self.distant_targets?[1],
                Use::DepthRead,
                Some(Use::DepthRead),
            ),
            _ => return None,
        })
    }

    fn shader_frame(&mut self) -> Option<ShaderFrame> {
        self.shader_frame
    }

    /// A native pack's class from the buffers vanilla drew it from this
    /// frame: the camera's culled chunk sections and moving blocks, the
    /// distant sections picked this frame, the prepared entities, the block
    /// entities and particles in view.
    fn geometry(
        &mut self,
        class: Class,
        render: &mut rhi::backend::RenderPassEncoder,
        binding: &PackBinding,
    ) {
        let RenderMode::World { block_entities, .. } = self.mode else {
            return;
        };
        let frame = self.frame;
        let r = &mut *self.renderer;
        match class.source() {
            Source::Terrain => {
                let layer = match class {
                    Class::TerrainOpaque => Layer::Solid,
                    Class::TerrainCutout => Layer::Cutout,
                    _ => Layer::Translucent,
                };
                render.set_pipeline(&binding.pipeline);
                render.set_bind_groups(0, &binding.sets[..2]);
                render.set_bind_group(3, r.chunk_pipeline.atlas_set);
                r.terrain().draw(
                    render,
                    frame,
                    layer,
                    View::Camera,
                    Some(TERRAIN_RECORDS_SET),
                );
            }
            Source::Distant => {
                // Without targets it had nothing to draw, or is off.
                if self.distant_targets.is_none() {
                    return;
                }
                if let Some(distant) = &r.distant {
                    render.set_pipeline(&binding.pipeline);
                    render.set_bind_groups(0, &binding.sets[..2]);
                    distant.pipeline.draw_native(
                        render,
                        frame,
                        &distant.buffers,
                        class == Class::DistantTranslucent,
                    );
                }
            }
            Source::Entity => {
                r.entity_renderer.pack_binding = Some(*binding);
                r.entity_renderer.draw_native(render, frame, class);
                r.entity_renderer.pack_binding = None;
            }
            Source::BlockEntity => {
                let anchor = r.camera.anchor();
                r.block_entity_pipeline.pack_binding = Some(*binding);
                r.block_entity_pipeline
                    .draw(render, frame, anchor, block_entities.camera());
                r.block_entity_pipeline.pack_binding = None;
            }
            Source::Particle => {
                let translucent = class == Class::ParticleTranslucent;
                if r.particle_pipeline.has_layer(translucent) {
                    render.set_pipeline(&binding.pipeline);
                    render.set_bind_groups(0, &binding.sets);
                    r.particle_pipeline.draw_pack(render, frame, translucent);
                }
            }
        }
    }

    fn fog_color(&self) -> [f32; 4] {
        match self.mode {
            RenderMode::World { sky, .. } => sky.fog_color.extend(1.0).to_array(),
            RenderMode::MainMenu { .. } => self.clear_color,
        }
    }

    fn textures_ready(&mut self, textures: &Textures) -> Result<(), String> {
        match &mut self.iris {
            Some(iris) => iris.pack.bind_textures(&self.renderer.ctx.device, textures),
            None => Ok(()),
        }
    }

    fn engine_pass(&mut self, name: &str, target: Target<'_>) {
        if name.starts_with(vanilla::IRIS) {
            self.iris_pass(name, target);
            return;
        }
        let Some(pass) = VanillaPass::from_name(name) else {
            return;
        };
        match target {
            Target::Render(render) => self.render(pass, render),
            Target::Commands(encoder) => self.commands(pass, encoder),
        }
    }

    fn prepared(&mut self) {
        let took = self.since_last_stamp();
        self.cpu.push(("prepare".into(), took));
    }

    /// A native pack's passes count toward one `native` stamp, after its
    /// present pass, and an Iris pack's toward one `pack`, after its last,
    /// unless each is timed.
    fn pass_recorded(
        &mut self,
        encoder: &rhi::backend::CommandEncoder,
        name: &str,
        engine: Option<&str>,
    ) {
        let own = || Some(PassName::from(format!("pack/{name}")));
        let stamp: Option<PassName> = match (engine, &self.iris) {
            (Some(engine), iris) if iris.is_none() || !engine.starts_with(vanilla::IRIS) => {
                VanillaPass::from_name(engine)
                    .and_then(stamp)
                    .map(Into::into)
            }
            _ if self.time_pack_passes => own(),
            (engine, Some(iris)) => {
                (iris.pack.last_step == engine.unwrap_or(name)).then_some("pack".into())
            }
            (_, None) => (name == tools::PRESENT).then_some("native".into()),
        };
        if let Some(stamp) = stamp {
            let took = self.since_last_stamp();
            self.renderer.gpu_stamp(encoder, self.frame, stamp.clone());
            self.cpu.push((stamp, took));
        }
    }
}

/// The format of the engine image `name` in a frame drawn into a swapchain
/// of format `swapchain`.
pub(super) fn engine_format(
    name: &str,
    swapchain: rhi::backend::Format,
) -> Option<rhi::backend::Format> {
    let format = rhi::backend::texture_format;
    Some(match name {
        vanilla::SWAPCHAIN => swapchain,
        vanilla::DEPTH | vanilla::DISTANT_DEPTH => format(rhi::TextureFormat::Depth32Float),
        vanilla::DISTANT_COLOR => format(rhi::TextureFormat::Rgba8Unorm),
        _ => return None,
    })
}
