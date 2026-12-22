//! How rays and light see each block state (`pomme::voxels::voxel_material`):
//! built once per block table and atlas, from the states' shapes, models and
//! names.

use glam::Vec3;

use crate::physics::block_shape::LocalBox;
use crate::renderer::chunk::atlas::AtlasUVMap;
use crate::world::block::FluidKind;
use crate::world::block::model::{BakedQuad, Direction};
use crate::world::block::render_assets::{BlockRenderView, ModelSeed, Tint};

/// Rays and light pass through.
const KIND_EMPTY: u32 = 0;
/// A full opaque cube.
const KIND_OPAQUE: u32 = 1;
/// Some of the block's eight octants are solid (slabs, stairs).
const KIND_PARTIAL: u32 = 2;
/// A full cube whose texels are either opaque or clear (leaves, glass): a
/// ray tests the texels where it enters and leaves.
const KIND_CUTOUT: u32 = 3;
/// Colored glass and the like: rays and light pass, filtered by its color.
const KIND_TINTED: u32 = 4;
const KIND_WATER: u32 = 5;

/// One state's material, as `pomme::voxels::voxel_material` decodes it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Material {
    /// x: kind (4 bits), solid octants (8), tinted faces (6, `Direction`
    /// order), emission level (4); y: transmission, z: emission color, w:
    /// tint, each as linear RGB8.
    a: [u32; 4],
    /// The atlas sprite of each face, two per word in `Direction` order.
    b: [u32; 4],
}

/// The materials being built, by state id: a part each frame, since the
/// tens of thousands of states take longer than a frame has.
#[derive(Default)]
pub struct Builder {
    /// Whether a ray or light may find anything in a voxel of the state, so
    /// its section's bricks and boxes count it.
    pub occupied: Vec<bool>,
}

impl Builder {
    /// How many states are built, from the first on.
    pub fn done(&self) -> usize {
        self.occupied.len()
    }

    /// Builds up to `count` more states and returns their materials, none
    /// once every state is built. Every call takes the same block table and
    /// atlas.
    pub fn advance(
        &mut self,
        view: BlockRenderView<'_>,
        uv_map: &AtlasUVMap,
        count: usize,
    ) -> Vec<Material> {
        let table = view.block_state_table();
        let states = table.state_count();
        let done = self.done();
        let mut built = Vec::with_capacity(count);
        for id in done..states.min(done + count) {
            let material = table
                .try_state(id as u32)
                .map(|state| state_material(view, uv_map, state))
                .unwrap_or_default();
            let kind = material.a[0] & 0xF;
            let emission = material.a[0] >> 18 & 0xF;
            self.occupied.push(kind != KIND_EMPTY || emission > 0);
            built.push(material);
        }
        built
    }
}

fn state_material(
    view: BlockRenderView<'_>,
    uv_map: &AtlasUVMap,
    state: pomme_block::BlockState,
) -> Material {
    let data = view.block_state_table().block_state_data(state);
    let name = data.id();
    let light = data.light_props();
    let quads = view
        .model_quads(state, ModelSeed::First)
        .unwrap_or_default();
    let full_cube = view
        .get_baked_model(state, ModelSeed::First)
        .is_some_and(|m| m.is_full_cube);

    // The first quad facing each way names that face's sprite; later ones
    // are overlays.
    let mut sprites = [0u16; 6];
    let mut seen = [false; 6];
    let mut tinted_faces = 0u32;
    let mut tint = Vec3::ONE;
    let mut any_cutout = false;
    let mut any_translucent = false;
    for quad in &quads {
        let region = uv_map.region(quad.texture);
        any_cutout |= !region.opaque;
        any_translucent |= region.translucent;
        let face = quad_face(quad) as usize;
        if !seen[face] {
            seen[face] = true;
            sprites[face] = region.sprite;
            if let Some(color) = tint_color(quad.tint) {
                tinted_faces |= 1 << face;
                tint = color;
            }
        }
    }
    // Fluids have no model; their still texture stands for every face,
    // where rays meet them in reflections and bounces.
    let fluid = match name {
        "lava" => Some("lava_still"),
        "water" | "bubble_column" => Some("water_still"),
        _ => None,
    };
    if quads.is_empty() {
        // Block entities such as chests have collision but draw outside
        // the terrain atlas. Use their particle material for secondary
        // rays so the missing-texture checker never bounces magenta.
        let texture = fluid
            .or_else(|| {
                let faces = view.get_textures(state)?;
                Some(faces.particle.as_deref().unwrap_or(&faces.top))
            })
            .filter(|name| uv_map.has_region(name))
            .unwrap_or(match name {
                "chest" | "trapped_chest" => "oak_planks",
                "ender_chest" => "obsidian",
                _ => "stone",
            });
        sprites = [uv_map.get_region(texture).sprite; 6];
    }
    // Faces no quad covers take the first sprite found.
    if let Some(first) = seen.iter().position(|&s| s) {
        for face in 0..6 {
            if !seen[face] {
                sprites[face] = sprites[first];
            }
        }
    }

    let mut transmission = Vec3::ZERO;
    // A ray stays under water as it crosses kelp or seagrass. Keep the
    // solid octants of waterlogged blocks that have a collision shape.
    let (kind, octants) = if data.fluid().kind == FluidKind::Water && !data.has_collision() {
        transmission = Vec3::new(0.80, 0.93, 0.96);
        (KIND_WATER, 0)
    } else if name == "lava" {
        (KIND_OPAQUE, 0xFF)
    } else if data.is_air() || data.is_invisible() {
        transmission = Vec3::ONE;
        (KIND_EMPTY, 0)
    } else if let Some(color) = glass_color(name) {
        transmission = color;
        (KIND_TINTED, 0)
    } else if full_cube && any_translucent {
        transmission = Vec3::splat(0.8);
        (KIND_TINTED, 0)
    } else if full_cube && any_cutout {
        transmission = Vec3::ONE;
        (KIND_CUTOUT, 0)
    } else {
        // By what stops things, not the outline: grass and flowers, which
        // have none, are air to rays.
        let octants = if data.has_collision() {
            data.collision_boxes().map_or(0xFF, octant_mask)
        } else {
            0
        };
        match octants {
            0 => {
                transmission = Vec3::ONE;
                (KIND_EMPTY, 0)
            }
            0xFF => (KIND_OPAQUE, 0xFF),
            _ => {
                // Light goes past partial blocks unless they stop it all.
                if light.dampening < 15 {
                    transmission = Vec3::ONE;
                }
                (KIND_PARTIAL, octants)
            }
        }
    };
    // Leaves dim light a little, as vanilla's does.
    if kind == KIND_CUTOUT && name.ends_with("_leaves") {
        transmission = Vec3::splat(0.85);
    }

    let emission = u32::from(light.emission.min(15));
    let emission_color = if emission > 0 {
        emission_color(name)
    } else {
        Vec3::ZERO
    };
    Material {
        a: [
            kind | octants << 4 | tinted_faces << 12 | emission << 18,
            rgb8(transmission),
            rgb8(emission_color),
            rgb8(tint),
        ],
        b: [
            u32::from(sprites[0]) | u32::from(sprites[1]) << 16,
            u32::from(sprites[2]) | u32::from(sprites[3]) << 16,
            u32::from(sprites[4]) | u32::from(sprites[5]) << 16,
            0,
        ],
    }
}

/// The face a quad shows, from its winding.
fn quad_face(quad: &BakedQuad) -> Direction {
    let [p0, p1, p2, _] = quad.positions.map(Vec3::from);
    let normal = (p1 - p0).cross(p2 - p0);
    if normal.length_squared() < 1e-12 {
        return quad.cullface.unwrap_or(Direction::Up);
    }
    Direction::approximate_nearest(normal.as_dvec3())
}

/// Which of the block's octants `boxes` fill some of: bit `x | y << 1
/// | z << 2` for the octant at the low (0) or high (1) half of each axis.
fn octant_mask(boxes: &[LocalBox]) -> u32 {
    let mut mask = 0;
    for octant in 0..8u32 {
        let lo = [
            f64::from(octant & 1) * 0.5,
            f64::from(octant >> 1 & 1) * 0.5,
            f64::from(octant >> 2 & 1) * 0.5,
        ];
        let covered: f64 = boxes
            .iter()
            .map(|b| {
                (0..3)
                    .map(|axis| (b[axis + 3].min(lo[axis] + 0.5) - b[axis].max(lo[axis])).max(0.0))
                    .product::<f64>()
            })
            .sum();
        if covered >= 0.0625 {
            mask |= 1 << octant;
        }
    }
    mask
}

/// The biome-free tint of a tinted face: plains grass, foliage and water.
fn tint_color(tint: Tint) -> Option<Vec3> {
    let srgb = match tint {
        Tint::None => return None,
        Tint::Grass | Tint::DoubleGrass => 0x91BD59,
        Tint::Foliage => 0x77AB2F,
        Tint::DryFoliage => 0xA2763A,
        Tint::Water => 0x3F76E4,
        Tint::Constant(color) => color & 0xFF_FFFF,
        Tint::Redstone => 0xC80000,
        Tint::Stem => 0xC0A030,
    };
    Some(srgb_linear(srgb))
}

/// What light passing through a colored block keeps: its dye color,
/// saturated, most of its own channel, so a red pane casts clear red.
fn glass_color(name: &str) -> Option<Vec3> {
    let srgb = match name {
        "ice" | "frosted_ice" => return Some(Vec3::new(0.78, 0.9, 1.0)),
        "slime_block" => return Some(Vec3::new(0.42, 0.9, 0.32)),
        "honey_block" => return Some(Vec3::new(1.0, 0.62, 0.1)),
        "tinted_glass" => return Some(Vec3::new(0.1, 0.08, 0.12)),
        _ => {
            let dye = name
                .strip_suffix("_stained_glass")
                .or_else(|| name.strip_suffix("_stained_glass_pane"))?;
            dye_color(dye)?
        }
    };
    let c = srgb_linear(srgb);
    let m = c.max_element().max(1e-4);
    Some(c / m * m.powf(0.15))
}

/// Vanilla `DyeColor` texture colors.
fn dye_color(dye: &str) -> Option<u32> {
    Some(match dye {
        "white" => 0xF9FFFE,
        "orange" => 0xF9801D,
        "magenta" => 0xC74EBD,
        "light_blue" => 0x3AB3DA,
        "yellow" => 0xFED83D,
        "lime" => 0x80C71F,
        "pink" => 0xF38BAA,
        "gray" => 0x474F52,
        "light_gray" => 0x9D9D97,
        "cyan" => 0x169C9C,
        "purple" => 0x8932B8,
        "blue" => 0x3C44AA,
        "brown" => 0x835432,
        "green" => 0x5E7C16,
        "red" => 0xB02E26,
        "black" => 0x1D1D21,
        _ => return None,
    })
}

/// The color of the light a block gives, brightest channel 1.
fn emission_color(name: &str) -> Vec3 {
    let warm = Vec3::new(1.0, 0.58, 0.26);
    let soul = Vec3::new(0.25, 0.78, 1.0);
    let copper = Vec3::new(0.45, 1.0, 0.38);
    let violet = Vec3::new(0.62, 0.22, 1.0);
    if name.starts_with("soul_") {
        return soul;
    }
    if name.starts_with("copper_") && (name.ends_with("torch") || name.ends_with("lantern")) {
        return copper;
    }
    if name.ends_with("candle") || name.ends_with("candle_cake") {
        return Vec3::new(1.0, 0.64, 0.3);
    }
    if name.contains("amethyst") {
        return Vec3::new(0.72, 0.4, 1.0);
    }
    match name {
        "redstone_torch" | "redstone_wall_torch" | "redstone_ore" | "deepslate_redstone_ore" => {
            Vec3::new(1.0, 0.08, 0.03)
        }
        "redstone_lamp" => Vec3::new(1.0, 0.7, 0.4),
        "glowstone" => Vec3::new(1.0, 0.76, 0.36),
        "sea_lantern" | "conduit" | "beacon" => Vec3::new(0.6, 0.92, 1.0),
        "shroomlight" => Vec3::new(1.0, 0.5, 0.2),
        "lava" | "magma_block" => Vec3::new(1.0, 0.34, 0.06),
        "ochre_froglight" => Vec3::new(1.0, 0.8, 0.42),
        "verdant_froglight" => Vec3::new(0.52, 1.0, 0.5),
        "pearlescent_froglight" => Vec3::new(1.0, 0.6, 0.95),
        "end_rod" => Vec3::new(1.0, 0.9, 1.0),
        "crying_obsidian" | "nether_portal" | "respawn_anchor" | "ender_chest"
        | "enchanting_table" => violet,
        "glow_lichen" => Vec3::new(0.55, 1.0, 0.8),
        "sea_pickle" => Vec3::new(0.5, 1.0, 0.7),
        "cave_vines" | "cave_vines_plant" => Vec3::new(1.0, 0.68, 0.28),
        "sculk_catalyst" | "sculk_sensor" | "calibrated_sculk_sensor" | "sculk_shrieker" => {
            Vec3::new(0.25, 0.85, 0.85)
        }
        "end_portal" | "end_gateway" => Vec3::new(0.45, 0.9, 0.8),
        "brewing_stand" => Vec3::new(1.0, 0.85, 0.4),
        "light" => Vec3::new(1.0, 0.92, 0.8),
        "firefly_bush" => Vec3::new(0.9, 1.0, 0.45),
        _ => warm,
    }
}

fn srgb_linear(rgb: u32) -> Vec3 {
    let channel = |c: u32| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    Vec3::new(
        channel(rgb >> 16 & 0xFF),
        channel(rgb >> 8 & 0xFF),
        channel(rgb & 0xFF),
    )
}

fn rgb8(c: Vec3) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    q(c.x) | q(c.y) << 8 | q(c.z) << 16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octants_of_slabs_and_stairs() {
        let bottom = [[0.0, 0.0, 0.0, 1.0, 0.5, 1.0]];
        assert_eq!(octant_mask(&bottom), 0b0011_0011);
        let stair = [
            [0.0, 0.0, 0.0, 1.0, 0.5, 1.0],
            [0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        ];
        assert_eq!(octant_mask(&stair), 0b1111_0011);
        let flower = [[0.3125, 0.0, 0.3125, 0.6875, 0.625, 0.6875]];
        assert_eq!(octant_mask(&flower), 0);
    }

    #[test]
    fn a_red_pane_passes_red() {
        let red = glass_color("red_stained_glass_pane").unwrap();
        assert!(red.x > 0.6 && red.y < 0.1 && red.z < 0.1, "{red}");
        assert!(glass_color("stone").is_none());
    }
}
