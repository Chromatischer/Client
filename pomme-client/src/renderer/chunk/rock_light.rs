//! Where the light of a shader pack's shadow pass may come through rock. A
//! pack draws both sides of everything into its shadow maps, but light meets
//! the outside of solid blocks first, so the faces that look away from it
//! cast nothing the others don't. Only light that starts inside rock, where
//! the shadow view or the loaded world ends, leaves it by such a face.

use std::collections::{HashMap, HashSet};

use glam::{DVec3, Vec3};

use super::occlusion_graph::VisibilitySet;
use crate::position::ChunkPos;

/// The light a shadow pass draws from.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// The direction toward it.
    pub toward: Vec3,
    /// The shadow view's planes, normals inward, relative to `eye`.
    pub planes: [[f32; 4]; 6],
    pub eye: DVec3,
}

impl Light {
    /// Whether the light has turned far enough since `earlier` to come
    /// through other sections.
    pub fn turned_since(&self, earlier: &Self) -> bool {
        /// Half a degree, two seconds of the sun's way.
        const COS: f32 = 0.999_96;
        self.toward.dot(earlier.toward) < COS
    }
}

/// How far the eye may move before the next [`compute`], in blocks.
const EYE_MARGIN: f32 = 24.0;

/// Each loaded column's sections `light` may reach through rock, a bit each.
pub fn compute(
    section_vis: &HashMap<(ChunkPos, i32), VisibilitySet>,
    columns: &HashSet<ChunkPos>,
    light: &Light,
    min_y: i32,
    section_count: i32,
) -> HashMap<ChunkPos, u32> {
    let Some(world) = World::new(section_vis, columns, light, min_y, section_count) else {
        return HashMap::new();
    };
    let masks = columns.iter().map(|&pos| {
        let (x, z) = (pos.x - world.corner[0], pos.z - world.corner[1]);
        let mask = (0..section_count)
            .filter(|&y| world.lights_through([x, y, z], light.toward))
            .fold(0, |mask, y| mask | 1 << y);
        (pos, mask)
    });
    masks.collect()
}

/// Where the loaded sections hold rock, opaque blocks, in a box around them.
struct World {
    corner: [i32; 2],
    size: [i32; 3],
    cells: Vec<Cell>,
}

#[derive(Clone, Copy)]
struct Cell {
    holds_rock: bool,
    /// Light may start inside or beyond it: it reaches out of the shadow
    /// view, or it isn't meshed, so nothing in it is drawn.
    start: bool,
}

impl World {
    fn new(
        section_vis: &HashMap<(ChunkPos, i32), VisibilitySet>,
        columns: &HashSet<ChunkPos>,
        light: &Light,
        min_y: i32,
        section_count: i32,
    ) -> Option<Self> {
        let first = columns.iter().next()?;
        let (mut min, mut max) = ([first.x, first.z], [first.x, first.z]);
        for pos in columns {
            min = [min[0].min(pos.x), min[1].min(pos.z)];
            max = [max[0].max(pos.x), max[1].max(pos.z)];
        }
        // The planes the light comes in through.
        let near = light
            .planes
            .iter()
            .filter(|&&[x, y, z, _]| Vec3::new(x, y, z).dot(light.toward) < -1e-3);
        let size = [max[0] - min[0] + 1, section_count, max[1] - min[1] + 1];
        let mut cells = Vec::with_capacity(size.iter().product::<i32>() as usize);
        for x in min[0]..=max[0] {
            for z in min[1]..=max[1] {
                let pos = ChunkPos::new(x, z);
                let loaded = columns.contains(&pos);
                for y in 0..section_count {
                    let vis = section_vis.get(&(pos, y)).filter(|_| loaded);
                    let middle = DVec3::new(
                        f64::from(x * 16 + 8),
                        f64::from(min_y + y * 16 + 8),
                        f64::from(z * 16 + 8),
                    );
                    let middle = (middle - light.eye).as_vec3();
                    let inside = near.clone().all(|&[x, y, z, w]| {
                        let reach = 8.0 * (x.abs() + y.abs() + z.abs()) + EYE_MARGIN;
                        middle.dot(Vec3::new(x, y, z)) + w >= reach
                    });
                    cells.push(Cell {
                        holds_rock: vis.is_none_or(|vis| vis.holds_opaque()),
                        start: vis.is_none() || !inside,
                    });
                }
            }
        }
        Some(Self {
            corner: min,
            size,
            cells,
        })
    }

    /// What `at` holds, counted from the box's corner.
    fn cell(&self, [x, y, z]: [i32; 3]) -> Cell {
        let [w, h, d] = self.size;
        if !(0..h).contains(&y) {
            // Only air above and below the world.
            return Cell {
                holds_rock: false,
                start: true,
            };
        }
        if !(0..w).contains(&x) || !(0..d).contains(&z) {
            // Anything, past the loaded world.
            return Cell {
                holds_rock: true,
                start: true,
            };
        }
        self.cells[((x * d + z) * h + y) as usize]
    }

    /// Whether light from `toward` may reach the section `at` without leaving
    /// the rock it starts in.
    fn lights_through(&self, at: [i32; 3], toward: Vec3) -> bool {
        let at = Vec3::from_array(at.map(|c| c as f32));
        // The section's box moves up the light's way half its size a step,
        // over eight sections at most, which all its light crosses there.
        for step in 0.. {
            let moved = at + toward * (0.5 * step as f32);
            let low = moved.floor();
            let over = moved - low;
            let (mut rock, mut started) = (false, true);
            for corner in 0..8 {
                let axis = |i: usize| corner >> i & 1;
                if (0..3).any(|i| axis(i) == 1 && over[i] < 1e-3) {
                    continue;
                }
                let cell = self.cell([0, 1, 2].map(|i| low[i] as i32 + axis(i)));
                if cell.start && cell.holds_rock {
                    return true;
                }
                rock |= cell.holds_rock;
                started &= cell.start;
            }
            if !rock || started {
                return false;
            }
        }
        unreachable!("the light's way leaves the loaded world")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::chunk::occlusion_graph::compute_visibility;

    const SECTIONS: i32 = 8;

    /// A square of columns whose sections `opaque` fills, block by block in
    /// world coordinates.
    struct Blocks {
        sets: HashMap<(ChunkPos, i32), VisibilitySet>,
        columns: HashSet<ChunkPos>,
    }

    impl Blocks {
        fn new(radius: i32, opaque: impl Fn(i32, i32, i32) -> bool) -> Self {
            let mut sets = HashMap::new();
            let mut columns = HashSet::new();
            for x in -radius..=radius {
                for z in -radius..=radius {
                    let pos = ChunkPos::new(x, z);
                    columns.insert(pos);
                    for y in 0..SECTIONS {
                        let block = |c: i32, i: usize| c * 16 + i as i32;
                        let vis = compute_visibility(|bx, by, bz| {
                            opaque(block(x, bx), block(y, by), block(z, bz))
                        });
                        sets.insert((pos, y), vis);
                    }
                }
            }
            Self { sets, columns }
        }

        fn lit_through(&self, light: &Light) -> impl Fn(i32, i32, i32) -> bool + use<> {
            let masks = compute(&self.sets, &self.columns, light, 0, SECTIONS);
            move |x, y, z| masks[&ChunkPos::new(x, z)] & 1 << y != 0
        }
    }

    /// A light whose view holds the whole world, but for what lies more than
    /// `near` blocks up its way from the eye.
    fn light(toward: Vec3, near: f32) -> Light {
        let toward = toward.normalize();
        let mut planes = [[0.0, 0.0, 0.0, 1e6]; 6];
        planes[4] = (-toward).extend(near).to_array();
        Light {
            toward,
            planes,
            eye: DVec3::new(8.0, 64.0, 8.0),
        }
    }

    #[test]
    fn light_starts_in_rock_where_the_view_or_the_world_ends() {
        let world = Blocks::new(6, |_, y, _| y < 64);
        let past_the_world = world.lit_through(&light(Vec3::new(-1.0, 1.0, 0.0), 1e4));
        assert!(!past_the_world(0, 3, 0));
        assert!(past_the_world(-6, 1, 0));
        let up = Vec3::new(0.0, 1.0, 0.0);
        let from_the_sky = world.lit_through(&light(up, 40.0 + EYE_MARGIN));
        assert!(!from_the_sky(0, 1, 0));
        let from_the_ground = world.lit_through(&light(up, -16.0 + EYE_MARGIN));
        assert!(from_the_ground(0, 1, 0));
    }

    #[test]
    fn light_may_start_in_a_section_not_meshed_yet() {
        let mut world = Blocks::new(4, |_, y, _| y < 64);
        for y in 2..SECTIONS {
            world.sets.remove(&(ChunkPos::new(0, 0), y));
        }
        let lit_through = world.lit_through(&light(Vec3::new(0.0, 1.0, 0.0), 1e4));
        assert!(lit_through(0, 0, 0));
        assert!(!lit_through(2, 0, 0));
    }

    /// Wherever light first meets a surface from inside rock, its section is
    /// known for it.
    #[test]
    fn whatever_light_leaves_rock_by_is_known() {
        // Caves and hills from a few waves.
        let opaque = |x: i32, y: i32, z: i32| {
            let [x, y, z] = [x, y, z].map(|c| c as f32);
            let hill = 70.0 + 20.0 * (x * 0.05).sin() + 15.0 * (z * 0.07).cos();
            let cave = (x * 0.11).sin() + (y * 0.17).cos() + (z * 0.13).sin();
            y < hill && cave < 1.5
        };
        let radius = 5;
        let world = Blocks::new(radius, opaque);
        let bounds = (-radius * 16)..(radius * 16 + 16);
        let solid = |p: Vec3| {
            let [x, y, z] = p.floor().to_array().map(|c| c as i32);
            opaque(x, y, z)
        };
        let mut rng = fastrand::Rng::with_seed(7);
        let (mut left, mut outside) = (0, 0);
        for (toward, near) in [
            (Vec3::new(0.4, 1.0, 0.3), 45.0),
            (Vec3::new(-0.9, 0.5, 0.2), 45.0),
            (Vec3::new(0.02, 1.0, -0.5), 1e4),
            (Vec3::new(1.0, 0.2, 1.0), 60.0),
        ] {
            let light = light(toward, near + EYE_MARGIN);
            let lit_through = world.lit_through(&light);
            let sides = -radius..=radius;
            for (x, z) in sides
                .clone()
                .flat_map(|x| sides.clone().map(move |z| (x, z)))
            {
                outside += (0..SECTIONS).filter(|&y| !lit_through(x, y, z)).count();
            }
            let eye = light.eye.as_vec3();
            let inside = |p: Vec3| {
                bounds.contains(&(p.x.floor() as i32))
                    && bounds.contains(&(p.z.floor() as i32))
                    && (0.0..200.0).contains(&p.y)
                    && (p - eye).dot(light.toward) <= near
            };
            for _ in 0..10_000 {
                let side = |rng: &mut fastrand::Rng| {
                    rng.f32() * (2 * radius + 1) as f32 * 16.0 - (radius * 16) as f32
                };
                let mut at = Vec3::new(
                    side(&mut rng),
                    rng.f32() * (SECTIONS * 16) as f32,
                    side(&mut rng),
                );
                // The last change on the way up, and whether it is the way
                // out of rock.
                let mut surface = None;
                while inside(at) {
                    let next = at + light.toward * 0.05;
                    if inside(next) && solid(next) != solid(at) {
                        surface = solid(next).then_some(next);
                    }
                    at = next;
                }
                let Some(rock) = surface else { continue };
                let [x, y, z] = rock.floor().to_array().map(|c| (c as i32).div_euclid(16));
                assert!(lit_through(x, y, z), "{rock} toward {toward}");
                left += 1;
            }
        }
        assert!(
            left > 1000 && outside > 500,
            "{left} left, {outside} outside"
        );
    }
}
