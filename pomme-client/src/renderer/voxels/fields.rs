//! Nested axis-aligned distance fields: for every empty voxel, brick and
//! section, an empty box around it that a ray can leave in one step
//! (`pomme::voxels::voxel_box`). Each level has parents of 4³ children, and
//! a box stays inside its parent, so an edit changes only the parents that
//! hold it. A box is known empty throughout, never the union of six empty
//! lines, which can hide a diagonal hit. See Ulschmid et al.,
//! doi:10.1111/cgf.70413.

use glam::IVec3;

/// A child on an outer face has four possible intervals along that
/// axis. An inner child has two choices on its near side and three on
/// its far side. Reflect the upper half so both fit one base-six digit.
/// Three digits plus a nonempty sentinel fit in the unused voxel byte.
fn interval(p: usize, low: u32, high: u32) -> u32 {
    if p < 2 {
        low * 3 + high
    } else {
        high * 3 + low
    }
}

/// Grow a box a slab at a time, keeping it inside its parent. Expanding
/// horizontally first gives long jumps along floors and ceilings.
fn field(occupied: u64, i: usize) -> u32 {
    let mut mask = 1u64 << i;
    let mut code = 1;
    for (shift, place) in [(0, 1), (4, 36), (2, 6)] {
        let p = (i >> shift) & 3;
        let stride = 1 << shift;
        let mut low = 0;
        let mut high = 0;
        while low < p as u32 && (mask >> stride) & occupied == 0 {
            mask |= mask >> stride;
            low += 1;
        }
        while high < 3 - p as u32 && (mask << stride) & occupied == 0 {
            mask |= mask << stride;
            high += 1;
        }
        code += place * interval(p, low, high);
    }
    code
}

/// Scatter a brick or cell index from the 4³ mask into a 16³ section.
fn offset(i: usize) -> usize {
    (i & 3) | ((i & 12) << 2) | ((i & 48) << 4)
}

/// Direct-mapped cache shared by sections with the same layout. The full
/// 64-bit occupancy is the key, so collisions can only cost a cache miss.
/// Light and material changes never reuse the low 24 bits of a voxel.
pub struct Fields {
    entries: Vec<(u64, [u8; 64])>,
}

impl Fields {
    pub fn new() -> Self {
        Self {
            entries: vec![(u64::MAX, [0; 64]); 1024],
        }
    }

    /// The empty boxes for all children of one 4³ parent.
    fn get(&mut self, mask: u64) -> &[u8; 64] {
        let index = mask.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54;
        let (key, codes) = &mut self.entries[index as usize];
        if *key != mask {
            *key = mask;
            *codes = std::array::from_fn(|i| {
                if mask & (1 << i) == 0 {
                    field(mask, i) as u8
                } else {
                    0
                }
            });
        }
        codes
    }

    /// Replicate an empty brick's field in all its cells. In a nonempty
    /// brick, store the finer voxel field instead.
    pub fn encode(&mut self, out: &mut [u32], bricks: u64, cells: &[u64; 64]) {
        if bricks == 0 {
            return;
        }
        let coarse = *self.get(bricks);
        for (b, &mask) in cells.iter().enumerate() {
            if mask == u64::MAX {
                continue;
            }
            let base = offset(b) * 4;
            if mask == 0 {
                let code = u32::from(coarse[b]) << 24;
                for i in 0..64 {
                    out[base + offset(i)] |= code;
                }
            } else {
                for (i, &code) in self.get(mask).iter().enumerate() {
                    out[base + offset(i)] |= u32::from(code) << 24;
                }
            }
        }
    }
}

/// Fills in the coarsest level, the boxes of empty sections, in bits 1 to 8
/// of each slot's third word. The slot grid wraps, so the 4³ parents are
/// aligned to slots, which needs a grid of whole parents. A slot waiting
/// for its section counts as occupied: what it holds isn't known.
pub fn sections(gpu: &mut [[u32; 4]], size: IVec3, fields: &mut Fields) {
    debug_assert_eq!(size & IVec3::splat(3), IVec3::ZERO);
    let sx = size.x as usize;
    let plane = sx * size.y as usize;
    let offsets: [usize; 64] =
        std::array::from_fn(|i| (i & 3) + ((i >> 2) & 3) * sx + (i >> 4) * plane);
    for z in (0..size.z as usize).step_by(4) {
        for y in (0..size.y as usize).step_by(4) {
            for x in (0..sx).step_by(4) {
                let start = x + y * sx + z * plane;
                let mut mask = 0u64;
                for (i, &off) in offsets.iter().enumerate() {
                    let [a, b, valid, _] = gpu[start + off];
                    if a | b != 0 || valid == 0 {
                        mask |= 1 << i;
                    }
                }
                let codes = fields.get(mask);
                let mut empty = !mask;
                while empty != 0 {
                    let i = empty.trailing_zeros() as usize;
                    gpu[start + offsets[i]][2] |= u32::from(codes[i]) << 1;
                    empty &= empty - 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(mut code: u32, i: usize) -> [(usize, usize); 3] {
        assert!((1..=216).contains(&code));
        code -= 1;
        std::array::from_fn(|axis| {
            let p = (i >> (axis * 2)) & 3;
            let digit = (code % 6) as usize;
            code /= 6;
            let near = if p == 1 || p == 2 { digit / 3 } else { 0 };
            let far = digit - near * 3;
            if p < 2 {
                (p - near, p + far)
            } else {
                (p - far, p + near)
            }
        })
    }

    #[test]
    fn empty_boxes_contain_the_origin_and_exclude_diagonal_blockers() {
        for mask in (0..64).map(|i| 1u64 << i).chain([
            0,
            0xaaaa_5555_aaaa_5555,
            0x8001_8421_4444_2222,
            0xffff_0000_0000_ffff,
        ]) {
            for i in 0..64 {
                if mask & (1 << i) != 0 {
                    continue;
                }
                let axes = bounds(field(mask, i), i);
                for (axis, &(a, b)) in axes.iter().enumerate() {
                    assert!(b < 4 && (a..=b).contains(&((i >> (2 * axis)) & 3)));
                }
                if mask == 0 {
                    assert_eq!(axes, [(0, 3); 3]);
                }
                for j in 0..64 {
                    if axes
                        .iter()
                        .enumerate()
                        .all(|(a, &(lo, hi))| (lo..=hi).contains(&((j >> (2 * a)) & 3)))
                    {
                        assert_eq!(mask & (1 << j), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn cached_fields_survive_light_changes_and_mask_collisions() {
        let mut fields = Fields::new();
        let mut cells = [0; 64];
        for i in 1..=2048u64 {
            for mask in [i, 1] {
                cells[0] = mask;
                let mut out = [i as u32; 4096];
                fields.encode(&mut out, 1, &cells);
                for j in 0..64 {
                    let code = if mask & (1 << j) == 0 {
                        field(mask, j)
                    } else {
                        0
                    };
                    assert_eq!(out[offset(j)], i as u32 | (code << 24));
                }
            }
        }
    }

    #[test]
    fn an_edit_invalidates_boxes_at_each_scale_and_preserves_light() {
        let mut fields = Fields::new();
        let mut gpu = [[0, 0, 1, 0]; 64];
        sections(&mut gpu, IVec3::splat(4), &mut fields);
        assert_eq!(bounds(gpu[0][2] >> 1, 0)[0], (0, 3));
        gpu = [[0, 0, 1, 0]; 64];
        gpu[2][0] = 4;
        sections(&mut gpu, IVec3::splat(4), &mut fields);
        assert_eq!(bounds(gpu[0][2] >> 1, 0)[0], (0, 1));
        let mut out = [0x00ab_1234; 4096];
        let mut cells = [0; 64];
        cells[2] = 4;
        fields.encode(&mut out, 4, &cells);
        assert!(out.iter().all(|v| v & 0x00ff_ffff == 0x00ab_1234));
        assert_eq!(bounds(out[0] >> 24, 0)[0], (0, 1));
        assert_eq!(bounds(out[8] >> 24, 0)[0], (0, 1));
        assert_eq!(out[10] >> 24, 0);
    }
}
