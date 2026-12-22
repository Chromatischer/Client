/// The blocks around the eye as voxels, for packs whose manifest asks for
/// them with `[engine] voxels`.
///
/// The voxel window is a box of whole 16³ sections with the eye's section in
/// its middle. Positions in it are in blocks from its lowest corner:
/// `voxel_position` gives a point's, and voxel `v` is the block between `v`
/// and `v + 1`. Sections fill in nearest first, over a few frames after the
/// pack starts, the eye moves or blocks change; one the window doesn't hold
/// yet reads as air under an open sky.
#import pomme::view::view

struct VoxelWindow {
    /// The world position of voxel (0, 0, 0). It moves by whole sections.
    origin: vec3<i32>,
    /// Sections still waiting: 0 once the window holds everything.
    pending: u32,
}

/// How rays and light see one block state.
struct VoxelMaterial {
    /// `VOXEL_*`.
    kind: u32,
    /// For `VOXEL_PARTIAL`, the solid octants: bit `x | y << 1 | z << 2`
    /// for the octant at the low (0) or high (1) half of each axis.
    octants: u32,
    /// The faces whose texture takes `tint`, a bit each by face number.
    tinted_faces: u32,
    /// Vanilla's light emission, 0 to 15.
    emission: u32,
    /// What light passing through keeps, linear: 1 for air, 0 for stone.
    transmission: vec3f,
    /// The color of the light the block gives, linear, its brightest
    /// channel 1.
    emission_color: vec3f,
    /// The tint of its tinted faces, linear: plains colors for the blocks
    /// biomes tint.
    tint: vec3f,
}

/// A box of voxels from `low` up to, but without, `high`.
struct VoxelBox {
    /// Whether it is one voxel holding a block that isn't `VOXEL_EMPTY`, or
    /// one that gives light. Otherwise every voxel in it is empty.
    occupied: bool,
    low: vec3<i32>,
    high: vec3<i32>,
}

/// Where a ray leaves a `VoxelBox`.
struct VoxelExit {
    /// How far along the ray, in lengths of its direction.
    distance: f32,
    /// The axis of the side it leaves by: 0 for x, 1 for y, 2 for z.
    axis: u32,
    /// The voxel it enters there.
    voxel: vec3<i32>,
}

/// Rays and light pass: air, and blocks without collision such as grass.
const VOXEL_EMPTY: u32 = 0u;
/// A full opaque cube.
const VOXEL_OPAQUE: u32 = 1u;
/// Some of the block's eight octants are solid (slabs, stairs):
/// `VoxelMaterial.octants`.
const VOXEL_PARTIAL: u32 = 2u;
/// A full cube whose texels are either opaque or clear (leaves, glass).
const VOXEL_CUTOUT: u32 = 3u;
/// Colored glass and the like: rays and light pass, filtered by
/// `VoxelMaterial.transmission`.
const VOXEL_TINTED: u32 = 4u;
const VOXEL_WATER: u32 = 5u;

/// A block state id (bits 0..15), sky light (16..19), block light (20..23)
/// and the code of the empty box around an empty voxel (24..31), addressed
/// by world position modulo the window's size.
@group(0) @binding(6) var voxels: texture_3d<u32>;
/// Per section, addressed likewise: its 4³ bricks that hold anything, 64
/// bits in `xy`; in `z`, bit 0 whether the window holds it, then the code
/// of the box of empty sections around an empty one; in `w`, its revision.
@group(0) @binding(7) var<storage, read> voxel_slots: array<vec4<u32>>;
/// Two words per block state.
@group(0) @binding(8) var<storage, read> voxel_materials: array<vec4<u32>>;
@group(0) @binding(9) var<uniform> voxel_window: VoxelWindow;

/// Voxels along each axis of the window.
fn voxel_size() -> vec3<i32> {
    return vec3<i32>(textureDimensions(voxels));
}

/// The window position of the point at eye-relative `position`.
fn voxel_position(position: vec3f) -> vec3f {
    return vec3f(view.origin - voxel_window.origin) + view.eye + position;
}

/// Whether voxel `v` is inside the window.
fn voxel_inside(v: vec3<i32>) -> bool {
    return all(v >= vec3<i32>(0)) && all(v < voxel_size());
}

/// `v` modulo `size`, for negative `v` too.
fn wrap(v: vec3<i32>, size: vec3<i32>) -> vec3<i32> {
    let r = v % size;
    return select(r, r + size, r < vec3<i32>(0));
}

/// The slot of voxel `v`'s section; all 0 outside the window.
fn slot(v: vec3<i32>) -> vec4<u32> {
    if (!voxel_inside(v)) {
        return vec4<u32>(0u);
    }
    let slots = voxel_size() / 16;
    let s = wrap((voxel_window.origin + v) >> vec3<u32>(4u), slots);
    return voxel_slots[u32(s.x + slots.x * (s.y + slots.y * s.z))];
}

/// Voxel `v` as stored.
fn raw(v: vec3<i32>) -> u32 {
    return textureLoad(voxels, wrap(voxel_window.origin + v, voxel_size()), 0).r;
}

/// Whether the brick of voxel `v` in its section's slot holds anything.
fn brick_occupied(s: vec4<u32>, v: vec3<i32>) -> bool {
    let b = (v >> vec3<u32>(2u)) & vec3<i32>(3);
    let bit = u32(b.x + 4 * (b.y + 4 * b.z));
    return ((select(s.y, s.x, bit < 32u) >> (bit & 31u)) & 1u) != 0u;
}

/// Whether the window holds the section of voxel `v`.
fn voxel_loaded(v: vec3<i32>) -> bool {
    return (slot(v).z & 1u) != 0u;
}

/// A number that changes whenever the section of voxel `v` does, blocks or
/// light: what a pack computed from it is out of date then. 0 means
/// nothing was ever there.
fn voxel_revision(v: vec3<i32>) -> u32 {
    return slot(v).w;
}

/// The block state of voxel `v`; 0, air, where the window holds none.
fn voxel_state(v: vec3<i32>) -> u32 {
    if (!voxel_loaded(v)) {
        return 0u;
    }
    return raw(v) & 0xffffu;
}

/// Vanilla's sky light in voxel `v`, 0 to 15; 15 where the window holds
/// nothing.
fn voxel_sky_light(v: vec3<i32>) -> u32 {
    if (!voxel_loaded(v)) {
        return 15u;
    }
    return (raw(v) >> 16u) & 15u;
}

/// Vanilla's block light in voxel `v`, 0 to 15.
fn voxel_block_light(v: vec3<i32>) -> u32 {
    if (!voxel_loaded(v)) {
        return 0u;
    }
    return (raw(v) >> 20u) & 15u;
}

/// The `VOXEL_*` kind of block state `state`.
fn voxel_kind(state: u32) -> u32 {
    return voxel_materials[state * 2u].x & 15u;
}

fn rgb8(packed: u32) -> vec3f {
    return unpack4x8unorm(packed).rgb;
}

/// How rays and light see block state `state`.
fn voxel_material(state: u32) -> VoxelMaterial {
    let a = voxel_materials[state * 2u];
    var m: VoxelMaterial;
    m.kind = a.x & 15u;
    m.octants = (a.x >> 4u) & 255u;
    m.tinted_faces = (a.x >> 12u) & 63u;
    m.emission = (a.x >> 18u) & 15u;
    m.transmission = rgb8(a.y);
    m.emission_color = rgb8(a.z);
    m.tint = rgb8(a.w);
    return m;
}

/// The sprite block state `state` shows on face `face`, for
/// `pomme::textures`. Faces are numbered down, up, north, south, west, east
/// (-y, +y, -z, +z, -x, +x).
fn voxel_face_sprite(state: u32, face: u32) -> u32 {
    let sprites = voxel_materials[state * 2u + 1u];
    return (sprites[min(face, 5u) / 2u] >> (16u * (face & 1u))) & 0xffffu;
}

/// Where on face `face`'s sprite the point `p` of a block (0 to 1 on each
/// axis) is, as vanilla lays a full cube's textures.
fn voxel_face_uv(face: u32, p: vec3f) -> vec2f {
    switch face {
        case 0u: { return vec2f(p.x, 1.0 - p.z); }
        case 1u: { return vec2f(p.x, p.z); }
        case 2u: { return vec2f(1.0 - p.x, 1.0 - p.y); }
        case 3u: { return vec2f(p.x, 1.0 - p.y); }
        case 4u: { return vec2f(p.z, 1.0 - p.y); }
        default: { return vec2f(1.0 - p.z, 1.0 - p.y); }
    }
}

/// The largest known box around voxel `v`, which is inside the window: only
/// `v` if it is occupied, otherwise voxels, bricks or sections of nothing
/// but air, so a ray crosses it in one step.
fn voxel_box(v: vec3<i32>) -> VoxelBox {
    let s = slot(v);
    var shift = 4u;
    var code = (s.z >> 1u) & 255u;
    if ((s.x | s.y) != 0u) {
        code = raw(v) >> 24u;
        shift = select(2u, 0u, brick_occupied(s, v));
        if (shift == 0u && code == 0u) {
            return VoxelBox(true, v, v + 1);
        }
    }
    // A code is 1 + x + 6y + 36z, each digit how far the box reaches from
    // the cell to either side within its parent of 4³ cells: `near` toward
    // the parent's closer side, which only the inner cells can, and `far`
    // toward the other. A section the window doesn't hold has none: it is
    // a box of its own.
    let digits = vec3<u32>(max(code, 1u) - 1u) / vec3<u32>(1u, 6u, 36u) % 6u;
    let world = voxel_window.origin + v;
    let cell = world >> vec3<u32>(shift);
    let place = cell & vec3<i32>(3);
    let inner = ((place + 1) & vec3<i32>(2)) != vec3<i32>(0);
    let near = select(vec3<i32>(0), vec3<i32>(digits / 3u), inner);
    let far = vec3<i32>(digits) - near * 3;
    let lower = place < vec3<i32>(2);
    let low = (cell - select(far, near, lower)) << vec3<u32>(shift);
    let high = (cell + select(near, far, lower) + 1) << vec3<u32>(shift);
    // Slots wrap around the window, so a box ends at its sides.
    return VoxelBox(
        false,
        max(low - voxel_window.origin, vec3<i32>(0)),
        min(high - voxel_window.origin, voxel_size()),
    );
}

/// Where the ray from window position `start` along `direction`, which passes
/// through `box`, leaves it. Stepping from box to box this way misses no
/// voxel:
///
///     var v = vec3<i32>(floor(start));
///     for (var i = 0u; i < 256u && voxel_inside(v); i++) {
///         let box = voxel_box(v);
///         if (box.occupied) { ... }
///         v = voxel_exit(box, start, direction).voxel;
///     }
fn voxel_exit(box: VoxelBox, start: vec3f, direction: vec3f) -> VoxelExit {
    let d = select(direction, vec3f(1e-20), abs(direction) < vec3f(1e-20));
    let up = d > vec3f(0.0);
    let t = (vec3f(select(box.low, box.high, up)) - start) / d;
    let axis = select(select(2u, 1u, t.y <= t.z), 0u, t.x <= t.y && t.x <= t.z);
    let distance = max(t[axis], 0.0);
    var voxel = clamp(vec3<i32>(floor(start + d * distance)), box.low, box.high - 1);
    voxel[axis] = select(box.low[axis] - 1, box.high[axis], up[axis]);
    return VoxelExit(distance, axis, voxel);
}
