# Native shader packs

A native pack is a folder with a `pomme-shader.toml` manifest and WGSL
modules under `src/`. Selecting it as the shader pack (the same option that
selects an Iris pack) builds it with `pomme-shader` on a worker thread,
while the game keeps drawing what it drew; the pack draws from the first
frame after its build is done. A pack that doesn't build is not drawn, and
every finding is logged with its code, the file and line, and how to fix
it.

The pipelines a build makes are kept in a pipeline cache under the data
folder's `cache/pipelines/`, one file per pack, so selecting the pack again
or restarting the game skips compiling them. Editing the pack, its options,
updating the client or changing the GPU or driver starts the cache over;
the folder is safe to delete.

This engine runs a pack's passes after the vanilla world frame:
**geometry** passes draw the world's terrain, distant terrain, entities,
block entities and particles again with the pack's own WGSL, into the
pack's textures;
**full-screen**, **compute** and **copy** passes read those, what vanilla
drew and its depth, and write the pack's textures; and a **present** pass
becomes the frame. The hand, outlines, post effects and the GUI then draw
over it as they do without a pack. Pack options, shadow and hand views,
the sky and items are part of the format but not run yet; a manifest that
uses them is refused with `E0102`, `E0106` or `E0107`, saying what brings
them.

## Manifest

```toml
format = 1                   # the manifest format, always 1
id = "example"               # lowercase letters, digits, `_`, `-`, `.`
name = "Example"
version = "0.1.0"
catalog = "1.0"              # the `pomme::*` modules the pack is written against

[engine]                     # optional: what the pack asks of the engine
voxels = [256, 256, 256]     # the blocks around the eye, for `pomme::voxels` (see below)

[resources.bright]           # a texture the pack owns; the name is a WGSL identifier
kind = "texture"
format = "rgba16float"       # see the list below
size = "screen / 2"          # "screen", "output", an expression, or [width, height]
mips = 1                     # 1 to 16, or "full" for a fixed size; optional
clear = [0.0, 0.0, 0.0, 0.0] # optional: the first pass drawing into it each
                             # frame clears it to this; a depth for depth32float
history = true               # optional: keep the last frame's contents, read as
                             # "bright.previous"; or persistent = true (see below)

[resources.shadow]           # a depth texture array, see "Depth layers"
kind = "texture"
format = "depth32float"
dimension = "2d_array"       # "2d" if not given
layers = 3                   # 1 to 16; 1 if not given
size = 2048

[programs.gbuffer]           # what geometry passes draw with
module = "src/gbuffer.wgsl"
surface = "surface"          # fn surface(s: Surface) -> Out
vertex = "wave"              # optional: fn wave(v: ptr<function, Vertex>)

[programs.gbuffer.classes."terrain.cutout"]
vertex = "sway"              # another vertex or surface function for one class

[[pass]]
name = "gbuffer"
kind = "geometry"
view = "camera"              # optional; the only view yet
program = "gbuffer"
draw = ["*.opaque", "*.cutout"]   # classes, in this order
reads = []                   # optional, sampled as in full-screen passes
color = ["albedo", "normal"] # up to 8 targets of one size
depth = "solid_depth"        # a depth32float texture, or "pomme:depth"; one
                             # layer of an array: { resource = "shadow", layer = 1 }

[[pass]]
name = "bright"
kind = "fullscreen"          # one triangle over the color targets
module = "src/bright.wgsl"
entry = "bright"             # a @fragment function taking pomme::fullscreen::Input
reads = ["pomme:scene"]
color = ["bright"]           # 1 to 8 targets of one size

[[pass]]
name = "blur"
kind = "compute"
module = "src/blur.wgsl"
entry = "blur"               # a @compute function
reads = ["bright"]
writes = ["blurred"]         # storage textures, one mip each
dispatch = { invocations = "blurred" }   # or [x, y, z] workgroups, or { invocations = "screen" }

[[pass]]
name = "shrink"
kind = "copy"                # a filtered blit, scaled to fit
from = "a"
to = { resource = "a", mip = 1 }

[[pass]]
kind = "present"             # last, exactly once
source = "final"
encoding = "srgb"            # the source is display-encoded; "linear" encodes it
```

Formats: `r8unorm`, `rg8unorm`, `rgba8unorm`, `rgba16unorm`,
`rgb10a2unorm`, `r16float`, `rg16float`, `rgba16float`, `r32float`,
`rg32float`, `rgba32float`, `rg11b10float`, `depth32float`. A compute pass
writes only `rgba8unorm`, `rgba16float`, `r32float`, `rg32float` and
`rgba32float`, which every device can store without extensions.

A resource is transient unless its declaration says otherwise: undefined
when the frame starts, kept while a later pass reads it. A target's first
write in the frame clears it to its `clear`, or else discards what was
there, except a geometry pass's, which may not cover it: that clears color
to zero and depth to the far plane, 1. A later write keeps it.

### Resources carried between frames

`history = true` keeps two textures that take turns. A pass writes the
resource under its name, which is undefined until then as a transient is;
a pass that reads `<name>.previous` samples what the last frame left in it,
and imports it from `pack::pass` as `<name>_previous`. Nothing writes the
last frame's. A mip no pass writes this frame holds something older.

`persistent = true` keeps one texture. Every frame goes on from what the
last left: a write keeps what it doesn't cover, and passes may read it
before any writes it.

Before the pack's first frame, both hold their `clear`, or else zero, or
the far plane for `depth32float`. They start over from it:

- when the pack is selected again, or an edit of it draws its first frame;
- when the world changes: another dimension or server, or F3+A;
- when the window changes size, also those of a fixed size;
- when the pack draws again after its textures were freed to make room (see
  below), as the last good build's may be while its next one is tried.

The camera starts over with them. A pack that keeps a sample count in a
history texture's alpha, or clears it to a value nothing else has, so needs
no other sign that there is no history. A persistent texture's `clear` is
only that: no pass clears it.

`pomme::view` has the last frame's camera:

```wgsl
#import pomme::samplers::linear_clamp
#import pomme::view::{view, unproject, reproject}
#import pack::pass::{depth, light_previous}

fn last(uv: vec2f, pixel: vec2i) -> vec4f {
    // A still surface's place in the last frame.
    let place = reproject(unproject(uv, textureLoad(depth, pixel, 0)));
    return textureSampleLevel(light_previous, linear_clamp, place.xy, 0.0);
}
```

A frame the pack doesn't draw, such as one under a main menu, isn't a last
frame: history and the last camera stay as the pack's own last frame left
them. `tests/ingame/fixtures/shaderpacks/pomme_history` accumulates a noisy
image this way.

### The voxel window

`[engine] voxels = [x, y, z]` gives the pack's full-screen and compute
passes the blocks around the eye, as many along each axis, to march rays
through. Each size is a multiple of 64 from 64 to 512, and all of it at most
64 Mi blocks. A block takes four bytes of GPU memory, so 256³ take 64 MiB. A
pack that doesn't ask pays nothing.

The window is a box of whole 16³ sections with the eye's in its middle. It
fills nearest first over the frames after the pack starts or the eye moves:
a worker thread encodes 96 sections at a time, and a frame uploads what is
done. A changed block or light arrives the same way, some frames after the
world's own geometry has it. What the window doesn't hold yet reads as air
under an open sky, and `voxel_window.pending` counts the sections it waits
for.

`pomme::voxels` works in window positions, in blocks from the window's
lowest corner; `voxel_position` gives them for eye-relative ones:

```wgsl
#import pomme::view::unproject
#import pomme::voxels::{voxel_box, voxel_exit, voxel_inside, voxel_kind, voxel_position, voxel_state, VOXEL_OPAQUE}

/// How far the ray from the eye through `uv` gets before a full block.
fn distance(uv: vec2f) -> f32 {
    let start = voxel_position(vec3f(0.0));
    let direction = normalize(unproject(uv, 0.5));
    var v = vec3<i32>(floor(start));
    var distance = 0.0;
    for (var i = 0u; i < 256u && voxel_inside(v); i++) {
        let box = voxel_box(v);
        if (box.occupied && voxel_kind(voxel_state(v)) == VOXEL_OPAQUE) {
            return distance;
        }
        let exit = voxel_exit(box, start, direction);
        v = exit.voxel;
        distance = exit.distance;
    }
    return -1.0;
}
```

`voxel_box` gives a block that isn't empty alone, and for an empty one a box
of nothing but empty blocks around it, at best 64 blocks wide, which a ray
leaves in one step. The boxes come with the voxels, so they always match
them.

A block state's `VoxelMaterial` is made from its shape, model and name:

| Kind | Blocks |
|---|---|
| `VOXEL_EMPTY` | air, and what has no collision: grass, flowers, torches |
| `VOXEL_OPAQUE` | full solid blocks, and lava |
| `VOXEL_PARTIAL` | slabs, stairs, fences: the eighths of the block that are solid, in `octants` |
| `VOXEL_CUTOUT` | full blocks with holes in their texture: leaves, glass |
| `VOXEL_TINTED` | colored glass, ice, slime: light passes, keeping `transmission` |
| `VOXEL_WATER` | water, and plants in it |

The rest of it is `emission` (0 to 15) and `emission_color`, `transmission`,
and the `tint` of the faces in `tinted_faces`. An empty block that gives
light, as a torch does, is `occupied` in its box too. `voxel_revision` is a
number that changes whenever a section does, for what a pack keeps of one
from frame to frame. Entities, block entities' models, the sub-block shape
of partial blocks and the colors of biomes aren't in the window.

`pomme::textures` has the block atlas: `sprite_color(sprite, uv)` with
`voxel_face_sprite(state, face)` and `voxel_face_uv(face, p)` gives a
voxel's texels. `tests/ingame/fixtures/shaderpacks/pomme_voxels` marches the
window beside the world vanilla drew and lights it through a history
texture.

`mips = "full"` needs a fixed size: on a texture sized by the frame, the
chain's length changes with the window, and filling it needs `mips` passes,
which arrive later. A window too small for a texture's mips, or a texture
larger than the GPU makes, draws vanilla until the window changes again.

Limits: 128 resources, a history resource counting as two, 128 passes and
128 programs, 4 writes a pass and 16 reads, less what the engine samples in
the same stage: 15 in a geometry pass, whose classes sample a texture of
their own, or 14 where it draws distant terrain, which samples two; 14 in
the other passes of a pack with a voxel window, which bind it and the block
atlas. 32 `draw` selectors a geometry pass and 256 class draws in all
geometry passes, sizes of at most 64 numbers, names and operators, mips 0 to 15, and
at most 65,535 workgroups per axis a dispatch. A pass can't be named
`present`, which names the present pass.

Two engine images can be read, not written:

| Name | What it is |
|---|---|
| `pomme:scene` | the world as vanilla drew it this frame, display-encoded `rgba8unorm` at the render size |
| `pomme:depth` | the world's depth: 0 at the near plane, 1 at the far plane and where nothing was drawn |

## Depth layers

A `depth32float` texture with `dimension = "2d_array"` has `layers` layers
of one mip, up to 16, for shadow cascades and the like. Color arrays aren't
made yet. A geometry pass's `depth` draws into one layer, `layer` in its
table (0 if not given). A read with a `layer` binds that layer alone, as a
`texture_depth_2d`; one without binds the whole array, as a
`texture_depth_2d_array`:

```wgsl
#import pack::pass::shadow

let depth = textureLoad(shadow, pixel, cascade, 0);
```

Each layer is a target of its own: its first write in the frame clears it,
and a pass may sample one layer while it draws another. Every layer a pass
reads must have been written before it this frame, so a pass that reads the
whole array comes after those that draw all its layers (`E0207` otherwise).
A pass reads a texture once, so one that needs several layers reads the
whole array.

`history` and `persistent` work layer by layer: `<name>.previous` is the
last frame's whole array, or `{ resource = "<name>.previous", layer = 1 }`
one layer of it, and a layer no pass writes this frame holds something
older. Every layer counts toward the pack's memory, twice with `history`.

The engine has no light's view yet: `view` is the camera's. A pass draws
from another by replacing `Vertex.clip` in its `vertex` function, as
`tests/ingame/fixtures/shaderpacks/distant_cascades` does for three
cascades of a sun of its own. What is drawn is still what the camera's
passes draw, so geometry the camera culled casts no shadow from outside
the screen.

## Geometry passes

A geometry pass draws each class in `draw` from the buffers vanilla drew it
from this frame: the chunk sections in view and moving blocks, the distant
sections in view, the entities, block entities and particles vanilla
prepared. A selector is a class, `<source>.*`, `*.<layer>` or `*`:

| Class | Layer | What it draws |
|---|---|---|
| `terrain.opaque` | opaque | solid chunk geometry and moving blocks |
| `terrain.cutout` | cutout | leaves, plants, glass panes with holes |
| `distant.opaque` | opaque | distant terrain, leaves and plants included |
| `distant.translucent` | translucent | distant water, stained glass, ice |
| `terrain.translucent` | translucent | water, stained glass, ice |
| `block_entity.cutout` | cutout | chests, beds, signs, banners, skulls, pots |
| `entity.cutout` | cutout | entity models |
| `entity.translucent` | translucent | slime shells, seen-invisible mobs |
| `entity.eyes` | additive | spider, enderman and phantom eyes |
| `entity.energy` | additive | the charged creeper's and wither's swirl |
| `particle.cutout` | cutout | opaque particles |
| `particle.translucent` | translucent | translucent particles |

Each class blends, culls and tests depth as vanilla draws it: solid and
cutout classes write depth, translucent terrain and eyes only test it, and
translucent classes blend over the targets. `distant.translucent` writes
depth, so a pass that draws `*.translucent` into the pack's solid depth
leaves the surface of distant water in it, though not that of near water;
where that matters, draw `distant.translucent` in a pass that tests
`pomme:depth` instead. Eyes blend as translucent classes do, as vanilla
draws them, though `*.additive` selects them. Banner patterns draw unblended
over the banner, as its other parts do. Targets of 32-bit float formats, and
of formats the GPU can't blend, are written unblended; a GPU without
independent blending can't draw a blending class into those and other
targets at once, and draws vanilla. With `depth = "pomme:depth"` the classes
test vanilla's depth and never write it; with a texture of the pack they
test and write it. Without `depth` nothing is depth tested. Distant terrain
is brought four depth steps nearer where it tests `pomme:depth`, which holds
its depth rounded differently; past some 500 blocks, where steps are long, a
surface a few blocks behind another can show there, so far terrain is better
drawn with a depth of the pack.

The engine decodes each vertex into a `pomme::geometry::Vertex`, runs the
program's `vertex` function on it if it has one, and rasterizes
`Vertex.clip`. Each fragment's `Surface` goes to the program's `surface`
function, whose result is the color targets: a struct with one
`@location(n)` field per target, a single value for one target, or nothing
for a pass with only a depth target. Both functions are declared in the
program's module.

```wgsl
#import pomme::geometry::{Vertex, Surface, project, sample_albedo, cutout}

struct GBuffer {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
}

fn wave(v: ptr<function, Vertex>) {
    (*v).position.x += sin((*v).position.y) * 0.05;
    (*v).clip = project((*v).position);
}

fn surface(s: Surface) -> GBuffer {
    let albedo = sample_albedo(s) * s.color;
    cutout(s, albedo.a);
    return GBuffer(vec4f(albedo.rgb * s.ao * s.shade, 1.0), vec4f(s.normal, s.light.y));
}
```

### Distant terrain

`distant.*` draws the terrain past the loaded chunks, while the player has
it on and the device draws it; otherwise the classes draw nothing. It is
made of voxels of 1 to 16 blocks, merged into quads, which the same `Vertex`
and `Surface` describe: `uv` counts the voxels a quad spans, `color` is the
biome tint, `sprite` the quad's tile in the model atlas, `ao` is always 1
and `state` is `STATE_NONE`. `sample_albedo` samples the quad's tile with
the mip its size on screen asks for; the engine cuts leaves and plants out
itself, so `cutoff` is 0.

Distant terrain shares the depth of the pack's pass with everything else:
`Vertex.clip` is projected like a chunk's, and `view.far` moves out to 1024
blocks past `frame.distant_distance` while a pack draws it, in `pomme:depth`
too. As the near plane stays at 0.1, depth is coarse far away: its steps are
about 0.6 blocks at 1000 blocks from the eye, 2.4 at 2000 and 10 at 4096.
Surfaces closer together than a step may show through each other. A pack
that needs positions there writes them, or their distance, into a texture
instead of unprojecting the depth.

Distant fragments nearer than the far side of the drawn chunks' boxes are
discarded, so the two meet without overlapping. Vanilla ignores the chunks
past the render distance here; while a pack draws distant terrain every
drawn chunk counts, for `pomme:scene` and `pomme:depth` too. Where a far
chunk is drawn before a nearer one has loaded, the gap between them shows
the sky until it has. The test uses the fragment's `position` on the
camera's screen, whatever `Vertex.clip` is, so it holds in a shadow pass
too, except for what is outside the screen, which may draw below loaded
chunks. `position` moved by the `vertex` function moves the edge with it.
Vanilla fogs distant terrain into the sky toward `frame.distant_distance`; a
pack does that itself, or the land ends in a hard edge.

`*.opaque`, `*.translucent` and `*` select these classes as well. A pack
that has no fog for them names the classes it draws instead, and one whose
pass reads 15 textures has to, as it exceeds the limit (`E0703`) with them.

Geometry runs after vanilla's world, which still draws: `pomme:scene` and
`pomme:depth` hold vanilla's image and depth, for parts of the world the
pack doesn't draw (the sky, items, clouds).

## Shaders

A module imports what it uses with `#import`:

```wgsl
#import pomme::fullscreen::Input
#import pomme::samplers::linear_clamp
#import pack::pass::{scene, depth}
```

`pack::pass` holds the pass's own resources, one item per entry of `reads`
(sampled `texture_2d<f32>`, or `texture_depth_2d` for depth and
`texture_depth_2d_array` for a whole depth array) and of
`writes` (`texture_storage_2d<format, write>`), named after the resource;
`pomme:scene` and `pomme:depth` are `scene` and `depth`. Pack modules are
`pack::*` from `src/` (`src/lib/noise.wgsl` is `pack::lib::noise`). Pack
shaders never declare `@group`, `@binding`, `var<immediate>` or names starting with `pomme`.

The catalog:

| Module | Items |
|---|---|
| `pomme::frame` | `frame`: `screen` and `output` (width, height, 1 / width, 1 / height), `seconds`, `delta`, `index`, `render_distance` and `distant_distance` (how far the chunks and distant terrain draw, in blocks; 0 for distant terrain that doesn't draw) |
| `pomme::samplers` | `linear_clamp`, `nearest_clamp`, `linear_repeat`, `nearest_repeat` |
| `pomme::color` | `srgb_to_linear`, `linear_to_srgb`, `luminance` |
| `pomme::fullscreen` | `Input`: `frag` (pixel centre) and `uv` ((0, 0) at the top left); not in geometry passes |
| `pomme::pass` | `target_size()`: the pass's first target, or a compute pass's first write; not in geometry passes |
| `pomme::view` | `view`: `view_projection` and its inverse, `eye`, `origin`, `near`, `far`, and since the last frame `previous_view_projection` and the eye's `motion`; `unproject(uv, depth)`, a pixel's eye-relative position; `reproject(position)`, where the last frame saw a still point, as uv and depth |
| `pomme::voxels` | with `[engine] voxels`, not in geometry passes: `voxel_window` (`origin`, `pending`), `voxel_size()`, `voxel_position(position)`, `voxel_inside(v)`, `voxel_loaded(v)`, `voxel_state(v)`, `voxel_sky_light(v)`, `voxel_block_light(v)`, `voxel_revision(v)`, `voxel_box(v)`, `voxel_exit(box, start, direction)`, `voxel_kind(state)`, `voxel_material(state)`, `voxel_face_sprite(state, face)`, `voxel_face_uv(face, p)`, and the `VOXEL_*` kinds |
| `pomme::textures` | with `[engine] voxels`, not in geometry passes: `blocks_albedo`, `sprites`, `sprite_color(sprite, uv)`, sRGB-encoded |
| `pomme::geometry` | geometry passes only: `Vertex`, `Surface`, `project`, `sample_albedo`, `cutout`, the `CLASS_*`, `FLAG_FLUID`, `STATE_NONE` and `SPRITE_NONE` constants |

Positions in geometry passes are eye-relative world space: a point's world
position is `vec3f(view.origin) + view.eye + position`. Clip space has y
down and depth 0 at the near plane to 1 at the far plane, as `pomme:depth`.
`Vertex.color` and the draw's texture are display-encoded, as vanilla gives
them; `Vertex.light` is block and sky light from 0 to 1; terrain's
`Vertex.ao` and `Vertex.shade` are its corner's ambient occlusion and its
face's directional shade, which vanilla multiplies into the color. Distant
terrain has only the shade.

## Working on a pack

Saving any file of the selected pack builds it again, once its files have
kept still for 0.3 s. The last build draws until the new one has drawn a
frame. If the new one doesn't build, or its first frame can't be drawn, the
last one stays and the findings show at the top left and in the log until
the next good build. Hidden files don't count, and a link counts as itself,
not as what it leads to. `frame.seconds` runs on across a rebuild.

F3+K opens the tools; while F3 is held, Up and Down select a row and Enter
turns it on or off:

- **Build the pack again**, without an edit.
- **Class view**: every geometry class in a color of its own, with a
  legend, over the vanilla scene in dark grey. It needs no pack. What stays
  grey is in no class this engine draws yet.
- **Shader clock**: frozen, `frame.seconds` and `frame.index` stop and
  `frame.delta` is 0, so two screenshots differ only by what was changed.
- **A pass**: bypassed, it draws, dispatches or copies nothing. A texture it
  draws into then holds its clear or what earlier passes drew; one it
  writes or copies into holds what it last held, which is anything if it
  never ran. A history resource that nothing else writes so loses its
  history: drawn into, it is its clear, or empty, from then on; written or copied
  into, its two textures take turns with what they last held. With a resource shown, Right shows it as it stands after this
  pass, and Left as the present pass finds it. A render pass that several
  passes share is shown whole; the label names the pass it ends with.
- **A resource**: shown in place of the frame the pack presents, texel by
  texel, values 0 to 1 as black to white. Left and Right change the mip,
  Page Up and Page Down the channel. A depth shows as distance from the
  eye, white from 64 blocks. NaN and infinity show magenta. A persistent
  resource and the last frame of a history one, `<name>.previous`, show
  what the last frame left also before any pass uses them. The voxel window
  isn't one of them, and neither are depth arrays: draw a layer with a pass
  that reads it.

The class view, the passes and the resources are native packs' only: with an
Iris pack drawing, the panel says so, a view asked for is refused, and the
debug screen times the pack as one `pack` entry.

The debug screen (F3) lists every pass with its GPU and CPU time, the pack's
as `pack/<name>`, averaged over half a second. Each GPU time ends when
everything recorded up to the pass has finished, so passes that overlap on the
GPU count toward the later one. `prepare` is the CPU's time making what the
pack's passes need before the first of them records. The timestamps themselves
cost a little: they are written per pack pass only while the screen is open.

A pack's textures are one set, whichever passes the frame has (a glow
outline, a menu's blur, distant terrain, a view effect). They are made for the
pack's first frame, and again when the window changes size. A pack whose
textures would not fit the GPU memory that is free is refused before they are
made, where the driver reports its budget. When memory is short, the sets of
packs that aren't drawing are freed first, such as that of the build an edit
replaces, and made again if their pack draws again, without the contents a
history or persistent resource held; their voxel windows go with them, and
fill again. The set of the pack that draws is never
freed to make room. A history resource takes the memory of two textures.

## Diagnostics

| Code | Meaning |
|---|---|
| E0100 | the manifest is not valid TOML |
| E0101 | `format` or `catalog` is not one this engine reads |
| E0102 | an unknown key, or one this engine doesn't read yet |
| E0103 | a required key is missing |
| E0104 | a path differs from a pack file only by case |
| E0105 | a resource name is not a usable WGSL identifier |
| E0106 | an invalid value, or a pass kind this engine doesn't run yet |
| E0107 | a pass names a resource, program or geometry class the pack or the engine doesn't have |
| E0108 | two resources, passes or `pack::pass` items share a name |
| E0109 | a file is missing or unreadable |
| E0112 | a path leaves the pack |
| E0207 | a pass reads a texture, or a layer of one, before any pass writes it this frame |
| E0211 | a pass reads and writes the same mip or layer of a texture |
| E0212 | a resource is used in a way its kind or format doesn't allow, such as writing an engine image or the last frame's texture |
| E0214 | a mip or layer is out of range; `pomme:depth` has only mip 0 and layer 0 |
| E0215 | the color targets of one pass differ in size, or follow the frame with sizes written differently (`screen / 2` and `screen * 0.5`) |
| E0217 | a pass samples the depth it tests |
| E0220 | the present pass is missing, repeated or not last |
| E0301 | WGSL doesn't parse; type errors name the source types |
| E0302 | WGSL doesn't validate: operands, arguments and returns are explained with their source types and expressions |
| E0303 | an `#import` can't be resolved, or names a catalog module the pass kind doesn't have or `[engine]` doesn't ask for |
| E0310 | a directive other than `#import` |
| E0311 | modules import each other in a cycle |
| E0402 | a shader uses a resource its pass doesn't read or write |
| E0405 | a pack shader declares `@group`, `@binding`, `var<immediate>` or a name starting with `pomme` |
| E0407 | an entry point is missing, of another stage, or takes inputs the full-screen stage doesn't give; a program's `vertex` or `surface` function is missing or has the wrong signature |
| E0408 | a full-screen shader's or `surface` function's outputs don't match the color targets |
| E0409 | a program's `vertex` function uses what only the fragment stage sees, as `draw_texture` |
| E0703 | the pack exceeds a loading limit, or a symbolic link loops |

`pomme-shader/tests/fixtures/native_broken` holds a pack per code with the
finding it prints.
