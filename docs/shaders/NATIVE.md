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

This engine runs a pack's **full-screen**, **compute** and **copy** passes
over the vanilla world frame: they read what vanilla drew and its depth,
write the pack's own textures, and end in a **present** pass that becomes
the frame. The hand, outlines, post effects and the GUI then draw over it as
they do without a pack. Geometry passes, pack options, shadow views and
history resources are part of the format but not run yet; a manifest that
uses them is refused with `E0102` or `E0106`, saying what brings them.

## Manifest

```toml
format = 1                   # the manifest format, always 1
id = "example"               # lowercase letters, digits, `_`, `-`, `.`
name = "Example"
version = "0.1.0"
catalog = "1.0"              # the `pomme::*` modules the pack is written against

[resources.bright]           # a texture the pack owns; the name is a WGSL identifier
kind = "texture"
format = "rgba16float"       # see the list below
size = "screen / 2"          # "screen", "output", an expression, or [width, height]
mips = 1                     # 1 to 16, or "full" for a fixed size; optional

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

Every resource is transient: undefined when the frame starts, kept while a
later pass reads it. A target's first write in the frame discards what was
there; a later one keeps it.

`mips = "full"` needs a fixed size: on a texture sized by the frame, the
chain's length changes with the window, and filling it needs `mips` passes,
which arrive later. A window too small for a texture's mips, or a texture
larger than the GPU makes, draws vanilla until the window changes again.

Limits: 128 resources and 128 passes, 16 reads and 4 writes a pass, sizes
of at most 64 numbers, names and operators, mips 0 to 15, and at most 65,535 workgroups
per axis a dispatch. A pass can't be named `present`, which names the
present pass.

Two engine images can be read, not written:

| Name | What it is |
|---|---|
| `pomme:scene` | the world as vanilla drew it this frame, display-encoded `rgba8unorm` at the render size |
| `pomme:depth` | the world's depth: 0 at the near plane, 1 at the far plane and where nothing was drawn |

## Shaders

A module imports what it uses with `#import`:

```wgsl
#import pomme::fullscreen::Input
#import pomme::samplers::linear_clamp
#import pack::pass::{scene, depth}
```

`pack::pass` holds the pass's own resources, one item per entry of `reads`
(sampled `texture_2d<f32>`, or `texture_depth_2d` for depth) and of
`writes` (`texture_storage_2d<format, write>`), named after the resource;
`pomme:scene` and `pomme:depth` are `scene` and `depth`. Pack modules are
`pack::*` from `src/` (`src/lib/noise.wgsl` is `pack::lib::noise`). Pack
shaders never declare `@group`, `@binding` or `var<immediate>`.

The catalog:

| Module | Items |
|---|---|
| `pomme::frame` | `frame`: `screen` and `output` (width, height, 1 / width, 1 / height), `seconds`, `delta`, `index` |
| `pomme::samplers` | `linear_clamp`, `nearest_clamp`, `linear_repeat`, `nearest_repeat` |
| `pomme::color` | `srgb_to_linear`, `linear_to_srgb`, `luminance` |
| `pomme::fullscreen` | `Input`: `frag` (pixel centre) and `uv` ((0, 0) at the top left) |
| `pomme::pass` | `target_size()`: the pass's first target, or a compute pass's first write |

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
| E0107 | a pass names a resource the pack doesn't declare |
| E0108 | two resources, passes or `pack::pass` items share a name |
| E0109 | a file is missing or unreadable |
| E0112 | a path leaves the pack |
| E0207 | a pass reads a texture before any pass writes it this frame |
| E0211 | a pass reads and writes the same mip of a texture |
| E0212 | a resource is used in a way its kind or format doesn't allow, such as writing an engine image |
| E0214 | a mip is out of range |
| E0215 | the color targets of one pass differ in size |
| E0217 | a pass samples the depth it tests |
| E0220 | the present pass is missing, repeated or not last |
| E0301 | WGSL doesn't parse; type errors name the source types |
| E0302 | WGSL doesn't validate: operands, arguments and returns are explained with their source types and expressions |
| E0303 | an `#import` can't be resolved |
| E0310 | a directive other than `#import` |
| E0311 | modules import each other in a cycle |
| E0402 | a shader uses a resource its pass doesn't read or write |
| E0405 | a pack shader declares `@group`, `@binding` or `var<immediate>` |
| E0407 | an entry point is missing, of another stage, or takes inputs the full-screen stage doesn't give |
| E0408 | a full-screen shader's outputs don't match its color targets |
| E0703 | the pack exceeds a loading limit, or a symbolic link loops |

`pomme-shader/tests/fixtures/native_broken` holds a pack per code with the
finding it prints.
