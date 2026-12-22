/// The block atlas, for packs that shade the voxels of `pomme::voxels`.

/// Every block sprite, sRGB-encoded, with vanilla's mips.
@group(0) @binding(10) var blocks_albedo: texture_2d<f32>;
/// Per sprite, its rectangle in the atlas's largest mip: x, y, width and
/// height in texels.
@group(0) @binding(11) var<storage, read> sprites: array<vec4<u32>>;

/// Sprite `sprite`'s texel at `uv` ((0, 0) at its top left, repeating),
/// sRGB-encoded.
fn sprite_color(sprite: u32, uv: vec2f) -> vec4f {
    let rect = sprites[sprite];
    let texel = min(vec2<u32>(fract(uv) * vec2f(rect.zw)), max(rect.zw, vec2<u32>(1u)) - 1u);
    return textureLoad(blocks_albedo, rect.xy + texel, 0);
}
