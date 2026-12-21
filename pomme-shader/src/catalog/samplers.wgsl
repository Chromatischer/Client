/// Bilinear between texels and mip levels, clamped to the edge.
@group(0) @binding(1) var linear_clamp: sampler;
/// The nearest texel of the nearest mip level, clamped to the edge.
@group(0) @binding(2) var nearest_clamp: sampler;
/// Bilinear between texels and mip levels, repeating.
@group(0) @binding(3) var linear_repeat: sampler;
/// The nearest texel of the nearest mip level, repeating.
@group(0) @binding(4) var nearest_repeat: sampler;
