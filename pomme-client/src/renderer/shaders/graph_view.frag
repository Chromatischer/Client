#version 450

// The resource view (graph/tools.rs): one mip of a graph resource fitted to
// the frame at its aspect ratio, texel by texel, as its color or one
// channel, or a depth as distance from the eye. NaN and infinity show
// magenta.

layout(set = 0, binding = 0) uniform texture2D source;
layout(set = 0, binding = 1) uniform sampler source_sampler;

layout(push_constant) uniform View {
    vec2 output_size;
    // 0: rgb; 1 to 4: one channel, grey.
    uint channel;
    // The distance shown white, in blocks, for a depth; 0 for a color.
    float white;
    // The planes a depth lies between.
    float near;
    float far;
};

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 size = vec2(textureSize(sampler2D(source, source_sampler), 0));
    float scale = min(output_size.x / size.x, output_size.y / size.y);
    vec2 origin = (output_size - size * scale) * 0.5;
    vec2 at = (v_uv * output_size - origin) / scale;
    if (any(lessThan(at, vec2(0.0))) || any(greaterThanEqual(at, size))) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec4 texel = texelFetch(sampler2D(source, source_sampler), ivec2(at), 0);
    vec3 value = channel == 0u ? texel.rgb : vec3(texel[channel - 1u]);
    if (white > 0.0) {
        value = vec3(near * far / (far - texel.r * (far - near)) / white);
    }
    if (any(isnan(value)) || any(isinf(value))) {
        out_color = vec4(1.0, 0.0, 1.0, 1.0);
        return;
    }
    out_color = vec4(clamp(value, 0.0, 1.0), 1.0);
}
