#import pomme::frame::frame
#import pack::pass::{average, strip}

/// Writes the frame's column of `strip`: green for how many frames the
/// middle pixel averages, red in every 32nd frame.
@compute @workgroup_size(1) fn tick() {
    let middle = textureLoad(average, textureDimensions(average) / 2u, 0).a / 64.0;
    let red = select(0.0, 1.0, frame.index % 32u == 0u);
    textureStore(strip, vec2u(frame.index % 256u, 0u), vec4f(red, middle, 0.0, 1.0));
}
