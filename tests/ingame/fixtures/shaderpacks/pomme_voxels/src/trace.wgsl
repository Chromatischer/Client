#import pomme::voxels::voxel_position
#import pack::march::{march, pixel_ray}
#import pack::pass::hits

/// What each pixel looks at: the distance, the face, the block state, and
/// whether skipping empty boxes found the same as visiting every voxel.
@compute @workgroup_size(8, 8, 1)
fn trace(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(hits);
    let direction = pixel_ray((vec2f(id.xy) + 0.5) / vec2f(size));
    let eye = voxel_position(vec3f(0.0));
    let hit = march(eye, direction, 1000.0, true);
    var same = 1.0;
    // The slow march only where its result shows.
    if (id.x * 3u >= size.x * 2u) {
        let slow = march(eye, direction, 1000.0, false);
        same = f32(slow.face == hit.face && slow.state == hit.state && abs(slow.distance - hit.distance) < 0.01);
    }
    textureStore(hits, id.xy, vec4f(hit.distance, f32(hit.face), f32(hit.state), same));
}
