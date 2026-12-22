#import pomme::voxels::voxel_state
#import pack::pass::output

@compute @workgroup_size(8, 8, 1)
fn draw(@builtin(global_invocation_id) id: vec3u) {
    textureStore(output, id.xy, vec4f(f32(voxel_state(vec3<i32>(id)))));
}
