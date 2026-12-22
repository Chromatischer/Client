#import pomme::frame::frame
#import pomme::view::{reproject, view}
#import pomme::voxels::{voxel_block_light, voxel_position}
#import pack::march::{face_normal, march, pixel_ray, MISS}
#import pack::pass::{hits, hits_previous, light, light_previous}

fn hash(v: vec3u) -> vec2f {
    var x = v * vec3u(1597334673u, 3812015801u, 2798796415u);
    var n = x.x ^ x.y ^ x.z;
    n = (n ^ (n >> 15u)) * 2654435769u;
    let m = (n ^ (n >> 13u)) * 3266489917u;
    return vec2f(f32(n >> 8u), f32(m >> 8u)) / 16777216.0;
}

/// The light of one more ray toward the sky, averaged into what the last
/// frame had where the same surface was then.
@compute @workgroup_size(8, 8, 1)
fn gather(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(light);
    let direction = pixel_ray((vec2f(id.xy) + 0.5) / vec2f(size));
    let hit = textureLoad(hits, id.xy, 0);
    let face = u32(hit.y);
    if (face == MISS) {
        textureStore(light, id.xy, vec4f(0.0));
        return;
    }
    let normal = face_normal(face);
    let position = direction * hit.x + normal * 0.01;
    let start = voxel_position(position);

    let r = hash(vec3u(id.xy, frame.index));
    let z = r.x * 2.0 - 1.0;
    let around = 6.2831853 * r.y;
    let sphere = vec3f(sqrt(1.0 - z * z) * vec2f(cos(around), sin(around)), z);
    let ray = normalize(normal * 1.001 + sphere);
    let sky = f32(march(start, ray, 48.0, true).face == MISS);
    let block = f32(voxel_block_light(vec3<i32>(floor(start)))) / 15.0;
    let now = vec3f(0.55, 0.75, 1.0) * sky + vec3f(1.0, 0.6, 0.3) * block * block;

    let last = reproject(position);
    var count = 0.0;
    var sum = vec3f(0.0);
    if (all(last.xy >= vec2f(0.0)) && all(last.xy < vec2f(1.0))) {
        let texel = vec2u(last.xy * vec2f(size));
        let before = textureLoad(hits_previous, texel, 0);
        let expected = length(position + view.motion);
        if (u32(before.y) == face && abs(before.x - expected) < 0.05 + expected * 0.02) {
            let old = textureLoad(light_previous, texel, 0);
            sum = old.rgb;
            count = min(old.a, 63.0);
        }
    }
    textureStore(light, id.xy, vec4f(mix(sum, now, 1.0 / (count + 1.0)), count + 1.0));
}
