// The clouds along rays from the eye (after `cloud_paths.wgsl`), lit by the
// first sun alone, no air about them: x and y their radiance by either half of
// the paths, z their opacity, w how often TRUTH_PATHS paths were added to it.
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    truth_sky();
    let at = id.y * 64u + id.x;
    let ray = rays[at];
    let toward_sun = sky_frame.directional_lights[0].xyz;
    let energy = sky_frame.directional_lights[1].x;
    let before = depth[at];
    draws = frame_hash(at ^ frame_hash(bitcast<u32>(toward_sun.x) ^ frame_hash(u32(before.w))));
    let eye = from_planet(ray.origin);
    var begins = 1e9;
    for (var k = 0u; k < truth_count; k++) {
        let segment = cloud_layer_segment(truth_decks[k], eye, ray.dir);
        if segment.y > segment.x { begins = min(begins, max(segment.x, 0.0)); }
    }
    let start = eye + ray.dir * select(begins, 0.0, begins == 1e9);
    var halves = vec2<f32>(0.0);
    var met = 0.0;
    for (var path = 0u; path < TRUTH_PATHS; path++) {
        let walked = truth_walk(start, ray.dir, TRUTH_FAR);
        if walked.w != 0.0 { continue; }
        met += 1.0;
        let keeps = truth_keeps[truth_met].x;
        let light = truth_light(walked.xyz, ray.dir, toward_sun, 1u);
        halves[path & 1u] += keeps * (cloud_phase(dot(ray.dir, toward_sun), 1.0) * light.lit + light.sun.x);
    }
    let each = 1.0 / f32(TRUTH_PATHS);
    let these = vec3<f32>(halves * 2.0 * each * energy, met * each);
    depth[at] = vec4<f32>(mix(before.xyz, these, 1.0 / (before.w + 1.0)), before.w + 1.0);
}
