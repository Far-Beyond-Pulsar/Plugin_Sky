// Points a view ray meets the clouds at (after `cloud_paths.wgsl`): what the
// march asks the networks there (`cloud_light.wgsl`), and the light that
// reaches the eye from each.

// A point's rows: four of the sun's inputs, three of the sky's, three of the
// light (for each of CLOUD_ALBEDOS the sun's, the sky's and the ground's), and
// the sun's scattered once (x) with what the march gives of it (y); z: half of what
// the halves of the paths are apart in the last albedo's light of the sun, which is
// their noise; w: how often TRUTH_PATHS paths were added to it, 0 where there is no
// point.
const TRUTH_ROWS: u32 = 11u;
// How far round the origin the points lie (km).
const TRUTH_NEAR: f32 = 6.0;

@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params);
    truth_sky();
    truth_keeps[0] = CLOUD_ALBEDOS;
    let point = id.y * 64u + id.x;
    let row = point * TRUTH_ROWS;
    let toward_sun = sky_frame.directional_lights[0].xyz;
    draws = frame_hash(point ^ frame_hash(bitcast<u32>(clouds.extinction) ^ frame_hash(bitcast<u32>(toward_sun.x))));

    // A view ray from above, from below or from among the clouds, and the
    // droplet it meets first.
    var p = vec3<f32>(0.0);
    var view = vec3<f32>(0.0);
    var met = false;
    for (var i = 0u; i < 256u && !met; i++) {
        let across = (vec2<f32>(draw(), draw()) * 2.0 - 1.0) * (TRUTH_NEAR - 1.0);
        view = truth_turned(vec3<f32>(0.0, 1.0, 0.0), draw() * 2.0 - 1.0);
        let within = draw() < 0.3;
        let h = select(select(1.0, 0.0, view.y > 0.0), draw(), within);
        p = normalize(vec3<f32>(across.x, clouds.inner, across.y)) * (clouds.inner + h / clouds.inv_thickness);
        if within && cloud_density(clouds, p, 0.0, true).density > 0.0 { continue; }
        let walked = truth_walk(p, view, TRUTH_NEAR);
        p = walked.xyz;
        met = walked.w == 0.0;
    }
    if !met { return; }

    // What the march knows there, under a pixel of any size: half of them
    // finer than the noise.
    let footprint = select(exp2(mix(-9.0, -1.0, draw())), 0.0, draw() < 0.5);
    let seen = cloud_density(clouds, p, footprint, true);
    if seen.density <= 0.0 { return; }
    let up = normalize(p);
    let at = cloud_light_point(clouds, p, view, seen.density, seen.height, seen.weather);
    let sine = dot(up, toward_sun);
    let od = cloud_sun_depth(clouds, p, at, footprint, toward_sun, 0u, sine);
    let cos_theta = dot(view, toward_sun);
    let view_height = dot(up, view);
    let sun = cloud_sun_inputs(clouds, at, od, 0u, cos_theta, sine, view_height);
    let sky = cloud_sky_inputs(clouds, at, view_height);
    for (var k = 0u; k < 4u; k++) { depth[row + k] = sun[k]; }
    for (var k = 0u; k < 3u; k++) { depth[row + 4u + k] = sky[k]; }

    // Other paths than the frames before followed from the same point.
    let before = depth[row + 10u];
    draws = frame_hash(draws ^ frame_hash(u32(before.w)));
    let share = 1.0 / (before.w + 1.0);

    // By halves, whose difference is the paths' noise.
    var light = truth_light(p, view, toward_sun, TRUTH_PATHS / 2u);
    let other = truth_light(p, view, toward_sun, TRUTH_PATHS / 2u);
    let apart = 0.5 * (light.sun.w - other.sun.w);
    light.lit = 0.5 * (light.lit + other.lit);
    light.sun = 0.5 * (light.sun + other.sun);
    light.sky = 0.5 * (light.sky + other.sky);
    light.ground = 0.5 * (light.ground + other.ground);
    depth[row + 7u] = mix(depth[row + 7u], light.sun, share);
    depth[row + 8u] = mix(depth[row + 8u], light.sky, share);
    depth[row + 9u] = mix(depth[row + 9u], light.ground, share);
    let once = cloud_phase(cos_theta, 1.0) * vec2<f32>(light.lit, exp(-od));
    depth[row + 10u] = vec4<f32>(mix(before.xyz, vec3<f32>(once, apart), share), before.w + 1.0);
}
