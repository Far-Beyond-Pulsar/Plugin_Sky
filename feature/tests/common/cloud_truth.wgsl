// Points a view ray meets the clouds at (after `cloud_paths.wgsl`): what the
// march asks the networks there (`cloud_light.wgsl`), and the light that
// reaches the eye from each.

// A point's rows: three of the sun's inputs, two of the sky's, three of the
// light (for each of four albedos the sun's, the sky's and the ground's), and
// the sun's scattered once (x) with what the march gives of it (y) and its
// octaves of all (z); w: one more than the paths' noise in the last albedo's
// light of the sun, 0 where there is no point.
const TRUTH_ROWS: u32 = 9u;
const TRUTH_ALBEDOS: vec4<f32> = vec4<f32>(0.95, 0.99, 0.997, 0.9999);
// How far round the origin the points lie (km).
const TRUTH_NEAR: f32 = 6.0;

@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params, layers);
    let point = id.y * 64u + id.x;
    let row = point * TRUTH_ROWS;
    for (var k = 0u; k < TRUTH_ROWS; k++) { depth[row + k] = vec4<f32>(0.0); }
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
        if within && cloud_density(clouds, p, 0.0, true).x > 0.0 { continue; }
        let walked = truth_walk(p, view, TRUTH_NEAR);
        p = walked.xyz;
        met = walked.w == 0.0;
    }
    if !met { return; }

    // What the march knows there, under a pixel of any size: half of them
    // finer than the noise.
    let footprint = select(exp2(mix(-9.0, -1.0, draw())), 0.0, draw() < 0.5);
    let seen = cloud_density(clouds, p, footprint, true);
    if seen.x <= 0.0 { return; }
    let up = normalize(p);
    let at = CloudLightPoint(seen.x, seen.y, seen.zw);
    let sun_height = dot(up, toward_sun);
    let way = cloud_sun_steps(clouds, seen.y, footprint, sun_height);
    let on_way = cloud_sun_weather(clouds, p, way, footprint, toward_sun);
    let od = cloud_sun_depth(clouds, p, way, seen.zw, on_way, footprint, toward_sun);
    let cos_theta = dot(view, toward_sun);
    let sun = cloud_sun_inputs(clouds, at, od, cos_theta, sun_height);
    let sky = cloud_sky_inputs(clouds, at, dot(up, view));
    for (var k = 0u; k < 3u; k++) { depth[row + k] = sun[k]; }
    for (var k = 0u; k < 2u; k++) { depth[row + 3u + k] = sky[k]; }

    // By halves, whose difference is the paths' noise.
    var light = truth_light(p, view, toward_sun, TRUTH_ALBEDOS, TRUTH_PATHS / 2u);
    let other = truth_light(p, view, toward_sun, TRUTH_ALBEDOS, TRUTH_PATHS / 2u);
    let noise = 0.5 * abs(light.sun.w - other.sun.w);
    light.lit = 0.5 * (light.lit + other.lit);
    light.sun = 0.5 * (light.sun + other.sun);
    light.sky = 0.5 * (light.sky + other.sky);
    light.ground = 0.5 * (light.ground + other.ground);
    depth[row + 5u] = light.sun;
    depth[row + 6u] = light.sky;
    depth[row + 7u] = light.ground;
    let octaves = cloud_sun_scattering(cos_theta, light_optical_depth(clouds, p, seen.zw, footprint, toward_sun));
    let once = cloud_phase(cos_theta, 1.0) * vec2<f32>(light.lit, exp(-od.x));
    depth[row + 8u] = vec4<f32>(once, octaves, 1.0 + noise);
}
