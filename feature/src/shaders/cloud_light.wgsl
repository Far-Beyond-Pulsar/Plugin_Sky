// How light reaches a point of the clouds and turns to the eye there: the
// optical depth towards a light, and the light scattered more than once in the
// cloud, which two small networks stand in for (`helio-network-fit`). What
// they are asked is made here, for the march and for their training alike
// (`tests/cloud_light_gpu.rs`, which path traces the truth through the clouds'
// own density). A network's inputs have no unit: a cloud twice as
// large and half as dense is lit the same. A shader that uses this also uses
// `atmosphere_clouds`, `cloud_sun_network` and `cloud_sky_network`.

// Steps towards the light, the first (in layer thicknesses) and the growth of
// their lengths; footprints wider than CLOUD_LIGHT_COARSE thicknesses take
// the coarse set, as far through the layer in half the steps: a cloud is as
// bright by either, or a line would cross it where they meet.
const CLOUD_LIGHT_STEPS: u32 = 6u;
const CLOUD_LIGHT_FIRST: f32 = 0.05;
const CLOUD_LIGHT_GROWTH: f32 = 1.8;
const CLOUD_LIGHT_COARSE: f32 = 0.06;
const CLOUD_LIGHT_COARSE_STEPS: u32 = 3u;
const CLOUD_LIGHT_COARSE_FIRST: f32 = 0.08;
const CLOUD_LIGHT_COARSE_GROWTH: f32 = 4.4;
// How far towards the light the wisps count (layer thicknesses), for both sets.
const CLOUD_LIGHT_WISPS: f32 = 0.15;

// The optical depth towards a light, for the octaves.
fn light_optical_depth(c: CloudLayerParams, x: vec3<f32>, weather: vec2<f32>, footprint: f32, toward_light: vec3<f32>) -> f32 {
    let coarse = footprint * c.inv_thickness > CLOUD_LIGHT_COARSE;
    let count = select(CLOUD_LIGHT_STEPS, CLOUD_LIGHT_COARSE_STEPS, coarse);
    let growth = select(CLOUD_LIGHT_GROWTH, CLOUD_LIGHT_COARSE_GROWTH, coarse);
    var step = select(CLOUD_LIGHT_FIRST, CLOUD_LIGHT_COARSE_FIRST, coarse) / c.inv_thickness;
    var travelled = 0.0;
    var od = 0.0;
    for (var j = 0u; j < count; j++) {
        let p = x + toward_light * (travelled + 0.5 * step);
        let h = cloud_height(c, p);
        if h >= 1.0 { break; }
        // The weather is large: the sample's own holds along the short path.
        travelled += step;
        let wisps = travelled * c.inv_thickness < CLOUD_LIGHT_WISPS;
        od += cloud_density_under(c, p, h, weather, footprint * exp2(f32(j) * 0.5), wisps) * step;
        step *= growth;
    }
    return od * c.extinction;
}

// Steps of the networks' depth towards the light: all the way through the
// layer, in lengths that grow with the cube of the step (the square, for the
// coarse set), from about a droplet's free path, where a cloud's brightness is
// made. A light lower than CLOUD_SUN_SLANT (a sine) goes no longer way than
// one there.
const CLOUD_SUN_STEPS: u32 = 6u;
const CLOUD_SUN_COARSE_STEPS: u32 = 3u;
const CLOUD_SUN_SLANT: f32 = 0.15;
// How much of its length a step's sample is wide.
const CLOUD_SUN_BLUR: f32 = 0.25;
// How much of the way is near the point (layer thicknesses).
const CLOUD_SUN_NEAR: f32 = 0.14;

// The optical depth towards a light for the networks: x all of it, y the near
// part. Under a low light the way leaves the cloud it started in, so each step
// looks its own weather up. `h`: the point's height in the layer;
// `sun_height`: the light's sine over the horizon there.
fn cloud_sun_depth(c: CloudLayerParams, x: vec3<f32>, h: f32, footprint: f32, toward_light: vec3<f32>, sun_height: f32) -> vec2<f32> {
    let coarse = footprint * c.inv_thickness > CLOUD_LIGHT_COARSE;
    let count = select(CLOUD_SUN_STEPS, CLOUD_SUN_COARSE_STEPS, coarse);
    let way = select(h, 1.0 - h, sun_height > 0.0) / (c.inv_thickness * max(abs(sun_height), CLOUD_SUN_SLANT));
    let near = CLOUD_SUN_NEAR / c.inv_thickness;
    var travelled = 0.0;
    var od = vec2<f32>(0.0);
    for (var j = 1u; j <= count; j++) {
        let part = f32(j) / f32(count);
        let to = way * part * part * select(part, 1.0, coarse);
        let step = to - travelled;
        let p = x + toward_light * (travelled + 0.5 * step);
        let share = clamp((near - travelled) / step, 0.0, 1.0);
        let wisps = travelled * c.inv_thickness < CLOUD_LIGHT_WISPS;
        travelled = to;
        let wide = max(footprint, step * CLOUD_SUN_BLUR);
        let weather = cloud_weather_at(c, p * (c.inner / length(p)), wide);
        let height = clamp(cloud_height(c, p), 0.0, 1.0);
        let depth = cloud_density_under(c, p, height, weather, wide, wisps) * step;
        od += depth * vec2<f32>(1.0, share);
    }
    return od * c.extinction;
}

// A point of the clouds as the networks see it: `density` (0..1) there, at
// height `h` in the layer, under `weather` (`cloud_weather_at`).
struct CloudLightPoint {
    density: f32,
    h: f32,
    weather: vec2<f32>,
}

// The layer's optical depth from its bottom to its top at full density.
fn cloud_layer_depth(c: CloudLayerParams) -> f32 {
    return c.extinction / c.inv_thickness;
}

// How much light a droplet takes each time it scatters some, on a scale that
// tells 0.99 from 0.9999.
fn cloud_absorption(c: CloudLayerParams) -> f32 {
    return sqrt(max(1.0 - dot(c.albedo, vec3<f32>(1.0 / 3.0)), 0.0));
}

fn cloud_sun_inputs(c: CloudLayerParams, p: CloudLightPoint, od: vec2<f32>, cos_theta: f32, sun_height: f32) -> array<vec4<f32>, 3> {
    let whole = cloud_layer_depth(c);
    return array<vec4<f32>, 3>(
        vec4<f32>(exp(-od.x), exp(-0.3 * od.x), exp(-0.07 * od.x), exp(-od.y)),
        vec4<f32>(log(1.0 + p.density * whole * 0.04), p.h, p.weather),
        vec4<f32>(sqrt(max(0.5 - 0.5 * cos_theta, 0.0)), sun_height, log(max(whole, 1e-3) * 0.02), cloud_absorption(c)),
    );
}

fn cloud_sky_inputs(c: CloudLayerParams, p: CloudLightPoint, view_height: f32) -> array<vec4<f32>, 2> {
    let whole = cloud_layer_depth(c);
    return array<vec4<f32>, 2>(
        vec4<f32>(log(1.0 + p.density * whole * 0.04), p.h, p.weather),
        vec4<f32>(log(max(whole, 1e-3) * 0.02), view_height, cloud_absorption(c), 0.0),
    );
}

// Light scattered towards the eye at `p`, per unit of scattering and of a
// light's irradiance: once on its way (by the depth towards the light), and more than once (`cloud_sun_network`). `cos_theta`: between the
// way to the light and the view ray; `sun_height`: the light's sine over the
// horizon there.
fn cloud_sun_scattering_fitted(
    c: CloudLayerParams, x: vec3<f32>, p: CloudLightPoint, footprint: f32, cos_theta: f32, toward_light: vec3<f32>, sun_height: f32,
) -> f32 {
    let od = cloud_sun_depth(c, x, p.h, footprint, toward_light, sun_height);
    return cloud_phase(cos_theta, 1.0) * exp(-od.x)
        + cloud_sun_network(cloud_sun_inputs(c, p, od, cos_theta, sun_height)).x;
}

// The same of the sky's light: how much of an even sky above (x) and of an
// even ground below (y) reaches the eye from `p`. `view_height`: the view
// ray's sine over the horizon.
fn cloud_sky_scattering_fitted(c: CloudLayerParams, p: CloudLightPoint, view_height: f32) -> vec2<f32> {
    return cloud_sky_network(cloud_sky_inputs(c, p, view_height)).xy;
}
