// How light reaches a point of the clouds and turns to the eye there: the
// optical depth towards a light, and the light scattered more than once in the
// cloud, which two small networks stand in for (`helio-network-fit`). What
// they are asked is made here, for the march and for their training alike
// (`tests/cloud_light_gpu.rs`, which path traces the truth through the clouds'
// own density). They see the cloud round the point by the light grid
// (`cloud_grid.wgsl`), and their inputs have no unit: a cloud twice as
// large and half as dense is lit the same. A shader that uses this also uses
// `atmosphere_clouds`, `cloud_grid`, `cloud_sun_network` and
// `cloud_sky_network`.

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

// Steps of the networks' depth towards the light: through the billows and wisps
// near the point, where a cloud's brightness is made, as far as CLOUD_SUN_NEAR
// (layer thicknesses, or a cell of the light grid where they are wider); the
// grid has the rest of the way. A step's length grows with its place.
const CLOUD_SUN_STEPS: u32 = 2u;
const CLOUD_SUN_COARSE_STEPS: u32 = 1u;
const CLOUD_SUN_NEAR: f32 = 0.08;
// How much of its length a step's sample is wide.
const CLOUD_SUN_BLUR: f32 = 0.25;
// The most depth the grid tells.
const CLOUD_GRID_DEPTH: f32 = 16.0;
// How wide a cloud round the point the networks are told of (layer
// thicknesses).
const CLOUD_ROUND: vec3<f32> = vec3<f32>(0.125, 0.3, 1.0);

// A point of the clouds as the networks see it: `density` (0..1) there, at
// height `h` in the layer, under `weather` (`cloud_weather_at`), at `place` on
// the light grid's map, and the grid round it by CLOUD_ROUND.
struct CloudLightPoint {
    density: f32,
    h: f32,
    weather: vec2<f32>,
    place: vec3<f32>,
    round: array<vec4<f32>, 3>,
}

fn cloud_light_point(c: CloudLayerParams, x: vec3<f32>, density: f32, h: f32, weather: vec2<f32>) -> CloudLightPoint {
    let place = cloud_grid_place(c, x);
    let wide = CLOUD_ROUND / c.inv_thickness;
    return CloudLightPoint(density, h, weather, place, array<vec4<f32>, 3>(
        cloud_grid_at(cloud_light, place, wide.x),
        cloud_grid_at(cloud_light, place, wide.y),
        cloud_grid_at(cloud_light, place, wide.z),
    ));
}

// What share of packed light `light`, `sine` over the horizon, reaches the
// clouds of grid value `grid`. Of a light the grid does not follow, what an
// even deck as deep as the cloud above would leave.
fn cloud_grid_share(grid: vec4<f32>, light: u32, sine: f32) -> f32 {
    for (var i = 0u; i < CLOUD_GRID_LIGHTS; i++) {
        if cloud_light_grid.lights[i].w == f32(light) { return grid[1u + i]; }
    }
    return exp(-cloud_sky_depth(grid.w) / max(abs(sine), 0.15));
}

// The optical depth from `x` (point `p`) towards packed light `light`.
fn cloud_sun_depth(
    c: CloudLayerParams, x: vec3<f32>, p: CloudLightPoint, footprint: f32, toward_light: vec3<f32>, light: u32, sine: f32,
) -> f32 {
    let coarse = footprint * c.inv_thickness > CLOUD_LIGHT_COARSE;
    let count = select(CLOUD_SUN_STEPS, CLOUD_SUN_COARSE_STEPS, coarse);
    let way = max(CLOUD_SUN_NEAR / c.inv_thickness, cloud_grid_cell(p.place));
    // The weather at its end too: a point is in a cloud, and with its own held
    // all the way none would ever end.
    let end = x + toward_light * way;
    let beyond = cloud_grid_place(c, end);
    let ahead = cloud_grid_weather(cloud_light_weather, beyond);
    var travelled = 0.0;
    var near = 0.0;
    for (var j = 1u; j <= count; j++) {
        let part = f32(j) / f32(count);
        let to = way * part * part;
        let step = to - travelled;
        let middle = travelled + 0.5 * step;
        let q = x + toward_light * middle;
        let weather = mix(p.weather, ahead, middle / way);
        near += cloud_density_under(c, q, cloud_height(c, q), weather, max(footprint, step * CLOUD_SUN_BLUR), true) * step;
        travelled = to;
    }
    near *= c.extinction;
    if beyond.z >= 1.0 || beyond.z <= 0.0 { return near; }
    let reached = cloud_grid_share(cloud_grid_at(cloud_light, beyond, 0.0), light, sine);
    return near + min(-log(max(reached, 1e-7)), CLOUD_GRID_DEPTH);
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

// How deep the cloud round a point is, over each width of CLOUD_ROUND.
fn cloud_round_depth(c: CloudLayerParams, p: CloudLightPoint) -> vec3<f32> {
    let wide = CLOUD_ROUND * cloud_layer_depth(c);
    return log(1.0 + vec3<f32>(p.round[0].x, p.round[1].x, p.round[2].x) * wide);
}

fn cloud_sun_inputs(
    c: CloudLayerParams, p: CloudLightPoint, od: f32, light: u32, cos_theta: f32, sine: f32,
) -> array<vec4<f32>, 4> {
    let whole = cloud_layer_depth(c);
    let lit = sqrt(vec3<f32>(
        cloud_grid_share(p.round[0], light, sine),
        cloud_grid_share(p.round[1], light, sine),
        cloud_grid_share(p.round[2], light, sine),
    ));
    return array<vec4<f32>, 4>(
        vec4<f32>(exp(-od), exp(-0.3 * od), exp(-0.07 * od), log(max(whole, 1e-3) * 0.02)),
        vec4<f32>(lit, p.round[1].w),
        vec4<f32>(cloud_round_depth(c, p), log(1.0 + p.density * whole * 0.04)),
        vec4<f32>(sqrt(max(0.5 - 0.5 * cos_theta, 0.0)), sine, p.h, cloud_absorption(c)),
    );
}

fn cloud_sky_inputs(c: CloudLayerParams, p: CloudLightPoint, view_height: f32) -> array<vec4<f32>, 3> {
    let whole = cloud_layer_depth(c);
    return array<vec4<f32>, 3>(
        vec4<f32>(p.round[0].w, p.round[1].w, p.round[2].w, p.h),
        vec4<f32>(cloud_round_depth(c, p), log(1.0 + p.density * whole * 0.04)),
        vec4<f32>(log(max(whole, 1e-3) * 0.02), view_height, cloud_absorption(c), 0.0),
    );
}

// Light scattered towards the eye at `p`, per unit of scattering and of packed
// light `light`'s irradiance: once on its way (by `od`, `cloud_sun_depth`), and
// more than once (`cloud_sun_network`). `cos_theta`: between the way to the
// light and the view ray; `sine`: the light's over the horizon there.
fn cloud_sun_scattering_fitted(
    c: CloudLayerParams, p: CloudLightPoint, od: f32, light: u32, cos_theta: f32, sine: f32,
) -> f32 {
    return cloud_phase(cos_theta, 1.0) * exp(-od)
        + cloud_sun_network(cloud_sun_inputs(c, p, od, light, cos_theta, sine)).x;
}

// The same of the sky's light: how much of an even sky above (x) and of an
// even ground below (y) reaches the eye from `p`. `view_height`: the view
// ray's sine over the horizon.
fn cloud_sky_scattering_fitted(c: CloudLayerParams, p: CloudLightPoint, view_height: f32) -> vec2<f32> {
    return cloud_sky_network(cloud_sky_inputs(c, p, view_height)).xy;
}
