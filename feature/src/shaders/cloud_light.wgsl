// How light reaches a point of the clouds and turns to the eye there: the
// optical depth towards a light, and the light scattered more than once in the
// cloud, which small networks stand in for (`helio-network-fit`). What
// they are asked is made here, for the march and for their training alike
// (`tests/cloud_light_gpu.rs`, which path traces the truth through the clouds'
// own density). They see the cloud ahead of the point by the light grid
// (`cloud_grid.wgsl`), and their inputs have no unit: a cloud twice as
// large and half as dense is lit the same. A shader that uses this also uses
// `atmosphere_clouds`, `cloud_grid`, `cloud_sun_network`,
// `cloud_sky_network` and `cloud_ground_network`.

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
fn light_optical_depth(c: CloudLayerParams, x: vec3<f32>, weather: vec3<f32>, footprint: f32, toward_light: vec3<f32>) -> f32 {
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
// (layer thicknesses); the light grid has the rest of the way. A step's length
// grows with its place.
const CLOUD_SUN_STEPS: u32 = 2u;
const CLOUD_SUN_COARSE_STEPS: u32 = 1u;
const CLOUD_SUN_NEAR: f32 = 0.08;
// How much of its length a step's sample is wide.
const CLOUD_SUN_BLUR: f32 = 0.25;
// What the networks are told of the cloud: how far along the view ray and how
// wide (layer thicknesses). Droplets turn light a little, so most of what
// reaches the eye from a point comes from further along the ray.
const CLOUD_AHEAD: vec3<f32> = vec3<f32>(0.12, 0.35, 0.9);
const CLOUD_AHEAD_WIDE: vec3<f32> = vec3<f32>(0.12, 0.3, 0.8);

// A point of the clouds as the networks see it: `density` (0..1) there, at
// height `h` in the layer, under `weather` (`cloud_weather_at`), and the grid
// by CLOUD_AHEAD.
struct CloudLightPoint {
    density: f32,
    h: f32,
    weather: vec3<f32>,
    ahead: array<vec4<f32>, 3>,
}

// The grid `ahead` km from `x` along `view`, over `width` km: over the deck
// open to all light, and under it to none.
fn cloud_grid_ahead(c: CloudLayerParams, x: vec3<f32>, view: vec3<f32>, ahead: f32, width: f32) -> vec4<f32> {
    let place = cloud_grid_place(c, x + view * ahead);
    let within = cloud_grid_at(cloud_light, c, place, width);
    if place.z > 0.0 && place.z < 1.0 { return within; }
    // Under other decks, as open as the deck's top is.
    let over = select(vec3<f32>(1.0), within.yzw, c.among);
    return vec4<f32>(0.0, select(vec3<f32>(0.0), over, place.z >= 1.0));
}

// The point at `x`, seen along `view`.
fn cloud_light_point(
    c: CloudLayerParams, x: vec3<f32>, view: vec3<f32>, density: f32, h: f32, weather: vec3<f32>,
) -> CloudLightPoint {
    let ahead = CLOUD_AHEAD / c.inv_thickness;
    let wide = CLOUD_AHEAD_WIDE / c.inv_thickness;
    return CloudLightPoint(density, h, weather, array<vec4<f32>, 3>(
        cloud_grid_ahead(c, x, view, ahead.x, wide.x),
        cloud_grid_ahead(c, x, view, ahead.y, wide.y),
        cloud_grid_ahead(c, x, view, ahead.z, wide.z),
    ));
}

// How open the clouds of grid value `grid` are towards packed light `light`,
// `sine` over the horizon. Of a light the grid does not follow, as open as an
// even deck as deep as the cloud above.
fn cloud_grid_open(grid: vec4<f32>, light: u32, sine: f32) -> f32 {
    for (var i = 0u; i < CLOUD_GRID_LIGHTS; i++) {
        if cloud_light_grid.lights[i].w == f32(light) { return grid[1u + i]; }
    }
    return cloud_open(cloud_open_depth(grid.w) / max(abs(sine), 0.15));
}

// The optical depth from `x` (point `p`) towards packed light `light`.
fn cloud_sun_depth(
    c: CloudLayerParams, x: vec3<f32>, p: CloudLightPoint, footprint: f32, toward_light: vec3<f32>, light: u32, sine: f32,
) -> f32 {
    let coarse = footprint * c.inv_thickness > CLOUD_LIGHT_COARSE;
    let count = select(CLOUD_SUN_STEPS, CLOUD_SUN_COARSE_STEPS, coarse);
    let way = CLOUD_SUN_NEAR / c.inv_thickness;
    // The weather at its end too: a point is in a cloud, and with its own held
    // all the way none would ever end.
    let end = x + toward_light * way;
    let beyond = cloud_grid_place(c, end);
    let ahead = cloud_grid_weather(cloud_light_weather, c, beyond);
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
    if (beyond.z >= 1.0 && !c.among) || beyond.z <= 0.0 { return near; }
    return near + cloud_open_depth(cloud_grid_open(cloud_grid_at(cloud_light, c, beyond, 0.0), light, sine));
}

// The layer's optical depth from its bottom to its top at full density.
fn cloud_layer_depth(c: CloudLayerParams) -> f32 {
    return c.extinction / c.inv_thickness;
}

// The networks answer for four shares of the light that droplets keep each
// time they scatter some, from soot to water, and all colours of a cloud are
// read between those. What a cloud keeps runs evenly along the square root of
// what it takes, which tells 0.99 from 0.9999.
const CLOUD_ALBEDOS: vec4<f32> = vec4<f32>(0.5, 0.9, 0.99, 0.9999);
const CLOUD_ALBEDOS_TAKE: vec4<f32> = sqrt(vec4<f32>(1.0) - CLOUD_ALBEDOS);

// `light`, by CLOUD_ALBEDOS, for the cloud's own colour.
fn cloud_by_albedo(c: CloudLayerParams, light: vec4<f32>) -> vec3<f32> {
    let taken = sqrt(vec3<f32>(1.0) - c.albedo);
    let at = CLOUD_ALBEDOS_TAKE;
    let from_last = clamp((taken - at.w) / (at.z - at.w), vec3<f32>(0.0), vec3<f32>(1.0));
    let from_third = clamp((taken - at.z) / (at.y - at.z), vec3<f32>(0.0), vec3<f32>(1.0));
    let from_second = clamp((taken - at.y) / (at.x - at.y), vec3<f32>(0.0), vec3<f32>(1.0));
    let pale = mix(vec3<f32>(light.w), vec3<f32>(light.z), from_last);
    // Below 0.99 light fades fast: its square root runs more evenly.
    let root = mix(mix(sqrt(pale), vec3<f32>(sqrt(light.y)), from_third), vec3<f32>(sqrt(light.x)), from_second);
    return root * root;
}

// How deep the cloud ahead of a point is, over each of CLOUD_AHEAD_WIDE.
fn cloud_ahead_depth(c: CloudLayerParams, p: CloudLightPoint) -> vec3<f32> {
    let wide = CLOUD_AHEAD_WIDE * cloud_layer_depth(c);
    return log(1.0 + vec3<f32>(p.ahead[0].x, p.ahead[1].x, p.ahead[2].x) * wide);
}

fn cloud_sun_inputs(
    c: CloudLayerParams, p: CloudLightPoint, od: f32, light: u32, cos_theta: f32, sine: f32, view_height: f32,
) -> array<vec4<f32>, 4> {
    let whole = cloud_layer_depth(c);
    let open = vec3<f32>(
        cloud_grid_open(p.ahead[0], light, sine),
        cloud_grid_open(p.ahead[1], light, sine),
        cloud_grid_open(p.ahead[2], light, sine),
    );
    return array<vec4<f32>, 4>(
        vec4<f32>(exp(-od), exp(-0.3 * od), cloud_open(od), log(max(whole, 1e-3) * 0.02)),
        vec4<f32>(open, p.ahead[1].w),
        vec4<f32>(cloud_ahead_depth(c, p), log(1.0 + p.density * whole * 0.04)),
        vec4<f32>(sqrt(max(0.5 - 0.5 * cos_theta, 0.0)), sine, p.h, view_height),
    );
}

fn cloud_sky_inputs(c: CloudLayerParams, p: CloudLightPoint, view_height: f32) -> array<vec4<f32>, 3> {
    let whole = cloud_layer_depth(c);
    return array<vec4<f32>, 3>(
        vec4<f32>(p.ahead[0].w, p.ahead[1].w, p.ahead[2].w, p.h),
        vec4<f32>(cloud_ahead_depth(c, p), log(1.0 + p.density * whole * 0.04)),
        vec4<f32>(log(max(whole, 1e-3) * 0.02), view_height, 0.0, 0.0),
    );
}

// Light scattered towards the eye at `p`, per unit of scattering and of packed
// light `light`'s irradiance: once on its way (by `od`, `cloud_sun_depth`), and
// more than once (`cloud_sun_network`). `cos_theta`: between the way to the
// light and the view ray; `sine` and `view_height`: the light's and the view
// ray's sines over the horizon there.
fn cloud_sun_scattering_fitted(
    c: CloudLayerParams, p: CloudLightPoint, od: f32, light: u32, cos_theta: f32, sine: f32, view_height: f32,
) -> vec3<f32> {
    return cloud_phase(cos_theta, 1.0) * exp(-od)
        + cloud_by_albedo(c, cloud_sun_network(cloud_sun_inputs(c, p, od, light, cos_theta, sine, view_height)));
}

// The same of light that is even over the sky above, and over the ground below:
// how much of each reaches the eye from `p`.
struct CloudSkyLight {
    above: vec3<f32>,
    below: vec3<f32>,
}

fn cloud_sky_scattering_fitted(c: CloudLayerParams, p: CloudLightPoint, view_height: f32) -> CloudSkyLight {
    let asked = cloud_sky_inputs(c, p, view_height);
    return CloudSkyLight(
        cloud_by_albedo(c, cloud_sky_network(asked)),
        cloud_by_albedo(c, cloud_ground_network(asked)),
    );
}
