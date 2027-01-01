//!use helio_prelude
//!use frame_hash
//!use frame_sampling
//!use frame_sky
//!use sky_layers
//!use atmosphere_clouds
//!use cloud_grid
//!use cloud_light
//!use cloud_sun_network
//!use cloud_sky_network
//!use cloud_ground_network
//!use sky_table
//!use sun_transmittance
// The clouds seen from the camera (`clouds` module docs), at half the
// lighting target's resolution, a quarter of its pixels traced each frame.
//
// `trace` marches one pixel of each 2x2 block of half-resolution pixels (a
// different one each frame, in a 4-frame cycle) through the layer, up to
// the farthest geometry under the pixel, and crosses the cirrus sheet: the
// light the clouds scatter towards the eye, through the air in front of
// them (aerial perspective), and their transmittance. `reconstruct` fills every half-resolution pixel:
// the traced ones blend into their reprojected history, the others keep it,
// clamped to the traced neighbourhood (or take the trace's interpolation
// where there is no history).
//
// `sun_visibility` (full resolution) is the sun's visibility at each
// pixel's surface for deferred lighting: the occluders'
// (`directional_visibility`'s layer for the sun, where one is published)
// times the clouds' shadow, per channel; a is 0 where the light list has no
// sun.
//
// Outputs (half resolution): colour (rgb radiance, a opacity: one minus
// the transmittance, so zero is clear sky) and
// depth (Rg32Float, full precision for planets seen from orbit; r: distance
// to the clouds' front, the transmittance-weighted mean depth, km; g: the
// geometry the pixel's footprint ends at, km, or CLOUD_UNLIMITED where it
// reaches the sky), which the composite reads.

struct TraceParams {
    full: vec2<u32>,
    half: vec2<u32>,
    quarter: vec2<u32>,
    // The half-resolution pixel of each 2x2 block traced this frame.
    sub: vec2<u32>,
    frame: u32,
    // Non-zero when last frame's output is this frame's history.
    history: u32,
    // The camera's jitter last frame (NDC).
    previous_jitter: vec2<f32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(2) var<storage, read> sky_table: array<vec4<f32>>;
@group(0) @binding(3) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(4) var multi_scattering_lut: texture_2d<f32>;
@group(0) @binding(5) var aerial_lut: texture_3d<f32>;
@group(0) @binding(6) var depth_texture: texture_depth_2d;
@group(0) @binding(7) var cloud_weather: texture_3d<f32>;
@group(0) @binding(8) var cloud_shape: texture_3d<f32>;
@group(0) @binding(9) var cloud_detail: texture_3d<f32>;
@group(0) @binding(10) var cloud_noise_sampler: sampler;
@group(0) @binding(11) var lut_sampler: sampler;
@group(0) @binding(12) var<uniform> params: TraceParams;
@group(0) @binding(13) var trace_color_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var trace_depth_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(15) var trace_color: texture_2d<f32>;
@group(0) @binding(16) var trace_depth: texture_2d<f32>;
@group(0) @binding(17) var history_color: texture_2d<f32>;
@group(0) @binding(18) var history_depth: texture_2d<f32>;
@group(0) @binding(19) var color_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(20) var depth_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(21) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(22) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(23) var directional_visibility: texture_2d_array<f32>;
@group(0) @binding(24) var sun_visibility_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(25) var cloud_planet_weather: texture_cube_array<f32>;
// The sky's own layers (`helio_pass_sky::SKY_LAYERS`).
@group(0) @binding(26) var<storage, read> layers: SkyLayersFrame;
@group(0) @binding(31) var<storage, read> cloud_changes: CloudChanges;
// The clouds' light grid (`cloud_grid.wgsl`).
@group(0) @binding(32) var cloud_light: texture_3d<f32>;
@group(0) @binding(33) var<storage, read> cloud_light_grid: CloudLightGrid;
@group(0) @binding(34) var cloud_light_weather: texture_2d_array<f32>;
// The transmittance per channel of the air in front (`SKY_AERIAL_TRANSMITTANCE`).
@group(0) @binding(35) var aerial_transmittance_lut: texture_3d<f32>;
// Active directional light IDs parallel to `directional_visibility` layers.
@group(0) @binding(27) var<storage, read> directional_visibility_lights: array<u32>;
// The frame's blue noise (`helio_frame_api::sampling`).
@group(0) @binding(28) var frame_sampling_scalar: texture_2d_array<u32>;
// The snippet's other mask. No entry point here reads it, so nothing binds it.
@group(0) @binding(29) var frame_sampling_vec2: texture_2d_array<u32>;

// Stored as the limit of a footprint that reaches the sky (km).
const CLOUD_UNLIMITED: f32 = 1e8;
// How much of the sun's light a deck of thick white clouds gives back upwards.
const CLOUD_DECK_GIVES: f32 = 0.7;
// Farther than anything a ray reaches (km).
const CLOUD_NOWHERE: f32 = 1e9;
// Primary steps: at least, at most, and per layer thickness.
override CLOUD_MIN_STEPS: f32 = 24.0;
override CLOUD_MAX_STEPS: f32 = 96.0;
override CLOUD_STEPS_PER_THICKNESS: f32 = 40.0;
// The farthest span marched (km): grazing rays along the layer stop there.
const CLOUD_MAX_SPAN_THICKNESSES: f32 = 40.0;
// Steps at least, where the noise under a pixel is resolved by fewer.
const CLOUD_FEWEST_STEPS: f32 = 6.0;
// Empty space: where the weather covers less than this share of the sky
// under a pixel, the march looks CLOUD_LEAP_STEPS steps wide, and leaps
// half of that where the cover there is as thin.
const CLOUD_LEAP_COVER: f32 = 1e-3;
const CLOUD_LEAP_STEPS: f32 = 16.0;
// Primary steps from one lookup of the weather to the next.
const CLOUD_WEATHER_REUSE: f32 = 3.0;
// Primary steps for the radius of the narrowest hole, on the way through where
// the holes are.
const CLOUD_HOLE_STEPS: f32 = 2.0;
// How much of the history a traced pixel keeps: each pixel is traced every
// fourth frame, so it averages about 4 / (1 - weight) frames.
const CLOUD_HISTORY_WEIGHT: f32 = 0.85;
// How much of the history a non-traced pixel keeps: slightly higher than
// traced so steady clouds stay sharp while diverging or jittered pixels in
// a 2x2 quad converge instead of freezing into a 4x4 full-res checkerboard.
const CLOUD_HISTORY_NONTRACED_WEIGHT: f32 = 0.90;
// Variance-clipping width (standard deviations) over the depth-compatible
// quarter-resolution neighbourhood around the pixel.
const CLOUD_CLAMP_SIGMA: f32 = 1.5;
// Steps of the air in front of the clouds from space.
const CLOUD_SPACE_AIR_STEPS: f32 = 12.0;

// The frame's sampling dimension of the march's start (of the first traced
// pixel of a block; the other three follow it).
const CLOUD_JITTER_DIMENSION: u32 = 0x5c10u;

// Where along its first step the ray of trace texel `texel` starts this
// frame, in (0, 1). Blue noise over the trace lattice, not over the half-
// resolution pixels: a pattern made for neighbouring pixels read every
// second pixel degenerates into a low-frequency wave, seen as regular
// stripes through the clouds. Each pixel of a block has its own dimension,
// and its values are blue noise over its own traces (one in four frames).
fn cloud_jitter(texel: vec2<u32>, frame: u32) -> f32 {
    return frame_sample1(texel, frame >> 2u, CLOUD_JITTER_DIMENSION + (frame & 3u));
}

// The farthest depth under half-resolution pixel `p` (its 2x2 full-
// resolution pixels).
fn footprint_depth(p: vec2<u32>) -> f32 {
    let base = vec2<i32>(p * 2u);
    let last = vec2<i32>(params.full) - 1;
    var farthest = 1.0;
    for (var k = 0; k < 4; k++) {
        let d = textureLoad(depth_texture, min(base + vec2<i32>(k & 1, k >> 1), last), 0);
        farthest = helio_depth_farthest(farthest, d);
    }
    return farthest;
}

// The view ray (unit, world) through the centre of half-resolution pixel
// `p`, and its length per unit of view depth. The clouds' picture, like every
// medium's, lies on the unjittered screen: a still view's pixel is one ray,
// and what it holds is where that ray says.
fn pixel_ray(p: vec2<u32>) -> vec4<f32> {
    return ray_at(vec2<f32>(p) + 0.5);
}

// The same through the point `at` (pixels).
fn ray_at(at: vec2<f32>) -> vec4<f32> {
    let uv = at / vec2<f32>(params.half);
    let ray = sky_view_ray(cameras[0].view, cameras[0].proj, helio_uv_to_ndc(uv) + cameras[0].jitter_frame.xy);
    let len = length(ray);
    return vec4<f32>(ray / len, len);
}

// How far (km) along `d` clouds are that are `front` along `other`, a way near
// it: as high up. From space the ground falls away between two pixels by more
// than clouds are high, and one's distance is over or under the other's clouds.
fn front_along(d: vec3<f32>, other: vec3<f32>, front: f32) -> f32 {
    let up = normalize(sky_frame.eye.xyz + other * front);
    let sinks = dot(other, up);
    let mine = dot(d, up);
    // Along the clouds the height says nothing of how far they are.
    if sinks * mine <= 0.0 || abs(mine) < 0.02 { return front; }
    return front * clamp(sinks / mine, 0.5, 2.0);
}

// The distance (km) geometry under depth `depth` lies along a ray of
// `ray_len` per unit of view depth, or CLOUD_UNLIMITED for sky.
fn geometry_limit(depth: f32, ray_len: f32) -> f32 {
    if helio_is_sky(depth) { return CLOUD_UNLIMITED; }
    return min(ray_len * helio_view_depth(cameras[0].proj, depth) * 0.001, CLOUD_UNLIMITED);
}

// Direct illumination is summed for every packed directional light so a moon
// or additional sun illuminates the cloud volume with its own direction and
// color/intensity.
fn cloud_directional_radiance(
    c: CloudLayerParams, x: vec3<f32>, at: CloudLightPoint, footprint: f32, view_ray: vec3<f32>,
) -> vec3<f32> {
    var direct = vec3<f32>(0.0);
    let r = length(x);
    for (var i = 0u; i < sky_frame.directional_light_count.x; i++) {
        let base = i * 3u;
        let toward_light = sky_frame.directional_lights[base].xyz;
        let energy = sky_frame.directional_lights[base + 1u].rgb;
        let transmittance = sky_sun_transmittance_lut(
            sky_frame.params, transmittance_lut, lut_sampler, r, dot(x / r, toward_light));
        let cos_theta = dot(view_ray, toward_light);
        let sine = dot(x / r, toward_light);
        let od = cloud_sun_depth(c, x, at, footprint, toward_light, i, sine);
        let scattered = cloud_sun_scattering(c, at, od, i, cos_theta, sine, dot(x / r, view_ray));
        let gain = select(1.0, c.moon_gain, sky_is_celestial(sky_frame.directional_lights[base + 2u]));
        direct += gain * transmittance * energy * scattered;
    }
    return direct;
}

struct CloudTrace {
    color: vec4<f32>,
    front: f32,
}

// Irradiance / pi the planet's sunlit ground gives a surface facing down at
// radius `r` under local up `up`: a flat Lambertian ground lit by each sun and its sky.
fn cloud_ground_light(r: f32, up: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    let p = sky_frame.params;
    var light = vec3<f32>(0.0);
    for (var i = 0u; i < sky_frame.directional_light_count.x; i++) {
        let base = i * 3u;
        let mu_s = dot(up, sky_frame.directional_lights[base].xyz);
        light += sky_ground_light(p, transmittance_lut, multi_scattering_lut, lut_sampler, mu_s)
            * sky_frame.directional_lights[base + 1u].rgb;
    }
    let above = max(r / p.bottom_radius, 1.0);
    return light * albedo / (above * above);
}

// How much more light the decks under deck `c` give back than the ground they
// hide: by how much of it each covers, the highest last.
fn cloud_decks_under(c: CloudLayerParams) -> vec3<f32> {
    let ground = sky_frame.params.ground_albedo;
    var gives = ground;
    var over = 0.0;
    for (var n = 0u; n < CLOUD_MORE_DECKS; n++) {
        // The next one up.
        var next = c.inner;
        var share = 0.0;
        var albedo = vec3<f32>(0.0);
        for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) {
            if k == c.deck || !cloud_deck_on(k) { continue; }
            let deck = cloud_deck_params(sky_frame.params, k);
            if deck.inner <= over || deck.inner >= next { continue; }
            next = deck.inner;
            share = deck.coverage;
            albedo = deck.albedo;
        }
        if share <= 0.0 { break; }
        over = next;
        gives = mix(gives, albedo * CLOUD_DECK_GIVES, share);
    }
    return gives - ground;
}

// The cirrus sheet seen along `d` (unit) from the eye, crossed `t` km away
// with `footprint` km pixels: rgb its radiance, w its transmittance.
fn trace_cirrus(c: CloudLayerParams, d: vec3<f32>, t: f32, footprint: f32) -> vec4<f32> {
    let x = sky_frame.eye.xyz + d * t;
    let depth = cirrus_depth(c, x, footprint);
    if depth <= 0.0 { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let up = normalize(x);
    // Slanted through the sheet, the view and the light cross more of it.
    let od = depth / max(abs(dot(d, up)), 0.08);
    var direct = vec3<f32>(0.0);
    for (var i = 0u; i < sky_frame.directional_light_count.x; i++) {
        let base = i * 3u;
        let toward_light = sky_frame.directional_lights[base].xyz;
        let energy = sky_frame.directional_lights[base + 1u].rgb;
        let od_sun = depth / max(dot(toward_light, up), 0.08);
        let sunlight = sky_sun_transmittance_lut(
            sky_frame.params, transmittance_lut, lut_sampler, length(x), dot(up, toward_light));
        let gain = select(1.0, c.moon_gain, sky_is_celestial(sky_frame.directional_lights[base + 2u]));
        direct += gain * sunlight * energy
            * cirrus_sun_scattering(dot(d, toward_light), od_sun);
    }
    let sky = sky_table_eval_clear(d * t, up);
    let source = c.albedo * (direct + 0.5 * (sky + c.night_fill));
    let opacity = 1.0 - exp(-od);
    return vec4<f32>(source * opacity, 1.0 - opacity);
}

// What a ray has seen so far: the light, how much still gets through, and the
// weights of how far the clouds are.
struct CloudSeen {
    radiance: vec3<f32>,
    transmittance: f32,
    depth_sum: f32,
    weight_sum: f32,
}

// A ray that so little comes through ends. What it did not look through hides the
// rest: a hundredth of the sun is brighter than any cloud before it. So this much
// is none, and what is more is as much less of all.
const CLOUD_ENOUGH: f32 = 0.01;

// Something `t` km away before what is still to be seen: its light and what it
// lets through.
fn see_sheet(seen: ptr<function, CloudSeen>, sheet: vec4<f32>, t: f32) {
    let weight = (*seen).transmittance * (1.0 - sheet.w);
    (*seen).radiance += (*seen).transmittance * sheet.rgb;
    (*seen).depth_sum += t * weight;
    (*seen).weight_sum += weight;
    (*seen).transmittance *= sheet.w;
}

// Deck `c` along `d` over `segment` (km), as far as `limit`, after what is
// `seen`, in `finest` steps a km at least where they can be seen. `share`: how much
// of the way through the deck this is.
fn march_deck(
    seen: ptr<function, CloudSeen>, c: CloudLayerParams, segment: vec2<f32>, d: vec3<f32>, limit: f32, jitter: f32,
    pixel_angle: f32, finest: f32, share: f32,
) {
    let eye = sky_frame.eye.xyz;
    let thickness = 1.0 / c.inv_thickness;
    let t0 = segment.x;
    let span = min(min(segment.y, limit), t0 + CLOUD_MAX_SPAN_THICKNESSES * thickness) - t0;
    if span <= 0.0 { return; }
    // Voxel cells near enough to see take a step each at most.
    let per_cell = select(0.0, span / max(c.voxel, 1e-6), c.voxel > 0.0 && t0 * pixel_angle < c.voxel);
    // No finer than half the footprint of a pixel where the layer begins:
    // from afar the noise under a pixel is its mean (the mips' spread).
    let resolved = ceil(span / max(0.5 * t0 * pixel_angle, 1e-4));
    let wanted = max(min(ceil(span * max(c.inv_thickness * CLOUD_STEPS_PER_THICKNESS, finest)), resolved), per_cell);
    let fewest = clamp(resolved, CLOUD_FEWEST_STEPS, max(CLOUD_MIN_STEPS * share, CLOUD_FEWEST_STEPS));
    // Beside the holes no more than that much of the way has without them.
    let most = select(CLOUD_MAX_STEPS, max(CLOUD_MAX_STEPS * share, fewest), finest <= 0.0);
    let steps = clamp(wanted, fewest, most);
    let dt = span / steps;
    // The sky's light on the deck, from its middle along the ray: above
    // (dimmed towards the base, under the cloud) and below (the ground's).
    let mid = d * (t0 + 0.5 * span);
    let up = normalize(eye + mid);
    let sky_above = sky_table_eval_clear(mid, up);
    // The ground under the layer lights it whether or not the sky's light
    // below the horizon is black for surfaces (the table then holds none).
    var sky_below = sky_table_eval_clear(mid, -up);
    if sky_frame.directional_light_count.z != 0u {
        sky_below += cloud_ground_light(length(eye + mid), up, sky_frame.params.ground_albedo);
    }
    if c.among { sky_below += cloud_ground_light(length(eye + mid), up, cloud_decks_under(c)); }
    // The weather, looked up every CLOUD_WEATHER_REUSE steps while those
    // steps lie within a texel of its finest noise (it changes over
    // kilometres, short steps over tens of metres), and in a line between two
    // lookups: held for the steps after one, it would lay the clouds' edges
    // behind where they are and show as stripes, as the jitter moves the march
    // by one step only. Every step otherwise, or long grazing steps band it.
    let reuse = select(1.0, CLOUD_WEATHER_REUSE, dt * CLOUD_WEATHER_REUSE < 1.0 / c.groups_texels);
    let weather_span = reuse * dt;
    var weather_behind = vec4<f32>(0.0);
    var weather_ahead = vec4<f32>(0.0);
    // Where along the ray `weather_ahead` is.
    var weather_t = -1.0;
    for (var i = 0.0; i < steps; i += 1.0) {
        let t = t0 + (i + jitter) * dt;
        let x = cloud_point(c, eye + d * t);
        let footprint = t * pixel_angle;
        let r_x = length(x);
        let h_x = (r_x - c.inner) * c.inv_thickness;
        if h_x <= 0.0 || h_x >= 1.0 { continue; }
        if t > weather_t - 0.5 * dt {
            // The last lookup is this step's, unless the march came from
            // before the layer or leapt.
            weather_behind = weather_ahead;
            if abs(t - weather_t) > 0.5 * dt {
                weather_behind = cloud_weather_at(c, x * (c.inner / r_x), footprint);
            }
            weather_t = t + weather_span;
            let ahead = cloud_point(c, eye + d * weather_t);
            weather_ahead = cloud_weather_at(c, ahead * (c.inner / length(ahead)), footprint);
        }
        let weather = mix(weather_ahead, weather_behind, (weather_t - t) / weather_span);
        let density = cloud_density_under(c, x, h_x, weather, footprint, true);
        if density <= 0.0 {
            // Clear weather: leap ahead while it stays clear wider round.
            if weather.x < CLOUD_LEAP_COVER {
                let wide = max(CLOUD_LEAP_STEPS * dt, footprint);
                if cloud_weather_at(c, x * (c.inner / length(x)), wide).x < CLOUD_LEAP_COVER {
                    i += max(floor(0.5 * wide / dt) - 1.0, 0.0);
                }
            }
            continue;
        }
        let sigma = density * c.extinction;
        let h = h_x;
        let at = cloud_light_point(c, x, d, density, h, weather);
        let direct = cloud_directional_radiance(c, x, at, footprint, d);
        // The sky's light above and the ground's below, as evenly spread.
        let sky = cloud_sky_scattering(c, at, dot(x / r_x, d));
        let ambient = sky_above * sky.above + sky_below * sky.below + c.night_fill * mix(0.35, 1.0, h);
        let source = c.albedo * (direct + ambient) * sigma;
        let step_t = exp(-sigma * dt);
        (*seen).radiance += (*seen).transmittance * source * (1.0 - step_t) / sigma;
        let weight = (*seen).transmittance * (1.0 - step_t);
        (*seen).depth_sum += t * weight;
        (*seen).weight_sum += weight;
        (*seen).transmittance *= step_t;
        if (*seen).transmittance < CLOUD_ENOUGH { break; }
    }
}

// Where the way along `d` from `t0` to `t1` km meets holes in the clouds: from the
// first to the last. None: `t1` to `t1`.
fn holes_met(d: vec3<f32>, t0: f32, t1: f32) -> vec2<f32> {
    let eye = sky_frame.eye.xyz;
    let none = vec2<f32>(t1);
    let around = ray_sphere(eye - cloud_changes.holes_around.xyz, d, sqrt(cloud_changes.holes_around.w));
    if around.y <= t0 || around.x >= t1 { return none; }
    var met = vec2<f32>(t1, t0);
    for (var i = 1u; i <= cloud_changes.holes; i++) {
        // The ball round it, and round the next one that it goes on to.
        let hole = cloud_changes.list[MOST_CLOUD_CHANGES - i];
        var middle = hole.at;
        var radius = inverseSqrt(hole.inverse_square);
        if hole.tall > 0.0 {
            let next = cloud_changes.list[MOST_CLOUD_CHANGES - i - 1u];
            middle = 0.5 * (hole.at + next.at);
            radius = max(radius, inverseSqrt(next.inverse_square)) + 0.5 * distance(hole.at, next.at);
        }
        let through = ray_sphere(eye - middle, d, radius);
        if through.y <= t0 || through.x >= t1 { continue; }
        met = vec2<f32>(min(met.x, max(through.x, t0)), max(met.y, min(through.y, t1)));
    }
    return select(none, met, met.y > met.x);
}

// The same past the holes in the clouds: a long way through the layer has steps
// that are longer than a hole is wide, so the part from the first hole it meets to
// the last is marched by itself, in steps of its own.
fn march_deck_and_holes(
    seen: ptr<function, CloudSeen>, c: CloudLayerParams, segment: vec2<f32>, d: vec3<f32>, limit: f32, jitter: f32,
    pixel_angle: f32,
) {
    let end = min(min(segment.y, limit), segment.x + CLOUD_MAX_SPAN_THICKNESSES / c.inv_thickness);
    let span = end - segment.x;
    var holes = vec2<f32>(end);
    var finest = 0.0;
    if cloud_changes.holes > 0u && span > 0.0 {
        finest = CLOUD_HOLE_STEPS / cloud_changes.narrowest;
        // The steps it has anyway are often as short.
        let own = min(c.inv_thickness * CLOUD_STEPS_PER_THICKNESS, CLOUD_MAX_STEPS / span);
        if own < 0.75 * finest { holes = holes_met(d, segment.x, end); }
    }
    if holes.y <= holes.x {
        march_deck(seen, c, segment, d, limit, jitter, pixel_angle, 0.0, 1.0);
        return;
    }
    let parts = vec4<f32>(segment.x, holes, end);
    for (var i = 0u; i < 3u; i++) {
        let part = vec2<f32>(parts[i], parts[i + 1u]);
        march_deck(seen, c, part, d, limit, jitter, pixel_angle, select(0.0, finest, i == 1u), (part.y - part.x) / span);
        if (*seen).transmittance < CLOUD_ENOUGH { return; }
    }
}

// The air along `d` from `t0` to `t1` km under every light, step by step.
// `shaded`: in the clouds' shadow, as the aerial volume's is.
fn air_before(d: vec3<f32>, t0: f32, t1: f32, shaded: bool) -> Scattering {
    let eye = sky_frame.eye.xyz;
    let air = sky_aerial_air(sky_frame.params, layers.params.aerial_extra_density);
    var out = Scattering(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(0.0));
    for (var i = 0u; i < sky_frame.directional_light_count.x; i++) {
        let sun = sky_frame.directional_lights[i * 3u].xyz;
        let energy = sky_frame.directional_lights[i * 3u + 1u].rgb;
        // The shadow map holds the first light's.
        if i > 0u || !shaded {
            let all = sky_integrate(air, sun, transmittance_lut, multi_scattering_lut, lut_sampler,
                eye, d, t0, t1, CLOUD_SPACE_AIR_STEPS, false);
            out.radiance += all.radiance * energy;
            if i == 0u { out.transmittance = all.transmittance; }
            continue;
        }
        let dt = (t1 - t0) / CLOUD_SPACE_AIR_STEPS;
        for (var k = 0.0; k < CLOUD_SPACE_AIR_STEPS; k += 1.0) {
            let t = t0 + k * dt;
            let part = sky_integrate(air, sun, transmittance_lut, multi_scattering_lut, lut_sampler,
                eye, d, t, t + dt, 1.0, false);
            var radiance = part.radiance;
            let ahead = d * (t + 0.5 * dt);
            let lit = sun_transmittance_high(ahead * 1000.0);
            if lit < 1.0 {
                let r = length(eye + ahead);
                let mu_s = max(dot((eye + ahead) / r, sun), 0.0);
                let sunlight = sky_sun_transmittance_lut(air, transmittance_lut, lut_sampler, r, mu_s);
                radiance = air_under_clouds(air, r, mu_s, sunlight, lit, part);
            }
            out.radiance += out.transmittance * radiance * energy;
            out.transmittance *= part.transmittance;
        }
    }
    return out;
}

// The clouds along `d` as far as `limit`. `pixel_angle`: radians between
// neighbouring rays, for the noise's mips. `on_screen`: `uv` is where the ray
// crosses the view, and the air in front is the aerial volume's; else it is
// integrated along the ray, in the clouds' shadow too.
//
// The decks one after the other, the nearest first. Where two overlap, what
// gets through both is exact, and the nearer one's light is taken whole before
// the other's.
fn trace_clouds(d: vec3<f32>, limit: f32, uv: vec2<f32>, jitter: f32, pixel_angle: f32, on_screen: bool) -> CloudTrace {
    var out: CloudTrace;
    out.color = vec4<f32>(0.0);
    out.front = limit;
    let eye = sky_frame.eye.xyz;
    let layer = cloud_layer_params(sky_frame.params);
    var seen = CloudSeen(vec3<f32>(0.0), 1.0, 0.0, 0.0);
    let cirrus_t = cirrus_crossing(layer, eye, d);
    var cirrus = layer.cirrus > 0.0 && cirrus_t > 0.0 && cirrus_t < limit;
    // Where each deck begins along the ray: past the limit, none.
    var begins = array<f32, 4>(CLOUD_NOWHERE, CLOUD_NOWHERE, CLOUD_NOWHERE, CLOUD_NOWHERE);
    for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) {
        if !cloud_deck_on(k) { continue; }
        let segment = cloud_layer_segment(cloud_deck_params(sky_frame.params, k), eye, d);
        if min(segment.y, limit) > segment.x { begins[k] = segment.x; }
    }
    for (var n = 0u; n <= CLOUD_MORE_DECKS; n++) {
        var k = 0u;
        for (var other = 1u; other <= CLOUD_MORE_DECKS; other++) {
            if begins[other] < begins[k] { k = other; }
        }
        if begins[k] >= CLOUD_NOWHERE { break; }
        if cirrus && cirrus_t < begins[k] {
            see_sheet(&seen, trace_cirrus(layer, d, cirrus_t, cirrus_t * pixel_angle), cirrus_t);
            cirrus = false;
        }
        begins[k] = CLOUD_NOWHERE;
        let c = cloud_deck_params(sky_frame.params, k);
        march_deck_and_holes(&seen, c, cloud_layer_segment(c, eye, d), d, limit, jitter, pixel_angle);
        if seen.transmittance < CLOUD_ENOUGH { break; }
    }
    if cirrus {
        see_sheet(&seen, trace_cirrus(layer, d, cirrus_t, cirrus_t * pixel_angle), cirrus_t);
    }
    if seen.weight_sum <= 0.0 { return out; }
    seen.transmittance = max(seen.transmittance - CLOUD_ENOUGH, 0.0) / (1.0 - CLOUD_ENOUGH);
    seen.radiance /= 1.0 - CLOUD_ENOUGH;
    out.front = seen.depth_sum / seen.weight_sum;
    // The air between the eye and the clouds' front.
    var air_radiance: vec3<f32>;
    var air_transmittance: vec3<f32>;
    if !on_screen || length(eye) > sky_frame.params.top_radius {
        let air_segment = sky_segment(sky_frame.params, eye, d, false);
        let front = max(min(out.front, air_segment.y), air_segment.x);
        let air = air_before(d, air_segment.x, front, !on_screen);
        air_radiance = air.radiance;
        air_transmittance = air.transmittance;
    } else {
        let reach = sky_aerial_reach(sky_frame);
        air_radiance = aerial_perspective_at(aerial_lut, lut_sampler, uv, out.front, reach).rgb;
        air_transmittance = aerial_transmittance_at(aerial_transmittance_lut, lut_sampler, uv, out.front, reach);
    }
    out.color = vec4<f32>(seen.radiance * air_transmittance + air_radiance * (1.0 - seen.transmittance), 1.0 - seen.transmittance);
    return out;
}

// ── Clouds in the sky's light ─────────────────────────────────────────────
//
// The sky's tables hold air and ground. What the clouds round the eye change
// is measured here: a fixed set of directions over the upper hemisphere,
// all of them marched in the first frame and SKY_CAPTURE_A_FRAME in each one
// after, with the clouds' own march (between broken clouds the directions
// differ too much for a share of them to stand for the sky). Each keeps the
// drawn clouds less the clear sky they cover (averaged over its visits), and
// all of them are projected on L2 harmonics every frame. The atmosphere's
// pass, the frame's only writer, copies those into `SkyFrame.cover_sky`.

const SKY_CAPTURE_DIRECTIONS: u32 = 256u;
const SKY_CAPTURE_A_FRAME: u32 = 32u;
// Radians a capture ray stands for, for the noise's mips and the steps: half
// the directions' spacing. The frame waits for the longest of these marches,
// a low one, and finer steps would only make that longer.
const SKY_CAPTURE_ANGLE: f32 = 0.08;
// How much of a direction's new march it takes.
const SKY_CAPTURE_BLEND: f32 = 0.25;

// The directions' values (rgb), then the nine harmonics.
@group(0) @binding(30) var<storage, read_write> sky_capture: array<vec4<f32>, 265>;

fn sky_capture_direction(i: u32, up: vec3<f32>) -> vec3<f32> {
    let z = 1.0 - (f32(i) + 0.5) / f32(SKY_CAPTURE_DIRECTIONS);
    let a = f32(i) * 2.39996323;
    let q = sqrt(max(1.0 - z * z, 0.0));
    let side = normalize(cross(up, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.9)));
    return up * z + side * (q * cos(a)) + cross(up, side) * (q * sin(a));
}

// The clear sky along `d` from the eye, which the drawn clouds cover.
fn sky_capture_clear(d: vec3<f32>) -> vec3<f32> {
    let p = sky_frame.params;
    let eye = sky_frame.eye.xyz;
    let segment = sky_segment(p, eye, d, false);
    var radiance = vec3<f32>(0.0);
    if segment.y <= segment.x { return radiance; }
    for (var i = 0u; i < sky_frame.directional_light_count.x; i++) {
        let base = i * 3u;
        radiance += sky_integrate(p, sky_frame.directional_lights[base].xyz, transmittance_lut,
            multi_scattering_lut, lut_sampler, eye, d, segment.x, segment.y, CLOUD_SPACE_AIR_STEPS, true).radiance
            * sky_frame.directional_lights[base + 1u].rgb;
    }
    return radiance;
}

// Marches direction `i` and keeps what its clouds change. A direction not yet
// marched takes its first whole (w: marched).
fn sky_capture_march(i: u32) {
    let d = sky_capture_direction(i, normalize(sky_frame.eye.xyz));
    let jitter = fract(f32(params.frame / 8u) * 0.618034 + f32(i) * 0.754878);
    let cloud = trace_clouds(d, CLOUD_UNLIMITED, vec2<f32>(0.5), jitter, SKY_CAPTURE_ANGLE, false);
    let delta = cloud.color.rgb - cloud.color.a * sky_capture_clear(d);
    let held = sky_capture[i];
    sky_capture[i] = vec4<f32>(mix(held.rgb, delta, select(1.0, SKY_CAPTURE_BLEND, held.w > 0.5)), 1.0);
}

@compute @workgroup_size(32)
fn sky_capture_trace(@builtin(local_invocation_index) lane: u32) {
    let turns = SKY_CAPTURE_DIRECTIONS / SKY_CAPTURE_A_FRAME;
    let turn = params.frame % turns;
    // Each frame's directions lie all over the sky: one at every height, the
    // next one's side of the sky far from it.
    let first = lane * turns;
    let i = first + (turn + 3u * lane) % turns;
    // Above the clouds they lie under the eye: nothing to add to the
    // sky over it.
    if sky_has_clouds(sky_frame.planet)
        && length(sky_frame.eye.xyz) < cloud_decks_span(sky_frame.params).y {
        if sky_capture[i].w == 0.0 {
            for (var k = first; k < first + turns; k++) { sky_capture_march(k); }
        } else {
            sky_capture_march(i);
        }
    } else {
        sky_capture[i] = vec4<f32>(0.0);
    }
    storageBarrier();
    workgroupBarrier();
    if lane != 0u { return; }
    let up = normalize(sky_frame.eye.xyz);
    var sh: array<vec3<f32>, 9>;
    var marched = 0.0;
    for (var k = 0u; k < SKY_CAPTURE_DIRECTIONS; k++) {
        let held = sky_capture[k];
        if held.w == 0.0 { continue; }
        marched += 1.0;
        let basis = sky_cover_basis(sky_capture_direction(k, up));
        for (var n = 0u; n < 9u; n++) { sh[n] += held.rgb * basis[n]; }
    }
    // Each direction marched stands for an equal share of the hemisphere.
    let solid = 2.0 * SKY_PI / max(marched, 1.0);
    for (var n = 0u; n < 9u; n++) {
        sky_capture[SKY_CAPTURE_DIRECTIONS + n] = vec4<f32>(sh[n] * solid, 0.0);
    }
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.quarter) { return; }
    let p = min(id.xy * 2u + params.sub, params.half - 1u);
    let ray = pixel_ray(p);
    let limit = geometry_limit(footprint_depth(p), ray.w);
    var result: CloudTrace;
    result.color = vec4<f32>(0.0);
    result.front = limit;
    if sky_has_clouds(sky_frame.planet) {
        // A different start along the ray each time the pixel is traced.
        let jitter = cloud_jitter(id.xy, params.frame);
        let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(params.half);
        // Radians between traced rays (a quarter-resolution pixel): finer
        // noise would alias between them.
        let pixel_angle = 2.0 / (cameras[0].proj[1][1] * f32(params.quarter.y));
        result = trace_clouds(ray.xyz, limit, uv, jitter, pixel_angle, true);
    }
    textureStore(trace_color_out, id.xy, result.color);
    textureStore(trace_depth_out, id.xy, vec4<f32>(result.front, limit, 0.0, 0.0));
}

fn load_trace(q: vec2<i32>) -> vec4<f32> {
    return textureLoad(trace_color, clamp(q, vec2<i32>(0), vec2<i32>(params.quarter) - 1), 0);
}

fn load_trace_depth(q: vec2<i32>) -> vec4<f32> {
    return textureLoad(trace_depth, clamp(q, vec2<i32>(0), vec2<i32>(params.quarter) - 1), 0);
}

// Smooth compatibility between two geometry limits (km). Treats sky
// (CLOUD_UNLIMITED) distinctly from finite terrain so disocclusions across
// terrain-cloud silhouettes reject stale history instead of punching holes.
fn cloud_limit_match(a: f32, b: f32) -> f32 {
    let a_sky = a >= CLOUD_UNLIMITED * 0.98;
    let b_sky = b >= CLOUD_UNLIMITED * 0.98;
    if a_sky && b_sky { return 1.0; }
    if a_sky != b_sky { return 0.0; }
    let rel = abs(a - b) / max(max(a, b), 0.05);
    return exp(-rel * rel * 200.0);
}

@compute @workgroup_size(8, 8)
fn reconstruct(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.half) { return; }
    let p = id.xy;
    // No clouds: clear targets, with nothing to reproject or clamp (a front
    // only means something where there are clouds).
    if !sky_has_clouds(sky_frame.planet) {
        textureStore(color_out, p, vec4<f32>(0.0));
        textureStore(depth_out, p, vec4<f32>(0.0));
        return;
    }
    let ray = pixel_ray(p);
    let limit = geometry_limit(footprint_depth(p), ray.w);
    // This frame's traces around the pixel: trace texel b is half-
    // resolution pixel 2b + sub.
    let at = (vec2<f32>(p) - vec2<f32>(params.sub)) * 0.5;
    let base = vec2<i32>(floor(at));
    let f = at - floor(at);
    let c00 = load_trace(base);
    let c10 = load_trace(base + vec2<i32>(1, 0));
    let c01 = load_trace(base + vec2<i32>(0, 1));
    let c11 = load_trace(base + vec2<i32>(1, 1));
    let td00 = load_trace_depth(base);
    let td10 = load_trace_depth(base + vec2<i32>(1, 0));
    let td01 = load_trace_depth(base + vec2<i32>(0, 1));
    let td11 = load_trace_depth(base + vec2<i32>(1, 1));
    // Depth-bilateral bilinear interpolation: foreground terrain misses never
    // punch holes into clouds beside them, and background clouds never bleed
    // across foreground ridges.
    let bil = vec4<f32>(
        (1.0 - f.x) * (1.0 - f.y),
        f.x * (1.0 - f.y),
        (1.0 - f.x) * f.y,
        f.x * f.y,
    );
    let dm = vec4<f32>(
        cloud_limit_match(limit, td00.y),
        cloud_limit_match(limit, td10.y),
        cloud_limit_match(limit, td01.y),
        cloud_limit_match(limit, td11.y),
    );
    let cw = bil * dm;
    let cw_sum = cw.x + cw.y + cw.z + cw.w;
    let interp_color = select(
        mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y),
        (c00 * cw.x + c10 * cw.y + c01 * cw.z + c11 * cw.w) / max(cw_sum, 1e-6),
        cw_sum > 1e-4,
    );
    // The clouds' front only means something where there are clouds: a
    // trace without any stores its limit (the sky's is CLOUD_UNLIMITED), so
    // fronts average by opacity among depth-compatible taps.
    let fw = select(bil, cw, cw_sum > 1e-4) * vec4<f32>(c00.a, c10.a, c01.a, c11.a);
    let opacity_sum = fw.x + fw.y + fw.z + fw.w;
    var placed = opacity_sum > 1e-4;
    let fronts = vec4<f32>(td00.x, td10.x, td01.x, td11.x);
    var interp_front = limit;
    if placed {
        interp_front = 0.0;
        for (var k = 0; k < 4; k++) {
            if fw[k] <= 0.0 { continue; }
            let q = clamp(base + vec2<i32>(k & 1, k >> 1), vec2<i32>(0), vec2<i32>(params.quarter) - 1);
            let there = ray_at(vec2<f32>(vec2<u32>(q) * 2u + params.sub) + 0.5);
            interp_front += fw[k] / opacity_sum * front_along(ray.xyz, there.xyz, fronts[k]);
        }
    }
    let traced = all(p % 2u == params.sub);
    var current = interp_color;
    var front = interp_front;
    if traced {
        current = c00;
        placed = c00.a > 1e-4;
        front = select(limit, td00.x, placed);
    }
    // Depth-aware variance-clipped neighbourhood bounds around the pixel:
    // prevents empty foreground-terrain traces from pulling cloud bounds to
    // zero while tightening jitter outliers inside uniform clouds.
    let centre = vec2<i32>(round(at));
    var low = vec4<f32>(1e9);
    var high = vec4<f32>(-1e9);
    var mean = vec4<f32>(0.0);
    var m2 = vec4<f32>(0.0);
    var w_sum = 0.0;
    var has_compat = false;
    var nearest = CLOUD_UNLIMITED;
    var all_low = vec4<f32>(1e9);
    var all_high = vec4<f32>(-1e9);
    var all_mean = vec4<f32>(0.0);
    var all_m2 = vec4<f32>(0.0);
    for (var k = 0; k < 9; k++) {
        let q = centre + vec2<i32>(k % 3 - 1, k / 3 - 1);
        let s = load_trace(q);
        let d = load_trace_depth(q);
        let d_lim = d.y;
        all_low = min(all_low, s);
        all_high = max(all_high, s);
        all_mean += s;
        all_m2 += s * s;
        let w = cloud_limit_match(limit, d_lim);
        if w > 0.25 {
            has_compat = true;
            if s.a > 1e-4 { nearest = min(nearest, d.x); }
            low = min(low, s);
            high = max(high, s);
            mean += s * w;
            m2 += s * s * w;
            w_sum += w;
        }
    }
    var box_min: vec4<f32>;
    var box_max: vec4<f32>;
    if has_compat {
        let inv_w = 1.0 / w_sum;
        let mu = mean * inv_w;
        let sigma = sqrt(max(m2 * inv_w - mu * mu, vec4<f32>(0.0)));
        box_min = max(low, mu - sigma * CLOUD_CLAMP_SIGMA) - vec4<f32>(1e-3);
        box_max = min(high, mu + sigma * CLOUD_CLAMP_SIGMA) + vec4<f32>(1e-3);
    } else {
        let mu = all_mean * (1.0 / 9.0);
        let sigma = sqrt(max(all_m2 * (1.0 / 9.0) - mu * mu, vec4<f32>(0.0)));
        box_min = max(all_low, mu - sigma * CLOUD_CLAMP_SIGMA) - vec4<f32>(1e-3);
        box_max = min(all_high, mu + sigma * CLOUD_CLAMP_SIGMA) + vec4<f32>(1e-3);
    }
    // Where the clouds were last frame: their front along this pixel's ray.
    // Beside a cloud it is that cloud's. What is behind it moves differently
    // when the eye does, and the last frame's edge would be found again there,
    // from every second pixel.
    let camera = cameras[0];
    let seen_at = min(select(nearest, front, placed), min(limit, 1.0e4));
    let world = camera.position_near.xyz + ray.xyz * (seen_at * 1000.0);
    let clip = camera.prev_view_proj * vec4<f32>(world, 1.0);
    let prev_uv = helio_ndc_to_uv(clip.xy / clip.w - params.previous_jitter);
    let valid = params.history != 0u && clip.w > 0.0 && all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0));
    var color = current;
    var out_front = front;
    if valid {
        // Validate history against this frame's geometry limit across the
        // 2x2 unfilterable history_depth footprint so depth disocclusions
        // reject stale cloud/empty texels and front blends without 1-texel snapping.
        let history_size = vec2<i32>(textureDimensions(history_depth));
        let h_at = prev_uv * vec2<f32>(history_size) - 0.5;
        let h_base = vec2<i32>(floor(h_at));
        let h_f = h_at - floor(h_at);
        // The history's distances are from where the eye was: this much is
        // between them and the same places' from here. Flying down at the
        // clouds without it, they would stand behind the ground.
        let was = clip.w * length(sky_view_ray(camera.view, camera.proj, helio_uv_to_ndc(prev_uv))) * 0.001;
        let moved = seen_at - was;
        var compat_sum = 0.0;
        var h_front_sum = 0.0;
        var h_front_w = 0.0;
        for (var k = 0; k < 4; k++) {
            let o = vec2<i32>(k & 1, k >> 1);
            let hq = clamp(h_base + o, vec2<i32>(0), history_size - 1);
            let held = textureLoad(history_depth, hq, 0).xy;
            let hd = select(held + moved, held, held >= vec2<f32>(CLOUD_UNLIMITED * 0.98));
            let bw = select(1.0 - h_f.x, h_f.x, o.x == 1) * select(1.0 - h_f.y, h_f.y, o.y == 1);
            let compat = cloud_limit_match(limit, hd.y);
            compat_sum += bw * compat;
            // What holds no clouds has no front.
            let placed_w = bw * compat * textureLoad(history_color, hq, 0).a;
            if placed_w > 1e-6 && hd.x < CLOUD_UNLIMITED * 0.98 {
                let there = ray_at(vec2<f32>(p) + 0.5 + (vec2<f32>(hq) + 0.5 - prev_uv * vec2<f32>(history_size)));
                h_front_sum += placed_w * front_along(ray.xyz, there.xyz, hd.x);
                h_front_w += placed_w;
            }
        }
        if compat_sum >= 0.1 {
            // A pixel that reprojects onto itself (give or take half a pixel)
            // sees what it saw: the box holds only
            // this frame's rays round it, and clipping the average of many
            // frames to them makes a still sky flicker. The clip comes in as
            // the pixel moves, whole at one and a half pixels.
            let kept = textureSampleLevel(history_color, lut_sampler, prev_uv, 0.0);
            let motion = length(prev_uv * vec2<f32>(history_size) - (vec2<f32>(p) + 0.5));
            let history = mix(kept, clamp(kept, box_min, box_max), saturate(motion - 0.5));
            let history_front = select(front, h_front_sum / max(h_front_w, 1e-6), h_front_w > 1e-6);
            let keep = select(CLOUD_HISTORY_NONTRACED_WEIGHT, CLOUD_HISTORY_WEIGHT, traced) * compat_sum;
            color = mix(current, history, keep);
            // Fronts blend with the same temporal weights as colour. The limit
            // that stands for no front is none: a trace too thin to place would
            // carry the clouds' edge towards it, behind what they hide.
            let mine = select(0.0, (1.0 - keep) * current.a, placed);
            let theirs = keep * history.a;
            if mine + theirs > 1e-4 {
                out_front = (mine * front + theirs * history_front) / (mine + theirs);
            }
        }
    }
    if color.a <= 1e-4 {
        out_front = limit;
    } else {
        out_front = min(out_front, limit);
    }
    textureStore(color_out, p, color);
    textureStore(depth_out, p, vec4<f32>(out_front, limit, 0.0, 0.0));
}

// The sun's visibility at each full-resolution pixel (see the header).
@compute @workgroup_size(8, 8)
fn sun_visibility(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.full) { return; }
    let pixel = vec2<i32>(id.xy);
    var arrives = vec3<f32>(1.0);
    let sun_row_id = sky_frame.directional_light_count.y;
    let listed = f32(sun_row_id != 0u);
    let lights_len = arrayLength(&directional_visibility_lights);
    let vis_count = select(
        0u,
        min(
            directional_visibility_lights[0],
            min(textureNumLayers(directional_visibility), lights_len - 4u),
        ),
        lights_len > 4u,
    );
    if sun_row_id != 0u {
        let target_row = sun_row_id - 1u;
        for (var layer = 0u; layer < vis_count; layer++) {
            let light_id = directional_visibility_lights[4u + layer];
            if light_id != 0u && (light_id & 0x0fffffffu) == target_row {
                let layer_size = vec2<i32>(textureDimensions(directional_visibility));
                let sample = textureLoad(
                    directional_visibility,
                    min(pixel, layer_size - 1),
                    i32(layer),
                    0,
                );
                if sample.a > 0.5 {
                    arrives = sample.rgb;
                }
                break;
            }
        }
    }
    let depth = textureLoad(depth_texture, pixel, 0);
    if helio_is_sky(depth) {
        textureStore(sun_visibility_out, pixel, vec4<f32>(arrives, listed));
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(params.full);
    let ray = sky_view_ray(cameras[0].view, cameras[0].proj, helio_uv_to_ndc(uv));
    let p = ray * helio_view_depth(cameras[0].proj, depth);
    textureStore(sun_visibility_out, pixel, vec4<f32>(arrives * sun_transmittance_at(p), listed));
}
