//!use helio_prelude
//!use frame_sky
//!use frame_hash
//!use sky_layers
// Atmosphere composite over the lit scene (`pre_aa`), blended as
// dst * alpha + src: sky pixels (no geometry) are replaced by the sky and the
// sun's disk (alpha 0); geometry keeps its light attenuated by the air in
// front of it plus the light the air scatters towards the eye (aerial
// perspective, alpha = transmittance). Without an atmosphere it writes
// (0, 1): the scene is unchanged.
//
// The clouds (`cloud_trace.wgsl`, half resolution) lie in front of
// whatever is behind them: the sky, or geometry farther than their front.
// With the air in front of them already applied, the pixel becomes
// behind * (1 - opacity) + clouds.
//
// Inside the atmosphere the sky comes from the sky-view LUT and the air in
// front of geometry from the aerial-perspective volume. From space both
// would spend their resolution on empty space around a thin shell (and the
// volume would not reach the planet), so each pixel marches its own ray
// through the shell instead.
//
// The other atmospheres in sight (`SkyAir`s 1 on, `vs_shell`) are drawn over
// that, farthest first, each only over the pixels it covers and always by a
// march, in front of or behind the frame's own air as the ray meets them.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> frame: SkyFrame;
@group(0) @binding(2) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(3) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(4) var aerial_lut: texture_3d<f32>;
@group(0) @binding(5) var depth_texture: texture_depth_2d;
@group(0) @binding(6) var lut_sampler: sampler;
@group(0) @binding(7) var multi_scattering_lut: texture_2d<f32>;
@group(0) @binding(8) var cloud_color: texture_2d<f32>;
@group(0) @binding(9) var cloud_depth: texture_2d<f32>;
@group(0) @binding(10) var moon_albedo: texture_2d<f32>;
// The sky texture layer: an equirectangular panorama (linear light, mipped)
// and its sampler (repeats around the horizon, clamps at the poles).
@group(0) @binding(11) var sky_texture: texture_2d<f32>;
@group(0) @binding(12) var sky_sampler: sampler;
// The sky's own layers (`helio_pass_sky::SKY_LAYERS`).
@group(0) @binding(13) var<storage, read> layers: SkyLayersFrame;
// The air's transmittance per channel (`SKY_AERIAL_TRANSMITTANCE`), for the
// colour path (`fs_attenuate`).
@group(0) @binding(14) var aerial_transmittance_lut: texture_3d<f32>;
// The frame's atmospheres: its sky, then the others in sight.
@group(0) @binding(15) var<storage, read> airs: array<SkyAir, SKY_AIRS>;
// Lightning (`helio_pass_sky::flashes::FlashRow`): where it is in the clouds
// from the planet's centre (km) and its light, then where it meets the ground
// (km; 0: nowhere) and its seed's bits.
@group(0) @binding(16) var<storage, read> flashes: array<vec4<f32>>;
// The transmittance and multiple scattering of the one a shell draw draws.
@group(1) @binding(0) var shell_transmittance_lut: texture_2d<f32>;
@group(1) @binding(1) var shell_multi_scattering_lut: texture_2d<f32>;

// A cloud footprint reaching the sky (`cloud_trace.wgsl`), km.
const CLOUD_UNLIMITED: f32 = 1e8;

const SPACE_STEPS: f32 = 32.0;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) v: u32) -> VertexOut {
    let p = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u));
    var out: VertexOut;
    out.position = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(p.x, 1.0 - p.y);
    return out;
}

fn transmittance(r: f32, mu: f32) -> vec3<f32> {
    return textureSampleLevel(transmittance_lut, lut_sampler, transmittance_uv(frame.params, r, mu), 0.0).rgb;
}

// A ray that meets no geometry.
const NO_GEOMETRY: f32 = 3.0e38;

// The air of `medium` along `d` from the camera at `eye` (relative to its
// planet's centre), marched per pixel: up to geometry `limit` km away, or
// (sky pixels, `limit` infinite) to the analytic ground, whose sunlit albedo
// it then includes and which nothing shows through.
fn march_air(medium: SkyMedium, aerial_extra: f32, sun_lut: texture_2d<f32>, multi_lut: texture_2d<f32>,
    eye: vec3<f32>, d: vec3<f32>, limit: f32) -> Scattering {
    var p = medium;
    // In front of geometry this is aerial perspective; the sky is not.
    if limit < NO_GEOMETRY {
        p = sky_aerial_air(p, aerial_extra);
    }
    let segment = sky_segment(p, eye, d, limit >= NO_GEOMETRY);
    let end = min(segment.y, limit);
    // Aerial perspective in front of geometry begins at its start distance.
    var near = segment.x;
    if limit < NO_GEOMETRY { near = max(near, layers.params.aerial_start_km); }
    var out: Scattering;
    out.radiance = vec3<f32>(0.0);
    out.transmittance = vec3<f32>(1.0);
    if end <= near { return out; }
    for (var i = 0u; i < frame.directional_light_count.x; i++) {
        let base = i * 3u;
        let light_dir = frame.directional_lights[base].xyz;
        let energy = frame.directional_lights[base + 1u].rgb;
        let s = sky_integrate(p, light_dir, sun_lut, multi_lut, lut_sampler,
            eye, d, near, end, SPACE_STEPS, false);
        out.radiance += s.radiance * energy;
        if i == 0u { out.transmittance = s.transmittance; }
        if segment.z > 0.5 {
            let n = normalize(eye + d * segment.y);
            let mu_s = dot(n, light_dir);
            out.radiance += s.transmittance * energy * p.ground_albedo
                * sky_ground_light(p, sun_lut, multi_lut, lut_sampler, mu_s);
        }
    }
    if segment.z > 0.5 { out.transmittance = vec3<f32>(0.0); }
    return out;
}

fn in_space() -> bool {
    return length(frame.eye.xyz) > frame.params.top_radius;
}

// The frame's own air along `d` up to geometry `limit` km away at screen
// `uv`, or the sky (NO_GEOMETRY), whose ground nothing shows through.
fn own_air(uv: vec2<f32>, d: vec3<f32>, limit: f32) -> Scattering {
    let eye = frame.eye.xyz;
    if in_space() {
        return march_air(frame.params, layers.params.aerial_extra_density, transmittance_lut,
            multi_scattering_lut, eye, d, limit);
    }
    var out: Scattering;
    if limit < NO_GEOMETRY {
        // Slices hold values at their centres; the first fades in from where
        // the air begins to count (`aerial_near_fade`).
        let aerial = aerial_perspective_at(aerial_lut, lut_sampler, uv, limit, sky_aerial_reach(frame));
        out.radiance = aerial.rgb;
        out.transmittance = vec3<f32>(aerial.a);
        return out;
    }
    let r = length(sky_eye(frame.params, eye));
    let angles = sky_view_direction_angles(frame, d);
    out.radiance = textureSampleLevel(sky_view_lut, lut_sampler,
        sky_view_uv(frame.params, r, angles.x, angles.y), 0.0).rgb;
    out.transmittance = vec3<f32>(0.0);
    if !sky_meets_ground(frame.params.bottom_radius, eye, d) {
        out.transmittance = transmittance(r, dot(normalize(eye), d));
    }
    return out;
}

// Where the clouds' picture holds what a pixel at `raster_uv` looks at: it lies
// on the unjittered screen, the pixel's ray on the jittered one.
fn clouds_uv(raster_uv: vec2<f32>) -> vec2<f32> {
    return raster_uv - cameras[0].jitter_frame.xy * vec2<f32>(0.5, -0.5);
}

// The clouds in front of a pixel at `raster_uv`, towards `d`, whose geometry is
// `distance` km away (CLOUD_UNLIMITED: sky): rgb their light, a their opacity. Of the four
// half-resolution texels around it, those whose footprint reached at least
// as far count (the others stopped at nearer geometry and saw less sky);
// a texel's clouds count only where their front is nearer than the
// geometry.
fn clouds_in_front(raster_uv: vec2<f32>, d: vec3<f32>, distance: f32) -> vec4<f32> {
    if !sky_has_clouds(frame.planet) || layers.night.y <= 0.0 { return vec4<f32>(0.0); }
    let uv = clouds_uv(raster_uv);
    let size = vec2<i32>(textureDimensions(cloud_color));
    let at = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(at));
    let f = at - floor(at);
    // Geometry within this of the clouds' front is partly in front of them:
    // a sliver of the layer's thickness, so terrain under a cloud seen from
    // orbit (2 km below it, 400 km away) stays behind it.
    let thickness = max(layers.params.cloud_top - layers.params.cloud_bottom, 0.001);
    // How much farther the planet's ground gets from the pixel to the far
    // side of a texel around it. Seen from high up it is more than clouds
    // are above the ground: a texel's clouds are that much in front of its
    // own ground, not of a nearer pixel's.
    let sink = max(abs(dot(d, normalize(frame.eye.xyz + d * min(distance, CLOUD_UNLIMITED)))), 0.02);
    let recedes = 1.5 * distance * 2.0 / (cameras[0].proj[1][1] * f32(size.y)) / sink;
    let target_dist = min(distance, CLOUD_UNLIMITED);
    let target_sky = target_dist >= CLOUD_UNLIMITED * 0.98;
    var matched = vec4<f32>(0.0);
    var matched_weight = 0.0;
    var unmatched = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(base + o, vec2<i32>(0), size - 1);
        let weight = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let depth = textureLoad(cloud_depth, q, 0);
        var clouds = textureLoad(cloud_color, q, 0);
        if distance < CLOUD_UNLIMITED * 0.98 {
            let band = clamp(depth.x * 0.015, 0.02, 0.30 * thickness);
            let ground = distance + clamp(depth.y - distance, 0.0, recedes);
            clouds *= smoothstep(0.0, 1.0, (ground - depth.x) / band);
        }
        unmatched += clouds * weight;
        let tap_sky = depth.y >= CLOUD_UNLIMITED * 0.98;
        let match_w = select(
            smoothstep(0.90, 0.99, depth.y / max(target_dist, 0.001)),
            1.0,
            target_sky && tap_sky,
        );
        if match_w > 0.0 {
            matched += clouds * (weight * match_w);
            matched_weight += weight * match_w;
        }
    }
    if matched_weight > 1e-3 { return matched / matched_weight * layers.night.y; }
    return unmatched * layers.night.y;
}

fn directional_disk_radiance(d: vec3<f32>, through: vec3<f32>) -> vec3<f32> {
    var radiance = vec3<f32>(0.0);
    let radius = max(frame.params.sun_angular_radius, 1e-5);
    let solid_angle = max(2.0 * SKY_PI * (1.0 - cos(radius)), 1e-8);
    for (var i = 0u; i < frame.directional_light_count.x; i++) {
        let base = i * 3u;
        let emitter = frame.directional_lights[base + 2u];
        if sky_is_celestial(emitter) {
            continue;
        }
        let light_dir = frame.directional_lights[base].xyz;
        if dot(d, light_dir) <= cos(radius) { continue; }
        let energy = frame.directional_lights[base + 1u].rgb;
        let edge = clamp((dot(d, light_dir) - cos(radius)) / max(1.0 - cos(radius), 1e-7), 0.0, 1.0);
        radiance += energy / solid_angle * (0.4 + 0.6 * sqrt(edge)) * through;
    }
    return radiance;
}

fn hash2(p: vec2<f32>, seed: u32) -> vec3<f32> {
    let h = vec3<f32>(
        dot(p, vec2<f32>(127.1, 311.7)) + f32(seed) * 0.013,
        dot(p, vec2<f32>(269.5, 183.3)) + f32(seed) * 0.017,
        dot(p, vec2<f32>(419.2, 371.9)) + f32(seed) * 0.019);
    return fract(sin(h) * 43758.5453);
}

// The night sky's stars, by a star's hash `h` (0..1): palette (`h` 0 hot
// blue-white to 1 cool orange), true angular radius, and peak brightness
// relative to `star_brightness`. Stars, constellation stars and star-style
// shooting stars' heads all use these, so they are one population.
fn star_color(h: f32) -> vec3<f32> {
    return mix(vec3<f32>(0.62, 0.76, 1.0), vec3<f32>(1.0, 0.82, 0.62), h);
}

fn star_radius(h: f32) -> f32 {
    return mix(0.00016, 0.00072, pow(h, 3.0));
}

fn star_peak(h: f32) -> f32 {
    return mix(0.35, 1.0, h);
}

// The light of a point source `angular` radians from its centre: 1 there for
// a source drawn at its true size. A source is never drawn thinner than about
// a pixel (`pixel_angle`), its light spread to match over `dims` dimensions
// (2 for a star or a shooting star's head, 1 across its train), or sampling a
// sub-pixel source would make it blink between pixels as the camera moves.
fn point_light(angular: f32, true_radius: f32, pixel_angle: f32, dims: f32) -> f32 {
    let radius = max(true_radius, pixel_angle * 0.9);
    if angular >= radius { return 0.0; }
    let core = 1.0 - smoothstep(radius * 0.12, radius, angular);
    let halo = exp(-angular * angular / max(radius * radius * 4.0, 1e-9)) * 0.22;
    return (core + halo) * pow(true_radius / radius, dims);
}

// The light across a hairline `angular` radians from its centre: a tent at
// most a pixel wide (`pixel_angle`) with no halo, 1 at the centre for a line
// drawn at its true half-width. A thinner line keeps its light per unit length
// (the tent's area): it dims rather than thickens.
fn hairline(angular: f32, true_half_width: f32, pixel_angle: f32) -> f32 {
    let half = max(true_half_width, pixel_angle * 0.5);
    return max(1.0 - angular / half, 0.0) * (true_half_width / half);
}

// Shooting stars. Each is a head crossing a short great-circle path, drawn one
// of two ways (`shooting_star_style`) over the same schedule and paths.
//
// The meteor (0): a point far brighter than the stars, leaving a train that
// fades behind it. It uses the stars' point profile and palette.
//
// The star (1): one of the night's stars, drawn exactly as the others. On top,
// each optional (0 turns it off): a flare at the burn peak
// (`shooting_star_flare`), a train behind it (`shooting_star_trail`, reaching
// `shooting_star_length`) and the train's afterglow once the head is gone
// (`shooting_star_afterglow`), tinted toward white by `shooting_star_heat`.
//
// Sporadic meteors last a fraction of a second and cross 5 to 25 degrees of
// sky. Durations are in seconds at `shooting_star_speed` 1; paths in radians.
const METEOR_DURATION = vec2<f32>(0.35, 1.1);
const METEOR_PATH = vec2<f32>(0.09, 0.44);
// True angular radii of the head and of the train across.
const METEOR_HEAD_RADIUS: f32 = 0.0006;
const METEOR_TRAIN_RADIUS: f32 = 0.00025;
// The train has e^-METEOR_TRAIN_FADE of the head's light `shooting_star_length`
// behind it, and outlives the head by METEOR_TRAIN_LIFE of its decay times.
const METEOR_TRAIN_FADE: f32 = 2.5;
const METEOR_TRAIN_LIFE: f32 = 3.0;
// Peak brightness over `star_brightness`: most meteors are as bright as a
// bright star, a few (a power law, as real meteor magnitudes) far brighter.
const METEOR_BRIGHTNESS = vec2<f32>(2.0, 12.0);
const SHOOTING_STAR_STYLE_STAR: u32 = 1u;
// How many of its decay times the star style's afterglow is drawn for.
const METEOR_AFTERGLOW_LIFE: f32 = 4.0;
// Candidate meteors per time slot; the most slots one meteor's life spans.
const METEOR_CANDIDATES: u32 = 4u;
const METEOR_SLOTS: f32 = 4.0;
// Slot ids wrap so the hash's inputs stay small enough to stay random.
const METEOR_SLOT_WRAP: f32 = 1024.0;

// A meteor's brightness over its life (`t` 0..1): it brightens as it falls
// into denser air, peaks late, then burns out quickly.
fn meteor_light_curve(t: f32) -> f32 {
    return smoothstep(0.0, 0.7, t) * (1.0 - smoothstep(0.7, 1.0, t));
}

// The star style's light along `d` from one shooting star: its head started
// at `start` heading along `m`, `age` of its `duration` seconds ago, crossing
// `rate` radians a second. `look` picks the star it is.
fn shooting_star_light(d: vec3<f32>, pixel_angle: f32, start: vec3<f32>, m: vec3<f32>,
    age: f32, duration: f32, rate: f32, look: vec3<f32>) -> vec3<f32> {
    let p = layers.params;
    let train = max(p.shooting_star_length, 0.005);
    let afterglow = max(p.shooting_star_afterglow, 0.0) / max(p.shooting_star_speed, 0.05);
    let true_radius = star_radius(look.y);
    let color = star_color(look.z);
    let hot = mix(color, vec3<f32>(1.0), clamp(p.shooting_star_heat, 0.0, 1.0));
    let t = age / duration;
    let head_at = rate * min(age, duration);
    var light = vec3<f32>(0.0);
    if t < 1.0 {
        // The star, fading in and out at its path's ends, plus the flare.
        let ends = smoothstep(0.0, 0.1, t) * (1.0 - smoothstep(0.9, 1.0, t));
        let head = start * cos(head_at) + m * sin(head_at);
        light += (color + hot * p.shooting_star_flare * meteor_light_curve(t))
            * point_light(length(d - head), true_radius, pixel_angle, 2.0) * ends;
    }
    if p.shooting_star_trail > 0.0 {
        // The nearest point to `d` of the path burned so far glows with the
        // light the head had there, fading behind the head.
        let burned = clamp(atan2(dot(d, m), dot(d, start)), 0.0, head_at);
        let nearest = start * cos(burned) + m * sin(burned);
        let passed = burned / rate / duration;
        var glow = p.shooting_star_trail
            * (1.0 + p.shooting_star_flare * meteor_light_curve(passed))
            * exp(-METEOR_TRAIN_FADE * (head_at - burned) / train)
            * smoothstep(0.0, 0.1, passed);
        if afterglow > 0.0 {
            glow *= exp(-max(age - duration, 0.0) / afterglow);
        } else {
            glow *= 1.0 - smoothstep(0.9, 1.0, t);
        }
        light += hot * glow * point_light(length(d - nearest), true_radius, pixel_angle, 1.0);
    }
    return light * p.star_brightness * star_peak(look.y);
}

// The shooting stars along `d`. Arrivals are a Poisson process at
// `shooting_star_rate` a minute: time is cut into slots no shorter than a
// quarter of the longest meteor, and each slot holds METEOR_CANDIDATES
// meteors that each exist with the chance that gives the rate. So several
// can share the sky, at irregular times, and each pixel tests a bounded few.
fn meteor_radiance(d: vec3<f32>, pixel_angle: f32) -> vec3<f32> {
    let p = layers.params;
    let speed = max(p.shooting_star_speed, 0.05);
    let train = max(p.shooting_star_length, 0.005);
    let as_star = p.shooting_star_style == SHOOTING_STAR_STYLE_STAR;
    let afterglow = max(p.shooting_star_afterglow, 0.0) / speed;
    // The longest a shooting star and its train stay visible, s.
    var longest = METEOR_DURATION.y / speed
        * (1.0 + METEOR_TRAIN_LIFE * train / (METEOR_TRAIN_FADE * METEOR_PATH.x));
    if as_star {
        longest = METEOR_DURATION.y / speed + METEOR_AFTERGLOW_LIFE * afterglow;
    }
    let slot_length = max(longest / METEOR_SLOTS, min(longest, 60.0 / max(p.shooting_star_rate, 1e-3)));
    let chance = p.shooting_star_rate * slot_length / (60.0 * f32(METEOR_CANDIDATES));
    let back = min(ceil(longest / slot_length), METEOR_SLOTS);
    let now = layers.cloud_meso_offset.w;
    let current = floor(now / slot_length);
    var result = vec3<f32>(0.0);
    for (var b = 0.0; b <= back; b += 1.0) {
        let slot = current - b;
        let key = slot - floor(slot / METEOR_SLOT_WRAP) * METEOR_SLOT_WRAP;
        for (var k = 0u; k < METEOR_CANDIDATES; k++) {
            let seed = p.star_seed + 991u + k * 7919u;
            let when = hash2(vec2<f32>(key, 17.3), seed);
            if when.x >= chance { continue; }
            let age = now - (slot + when.y) * slot_length;
            let duration = mix(METEOR_DURATION.x, METEOR_DURATION.y, when.z) / speed;
            let shape = hash2(vec2<f32>(key, 53.9), seed);
            // Angular speed, rad/s, and the train's decay rate, 1/s.
            let rate = mix(METEOR_PATH.x, METEOR_PATH.y, shape.x) / duration;
            let fade = METEOR_TRAIN_FADE * rate / train;
            let life = select(duration + METEOR_TRAIN_LIFE / fade,
                duration + METEOR_AFTERGLOW_LIFE * afterglow, as_star);
            if age < 0.0 || age > life { continue; }
            // It starts anywhere from 8 to 80 degrees up, uniform over the sky.
            let y = mix(0.14, 0.98, shape.y);
            let azimuth = shape.z * 6.2831853;
            let start = vec3<f32>(sqrt(1.0 - y * y) * sin(azimuth), y, sqrt(1.0 - y * y) * cos(azimuth));
            if dot(d, start) < cos(rate * duration + 0.01) { continue; }
            // It heads any way along the sky, mostly down: meteors radiate
            // from radiants above the horizon.
            let look = hash2(vec2<f32>(key, 91.1), seed);
            let east = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), start));
            let north = cross(start, east);
            let heading = look.x * 6.2831853;
            let m = normalize(east * cos(heading) + north * (sin(heading) - 0.6));
            if as_star {
                result += shooting_star_light(d, pixel_angle, start, m, age, duration, rate, look);
                continue;
            }
            // The nearest point to `d` of the path burned so far.
            let head_at = rate * min(age, duration);
            let burned = clamp(atan2(dot(d, m), dot(d, start)), 0.0, head_at);
            let nearest = start * cos(burned) + m * sin(burned);
            // The train there glows as the head did when it passed, fading
            // since; it fades in from the start with the light curve.
            let passed = burned / rate;
            var light = 0.5 * meteor_light_curve(passed / duration) * exp(-(age - passed) * fade)
                * point_light(length(d - nearest), METEOR_TRAIN_RADIUS, pixel_angle, 1.0);
            if age < duration {
                let head = start * cos(head_at) + m * sin(head_at);
                light += meteor_light_curve(age / duration)
                    * point_light(length(d - head), METEOR_HEAD_RADIUS, pixel_angle, 2.0);
            }
            let peak = mix(METEOR_BRIGHTNESS.x, METEOR_BRIGHTNESS.y, pow(look.y, 4.0));
            result += mix(star_color(look.z), vec3<f32>(1.0), 0.5) * light * peak * p.star_brightness;
        }
    }
    return result;
}

// The procedural star field's grid: cells in (longitude, latitude), each
// holding at most one star, about `star_count` over the sky. xy: cells per
// unit of longitude and latitude (0..1 each), z: the chance a cell has one.
fn star_grid() -> vec3<f32> {
    let count = clamp(layers.params.star_count, 0.0, 20000.0);
    let gx = max(sqrt(max(count, 1.0) * 12.56637), 1.0);
    let gy = gx * 0.5;
    return vec3<f32>(gx, gy, clamp(count / max(gx * gy, 1.0), 0.0, 1.0));
}

// The star in cell `id` of `grid` (`night_radiance` draws the same one): xyz
// its direction, w its hash's `y` (its size and brightness, `star_radius`,
// `star_peak`); w < 0 when the cell has none. The last column of the grid is
// cut short by the seam at longitude +-180 degrees: a star past the seam
// belongs to no cell.
fn star_in_cell(id: vec2<f32>, grid: vec3<f32>) -> vec4<f32> {
    let h = hash2(id, layers.params.star_seed);
    let at = (id + h.xy) / grid.xy;
    if h.z > grid.z || at.x >= 1.0 || at.y < 0.0 || at.y >= 1.0 { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
    let lon = (at.x - 0.5) * 6.2831853;
    let lat = (at.y - 0.5) * 3.14159265;
    return vec4<f32>(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon), h.y);
}

// Constellation lines: every pair of stars is joined, the line's light the
// product of the pair's brightnesses (raised to `constellation_selectivity`)
// times a Gaussian of their separation (`constellation_reach`, in star
// spacings, sqrt(4 pi / star_count)). A pair is drawn until its line would be
// too faint to see (CONSTELLATION_MIN_WEIGHT), so the web is complete: close
// bright pairs show, far or faint ones fade out, none is chosen at random.
// The lines are faint light (`constellation_brightness`) drawn as hairlines
// (`hairline`), shaded from one star's colour to the other's, stopping short
// of both stars.
//
// Each pixel gathers the stars within the longest visible line of it (every
// line through it has both ends there) and tests each pair. The window is
// bounded (CONSTELLATION_MAX_CELLS cells across, at most
// CONSTELLATION_MAX_STARS stars), so the cost per sky pixel is too; a reach
// past it is clipped to it.
// The lines' true half-width, radians.
const CONSTELLATION_LINE_HALF_WIDTH: f32 = 0.00004;
const CONSTELLATION_MIN_WEIGHT: f32 = 0.004;
const CONSTELLATION_MAX_CELLS: i32 = 5;
const CONSTELLATION_MAX_STARS: u32 = 28u;

fn constellation_radiance(d: vec3<f32>, pixel_angle: f32) -> vec3<f32> {
    let p = layers.params;
    let grid = star_grid();
    let lon = atan2(d.x, d.z) / 6.2831853 + 0.5;
    let lat = asin(clamp(d.y, -1.0, 1.0)) / 3.14159265 + 0.5;
    let base = floor(vec2<f32>(lon, lat) * grid.xy);
    let selectivity = max(p.constellation_selectivity, 0.0);
    // The Gaussian's width, and the longest line still visible.
    let sigma = max(p.constellation_reach, 0.05) * sqrt(12.56637 / max(p.star_count, 1.0));
    let longest = sigma * sqrt(-2.0 * log(CONSTELLATION_MIN_WEIGHT));
    // That length in cells: a cell is pi / gy high and narrows in longitude
    // toward the poles. The window wraps around the seam and never takes a
    // column twice.
    let cell_angle = 3.14159265 / grid.y;
    let columns = ceil(grid.x);
    let rows = min(i32(ceil(longest / cell_angle)), CONSTELLATION_MAX_CELLS);
    let squeeze = max(cos((lat - 0.5) * 3.14159265), 0.25);
    let cols = min(min(i32(ceil(longest / (cell_angle * squeeze))), CONSTELLATION_MAX_CELLS * 2),
        (i32(columns) - 1) / 2);
    // A star too faint to make a visible line even with the brightest
    // partner is left out.
    let faintest = pow(CONSTELLATION_MIN_WEIGHT, 1.0 / max(selectivity, 1e-3));
    var stars: array<vec4<f32>, CONSTELLATION_MAX_STARS>;
    var hues: array<f32, CONSTELLATION_MAX_STARS>;
    var count = 0u;
    for (var y = -rows; y <= rows; y++) {
        for (var x = -cols; x <= cols; x++) {
            if count >= CONSTELLATION_MAX_STARS { break; }
            var id = base + vec2<f32>(f32(x), f32(y));
            id.x -= floor(id.x / columns) * columns;
            let star = star_in_cell(id, grid);
            if star.w < 0.0 || star.w < faintest || length(star.xyz - d) > longest { continue; }
            stars[count] = star;
            hues[count] = hash2(id, p.star_seed).z;
            count++;
        }
    }
    let gap = pixel_angle * 3.5;
    var light = vec3<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        let a = stars[i];
        for (var j = i + 1u; j < count; j++) {
            let b = stars[j];
            let separation = length(a.xyz - b.xyz);
            let weight = pow(max(a.w * b.w, 1e-6), selectivity)
                * exp(-0.5 * (separation / sigma) * (separation / sigma));
            if weight < CONSTELLATION_MIN_WEIGHT { continue; }
            // Only pixels between the two stars: nearer the midpoint than
            // half the line (cheap), then on the arc's side of each end.
            if length(d - (a.xyz + b.xyz) * 0.5) > separation * 0.5 + pixel_angle { continue; }
            let normal = cross(a.xyz, b.xyz);
            if length(normal) < 1e-7 { continue; }
            let n = normalize(normal);
            if dot(cross(a.xyz, d), n) < 0.0 || dot(cross(d, b.xyz), n) < 0.0 { continue; }
            let across = hairline(abs(dot(d, n)), CONSTELLATION_LINE_HALF_WIDTH, pixel_angle);
            if across <= 0.0 { continue; }
            let to_a = length(d - a.xyz);
            let to_b = length(d - b.xyz);
            let ends = smoothstep(gap, gap * 2.0, min(to_a, to_b));
            let color = mix(star_color(hues[i]), star_color(hues[j]), to_a / max(to_a + to_b, 1e-6));
            light += color * weight * across * ends;
        }
    }
    return light * p.constellation_brightness * p.star_brightness;
}

// The stars and shooting stars along `d`, a direction in the night sky's own frame
// (`SkyLayersFrame::night_from_world`). `pixel_angle`: the angle one pixel
// spans.
fn night_radiance(d: vec3<f32>, pixel_angle: f32) -> vec3<f32> {
    let p = layers.params;
    // No world-up cut: the caller hides the stars behind the planet.
    if p.night_sky_enabled == 0u {
        return vec3<f32>(0.0);
    }
    let grid = star_grid();
    let lon = atan2(d.x, d.z) / (2.0 * SKY_PI) + 0.5;
    let lat = asin(clamp(d.y, -1.0, 1.0)) / SKY_PI + 0.5;
    let cell = grid.xy;
    let q = vec2<f32>(lon, lat) * cell;
    let base = floor(q);
    let cell_uv = fract(q);
    var result = vec3<f32>(0.0);
    let occupancy = grid.z;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let id = base + vec2<f32>(f32(x), f32(y));
            let h = hash2(id, p.star_seed);
            if h.z > occupancy { continue; }
            let jitter = h.xy;
            let delta = (vec2<f32>(f32(x), f32(y)) + jitter - cell_uv) / cell;
            let angular = length(vec2<f32>(delta.x * 6.2831853 * cos((lat - 0.5) * 3.14159265), delta.y * 3.14159265));
            let light = point_light(angular, star_radius(h.y), pixel_angle, 2.0);
            if light <= 0.0 { continue; }
            let twinkle = select(1.0, 0.58 + 0.42 * sin(layers.cloud_meso_offset.w * p.star_twinkle_speed * (1.5 + h.x * 3.0) + h.z * 6.2831853), h.x < p.star_twinkle_fraction);
            result += star_color(h.z) * light * twinkle * p.star_brightness * star_peak(h.y);
        }
    }
    if p.constellation_lines_enabled != 0u {
        result += constellation_radiance(d, pixel_angle);
    }
    if p.shooting_stars_enabled != 0u && p.shooting_star_rate > 0.0 {
        result += meteor_radiance(d, pixel_angle);
    }
    return result;
}

// The sky texture layer along `d` (before the air in front of it): the
// panorama's linear radiance times intensity and opacity. `pixel_angle` is
// the angle one pixel spans, for the mip level.
fn sky_texture_radiance(d: vec3<f32>, pixel_angle: f32) -> vec3<f32> {
    let p = layers.params;
    if p.sky_texture_source == 0u || p.sky_texture_opacity <= 0.0 { return vec3<f32>(0.0); }
    let t = layers.panorama_from_world * d;
    let uv = vec2<f32>(
        atan2(t.x, -t.z) / (2.0 * SKY_PI) + 0.5,
        0.5 - asin(clamp(t.y, -1.0, 1.0)) / SKY_PI);
    let width = f32(textureDimensions(sky_texture).x);
    let lod = log2(max(pixel_angle * width / (2.0 * SKY_PI), 1.0));
    let color = textureSampleLevel(sky_texture, sky_sampler, uv, lod).rgb;
    return color * max(p.sky_texture_intensity, 0.0) * clamp(p.sky_texture_opacity, 0.0, 1.0);
}

fn emitter_disk_radiance(d: vec3<f32>) -> vec3<f32> {
    var radiance = vec3<f32>(0.0);
    for (var i = 0u; i < frame.directional_light_count.x; i++) {
        let base = i * 3u;
        let emitter = frame.directional_lights[base + 2u];
        let emitter_type = u32(emitter.z);
        if !sky_is_celestial(emitter) {
            continue;
        }
        let toward_light = frame.directional_lights[base].xyz;
        let radius = max(emitter.x, 0.0001);
        if dot(d, toward_light) < cos(radius) { continue; }
        let right = normalize(cross(toward_light, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(0.001, 0.0, 0.0));
        let up = normalize(cross(right, toward_light));
        let x = dot(d, right) / sin(radius);
        let y = dot(d, up) / sin(radius);
        let r2 = x * x + y * y;
        if r2 > 1.0 { continue; }
        let z = sqrt(max(1.0 - r2, 0.0));
        let normal = normalize(right * x + up * y + toward_light * z);
        let uv = vec2<f32>(atan2(x, z) / (2.0 * SKY_PI) + 0.5,
            0.5 - asin(clamp(y, -1.0, 1.0)) / SKY_PI);
        let light_energy = frame.directional_lights[base + 1u].rgb;
        let brightness = emitter.y;
        if emitter_type == TEXTURED_EMITTER_DISK {
            let albedo = textureSampleLevel(moon_albedo, lut_sampler, uv, 0.0).rgb;
            // Every other directional source illuminates the visible disk;
            // the emitter light itself controls moonlight on the scene.
            var disk_light = vec3<f32>(0.0);
            for (var j = 0u; j < frame.directional_light_count.x; j++) {
                if i == j { continue; }
                let solar_base = j * 3u;
                let solar_dir = frame.directional_lights[solar_base].xyz;
                let solar_energy = frame.directional_lights[solar_base + 1u].rgb;
                disk_light += solar_energy * max(dot(-normal, solar_dir), 0.08);
            }
            radiance += albedo * disk_light * brightness;
        } else {
            // A textureless emitter remains a visible, scalable solid disk.
            radiance += light_energy * brightness;
        }
    }
    return radiance;
}

// The single-draw composite (dst * alpha + src; grey transmittance).
// Light as the scene colour holds it. (What only scales the scene colour, the
// `fs_*attenuate` entries, has none.)
fn scene_texel(light: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(helio_scene_color(light.rgb, cameras[0].view_info.z), light.a);
}

@fragment
fn fs_composite(in: VertexOut) -> @location(0) vec4<f32> {
    return scene_texel(composite(in));
}

fn composite(in: VertexOut) -> vec4<f32> {
    if frame.planet.w < 0.5 { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let camera = cameras[0];
    let pixel = pixel_at(in.position.xy);
    let d = pixel.direction;
    let air = own_air(in.uv, d, pixel.distance);
    let clouds = clouds_in_front(in.uv, pixel.direction, pixel.distance);
    let clear = 1.0 - clouds.a;
    if pixel.distance < NO_GEOMETRY {
        return vec4<f32>(air.radiance * clear + clouds.rgb, dot(air.transmittance, vec3<f32>(1.0 / 3.0)) * clear);
    }
    var radiance = air.radiance;
    // Every untextured directional emitter gets the atmosphere's normal
    // angular radius; textured or enlarged emitters use their own size.
    // The stars and the panorama show where the eye's own sky is dark
    // (night by its local horizon, `layers.night.x`), and come out as the
    // eye climbs out of the air whatever the sun does, dimmed by the air
    // still in front of them.
    let eye = frame.eye.xyz;
    let altitude = (length(eye) - frame.params.bottom_radius) / max(frame.params.top_radius - frame.params.bottom_radius, 1e-3);
    let darkness = max(layers.night.x, smoothstep(0.15, 0.45, altitude));
    if !sky_meets_ground(frame.params.bottom_radius, eye, d) {
        // Backdrop panorama under the air, the emitter disks and the stars.
        let through = air.transmittance;
        let dims = textureDimensions(depth_texture);
        let pixel_angle = 2.0 / (camera.proj[1][1] * f32(dims.y));
        radiance += sky_texture_radiance(d, pixel_angle) * through * darkness;
        radiance += directional_disk_radiance(d, through);
        radiance += emitter_disk_radiance(d) * through;
        // Procedural stars (gated by `night_sky_enabled` inside).
        if darkness > 0.001 {
            radiance += night_radiance(layers.night_from_world * d, abs(pixel_angle)) * through * darkness;
        }
    }
    return vec4<f32>(radiance * clear + clouds.rgb, 0.0);
}

// What a pixel looks at: its unit world direction and how far its geometry is
// (km; NO_GEOMETRY: none).
struct Pixel {
    direction: vec3<f32>,
    distance: f32,
}

fn pixel_at(position: vec2<f32>) -> Pixel {
    let camera = cameras[0];
    let depth = textureLoad(depth_texture, vec2<i32>(position), 0);
    let uv = position / vec2<f32>(textureDimensions(depth_texture));
    let ray = sky_view_ray(camera.view, camera.proj, vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0));
    var out: Pixel;
    out.direction = normalize(ray);
    out.distance = NO_GEOMETRY;
    if !helio_is_sky(depth) {
        out.distance = length(ray) * helio_view_depth(camera.proj, depth) * 0.001;
    }
    return out;
}

// The colour path (`sky.aerial_colour_transmittance`): the scene behind the
// air is scaled per channel, which one blend of `dst * alpha + src` cannot
// do. Two draws with plain blending instead (no device feature): this one
// multiplies the scene by the air's transmittance per channel (blend
// `dst * src`; 0 on sky pixels, which the next draw fills), then
// `fs_composite_add` adds what `fs_composite` adds (blend `dst + src`).
@fragment
fn fs_attenuate(in: VertexOut) -> @location(0) vec4<f32> {
    if frame.planet.w < 0.5 { return vec4<f32>(1.0); }
    let pixel = pixel_at(in.position.xy);
    if pixel.distance >= NO_GEOMETRY { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let clear = 1.0 - clouds_in_front(in.uv, pixel.direction, pixel.distance).a;
    if in_space() {
        return vec4<f32>(own_air(in.uv, pixel.direction, pixel.distance).transmittance * clear, 1.0);
    }
    let through = aerial_transmittance_at(aerial_transmittance_lut, lut_sampler, in.uv, pixel.distance, sky_aerial_reach(frame));
    return vec4<f32>(through * clear, 1.0);
}

@fragment
fn fs_composite_add(in: VertexOut) -> @location(0) vec4<f32> {
    return scene_texel(vec4<f32>(composite(in).rgb, 0.0));
}

// Lightning, over the finished picture (blend `dst + src`): what it lights of the
// clouds, and its bolt under them.
const FLASH_WORDS: u32 = 2u;
// Its light is that of air at 25,000 K.
const FLASH_COLOUR = vec3<f32>(0.75, 0.84, 1.0);
// Of its light so much comes out of a cloud, less with each km through it; it is
// spread over so many km at least.
const FLASH_THROUGH: f32 = 0.3;
const FLASH_REACH: f32 = 4.0;
const FLASH_WIDE: f32 = 0.3;

struct FlashOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    // From the eye, km, and the light.
    @location(1) @interpolate(flat) flash: vec4<f32>,
}

@vertex
fn vs_flash(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> FlashOut {
    let row = flashes[i * FLASH_WORDS];
    let p = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u));
    var out: FlashOut;
    // One without light covers nothing.
    out.position = vec4<f32>(select(vec2<f32>(2.0), p * 2.0 - 1.0, row.w > 0.0), 0.0, 1.0);
    out.uv = vec2<f32>(p.x, 1.0 - p.y);
    out.flash = vec4<f32>(row.xyz - frame.eye.xyz, row.w);
    return out;
}

// How far the front of the clouds at a pixel at `raster_uv` is, km.
fn cloud_front(raster_uv: vec2<f32>) -> f32 {
    let uv = clouds_uv(raster_uv);
    let size = vec2<i32>(textureDimensions(cloud_color));
    let at = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(at));
    let f = at - floor(at);
    var front = 0.0;
    var all = 1e-6;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(base + o, vec2<i32>(0), size - 1);
        let weight = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1)
            * textureLoad(cloud_color, q, 0).a;
        front += weight * min(textureLoad(cloud_depth, q, 0).x, CLOUD_UNLIMITED);
        all += weight;
    }
    return front / all;
}

@fragment
fn fs_flash(in: FlashOut) -> @location(0) vec4<f32> {
    let pixel = pixel_at(in.position.xy);
    let clouds = clouds_in_front(in.uv, pixel.direction, pixel.distance).a;
    if clouds <= 0.0 { return vec4<f32>(0.0); }
    let front = cloud_front(in.uv);
    let away = distance(pixel.direction * front, in.flash.xyz);
    let arrives = in.flash.w * 1e-6 / (away * away + FLASH_WIDE * FLASH_WIDE);
    let leaves = arrives * FLASH_THROUGH * exp(-away / FLASH_REACH) / SKY_PI;
    let air = own_air(in.uv, pixel.direction, front).transmittance;
    return scene_texel(vec4<f32>(leaves * clouds * FLASH_COLOUR * air, 0.0));
}

// A bolt: a crooked way from the cloud to the ground in so many pieces, and
// branches that leave it and end in the air.
const BOLT_PIECES: u32 = 96u;
const BOLT_BRANCH_PIECES: u32 = 24u;
// Half as wide as it looks, km.
const BOLT_HALF_WIDTH: f32 = 0.003;
// Of a branch, next to that of its bolt.
const BOLT_BRANCH_WIDTH: f32 = 0.5;
const BOLT_BRANCH_LIGHT: f32 = 0.25;
// How wide it still is at its tip, where it has no light left: less and less
// flows in it on the way.
const BOLT_TIP_WIDTH: f32 = 0.4;

struct BoltOut {
    @builtin(position) position: vec4<f32>,
    // Pixels from its middle, and half its width.
    @location(0) across: f32,
    @location(1) @interpolate(flat) half_width: f32,
    // km from the eye.
    @location(2) away: f32,
    @location(3) radiance: f32,
}

// Three numbers of 0 to 1 for `what` of a bolt.
fn bolt_random(what: vec2<u32>, seed: u32) -> vec3<f32> {
    let h = frame_hash3(vec3<u32>(what, seed));
    return vec3<f32>(frame_unit(h.x), frame_unit(h.y), frame_unit(h.z));
}

// The way from `start` along `axis` at `t`: more crooked the closer one looks.
fn bolt_at(start: vec3<f32>, axis: vec3<f32>, seed: u32, t: f32) -> vec3<f32> {
    let right = normalize(cross(axis, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.y) > 0.7 * length(axis))));
    let front = normalize(cross(axis, right));
    var off = vec2<f32>(0.0);
    var bends = 3.0;
    var wide = 0.09;
    for (var octave = 0u; octave < 5u; octave++) {
        let at = t * bends;
        let here = bolt_random(vec2<u32>(u32(at), octave), seed).xy;
        let next = bolt_random(vec2<u32>(u32(at) + 1u, octave), seed).xy;
        off += (mix(here, next, fract(at)) * 2.0 - 1.0) * wide;
        bends *= 2.1;
        wide *= 0.55;
    }
    // It ends where it hits.
    off *= length(axis) * min(6.0 * t, 1.0) * min(6.0 * (1.0 - t), 1.0);
    return start + axis * t + right * off.x + front * off.y;
}

@vertex
fn vs_bolt(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> BoltOut {
    var out: BoltOut;
    out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let row = flashes[i * FLASH_WORDS];
    let foot = flashes[i * FLASH_WORDS + 1u];
    if row.w <= 0.0 || dot(foot.xyz, foot.xyz) == 0.0 { return out; }
    var seed = bitcast<u32>(foot.w);
    var start = row.xyz - frame.eye.xyz;
    var axis = foot.xyz - row.xyz;
    let long = length(axis);
    var piece = v / 6u;
    var pieces = BOLT_PIECES;
    var light = row.w;
    var half_width = BOLT_HALF_WIDTH;
    var tip = false;
    if piece >= BOLT_PIECES {
        let branch = (piece - BOLT_PIECES) / BOLT_BRANCH_PIECES;
        piece = (piece - BOLT_PIECES) % BOLT_BRANCH_PIECES;
        pieces = BOLT_BRANCH_PIECES;
        let random = bolt_random(vec2<u32>(branch, 17u), seed);
        let turn = bolt_random(vec2<u32>(branch, 29u), seed) * 2.0 - 1.0;
        start = bolt_at(start, axis, seed, 0.15 + 0.65 * random.x);
        axis = axis * (0.12 + 0.2 * random.y) + turn * 0.18 * long;
        seed += 1u + branch;
        light *= BOLT_BRANCH_LIGHT;
        half_width *= BOLT_BRANCH_WIDTH;
        tip = true;
    }
    // Two triangles from one end of the piece to the other.
    let corner = v % 6u;
    let end = u32(corner == 2u || corner == 3u || corner == 5u);
    let side = select(-1.0, 1.0, corner == 1u || corner == 2u || corner == 5u);
    let camera = cameras[0];
    let turned = mat3x3<f32>(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz);
    var ends: array<vec4<f32>, 2>;
    var away: array<f32, 2>;
    for (var k = 0u; k < 2u; k++) {
        let at = bolt_at(start, axis, seed, f32(piece + k) / f32(pieces));
        away[k] = length(at);
        ends[k] = camera.proj * vec4<f32>(turned * at * 1000.0, 1.0);
        if ends[k].w < 1.0 { return out; }
    }
    let size = vec2<f32>(textureDimensions(depth_texture));
    let pixel_angle = 2.0 / (abs(camera.proj[1][1]) * size.y);
    let along = (ends[1].xy / ends[1].w - ends[0].xy / ends[0].w) * size;
    let straight = along / max(length(along), 1e-4);
    // Along a branch.
    let left = select(1.0, 1.0 - f32(piece + end) / f32(pieces), tip);
    let narrows = select(1.0, mix(1.0, BOLT_TIP_WIDTH, f32(piece) / f32(pieces)), tip);
    out.half_width = max(half_width * narrows / away[end], 1e-9) / pixel_angle;
    let drawn = max(out.half_width, 0.5) + 1.0;
    let off = (vec2<f32>(-straight.y, straight.x) * side + straight * (f32(end) * 2.0 - 1.0) * 0.5) * drawn;
    let clip = ends[end];
    out.position = vec4<f32>(clip.xy + off * 2.0 / size * clip.w, 0.0, clip.w);
    out.across = side * drawn;
    out.away = away[end];
    // cd over the m² that one sees of it.
    out.radiance = left * light / (long * 1000.0 * 2.0 * half_width * 1000.0);
    return out;
}

@fragment
fn fs_bolt(in: BoltOut) -> @location(0) vec4<f32> {
    let pixel = pixel_at(in.position.xy);
    if pixel.distance < in.away { return vec4<f32>(0.0); }
    let uv = in.position.xy / vec2<f32>(textureDimensions(depth_texture));
    let clear = 1.0 - clouds_in_front(uv, pixel.direction, in.away).a;
    let air = own_air(uv, pixel.direction, in.away).transmittance;
    let shown = hairline(abs(in.across), in.half_width, 1.0);
    return scene_texel(vec4<f32>(in.radiance * shown * clear * FLASH_COLOUR * air, 0.0));
}

struct ShellOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) air: u32,
}

// The square around atmosphere `air`'s disk on the screen (a strip of four);
// nothing where the frame has no such atmosphere.
@vertex
fn vs_shell(@builtin(vertex_index) v: u32, @builtin(instance_index) air: u32) -> ShellOut {
    var out: ShellOut;
    out.air = air;
    out.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if frame.planet.w < 0.5 || airs[air].medium.enabled == 0u { return out; }
    let corner = vec2<f32>(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0;
    let center = -airs[air].eye.xyz;
    let distance = length(center);
    // A little over its size, for the pixels its edge passes through.
    let radius = airs[air].medium.top_radius * 1.002;
    if distance <= radius {
        out.position = vec4<f32>(corner, 0.0, 1.0);
        return out;
    }
    // The circle the cone from the eye touches the sphere at.
    let forward = center / distance;
    let right = normalize(cross(forward, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(forward.y) > 0.9)));
    let up = cross(right, forward);
    let sine = radius / distance;
    let cosine = sqrt(max(1.0 - sine * sine, 0.0));
    let world = forward * (cosine * cosine) + (right * corner.x + up * corner.y) * (sine * cosine);
    let camera = cameras[0];
    let view = mat3x3<f32>(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz) * world;
    // `sky_view_ray` the other way round.
    out.position = vec4<f32>(
        camera.proj[0][0] * view.x + camera.proj[2][0] * view.z,
        camera.proj[1][1] * view.y + camera.proj[2][1] * view.z,
        0.0, -view.z);
    return out;
}

// What another atmosphere does to a pixel already drawn: `add` its light,
// `keep` of what is there. Behind the frame's own air A (its clouds
// included), the pixel P = A + a X becomes A + a (S + s X), which is
// s P + (1 - s) A + a S; in front of it, S + s P. `grey`: the draw can keep
// only one share for all channels, so A is scaled by that one too.
fn shell(in: ShellOut, grey: bool) -> Scattering {
    let pixel = pixel_at(in.position.xy);
    let d = pixel.direction;
    let medium = airs[in.air].medium;
    let eye = airs[in.air].eye;
    var own = march_air(medium, eye.w, shell_transmittance_lut, shell_multi_scattering_lut, eye.xyz, d, pixel.distance);
    if grey { own.transmittance = vec3<f32>(dot(own.transmittance, vec3<f32>(1.0 / 3.0))); }
    let to_ground = pixel.distance >= NO_GEOMETRY;
    let near = sky_segment(frame.params, sky_eye(frame.params, frame.eye.xyz), d, to_ground);
    let far = sky_segment(medium, eye.xyz, d, to_ground);
    if near.y <= near.x || near.x > far.x { return own; }
    let uv = in.position.xy / vec2<f32>(textureDimensions(depth_texture));
    let front = own_air(uv, d, pixel.distance);
    let clouds = clouds_in_front(uv, pixel.direction, pixel.distance);
    let clear = 1.0 - clouds.a;
    var out: Scattering;
    out.radiance = front.transmittance * clear * own.radiance
        + (vec3<f32>(1.0) - own.transmittance) * (front.radiance * clear + clouds.rgb);
    out.transmittance = own.transmittance;
    return out;
}

// A shell in one draw (`dst * alpha + src`), or for the colour path in two
// (`dst * src`, then `dst + src`), as the composite.
@fragment
fn fs_shell(in: ShellOut) -> @location(0) vec4<f32> {
    let air = shell(in, true);
    return scene_texel(vec4<f32>(air.radiance, air.transmittance.x));
}

@fragment
fn fs_shell_attenuate(in: ShellOut) -> @location(0) vec4<f32> {
    return vec4<f32>(shell(in, false).transmittance, 1.0);
}

@fragment
fn fs_shell_add(in: ShellOut) -> @location(0) vec4<f32> {
    return scene_texel(vec4<f32>(shell(in, false).radiance, 0.0));
}
