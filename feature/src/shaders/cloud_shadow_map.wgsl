//!use frame_sky
//!use sky_layers
//!use atmosphere_clouds
//!use sun_transmittance
//!use sun_transmittance_writer
// The clouds' shadow, the high part of the frame's sun transmittance, built
// each frame after the atmosphere resolves: `cloud_shadow_resolve` places its
// cascades round the ground under the camera (their texels on lattices fixed
// to the planet, so shadows hold still while the camera moves),
// `cloud_shadow_kernel` follows each
// texel's line through the layer towards the sun: the near cascade marches
// the billows, the far one (texels too large for them) takes the share of
// the sun the weather's cover lets through.

@group(0) @binding(0) var<storage, read> frame: SkyFrame;
@group(0) @binding(1) var cloud_weather: texture_3d<f32>;
@group(0) @binding(2) var cloud_shape: texture_3d<f32>;
@group(0) @binding(3) var cloud_detail: texture_3d<f32>;
@group(0) @binding(4) var cloud_noise_sampler: sampler;
@group(0) @binding(5) var shadow_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<storage, read_write> sun_transmittance_frame: SunTransmittanceFrame;
// Declared for the shared lookup, which this module never calls.
@group(0) @binding(7) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(8) var cloud_planet_weather: texture_cube_array<f32>;
@group(0) @binding(9) var<storage, read> layers: SkyLayersFrame;
@group(0) @binding(10) var<storage, read> cloud_changes: CloudChanges;

// Half the near cascade's extent (km) near the ground, at most the layer's
// radius.
const CLOUD_SHADOW_HALF_KM: f32 = 16.0;
// From higher up it reaches this many times the camera's height: the ground
// a view looks down on, and the camera itself whatever the sun's angle. Its
// texels grow with the ground's pixels.
const CLOUD_SHADOW_HALF_HEIGHTS: f32 = 2.0;
// The far cascade reaches at least this many times as far.
const CLOUD_SHADOW_FAR_MIN: f32 = 4.0;
// The longest path through the layer a texel marches (km): a low sun's
// grazing lines are cut to it.
const CLOUD_SHADOW_MAX_PATH_KM: f32 = 40.0;
override CLOUD_SHADOW_STEPS: u32 = 40u;
// A far texel's clouds: their mean density (of the full extinction) where
// the weather covers the sky.
const CLOUD_SHADOW_FAR_DENSITY: f32 = 0.25;

// The near cascade for a camera `height` km up. x: half its extent (km), as far
// as the view looks down on while its texels (`side` across) resolve the
// billows; past that the weather's cover, the far cascade's, is what shows of
// them. y: how fast it takes over from its edge inwards (`SunMaps.right`), 1
// where it covers the ground the view looks down on. From higher up it is a
// patch of it, and the billows it shows are ever fewer pixels: it fades into
// the far one's cover over more of its width, then altogether.
fn near_cascade(c: CloudLayerParams, height: f32) -> vec2<f32> {
    let billows = max(0.125 * SUN_HIGH_SIDE / c.inv_shape, CLOUD_SHADOW_HALF_KM);
    let wanted = max(CLOUD_SHADOW_HALF_HEIGHTS * height, CLOUD_SHADOW_HALF_KM);
    let covers = min(billows / wanted, 1.0);
    return vec2<f32>(min(min(cloud_step_up(wanted), billows), c.outer), covers * covers);
}

@compute @workgroup_size(1)
fn cloud_shadow_resolve() {
    // No clouds, or clouds told not to shade: nothing is published, and every
    // reader of the sun's transmittance takes the sun whole.
    if !sky_has_clouds(frame.planet, layers) || layers.params.clouds_unshaded_sun != 0u {
        sun_transmittance_frame.high.right = vec4<f32>(0.0);
        return;
    }
    let c = cloud_layer_params(frame.params, layers);
    let eye = frame.eye.xyz;
    let r = length(eye);
    let ground = eye * min(c.planet_radius / r, 1.0);
    let near_shown = near_cascade(c, r - c.planet_radius);
    let near = near_shown.x;
    // The far cascade reaches the horizon of the layer's top seen from the
    // eye.
    let top = cloud_decks_span(frame.params, layers).y;
    let horizon = sqrt(max(r * r - c.planet_radius * c.planet_radius, 0.0))
        + sqrt(max(top * top - c.planet_radius * c.planet_radius, 0.0));
    let largest = max(top, near);
    let reach = min(max(horizon, near * CLOUD_SHADOW_FAR_MIN), largest);
    let far = min(cloud_step_up(reach), largest);
    var maps = sun_maps_placed(eye, frame.sun.xyz, near, far, SUN_HIGH_SIDE, 0.0);
    maps.right.w = near_shown.y;
    let texel = 2.0 * near / SUN_HIGH_SIDE;
    maps.near = vec4<f32>(sun_maps_lattice(eye, ground, maps.right.xyz, maps.up.xyz, texel), near);
    sun_transmittance_frame.high = maps;
    sun_transmittance_frame.shell = vec4<f32>(-eye, top);
}

// Whether the line through `o` along `d` meets the sphere of radius `r`.
fn line_meets(o: vec3<f32>, d: vec3<f32>, r: f32) -> bool {
    let b = dot(o, d);
    return dot(o, o) - b * b < r * r;
}

// The cirrus' optical depth along the sun's line from `o` (texels of
// `texel` km).
fn cirrus_shadow(c: CloudLayerParams, o: vec3<f32>, sun: vec3<f32>, texel: f32) -> f32 {
    if c.cirrus <= 0.0 { return 0.0; }
    let sheet = ray_sphere(o, sun, c.cirrus_radius);
    if sheet.y <= 0.0 { return 0.0; }
    let x = o + sun * sheet.y;
    return cirrus_depth(c, x, texel) / max(dot(sun, normalize(x)), 0.08);
}

// What a deck takes of the light on its way: from where to where along the line
// (km from its start towards the sun, x the nearer to the sun), and the whole
// optical depth (z, 0: none).
fn deck_shadow(c: CloudLayerParams, o: vec3<f32>, sun: vec3<f32>, texel: f32, is_far: bool) -> vec3<f32> {
    let none = vec3<f32>(0.0);
    if !line_meets(o, sun, c.outer) { return none; }
    // The deck's span between the sun and the near side of the planet.
    let outer = ray_sphere(o, sun, c.outer);
    var lo = outer.x;
    let hi = outer.y;
    if line_meets(o, sun, c.inner) { lo = max(lo, ray_sphere(o, sun, c.inner).y); }
    lo = max(lo, hi - CLOUD_SHADOW_MAX_PATH_KM);
    if hi <= lo { return none; }
    if is_far {
        // Clouds over a texel this large are the weather's cover of it,
        // nearly opaque where they are.
        let mid = o + sun * (0.5 * (lo + hi));
        let weather = cloud_weather_at(c, mid * (c.inner / length(mid)), texel);
        let inside = c.extinction * (hi - lo) * CLOUD_SHADOW_FAR_DENSITY * mix(0.4, 0.7, weather.y);
        return vec3<f32>(hi, lo, -log(max(1.0 - weather.x * (1.0 - exp(-inside)), 1e-4)));
    }
    let dt = (hi - lo) / f32(CLOUD_SHADOW_STEPS);
    var held = none;
    for (var i = 0u; i < CLOUD_SHADOW_STEPS; i++) {
        let s = hi - (f32(i) + 0.5) * dt;
        // The wisps too: without their erosion the shadows outgrow the clouds.
        let sigma = cloud_density(c, o + sun * s, texel, true).density * c.extinction;
        if sigma > 0.0 {
            if held.z == 0.0 { held.x = s + 0.5 * dt; }
            held.y = s - 0.5 * dt;
            held.z += sigma * dt;
        }
    }
    return held;
}

@compute @workgroup_size(8, 8)
fn cloud_shadow_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    let maps = sun_transmittance_frame.high;
    let side = u32(SUN_HIGH_SIDE);
    if any(id.xy >= vec2<u32>(2u * side, side)) || maps.right.w <= 0.0 { return; }
    let is_far = id.x >= side;
    let cascade = select(maps.near, maps.far, is_far);
    let half = cascade.w;
    let texel = 2.0 * half / f32(side);
    let uv = (vec2<f32>(vec2<u32>(id.x % side, id.y)) + 0.5) / f32(side);
    let q = cascade.xyz
        + maps.right.xyz * ((uv.x * 2.0 - 1.0) * half)
        + maps.up.xyz * ((1.0 - uv.y * 2.0) * half);
    let o = frame.eye.xyz + q;
    let sun = frame.sun.xyz;
    // The sphere that holds every deck.
    let shell = sun_transmittance_frame.shell.w;
    if !line_meets(o, sun, shell) {
        textureStore(shadow_out, id.xy, vec4<f32>(0.0));
        return;
    }
    let cirrus = cirrus_shadow(cloud_layer_params(frame.params, layers), o, sun, texel);
    var held = vec3<f32>(-1e9, 1e9, 0.0);
    for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) {
        if !cloud_deck_on(layers, k) { continue; }
        let by = deck_shadow(cloud_deck_params(frame.params, layers, k), o, sun, texel, is_far);
        if by.z <= 0.0 { continue; }
        held = vec3<f32>(max(held.x, by.x), min(held.y, by.y), held.z + by.z);
    }
    if held.z <= 0.0 {
        textureStore(shadow_out, id.xy, vec4<f32>(0.0, 0.0, 0.0, cirrus));
        return;
    }
    // The light enters the shell at `top`.
    let top = ray_sphere(o, sun, shell).y;
    textureStore(shadow_out, id.xy, vec4<f32>(top - held.x, held.z / max(held.x - held.y, 1e-6), held.z, cirrus));
}
