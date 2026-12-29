//!use helio_prelude
//!use frame_sky
//!use sky_layers
//!use light_list
//!use sun_transmittance
// Atmosphere LUT kernels (see frame_sky.wgsl). Every kernel reads
// the frame `resolve` wrote; all leave their outputs untouched while no
// atmosphere is active.


struct Resolve {
    // The frame's world origin (camera-relative frames), split into an f32
    // and its remainder so planet centres far from it stay exact.
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
    // x: how far the frame clock advanced (s), which the wind carries the
    // clouds over.
    clock: vec4<f32>,
    // x: words of an atmosphere row; y: of them, those its hash covers.
    row_words: vec4<u32>,
    // The groups of each kernel that runs only on a change (`SkyPlan::args`
    // slots: transmittance, multiple scattering, sky table, sky radiance,
    // the planet weather whole, sky view, irradiance), then the weather's
    // slice.
    groups: array<vec4<u32>, 8>,
}

@group(0) @binding(0) var<uniform> resolve_input: Resolve;
// The sky's atmosphere rows (`helio_pass_sky::AtmosphereRow`).
@group(0) @binding(1) var<storage, read> atmospheres: array<AtmosphereRow>;
// The lights' directional lights (`helio_light_api::DIRECTIONAL_LIGHTS`,
// `//!use light_list`), the first the primary sun.
@group(0) @binding(2) var<storage, read> directional: DirectionalLights;
@group(0) @binding(3) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(4) var<storage, read_write> frame: SkyFrame;
@group(0) @binding(5) var lut_sampler: sampler;
// The sky's own layers, resolved beside the frame's sky.
@group(0) @binding(6) var<storage, read_write> layers: SkyLayersFrame;
// The same rows as words, to tell whether the one in use changed.
@group(0) @binding(7) var<storage, read> atmosphere_words: array<u32>;
// The level's wind (`helio_foliage_api::FoliageWindRow`, zero without one):
// its direction and speed, its gusts, and in the third's z the mark that it is
// one.
@group(0) @binding(8) var<storage, read> level_wind: array<vec4<f32>, 3>;

@group(1) @binding(0) var transmittance_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var transmittance_lut: texture_2d<f32>;
@group(1) @binding(2) var multi_scattering_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var multi_scattering_lut: texture_2d<f32>;
@group(1) @binding(4) var sky_view_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(5) var sky_view_lut: texture_2d<f32>;
@group(1) @binding(6) var aerial_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(7) var<storage, read_write> sky_table_out: array<vec4<f32>>;
@group(1) @binding(8) var sky_radiance_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(9) var sky_radiance_lut: texture_3d<f32>;
// `resolve`'s group 1: the frame's plan and its atmospheres.
@group(1) @binding(10) var<storage, read_write> plan: SkyPlan;
@group(1) @binding(15) var<storage, read_write> airs: array<SkyAir, SKY_AIRS>;
// The atmosphere whose own tables (transmittance, multiple scattering) a
// kernel builds: one of `airs`.
@group(1) @binding(14) var<storage, read> lut_air: SkyAir;
// The aerial volume's transmittance per channel (`SKY_AERIAL_TRANSMITTANCE`).
@group(1) @binding(11) var aerial_transmittance_out: texture_storage_3d<rgba16float, write>;
// The clouds' shadow along the sun (`sun_transmittance_high`; last frame's map).
@group(1) @binding(12) var<storage, read> sun_transmittance_frame: SunTransmittanceFrame;
@group(1) @binding(13) var sun_transmittance_map: texture_2d<f32>;

const NO_ROW: u32 = 0xffffffffu;
const RESOLVE_THREADS: u32 = 256u;
const_assert SKY_AIRS == 5u; // `resolve` has a call of `choose` for each.
// A round of the search: the largest key, and the first row that has it.
var<workgroup> best_key: atomic<u32>;
var<workgroup> best_row: atomic<u32>;
// The rows found so far, largest in view first (NO_ROW: no more).
var<workgroup> chosen: array<u32, SKY_AIRS>;
// The first row that brings a night sky.
var<workgroup> first_night: atomic<u32>;

fn row_is_enabled(i: u32) -> bool {
    return atmospheres[i].medium.enabled != 0u
        && atmospheres[i].medium.top_radius > atmospheres[i].medium.bottom_radius
        && atmospheres[i].medium.bottom_radius > 0.0;
}

fn row_has_night(i: u32) -> bool {
    return atmospheres[i].layers.night_sky_enabled != 0u
        || atmospheres[i].layers.sky_texture_source != 0u;
}

// How far open space's point is: its metre of radius is a millionth of a
// radian there, a thousandth of a pixel.
const OPEN_SPACE_KM: f32 = 1000.0;

// The camera relative to the centre of row `i`'s planet, km.
fn row_eye(i: u32) -> vec3<f32> {
    // Open space (`placement::OPEN_SPACE`): the row's planet is a point no ray
    // meets, as far from the camera wherever that goes.
    if atmospheres[i].medium.placement == 2u { return vec3<f32>(0.0, OPEN_SPACE_KM, 0.0); }
    var center = atmospheres[i].medium.center;
    if atmospheres[i].medium.placement == 0u {
        center = vec3<f32>(0.0, -atmospheres[i].medium.bottom_radius * 1000.0, 0.0);
    }
    // Metres; the large terms cancel first.
    let relative = (center - resolve_input.origin_hi.xyz) - resolve_input.origin_lo.xyz
        - cameras[0].position_near.xyz;
    return relative * -0.001;
}

// How large row `i`'s air looks: the sine of its angular radius, at least 1
// from inside it.
fn row_size(i: u32) -> f32 {
    return atmospheres[i].medium.top_radius / max(length(row_eye(i)), 1e-3);
}

// How much larger another air has to look, both seen from space, before the
// frame's sky becomes it: near the middle between two planets it must not
// change back and forth, each change building its tables again.
const AIR_HOLD: f32 = 1.1;

// Orders the rows (as a positive float's bits do): the air the camera is in
// before any other, then the largest in view.
fn row_key(i: u32) -> u32 {
    let size = row_size(i);
    if size >= 1.0 { return bitcast<u32>(size + 1.0); }
    return bitcast<u32>(size * select(1.0, AIR_HOLD, plan.row == i + 1u));
}

fn row_is_chosen(i: u32, found: u32) -> bool {
    for (var k = 0u; k < found; k++) {
        if chosen[k] == i { return true; }
    }
    return false;
}

// The FNV hash of `count` of row `row`'s words from `start` on, never 0.
fn row_hash(row: u32, start: u32, count: u32) -> u32 {
    var hash = 2166136261u;
    let base = row * resolve_input.row_words.x;
    for (var w = start; w < count; w++) {
        hash = (hash ^ atmosphere_words[base + w]) * 16777619u;
    }
    return hash | 1u;
}

// A medium's words, and of them where the planet is (`center`, `placement`),
// which no table is built from.
const MEDIUM_WORDS: u32 = 28u;
const PLACE_WORDS: u32 = 4u;

// Round `k` of the search for the frame's atmospheres: the largest key among
// the rows no earlier round chose, and the first row that has it.
fn choose(k: u32, lane: u32) {
    let count = arrayLength(&atmospheres);
    if lane == 0u {
        atomicStore(&best_key, 0u);
        atomicStore(&best_row, NO_ROW);
    }
    workgroupBarrier();
    for (var i = lane; i < count; i += RESOLVE_THREADS) {
        if row_is_enabled(i) && !row_is_chosen(i, k) {
            atomicMax(&best_key, row_key(i));
            if row_has_night(i) { atomicMin(&first_night, i); }
        }
    }
    workgroupBarrier();
    for (var i = lane; i < count; i += RESOLVE_THREADS) {
        if row_is_enabled(i) && !row_is_chosen(i, k) && row_key(i) == atomicLoad(&best_key) {
            atomicMin(&best_row, i);
        }
    }
    workgroupBarrier();
    if lane == 0u { chosen[k] = atomicLoad(&best_row); }
    workgroupBarrier();
}

// Finds the frame's atmospheres: the one the camera is in, or the largest in
// view, is the frame's sky; the next largest are drawn as shells. (The
// workgroup scans the rows together: the table holds a row for every slot the
// component has used, and one thread walking them each a memory latency long
// took half a millisecond.) Then it packs the active directional lights,
// places the planet relative to the camera, and plans the frame: whether the
// authored row, or anything the sky view is built from, changed (`SkyPlan`).
@compute @workgroup_size(256)
fn resolve(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { atomicStore(&first_night, NO_ROW); }
    // A call a round: FXC (DirectX 12 without DXC: tests on Windows on ARM)
    // compiles no loop with a barrier in it.
    choose(0u, lane);
    choose(1u, lane);
    choose(2u, lane);
    choose(3u, lane);
    choose(4u, lane);
    if lane != 0u { return; }
    let first = chosen[0];
    frame.planet = vec4<f32>(0.0);
    resolve_shells();
    if first == NO_ROW {
        airs[0].medium.enabled = 0u;
        plan.row_hash = 0u;
        plan.rebuilt = 0u;
        plan.view_hash = 0u;
        plan.row = 0u;
        for (var k = 0u; k < 7u; k++) { plan.args[k] = vec4<u32>(0u); }
        return;
    }
    let params = atmospheres[first].medium;
    var own = atmospheres[first].layers;
    let night = atomicLoad(&first_night);
    if night != NO_ROW { own = sky_layers_with_night(own, atmospheres[night].layers); }
    // A row whose words differ from the last frame's rebuilds what is built
    // from its parameters alone (the LUTs, the planet's weather). Where the
    // planet is and how the night sky is turned are not hashed: a planet or a
    // sky moving every frame rebuilds nothing.
    let hash = row_hash(first, PLACE_WORDS, resolve_input.row_words.y);
    let rebuilt = hash != plan.row_hash;
    plan.row_hash = hash;
    plan.rebuilt = select(0u, 1u, rebuilt);
    for (var k = 0u; k < 4u; k++) {
        plan.args[k] = select(vec4<u32>(0u), resolve_input.groups[k], rebuilt);
    }
    plan.args[4] = select(resolve_input.groups[7], resolve_input.groups[4], rebuilt);
    // Keep authored atmosphere data intact while resolving a cloudless XR sky.
    if resolve_input.clock.y > 0.5 {
        own.clouds_enabled = 0u;
    }
    // `frame.sun` is only the angular-table reference axis. All illumination
    // below is evaluated by summing the actual directional lights.
    var sun = vec3<f32>(0.0, 1.0, 0.0);
    var illuminance = vec3<f32>(0.0);
    var sun_id = 0u;
    let directional_count = min(directional.count.x, MAX_DIRECTIONAL_LIGHTS);
    if directional_count > 0u {
        var chosen_idx = 0xffffffffu;
        if own.sun_light != 0u {
            for (var i = 0u; i < directional_count; i++) {
                if directional_light_row_id(directional.lights[i]) == own.sun_light {
                    chosen_idx = i;
                    break;
                }
            }
        }
        if chosen_idx == 0xffffffffu {
            var best_lum = -1.0;
            for (var i = 0u; i < directional_count; i++) {
                let lum = dot(directional.lights[i].radiance.rgb, SKY_LUMINANCE);
                if lum > best_lum {
                    best_lum = lum;
                    chosen_idx = i;
                }
            }
        }
        let chosen = directional.lights[chosen_idx];
        sun = chosen.toward.xyz;
        illuminance = chosen.radiance.rgb;
        sun_id = directional_light_row_id(chosen);
    }
    let eye = row_eye(first);
    let planet = -eye;
    let r = length(eye);
    // Day and night by each light's height over the horizon. On a planet it is
    // the eye's own (its up from the centre), so there is a night side and
    // sunrises; a ground level is flat, its up world +Y wherever the eye is.
    let local_up = select(vec3<f32>(0.0, 1.0, 0.0), eye / r, params.placement != 0u && r > 1e-6);
    var daylight = 0.0;
    for (var i = 0u; i < directional_count; i++) {
        let light = directional.lights[i];
        let packed = i * 3u;
        daylight += dot(light.radiance.rgb, SKY_LUMINANCE)
            * smoothstep(SKY_HORIZON_FADE.x, SKY_HORIZON_FADE.y, dot(light.toward.xyz, local_up));
        frame.directional_lights[packed] = vec4<f32>(light.toward.xyz, 0.0);
        frame.directional_lights[packed + 1u] = light.radiance;
        frame.directional_lights[packed + 2u] = light.disk;
    }
    frame.directional_light_count = vec4<u32>(directional_count, sun_id, own.miss_ground_black, 0u);
    // Aerial perspective reaches the horizon (and the far side of the
    // atmosphere's shell seen past it), at least 32 km.
    let horizon = sqrt(max(r * r - params.bottom_radius * params.bottom_radius, 0.0));
    let shell = sqrt(max(params.top_radius * params.top_radius - params.bottom_radius * params.bottom_radius, 0.0));
    let range = clamp(horizon + shell, 32.0, 4000.0);
    frame.planet = vec4<f32>(planet, 1.0);
    frame.sun = vec4<f32>(sun, cos(params.sun_angular_radius));
    frame.sun_illuminance = vec4<f32>(illuminance, range);
    frame.eye = vec4<f32>(eye, max(own.aerial_start_km, 0.0));
    frame.params = params;
    airs[0].medium = params;
    airs[0].eye = vec4<f32>(eye, own.aerial_extra_density);
    plan.row = first + 1u;
    // The sky view reads the row's parameters, the eye and the directional
    // lights (and the irradiance reads the sky view): with all of them the
    // same bit for bit as last frame, both already hold this frame's values.
    var inputs = hash;
    inputs = (inputs ^ directional_count) * 16777619u;
    // The chosen sun (the view's angular axis) also follows the lights' ids.
    let axis = bitcast<vec3<u32>>(sun);
    inputs = (inputs ^ axis.x) * 16777619u;
    inputs = (inputs ^ axis.y) * 16777619u;
    inputs = (inputs ^ axis.z) * 16777619u;
    for (var i = 0u; i < directional_count; i++) {
        let toward = bitcast<vec3<u32>>(directional.lights[i].toward.xyz);
        let radiance = bitcast<vec3<u32>>(directional.lights[i].radiance.rgb);
        inputs = (inputs ^ toward.x) * 16777619u;
        inputs = (inputs ^ toward.y) * 16777619u;
        inputs = (inputs ^ toward.z) * 16777619u;
        inputs = (inputs ^ radiance.x) * 16777619u;
        inputs = (inputs ^ radiance.y) * 16777619u;
        inputs = (inputs ^ radiance.z) * 16777619u;
    }
    let eye_bits = bitcast<vec3<u32>>(eye);
    inputs = (inputs ^ eye_bits.x) * 16777619u;
    inputs = (inputs ^ eye_bits.y) * 16777619u;
    inputs = (inputs ^ eye_bits.z) * 16777619u;
    inputs |= 1u;
    let view_changed = inputs != plan.view_hash;
    plan.view_hash = inputs;
    plan.args[5] = select(vec4<u32>(0u), resolve_input.groups[5], view_changed);
    plan.args[6] = select(vec4<u32>(0u), resolve_input.groups[6], view_changed);
    layers.params = own;
    layers.night = vec4<f32>(sky_darkness_of(daylight), clouds_shown(), 0.0, 0.0);
    let night_from_world = transpose(sky_orientation(own.sky_yaw, own.sky_pitch, own.sky_roll));
    layers.night_from_world = night_from_world;
    layers.panorama_from_world =
        transpose(sky_orientation(own.sky_texture_yaw, own.sky_texture_pitch, own.sky_texture_roll)) * night_from_world;
    // The wind carries the clouds' noise; each offset wraps to its noise's
    // period, so it never loses precision however long the clock runs.
    // The planet's weather's phase advances by the clock times the
    // evolution's time lapse.
    let drift = cloud_wind_of(own) * (resolve_input.clock.x * 0.001);
    layers.cloud_since += vec4<f32>(drift, 0.0);
    let phase = fract(layers.cloud_groups_offset.w + resolve_input.clock.x * max(own.cloud_evolution, 0.0) / WEATHER_PERIOD_S);
    layers.cloud_groups_offset = vec4<f32>(fract(layers.cloud_groups_offset.xyz - CLOUD_TURN * (drift / max(own.cloud_weather_scale, 1e-3))), phase);
    let meso = drift / max(own.cloud_mesoscale_scale, 1e-3);
    layers.cloud_meso_offset = vec4<f32>(fract(layers.cloud_meso_offset.xyz - CLOUD_MESO_TURN_A * meso), layers.cloud_meso_offset.w + resolve_input.clock.x);
    layers.cloud_meso_fine_offset = vec4<f32>(fract(layers.cloud_meso_fine_offset.xyz - CLOUD_MESO_TURN_B * (meso * CLOUD_MESO_RATIO)), 0.0);
    layers.cloud_shape_offset = vec4<f32>(fract(layers.cloud_shape_offset.xyz - CLOUD_TURN * (drift / max(own.cloud_shape_scale, 1e-3))), 0.0);
    layers.cloud_detail_offset = vec4<f32>(fract(layers.cloud_detail_offset.xyz
        - CLOUD_TURN * (drift / (CLOUD_DETAIL_TILE * max(own.cloud_detail_scale, 1e-3)))), 0.0);
    for (var i = 0u; i < CLOUD_MORE_DECKS; i++) {
        let deck = own.cloud_decks[i];
        let blown = CLOUD_TURN * drift;
        layers.cloud_deck_shape_offsets[i] = vec4<f32>(
            fract(layers.cloud_deck_shape_offsets[i].xyz - blown / max(deck.shape_scale, 1e-3)), 0.0);
        layers.cloud_deck_detail_offsets[i] = vec4<f32>(fract(layers.cloud_deck_detail_offsets[i].xyz
            - blown / (CLOUD_DETAIL_TILE * max(cloud_deck_wisps(own, deck), 1e-3))), 0.0);
    }
}

// The ground slows the wind near it. Where clouds are it blows several times
// as fast as at the height of a tree: a light breeze of 2 m/s carries them at 8.
const WIND_ALOFT: f32 = 4.0;

// What carries the clouds (m/s): the level's wind, or their own.
fn cloud_wind_of(own: SkyLayers) -> vec3<f32> {
    if own.cloud_own_wind != 0u || level_wind[2].z == 0.0 { return own.cloud_wind; }
    return level_wind[0].xyz * (max(level_wind[0].w, 0.0) * WIND_ALOFT);
}

// How much of the clouds shows (`SkyLayersFrame::night.y`): only the frame's
// sky has clouds, so as another air comes to look as large they leave before
// the two change places, and nothing pops.
fn clouds_shown() -> f32 {
    let size = row_size(chosen[0]);
    if size >= 1.0 || chosen[1] == NO_ROW { return 1.0; }
    return 1.0 - smoothstep(0.6, 1.0 / AIR_HOLD, row_size(chosen[1]) / size);
}

// The other atmospheres in sight, farthest first, and whether each slot's
// tables need building: a slot whose medium is the one it held keeps them.
fn resolve_shells() {
    var rows: array<u32, 4>;
    var depths: array<f32, 4>;
    var found = 0u;
    for (var k = 1u; k < SKY_AIRS; k++) {
        let row = chosen[k];
        if row == NO_ROW { break; }
        let depth = length(row_eye(row)) - atmospheres[row].medium.top_radius;
        var at = found;
        while at > 0u && depths[at - 1u] < depth {
            rows[at] = rows[at - 1u];
            depths[at] = depths[at - 1u];
            at--;
        }
        rows[at] = row;
        depths[at] = depth;
        found++;
    }
    for (var slot = 0u; slot < SKY_AIRS - 1u; slot++) {
        var hash = 0u;
        if slot < found {
            let row = rows[slot];
            airs[slot + 1u].medium = atmospheres[row].medium;
            airs[slot + 1u].eye = vec4<f32>(row_eye(row), atmospheres[row].layers.aerial_extra_density);
            hash = row_hash(row, PLACE_WORDS, MEDIUM_WORDS);
        } else {
            airs[slot + 1u].medium.enabled = 0u;
        }
        // An emptied slot keeps its tables and their hash.
        let build = hash != 0u && hash != plan.air_hashes[slot];
        if build { plan.air_hashes[slot] = hash; }
        for (var table = 0u; table < 2u; table++) {
            plan.args[7u + slot * 2u + table] = select(vec4<u32>(0u), resolve_input.groups[table], build);
        }
    }
}

fn atmosphere_active() -> bool {
    return frame.planet.w > 0.5;
}

// The shared integrators, bound to this pass's LUTs.
fn sun_transmittance(r: f32, mu_s: f32) -> vec3<f32> {
    return sky_sun_transmittance_lut(frame.params, transmittance_lut, lut_sampler, r, mu_s);
}

fn integrate(sun: vec3<f32>, o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32, steps: f32) -> Scattering {
    return sky_integrate(frame.params, sun, transmittance_lut, multi_scattering_lut,
        lut_sampler, o, d, t0, t1, steps, true);
}

@compute @workgroup_size(8, 8)
fn transmittance_lut_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    if lut_air.medium.enabled == 0u || any(vec2<f32>(id.xy) >= TRANSMITTANCE_SIZE) { return; }
    let p = lut_air.medium;
    let uv = (vec2<f32>(id.xy) + 0.5) / TRANSMITTANCE_SIZE;
    let r_mu = transmittance_r_mu(p, uv);
    let o = vec3<f32>(0.0, r_mu.x, 0.0);
    let d = vec3<f32>(sqrt(max(1.0 - r_mu.y * r_mu.y, 0.0)), r_mu.y, 0.0);
    let length_top = max(ray_sphere(o, d, p.top_radius).y, 0.0);
    let steps = 40.0;
    let dt = length_top / steps;
    var depth = vec3<f32>(0.0);
    for (var i = 0.0; i < steps; i += 1.0) {
        let x = o + d * (i + 0.5) * dt;
        depth += medium_at(p, length(x) - p.bottom_radius).extinction * dt;
    }
    textureStore(transmittance_out, vec2<i32>(id.xy), vec4<f32>(exp(-depth), 1.0));
}

// Second-order scattering transfer (Hillaire's psi_ms): the light reaching
// a point after any number of isotropic bounces, for a unit sun.
@compute @workgroup_size(8, 8)
fn multi_scattering_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    if lut_air.medium.enabled == 0u || any(vec2<f32>(id.xy) >= vec2<f32>(MULTI_SCATTERING_SIZE)) { return; }
    let p = lut_air.medium;
    let uv = (vec2<f32>(id.xy) + 0.5) / MULTI_SCATTERING_SIZE;
    let mu_s = uv.x * 2.0 - 1.0;
    let r = p.bottom_radius + clamp(uv.y, 0.002, 0.998) * (p.top_radius - p.bottom_radius);
    let o = vec3<f32>(0.0, r, 0.0);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_s * mu_s, 0.0)), mu_s, 0.0);
    let directions = 64u;
    var second = vec3<f32>(0.0);
    var transfer = vec3<f32>(0.0);
    for (var n = 0u; n < directions; n++) {
        // Fibonacci sphere.
        let z = 1.0 - (f32(n) + 0.5) * 2.0 / f32(directions);
        let a = f32(n) * 2.39996323;
        let s = sqrt(max(1.0 - z * z, 0.0));
        let d = vec3<f32>(s * cos(a), z, s * sin(a));
        let ground = ray_sphere(o, d, p.bottom_radius);
        let top = ray_sphere(o, d, p.top_radius);
        var t_max = max(top.y, 0.0);
        let hit = ground.x > 0.0;
        if hit { t_max = ground.x; }
        let steps = 20.0;
        let dt = t_max / steps;
        var throughput = vec3<f32>(1.0);
        var light = vec3<f32>(0.0);
        var bounce = vec3<f32>(0.0);
        for (var i = 0.0; i < steps; i += 1.0) {
            let x = o + d * (i + 0.5) * dt;
            let rx = length(x);
            let m = medium_at(p, rx - p.bottom_radius);
            let step_t = exp(-m.extinction * dt);
            let integral = (vec3<f32>(1.0) - step_t) / max(m.extinction, vec3<f32>(1e-7));
            let lit = sky_sun_transmittance_lut(p, transmittance_lut, lut_sampler, rx, dot(x / rx, sun));
            light += throughput * m.scattering * lit / (4.0 * SKY_PI) * integral;
            bounce += throughput * m.scattering * integral;
            throughput *= step_t;
        }
        if hit {
            let x = o + d * t_max;
            let n_ground = normalize(x);
            let lit = sky_sun_transmittance_lut(p, transmittance_lut, lut_sampler, p.bottom_radius, dot(n_ground, sun));
            light += throughput * lit * max(dot(n_ground, sun), 0.0) * p.ground_albedo / SKY_PI;
        }
        // Uniform phase over the sphere: each direction weighs 1 / count.
        second += light / f32(directions);
        transfer += bounce / f32(directions);
    }
    let psi = second / max(vec3<f32>(1.0) - transfer, vec3<f32>(1e-3));
    textureStore(multi_scattering_out, vec2<i32>(id.xy), vec4<f32>(psi, 1.0));
}

// The sky's radiance along `d` from `o` (planet-relative, inside the air)
// for a unit sun towards `sun`: the air's scattering and, where `d` meets
// the planet's analytic ground (where no geometry draws it), the
// Lambertian ground lit by the sun, through the air. The sky-view LUT and
// the radiance table are both this, so a ray's sky is the drawn sky.
fn sky_along(o: vec3<f32>, d: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let p = frame.params;
    let segment = sky_segment(p, o, d, true);
    if segment.y <= segment.x { return vec3<f32>(0.0); }
    let s = integrate(sun, o, d, segment.x, segment.y, 32.0);
    var radiance = s.radiance;
    if segment.z > 0.5 {
        let n = normalize(o + d * segment.y);
        let mu_s = dot(n, sun);
        radiance += s.transmittance * sun_transmittance(p.bottom_radius, mu_s)
            * max(mu_s, 0.0) * p.ground_albedo / SKY_PI;
    }
    return radiance;
}

@compute @workgroup_size(8, 8)
fn sky_view_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    if !atmosphere_active() || any(vec2<f32>(id.xy) >= SKY_VIEW_SIZE) { return; }
    let p = frame.params;
    let eye = frame.eye.xyz;
    let r = length(eye);
    let uv = (vec2<f32>(id.xy) + 0.5) / SKY_VIEW_SIZE;
    let angles = sky_view_angles(p, r, uv);
    let basis = sky_view_basis(eye / r, frame.sun.xyz);
    let d = basis * vec3<f32>(sin(angles.x) * cos(angles.y), cos(angles.x), sin(angles.x) * sin(angles.y));
    var radiance = vec3<f32>(0.0);
    for (var i = 0u; i < frame.directional_light_count.x; i++) {
        let base = i * 3u;
        radiance += sky_along(eye, d, frame.directional_lights[base].xyz)
            * frame.directional_lights[base + 1u].rgb;
    }
    textureStore(sky_view_out, vec2<i32>(id.xy), vec4<f32>(radiance, 1.0));
}

// The sky's radiance table (`SKY_RADIANCE_*` in frame_sky.wgsl): a lane a
// texel of an entry's map, an entry a slice; the sky along the texel's
// direction (`sky_along`) at the entry's radius for a unit sun at its
// cosine. It depends on the medium alone.
@compute @workgroup_size(8, 8, 1)
fn sky_radiance_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    if !atmosphere_active() || id.x >= SKY_RADIANCE_AZIMUTH || id.y >= SKY_RADIANCE_ZENITH { return; }
    let p = frame.params;
    let r = sky_table_row_radius(p, id.z / SKY_TABLE_MU);
    let mu_s = sky_table_column_mu(id.z % SKY_TABLE_MU);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_s * mu_s, 0.0)), mu_s, 0.0);
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(f32(SKY_RADIANCE_AZIMUTH), f32(SKY_RADIANCE_ZENITH));
    let d = sky_radiance_direction(p, r, uv);
    textureStore(sky_radiance_out, vec3<i32>(id), vec4<f32>(sky_along(vec3<f32>(0.0, r, 0.0), d, sun), 1.0));
}

// What a slice's own step of the column scatters toward the eye, and lets through.
struct AerialStep {
    radiance: vec3<f32>,
    transmittance: vec3<f32>,
}
var<workgroup> aerial_steps: array<AerialStep, 32>;

// Aerial perspective: per froxel column, summed in-scattered radiance from
// all directional lights and mean transmittance to each slice's distance. A
// workgroup is a column and a lane a slice: each integrates its own step, then
// joins the steps before it, instead of one lane walking the column's 128
// samples while the rest of the GPU waits for it.
@compute @workgroup_size(32)
fn aerial_kernel(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) k: u32) {
    // No early return: the barrier below needs uniform control flow.
    let draws = atmosphere_active() && all(vec2<f32>(id.xy) < vec2<f32>(AERIAL_SLICES));
    let camera = cameras[0];
    let uv = (vec2<f32>(id.xy) + 0.5) / AERIAL_SLICES;
    let d = normalize(sky_view_ray(camera.view, camera.proj, vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0)));
    let eye = frame.eye.xyz;
    let range = frame.sun_illuminance.w;
    // Geometry the volume is sampled for may lie below the analytic ground.
    let segment = sky_segment(frame.params, eye, d, false);
    let air = sky_aerial_air(frame.params, layers.params.aerial_extra_density);
    var own = AerialStep(vec3<f32>(0.0), vec3<f32>(1.0));
    if draws {
        var t_prev = 0.0;
        if k > 0u { t_prev = aerial_distance((f32(k - 1u) + 0.5) / AERIAL_SLICES, range); }
        let t = aerial_distance((f32(k) + 0.5) / AERIAL_SLICES, range);
        // Only the part of [t_prev, t] inside the atmosphere scatters.
        // Nothing of the air nearer than the start distance counts.
        let start = layers.params.aerial_start_km;
        let a = clamp(max(t_prev, start), segment.x, max(segment.y, segment.x));
        let b = clamp(max(t, start), segment.x, max(segment.y, segment.x));
        if b > a {
            for (var i = 0u; i < frame.directional_light_count.x; i++) {
                let base = i * 3u;
                let s = sky_integrate(air, frame.directional_lights[base].xyz, transmittance_lut,
                    multi_scattering_lut, lut_sampler, eye, d, a, b, 4.0, true);
                // The sun's single scattering is shadowed by the clouds over the
                // step's middle (camera-relative metres); without a shadow map, 1.
                var lit = 1.0;
                if i == 0u {
                    lit = sun_transmittance_high(d * ((a + b) * 500.0));
                }
                own.radiance += s.radiance * frame.directional_lights[base + 1u].rgb * lit;
                if i == 0u { own.transmittance = s.transmittance; }
            }
        }
    }
    aerial_steps[k] = own;
    workgroupBarrier();
    if !draws { return; }
    var radiance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    for (var j = 0u; j <= k; j++) {
        let part = aerial_steps[j];
        radiance += throughput * part.radiance;
        throughput *= part.transmittance;
    }
    let mean = dot(throughput, vec3<f32>(1.0 / 3.0));
    textureStore(aerial_out, vec3<i32>(vec2<i32>(id.xy), i32(k)), vec4<f32>(radiance, mean));
    textureStore(aerial_transmittance_out, vec3<i32>(vec2<i32>(id.xy), i32(k)), vec4<f32>(throughput, 1.0));
}

// Sky irradiance (diffuse ambient) projected onto L2 spherical harmonics
// from the sky-view LUT, convolved with the cosine lobe and divided by pi.
var<workgroup> partial: array<array<vec3<f32>, 9>, 64>;

fn sky_radiance(d: vec3<f32>) -> vec3<f32> {
    let r = length(frame.eye.xyz);
    let angles = sky_view_direction_angles(frame, d);
    let uv = sky_view_uv(frame.params, r, angles.x, angles.y);
    return textureSampleLevel(sky_view_lut, lut_sampler, uv, 0.0).rgb;
}

@compute @workgroup_size(64)
fn irradiance_kernel(@builtin(local_invocation_index) li: u32) {
    // No early return: the barrier below needs uniform control flow.
    let samples = 16u;
    let total = 64u * samples;
    var sh: array<vec3<f32>, 9>;
    for (var c = 0u; c < 9u; c++) { sh[c] = vec3<f32>(0.0); }
    for (var s = 0u; s < samples; s++) {
        let n = li * samples + s;
        let z = 1.0 - (f32(n) + 0.5) * 2.0 / f32(total);
        let a = f32(n) * 2.39996323;
        let q = sqrt(max(1.0 - z * z, 0.0));
        let d = vec3<f32>(q * cos(a), z, q * sin(a));
        let l = sky_radiance(d);
        sh[0] += l * 0.282095;
        sh[1] += l * 0.488603 * d.y;
        sh[2] += l * 0.488603 * d.z;
        sh[3] += l * 0.488603 * d.x;
        sh[4] += l * 1.092548 * d.x * d.y;
        sh[5] += l * 1.092548 * d.y * d.z;
        sh[6] += l * 0.315392 * (3.0 * d.z * d.z - 1.0);
        sh[7] += l * 1.092548 * d.x * d.z;
        sh[8] += l * 0.546274 * (d.x * d.x - d.y * d.y);
    }
    partial[li] = sh;
    workgroupBarrier();
    if li != 0u || !atmosphere_active() { return; }
    let weight = 4.0 * SKY_PI / f32(total);
    // Cosine-lobe convolution (Ramamoorthi & Hanrahan), then / pi.
    let band = array<f32, 9>(1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25);
    for (var c = 0u; c < 9u; c++) {
        var sum = vec3<f32>(0.0);
        for (var t = 0u; t < 64u; t++) { sum += partial[t][c]; }
        frame.irradiance[c] = vec4<f32>(sum * weight * band[c], 0.0);
    }
}

// The sky's irradiance table (`SKY_TABLE_*` in frame_sky.wgsl): one
// workgroup an entry, its 64 lanes four directions each of a Fibonacci
// sphere read from the entry's radiance map (`sky_radiance_kernel`), so
// the irradiance is the integral of the radiance a ray takes; projected on
// L2 harmonics, cosine-convolved, divided by pi.
var<workgroup> table_partial: array<array<vec3<f32>, 6>, 64>;

@compute @workgroup_size(64)
fn sky_table_kernel(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let entry = wg.x;
    let p = frame.params;
    let r = sky_table_row_radius(p, entry / SKY_TABLE_MU);
    let per_lane = 4u;
    let total = 64u * per_lane;
    var sh = array<vec3<f32>, 6>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if atmosphere_active() {
        for (var k = 0u; k < per_lane; k++) {
            let n = li * per_lane + k;
            let zc = 1.0 - (f32(n) + 0.5) * 2.0 / f32(total);
            let a = f32(n) * 2.39996323;
            let q = sqrt(max(1.0 - zc * zc, 0.0));
            // y is up: the sphere's axis.
            let d = vec3<f32>(q * cos(a), zc, q * sin(a));
            // A sky that returns black towards the ground gives no light
            // from there to a surface either: the irradiance is the
            // integral of what a ray takes (`sky_radiance_eval`). The table's
            // local up is y.
            var l = textureSampleLevel(sky_radiance_lut, lut_sampler,
                sky_radiance_uvw(p, r, d, f32(entry)), 0.0).rgb;
            if frame.directional_light_count.z != 0u && hits_ground(p, r, d.y) {
                l = vec3<f32>(0.0);
            }
            sh[0] += l * 0.282095;
            sh[1] += l * 0.488603 * d.y;
            sh[2] += l * 0.488603 * d.x;
            sh[3] += l * 1.092548 * d.x * d.y;
            sh[4] += l * 0.315392 * (3.0 * d.z * d.z - 1.0);
            sh[5] += l * 0.546274 * (d.x * d.x - d.y * d.y);
        }
    }
    table_partial[li] = sh;
    workgroupBarrier();
    if li != 0u { return; }
    let weight = 4.0 * SKY_PI / f32(total);
    let band = array<f32, 6>(1.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25);
    for (var c = 0u; c < 6u; c++) {
        var sum = vec3<f32>(0.0);
        for (var t = 0u; t < 64u; t++) { sum += table_partial[t][c]; }
        sky_table_out[entry * SKY_TABLE_COEFFS + c] = vec4<f32>(sum * weight * band[c], 0.0);
    }
}
