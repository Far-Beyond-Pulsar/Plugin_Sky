// The sky's own layers beside the frame's sky (`frame_sky.wgsl` in
// `helio-frame-api`: the medium, the sky table, the suns): its clouds, the
// planet's weather, its night sky and its panorama, and where the wind has
// carried the clouds. The sky's resolve kernel writes them with the frame's
// medium from the same atmosphere row (`AtmosphereRow`: the medium, then
// these); only the sky's passes read them (`helio_pass_sky::SKY_LAYERS`,
// `//!use sky_layers`), from a binding named `layers`. The functions here read
// that binding and take no copy of it: a decks' table that a function gets by
// value and reads by index is copied to slow memory for each pixel.

// One more deck of clouds (`helio_pass_sky::CloudDeck`), over or under the cloud
// layer: another substance that condenses at another height. Its weather and
// the sizes of its cells and groups are the layer's. None where `top` is not
// over `bottom`.
struct CloudDeck {
    // Above the surface (km).
    bottom: f32,
    top: f32,
    coverage: f32,
    kind: f32,
    albedo: vec3<f32>,
    extinction: f32,
    shape_scale: f32,
    erosion: f32,
    pad0: f32,
    pad1: f32,
}

// The most decks beside the layer.
const CLOUD_MORE_DECKS: u32 = 3u;

struct SkyLayers {
    cloud_decks: array<CloudDeck, CLOUD_MORE_DECKS>,
    // The cloud layer (`CloudLayer`): band above the surface (km), mean
    // coverage and form, extinction (per km), cumulus group / billow /
    // wisp sizes (km), wind (world m/s), albedo, erosion; then the planet's
    // weather (`PlanetWeather`): the pole, the circulation's strength and
    // cells, the synoptic systems' size (km) and storminess, the
    // mesoscale's size (km), the cirrus' amount and height (km), the
    // weather's evolution (time lapse) and seed; the representation.
    cloud_bottom: f32,
    cloud_top: f32,
    cloud_coverage: f32,
    cloud_type: f32,
    cloud_extinction: f32,
    cloud_weather_scale: f32,
    cloud_shape_scale: f32,
    cloud_detail_scale: f32,
    cloud_wind: vec3<f32>,
    clouds_enabled: u32,
    cloud_albedo: vec3<f32>,
    cloud_erosion: f32,
    cloud_pole: vec3<f32>,
    cloud_circulation: f32,
    cloud_circulation_cells: f32,
    cloud_synoptic_scale: f32,
    cloud_storminess: f32,
    cloud_mesoscale_scale: f32,
    cloud_cirrus: f32,
    cloud_cirrus_height: f32,
    cloud_evolution: f32,
    cloud_seed: u32,
    // How the clouds are drawn: 0 smooth, otherwise voxels of this side
    // (km), filled from density `cloud_voxel_fill`.
    cloud_voxel_size: f32,
    cloud_voxel_fill: f32,
    // The night sky's light on the clouds (linear radiance of the airglow
    // and starlight fill) and the stops brighter a celestial body lights them
    // in the dark than its authored light does (`night.rs`).
    night_cloud_light: f32,
    cloud_moon_boost: f32,
    night_sky_enabled: u32,
    star_count: f32,
    star_brightness: f32,
    star_twinkle_fraction: f32,
    star_twinkle_speed: f32,
    star_seed: u32,
    shooting_stars_enabled: u32,
    shooting_star_rate: f32,
    shooting_star_speed: f32,
    shooting_star_length: f32,
    sky_texture_source: u32,
    sky_texture_intensity: f32,
    sky_texture_opacity: f32,
    sky_texture_yaw: f32,
    sky_texture_pitch: f32,
    sky_texture_roll: f32,
    // Aerial perspective's density over the air's own, less one (0: as the
    // air is).
    aerial_extra_density: f32,
    // How far from the eye (km) aerial perspective begins; nearer is clear.
    aerial_start_km: f32,
    // The clouds keep their own wind (`cloud_wind_of`).
    cloud_own_wind: u32,
    // The coordinate-space slot it is in (0: the world).
    space: u32,
    // One-based scene light-list row (`row + 1`) of the sky's sun (`0` = brightest default).
    sun_light: u32,
    // How the night sky (stars, shooting stars, panorama) is turned in the
    // world (`sky_orientation`). From here to the row's end is outside its
    // hash: nothing `resolve` gates is built from these words.
    sky_yaw: f32,
    sky_pitch: f32,
    sky_roll: f32,
    // How shooting stars are drawn (0 meteor, 1 star), and the star style's
    // flare, train, afterglow and white-hot tint.
    shooting_star_style: u32,
    shooting_star_flare: f32,
    shooting_star_trail: f32,
    shooting_star_afterglow: f32,
    shooting_star_heat: f32,
    // Lines joining the stars (`constellation_radiance`).
    constellation_lines_enabled: u32,
    constellation_brightness: f32,
    constellation_reach: f32,
    constellation_selectivity: f32,
    // Non-zero: the clouds publish no shadow (`cloud_shadow_resolve`).
    clouds_unshaded_sun: u32,
    // Non-zero: a ray that misses towards the ground returns black
    // (`SkyFrame.directional_light_count.z`).
    miss_ground_black: u32,
    night_pad2: f32,
    // The planet's turn in the world, a unit quaternion; all zeros: none.
    planet_turn: vec4<f32>,
}

// The air aerial perspective looks through: `air` with its scattering and
// absorption scaled by `1 + extra` (`SkyLayers::aerial_extra_density`). The
// sky, the sun's colour and the ambient light keep the air as it is.
fn sky_aerial_air(air: SkyMedium, extra: f32) -> SkyMedium {
    let k = max(1.0 + extra, 0.0);
    var out = air;
    out.rayleigh_scattering *= k;
    out.mie_scattering *= k;
    out.mie_absorption *= k;
    out.ozone_absorption *= k;
    return out;
}

// An atmosphere row as the sky's component stores it: the frame's medium,
// then the sky's own parameters.
struct AtmosphereRow {
    medium: SkyMedium,
    layers: SkyLayers,
}

struct SkyLayersFrame {
    params: SkyLayers,
    // Where the wind has carried the clouds: offsets of the cumulus groups,
    // the mesoscale, billow and wisp noise in their own texture coordinates
    // (`resolve` integrates the wind each frame, wrapped to the noise's
    // period; the mesoscale's two lookups' in their own turned
    // coordinates). `cloud_groups_offset.w`: the planet's weather's phase in
    // its period (0..1, WEATHER_PERIOD_S). `cloud_meso_fine_offset.w`: how far
    // the weather that a game simulates is from its map's earlier time to the
    // later one (0..1). Other w unused.
    cloud_groups_offset: vec4<f32>,
    cloud_meso_offset: vec4<f32>,
    cloud_meso_fine_offset: vec4<f32>,
    cloud_shape_offset: vec4<f32>,
    cloud_detail_offset: vec4<f32>,
    // The same of each deck's billows and wisps.
    cloud_deck_shape_offsets: array<vec4<f32>, CLOUD_MORE_DECKS>,
    cloud_deck_detail_offsets: array<vec4<f32>, CLOUD_MORE_DECKS>,
    // x: how dark the lights leave the sky, 0 in daylight to 1 in the dark
    // (`resolve` folds every directional light into it, once a frame): the
    // stars, the panorama and the clouds' night light fade by it. y: how much
    // of the clouds shows: 1, but falling to 0 as another planet's air comes
    // to look as large from space, where the two change places. zw unused.
    night: vec4<f32>,
    // How far the wind has carried the clouds since the game last said where
    // they are (km); w: when that was, 0 never (`cloud_changes.wgsl`).
    cloud_since: vec4<f32>,
    // A world direction in the turned night sky (the stars and meteors), and
    // in the panorama, which has its own orientation within that sky.
    // `resolve` builds both once a frame.
    night_from_world: mat3x3<f32>,
    panorama_from_world: mat3x3<f32>,
}

// An orientation in the world (radians): yaw about Y, then pitch about X,
// then roll about Z (`sky_texture::rotation` is the CPU twin).
fn sky_orientation(yaw: f32, pitch: f32, roll: f32) -> mat3x3<f32> {
    let cy = cos(yaw);
    let sy = sin(yaw);
    let cx = cos(pitch);
    let sx = sin(pitch);
    let cz = cos(roll);
    let sz = sin(roll);
    let ry = mat3x3<f32>(vec3<f32>(cy, 0.0, -sy), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(sy, 0.0, cy));
    let rx = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, cx, sx), vec3<f32>(0.0, -sx, cx));
    let rz = mat3x3<f32>(vec3<f32>(cz, sz, 0.0), vec3<f32>(-sz, cz, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    return ry * rx * rz;
}

// How much the scene's directional lights light the day: each light's
// luminance, scaled by how far above the horizon it stands (the weight rises
// from SKY_HORIZON_FADE.x to .y of its elevation's sine), summed over all of
// them. The sun (~2) is daylight; a dim moon light (0.025) is not, whether or
// not it is up. Light below the horizon contributes nothing. `night.rs` is its
// CPU twin.
const SKY_LUMINANCE = vec3<f32>(0.2126, 0.7152, 0.0722);
const SKY_HORIZON_FADE = vec2<f32>(-0.05, 0.15);
// 1 when `daylight` leaves the sky dark (below SKY_DARK_RANGE.x), 0 in full
// daylight (above .y), a smooth twilight between.
const SKY_DARK_RANGE = vec2<f32>(0.05, 0.6);

fn sky_darkness_of(daylight: f32) -> f32 {
    return 1.0 - smoothstep(SKY_DARK_RANGE.x, SKY_DARK_RANGE.y, daylight);
}

// The tint of the night sky's light on the clouds: airglow and starlight, cool.
const CLOUD_NIGHT_TINT = vec3<f32>(0.55, 0.72, 1.0);

// A directional light's emitter words (`DirectionalLight::disk`: angular
// radius, brightness, kind, enabled): the kinds of disk a light draws in the
// sky as a body of its own (the moon), as the lights' own flare code writes them.
const SOLID_EMITTER_DISK: u32 = 253u;
const TEXTURED_EMITTER_DISK: u32 = 254u;

// Whether a light is a celestial body: it draws its own disk in the sky, so
// the sun's disk is not drawn for it, and the clouds light it by the night's
// eye (`cloud_moon_boost`).
fn sky_is_celestial(emitter: vec4<f32>) -> bool {
    let kind = u32(emitter.z);
    return emitter.w > 0.5 && (kind == SOLID_EMITTER_DISK || kind == TEXTURED_EMITTER_DISK);
}

// What `resolve` decided for the frame, on the GPU, where the row is read: the
// kernels that only need to run when the authored atmosphere changed are
// dispatched indirectly with arguments of zero groups otherwise, and the
// planet weather's bake reads `rebuilt` to take its whole map or a slice.
// Nothing reads it back on the CPU.
struct SkyPlan {
    // Hash of the atmosphere row `resolve` last found, but for how its night
    // sky is turned (never 0; 0: none yet,
    // so the next row found counts as changed). Where its planet is does not
    // count: nothing here is built from it.
    row_hash: u32,
    // 1 on the frame the row's hash differs from `row_hash`'s.
    rebuilt: u32,
    // Hash of what the sky view (and the irradiance from it) is built from:
    // the row, the directional lights and the eye (never 0; 0: none yet).
    view_hash: u32,
    // One-based row of the atmosphere the frame's sky is (0: none yet).
    row: u32,
    // Hashes of the other atmospheres' media, by slot (`SkyAir`s 1 on).
    air_hashes: array<u32, 4>,
    // Indirect dispatch arguments (x, y, z, unused), by `SKY_PLAN_*` slot
    // (atmosphere.rs): the tables built from the row's parameters alone, the
    // planet weather's bake, the sky view and its irradiance, then each other
    // atmosphere's transmittance and multiple scattering.
    args: array<vec4<u32>, 15>,
}

// The frame's atmospheres: the one the frame's sky is (`SkyFrame`: tables,
// clouds, aerial volume), then the others in sight, farthest first, which the
// composite marches as shells over the pixels they cover.
const SKY_AIRS: u32 = 5u;

// One of them, 256 bytes so each is a binding of its own; the medium's
// `enabled` is 0 where there is none.
struct SkyAir {
    medium: SkyMedium,
    // The camera relative to the planet's centre (km); w: the row's
    // `aerial_extra_density`.
    eye: vec4<f32>,
    pad: array<vec4<f32>, 8>,
}

// `own` with the night sky of `night`: the stars, shooting stars,
// constellations and panorama belong to the level, not to a planet's air.
fn sky_layers_with_night(own: SkyLayers, night: SkyLayers) -> SkyLayers {
    var out = own;
    out.night_sky_enabled = night.night_sky_enabled;
    out.star_count = night.star_count;
    out.star_brightness = night.star_brightness;
    out.star_twinkle_fraction = night.star_twinkle_fraction;
    out.star_twinkle_speed = night.star_twinkle_speed;
    out.star_seed = night.star_seed;
    out.shooting_stars_enabled = night.shooting_stars_enabled;
    out.shooting_star_rate = night.shooting_star_rate;
    out.shooting_star_speed = night.shooting_star_speed;
    out.shooting_star_length = night.shooting_star_length;
    out.sky_texture_source = night.sky_texture_source;
    out.sky_texture_intensity = night.sky_texture_intensity;
    out.sky_texture_opacity = night.sky_texture_opacity;
    out.sky_texture_yaw = night.sky_texture_yaw;
    out.sky_texture_pitch = night.sky_texture_pitch;
    out.sky_texture_roll = night.sky_texture_roll;
    out.sky_yaw = night.sky_yaw;
    out.sky_pitch = night.sky_pitch;
    out.sky_roll = night.sky_roll;
    out.shooting_star_style = night.shooting_star_style;
    out.shooting_star_flare = night.shooting_star_flare;
    out.shooting_star_trail = night.shooting_star_trail;
    out.shooting_star_afterglow = night.shooting_star_afterglow;
    out.shooting_star_heat = night.shooting_star_heat;
    out.constellation_lines_enabled = night.constellation_lines_enabled;
    out.constellation_brightness = night.constellation_brightness;
    out.constellation_reach = night.constellation_reach;
    out.constellation_selectivity = night.constellation_selectivity;
    return out;
}

// What the game took from the sky's clouds or added to them
// (`cloud_changes.wgsl`), as `clouds_common.wgsl` reads it.
const MOST_CLOUD_CHANGES: u32 = 47u;

struct CloudChange {
    // Its middle, on the sphere of the layer's bottom (km from the planet's
    // centre).
    at: vec3<f32>,
    // 1 / its radius squared.
    inverse_square: f32,
    // How much of the clouds in its middle is gone (down to -1), or how much
    // of the clear sky there they fill (up to 1).
    amount: f32,
    // A tower: how much of the clear sky in its middle it fills, up to the top.
    tall: f32,
}

// The list has the changes of whole columns first and the holes from its end
// backwards. A hole is round where it is, and not for all heights: `at` is its
// middle, and `tall` is 1 where it goes on to the next hole as a tube.
struct CloudChanges {
    // A sphere round all changes of columns: its middle and its radius squared.
    around: vec4<f32>,
    // The same round all holes.
    holes_around: vec4<f32>,
    count: u32,
    holes: u32,
    // The least radius of a hole (km).
    narrowest: f32,
    list: array<CloudChange, MOST_CLOUD_CHANGES>,
}

// How far ahead a cloud's droplets send light on average (the mean cosine).
const CLOUD_DROPLETS_AHEAD: f32 = 0.85;

// How much of even light on one side of a closed cloud of optical depth
// `depth` comes out on the other: light turned many times diffuses through it
// (a slab between two sides that give nothing back, its droplets keeping
// `albedo` each time).
fn cloud_lets_through(albedo: vec3<f32>, depth: f32) -> vec3<f32> {
    let turned = (vec3<f32>(1.0) - albedo * CLOUD_DROPLETS_AHEAD) * depth;
    let kept = albedo * (1.0 - CLOUD_DROPLETS_AHEAD) / (vec3<f32>(1.0) - albedo * CLOUD_DROPLETS_AHEAD);
    let decay = sqrt(3.0 * max(vec3<f32>(1.0) - kept, vec3<f32>(1e-4)));
    let a = decay * (2.0 / 3.0);
    let over = exp(min(decay * turned, vec3<f32>(60.0)));
    let one = vec3<f32>(1.0);
    return 4.0 * a / ((one + a) * (one + a) * over - (one - a) * (one - a) / over);
}

// The same for a sun at cosine `mu_s` over it, and `along` the optical depth on
// the sun's way through: all that comes out, turned or not.
fn cloud_lets_sun_through(albedo: vec3<f32>, along: f32, mu_s: f32) -> vec3<f32> {
    let straight = exp(-(vec3<f32>(1.0) - albedo * CLOUD_DROPLETS_AHEAD) * along);
    // Light that falls steeply goes deeper before it turns.
    let steep = 0.75 * mu_s;
    return cloud_lets_through(albedo, along * mu_s) * (0.5 + steep + (0.5 - steep) * straight);
}

// What a step of the air scatters toward the eye under clouds that let the share
// `lit` of the sun through unturned. `clear` is what it scatters under none;
// its middle is at radius `r`, where the sun stands at cosine `mu_s` and the
// air lets `sunlight` of it through. The sun's own light is less by `lit`, the
// air's own less for the clouds too, and the sun's that they turned comes
// besides. That one comes from every way down, the most of it straight down (a
// thick cloud's is 2/3 + its cosine), so the air gets 7/4 of what a level
// surface does.
fn air_under_clouds(air: SkyMedium, r: f32, mu_s: f32, sunlight: vec3<f32>, lit: f32, clear: Scattering) -> vec3<f32> {
    let along = -log(max(lit, 1e-30));
    let albedo = layers.params.cloud_albedo;
    let m = medium_at(air, r - air.bottom_radius);
    let scattered = m.scattering / max(m.extinction, vec3<f32>(1e-7)) * (vec3<f32>(1.0) - clear.transmittance);
    let turned = max(cloud_lets_sun_through(albedo, along, mu_s) - vec3<f32>(lit), vec3<f32>(0.0));
    return (clear.radiance - clear.diffuse) * lit
        + clear.diffuse * cloud_lets_through(albedo, along * mu_s)
        + scattered * turned * sunlight * mu_s * (7.0 / 4.0) / (4.0 * SKY_PI);
}

// Whether the frame draws clouds; `planet` is `SkyFrame.planet` (a function
// taking the whole frame by value fails to link on Adreno drivers).
fn sky_has_clouds(planet: vec4<f32>) -> bool {
    return planet.w > 0.5 && layers.params.clouds_enabled != 0u
        && (layers.params.cloud_cirrus > 0.0 || sky_decks() > 0u);
}

// Whether the sky has deck `deck`: 0 the cloud layer, then `SkyLayers.cloud_decks`.
fn cloud_deck_on(deck: u32) -> bool {
    if deck == 0u {
        return layers.params.cloud_coverage > 0.0 && layers.params.cloud_extinction > 0.0
            && layers.params.cloud_top > layers.params.cloud_bottom;
    }
    let more = layers.params.cloud_decks[deck - 1u];
    return more.coverage > 0.0 && more.extinction > 0.0 && more.top > more.bottom;
}

// How many decks of clouds the sky has.
fn sky_decks() -> u32 {
    var count = 0u;
    for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) { count += u32(cloud_deck_on(k)); }
    return count;
}

// The period the planet's weather evolves over (s): its systems' lives and
// drift repeat after it, so its phase wraps without a seam.
const WEATHER_PERIOD_S: f32 = 2592000.0;

// How far apart, in logits of the cover, the mesoscale's field sets two places
// that differ by its own standard deviation: a bell as a logistic.
const CLOUD_FIELD_LOGITS: f32 = 1.6;

fn cloud_logit(p: f32) -> f32 {
    let q = clamp(p, 1e-3, 1.0 - 1e-3);
    return log(q / (1.0 - q));
}
// The mesoscale's two lookups (`clouds_common.wgsl`): turned apart, the
// second CLOUD_MESO_RATIO times finer, so the noise never repeats in their
// sum.
const CLOUD_MESO_TURN_A: mat3x3<f32> = mat3x3<f32>(0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64);
const CLOUD_MESO_TURN_B: mat3x3<f32> = mat3x3<f32>(0.64, -0.6, 0.48, 0.48, 0.8, 0.36, -0.6, 0.0, 0.8);
const CLOUD_MESO_RATIO: f32 = 1.618034;
// The wisps' volume spans this many detail scales, so its repeat holds
// 8^3 of the widest wisps.
const CLOUD_DETAIL_TILE: f32 = 4.0;
// The size of a deck's wisps (km): to its billows as the layer's are to its own.
fn cloud_deck_wisps(deck: CloudDeck) -> f32 {
    return layers.params.cloud_detail_scale * deck.shape_scale / max(layers.params.cloud_shape_scale, 1e-3);
}

// How the groups', the billows' and the wisps' volumes are turned from the
// layer: seen from above, a volume lying along it shows as rows of the same
// clouds, and one of few cells as a weave over their tops.
const CLOUD_TURN: mat3x3<f32> = CLOUD_MESO_TURN_B;

// A camera below the planet's ground, in a deep valley or a cave, sees the sky
// as from the ground over it: from under the sphere no ray meets the ground,
// and the sky under the horizon would be what lies behind the planet. A few
// steps of a float over the sphere, so that the point is outside it.
fn sky_eye(p: SkyMedium, eye: vec3<f32>) -> vec3<f32> {
    let r = length(eye);
    let ground = p.bottom_radius * (1.0 + 4e-7);
    if r >= ground || r <= 0.0 { return eye; }
    return eye * (ground / r);
}

// Whether the planet's ground of radius `ground` lies on the ray from `o`
// along `d`: for a point below it (`sky_eye`), under its level.
fn sky_meets_ground(ground: f32, o: vec3<f32>, d: vec3<f32>) -> bool {
    if length(o) <= ground { return dot(o, d) < 0.0; }
    return ray_sphere(o, d, ground).x > 0.0;
}
