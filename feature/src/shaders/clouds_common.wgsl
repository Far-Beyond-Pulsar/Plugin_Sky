// The atmosphere's cloud layer (`CloudLayer`): a band of altitudes over the
// planet's surface where the weather gathers clouds, billows shape them and
// wisps erode their edges (after Schneider's Nubis, Horizon Zero Dawn), lit
// by the sun through the air (`cloud_light.wgsl`), and a sheet of cirrus
// above it. Needs the `atmosphere` snippet and bindings named `layers`
// (`sky_layers.wgsl`), `cloud_planet_weather` (texture_cube_array<f32>,
// `cloud_planet_weather.wgsl`'s maps), `cloud_weather`, `cloud_shape`,
// `cloud_detail` (texture_3d<f32>, the noise `cloud_noise.wgsl` builds),
// `cloud_noise_sampler` (linear, repeating, mipmapped) and `cloud_changes`
// (`CloudChanges`). Positions are kilometres relative to the planet's centre,
// like the atmosphere's.
//
// The cover is the weather at four scales: the planet's (its circulation
// and synoptic systems, the map), the mesoscale cells, the cumulus groups,
// then the billows. Each scale below the planet's is a tiling noise volume
// whose mips keep the spread of the values under them (a mean and a
// standard deviation per channel), so the share of sky the weather covers
// holds at any distance: a footprint wider than the noise's features covers
// the probability of a cloud there instead of a guess, from the ground to
// orbit.
//
// A volume tiles, and a level is a flat slice of it: over and over the same
// clouds. A planet is a round one: where its ground lies along a volume it
// cuts the same clouds in rings. So the volumes are turned (`CLOUD_TURN`), and
// the slice waves up and down through them (`cloud_wave`): what is a tile away
// lies at another height of the volume, which holds other clouds. It costs no
// lookup.
//
// Voxel clouds (`CloudRepresentation::Voxels`) read the same density at
// the centres of cubic cells on a lattice fixed to the planet, each cell
// filled or empty by it: everything that reads the density (the trace, the
// shadow map, the sun's visibility, the fog's shafts) sees the same blocks.

// Texels along each side of the noise volumes.
const CLOUD_WEATHER_TEXELS: f32 = 64.0;
const CLOUD_SHAPE_TEXELS: f32 = 128.0;
const CLOUD_DETAIL_TEXELS: f32 = 32.0;
// How far the weather's regimes move the form away from the layer's.
const CLOUD_REGIME_SPAN: f32 = 0.9;
// The mesoscale's share of the local field (the groups' is the rest), on a
// planet a few of its cells round: on one smaller than its cells the
// mesoscale fades out (the whole planet would sit in one cell, its cover
// shifted everywhere alike). And the cells' share of the mesoscale (the
// rest is fractal noise).
const CLOUD_MESO_SHARE: f32 = 0.6;
const CLOUD_CELLS_SHARE: f32 = 0.65;
// The weather volume's channels over the whole of it: mean and standard
// deviation of its fractal noise (xy) and of its cells (zw). Not its last mip,
// which eight bits round a little apart on each card (a half is between two of
// them), and the cover is steep in the mean: 1% of the sky. `weather.rs` has its
// twin and holds it to the texels.
const CLOUD_FIELD: vec4<f32> = vec4<f32>(0.5, 0.0919, 0.5189, 0.1356);
// The cover's edge, in standard deviations of the local field.
const CLOUD_EDGE: f32 = 0.55;
// The logit of the weather's probability of a cloud that the first billow
// needs (x), and that half of the sky needs to be hidden (y).
const CLOUD_LEAST_LOGIT: vec2<f32> = vec2<f32>(-0.62, 0.2);
// How much of the height that clouds of their form reach one stands in.
const CLOUD_STANDING: f32 = 0.7;
// The cirrus sheet's optical depth at full cover, straight through, and
// how far its streaks stretch along the jets.
const CLOUD_CIRRUS_DEPTH: f32 = 0.7;
const CLOUD_CIRRUS_STRETCH: f32 = 6.0;
const CLOUD_TAU: f32 = 6.2831853;
// The slope of the waves the noise is read along (root mean square). The
// mesoscale and the groups are read over the ground alone, so a steep one only
// narrows them. It leans the billows, so theirs is gentler.
const CLOUD_MESO_SLOPE: f32 = 0.5;
const CLOUD_GROUPS_SLOPE: f32 = 0.8;
const CLOUD_BILLOWS_SLOPE: f32 = 0.35;
// The mesoscale's three waves, in waves across its volume: long enough to
// rise by a third of it.
const CLOUD_MESO_WAVES: f32 = 0.23;
// The most of the planet's radius that waves of slope 1 reach: on a planet
// smaller than they are they would turn the noise inside out.
const CLOUD_WAVES_LIMIT: f32 = 0.2;
// The billows' three waves, in waves across the mesoscale's volume along each
// of its axes: whole numbers, as it repeats. The groups' are one along each.
const CLOUD_BILLOWS_WAVES: mat3x3<f32> = mat3x3<f32>(1.0, 2.0, 0.0, 1.0, -1.0, 1.0, 1.0, 0.0, -2.0);

// The layer's parameters as the density reads them, gathered once per
// invocation (the frame is too large to pass to every density sample).
struct CloudLayerParams {
    // Which of the sky's decks this is: 0 the layer, then `SkyLayers.cloud_decks`.
    deck: u32,
    // Whether there is another deck.
    among: bool,
    // The light grid's levels that hold it: the first, and how many.
    grid_first: f32,
    grid_levels: f32,
    // The radius of the sphere the light grid's map is laid on: the layer's bottom.
    map_radius: f32,
    // Radii of the planet, the layer's bottom and top (km); 1 / thickness.
    planet_radius: f32,
    inner: f32,
    outer: f32,
    inv_thickness: f32,
    // The mean coverage's logit, and whether the layer has any cover.
    coverage: f32,
    covered: bool,
    kind: f32,
    extinction: f32,
    erosion: f32,
    inv_groups: f32,
    inv_meso: f32,
    inv_shape: f32,
    inv_detail: f32,
    // The mesoscale's and the groups' shares of the local field.
    meso_share: f32,
    groups_share: f32,
    // Noise texels per kilometre of each scale, for mips from footprints.
    groups_texels: f32,
    meso_texels: f32,
    shape_texels: f32,
    detail_texels: f32,
    // The billows' waves: cycles from planet-relative km, and their heights (km
    // over the planet's radius). The mesoscale's and the groups' heights.
    billows_waves: mat3x3<f32>,
    billows_waves_offset: vec3<f32>,
    billows_heights: vec3<f32>,
    meso_height: f32,
    groups_height: f32,
    groups_offset: vec3<f32>,
    meso_offset: vec3<f32>,
    meso_fine_offset: vec3<f32>,
    shape_offset: vec3<f32>,
    detail_offset: vec3<f32>,
    albedo: vec3<f32>,
    // The cirrus: its sheet's radius, amount and the jets' axis.
    cirrus_radius: f32,
    cirrus: f32,
    pole: vec3<f32>,
    // Voxel cells' side (km; 0: smooth) and the density they fill from.
    voxel: f32,
    fill: f32,
    // The night sky's fill the clouds are lit with (linear radiance, already
    // scaled by the darkness: zero by day) and the factor a celestial body's
    // light is scaled by (one by day).
    night_fill: vec3<f32>,
    moon_gain: f32,
}

// `x` rounded up in steps of a factor of two's square root: each step is a
// lattice of its own, which what is laid round the camera stays on until the
// next (a step itself stays one, however the logarithm rounds).
fn cloud_step_up(x: f32) -> f32 {
    return exp2(ceil(log2(x) * 2.0 - 0.01) * 0.5);
}

fn cloud_logistic(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(x, -30.0, 30.0)));
}

// `p` is `SkyFrame.params`, not the frame: a function taking the whole frame
// by value fails to link on Adreno drivers.
fn cloud_layer_params(p: SkyMedium) -> CloudLayerParams {
    var c: CloudLayerParams;
    c.deck = 0u;
    c.among = false;
    c.grid_first = 0.0;
    c.grid_levels = 32.0;
    c.map_radius = p.bottom_radius + layers.params.cloud_bottom;
    c.planet_radius = p.bottom_radius;
    c.inner = p.bottom_radius + layers.params.cloud_bottom;
    c.outer = p.bottom_radius + max(layers.params.cloud_top, layers.params.cloud_bottom + 1e-3);
    c.inv_thickness = 1.0 / (c.outer - c.inner);
    c.coverage = clamp(layers.params.cloud_coverage, 0.0, 1.0);
    c.covered = layers.params.cloud_coverage > 0.0;
    c.kind = clamp(layers.params.cloud_type, 0.0, 1.0);
    c.extinction = max(layers.params.cloud_extinction, 0.0);
    c.erosion = clamp(layers.params.cloud_erosion, 0.0, 1.0);
    c.inv_groups = 1.0 / max(layers.params.cloud_weather_scale, 1e-3);
    c.inv_meso = 1.0 / max(layers.params.cloud_mesoscale_scale, 1e-3);
    c.inv_shape = 1.0 / max(layers.params.cloud_shape_scale, 1e-3);
    c.inv_detail = 1.0 / (CLOUD_DETAIL_TILE * max(layers.params.cloud_detail_scale, 1e-3));
    c.meso_share = CLOUD_MESO_SHARE * smoothstep(1.0, 4.0, p.bottom_radius * c.inv_meso);
    c.groups_share = 1.0 - c.meso_share;
    c.groups_texels = c.inv_groups * CLOUD_WEATHER_TEXELS;
    c.meso_texels = c.inv_meso * CLOUD_WEATHER_TEXELS;
    c.shape_texels = c.inv_shape * CLOUD_SHAPE_TEXELS;
    c.detail_texels = c.inv_detail * CLOUD_DETAIL_TEXELS;
    // Three sines of slope s each have the root mean square slope s * sqrt(3 / 2).
    let rise = min(sqrt(2.0 / 3.0) / (CLOUD_TAU * c.inv_meso * c.inner), CLOUD_WAVES_LIMIT);
    let rise_long = min(sqrt(2.0 / 3.0) / (CLOUD_TAU * CLOUD_MESO_WAVES * c.inv_meso * c.inner), CLOUD_WAVES_LIMIT);
    c.billows_waves = CLOUD_BILLOWS_WAVES * CLOUD_MESO_TURN_A * c.inv_meso;
    c.billows_waves_offset = CLOUD_BILLOWS_WAVES * layers.cloud_meso_offset.xyz;
    let waves = transpose(CLOUD_BILLOWS_WAVES);
    c.billows_heights = CLOUD_BILLOWS_SLOPE * rise / vec3<f32>(length(waves[0]), length(waves[1]), length(waves[2]));
    c.meso_height = CLOUD_MESO_SLOPE * rise_long;
    c.groups_height = CLOUD_GROUPS_SLOPE * rise;
    c.groups_offset = layers.cloud_groups_offset.xyz;
    c.meso_offset = layers.cloud_meso_offset.xyz;
    c.meso_fine_offset = layers.cloud_meso_fine_offset.xyz;
    c.shape_offset = layers.cloud_shape_offset.xyz;
    c.detail_offset = layers.cloud_detail_offset.xyz;
    c.albedo = clamp(layers.params.cloud_albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    c.cirrus_radius = p.bottom_radius + max(layers.params.cloud_cirrus_height, layers.params.cloud_top + 0.1);
    c.cirrus = clamp(layers.params.cloud_cirrus, 0.0, 1.0);
    let pole = layers.params.cloud_pole;
    c.pole = select(vec3<f32>(0.0, 1.0, 0.0), normalize(pole), dot(pole, pole) > 1e-8);
    c.voxel = max(layers.params.cloud_voxel_size, 0.0);
    c.fill = clamp(layers.params.cloud_voxel_fill, 0.0, 1.0);
    let dark = layers.night.x;
    c.night_fill = CLOUD_NIGHT_TINT * max(layers.params.night_cloud_light, 0.0) * dark;
    c.moon_gain = exp2(max(layers.params.cloud_moon_boost, 0.0) * dark);
    return c;
}

// Deck `deck` of the sky (0: `cloud_layer_params`). Not `covered` where there is
// none.
fn cloud_deck_params(p: SkyMedium, deck: u32) -> CloudLayerParams {
    var c = cloud_layer_params(p);
    var count = 0u;
    var before = 0u;
    for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) {
        if !cloud_deck_on(k) { continue; }
        count++;
        if k < deck { before++; }
    }
    // Whole blocks of the grid's levels: the first of three decks has two.
    c.among = count > 1u;
    if count == 2u {
        c.grid_levels = 16.0;
        c.grid_first = 16.0 * f32(before);
    } else if count > 2u {
        c.grid_levels = select(8.0, 16.0, count == 3u && before == 0u);
        c.grid_first = 8.0 * f32(before + select(0u, 1u, count == 3u && before > 0u));
    }
    if deck == 0u { return c; }
    let own = layers.params.cloud_decks[deck - 1u];
    c.deck = deck;
    c.covered = cloud_deck_on(deck);
    c.inner = p.bottom_radius + max(own.bottom, 0.0);
    c.outer = p.bottom_radius + max(own.top, max(own.bottom, 0.0) + 1e-3);
    c.inv_thickness = 1.0 / (c.outer - c.inner);
    c.coverage = clamp(own.coverage, 0.0, 1.0);
    c.kind = clamp(own.kind, 0.0, 1.0);
    c.extinction = max(own.extinction, 0.0);
    c.erosion = clamp(own.erosion, 0.0, 1.0);
    c.inv_shape = 1.0 / max(own.shape_scale, 1e-3);
    c.inv_detail = 1.0 / (CLOUD_DETAIL_TILE * max(cloud_deck_wisps(own), 1e-3));
    c.shape_texels = c.inv_shape * CLOUD_SHAPE_TEXELS;
    c.detail_texels = c.inv_detail * CLOUD_DETAIL_TEXELS;
    c.albedo = clamp(own.albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    // Other clouds than the other decks': the noise is read elsewhere.
    let apart = fract(f32(deck) * vec3<f32>(0.7549, 0.5698, 0.3247));
    c.groups_offset += apart;
    c.meso_offset += apart.yzx;
    c.meso_fine_offset += apart.zxy;
    c.shape_offset = layers.cloud_deck_shape_offsets[deck - 1u].xyz + apart;
    c.detail_offset = layers.cloud_deck_detail_offsets[deck - 1u].xyz + apart;
    return c;
}

// The lowest bottom and the highest top of the sky's decks (radii, km).
fn cloud_decks_span(p: SkyMedium) -> vec2<f32> {
    var span = vec2<f32>(layers.params.cloud_bottom, max(layers.params.cloud_top, layers.params.cloud_bottom + 1e-3));
    for (var k = 1u; k <= CLOUD_MORE_DECKS; k++) {
        if !cloud_deck_on(k) { continue; }
        let deck = layers.params.cloud_decks[k - 1u];
        span = vec2<f32>(min(span.x, max(deck.bottom, 0.0)), max(span.y, deck.top));
    }
    return p.bottom_radius + span;
}

// Where the mesoscale is read for planet-relative point `x`. The waves stand
// over the planet: clouds carried through them change on their way.
fn cloud_meso_wave(c: CloudLayerParams, x: vec3<f32>) -> vec3<f32> {
    return cloud_wave(x, CLOUD_MESO_TURN_B * (x * (c.inv_meso * CLOUD_MESO_WAVES)), vec3<f32>(c.meso_height));
}

// Where noise is read for planet-relative point `x`: up or down from it by
// waves of `heights`, `cycles` through them.
fn cloud_wave(x: vec3<f32>, cycles: vec3<f32>, heights: vec3<f32>) -> vec3<f32> {
    return x * (1.0 + dot(heights, sin(CLOUD_TAU * fract(cycles))));
}

fn cloud_remap(x: f32, lo: f32, hi: f32) -> f32 {
    return (x - lo) / max(hi - lo, 1e-5);
}

// How high in the layer clouds of form `kind` reach (0..1).
fn cloud_form_top(kind: f32) -> f32 { return mix(0.35, 1.0, kind); }

// How much of the layer's height clouds of form `kind` have whose base is
// `lift` of it over its bottom: raised as they are, as far as the layer goes.
fn cloud_tall(kind: f32, lift: f32) -> f32 { return min(cloud_form_top(kind), 1.0 - lift); }

// The height `h` in the layer as one of clouds on its bottom: raised ones
// under the layer's top are pressed together.
fn cloud_height_from(h: f32, kind: f32, lift: f32) -> f32 {
    return (h - lift) * cloud_form_top(kind) / cloud_tall(kind, lift);
}

// Density over the clouds' own height `h` (`cloud_height_from`; 0 bottom, 1 the
// layer's top) for a form `kind`: stratus is a thin sheet low in the layer,
// cumulus rises through it, flat at the base and rounded at the crown.
fn cloud_height_profile(h: f32, kind: f32) -> f32 {
    let top = cloud_form_top(kind);
    let base = smoothstep(0.0, mix(0.08, 0.14, kind), h);
    let crown = 1.0 - smoothstep(top * mix(0.55, 0.3, kind), top, h);
    return base * crown;
}

// The mip of a noise of `texels_per_km` under a footprint of `footprint` km.
fn cloud_lod(footprint: f32, texels_per_km: f32) -> f32 {
    return max(log2(max(footprint * texels_per_km, 1e-6)), 0.0);
}

// The planet's weather over direction `anchor` (`cloud_planet_weather.wgsl`):
// how much there is, and how it stands.
fn cloud_planet_amounts_at(anchor: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(cloud_planet_weather, cloud_noise_sampler, anchor, 0u, 0.0);
}
fn cloud_planet_stands_at(anchor: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(cloud_planet_weather, cloud_noise_sampler, anchor, 1u, 0.0);
}

// The mesoscale's mix for cells as open as `open`: x the cells' weight
// against the fractal noise, y 1 for open cells (cumulus rings round clear
// cells, the cells' far edges), 0 for closed (cloudy cells parted by clear
// lanes, their centres). Half-open cells are neither: the noise alone.
fn cloud_cells(open: f32) -> vec2<f32> {
    let k = 2.0 * open - 1.0;
    return vec2<f32>(CLOUD_CELLS_SHARE * abs(k), select(0.0, 1.0, k > 0.0));
}

// The mesoscale field of channels `t` (means and spreads: fractal noise,
// cells) under `cells` (`cloud_cells`): x its value, y its variance.
fn cloud_meso_field(t: vec4<f32>, cells: vec2<f32>) -> vec2<f32> {
    let cell = mix(1.0 - t.b, t.b, cells.y);
    let w = cells.x;
    return vec2<f32>(mix(t.r, cell, w), (1.0 - w) * (1.0 - w) * t.g * t.g + w * w * t.a * t.a);
}

// Planet-relative `x` of the world in the planet's own axes: the clouds and
// their weather stay with its ground as it turns.
fn cloud_planet_frame(x: vec3<f32>) -> vec3<f32> {
    let q = layers.params.planet_turn;
    let t = cross(q.xyz, x);
    return x - 2.0 * q.w * t + 2.0 * cross(q.xyz, t);
}

// How much cloud the weather allows over `anchor` (the point's direction at
// the layer's bottom, km) under a footprint of `footprint` km: x the
// probability of a cloud there (0 clear sky, 1 the billows' full extent),
// y the local form, z how much the probability differs from place to place
// under the footprint: 0 not at all, near a half as much as over the whole
// planet (`cloud_cloudy_part`), w how far up the layer the clouds' base is.
fn cloud_weather_at(c: CloudLayerParams, world_anchor: vec3<f32>, footprint: f32) -> vec4<f32> {
    if !c.covered { return vec4<f32>(0.0, c.kind, 0.0, 0.0); }
    let anchor = cloud_planet_frame(world_anchor);
    let stands = cloud_planet_stands_at(anchor);
    var share = stands.a;
    if c.deck < 3u { share = cloud_planet_amounts_at(anchor)[c.deck]; }
    let cells = cloud_cells(stands.g);
    // Two mesoscale lookups at incommensurate sizes, turned apart: their
    // sum never repeats.
    let waved = cloud_meso_wave(c, anchor);
    let meso_at = CLOUD_MESO_TURN_A * (waved * c.inv_meso) + c.meso_offset;
    let ma = textureSampleLevel(cloud_weather, cloud_noise_sampler, meso_at,
        cloud_lod(footprint, c.meso_texels));
    let mb = textureSampleLevel(cloud_weather, cloud_noise_sampler,
        CLOUD_MESO_TURN_B * (waved * (c.inv_meso * CLOUD_MESO_RATIO)) + c.meso_fine_offset,
        cloud_lod(footprint, c.meso_texels * CLOUD_MESO_RATIO));
    let a = cloud_meso_field(ma, cells);
    let b = cloud_meso_field(mb, cells);
    let groups_at = cloud_wave(anchor, meso_at, vec3<f32>(c.groups_height));
    let groups = textureSampleLevel(cloud_weather, cloud_noise_sampler, CLOUD_TURN * (groups_at * c.inv_groups) + c.groups_offset,
        cloud_lod(footprint, c.groups_texels));
    let meso = 0.6 * a.x + 0.4 * b.x;
    let q = c.meso_share * meso + c.groups_share * groups.r;
    let lost = c.meso_share * c.meso_share * (0.36 * a.y + 0.16 * b.y)
        + c.groups_share * c.groups_share * groups.g * groups.g;
    // The field's distribution over the whole volume, as `q`'s (the two
    // lookups' spreads add as independent).
    let f = CLOUD_FIELD;
    let whole = cloud_meso_field(f, cells);
    let mean = c.meso_share * whole.x + c.groups_share * f.x;
    let spread = c.meso_share * c.meso_share * 0.52 * whole.y + c.groups_share * c.groups_share * f.y * f.y;
    let sigma = sqrt(max(spread, 1e-8));
    // The chance the local field (its mean under the footprint, give or take
    // what the footprint hides) exceeds the quantile of the share of sky that
    // the weather covers here: the cover's logit.
    let s = sqrt(lost + CLOUD_EDGE * CLOUD_EDGE * spread);
    let cover = cloud_logistic(CLOUD_FIELD_LOGITS * (q - mean) / s + (sigma / s) * share);
    let kind = clamp(c.kind + (stands.r - 0.5) * CLOUD_REGIME_SPAN + (groups.r - f.x) * 0.6, 0.0, 1.0);
    // The other decks' bases are where their rows have them.
    let lift = select(0.0, stands.b, c.deck == 0u);
    let told = cloud_changed(anchor, cover);
    return vec4<f32>(told.x, max(kind, told.y), 1.0 - CLOUD_EDGE * sigma / s, lift);
}

// x: the weather's `cover` over `anchor` with the towers of storms, less what the
// game took from it and with what it added. In any order: each leaves a share of
// the clouds and of the clear sky. y: how much of it is towers. `changes::raised`
// and `changes::changed` are its CPU twins.
fn cloud_changed(anchor: vec3<f32>, cover: f32) -> vec2<f32> {
    let count = cloud_changes.count;
    if count == 0u { return vec2<f32>(cover, 0.0); }
    let away = anchor - cloud_changes.around.xyz;
    if dot(away, away) >= cloud_changes.around.w { return vec2<f32>(cover, 0.0); }
    var left = 1.0;
    var low = 1.0;
    var clear = 1.0;
    for (var i = 0u; i < count; i++) {
        let off = anchor - cloud_changes.list[i].at;
        let inside = max(1.0 - dot(off, off) * cloud_changes.list[i].inverse_square, 0.0);
        let within = inside * inside;
        let amount = cloud_changes.list[i].amount * within;
        low *= 1.0 - cloud_changes.list[i].tall * within;
        left *= 1.0 + min(amount, 0.0);
        clear *= 1.0 - max(amount, 0.0);
    }
    let there = 1.0 - (1.0 - cover) * low;
    return vec2<f32>(1.0 - (1.0 - there * left) * clear, 1.0 - low);
}

// How much of the cover the holes in the clouds leave at planet-relative point
// `x`, for a footprint of `footprint` km: the least of any, so that a row of
// them that go on to each other is one smooth tube. `changes::hole` is its CPU
// twin.
fn cloud_holes_leave(x: vec3<f32>, footprint: f32) -> f32 {
    let holes = cloud_changes.holes;
    if holes == 0u { return 1.0; }
    let away = x - cloud_changes.holes_around.xyz;
    if dot(away, away) >= cloud_changes.holes_around.w { return 1.0; }
    var leave = 1.0;
    for (var i = 1u; i <= holes; i++) {
        let hole = cloud_changes.list[MOST_CLOUD_CHANGES - i];
        var off = x - hole.at;
        var inverse_square = hole.inverse_square;
        var amount = hole.amount;
        if hole.tall > 0.0 {
            let next = cloud_changes.list[MOST_CLOUD_CHANGES - i - 1u];
            let way = next.at - hole.at;
            let along = clamp(dot(off, way) / max(dot(way, way), 1e-12), 0.0, 1.0);
            off -= way * along;
            inverse_square = mix(inverse_square, next.inverse_square, along);
            amount = mix(amount, next.amount, along);
        }
        // Under a footprint as wide as the hole its mean: wider and fainter.
        let wider = 1.0 / (1.0 + inverse_square * footprint * footprint);
        // Empty to 0.7 of its radius: a little of a thick cloud hides as much as
        // all of it, and a hole that thins it evenly outwards shows as none.
        let inside = smoothstep(0.0, 0.5, 1.0 - dot(off, off) * inverse_square * wider);
        leave = min(leave, 1.0 + amount * wider * inside);
    }
    return leave;
}

// E[max(Y, 0)] for Y about `mean` with standard deviation `sigma` (a
// logistic's, close to a normal's).
fn cloud_soft_positive(mean: f32, sigma: f32) -> f32 {
    // Resolved (no spread under the footprint): the clamp itself.
    if sigma < 1e-3 { return max(mean, 0.0); }
    let s = sigma * 0.5513;
    let z = mean / s;
    return max(mean, 0.0) + s * log(1.0 + exp(-abs(z)));
}

// The cloudy part of a footprint under `weather`. A footprint wider than the
// weather's places holds clear sky and cloudy sky, not thin cloud all over. x:
// the probability of a cloud (`cloud_weather_at`) in the cloudy part, y: the
// share of the footprint it is.
fn cloud_cloudy_part(weather: vec4<f32>) -> vec2<f32> {
    if weather.z < 1e-3 { return vec2<f32>(weather.x, 1.0); }
    // Under the footprint the probability's logit is spread about `mean` with
    // a logistic's scale `scale`: `cloud_weather_at` has made its mean of it.
    let sharp = 1.0 - weather.z;
    let mean = cloud_logit(weather.x) / sharp;
    let scale = 0.94 * sqrt(1.0 - sharp * sharp) / sharp;
    // From this logit up there are billows.
    let least = mix(CLOUD_LEAST_LOGIT.x, CLOUD_LEAST_LOGIT.y, scale / (scale + 0.3));
    let over = (mean - least) / scale;
    let share = cloud_logistic(over);
    let above = select(over, log(1.0 + exp(over)), over < 20.0);
    return vec2<f32>(cloud_logistic(least + scale * above / max(share, 1e-6)), share);
}

// How far billows are smaller than a footprint of `footprint` km: 0 resolved,
// 1 well below it.
fn cloud_unresolved(c: CloudLayerParams, footprint: f32) -> f32 {
    return smoothstep(0.5, 2.0, footprint * c.inv_shape * 4.0);
}

// The density that hides like clouds as dense as `within` over `share` of a
// footprint, with clear sky between them. A cloud stands under its own crown,
// so the clouds of a column hide what one of them does: `share` of what is
// behind them, however thick they are. Spread evenly over the footprint the
// same water would hide all of it.
fn cloud_gathered(c: CloudLayerParams, within: f32, share: f32, weather: vec4<f32>) -> f32 {
    if share >= 0.9999 || within * c.extinction <= 0.0 { return within * share; }
    let tall = CLOUD_STANDING * cloud_tall(weather.y, weather.w) * c.extinction / c.inv_thickness;
    return -log(1.0 - share * (1.0 - exp(-within * tall))) / tall;
}

// How far through a billow light goes (km).
fn cloud_clump(c: CloudLayerParams) -> f32 { return 0.25 / c.inv_shape; }

// The centre of the voxel cell holding planet-relative point `x`.
fn cloud_cell(c: CloudLayerParams, x: vec3<f32>) -> vec3<f32> {
    return (floor(x / c.voxel) + 0.5) * c.voxel;
}

// Where the density of planet-relative point `x` is read: its voxel cell's
// centre, or itself.
fn cloud_point(c: CloudLayerParams, x: vec3<f32>) -> vec3<f32> {
    return select(x, cloud_cell(c, x), c.voxel > 0.0);
}

// Cloud density (0..1, times `extinction` per km) at planet-relative point
// `x`, at height `h` in the layer (0..1), under `weather`
// (`cloud_weather_at`), for a footprint of `footprint` km; the wisps only
// when `detail`. The billows' carving is its mean under the footprint.
fn cloud_density_under(c: CloudLayerParams, x: vec3<f32>, h: f32, weather: vec4<f32>, footprint: f32, detail: bool) -> f32 {
    return cloud_densities_under(c, x, h, weather, footprint, detail).x;
}

// The same, and the density within the billows alone (y): more, where they are
// smaller than the footprint and there is clear air between them.
fn cloud_densities_under(c: CloudLayerParams, world_x: vec3<f32>, h: f32, over: vec4<f32>, footprint: f32, detail: bool) -> vec2<f32> {
    // From here on in the planet's axes: noise, holes and voxels turn with it.
    let x = cloud_planet_frame(world_x);
    // The weather is a column's, and a hole has a height.
    let weather = vec4<f32>(over.x * cloud_holes_leave(x, footprint), over.yzw);
    if c.voxel <= 0.0 { return cloud_smooth_density(c, x, h, weather, footprint, detail); }
    // Voxels: the smooth density at the cell's centre, filled or empty
    // where the cells are large enough to see, blending into it where they
    // are not.
    let cell = cloud_cell(c, x);
    let d = cloud_smooth_density(c, cell, cloud_height(c, cell), weather, max(footprint, c.voxel), detail);
    let blocky = 1.0 - smoothstep(1.0, 4.0, footprint / c.voxel);
    return mix(d, smoothstep(vec2<f32>(c.fill - 0.02), vec2<f32>(c.fill + 0.02), d), blocky);
}

fn cloud_smooth_density(c: CloudLayerParams, x: vec3<f32>, h: f32, weather: vec4<f32>, footprint: f32, detail: bool) -> vec2<f32> {
    if h <= 0.0 || h >= 1.0 || weather.x <= 1e-4 { return vec2<f32>(0.0); }
    let own = cloud_height_from(h, weather.y, weather.w);
    let profile = cloud_height_profile(own, weather.y);
    if profile <= 0.0 { return vec2<f32>(0.0); }
    let lod = cloud_lod(footprint, c.shape_texels);
    let at = cloud_wave(x, c.billows_waves * x + c.billows_waves_offset, c.billows_heights);
    let s = textureSampleLevel(cloud_shape, cloud_noise_sampler, CLOUD_TURN * (at * c.inv_shape) + c.shape_offset, lod);
    let part = cloud_cloudy_part(weather);
    let cover = part.x;
    let cloudy = part.y;
    // Cover carves the billows (thin cover keeps only their cores) and
    // scales what is left: clamp(billows * profile + cover - 1, 0, cover).
    let mean = s.r * profile + cover - 1.0;
    // The spread counts only where the billows are smaller than the
    // footprint: where they are resolved, the mip's spread is noise the
    // next steps resolve, and its tail would lay a haze over the clear sky
    // between clouds (a dim shadow everywhere from a shadow map's texels).
    let sigma = s.g * profile * cloud_unresolved(c, footprint);
    let d = cloud_soft_positive(mean, sigma) - cloud_soft_positive(mean - cover, sigma);
    if d <= 1e-4 { return vec2<f32>(0.0); }
    // The share of the cloudy sky inside a billow, where billows are smaller
    // than the footprint.
    let inside = mix(1.0, max(cloud_logistic(mean / max(sigma * 0.5513, 1e-5)), 1e-4), cloud_unresolved(c, footprint));
    if !detail {
        let within = min(d / inside, 1.0);
        return vec2<f32>(cloud_gathered(c, within, cloudy * inside, weather), within * (1.0 - weather.z));
    }
    let detail_lod = cloud_lod(footprint, c.detail_texels);
    let n = textureSampleLevel(cloud_detail, cloud_noise_sampler,
        CLOUD_TURN * (at * c.inv_detail) + c.detail_offset, detail_lod);
    let wisps = n.r * 0.625 + n.g * 0.25 + n.b * 0.125;
    // Wispy at the base, billowing towards the crown.
    let erode = mix(wisps, 1.0 - wisps, clamp(own * 4.0, 0.0, 1.0)) * c.erosion;
    let eroded = clamp(cloud_remap(d, erode, 1.0), 0.0, 1.0);
    // Wisps finer than the footprint thin the clouds by their mean instead:
    // a threshold on a footprint's mean density would erase it.
    let within = min(mix(eroded, d * (1.0 - 0.5 * c.erosion), smoothstep(4.0, 6.0, detail_lod)) / inside, 1.0);
    return vec2<f32>(cloud_gathered(c, within, cloudy * inside, weather), within * (1.0 - weather.z));
}

// The layer's height (0..1) of planet-relative point `x`.
fn cloud_height(c: CloudLayerParams, x: vec3<f32>) -> f32 {
    return (length(x) - c.inner) * c.inv_thickness;
}

// The clouds at a point: their density, its height in the layer and the
// weather there (`cloud_weather_at`; zero outside).
struct CloudSample {
    density: f32,
    height: f32,
    weather: vec4<f32>,
}

// The clouds at `x` under its own weather (a voxel cell's, its centre's).
fn cloud_density(c: CloudLayerParams, point: vec3<f32>, footprint: f32, detail: bool) -> CloudSample {
    let x = cloud_point(c, point);
    let r = length(x);
    let h = (r - c.inner) * c.inv_thickness;
    if h <= 0.0 || h >= 1.0 { return CloudSample(0.0, h, vec4<f32>(0.0)); }
    let weather = cloud_weather_at(c, x * (c.inner / r), footprint);
    return CloudSample(cloud_density_under(c, x, h, weather, footprint, detail), h, weather);
}

// The cirrus sheet's optical depth straight through it over planet-relative
// point `x` (on the sheet), for a footprint of `footprint` km: the
// weather's cirrus, streaked along the jets (east, round the pole).
fn cirrus_depth(c: CloudLayerParams, world_x: vec3<f32>, footprint: f32) -> f32 {
    if c.cirrus <= 0.0 { return 0.0; }
    let x = cloud_planet_frame(world_x);
    let up = normalize(x);
    let amount = cloud_planet_amounts_at(up).a * c.cirrus;
    if amount <= 1e-3 { return 0.0; }
    let east = cross(c.pole, up);
    let along = select(vec3<f32>(1.0, 0.0, 0.0), east / sqrt(max(dot(east, east), 1e-12)), dot(east, east) > 1e-8);
    // Compressed along the jet, the noise's features stretch along it.
    let waved = cloud_meso_wave(c, x);
    let streaked = waved - along * (dot(waved, along) * (1.0 - 1.0 / CLOUD_CIRRUS_STRETCH));
    let sheets = textureSampleLevel(cloud_weather, cloud_noise_sampler, streaked * (c.inv_meso * 2.0) + c.meso_offset * 2.0,
        cloud_lod(footprint, c.meso_texels * 2.0));
    let streaks = textureSampleLevel(cloud_detail, cloud_noise_sampler, streaked * (c.inv_shape * 0.5 / CLOUD_DETAIL_TILE),
        cloud_lod(footprint, c.inv_shape * 0.5 * CLOUD_DETAIL_TEXELS));
    let field = sheets.r * 0.6 + (streaks.r * 0.625 + streaks.g * 0.375) * 0.4;
    // Thin veils where the weather brings a little, streaked sheets where
    // it brings more.
    return smoothstep(0.3, 0.8, field + (amount - 0.5) * 0.6) * amount * CLOUD_CIRRUS_DEPTH;
}

// The span of a ray from `o` along `d` (planet-relative, km) inside the
// layer: x start, y end (y <= x: it misses). From below, the span up
// through the layer (none if the ground comes first); from inside, up to
// where the ray leaves; from above, from the top down to the bottom or out.
// Only the first span: a ray that passes under the layer and rises into it
// again beyond the horizon stops at its bottom.
fn cloud_layer_segment(c: CloudLayerParams, o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let outer = ray_sphere(o, d, c.outer);
    if outer.y <= 0.0 { return vec2<f32>(0.0, -1.0); }
    let inner = ray_sphere(o, d, c.inner);
    let r = length(o);
    if r < c.inner {
        if sky_meets_ground(c.planet_radius, o, d) { return vec2<f32>(0.0, -1.0); }
        return vec2<f32>(inner.y, outer.y);
    }
    let start = select(0.0, outer.x, r > c.outer);
    let end = select(outer.y, inner.x, inner.x > 0.0);
    return vec2<f32>(start, end);
}

// Where a ray from `o` along `d` crosses the cirrus sheet first (km), or
// a negative distance if it does not (or the ground comes first).
fn cirrus_crossing(c: CloudLayerParams, o: vec3<f32>, d: vec3<f32>) -> f32 {
    let sheet = ray_sphere(o, d, c.cirrus_radius);
    if sheet.y <= 0.0 { return -1.0; }
    if length(o) < c.cirrus_radius {
        if sky_meets_ground(c.planet_radius, o, d) { return -1.0; }
        return sheet.y;
    }
    return sheet.x;
}

// Henyey-Greenstein.
fn cloud_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * SKY_PI * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5));
}

// How light turns at a droplet: a strong forward lobe and a backward one (the
// silver lining and the darkened back of a cloud seen against the sun).
// The phase's lobes (their mean cosines) and the backward one's share.
const CLOUD_FORWARD: f32 = 0.8;
const CLOUD_BACK: f32 = -0.3;
const CLOUD_BACK_SHARE: f32 = 0.3;

// The phase function, its lobes as narrow as `narrow` (1: the droplets' own).
fn cloud_phase(cos_theta: f32, narrow: f32) -> f32 {
    return mix(cloud_hg(cos_theta, CLOUD_FORWARD * narrow), cloud_hg(cos_theta, CLOUD_BACK * narrow), CLOUD_BACK_SHARE);
}

// Light the sheet of cirrus scatters towards the eye, whose optical depth
// towards the sun is `od`, per unit of scattering and of sun: octaves of the
// light scattered once (Wrenninge), each bounce weaker, less extinguished and
// less forward. A sheet has no inside for the light to get lost in, which is
// what they miss in a thick cloud (`cloud_light.wgsl` has those).
const CIRRUS_OCTAVES: u32 = 4u;

fn cirrus_sun_scattering(cos_theta: f32, od: f32) -> f32 {
    var total = 0.0;
    var a = 1.0;
    var b = 1.0;
    var c = 1.0;
    for (var k = 0u; k < CIRRUS_OCTAVES; k++) {
        total += a * cloud_phase(cos_theta, c) * exp(-od * b);
        a *= 0.6;
        b *= 0.3;
        c *= 0.5;
    }
    return total;
}
