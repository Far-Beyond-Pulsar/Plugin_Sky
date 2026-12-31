//!use frame_sky
//!use sky_layers
//!use frame_hash
// The planet's weather (`clouds` module docs): two cube maps over the
// directions from the planet's centre, the large scales of the clouds'
// cover, which `clouds_common.wgsl` refines with the mesoscale cells, the
// cumulus groups and the billows.
//
// The first says how much there is:
// - rgb: the share of the sky the clouds cover there, as its logit, of the cloud
//   layer and of the first two decks beside it. A planet's substances (ammonia
//   over water, say) are each a deck.
// - a: the cirrus the weather brings, 0..1.
// The second says how it stands:
// - r: the regime, 0..1 about 0.5: stratiform (decks, fronts, polar stratus)
//   below, convective (cumulus fields, the tropical convergence) above.
// - g: how open the mesoscale cells are: 0 closed (cloudy cells parted by
//   clear lanes, as stratocumulus decks), 1 open (clear cells ringed by
//   cumulus, as the cold air behind fronts).
// - b: how far up its band the layer's base is, 0..1: dry air and high ground
//   lift it.
// - a: the share of the last deck.
//
// Two things make it, after Earth's (the latitudes of each set by the number of
// circulation cells, the sizes by the synoptic scale), and the pattern of the
// sizes between them and the mesoscale (`patterned`):
// - the circulation: bands of rising (cloudy) and sinking (clear) air by
//   latitude, the tropical convergence and the storm tracks rising, the
//   subtropics sinking;
// - the synoptic systems: cyclones (spiralling the cover round them, with
//   fronts trailing from them and open cells in the cold air behind) and
//   highs (clearing it), scattered over the sphere, the cyclones in the
//   storm tracks and rarely in the tropics, each living a few days.
// Every scale is noise over the sphere itself (never a tile), so nothing
// repeats. The weather drifts with the westerlies outside the tropics and
// the trades inside them, and its systems grow and decay, over a period of
// WEATHER_PERIOD_S (`layers.cloud_groups_offset.w` is its phase), so the
// clock never loses precision.
//
// Planets too small to hold a weather system (a few synoptic scales round)
// have none: their weather fades to the layer's mean.
//
// A game that simulates the weather (`helio_pass_sky::weather_map`) tells the
// same values for each cell of a coarse grid at two times. Then the maps are
// a smooth surface through those, and nothing of the above is in it. What is
// finer than a cell is noise over where the air of each place was some days ago,
// which the game tells too: so its wind stirs the clouds.

struct WeatherBake {
    // The slice of each face's rows a frame writes while the map is not
    // rebuilt whole (`plan.rebuilt`): those whose index is `phase` modulo
    // `stride`.
    phase: u32,
    stride: u32,
    // Not 0: the game's weather is another than before, or gone.
    renews: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> frame: SkyFrame;
@group(0) @binding(1) var<uniform> bake: WeatherBake;
@group(0) @binding(2) var weather_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var<storage, read> layers: SkyLayersFrame;
// What `resolve` planned (`SkyPlan`): whether the whole map is rebuilt.
@group(0) @binding(4) var<storage, read> plan: SkyPlan;
// The game's weather (`WeatherMap` in `weather_map.rs`), all skies': of each a
// head, then three rows for each cell, with its region at the earlier and at the
// later time, and where the air of both patterns was at both. And where a sky's
// are (first, count), by its row.
@group(0) @binding(5) var<storage, read> weather_cells: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> weather_handles: array<vec2<u32>>;

// Cells round each face of the game's weather that are the next faces'.
const WEATHER_BORDER: u32 = 2u;
// Rows before its cells.
const WEATHER_HEAD: u32 = 2u;
// Rows of each cell.
const WEATHER_ROWS: u32 = 3u;
// The largest anomaly it holds, and what the largest come to.
const WEATHER_ANOMALY: f32 = 4.0;
const WEATHER_MOST: f32 = 1.1;
// The highest the clouds' base is in its band.
const WEATHER_LIFT: f32 = 0.6;
// How much more or less cirrus the pattern brings, for its standard deviation.
const WEATHER_STREAKS: f32 = 0.32;
// How far an anomaly of 1 moves the cover, in logits.
const CLOUD_WEATHER_CONTRAST: f32 = 2.0;
// The weather moves a region's share no further than to this logit: even its
// thickest deck keeps lanes, its clearest high a few clouds. Only a sky whose
// own cover is beyond it is closed, or as good as clear.
const CLOUD_SHARE_LIMIT: f32 = 2.6;
// The pattern's octaves, and how much of the amplitude of one the next has: the
// variance of clouds' sizes falls with the wave number as k^(-5/3), as that of
// the winds which stir them does (Nastrom and Gage 1985). The last is 94 km long
// on Earth: the mesoscale's cells go on from there, and shorter waves are lost
// between the map's texels.
const PATTERN_OCTAVES: i32 = 5;
const PATTERN_GAIN: f32 = 0.7937005;

const PI: f32 = 3.14159265;
// Systems per cell of the lattice they are scattered on, its side in
// synoptic scales.
const SYSTEM_SPACING: f32 = 1.6;
// An orthonormal turn between octaves.
const OCTAVE_TURN: mat3x3<f32> = mat3x3<f32>(0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64);

fn hash4(cell: vec3<i32>, seed: u32) -> vec4<f32> {
    let v = frame_hash4(vec4<u32>(bitcast<vec3<u32>>(cell), seed));
    return vec4<f32>(v >> vec4<u32>(8u)) / 16777216.0;
}

// Gradient noise, about -1..1.
fn gradient_noise(p: vec3<f32>, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var c: array<f32, 8>;
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        let g = normalize(hash4(i + o, seed).xyz * 2.0 - 1.0 + vec3<f32>(1e-4));
        c[k] = dot(g, f - vec3<f32>(o));
    }
    return mix(mix(mix(c[0], c[1], u.x), mix(c[2], c[3], u.x), u.y),
               mix(mix(c[4], c[5], u.x), mix(c[6], c[7], u.x), u.y), u.z) * 1.6;
}

// Fractal noise, `octaves` from wavelength 1, about -1..1.
fn fbm(p: vec3<f32>, octaves: i32, seed: u32) -> f32 {
    var sum = 0.0;
    var amplitude = 0.5;
    var total = 0.0;
    var q = p;
    for (var o = 0; o < octaves; o++) {
        sum += gradient_noise(q, seed + u32(o) * 101u) * amplitude;
        total += amplitude;
        amplitude *= 0.5;
        // Twice the frequency, turned so the octaves' lattices never line
        // up.
        q = OCTAVE_TURN * q * 2.0;
    }
    return sum / total;
}

// `v` turned by `angle` about unit `axis` (Rodrigues).
fn rotate(v: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let s = sin(angle);
    let c = cos(angle);
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}

// The direction of texel `id` of cube face `face` (WebGPU's faces: +X -X
// +Y -Y +Z -Z).
fn cube_direction(face: u32, id: vec2<u32>, size: u32) -> vec3<f32> {
    let uv = (vec2<f32>(id) + 0.5) / f32(size) * 2.0 - 1.0;
    var d: vec3<f32>;
    switch face {
        case 0u: { d = vec3<f32>(1.0, -uv.y, -uv.x); }
        case 1u: { d = vec3<f32>(-1.0, -uv.y, uv.x); }
        case 2u: { d = vec3<f32>(uv.x, 1.0, uv.y); }
        case 3u: { d = vec3<f32>(uv.x, -1.0, -uv.y); }
        case 4u: { d = vec3<f32>(uv.x, -uv.y, 1.0); }
        default: { d = vec3<f32>(-uv.x, -uv.y, -1.0); }
    }
    return normalize(d);
}

// What the maps have of a place: the first's texel, and the second's.
struct Region {
    amounts: vec4<f32>,
    stands: vec4<f32>,
}

// The pattern of the clouds between the weather's systems and the mesoscale's
// cells at a place: about -2..2, how much of it there is (0..1), and its longest
// waves (km).
struct Pattern {
    value: f32,
    shows: f32,
    long: f32,
}

struct Weather {
    // The planet's parameters as the weather reads them.
    radius: f32,
    pole: vec3<f32>,
    // Latitude of the circulation's cells' boundaries: 90 degrees / cells.
    cell_latitude: f32,
    cells: f32,
    synoptic: f32,
    // Up to 1, and as bands of the cover, stronger still.
    circulation: f32,
    bands: f32,
    storminess: f32,
    seed: u32,
    phase: f32,
}

// Rising (1) or sinking (-1) air at latitude `lat` (radians): rising at the
// equator and at every second boundary between cells.
fn circulation(w: Weather, lat: f32) -> f32 {
    return cos(2.0 * w.cells * lat);
}

struct Systems {
    // The point after the systems' spirals (unit direction).
    warped: vec3<f32>,
    // Pressure: negative in lows, positive in highs.
    pressure: f32,
    // How near a cyclone is, and how much of that is its cold, western side.
    cyclone: f32,
    cold: f32,
    // Tropical cyclones' cores: 1 in their eye.
    eye: f32,
}

// The synoptic systems over unit direction `n` (in the frame the weather
// drifts with).
fn systems(w: Weather, n: vec3<f32>) -> Systems {
    var out: Systems;
    out.warped = n;
    out.pressure = 0.0;
    out.cyclone = 0.0;
    out.cold = 0.0;
    out.eye = 0.0;
    let cell_km = w.synoptic * SYSTEM_SPACING;
    let shell = w.radius / cell_km;
    let p = n * shell;
    let base = vec3<i32>(floor(p));
    let east = normalize(cross(w.pole, n) + vec3<f32>(1e-6, 0.0, 0.0));
    for (var k = 0; k < 27; k++) {
        let cell = base + vec3<i32>(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        let r0 = hash4(cell, w.seed * 7919u + 3u);
        let centre = vec3<f32>(cell) + r0.xyz;
        // Only the lattice's points near the sphere: about evenly spread
        // over it.
        if abs(length(centre) - shell) > 0.6 { continue; }
        let at = normalize(centre);
        let distance = w.radius * acos(clamp(dot(n, at), -1.0, 1.0));
        let r1 = hash4(cell, w.seed * 7919u + 11u);
        let lat = asin(clamp(dot(at, w.pole), -1.0, 1.0));
        let rising = circulation(w, lat);
        let tropical = abs(lat) < w.cell_latitude * 0.85;
        // Lows where the air rises (the storm tracks), highs where it sinks;
        // in the tropics lows are rare.
        let low_chance = select(0.5 + 0.35 * rising, 0.12 * w.storminess, tropical);
        let low = r0.w < low_chance;
        // Each system grows and decays: lows over 2-5 days, highs over
        // longer.
        let cycles = select(floor(3.0 + r1.x * 4.0), floor(6.0 + r1.x * 8.0), low);
        let life = sin(PI * fract(cycles * w.phase + r1.y));
        var strength = life * life * (0.55 + 0.45 * r1.z);
        var radius = cell_km * (0.35 + 0.25 * r1.w);
        // Coriolis spins lows anticlockwise in the north, clockwise in the
        // south, highs the other way; none at the equator.
        let hemisphere = clamp(sin(lat) * 4.0, -1.0, 1.0);
        var spin: f32;
        if low {
            strength *= w.storminess;
            spin = 5.0 * hemisphere;
            if tropical {
                // A tropical cyclone: small, tight and fierce, round a
                // clear eye.
                radius *= 0.35;
                spin *= 1.6;
                strength = min(strength * 1.8, 1.0);
            }
        } else {
            strength *= max(w.storminess, w.circulation);
            spin = -1.5 * hemisphere;
        }
        let x = distance / radius;
        let core = exp(-x * x);
        if core > 1e-3 {
            out.warped = rotate(out.warped, at, spin * strength * core);
        }
        let reach = exp(-x * x * 0.5);
        if low {
            out.pressure -= strength * reach;
            let near = strength * exp(-x * x * 0.25);
            out.cyclone += near;
            // Behind the cold front: west of the low and towards the
            // equator from it.
            let away = n - at;
            let west = -dot(away, east) * shell;
            let equatorward = -dot(away, w.pole) * sign(dot(at, w.pole)) * shell;
            out.cold += near * smoothstep(0.0, 0.6, west + 0.5 * equatorward);
            if tropical {
                out.eye = max(out.eye, strength * exp(-x * x * 60.0));
            }
        } else {
            out.pressure += strength * reach * 0.8;
        }
    }
    return out;
}

// The weather (see the header) at unit direction `n` in the frame the
// weather drifts with; `tropics` weighs the tropical regimes. The
// circulation's terms scale with `w.circulation`, the systems' with
// `w.storminess`.
fn weather_at(w: Weather, s: Systems, n: vec3<f32>, tropics: f32) -> Region {
    let shell = w.radius / w.synoptic;
    let lat = asin(clamp(dot(n, w.pole), -1.0, 1.0));
    // The circulation's boundaries meander (the convergence zone, the
    // jets).
    let meander = fbm(n * (shell * 0.4), 2, w.seed + 501u) * w.cell_latitude * 0.15;
    let band = circulation(w, lat + meander) * w.bands;
    // Polar air sinks, but its cold stratus keeps it grey.
    let polar = smoothstep(w.cell_latitude * (w.cells - 1.0), w.cell_latitude * w.cells, abs(lat)) * w.circulation;
    // Fronts: long ridges of the spiralled noise, near cyclones.
    let ridge = 1.0 - abs(gradient_noise(s.warped * (shell * 1.4), w.seed + 601u));
    let fronts = ridge * ridge * ridge * ridge * clamp(s.cyclone * 1.5, 0.0, 1.0);
    // Stratocumulus decks under the subtropical highs' sinking air, in
    // patches, and polar stratus.
    let decks = smoothstep(0.05, 0.35, fbm(n * (shell * 0.7), 3, w.seed + 901u))
        * clamp(-band, 0.0, 1.0) * (1.0 - tropics) + polar * 0.6;
    let convergence = clamp(band, 0.0, 1.0) * tropics;
    var anomaly = 0.55 * band * (1.0 - polar * 0.5) + 0.6 * decks
        - 0.9 * s.pressure + 1.1 * fronts - 3.0 * s.eye;
    let stratiform = clamp(max(fronts * 1.6 + clamp(-s.pressure, 0.0, 1.0) * 0.6, decks), 0.0, 1.0);
    let convective = clamp(convergence + s.cold * 0.8, 0.0, 1.0);
    let regime = clamp(0.5 + 0.5 * convective - 0.5 * stratiform, 0.0, 1.0);
    let jets = 1.0 - abs(gradient_noise(s.warped * (shell * 2.5), w.seed + 1001u));
    let cirrus = clamp(fronts * 1.3 + s.cyclone * 0.35 + convergence * 0.8
        + jets * jets * jets * 0.35 * max(w.storminess, w.circulation), 0.0, 1.0);
    // Neutral (0.5: neither) without a reason for either.
    let open = clamp(0.5 + 0.7 * s.cold + 0.4 * convergence - 0.7 * decks, 0.0, 1.0);
    return Region(vec4<f32>(vec3<f32>(anomaly), cirrus), vec4<f32>(regime, open, 0.0, 0.0));
}

// Where the frame's sky has its cells, and how many along a face with its
// border: none (0) where no game simulates its weather.
fn told_cells() -> vec2<u32> {
    if plan.row == 0u || plan.row > arrayLength(&weather_handles) { return vec2<u32>(0u); }
    let cells = weather_handles[plan.row - 1u];
    if cells.y == 0u || cells.x + cells.y > arrayLength(&weather_cells) { return vec2<u32>(0u); }
    return vec2<u32>(cells.x, u32(round(sqrt(f32((cells.y - WEATHER_HEAD) / (6u * WEATHER_ROWS))))));
}

// The direction that is laid flat at `p` (`weather_sim::round`).
fn unfolded(p: vec2<f32>) -> vec3<f32> {
    let z = 1.0 - abs(p.x) - abs(p.y);
    let under = max(-z, 0.0);
    return normalize(vec3<f32>(p - select(vec2<f32>(-under), vec2<f32>(under), p >= vec2<f32>(0.0)), z));
}

// The pattern of `seed` where the air was `origin`, `waves` of its longest waves
// in the planet's radius: its mean is 0 and its standard deviation 1.
// `pattern_at` in `weather.rs` is its twin, and holds it to that.
fn pattern_at(origin: vec3<f32>, waves: f32, seed: u32) -> f32 {
    var p = origin * waves;
    // Bands of clouds, and all sizes of patches.
    let ridge = 1.0 - min(abs(gradient_noise(p * 1.7, seed + 77u)) * 2.2, 1.0);
    var sum = 0.0;
    var power = 0.0;
    var amplitude = 1.0;
    for (var o = 0; o < PATTERN_OCTAVES; o++) {
        sum += gradient_noise(p, seed + u32(o) * 101u) * amplitude;
        power += amplitude * amplitude;
        amplitude *= PATTERN_GAIN;
        p = OCTAVE_TURN * p * 2.0;
    }
    return (sum / sqrt(power) + 0.5 * (ridge - 0.483)) / 0.35;
}

// The region with the pattern in it: the shares that its clouds' decks cover, for
// their anomalies. The pattern is as strong as goes on from the mesoscale's
// waves to its own longest along the spectrum above. It takes from one place what
// it gives another: the shares are set apart by as much as it adds to what they
// are the quantiles of (a logistic's variance is a third of pi squared).
fn patterned(region: Region, pattern: Pattern) -> Region {
    let l = layers.params;
    let sizes = pow(pattern.long / max(l.cloud_mesoscale_scale, 1e-3), 2.0 / 3.0);
    let strength = CLOUD_FIELD_LOGITS * sqrt(max(sizes - 1.0, 0.0)) * pattern.shows;
    let apart = sqrt(1.0 + strength * strength * 3.0 / (PI * PI));
    let own = vec4<f32>(cloud_logit(l.cloud_coverage), cloud_logit(l.cloud_decks[0].coverage),
        cloud_logit(l.cloud_decks[1].coverage), cloud_logit(l.cloud_decks[2].coverage));
    let limit = max(vec4<f32>(CLOUD_SHARE_LIMIT), abs(own));
    let told = own + CLOUD_WEATHER_CONTRAST * region.amounts.xyzz;
    let shares = clamp(told, -limit, limit) * apart + strength * pattern.value;
    return Region(vec4<f32>(shares.xyz, region.amounts.w), vec4<f32>(region.stands.xyz, shares.w));
}

// How much of each of four cells in a row there is `t` of the way from the
// second to the third (Catmull-Rom; `through` in `weather_map.rs`).
fn through(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(-0.5 * t + t2 - 0.5 * t3, 1.0 - 2.5 * t2 + 1.5 * t3,
                     0.5 * t + 2.0 * t2 - 1.5 * t3, -0.5 * t2 + 0.5 * t3);
}

// The game's weather at `uv` (-1..1) of cube face `face`. Its cells divide the
// face in equal angles.
fn told_weather(cells: vec2<u32>, face: u32, uv: vec2<f32>) -> Region {
    let wide = cells.y;
    let side = f32(wide - 2u * WEATHER_BORDER);
    let at = (atan(uv) * (4.0 / PI) + 1.0) * 0.5 * side + f32(WEATHER_BORDER) - 0.5;
    let first = vec2<u32>(floor(at)) - 1u;
    let across = through(fract(at.x));
    let down = through(fract(at.y));
    let later = layers.cloud_meso_fine_offset.w;
    var sum = Region(vec4<f32>(0.0), vec4<f32>(0.0));
    var origin_a = vec3<f32>(0.0);
    var origin_b = vec3<f32>(0.0);
    for (var k = 0u; k < 16u; k++) {
        let i = vec2<u32>(k & 3u, k >> 2u);
        let row = cells.x + WEATHER_HEAD + WEATHER_ROWS * ((face * wide + first.y + i.y) * wide + first.x + i.x);
        let part = across[i.x] * down[i.y];
        let earlier = told_region(weather_cells[row]);
        let now = told_region(weather_cells[row + 1u]);
        sum.amounts += part * mix(earlier.amounts, now.amounts, later);
        sum.stands += part * mix(earlier.stands, now.stands, later);
        let o = weather_cells[row + 2u];
        origin_a += part * mix(unfolded(unpack2x16snorm(o.x)), unfolded(unpack2x16snorm(o.y)), later);
        origin_b += part * mix(unfolded(unpack2x16snorm(o.z)), unfolded(unpack2x16snorm(o.w)), later);
    }
    let head = weather_cells[cells.x];
    let shown = bitcast<vec4<f32>>(weather_cells[cells.x + 1u]);
    let shows = mix(shown.xy, shown.zw, later);
    let waves = bitcast<vec2<f32>>(head.xw);
    let parts = shows * shows;
    let mean_waves = dot(parts, waves) / max(parts.x + parts.y, 1e-6);
    // Two patterns, one coming as the other goes. One wind stirs all decks.
    var pattern = Pattern(0.0, length(shows), frame.params.bottom_radius / max(mean_waves, 1e-3));
    if shows.x > 0.0 { pattern.value += shows.x * pattern_at(normalize(origin_a), waves.x, head.y); }
    if shows.y > 0.0 { pattern.value += shows.y * pattern_at(normalize(origin_b), waves.y, head.z); }
    let cirrus = clamp(clamp(sum.amounts.w, 0.0, 1.0) * (1.0 + WEATHER_STREAKS * pattern.value), 0.0, 1.0);
    pattern.value /= max(pattern.shows, 1e-3);
    let anomalies = WEATHER_MOST * tanh(sum.amounts.xyz * WEATHER_ANOMALY / WEATHER_MOST);
    return patterned(Region(vec4<f32>(anomalies, cirrus), clamp(sum.stands, vec4<f32>(0.0), vec4<f32>(1.0, 1.0, WEATHER_LIFT, 1.0))), pattern);
}

// A row of the game's weather: eight numbers of -1..1 in 16 bits each.
fn told_region(row: vec4<u32>) -> Region {
    return Region(vec4<f32>(unpack2x16snorm(row.x), unpack2x16snorm(row.y)),
                  vec4<f32>(unpack2x16snorm(row.z), unpack2x16snorm(row.w)));
}

fn store(at: vec2<u32>, face: u32, region: Region) {
    textureStore(weather_out, at, face, region.amounts);
    textureStore(weather_out, at, 6u + face, region.stands);
}

@compute @workgroup_size(8, 8, 1)
fn planet_weather(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(weather_out).x;
    // The whole map when the authored atmosphere changed, else this frame's
    // slice of it.
    let whole = plan.rebuilt != 0u;
    let stride = select(bake.stride, 1u, whole);
    let row = id.y * stride + select(bake.phase, 0u, whole);
    if id.x >= size || row >= size || id.z >= 6u { return; }
    if !sky_has_clouds(frame.planet) { return; }
    let told = told_cells();
    if told.y != 0u {
        let uv = (vec2<f32>(vec2<u32>(id.x, row)) + 0.5) / f32(size) * 2.0 - 1.0;
        store(vec2<u32>(id.x, row), id.z, told_weather(told, id.z, uv));
        return;
    }
    let p = frame.params;
    let l = layers.params;
    // While the weather holds still, rows are written only when the map is
    // rebuilt whole, or was the game's.
    if stride > 1u && l.cloud_evolution <= 0.0 && bake.renews == 0u { return; }
    var w: Weather;
    w.radius = p.bottom_radius;
    let pole = l.cloud_pole;
    w.pole = select(vec3<f32>(0.0, 1.0, 0.0), normalize(pole), dot(pole, pole) > 1e-8);
    w.cells = max(round(l.cloud_circulation_cells), 1.0);
    w.cell_latitude = 0.5 * PI / w.cells;
    w.synoptic = max(l.cloud_synoptic_scale, 1.0);
    // None on planets too small to hold a few systems.
    let room = smoothstep(1.0, 4.0, w.radius / w.synoptic);
    w.circulation = clamp(l.cloud_circulation, 0.0, 1.0) * room;
    w.bands = max(l.cloud_circulation, 0.0) * room;
    w.storminess = clamp(l.cloud_storminess, 0.0, 1.0) * room;
    w.seed = l.cloud_seed;
    w.phase = layers.cloud_groups_offset.w;
    let n = cube_direction(id.z, vec2<u32>(id.x, row), size);
    let lat = asin(clamp(dot(n, w.pole), -1.0, 1.0));
    let tropics = 1.0 - smoothstep(0.7, 1.1, abs(lat) / w.cell_latitude);
    // Outside the tropics the westerlies carry the weather east, inside
    // them the trades west: once round the planet each period.
    let turn = 2.0 * PI * w.phase;
    let waves = w.radius / w.synoptic;
    let west = rotate(n, w.pole, -turn);
    let storms = systems(w, west);
    var weather = weather_at(w, storms, west, 0.0);
    // The storms wind the pattern up.
    var pattern = Pattern(pattern_at(storms.warped, waves, w.seed + 701u), max(w.storminess, 0.5 * w.circulation), w.synoptic);
    if tropics > 0.0 {
        let east = rotate(n, w.pole, turn);
        let storms = systems(w, east);
        let trades = weather_at(w, storms, east, tropics);
        weather.amounts = mix(weather.amounts, trades.amounts, tropics);
        weather.stands = mix(weather.stands, trades.stands, tropics);
        pattern.value = mix(pattern.value, pattern_at(storms.warped, waves, w.seed + 701u), tropics);
    }
    store(vec2<u32>(id.x, row), id.z, patterned(weather, pattern));
}
