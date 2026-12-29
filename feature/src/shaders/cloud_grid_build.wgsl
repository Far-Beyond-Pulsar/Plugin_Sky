//!use frame_sky
//!use sky_layers
//!use atmosphere_clouds
//!use cloud_grid
// Makes the clouds' light grid (`cloud_grid.wgsl`): each frame a
// thirty-second of it, half of eight levels of one of its squares (a block), or
// more where the camera or a light moves fast, and all of it when the clouds are
// others.
//
// `cloud_grid_resolve` places the squares and says which blocks are made.
// `cloud_grid_columns` and `cloud_grid_density` write the clouds' weather and
// density there; `cloud_grid_light` follows each light from every cell through
// that density, in steps as wide as they are long. The last two take the mips
// of what they made as they make it. Any block can be made at any time: none
// waits for the light of another.

@group(0) @binding(0) var<storage, read> frame: SkyFrame;
@group(0) @binding(1) var<storage, read> layers: SkyLayersFrame;
@group(0) @binding(2) var<storage, read> cloud_changes: CloudChanges;
@group(0) @binding(3) var cloud_planet_weather: texture_cube_array<f32>;
@group(0) @binding(4) var cloud_weather: texture_3d<f32>;
@group(0) @binding(5) var cloud_shape: texture_3d<f32>;
@group(0) @binding(6) var cloud_detail: texture_3d<f32>;
@group(0) @binding(7) var cloud_noise_sampler: sampler;
@group(0) @binding(8) var<storage, read_write> cloud_light_grid: CloudLightGrid;
@group(0) @binding(9) var<storage, read_write> args: vec4<u32>;
@group(0) @binding(10) var<storage, read> plan: SkyPlan;
@group(0) @binding(11) var weather_out: texture_storage_2d_array<rgba16float, write>;
// The density (xy) and that within the billows alone (zw), each by its high and
// low eight bits, which a filter weighs alike.
@group(0) @binding(12) var density: texture_3d<f32>;
@group(0) @binding(13) var density_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(14) var density_mip_1: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(15) var density_mip_2: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(16) var density_mip_3: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(17) var light_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(18) var light_mip_1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(19) var light_mip_2: texture_storage_3d<rgba16float, write>;
@group(0) @binding(20) var light_mip_3: texture_storage_3d<rgba16float, write>;

// A block's levels, and as many of its cells each way as a workgroup makes. Two
// blocks side by side are as wide as their square.
const CLOUD_GRID_BLOCK: u32 = 8u;
const CLOUD_GRID_BLOCKS: u32 = 32u;
// A square's half side at least (layer thicknesses): its cells are then as
// wide as they are high.
const CLOUD_GRID_NEAR: f32 = 4.0;
// How far from `up` (a cosine) the camera goes before the map is laid anew.
const CLOUD_GRID_ROAM: f32 = 0.995;
// A block a frame is enough while the camera moves less than a quarter of a cell
// and no light turns more than this (radians).
const CLOUD_GRID_TURN: f32 = 2.5e-4;
// Steps towards a light, whose lengths grow with their place, and towards the
// sky. A light lower than CLOUD_GRID_SLANT (a sine) goes no longer way.
const CLOUD_GRID_LIGHT_STEPS: u32 = 12u;
const CLOUD_GRID_SKY_STEPS: u32 = 5u;
const CLOUD_GRID_SLANT: f32 = 0.15;
// Steps through each other deck on the way.
const CLOUD_GRID_DECK_STEPS: u32 = 4u;
// Whether the clouds of a sky with one deck are lit by the grid too.
override CLOUD_FITTED_LIGHT: bool = false;

fn packed(d: vec2<f32>) -> vec4<f32> {
    let whole = clamp(d, vec2<f32>(0.0), vec2<f32>(1.0)) * 255.0;
    return vec4<f32>(floor(whole) / 255.0, fract(whole)).xzyw;
}
fn unpacked(t: vec4<f32>) -> vec2<f32> { return t.xz + t.yw / 255.0; }

// The cell (km) of a square that wants `wanted`: in steps, and the one it
// `has` while that is near, or the camera on a step's edge would lay it anew
// each frame.
fn ring_cell(wanted: f32, has: f32) -> f32 {
    if has >= wanted && has <= 1.7 * wanted { return has; }
    return cloud_step_up(wanted);
}

@compute @workgroup_size(1)
fn cloud_grid_resolve() {
    args = vec4<u32>(0u);
    let c = cloud_layer_params(frame.params, layers);
    let decks = select(0u, sky_decks(layers), sky_has_clouds(frame.planet, layers));
    if decks == 0u || (decks == 1u && !CLOUD_FITTED_LIGHT) {
        cloud_light_grid.up.w = 0.0;
        return;
    }
    let eye = frame.eye.xyz;
    let r = length(eye);
    let u = eye / r;
    let top = cloud_decks_span(frame.params, layers).y;
    var all = plan.rebuilt != 0u || cloud_light_grid.up.w != c.map_radius;
    if all || dot(u, cloud_light_grid.up.xyz) < CLOUD_GRID_ROAM {
        let east = normalize(cross(u, select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(u.z) > 0.9)));
        cloud_light_grid.up = vec4<f32>(u, c.map_radius);
        cloud_light_grid.east = vec4<f32>(east, 0.0);
        cloud_light_grid.north = vec4<f32>(cross(u, east), 0.0);
        all = true;
    }

    // The squares: the first about the camera and what a view from high up
    // looks down on, the last out to the horizon of the layer's top.
    let place = cloud_grid_place(c, eye).xy;
    let half = 0.5 * CLOUD_GRID_SIDE;
    let near = max(CLOUD_GRID_NEAR / c.inv_thickness, r - top) / half;
    let horizon = sqrt(max(r * r - c.planet_radius * c.planet_radius, 0.0))
        + sqrt(max(top * top - c.planet_radius * c.planet_radius, 0.0));
    let far = max(min(horizon / CLOUD_GRID_FADE.y, 2.0 * c.map_radius) / half, near);
    var first = CLOUD_GRID_BLOCKS;
    var end = 0u;
    var moved = 0.0;
    for (var i = 0u; i < CLOUD_GRID_RINGS; i++) {
        let held = cloud_light_grid.rings[i];
        let share = f32(i) / f32(CLOUD_GRID_RINGS - 1u);
        let cell = ring_cell(near * pow(far / near, share), select(held.z, 0.0, all));
        let centre = floor(place / cell);
        cloud_light_grid.rings[i] = vec4<f32>(centre, cell, 0.0);
        if cell != held.z || all {
            first = min(first, i * CLOUD_GRID_BLOCKS / CLOUD_GRID_RINGS);
            end = (i + 1u) * CLOUD_GRID_BLOCKS / CLOUD_GRID_RINGS;
        } else {
            let by = abs(centre - held.xy);
            moved = max(moved, max(by.x, by.y));
        }
    }

    // The two brightest lights.
    var lights = array<vec4<f32>, CLOUD_GRID_LIGHTS>(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec4<f32>(0.0, 0.0, 0.0, -1.0));
    var bright = vec2<f32>(0.0);
    for (var i = 0u; i < frame.directional_light_count.x; i++) {
        let toward = frame.directional_lights[i * 3u].xyz;
        let power = dot(frame.directional_lights[i * 3u + 1u].rgb, vec3<f32>(1.0));
        if power > bright.x {
            lights[1] = lights[0];
            lights[0] = vec4<f32>(toward, f32(i));
            bright = vec2<f32>(power, bright.x);
        } else if power > bright.y {
            lights[1] = vec4<f32>(toward, f32(i));
            bright.y = power;
        }
    }
    var turned = 0.0;
    for (var i = 0u; i < CLOUD_GRID_LIGHTS; i++) {
        let held = cloud_light_grid.lights[i];
        if held.w != lights[i].w { turned = 1.0; }
        turned = max(turned, length(held.xyz - lights[i].xyz));
        cloud_light_grid.lights[i] = lights[i];
    }

    var count = 0u;
    if end > first {
        count = end - first;
    } else {
        first = cloud_light_grid.blocks.z % CLOUD_GRID_BLOCKS;
        let pace = max(max(4.0 * moved, turned / CLOUD_GRID_TURN), 1.0);
        count = u32(min(ceil(pace), f32(CLOUD_GRID_BLOCKS)));
        if count == CLOUD_GRID_BLOCKS { first = 0u; }
        count = min(count, CLOUD_GRID_BLOCKS - first);
    }
    cloud_light_grid.blocks = vec4<u32>(first, count, first + count, 0u);
    let groups = u32(CLOUD_GRID_SIDE) / CLOUD_GRID_BLOCK;
    args = vec4<u32>(groups, groups / 2u, count, 0u);
}

// The first level of the block that workgroup layer `z` makes, and the texel of
// lane or workgroup `at` of it, where a square has `rows` of those.
fn block_level(z: u32) -> u32 { return (cloud_light_grid.blocks.x + z) / 2u * CLOUD_GRID_BLOCK; }
fn block_texel(at: vec3<u32>, rows: u32) -> vec2<u32> {
    return vec2<u32>(at.x, at.y + (cloud_light_grid.blocks.x + at.z) % 2u * (rows / 2u));
}

// The cells a workgroup makes, then those of each mip.
var<workgroup> cells: array<vec4<f32>, 585>;
const CELLS_OF_MIP: array<u32, 4> = array<u32, 4>(0u, 512u, 576u, 584u);

fn cell_index(mip: u32, at: vec3<u32>) -> u32 {
    let side = CLOUD_GRID_BLOCK >> mip;
    return CELLS_OF_MIP[mip] + (at.z * side + at.y) * side + at.x;
}

// The cell of mip `mip` that lane `lane` makes; w: whether there is one.
fn mip_cell(mip: u32, lane: u32) -> vec4<u32> {
    let side = CLOUD_GRID_BLOCK >> mip;
    return vec4<u32>(lane % side, lane / side % side, lane / (side * side), select(0u, 1u, lane < side * side * side));
}

// The place on the map of texel `at` of square `ring`: the cell it holds of
// those about the square's centre.
fn cell_place(ring: u32, at: vec2<u32>) -> vec2<f32> {
    let r = cloud_light_grid.rings[ring];
    let low = r.xy - 0.5 * CLOUD_GRID_SIDE;
    let from_low = vec2<f32>(at) - low;
    let cell = low + from_low - CLOUD_GRID_SIDE * floor(from_low / CLOUD_GRID_SIDE);
    return (cell + 0.5) * r.z;
}

// The deck that has level `level` of the grid.
fn level_deck(level: u32) -> CloudLayerParams {
    let at = f32(level % u32(CLOUD_GRID_LEVELS));
    for (var k = 0u; k < CLOUD_MORE_DECKS; k++) {
        if !cloud_deck_on(layers, k) { continue; }
        let c = cloud_deck_params(frame.params, layers, k);
        if at < c.grid_first + c.grid_levels { return c; }
    }
    return cloud_deck_params(frame.params, layers, CLOUD_MORE_DECKS);
}

// The height of level `level` in deck `c`.
fn level_height(c: CloudLayerParams, level: u32) -> f32 {
    return (f32(level % u32(CLOUD_GRID_LEVELS)) + 0.5 - c.grid_first) / c.grid_levels;
}

@compute @workgroup_size(8, 8, 1)
fn cloud_grid_columns(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = level_deck(block_level(id.z));
    let ring = block_level(id.z) / u32(CLOUD_GRID_LEVELS);
    let at = block_texel(id, u32(CLOUD_GRID_SIDE));
    textureStore(weather_out, at, cloud_grid_square(ring, c.deck), column_weather(c, ring, at));
}

// The weather over column `at` of square `ring`.
fn column_weather(c: CloudLayerParams, ring: u32, at: vec2<u32>) -> vec4<f32> {
    let up = cloud_grid_up(c, cell_place(ring, at));
    if up.w <= 0.0 { return vec4<f32>(0.0); }
    return cloud_weather_at(c, up.xyz * c.inner, cloud_light_grid.rings[ring].z);
}

@compute @workgroup_size(8, 8, 1)
fn cloud_grid_density(
    @builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
) {
    let from_level = block_level(id.z);
    let c = level_deck(from_level);
    let ring = from_level / u32(CLOUD_GRID_LEVELS);
    let column = block_texel(id, u32(CLOUD_GRID_SIDE));
    let corner = block_texel(group, u32(CLOUD_GRID_SIDE) / CLOUD_GRID_BLOCK) * CLOUD_GRID_BLOCK;
    let up = cloud_grid_up(c, cell_place(ring, column)).xyz;
    let weather = column_weather(c, ring, column);
    let footprint = cloud_light_grid.rings[ring].z;
    for (var k = 0u; k < CLOUD_GRID_BLOCK; k++) {
        let level = from_level + k;
        let h = level_height(c, level);
        let x = up * (c.inner + h / c.inv_thickness);
        let d = cloud_densities_under(c, x, h, weather, footprint, true);
        cells[cell_index(0u, vec3<u32>(local.xy, k))] = vec4<f32>(d, 0.0, 0.0);
        textureStore(density_out, vec3<u32>(column, level), packed(d));
    }
    for (var mip = 1u; mip < 4u; mip++) {
        workgroupBarrier();
        let cell = mip_cell(mip, lane);
        if cell.w == 0u { continue; }
        var sum = vec2<f32>(0.0);
        for (var k = 0u; k < 8u; k++) { sum += cells[cell_index(mip - 1u, finer_cell(cell.xyz, k))].xy; }
        let mean = sum / 8.0;
        cells[cell_index(mip, cell.xyz)] = vec4<f32>(mean, 0.0, 0.0);
        let at = (vec3<u32>(corner, from_level) >> vec3<u32>(mip)) + cell.xyz;
        switch mip {
            case 1u: { textureStore(density_mip_1, at, packed(mean)); }
            case 2u: { textureStore(density_mip_2, at, packed(mean)); }
            default: { textureStore(density_mip_3, at, packed(mean)); }
        }
    }
}

// Cell `k` of the eight that cell `at` of the next mip is the mean of.
fn finer_cell(at: vec3<u32>, k: u32) -> vec3<u32> {
    return 2u * at + (vec3<u32>(k, k >> 1u, k >> 2u) & vec3<u32>(1u));
}

// The optical depth from a droplet at `x`, `way` km along `toward`: through the
// billow it is in, as wide as `cloud_clump`, then through the mean of the
// cells. Where cells are wider than billows, their mean is mostly clear air.
fn depth_along(c: CloudLayerParams, x: vec3<f32>, toward: vec3<f32>, way: f32, count: u32) -> f32 {
    let rise = dot(normalize(x), toward);
    let own = cloud_clump(c) / sqrt(max(1.0 - rise * rise, 1e-4));
    var travelled = 0.0;
    var sum = 0.0;
    for (var j = 1u; j <= count; j++) {
        let part = f32(j) / f32(count);
        let to = way * part * part;
        let step = to - travelled;
        let place = cloud_grid_place(c, x + toward * (travelled + 0.5 * step));
        let d = unpacked(cloud_grid_at(density, c, place, 0.3 * step));
        sum += mix(d.x, d.y, clamp((own - travelled) / step, 0.0, 1.0)) * step;
        travelled = to;
    }
    return sum * c.extinction;
}

// The optical depth from `x` along `toward` through the sky's other decks than `c`:
// how much of the way is in each (as far as CLOUD_GRID_SLANT), by their cells' mean.
fn depth_of_others(c: CloudLayerParams, x: vec3<f32>, toward: vec3<f32>) -> f32 {
    var depth = 0.0;
    if !c.among { return depth; }
    for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) {
        if k == c.deck || !cloud_deck_on(layers, k) { continue; }
        let other = cloud_deck_params(frame.params, layers, k);
        let way = cloud_layer_segment(other, x, toward);
        let long = min(way.y - way.x, 1.0 / (other.inv_thickness * CLOUD_GRID_SLANT));
        if long <= 0.0 { continue; }
        let step = long / f32(CLOUD_GRID_DECK_STEPS);
        var sum = 0.0;
        for (var j = 0u; j < CLOUD_GRID_DECK_STEPS; j++) {
            let place = cloud_grid_place(other, x + toward * (way.x + (f32(j) + 0.5) * step));
            sum += unpacked(cloud_grid_at(density, other, place, step)).x;
        }
        depth += sum * step * other.extinction;
    }
    return depth;
}

// The light of the cell at height `h` of a column that stands along `up`, whose
// clouds are as dense as `own`.
fn cell_light(c: CloudLayerParams, up: vec3<f32>, h: f32, own: f32) -> vec4<f32> {
    let x = up * (c.inner + h / c.inv_thickness);
    var out = vec4<f32>(own, 1.0, 1.0, 1.0);
    for (var i = 0u; i < CLOUD_GRID_LIGHTS; i++) {
        let light = cloud_light_grid.lights[i];
        if light.w < 0.0 { continue; }
        let sine = dot(up, light.xyz);
        let way = select(h, 1.0 - h, sine > 0.0) / (c.inv_thickness * max(abs(sine), CLOUD_GRID_SLANT));
        out[1u + i] = cloud_open(depth_along(c, x, light.xyz, way, CLOUD_GRID_LIGHT_STEPS) + depth_of_others(c, x, light.xyz));
    }
    out.w = cloud_open(depth_along(c, x, up, (1.0 - h) / c.inv_thickness, CLOUD_GRID_SKY_STEPS) + depth_of_others(c, x, up));
    return out;
}

@compute @workgroup_size(8, 8, 1)
fn cloud_grid_light(
    @builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>,
) {
    let from_level = block_level(id.z);
    let c = level_deck(from_level);
    let column = block_texel(id, u32(CLOUD_GRID_SIDE));
    let corner = block_texel(group, u32(CLOUD_GRID_SIDE) / CLOUD_GRID_BLOCK) * CLOUD_GRID_BLOCK;
    let up = cloud_grid_up(c, cell_place(from_level / u32(CLOUD_GRID_LEVELS), column));
    for (var k = 0u; k < CLOUD_GRID_BLOCK; k++) {
        let at = vec3<u32>(column, from_level + k);
        let h = level_height(c, at.z);
        var light = vec4<f32>(0.0, 1.0, 1.0, 1.0);
        if up.w > 0.0 { light = cell_light(c, up.xyz, h, unpacked(textureLoad(density, at, 0)).y); }
        cells[cell_index(0u, vec3<u32>(local.xy, k))] = light;
        textureStore(light_out, at, light);
    }
    for (var mip = 1u; mip < 4u; mip++) {
        workgroupBarrier();
        let cell = mip_cell(mip, lane);
        if cell.w == 0u { continue; }
        var sum = vec4<f32>(0.0);
        var whole = 0.0;
        for (var k = 0u; k < 8u; k++) {
            let finer = cells[cell_index(mip - 1u, finer_cell(cell.xyz, k))];
            // Where there is no cloud at all, all alike.
            let weight = finer.x + 1e-4;
            sum += vec4<f32>(weight, weight * finer.yzw);
            whole += finer.x;
        }
        let mean = vec4<f32>(whole / 8.0, sum.yzw / sum.x);
        cells[cell_index(mip, cell.xyz)] = mean;
        let at = (vec3<u32>(corner, from_level) >> vec3<u32>(mip)) + cell.xyz;
        switch mip {
            case 1u: { textureStore(light_mip_1, at, mean); }
            case 2u: { textureStore(light_mip_2, at, mean); }
            default: { textureStore(light_mip_3, at, mean); }
        }
    }
}
