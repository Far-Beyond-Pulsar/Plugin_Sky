// The clouds' light grid: what a point of a cloud asks of the cloud round it.
// A volume round the camera with the clouds' mean density and how much of each
// light, and of the sky above, reaches it, kept at several widths by its mips
// (`cloud_grid_build.wgsl` makes it). Needs `atmosphere_clouds` and
// bindings named `cloud_light` (texture_3d<f32>, read by `cloud_noise_sampler`),
// `cloud_light_weather` (texture_2d_array<f32>, the weather over each square's
// cells) and `cloud_light_grid` (`CloudLightGrid`).
//
// It is CLOUD_GRID_RINGS squares about the camera, each wider and coarser than
// the one before, stacked in one texture. A square is laid on the planet's
// sphere: across it are the coordinates of a stereographic map about `up`, up
// it is the height in the cloud layer. Its cells stay on the planet and wrap
// round the texture, so those the camera keeps in reach are never moved.
//
// A texel: x the mean density (0..1), y and z the share of each of
// `CloudLightGrid.lights` that reaches the clouds there (over a mip's cells, by
// their density), w how open the sky above is (`cloud_sky_open`).

const CLOUD_GRID_RINGS: u32 = 4u;
// Cells along a square, and up the layer.
const CLOUD_GRID_SIDE: f32 = 128.0;
const CLOUD_GRID_LEVELS: f32 = 32.0;
// The coarsest mip: its cells are eight of the finest.
const CLOUD_GRID_MIPS: f32 = 3.0;
// Of a square's half side: where it starts to give way to the next, and where
// it has.
const CLOUD_GRID_FADE: vec2<f32> = vec2<f32>(0.6, 0.75);
// The lights it follows: the brightest.
const CLOUD_GRID_LIGHTS: u32 = 2u;

struct CloudLightGrid {
    // The map's axes; up.w: the layer's inner radius (km), 0 before there is
    // a grid.
    up: vec4<f32>,
    east: vec4<f32>,
    north: vec4<f32>,
    // Each square's centre (xy, in cells, whole numbers) and cell (z, km).
    rings: array<vec4<f32>, CLOUD_GRID_RINGS>,
    // Towards each light; w: its place in `SkyFrame.directional_lights`, below
    // zero for none.
    lights: array<vec4<f32>, CLOUD_GRID_LIGHTS>,
    // This frame's work: the first of its blocks (eight levels of a square) and
    // how many, then the block the next frame goes on from.
    blocks: vec4<u32>,
}

// How open the sky is through a cloud of optical depth `od`: about what a
// thick cloud lets through.
fn cloud_sky_open(od: f32) -> f32 { return 1.0 / (1.0 + 0.25 * od); }
fn cloud_sky_depth(open: f32) -> f32 { return 4.0 / max(open, 1e-4) - 4.0; }

// Where planet-relative point `x` (km) is on the map: xy (km), and its height
// in the layer.
fn cloud_grid_place(c: CloudLayerParams, x: vec3<f32>) -> vec3<f32> {
    let r = length(x);
    let u = x / r;
    let wide = 2.0 * c.inner / max(1.0 + dot(u, cloud_light_grid.up.xyz), 1e-3);
    return vec3<f32>(
        dot(u, cloud_light_grid.east.xyz) * wide,
        dot(u, cloud_light_grid.north.xyz) * wide,
        (r - c.inner) * c.inv_thickness,
    );
}

// The unit direction at `p` (km) on the map, and whether it is on the planet's
// near half (w).
fn cloud_grid_up(c: CloudLayerParams, p: vec2<f32>) -> vec4<f32> {
    let q = p / c.inner;
    let s = dot(q, q);
    let u = (cloud_light_grid.up.xyz * (4.0 - s)
        + 4.0 * (cloud_light_grid.east.xyz * q.x + cloud_light_grid.north.xyz * q.y)) / (4.0 + s);
    return vec4<f32>(u, select(0.0, 1.0, s <= 4.0));
}

// How near `p` is to the edge of square `ring`: 0 at its centre, 1 there.
fn cloud_grid_edge(ring: u32, p: vec2<f32>) -> f32 {
    let r = cloud_light_grid.rings[ring];
    let away = abs(p / r.z - r.xy);
    return max(away.x, away.y) * (2.0 / CLOUD_GRID_SIDE);
}

// The cell (km) of the finest square that reaches `place`.
fn cloud_grid_cell(place: vec3<f32>) -> f32 {
    var ring = 0u;
    while ring < CLOUD_GRID_RINGS - 1u && cloud_grid_edge(ring, place.xy) >= CLOUD_GRID_FADE.y { ring++; }
    return cloud_light_grid.rings[ring].z;
}

fn cloud_grid_in(grid: texture_3d<f32>, ring: u32, place: vec3<f32>, width: f32) -> vec4<f32> {
    let cell = cloud_light_grid.rings[ring].z;
    let mip = min(log2(max(width / cell, 1.0)), CLOUD_GRID_MIPS);
    let margin = 0.5 * exp2(ceil(mip)) / CLOUD_GRID_LEVELS;
    let level = clamp(place.z, margin, 1.0 - margin);
    return textureSampleLevel(grid, cloud_noise_sampler,
        vec3<f32>(place.xy / (cell * CLOUD_GRID_SIDE), (f32(ring) + level) / f32(CLOUD_GRID_RINGS)), mip);
}

// The grid at `place` (`cloud_grid_place`), over about `width` km: of the
// finest square that reaches there and has cells that wide.
fn cloud_grid_at(grid: texture_3d<f32>, place: vec3<f32>, width: f32) -> vec4<f32> {
    let last = CLOUD_GRID_RINGS - 1u;
    var ring = 0u;
    var edge = cloud_grid_edge(0u, place.xy);
    while ring < last && (edge >= CLOUD_GRID_FADE.y || width > cloud_light_grid.rings[ring].z * 1.01 * exp2(CLOUD_GRID_MIPS)) {
        ring++;
        edge = cloud_grid_edge(ring, place.xy);
    }
    let value = cloud_grid_in(grid, ring, place, width);
    if edge <= CLOUD_GRID_FADE.x || ring == last { return value; }
    return mix(value, cloud_grid_in(grid, ring + 1u, place, width), smoothstep(CLOUD_GRID_FADE.x, CLOUD_GRID_FADE.y, edge));
}

// The weather (`cloud_weather_at`) at `place`, as the grid's cells have it: one
// lookup in place of the noise's, for what may be a cell wide of the mark.
fn cloud_grid_weather(squares: texture_2d_array<f32>, place: vec3<f32>) -> vec2<f32> {
    var ring = 0u;
    while ring < CLOUD_GRID_RINGS - 1u && cloud_grid_edge(ring, place.xy) >= CLOUD_GRID_FADE.y { ring++; }
    let uv = place.xy / (cloud_light_grid.rings[ring].z * CLOUD_GRID_SIDE);
    return textureSampleLevel(squares, cloud_noise_sampler, uv, ring, 0.0).xy;
}
