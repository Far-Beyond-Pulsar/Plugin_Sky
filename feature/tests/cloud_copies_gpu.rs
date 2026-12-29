//! Seen from above, the clouds never come again beside themselves, nor in rings
//! about a place: their noise tiles, and nothing of that may show. Skipped
//! without a GPU.

use std::sync::atomic::Ordering;

use helio_pass_sky::{AtmosphereRow, CloudLayer, PlanetWeather};

mod common;
use common::quadrature::Quadrature;
use common::{gpu, read, sun, Frames};

/// Points along a side of a map.
const SIDE: usize = 192;

/// A map over the planet's top, `STEP` km from point to point: `seen` at each.
const MAP: &str = r#"
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params, layers);
    let at = id.y * 64u + id.x;
    let ground = (vec2<f32>(f32(at % SIDE), f32(at / SIDE)) - 0.5 * f32(SIDE)) * STEP;
    depth[at] = vec4<f32>(seen(normalize(vec3<f32>(ground.x, clouds.planet_radius, ground.y))));
}
"#;

/// The clouds' form, which under a calm sky is the groups' noise alone.
const GROUPS: &str = "fn seen(up: vec3<f32>) -> f32 {
    return cloud_weather_at(clouds, up * clouds.inner, 0.0).y;
}";

/// How much light the billows stop straight down, under one weather everywhere.
const BILLOWS: &str = "fn seen(up: vec3<f32>) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < 24u; i++) {
        let h = (f32(i) + 0.5) / 24.0;
        let x = up * mix(clouds.inner, clouds.outer, h);
        sum += cloud_density_under(clouds, x, h, vec4<f32>(0.5, 1.0, 0.0, 0.0), 0.0, true);
    }
    return 1.0 - exp(-sum / 24.0 * (clouds.outer - clouds.inner) * clouds.extinction);
}";

/// Rings of the planet about a place where its ground lies along the noise
/// `TURN` turns: `RINGS` of them, over which the ground falls away by `TILES`
/// tiles of that noise. In each, how much 256 columns hide from 2,000 km up,
/// where a pixel is 3 km.
const ROUND: &str = r#"
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params, layers);
    let up = normalize(transpose(TURN)[1]);
    let east = normalize(cross(up, vec3<f32>(0.31, 0.12, 0.9)));
    let turned = (f32((id.y % 4u) * 64u + id.x) + 0.5) / 256.0 * 6.2831853;
    let fall = (f32(id.y / 4u) + 0.5) / f32(RINGS) * TILES * TILE;
    let along = 1.0 - fall / clouds.inner;
    let u = up * along + sqrt(1.0 - along * along) * (east * cos(turned) + cross(up, east) * sin(turned));
    var sum = 0.0;
    for (var i = 0u; i < 48u; i++) {
        let h = (f32(i) + 0.5) / 48.0;
        sum += cloud_density(clouds, u * mix(clouds.inner, clouds.outer, h), 3.0, true).density;
    }
    depth[id.y * 64u + id.x] = vec4<f32>(1.0 - exp(-sum / 48.0 * (clouds.outer - clouds.inner) * clouds.extinction));
}
"#;

fn map(seen: &str, unused: &'static [u32], step: f32) -> Vec<f32> {
    let kernel = format!("const SIDE: u32 = {SIDE}u;\nconst STEP: f32 = {step:?};\n{seen}\n{MAP}");
    points(&kernel, unused, SIDE * SIDE)
}

/// What `kernel` finds at `count` points.
fn points(kernel: &str, unused: &'static [u32], count: usize) -> Vec<f32> {
    let gpu = gpu().expect("checked by the caller");
    let row = AtmosphereRow::earth().with_clouds(CloudLayer {
        kind: 0.5,
        weather: PlanetWeather::calm(),
        ..CloudLayer::cumulus()
    });
    let groups = [1, count as u32 / 64];
    let mut map = Quadrature::of(&gpu.device, None, kernel, &[], groups, count as u64);
    map.unused = unused;
    let (seen, ran) = (map.depth.clone(), map.ran.clone());
    let suns = [sun(50.0, 0.0, [1.0; 3])];
    let mut frames = Frames::new(gpu, row, 2.0, &suns, |graph| graph.add_pass(Box::new(map)));
    frames.until(|| ran.load(Ordering::Acquire) > 0);
    read(gpu, &seen).iter().map(|at| at[0]).collect()
}

/// How like itself a map is when it is moved by `(i, j)` points: 1 the same, 0
/// no more than any two maps.
fn likeness(map: &[f32], i: usize, j: isize) -> f32 {
    let across = j.unsigned_abs();
    let (from, to) = if j < 0 { (across, 0) } else { (0, across) };
    let (mut both, mut one, mut two) = (0.0, 0.0, 0.0);
    for y in 0..SIDE - i {
        let a = &map[y * SIDE + from..][..SIDE - across];
        let b = &map[(y + i) * SIDE + to..][..SIDE - across];
        for (a, b) in a.iter().zip(b) {
            both += a * b;
            one += a * a;
            two += b * b;
        }
    }
    both / (one * two).sqrt()
}

/// The most like itself that the map is when moved by `near` points or more, to
/// half its side, and by how many.
fn copy(mut map: Vec<f32>, near: usize) -> (f32, usize, isize) {
    let mean = map.iter().sum::<f32>() / map.len() as f32;
    map.iter_mut().for_each(|v| *v -= mean);
    let half = SIDE as isize / 2;
    let moves = (0..=half).flat_map(|i| (-half..=half).map(move |j| (i, j)));
    moves
        .filter(|(i, j)| i * i + j * j >= (near * near) as isize)
        .map(|(i, j)| (likeness(&map, i as usize, j), i as usize, j))
        .fold(
            (0.0, 0, 0),
            |most, at| if at.0 > most.0 { at } else { most },
        )
}

/// Read flat, each noise is the same again a tile away: 1 of 1.
#[test]
fn no_cloud_comes_again_beside_itself() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let layer = CloudLayer::cumulus();
    // Each with the bindings it leaves out: the camera, and the noise of the other.
    for (name, seen, unused, tile) in [
        (
            "groups",
            GROUPS,
            &[4, 9, 10, 15, 16, 17][..],
            layer.weather_km,
        ),
        (
            "billows",
            BILLOWS,
            &[4, 7, 8, 13, 15, 16, 17][..],
            layer.shape_km,
        ),
    ] {
        let step = tile / 16.0;
        let (like, i, j) = copy(map(seen, unused, step), 12);
        let (x, z) = (j as f32 * step, i as f32 * step);
        println!("{name}: at most {like:.2} like itself, {x} and {z} km away");
        assert!(
            like < 0.35,
            "{name}: {like} like itself, {x} and {z} km away"
        );
    }
}

/// A sphere cuts a volume that tiles in rings, one for each tile that its ground
/// falls away. Read along the ground the rings are 0.026 to 0.037 stronger and
/// weaker than their mean; 256 columns of clouds that know no rings, up to 0.01.
#[test]
fn the_planet_shows_no_rings() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    const TILES: usize = 4;
    const RINGS: usize = 64;
    let layer = CloudLayer::cumulus();
    let cells = PlanetWeather::calm().mesoscale_km;
    for (name, turn, tile) in [
        ("billows", "CLOUD_TURN", layer.shape_km),
        ("groups", "CLOUD_TURN", layer.weather_km),
        ("cells", "CLOUD_MESO_TURN_A", cells),
        (
            "fine cells",
            "CLOUD_MESO_TURN_B",
            cells / std::f32::consts::GOLDEN_RATIO,
        ),
    ] {
        let kernel = format!(
            "const RINGS: u32 = {RINGS}u;\nconst TILES: f32 = {TILES}.0;\nconst TILE: f32 = {tile:?};\n{}",
            ROUND.replace("TURN", turn)
        );
        let hides = points(&kernel, &[4, 15, 16, 17], RINGS * 256);
        let mean = hides.iter().sum::<f32>() / hides.len() as f32;
        // The part of the rings that comes again with every tile.
        let (mut a, mut b) = (0.0, 0.0);
        for (i, ring) in hides.chunks(256).enumerate() {
            let more = ring.iter().sum::<f32>() / 256.0 - mean;
            let angle = (i as f32 + 0.5) / RINGS as f32 * TILES as f32 * std::f32::consts::TAU;
            a += more * angle.cos();
            b += more * angle.sin();
        }
        let rings = a.hypot(b) * 2.0 / RINGS as f32;
        println!("{name}: rings of {rings:.4} about {mean:.3}");
        assert!(mean > 0.3 && rings < 0.015, "{name}: rings of {rings}");
    }
}
