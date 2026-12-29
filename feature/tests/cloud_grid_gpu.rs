//! The clouds' light grid (`src/shaders/cloud_grid.wgsl`) against their own
//! density: how much of each light the march finds by it at a point of a
//! cloud, wherever the eye is and however large the planet. Skipped without a
//! GPU.

use std::sync::atomic::Ordering;

use helio_light_api::DirectionalLight;
use helio_pass_sky::clouds::CLOUD_LIGHT_SNIPPETS;
use helio_pass_sky::{AtmosphereRow, CloudDrawing, CloudLayer, CloudLighting, PlanetWeather};

mod common;
use common::quadrature::Quadrature;
use common::{gpu, read, sun, Frames, View};

/// Groups of 64 points of clouds.
const GROUPS: u32 = 16;

/// The share of each of two lights that reaches points of the clouds `NEAR` to
/// `FAR` km from under the eye: by steps through the density as fine as its
/// noise (xy), and as the march has it (zw).
const REACHES: &str = r#"
fn reached(x: vec3<f32>, toward: vec3<f32>) -> f32 {
    let h = cloud_height(clouds, x);
    let sine = dot(normalize(x), toward);
    let way = select(h, 1.0 - h, sine > 0.0) / (clouds.inv_thickness * max(abs(sine), 0.15));
    var sum = 0.0;
    for (var i = 0u; i < 384u; i++) {
        let part = (f32(i) + 0.5) / 384.0;
        sum += cloud_density(clouds, x + toward * (way * part * part), 0.0, true).density * part;
    }
    return exp(-sum * way * clouds.extinction / 192.0);
}

@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params, layers);
    let at = id.y * 64u + id.x;
    depth[at] = vec4<f32>(-1.0);
    var seed = frame_hash(at + 77u);
    let up = normalize(sky_frame.eye.xyz);
    let east = normalize(cross(up, vec3<f32>(0.3, 0.1, 0.9)));
    for (var i = 0u; i < 256u; i++) {
        let draw = vec3<f32>(frame_unit(seed), frame_unit(frame_hash(seed ^ 0x5bd1e995u)), frame_unit(frame_hash(seed ^ 0x2f1e9a37u)));
        seed = frame_hash(seed);
        let away = mix(NEAR, FAR, draw.x) / clouds.inner;
        let turn = 6.2831853 * draw.y;
        let u = up * cos(away) + (east * cos(turn) + cross(up, east) * sin(turn)) * sin(away);
        let x = u * (clouds.inner + draw.z / clouds.inv_thickness);
        if cloud_density(clouds, x, 0.0, true).density <= 0.0 { continue; }
        let seen = cloud_density(clouds, x, FOOTPRINT, true);
        let point = cloud_light_point(clouds, x, u, seen.density, seen.height, seen.weather);
        for (var k = 0u; k < 2u; k++) {
            let toward = sky_frame.directional_lights[3u * k].xyz;
            depth[at][k] = reached(x, toward);
            depth[at][2u + k] = exp(-cloud_sun_depth(clouds, x, point, FOOTPRINT, toward, k, dot(u, toward)));
        }
        return;
    }
}
"#;

/// What reaches clouds `near` to `far` km from under an eye `eye_m` metres up:
/// for each light, its mean by the density, how far the march's mean is from it
/// and how far the march is at a point, on average.
fn reaches(
    planet_km: f32,
    eye_m: f32,
    near: f32,
    far: f32,
    suns: &[DirectionalLight; 2],
) -> [[f32; 3]; 2] {
    let gpu = gpu().expect("checked by the caller");
    let row = AtmosphereRow {
        bottom_radius: planet_km,
        top_radius: planet_km + 100.0,
        ..AtmosphereRow::earth()
    };
    let row = row.with_clouds(CloudLayer {
        coverage: 0.6,
        weather: PlanetWeather::calm(),
        ..CloudLayer::cumulus()
    });
    let footprint = 0.0015 * near.max(eye_m * 0.001);
    let kernel = format!("const GROUPS: u32 = {GROUPS}u;\nconst FOOTPRINT: f32 = {footprint:?};\nconst NEAR: f32 = {near:?};\nconst FAR: f32 = {far:?};\n{REACHES}");
    let cells = u64::from(GROUPS) * 64;
    let mut pass = Quadrature::of(
        &gpu.device,
        None,
        &kernel,
        &CLOUD_LIGHT_SNIPPETS,
        [1, GROUPS],
        cells,
    );
    // The camera.
    pass.unused = &[4];
    let (depth, ran) = (pass.depth.clone(), pass.ran.clone());
    let drawing = CloudDrawing {
        lighting: CloudLighting::Network,
        ..Default::default()
    };
    Frames::drawing(gpu, drawing, row, eye_m, View::default(), suns, |graph| {
        graph.add_pass(Box::new(pass));
    })
    .until(|| ran.load(Ordering::Acquire) > 1);
    let mut points = read(gpu, &depth);
    points.retain(|point| point[0] >= 0.0);
    assert!(points.len() > 256, "{} points of clouds", points.len());
    let count = points.len() as f32;
    std::array::from_fn(|light| {
        let mean = |of: &dyn Fn(&[f32; 4]) -> f32| points.iter().map(of).sum::<f32>() / count;
        [
            mean(&|p| p[light]),
            mean(&|p| p[2 + light] - p[light]),
            mean(&|p| (p[2 + light] - p[light]).abs()),
        ]
    })
}

/// The grid has the light of a high sun and of a low one: near an eye on the
/// ground, out where its squares are coarser, from over the clouds, from orbit
/// and on a planet a hundred times smaller than Earth.
#[test]
fn the_grid_has_the_light_that_reaches_the_clouds() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let suns = [sun(50.0, 40.0, [2.0; 3]), sun(12.0, 200.0, [1.0; 3])];
    // How far off it may be in all, and at a point: more where a cell of the
    // grid is wider than a cloud.
    for (place, planet, eye, [near, far], [most, most_at]) in [
        ("on the ground", 6360.0, 2.0, [0.0, 5.0], [0.02, 0.05]),
        ("twenty km off", 6360.0, 2.0, [18.0, 22.0], [0.02, 0.05]),
        ("eighty km off", 6360.0, 2.0, [70.0, 90.0], [0.05, 0.09]),
        ("over them", 6360.0, 12_000.0, [0.0, 10.0], [0.02, 0.05]),
        ("in orbit", 6360.0, 400_000.0, [0.0, 300.0], [0.08, 0.15]),
        ("a small planet", 60.0, 2.0, [0.0, 8.0], [0.02, 0.05]),
    ] {
        let lights = reaches(planet, eye, near, far, &suns);
        for (sun, [mean, off, apart]) in ["high", "low"].iter().zip(lights) {
            println!("{place}, the {sun} sun: {mean:.3} reaches, {off:+.3}, at a point {apart:.3}");
            assert!(
                off.abs() < most && apart < most_at,
                "{place}, the {sun} sun: off by {off}, at a point by {apart}"
            );
        }
    }
}
