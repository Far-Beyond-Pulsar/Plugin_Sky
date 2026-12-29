//! The clouds' light networks (`src/shaders/cloud_light.wgsl`) against light
//! path traced through the clouds' own density, and the way they are made
//! from it. Skipped without a GPU.

use helio_network_fit::{fit, Examples, Network, Output, Schedule};

mod common;
use common::cloud_truth::{sky, CloudTruth, Point, ALBEDOS, SHOWN};

/// The networks as the shaders have them, in the order of [`Point::light`]: of
/// a sun, of the sky and of the ground.
const SUN: (&str, &str) = (
    "cloud_sun_network",
    include_str!("../src/shaders/cloud_sun_network.wgsl"),
);
const SKY: (&str, &str) = (
    "cloud_sky_network",
    include_str!("../src/shaders/cloud_sky_network.wgsl"),
);
const GROUND: (&str, &str) = (
    "cloud_ground_network",
    include_str!("../src/shaders/cloud_ground_network.wgsl"),
);

/// How far what is `drawn` is from the truth over `points`, as a share of it:
/// the pair for each point.
fn off(points: &[Point], drawn_and_truth: impl Fn(&Point) -> [f32; 2]) -> f32 {
    let pairs: Vec<_> = points.iter().map(drawn_and_truth).collect();
    let apart: f32 = pairs
        .iter()
        .map(|[drawn, truth]| (drawn - truth).abs())
        .sum();
    apart / pairs.iter().map(|[_, truth]| truth).sum::<f32>()
}

/// Under a high, a middle and a low sun, in clouds the networks were not
/// fitted to, what a point of them sends to the eye is nearer the truth than
/// the octaves have it by three tenths at least, the paths' noise included, and
/// the sky's and the ground's light are within a fifth of it, in clouds of
/// water and in dark ones alike. What a pixel shows is held to a quarter in
/// `cloud_trace_gpu.rs`.
#[test]
fn the_networks_light_the_clouds_as_path_traced() {
    let Some(mut truth) = CloudTruth::new(4, 256) else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let [sun, above, below] = [SUN, SKY, GROUND]
        .map(|(name, wgsl)| Network::read(wgsl).unwrap_or_else(|e| panic!("{name}: {e}")));
    const WATER: usize = ALBEDOS - 1;
    for index in 0..SHOWN {
        let sky = sky(index);
        let points = truth.trace(&sky);
        assert!(points.len() > 128, "{} points of the clouds", points.len());
        let water = |p: &Point| p.once[0] + p.light[0][WATER];
        let octaves = off(&points, |p| [p.octaves, water(p)]);
        let noise = off(&points, |p| [water(p) + p.noise, water(p)]);
        println!(
            "sun {} degrees up: octaves off by {octaves:.3}, the paths by {noise:.3}",
            sky.sun
        );
        for albedo in 0..ALBEDOS {
            let from_sun = off(&points, |p| {
                [
                    p.once[1] + sun.evaluate(&p.sun_inputs)[albedo],
                    p.once[0] + p.light[0][albedo],
                ]
            });
            let [from_sky, from_ground] = [(&above, 1), (&below, 2)].map(|(network, from)| {
                off(&points, |p| {
                    [
                        network.evaluate(&p.sky_inputs)[albedo],
                        p.light[from][albedo],
                    ]
                })
            });
            println!(
                "  albedo {albedo}: sun off by {from_sun:.3}, sky {from_sky:.3}, \
                 ground {from_ground:.3}"
            );
            assert!(
                from_sun < 0.7 * octaves,
                "sun {} degrees up, albedo {albedo}: off by {from_sun}, octaves by {octaves}",
                sky.sun
            );
            // Soot (the first) sends back a quarter of what water does, and most
            // of that straight from where the eye looks, which they are not told.
            let most = if albedo == 0 { 0.25 } else { 0.2 };
            assert!(
                from_sky < most && from_ground < most,
                "albedo {albedo}: the sky's light is off by {from_sky}, the ground's by {from_ground}"
            );
        }
    }
}

/// Fits the networks again and writes their shaders. To be run when the
/// clouds' density, their phase function or what `cloud_light.wgsl` asks
/// changes:
///
/// ```text
/// just test-crate helio-pass-sky --test cloud_light_gpu -- --ignored
/// ```
#[test]
#[ignore = "writes the networks' shaders"]
fn fit_the_networks() {
    // Skies, 64 times `GROUPS` points in each, `PATHS` from a point: more
    // skies and points, not paths, as a fit averages the paths' noise.
    const SKIES: u32 = 448;
    const GROUPS: u32 = 4;
    const PATHS: u32 = 64;
    let mut truth = CloudTruth::new(GROUPS, PATHS).expect("a GPU to trace the clouds on");
    let [mut sun, mut above, mut below] = std::array::from_fn(|_| Examples::default());
    let started = std::time::Instant::now();
    for index in 0..SKIES {
        let points = truth.trace(&sky(index));
        for point in &points {
            // A sun this low goes this many times the layer's thickness
            // through it: low suns are the hardest, and few of the skies.
            let way = 1.0 / point.sun_inputs[13].abs().max(0.15);
            sun.push(index, &point.sun_inputs, &point.light[0], way);
            above.push(index, &point.sky_inputs, &point.light[1], 1.0);
            below.push(index, &point.sky_inputs, &point.light[2], 1.0);
        }
        let seconds = started.elapsed().as_secs();
        println!("sky {index}: {} points, {seconds} s", points.len());
    }
    // Only scored on: the clouds of the test above, and every fifth other.
    let held_out = |sky: u32| sky < SHOWN || sky % 5 == 1;
    let schedule = Schedule {
        epochs: 200,
        batch: 1024,
        ..Default::default()
    };
    for ((name, _), examples, hidden, about) in [
        (
            SUN,
            &sun,
            &[8usize, 8][..],
            "Light of a sun scattered more than once in a cloud towards the eye, per unit\n\
             of scattering and of the sun's irradiance, by CLOUD_ALBEDOS, for\n\
             `cloud_sun_inputs`.",
        ),
        (
            SKY,
            &above,
            &[8][..],
            "How much of an even sky above reaches the eye from a point of a cloud, by\n\
             CLOUD_ALBEDOS, for `cloud_sky_inputs`.",
        ),
        (
            GROUND,
            &below,
            &[8][..],
            "How much of an even ground below reaches the eye from a point of a cloud, by\n\
             CLOUD_ALBEDOS, for `cloud_sky_inputs`.",
        ),
    ] {
        let fit = fit(examples, hidden, Output::Square, schedule, held_out);
        println!(
            "{name}: {} numbers, off by {:?} fitted, {:?} held out",
            fit.network.numbers(),
            fit.trained,
            fit.held_out
        );
        let shader = fit.network.wgsl(
            name,
            about,
            "Made by `just test-crate helio-pass-sky --test cloud_light_gpu -- --ignored`.",
        );
        let path = format!("{}/src/shaders/{name}.wgsl", env!("CARGO_MANIFEST_DIR"));
        #[allow(clippy::disallowed_methods)] // this repository's source, not a project
        std::fs::write(path, shader).expect("writing the network's shader");
    }
}
