//! The clouds from far away: a pixel that holds many clouds hides as much of
//! what is under them as they do seen close. Skipped without a GPU.

use std::sync::atomic::Ordering;

use helio_pass_sky::clouds::CLOUD_LIGHT_SNIPPETS;
use helio_pass_sky::{AtmosphereRow, CloudLayer, PlanetWeather};

mod common;
use common::quadrature::Quadrature;
use common::{gpu, read, sun, Frames, View};

/// Columns through the layer, 64 to a group.
const GROUPS: u32 = 32;

/// How much each column hides, straight through, within `ACROSS` km from under
/// the eye: seen as fine as the noise (x), and under a footprint of 3, 12 and
/// 50 km.
const HIDES: &str = r#"
fn hides(u: vec3<f32>, footprint: f32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < 96u; i++) {
        let h = (f32(i) + 0.5) / 96.0;
        sum += cloud_density(clouds, u * (clouds.inner + h / clouds.inv_thickness), footprint, true).density;
    }
    return 1.0 - exp(-sum / 96.0 * clouds.extinction / clouds.inv_thickness);
}

@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params);
    let at = id.y * 64u + id.x;
    let seed = frame_hash(at + 77u);
    let up = normalize(sky_frame.eye.xyz);
    let east = normalize(cross(up, vec3<f32>(0.3, 0.1, 0.9)));
    let off = (vec2<f32>(frame_unit(seed), frame_unit(frame_hash(seed ^ 0x5bd1e995u))) - 0.5) * 2.0 * ACROSS / clouds.inner;
    let u = normalize(up + east * off.x + cross(up, east) * off.y);
    depth[at] = vec4<f32>(hides(u, 0.0), hides(u, 3.0), hides(u, 12.0), hides(u, 50.0));
}
"#;

#[test]
fn clouds_hide_as_much_from_far_away() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let cumulus = CloudLayer::cumulus();
    let kernel = format!("const GROUPS: u32 = {GROUPS}u;\nconst ACROSS: f32 = 200.0;\n{HIDES}");
    let mut pass = Quadrature::of(
        &gpu.device,
        None,
        &kernel,
        &CLOUD_LIGHT_SNIPPETS,
        [1, GROUPS],
        u64::from(GROUPS) * 64,
    );
    // The camera and the light grid.
    pass.unused = &[4, 15, 16, 17];
    let (depth, ran) = (pass.depth.clone(), pass.ran.clone());
    let suns = [sun(50.0, 40.0, [2.0; 3])];
    let sky = |layer| AtmosphereRow::earth().with_clouds(layer);
    let mut frames = Frames::seeing(gpu, sky(cumulus), 2.0, View::default(), &suns, |graph| {
        graph.add_pass(Box::new(pass));
    });
    frames.until(|| ran.load(Ordering::Acquire) > 0);
    let mut worst = 0.0f32;
    for (name, layer) in [
        ("cumulus", cumulus),
        ("overcast", CloudLayer::overcast()),
        (
            "towers",
            CloudLayer {
                top_km: 12.0,
                ..cumulus
            },
        ),
        (
            "thin",
            CloudLayer {
                extinction: 3.0,
                ..cumulus
            },
        ),
        (
            "small billows",
            CloudLayer {
                shape_km: 2.0,
                detail_km: 0.3,
                ..cumulus
            },
        ),
        (
            "stratus",
            CloudLayer {
                kind: 0.0,
                ..cumulus
            },
        ),
    ] {
        for coverage in [0.05, 0.3, 0.5, 0.8, 0.95] {
            let layer = CloudLayer {
                coverage,
                weather: PlanetWeather::calm(),
                ..layer
            };
            frames.under(sky(layer), &suns);
            // The weather of a sky is made in the frame its row comes, and read by the next.
            for _ in 0..2 {
                frames.frame(|_| ());
            }
            let columns = read(gpu, &depth);
            let mean = |k: usize| columns.iter().map(|c| c[k]).sum::<f32>() / columns.len() as f32;
            let [close, near, far, space] = [0, 1, 2, 3].map(mean);
            println!("{name}, cover {coverage}: {close:.3} close, under 3 km {near:.3}, 12 km {far:.3}, 50 km {space:.3}");
            for afar in [near, far, space] {
                worst = worst.max((afar - close).abs());
            }
        }
    }
    println!("worst {worst:.3}");
    assert!(worst < 0.1, "off by {worst}");
}
