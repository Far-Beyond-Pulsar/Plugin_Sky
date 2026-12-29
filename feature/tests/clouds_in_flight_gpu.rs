//! The clouds as they are drawn while the eye flies past them. Skipped without
//! a GPU.

use glam::Vec3;
use helio_pass_sky::{
    AtmosphereCompositePass, AtmosphereRow, CloudLayer, CloudTracePass, PlanetWeather,
};

mod common;
use common::{gpu, sun, white, Frames, Noise, View, TARGET};

/// Frames for the tables and the noise to be made in.
const FIRST: usize = 24;
/// Frames flown.
const FLOWN: u32 = 32;

/// The voxel planet's clouds.
fn clouds() -> CloudLayer {
    CloudLayer {
        weather: PlanetWeather {
            seed: 2,
            ..PlanetWeather::earth()
        },
        ..CloudLayer::cumulus()
    }
}

/// `clouds` over the planet's unlit ground, in `view` from `eye` (metres), come
/// to by `flown` a frame.
fn seen(clouds: CloudLayer, view: View, eye: Vec3, flown: Vec3) -> Vec<[f32; 4]> {
    let gpu = gpu().expect("checked by the caller");
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let suns = [sun(35.0, 30.0, [20.0; 3])];
    let mut frames = Frames::seeing(gpu, row, eye.y, view, &suns, |graph| {
        graph.add_pass(Box::new(Noise::new(gpu, white)));
        graph.add_pass(Box::new(CloudTracePass::new(&gpu.device)));
        graph.add_pass(Box::new(AtmosphereCompositePass::new(
            &gpu.device,
            TARGET,
            false,
        )));
    })
    .over_ground(row.bottom_radius);
    for _ in 0..FIRST {
        frames.frame(|_| ());
    }
    for left in (0..FLOWN).rev() {
        frames.move_to(eye - flown * left as f32);
        frames.frame(|_| ());
    }
    frames.picture()
}

/// A picture is made of the frames before it, which were seen from elsewhere:
/// it shows what the eye sees standing there, however fast it came.
#[test]
fn clouds_stay_whole_while_the_eye_flies() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let view = View {
        side: 192,
        fov_y: 0.8,
        pitch: -0.7,
    };
    let eye = Vec3::Y * 40_000.0;
    let still = seen(clouds(), view, eye, Vec3::ZERO);
    let bright: f32 = still.iter().map(|pixel| pixel[1]).sum();
    for flown in [Vec3::NEG_Y * 1000.0, Vec3::NEG_Y * 4000.0, Vec3::X * 2000.0] {
        let picture = seen(clouds(), view, eye, flown);
        let pixels = picture.iter().zip(&still);
        let off = pixels.map(|(a, b)| (a[1] - b[1]).abs()).sum::<f32>() / bright;
        println!("{flown} m a frame: off by {off}");
        // 0.09 at most as it is; 0.30 coming down with last frame's distances
        // taken for this frame's.
        assert!(off < 0.15, "{flown} m a frame: off by {off}");
    }
}

/// Far clouds take the sun's light in fewer steps than near ones. No line
/// crosses the cloud where that begins.
#[test]
fn a_cloud_is_as_bright_on_either_side_of_where_its_light_is_coarser() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let view = View {
        side: 640,
        fov_y: 0.8,
        pitch: -0.45,
    };
    let clouds = CloudLayer {
        coverage: 0.9,
        ..clouds()
    };
    let picture = seen(clouds, view, Vec3::Y * 8000.0, Vec3::ZERO);
    // Clouds fill these rows; the change is between them.
    let bright = |rows: std::ops::Range<usize>| {
        let rows = rows.flat_map(|y| &picture[y * 640..][..640]);
        rows.map(|pixel| pixel[1]).sum::<f32>()
    };
    let step = bright(96..108) / bright(126..138);
    println!("{step} times as bright beyond");
    // 0.88 as it is, and with the near steps everywhere too.
    assert!((0.85..1.15).contains(&step), "{step}");
}

/// A cloud's edge is found in the last frame where the cloud was, not where
/// the ground behind it was: no row of steps trails it as the eye moves.
#[test]
fn a_clouds_edge_is_smooth_while_the_eye_flies() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let view = View {
        side: 512,
        fov_y: 0.8,
        pitch: -0.35,
    };
    let eye = Vec3::Y * 9000.0;
    // One cloud and the ground around it.
    let cloud = |flown| {
        let picture = seen(clouds(), view, eye, flown);
        let rows = (150..278).flat_map(|y| picture[y * 512..][96..288].to_vec());
        rows.map(|pixel| pixel[1]).collect::<Vec<_>>()
    };
    let still = cloud(Vec3::ZERO);
    // How much brighter the cloud is than the ground.
    let bright = still.iter().fold(0.0_f32, |a, b| a.max(*b));
    let bright = bright - still.iter().fold(bright, |a, b| a.min(*b));
    for flown in [Vec3::Y * 100.0, Vec3::NEG_Z * 100.0] {
        let picture = cloud(flown);
        let trail = picture.iter().zip(&still);
        let trail = trail.filter(|(a, b)| *a - *b > 0.09 * bright).count();
        println!("{flown} m a frame: {trail} pixels trail the cloud");
        // 0 and 7 as it is; 420 and 70 with the last frame looked up behind the
        // cloud's edge.
        assert!(trail < 30, "{flown} m a frame: {trail} pixels");
    }
}
