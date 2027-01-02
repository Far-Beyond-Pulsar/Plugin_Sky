//! The clouds seen from the camera (`CloudTracePass`), read back from a real
//! device. Skipped without a GPU.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::graph::ports::{Io, Opt, PortDecl, Texture};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::SceneRay;
use helio_light_api::DirectionalLight;
use helio_pass_sky::clouds::{ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH};
use helio_pass_sky::{AtmosphereRow, CloudDeck, CloudLayer, CloudTracePass, PlanetWeather};

mod common;
use common::cloud_truth::{view_truth, PATHS_A_FRAME};
use common::quadrature::Quadrature;
use common::{gpu, read, sun, white, Frames, Gpu, Noise, View};

/// Frames drawn: the reconstruction keeps none of what came before them.
const SETTLED: u32 = 64;
/// Metres the eye is up.
const EYE: f32 = 2.0;
/// Up at clouds from the ground, and down at them from over them.
const UP: View = View {
    side: 64,
    fov_y: 0.8,
    pitch: 0.75,
};
const DOWN: View = View { pitch: -0.9, ..UP };

const COPY: &str = r#"
@group(0) @binding(0) var colour: texture_2d<f32>;
@group(0) @binding(1) var depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> copied: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = 2u * (id.y * textureDimensions(colour).x + id.x);
    copied[i] = textureLoad(colour, id.xy, 0);
    copied[i + 1u] = textureLoad(depth, id.xy, 0);
}
"#;

/// Copies the clouds' colour and depths, once they are published.
struct Copy {
    decls: Vec<PortDecl>,
    /// The colour and the depths.
    clouds: [Opt<Texture>; 2],
    pipeline: wgpu::ComputePipeline,
    /// The clouds' pixels along a side: half the frame's.
    side: u32,
    copied: wgpu::Buffer,
    frames: Arc<AtomicU32>,
}

impl RenderPass for Copy {
    fn name(&self) -> &'static str {
        "CloudTestCopy"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let [Some(colour), Some(depth)] = self.clouds.map(|port| ctx.try_view(port)) else {
            return Ok(());
        };
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CloudTestCopy"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, wgpu::BindingResource::TextureView(&colour)),
                entry(1, wgpu::BindingResource::TextureView(&depth)),
                entry(2, self.copied.as_entire_binding()),
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(self.side.div_ceil(8), self.side.div_ceil(8), 1);
        self.frames.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

/// The clouds of `row` from `eye` metres up, under `suns`: each pixel's colour and opacity, and its
/// distances (km). `noise`: what a texel of the frame's noise holds.
fn seen(
    row: AtmosphereRow,
    eye: f32,
    view: View,
    suns: &[DirectionalLight],
    noise: impl Fn(u32) -> u8,
) -> Vec<[[f32; 4]; 2]> {
    drawn_after(SETTLED, row, eye, view, suns, noise)
}

/// The same after `settled` frames.
fn drawn_after(
    settled: u32,
    row: AtmosphereRow,
    eye: f32,
    view: View,
    suns: &[DirectionalLight],
    noise: impl Fn(u32) -> u8,
) -> Vec<[[f32; 4]; 2]> {
    drawn_with(
        settled,
        row,
        eye,
        view,
        suns,
        noise,
        |frames| frames,
        |_, _| (),
    )
}

/// The same of frames made `ready`, `each` changed before it is drawn.
#[expect(clippy::too_many_arguments)] // A view of a sky, and how it is drawn.
fn drawn_with(
    settled: u32,
    row: AtmosphereRow,
    eye: f32,
    view: View,
    suns: &[DirectionalLight],
    noise: impl Fn(u32) -> u8,
    ready: impl FnOnce(Frames) -> Frames,
    mut each: impl FnMut(&mut Frames, u32),
) -> Vec<[[f32; 4]; 2]> {
    let gpu = gpu().expect("checked by the caller");
    let device = &gpu.device;
    let side = view.side / 2;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("CloudTestCopy"),
        source: wgpu::ShaderSource::Wgsl(COPY.into()),
    });
    let copied = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CloudTestCopy"),
        size: u64::from(side * side) * 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let frames = Arc::new(AtomicU32::new(0));
    let mut io = Io::default();
    let copy = Copy {
        clouds: [ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH]
            .map(|image| io.maybe(image.name, image)),
        decls: io.into_ports(),
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("CloudTestCopy"),
            layout: None,
            module: &module,
            entry_point: Some("copy"),
            compilation_options: Default::default(),
            cache: None,
        }),
        side,
        copied: copied.clone(),
        frames: frames.clone(),
    };
    let mut drawn = ready(Frames::seeing(gpu, row, eye, view, suns, |graph| {
        graph.add_pass(Box::new(Noise::new(gpu, noise)));
        graph.add_pass(Box::new(CloudTracePass::new(device)));
        graph.add_pass(Box::new(copy));
    }));
    drawn.until(|| frames.load(Ordering::Acquire) > 0);
    while frames.load(Ordering::Acquire) < settled {
        each(&mut drawn, frames.load(Ordering::Acquire));
        drawn.frame(|_| ());
    }
    let pixels = read(gpu, &copied);
    pixels.chunks(2).map(|p| [p[0], p[1]]).collect()
}

/// The way each of the clouds' pixels of `view` looks from `eye` metres up, `reach` metres far.
fn ways(gpu: &Gpu, view: View, eye: f32, reach: f32) -> wgpu::Buffer {
    let side = view.side / 2;
    let on = |k: u32| ((k as f32 + 0.5) / side as f32 * 2.0 - 1.0) * (0.5 * view.fov_y).tan();
    let ways: Vec<SceneRay> = (0..side * side)
        .map(|i| {
            let ahead = glam::Vec3::new(on(i % side), -on(i / side), -1.0).normalize();
            let ahead = glam::Quat::from_rotation_x(view.pitch) * ahead;
            SceneRay::new([0.0, eye, 0.0], reach, ahead.to_array(), 0)
        })
        .collect();
    common::storage(gpu, "Cloud ways", bytemuck::cast_slice(&ways))
}

/// A bank of clouds just over the eye.
fn bank() -> CloudLayer {
    CloudLayer {
        bottom_km: 0.03,
        top_km: 0.07,
        coverage: 1.0,
        extinction: 600.0,
        weather_km: 0.4,
        shape_km: 0.1,
        detail_km: 0.02,
        weather: PlanetWeather::calm(),
        ..CloudLayer::overcast()
    }
}

/// What clouds hide is their own: as much with the sun up, with it under the
/// world, and with no light in the level at all.
#[test]
fn clouds_hide_as_much_whatever_lights_them() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let sky = CloudLayer {
        weather: PlanetWeather::calm(),
        ..CloudLayer::overcast()
    };
    // Every ray starts alike.
    let seen = |row, suns: &[DirectionalLight]| seen(row, EYE, View::default(), suns, |_| 0);
    for (name, clouds) in [("sky", sky), ("bank", bank())] {
        let row = AtmosphereRow::earth().with_clouds(clouds);
        let sunlit = seen(row, &[sun(50.0, 0.0, [1.0; 3])]);
        let hidden = sunlit.iter().filter(|pixel| pixel[0][3] > 0.9).count();
        assert!(hidden > 8, "{name}: clouds over {hidden} pixels");
        for (lights, suns) in [
            ("a sun under the world", vec![sun(-50.0, 0.0, [1.0; 3])]),
            ("no light", vec![]),
        ] {
            let dark = seen(row, &suns);
            for (i, (sunlit, dark)) in sunlit.iter().zip(&dark).enumerate() {
                assert!(
                    dark.as_flattened().iter().all(|v| v.is_finite()),
                    "{name}, {lights}, pixel {i}: {dark:?}, in the sun {sunlit:?}"
                );
                assert!(
                    (sunlit[0][3] - dark[0][3]).abs() < 0.01
                        && (sunlit[1][0] - dark[1][0]).abs() <= 0.01 * sunlit[1][0],
                    "{name}, {lights}, pixel {i}: {dark:?}, in the sun {sunlit:?}"
                );
            }
        }
    }
}

/// The clouds a view shows let through what their density says, their thin
/// edges too, and stand where they are: what lies behind them is laid by that
/// distance.
#[test]
fn clouds_are_as_thick_and_as_far_as_their_density_says() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let view = View {
        side: 128,
        fov_y: 0.8,
        pitch: 1.0,
    };
    let clouds = CloudLayer {
        kind: 0.85,
        coverage: 0.75,
        ..bank()
    };
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let drawn = seen(row, EYE, view, &[], white);

    let side = view.side / 2;
    let rays = ways(gpu, view, EYE, 400.0);
    // A point every 20 cm.
    let rows = 128;
    let sum = Quadrature::new(&gpu.device, &rays, 1, side * side, rows);
    let (depth, ran) = (sum.depth.clone(), sum.ran.clone());
    Frames::seeing(gpu, row, EYE, view, &[], |graph| {
        graph.add_pass(Box::new(sum))
    })
    .until(|| ran.load(Ordering::Acquire) > 0);
    let exact = read(gpu, &depth);

    // How much each pixel's own ray hides, and that times how far its clouds are.
    let exact: Vec<[f32; 2]> = exact
        .chunks(rows as usize)
        .map(|parts| {
            let [depth, far] = [0, 2].map(|k| parts.iter().map(|part| part[k]).sum::<f32>());
            let hides = 1.0 - (-depth).exp();
            [hides, hides * far / depth.max(1e-9)]
        })
        .collect();
    // The clouds are marched at half their pixels a side, so a pixel stands where those round it do,
    // each by what it hides: beside a thicker cloud a thin edge is as far as that.
    let around = |i: u32| {
        let near = |at: u32| at.saturating_sub(1)..(at + 2).min(side);
        let pixels = near(i / side).flat_map(|y| near(i % side).map(move |x| y * side + x));
        let [hide, far] = pixels.fold([0.0; 2], |sum, k| {
            [0, 1].map(|part| sum[part] + exact[k as usize][part])
        });
        far / hide
    };

    let mut off = Vec::new();
    for (i, (drawn, [hides, _])) in drawn.iter().zip(&exact).enumerate() {
        let through = 1.0 - hides;
        if !(0.02..0.98).contains(&through) {
            continue;
        }
        // What is nearer weighs more in where they are drawn.
        let (stands, far) = (drawn[1][0], around(i as u32));
        assert!(
            (0.85..1.05).contains(&(stands / far)),
            "pixel {i}, {through} through: at {stands} km, not {far}"
        );
        if (0.1..0.9).contains(&through) {
            off.push((1.0 - drawn[0][3] - through).abs());
        }
    }
    let mean = off.iter().sum::<f32>() / off.len() as f32;
    println!("{} pixels, off by {mean}", off.len());
    assert!(off.len() > 500);
    // 0.013 of it is the march's own steps; with the weather a step late, 0.030.
    assert!(mean < 0.02, "{mean}");
}

/// Seen from space, a cloud is as far as the clouds' height on its own pixel's
/// way, whatever the frame's jitter: half a pixel is kilometres there, and what
/// stands that much farther than it is, is under the sea.
#[test]
fn clouds_from_space_stand_as_high_as_they_are() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    // At the planet half way to its edge, where it falls away by a pixel's
    // width in a pixel (10 km).
    let off_centre = 8.0f32.to_radians();
    let view = View {
        side: 192,
        fov_y: 0.075,
        pitch: off_centre - std::f32::consts::FRAC_PI_2,
    };
    let up = 26_000.0;
    let weather = CloudLayer::cumulus().weather;
    let clouds = CloudLayer {
        coverage: 0.25,
        // No sheet over them.
        weather: PlanetWeather {
            cirrus: 0.0,
            ..weather
        },
        ..CloudLayer::cumulus()
    };
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let radius = row.bottom_radius;
    // The frame's jitter, each step a while: what the last frames held has it.
    let steps = [[0.4, 0.4], [-0.4, -0.4], [0.4, -0.4], [-0.4, 0.4]];
    for last in [steps[0], steps[1]] {
        let drawn = drawn_with(
            24,
            row,
            up * 1000.0,
            view,
            &[],
            white,
            |frames| frames.over_ground(radius),
            |frames, k| frames.shake(if k < 23 { steps[k as usize % 4] } else { last }),
        );
        let side = view.side / 2;
        let on = |k: u32| ((k as f32 + 0.5) / side as f32 * 2.0 - 1.0) * (0.5 * view.fov_y).tan();
        let eye = glam::DVec3::Y * f64::from(radius + up);
        let mut heights: Vec<f64> = drawn
            .iter()
            .zip(0u32..)
            .filter(|(pixel, _)| pixel[0][3] > 0.05)
            .map(|(pixel, i)| {
                let ahead = glam::Vec3::new(on(i % side), -on(i / side), -1.0).as_dvec3();
                let ahead = glam::DQuat::from_rotation_x(f64::from(view.pitch)) * ahead;
                (eye + ahead.normalize() * f64::from(pixel[1][0])).length() - f64::from(radius)
            })
            .collect();
        heights.sort_by(f64::total_cmp);
        let of = |part: f64| heights[(part * (heights.len() - 1) as f64) as usize];
        println!(
            "{} pixels, {last:?}: {:.2} {:.2} {:.2} {:.2} {:.2} km up, of {}..{}",
            heights.len(),
            of(0.0),
            of(0.01),
            of(0.5),
            of(0.99),
            of(1.0),
            clouds.bottom_km,
            clouds.top_km
        );
        assert!(heights.len() > 2000);
        assert!(
            of(0.001) > f64::from(clouds.bottom_km) - 0.3
                && of(0.999) < f64::from(clouds.top_km) + 0.3,
            "from {} to {} km up",
            of(0.001),
            of(0.999)
        );
    }
}

/// No sun comes through a thick deck: a hundredth of it is a disc brighter than
/// the clouds.
#[test]
fn thick_clouds_hide_all_of_the_sun() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let row = AtmosphereRow::earth().with_clouds(CloudLayer {
        coverage: 1.0,
        extinction: 90.0,
        weather: PlanetWeather::calm(),
        ..CloudLayer::overcast()
    });
    let view = View {
        side: 32,
        fov_y: 0.6,
        pitch: 0.7,
    };
    let drawn = seen(row, EYE, view, &[], white);
    let through = drawn.iter().map(|p| 1.0 - p[0][3]).fold(0.0, f32::max);
    assert!(through < 1e-4, "{through} of the sun comes through");
}

/// The side of a cloud has no stripes across it: the march's steps do not show.
/// It is about as rough down the picture as across it.
#[test]
fn the_side_of_a_cloud_shows_no_steps() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    // From over them. No storms, which would bring other clouds here with every
    // change to the weather.
    let clouds = CloudLayer {
        weather: PlanetWeather::calm(),
        ..CloudLayer::cumulus()
    };
    let view = View {
        side: 640,
        fov_y: 0.8,
        pitch: -0.25,
    };
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let suns = [sun(35.0, 30.0, [20.0; 3])];
    let drawn = seen(row, 5000.0, view, &suns, white);
    // On the round end of the nearest cloud.
    let (across, down) = (182..222u32, 188..228u32);
    let at = |x: u32, y: u32| drawn[(y * view.side / 2 + x) as usize][0];
    let mut bent = [0.0; 2];
    for y in down {
        for x in across.clone() {
            assert!(at(x, y)[3] > 0.95, "no cloud at {x}, {y}");
            let green = |x, y| at(x, y)[1];
            let bend = |a: f32, b: f32| (a - 2.0 * green(x, y) + b).abs();
            bent[0] += bend(green(x, y - 1), green(x, y + 1));
            bent[1] += bend(green(x - 1, y), green(x + 1, y));
        }
    }
    let stripes = bent[0] / bent[1];
    println!("{stripes} times as rough down as across");
    // 1.1 as it is, 1.8 with the weather held for three steps.
    assert!(stripes < 1.4, "{stripes}");
}

/// How far the clouds of `row` lit by `sun` alone are from the same path traced, as a share of
/// their light; then the noise of the paths, `paths` from each pixel.
fn off_the_paths(
    gpu: &'static Gpu,
    row: AtmosphereRow,
    eye: f32,
    view: View,
    sun: DirectionalLight,
    paths: u32,
) -> [f32; 2] {
    let side = view.side / 2;
    let suns = [sun];
    let traced = view_truth(gpu, &ways(gpu, view, eye, 1e6), side * side / 64);
    let (light, ran) = (traced.depth.clone(), traced.ran.clone());
    let mut frames = Frames::seeing(gpu, row, eye, view, &suns, |graph| {
        graph.add_pass(Box::new(traced));
    });
    frames.until(|| ran.load(Ordering::Acquire) > 0);
    for _ in 1..paths / PATHS_A_FRAME {
        frames.frame(|_| ());
    }
    let traced = read(gpu, &light);
    // Over blocks of pixels, for the paths' noise.
    const BLOCK: u32 = 4;
    let blocks = |of: &dyn Fn(usize) -> f32| -> Vec<f32> {
        let blocks = side / BLOCK;
        (0..blocks * blocks)
            .map(|b| {
                let corner = (b / blocks * side + b % blocks) * BLOCK;
                let pixels = (0..BLOCK * BLOCK).map(|k| corner + k / BLOCK * side + k % BLOCK);
                pixels.map(|i| of(i as usize)).sum::<f32>()
            })
            .collect()
    };
    let truth = blocks(&|i| 0.5 * (traced[i][0] + traced[i][1]));
    let off = |of: &dyn Fn(usize) -> f32| {
        let apart: f32 = blocks(of)
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b).abs())
            .sum();
        apart / truth.iter().sum::<f32>()
    };
    let noise = 0.5 * off(&|i| traced[i][0]) + 0.5 * off(&|i| traced[i][1]);
    let drawn = seen(row, eye, view, &suns, white);
    let sum = |of: &dyn Fn(usize) -> f32| (0..drawn.len()).map(of).sum::<f32>();
    println!(
        "  light {:.3} of the paths', cover {:.3} of theirs",
        sum(&|i| drawn[i][0][0]) / truth.iter().sum::<f32>(),
        sum(&|i| drawn[i][0][3]) / sum(&|i| traced[i][2]),
    );
    [off(&|i| drawn[i][0][0]), noise]
}

/// Clouds alone: no air in front of them, no sky or ground to light them.
fn no_air() -> AtmosphereRow {
    let none = [0.0; 3];
    AtmosphereRow {
        rayleigh_scattering: none,
        mie_scattering: none,
        mie_absorption: none,
        ozone_absorption: none,
        ground_albedo: none,
        ..AtmosphereRow::earth()
    }
}

/// Under a sun `elevation` degrees up, a field of clouds (`shape_km`) of droplets that keep `albedo`
/// of their light is drawn within a quarter of the light path traced through it.
fn drawn_as_path_traced(elevation: f32, albedo: f32, shape_km: f32) {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let row = no_air().with_clouds(CloudLayer {
        coverage: 0.6,
        weather: PlanetWeather::calm(),
        albedo: [albedo; 3],
        shape_km,
        ..CloudLayer::cumulus()
    });
    let sun = sun(elevation, 40.0, [10.0; 3]);
    let [off, noise] = off_the_paths(gpu, row, EYE, UP, sun, 512);
    println!("off by {off:.3}, the paths by {noise:.3}");
    assert!(off < 0.25, "off by {off}");
}

// A test each: path traced on a processor, a view takes a minute or more.

#[test]
fn clouds_under_a_high_sun_are_drawn_as_path_traced() {
    drawn_as_path_traced(55.0, 0.9999, 6.0);
}

#[test]
fn clouds_under_a_middle_sun_are_drawn_as_path_traced() {
    drawn_as_path_traced(25.0, 0.9999, 5.93);
}

#[test]
fn clouds_under_a_low_sun_are_drawn_as_path_traced() {
    drawn_as_path_traced(9.0, 0.9999, 6.0);
}

#[test]
fn brown_clouds_are_drawn_as_path_traced() {
    drawn_as_path_traced(25.0, 0.96, 6.05);
}

/// Half a sky of clouds of white droplets, 1.5 to 4 km up.
fn low_deck() -> CloudLayer {
    CloudLayer {
        coverage: 0.5,
        weather: PlanetWeather::calm(),
        albedo: [0.9999; 3],
        ..CloudLayer::cumulus()
    }
}

/// Another deck, between two heights (km).
fn deck(bottom: f32, top: f32, coverage: f32, extinction: f32, albedo: f32) -> CloudDeck {
    CloudDeck {
        bottom,
        top,
        coverage,
        kind: 0.5,
        albedo: [albedo; 3],
        extinction,
        shape_scale: 5.0,
        erosion: 0.4,
        pad: [0.0; 2],
    }
}

/// Decks of clouds over each other shade and light each other as they do path traced, under a sun
/// `elevation` degrees up. `paths` from each pixel: fewer do where more clouds are in the way.
fn decks_drawn_as_path_traced(
    layer: CloudLayer,
    decks: &[CloudDeck],
    eye: f32,
    view: View,
    elevation: f32,
    paths: u32,
) {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let row = no_air().with_clouds(layer).with_cloud_decks(decks);
    let sun = sun(elevation, 40.0, [10.0; 3]);
    let [off, noise] = off_the_paths(gpu, row, eye, view, sun, paths);
    println!("off by {off:.3}, the paths by {noise:.3}");
    assert!(off < 0.25, "off by {off}");
}

#[test]
fn a_deck_that_is_no_layer_is_drawn_as_path_traced() {
    let none = CloudLayer {
        coverage: 0.0,
        ..low_deck()
    };
    let high = deck(5.5, 7.0, 0.5, 12.0, 0.9999);
    decks_drawn_as_path_traced(none, &[high], EYE, UP, 40.0, 256);
}

#[test]
fn two_decks_from_the_ground_are_drawn_as_path_traced() {
    let high = deck(5.5, 7.0, 0.5, 12.0, 0.9999);
    decks_drawn_as_path_traced(low_deck(), &[high], EYE, UP, 55.0, 256);
}

#[test]
fn two_decks_under_a_low_sun_are_drawn_as_path_traced() {
    let high = deck(5.5, 7.0, 0.5, 12.0, 0.9999);
    decks_drawn_as_path_traced(low_deck(), &[high], EYE, UP, 20.0, 256);
}

#[test]
fn two_decks_from_over_them_are_drawn_as_path_traced() {
    let high = deck(5.5, 7.0, 0.5, 12.0, 0.9999);
    decks_drawn_as_path_traced(low_deck(), &[high], 12_000.0, DOWN, 40.0, 256);
}

#[test]
fn two_decks_that_overlap_are_drawn_as_path_traced() {
    let high = deck(2.5, 6.0, 0.5, 12.0, 0.9999);
    decks_drawn_as_path_traced(low_deck(), &[high], 12_000.0, DOWN, 40.0, 256);
}

#[test]
fn three_decks_of_three_colours_are_drawn_as_path_traced() {
    let low = CloudLayer {
        albedo: [0.96; 3],
        ..low_deck()
    };
    let decks = [
        deck(5.0, 6.5, 0.6, 20.0, 0.99),
        deck(8.0, 9.5, 0.4, 6.0, 0.9999),
    ];
    decks_drawn_as_path_traced(low, &decks, 14_000.0, DOWN, 40.0, 128);
}

/// Air that keeps some of one colour keeps it from the clouds behind it too: seen through the whole
/// of an absorbing layer, from in the air and from space, clouds have the colour that they have from
/// under it, less what the layer keeps of each channel.
#[test]
fn the_air_in_front_tints_the_clouds() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    // Per kilometre, in a tent from 10 to 40 km up: as much as 15 km of its peak.
    let keeps = [0.004, 0.02, 0.05];
    let through = keeps.map(|keeps: f32| (-15.0 * keeps).exp());
    let row = AtmosphereRow {
        ozone_absorption: keeps,
        ozone_center: 25.0,
        ozone_width: 30.0,
        ..no_air()
    }
    .with_clouds(CloudLayer {
        coverage: 1.0,
        weather: PlanetWeather::calm(),
        ..CloudLayer::overcast()
    });
    let view = View {
        side: 32,
        fov_y: 0.2,
        pitch: -1.5,
    };
    let suns = [sun(70.0, 40.0, [10.0; 3])];
    let [under, air, space] = [9.0e3, 45.0e3, 150.0e3].map(|eye| {
        let drawn = seen(row, eye, view, &suns, white);
        let light = |c: usize| drawn.iter().map(|pixel| pixel[0][c]).sum::<f32>();
        [0, 1, 2].map(light)
    });
    for (from, seen) in [("the air", air), ("space", space)] {
        for (c, name) in [(1, "green"), (2, "blue")] {
            // To red: the clouds' own light is not the same over another part of them.
            let tint = seen[c] / seen[0] / (under[c] / under[0]);
            let right = through[c] / through[0];
            println!("from {from}, {name} to red: {tint:.3}, {right:.3} by the air");
            assert!(
                (tint / right - 1.0).abs() < 0.03,
                "from {from}: {tint}, {right}"
            );
        }
    }
}

/// Clouds of a level by day, for the tests below.
fn day() -> (AtmosphereRow, DirectionalLight) {
    let clouds = CloudLayer {
        coverage: 0.6,
        weather: PlanetWeather::calm(),
        ..CloudLayer::cumulus()
    };
    let row = AtmosphereRow::earth().with_clouds(clouds);
    (row, sun(35.0, 40.0, [10.0; 3]))
}

/// From one frame to the next a still view's clouds keep their light.
#[test]
fn a_still_views_clouds_do_not_flicker() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let view = View {
        side: 96,
        fov_y: 0.8,
        pitch: 0.75,
    };
    let (row, sun) = day();
    // Each pixel is traced every fourth frame.
    let [before, after] =
        [SETTLED, SETTLED + 4].map(|n| drawn_after(n, row, EYE, view, &[sun], white));
    let (mut change, mut light) = (0.0, 0.0);
    for (before, after) in before.iter().zip(&after) {
        change += (after[0][1] - before[0][1]).abs();
        light += after[0][1];
    }
    let change = change / light;
    println!("four frames change {change:.4} of the clouds' light");
    // 0.0018 as it is.
    assert!(change < 0.0035, "{change}");
}

/// What the clouds cost by day where a view shows nothing but the sky, as many pixels as 1920x1080,
/// medians of the graph's GPU times, of the clouds' own pass and with
/// the atmosphere's, which makes the grid that their light is read from. A measurement, not a check.
#[test]
#[ignore = "a measurement on a graphics card, run on demand"]
fn what_the_clouds_light_costs() {
    let gpu = gpu().expect("a GPU to measure");
    let view = View {
        side: 1440,
        fov_y: 0.8,
        pitch: 0.75,
    };
    let (row, sun) = day();
    let mut times = Vec::new();
    let mut frames = Frames::seeing(gpu, row, EYE, view, &[sun], |graph| {
        graph.add_pass(Box::new(Noise::new(gpu, white)));
        graph.add_pass(Box::new(CloudTracePass::new(&gpu.device)));
    });
    // The grid's time is part of the atmosphere's.
    const PASSES: [&str; 3] = ["CloudTrace", "Clouds: light grid", "Atmosphere"];
    for frame in 0..320 {
        let time = frames.frame(|graph| {
            let timings = graph.profiler().get_gpu_timings();
            PASSES.map(|pass| {
                let of = timings.iter().filter(|t| t.name == pass);
                of.map(|t| t.duration_ns as f64 / 1e6).sum::<f64>()
            })
        });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        if frame >= 80 && time[0] > 0.0 {
            times.push(time);
        }
    }
    assert!(!times.is_empty(), "no times of the clouds' pass");
    type Of = fn(&[f64; 3]) -> f64;
    for (what, of) in [
        ("the clouds", (|t| t[0]) as Of),
        ("the light grid", |t| t[1]),
        ("the clouds and the atmosphere", |t| t[0] + t[2]),
    ] {
        let mut times: Vec<f64> = times.iter().map(of).collect();
        times.sort_by(f64::total_cmp);
        let at = |share: f64| times[((times.len() - 1) as f64 * share) as usize];
        println!(
            "{what}: {:.3} ms ({:.3} to {:.3}, {} frames)",
            at(0.5),
            at(0.1),
            at(0.9),
            times.len()
        );
    }
}
