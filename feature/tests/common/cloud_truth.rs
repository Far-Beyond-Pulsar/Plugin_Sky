//! Light scattered more than once in the clouds, path traced through their
//! own density (`cloud_paths.wgsl`), with what the march knows at each point:
//! what the clouds' networks are fitted and held to (`cloud_light_gpu.rs`).

use helio_pass_sky::clouds::CLOUD_LIGHT_SNIPPETS;
use helio_pass_sky::{AtmosphereRow, CloudDrawing, CloudLayer, CloudLighting, PlanetWeather};

use super::quadrature::Quadrature;
use super::{gpu, read, sun, Frames, Gpu};

/// How much light the droplets keep each time, in the truth: `TRUTH_ALBEDOS`.
pub const ALBEDOS: [f32; 4] = [0.95, 0.99, 0.997, 0.9999];
const ROWS: usize = 11;
/// The first skies: the default clouds under a high, a middle and a low sun.
pub const SHOWN: u32 = 3;
const SHOWN_SUNS: [f32; SHOWN as usize] = [55.0, 25.0, 9.0];

/// A sky of the examples: its clouds, and the sun's height (degrees).
#[derive(Clone, Copy, Debug)]
pub struct Sky {
    pub clouds: CloudLayer,
    pub sun: f32,
}

/// Uniform numbers in [0, 1), the same every run.
struct Draws(u32);

impl Draws {
    fn next(&mut self) -> f32 {
        self.0 = helio_frame_api::sampling::hash(self.0);
        helio_frame_api::sampling::unit(helio_frame_api::sampling::hash(self.0 ^ 0x5bd1_e995))
    }
    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }
}

/// Skies from this on have a low sun, the hardest to light by.
const LOW: u32 = 256;

/// Sky `index`: one of the [`SHOWN`], or any a level may author, small clouds
/// too.
pub fn sky(index: u32) -> Sky {
    if let Some(sun) = SHOWN_SUNS.get(index as usize) {
        return Sky {
            clouds: CloudLayer {
                weather: PlanetWeather::calm(),
                ..CloudLayer::cumulus()
            },
            sun: *sun,
        };
    }
    let mut draws = Draws(index.wrapping_mul(0x9e37_79b9) ^ 0x51f1_5ee7);
    let thickness = draws.between(0.8, 3.5);
    // The layer's optical depth at full density, spread evenly by its log.
    let depth = (draws.between(20f32.ln(), 350f32.ln())).exp();
    let bottom_km = draws.between(0.6, 3.0);
    Sky {
        clouds: CloudLayer {
            bottom_km,
            top_km: bottom_km + thickness,
            coverage: draws.between(0.2, 0.95),
            kind: draws.next(),
            extinction: depth / thickness,
            shape_km: thickness * draws.between(1.0, 3.5),
            detail_km: thickness * draws.between(0.12, 0.45),
            erosion: draws.between(0.15, 0.6),
            weather: PlanetWeather {
                seed: index,
                cirrus: 0.0,
                ..PlanetWeather::earth()
            },
            ..CloudLayer::cumulus()
        },
        sun: match index {
            LOW.. => 5.0 + 20.0 * (index as f32 * 0.618_034).fract(),
            _ => draws.between(5.0, 85.0),
        },
    }
}

/// A point of the clouds: what the march asks there, and the light scattered
/// more than once towards the eye for each of [`ALBEDOS`].
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub sun_inputs: [f32; 16],
    pub sky_inputs: [f32; 11],
    /// Of the sun, an even sky and an even ground.
    pub light: [[f32; 3]; 4],
    /// Of the sun scattered once, and what the march has for it.
    pub once: [f32; 2],
    /// What the march's octaves give for all of the sun's.
    pub octaves: f32,
    /// The noise of the paths in the last albedo's light of the sun.
    pub noise: f32,
}

impl Point {
    /// The inputs under `albedo`: the last of the sun's, and of the sky's.
    pub fn asked(&self, albedo: f32) -> ([f32; 16], [f32; 11]) {
        let absorption = (1.0 - albedo).max(0.0).sqrt();
        let (mut sun, mut sky) = (self.sun_inputs, self.sky_inputs);
        (sun[15], sky[10]) = (absorption, absorption);
        (sun, sky)
    }
}

/// Path traces skies, one after the other, on one device.
pub struct CloudTruth {
    gpu: &'static Gpu,
    frames: Frames,
    points: wgpu::Buffer,
}

impl CloudTruth {
    /// 64 times `groups` points a sky, `paths` paths from each. None without
    /// a GPU.
    pub fn new(groups: u32, paths: u32) -> Option<Self> {
        let gpu = gpu()?;
        let kernel = format!(
            "const TRUTH_PATHS: u32 = {paths}u;\n{}\n{}",
            include_str!("cloud_paths.wgsl"),
            include_str!("cloud_truth.wgsl")
        );
        let traced = Quadrature::of(
            &gpu.device,
            None,
            &kernel,
            &CLOUD_LIGHT_SNIPPETS,
            [1, groups],
            u64::from(groups) * 64 * ROWS as u64,
        );
        let (points, ran) = (traced.depth.clone(), traced.ran.clone());
        // With the grid that the networks light the clouds by.
        let drawing = CloudDrawing {
            lighting: CloudLighting::Network,
            ..Default::default()
        };
        let (first, view) = (sky(0), super::View::default());
        let suns = [light(&first)];
        let mut frames = Frames::drawing(gpu, drawing, row(&first), 2.0, view, &suns, |graph| {
            graph.add_pass(Box::new(traced));
        });
        frames.until(|| ran.load(std::sync::atomic::Ordering::Acquire) > 0);
        Some(Self {
            gpu,
            frames,
            points,
        })
    }

    pub fn trace(&mut self, sky: &Sky) -> Vec<Point> {
        self.frames.under(row(sky), &[light(sky)]);
        // The weather of a sky is made in the frame its row comes, and read
        // by the next at the latest.
        for _ in 0..2 {
            self.frames.frame(|_| ());
        }
        read(self.gpu, &self.points)
            .chunks(ROWS)
            .filter(|rows| rows[10][3] >= 1.0)
            .map(|rows| {
                let flat = rows.as_flattened();
                Point {
                    sun_inputs: std::array::from_fn(|k| flat[k]),
                    sky_inputs: std::array::from_fn(|k| flat[16 + k]),
                    light: std::array::from_fn(|albedo| {
                        std::array::from_fn(|from| rows[7 + from][albedo])
                    }),
                    once: [rows[10][0], rows[10][1]],
                    octaves: rows[10][2],
                    noise: rows[10][3] - 1.0,
                }
            })
            .collect()
    }
}

/// The clouds along 64 times `groups` of `rays` lit by the first sun alone,
/// with no air about them: each two halves of its paths' radiance, and the
/// clouds' opacity. A pass for a graph of the atmosphere's: every frame adds
/// `paths` paths, few enough that a graphics driver does not take the card for
/// hung.
pub fn view_truth(gpu: &Gpu, rays: &wgpu::Buffer, groups: u32, paths: u32) -> Quadrature {
    let kernel = format!(
        "const TRUTH_PATHS: u32 = {paths}u;\n{}\n{}",
        include_str!("cloud_paths.wgsl"),
        include_str!("cloud_view.wgsl")
    );
    let cells = u64::from(groups) * 64;
    Quadrature::of(&gpu.device, Some(rays), &kernel, &[], [1, groups], cells)
}

fn row(sky: &Sky) -> AtmosphereRow {
    AtmosphereRow::earth().with_clouds(sky.clouds)
}

fn light(sky: &Sky) -> helio_light_api::DirectionalLight {
    sun(sky.sun, 40.0, [1.0; 3])
}
