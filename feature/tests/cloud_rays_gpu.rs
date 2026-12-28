//! Rays through the clouds (`helio_pass_sky::rays`) against the clouds'
//! density: the atmosphere's pass makes the weather and the noise on a real
//! device, the tracer answers a stream of rays, and as many get through as
//! the density summed along their way says light does. Skipped without a GPU.

use std::sync::atomic::Ordering;

use helio_core::graph::ports::{Io, PortDecl};
use helio_core::{PassContext, PassIo, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::{
    RayClass, SceneHit, SceneRay, SceneSurface, Stream, StreamBuffers, StreamPorts, TracerId,
};
use helio_pass_sky::rays::CloudRaysPass;
use helio_pass_sky::{AtmosphereRow, CloudLayer, PlanetWeather};

mod common;
use common::quadrature::Quadrature;
use common::{gpu, read, sun, Frames};

/// Rays of each way: a share's deviation is at most 0.003.
const EACH: u32 = 1 << 15;
/// Rows of each way's sum.
const ROWS: u32 = 1 << 14;

/// The consumer: the same rays each frame, their hits emptied.
struct Rays {
    decls: Vec<PortDecl>,
    ports: StreamPorts,
    buffers: StreamBuffers,
}

impl Rays {
    fn new(stream: &Stream, buffers: StreamBuffers) -> Self {
        let mut io = Io::default();
        Self {
            ports: stream.declare_owner(&mut io),
            decls: io.into_ports(),
            buffers,
        }
    }
}

impl RenderPass for Rays {
    fn name(&self) -> &'static str {
        "CloudTestRays"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        self.buffers.publish(&self.ports, io);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.buffers.clear(&mut ctx.graphics_cmds());
        Ok(())
    }
}

/// A way through the sky: where it starts (metres over the origin), where
/// it goes and how far (metres).
type Way = (f32, [f32; 3], f32);

struct Met {
    /// The share of the way's rays that met nothing.
    through: f32,
    /// The layer's and the cirrus' optical depth along it.
    depth: [f64; 2],
    hits: Vec<SceneHit>,
    /// The surface rows (none of an occlusion stream).
    rows: Vec<SceneSurface>,
}

/// The tracer's answers for `EACH` rays along each of `ways`, each a hair
/// off, and the density's.
fn trace(clouds: CloudLayer, class: RayClass, ways: &[Way]) -> Vec<Met> {
    let gpu = gpu().expect("checked by the caller");
    let (device, queue) = (&gpu.device, &gpu.queue);
    let rays: Vec<SceneRay> = ways
        .iter()
        .flat_map(|&(height, dir, reach)| {
            let dir = glam::Vec3::from(dir).normalize();
            let (across, up) = dir.any_orthonormal_pair();
            (0..EACH).map(move |i| {
                // Every ray its own bits: they are what seeds its draws.
                let off = (across * (i % 256) as f32 + up * (i / 256) as f32) * 1e-6;
                let dir = if i == 0 { dir } else { (dir + off).normalize() };
                SceneRay::new([0.0, height, 0.0], reach, dir.to_array(), 0)
            })
        })
        .collect();
    let stream = Stream::new("cloud_test", class, rays.len() as u32).through_media();
    let buffers = StreamBuffers::new(device, &stream);
    buffers.set_count(queue, rays.len() as u32);
    queue.write_buffer(&buffers.rays, 0, bytemuck::cast_slice(&rays));
    let (hits, surfaces) = (buffers.hits.clone(), buffers.surfaces.clone());

    let sum = Quadrature::new(device, &buffers.rays, EACH, ways.len() as u32, ROWS);
    let (depth, ran) = (sum.depth.clone(), sum.ran.clone());
    let tracer = CloudRaysPass::new(device, &stream, TracerId(3));
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let mut frames = Frames::new(gpu, row, 2.0, &[sun(50.0, 0.0, [1.0; 3])], |graph| {
        graph.add_pass(Box::new(Rays::new(&stream, buffers)));
        graph.add_pass(Box::new(tracer));
        graph.add_pass(Box::new(sum));
    });
    frames.until(|| ran.load(Ordering::Acquire) > 0);
    // The tracer's pipeline may come later than the sum's.
    frames.until(|| read(gpu, &hits).iter().any(|hit| hit[0] != 0.0));

    let depth = read(gpu, &depth);
    let hits: Vec<SceneHit> = bytemuck::pod_collect_to_vec(&read(gpu, &hits));
    let rows: Vec<SceneSurface> = surfaces.map_or(Vec::new(), |surfaces| {
        bytemuck::pod_collect_to_vec(&read(gpu, &surfaces))
    });
    let each = EACH as usize;
    hits.chunks(each)
        .zip(depth.chunks(ROWS as usize))
        .enumerate()
        .map(|(way, (hits, depth))| Met {
            through: hits.iter().filter(|hit| hit.t <= 0.0).count() as f32 / each as f32,
            depth: [0, 1].map(|k| depth.iter().map(|d| f64::from(d[k])).sum()),
            hits: hits.to_vec(),
            rows: rows.chunks(each).nth(way).map_or(Vec::new(), <[_]>::to_vec),
        })
        .collect()
}

/// A thin overcast, that light gets through some of.
fn thin(weather: PlanetWeather) -> CloudLayer {
    CloudLayer {
        extinction: 1.5,
        weather,
        ..CloudLayer::overcast()
    }
}

const WAYS: [Way; 5] = [
    (2.0, [0.0, 1.0, 0.0], 40_000.0),
    (2.0, [1.0, 0.8, 0.3], 40_000.0),
    // From inside the layer, and ending in it.
    (1200.0, [1.0, 0.02, 0.3], 40_000.0),
    (2.0, [-0.6, 1.0, 0.2], 2_000.0),
    // From above, down to the ground.
    (12_000.0, [1.0, -0.5, 0.6], 40_000.0),
];

/// Down through the layer, under it at the way's lowest point and up through
/// it again.
const PAST: Way = (3000.0, [1.0, -0.027, 0.0], 400_000.0);

/// Rays through the layer and the cirrus get through as often as their
/// density says light does, whichever stream asks.
#[test]
fn rays_get_through_clouds_as_light_does() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let cirrus = PlanetWeather {
        cirrus: 1.0,
        // Weather that brings some over the origin.
        seed: 1,
        ..PlanetWeather::earth()
    };
    let veil = CloudLayer {
        extinction: 0.02,
        ..thin(PlanetWeather::calm())
    };
    for (name, clouds, ways) in [
        ("layer", thin(PlanetWeather::calm()), &WAYS[..]),
        (
            "cirrus",
            CloudLayer {
                coverage: 0.0,
                ..thin(cirrus)
            },
            &WAYS,
        ),
        ("both", thin(cirrus), &WAYS),
        ("veil", veil, &[PAST]),
    ] {
        for class in [RayClass::Nearest, RayClass::Occlusion] {
            let met = trace(clouds, class, ways);
            println!(
                "{name}: {:?}",
                met.iter().map(|m| (m.through, m.depth)).collect::<Vec<_>>()
            );
            for (way, met) in met.iter().enumerate() {
                let want = (-met.depth[0] - met.depth[1]).exp() as f32;
                assert!(
                    (met.through - want).abs() < 0.012,
                    "{name}, way {way}, {class:?}: {} for {want}",
                    met.through
                );
            }
        }
    }
}

/// What a ray meets is the clouds': their albedo and one of the phase's two
/// lobes, by its share.
#[test]
fn a_ray_meets_the_clouds_own_scattering() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let clouds = CloudLayer {
        albedo: [1.0, 0.5, 0.25],
        ..CloudLayer::overcast()
    };
    let met = &trace(clouds, RayClass::Nearest, &WAYS[..1])[0];
    let (mut back, mut all) = (0, 0);
    for (hit, row) in met.hits.iter().zip(&met.rows) {
        if hit.t <= 0.0 {
            continue;
        }
        // The layer's bottom to the cirrus.
        assert!((990.0..9_100.0).contains(&hit.t), "{}", hit.t);
        let albedo = [row.normal & 0xffff, row.normal >> 16, row.face & 0xffff];
        for (albedo, want) in albedo.iter().zip([1.0, 0.5, 0.25]) {
            assert!((*albedo as f32 / 65535.0 - want).abs() < 1e-4, "{albedo}");
        }
        let g = (row.face as i32 >> 16) as f32 / 32767.0;
        all += 1;
        if g < 0.0 {
            back += 1;
            assert!((g + 0.3).abs() < 1e-3, "{g}");
        } else {
            assert!((g - 0.8).abs() < 1e-3, "{g}");
        }
    }
    assert!(all > EACH / 2, "{all}");
    let share = back as f32 / all as f32;
    assert!((share - 0.3).abs() < 0.015, "{share}");
}
