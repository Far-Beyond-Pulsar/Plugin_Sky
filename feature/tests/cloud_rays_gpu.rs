//! Rays through the clouds (`helio_pass_sky::rays`) against the clouds'
//! density: the atmosphere's pass makes the weather and the noise on a real
//! device, the tracer answers a stream of rays, and as many get through as
//! the density summed along their way says light does. Skipped without a GPU.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Texture};
use helio_core::{PassContext, PassIo, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sky::SKY_FRAME;
use helio_frame_api::rays::stream::{
    self, RayClass, SceneHit, SceneRay, SceneSurface, Stream, StreamBuffers, StreamPorts, TracerId,
};
use helio_pass_sky::atmosphere::{SKY_LAYERS, SKY_LAYERS_SNIPPET, SKY_SNIPPET};
use helio_pass_sky::clouds::{
    ATMOSPHERE_CLOUD_DETAIL, ATMOSPHERE_CLOUD_PLANET_WEATHER, ATMOSPHERE_CLOUD_SHAPE,
    ATMOSPHERE_CLOUD_WEATHER, CLOUDS_SNIPPET,
};
use helio_pass_sky::rays::CloudRaysPass;
use helio_pass_sky::{AtmosphereRow, CloudLayer, PlanetWeather};

mod common;
use common::{gpu, read, sun, Frames};

/// Rays of each way: a share's deviation is at most 0.003.
const EACH: u32 = 1 << 15;
/// Points of each way's sum, a workgroup's of 64 rows each.
const ROWS: u32 = 1 << 14;
const POINTS: u32 = 16;

/// The optical depth of each way (the first ray of its run): the layer's
/// density by quadrature, the cirrus' depth where the way crosses its sheet.
const QUADRATURE: &str = r#"
@group(0) @binding(13) var<storage, read_write> depth: array<vec4<f32>>;
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params, layers);
    let ray = rays[id.y * EACH];
    let o = from_planet(ray.origin);
    let reach = ray.t_max * 0.001;
    let part = reach / f32(ROWS * POINTS);
    var sum = 0.0;
    for (var i = 0u; i < POINTS; i++) {
        let t = (f32(id.x * POINTS + i) + 0.5) * part;
        sum += cloud_density(clouds, o + ray.dir * t, 0.0, true).x;
    }
    var sheet = 0.0;
    if id.x == 0u && clouds.cirrus > 0.0 {
        let met = ray_sphere(o, ray.dir, clouds.cirrus_radius);
        for (var k = 0u; k < 2u; k++) {
            if met[k] <= 0.0 || met[k] >= reach { continue; }
            let x = o + ray.dir * met[k];
            sheet += cirrus_depth(clouds, x, 0.0) / abs(dot(normalize(x), ray.dir));
        }
    }
    depth[id.y * ROWS + id.x] = vec4<f32>(sum * part * clouds.extinction, sheet, 0.0, 0.0);
}
"#;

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

/// What of the sky the sum reads: its frame, its layers, and the clouds'
/// weather and noise.
struct SkyPorts {
    buffers: [Port<Buffer>; 2],
    volumes: [Port<Texture>; 4],
}

impl SkyPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            buffers: [SKY_FRAME, SKY_LAYERS].map(|buffer| io.read(buffer.name, buffer)),
            volumes: [
                ATMOSPHERE_CLOUD_PLANET_WEATHER,
                ATMOSPHERE_CLOUD_WEATHER,
                ATMOSPHERE_CLOUD_SHAPE,
                ATMOSPHERE_CLOUD_DETAIL,
            ]
            .map(|volume| io.read(volume.name, volume)),
        }
    }
}

/// Sums the density along each way, once the atmosphere has published it.
struct Quadrature {
    decls: Vec<PortDecl>,
    sky: SkyPorts,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    rays: wgpu::Buffer,
    ways: u32,
    depth: wgpu::Buffer,
    ran: Arc<AtomicBool>,
}

impl RenderPass for Quadrature {
    fn name(&self) -> &'static str {
        "CloudTestQuadrature"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !ctx.written(self.sky.buffers[0]) {
            return Ok(());
        }
        let [frame, layers] = self.sky.buffers.map(|port| ctx.buffer(port));
        let textures = self.sky.volumes.map(|port| ctx.view(port));
        let mut entries = vec![
            (1, self.rays.as_entire_binding()),
            (4, ctx.camera.as_entire_binding()),
            (5, frame.as_entire_binding()),
            (6, layers.as_entire_binding()),
            (11, wgpu::BindingResource::Sampler(&self.sampler)),
            (13, self.depth.as_entire_binding()),
        ];
        for (binding, view) in (7..).zip(&textures) {
            entries.push((binding, wgpu::BindingResource::TextureView(view)));
        }
        let entries: Vec<_> = entries
            .into_iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CloudTestQuadrature"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(ROWS / 64, self.ways, 1);
        self.ran.store(true, Ordering::Release);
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

    let source = format!(
        "{}\nconst EACH: u32 = {EACH}u;\nconst ROWS: u32 = {ROWS}u;\nconst POINTS: u32 = {POINTS}u;\n{QUADRATURE}",
        include_str!("../src/shaders/cloud_rays.wgsl")
    );
    let module = helio_core::shader::module_with(
        device,
        "Cloud quadrature",
        &source,
        &[
            helio_frame_api::sampling::HASH_SNIPPET,
            stream::SNIPPET,
            helio_frame_api::gbuffer::SURFACE_SNIPPET,
            stream::SURFACE_SNIPPET,
            stream::MEDIUM_SNIPPET,
            stream::MEDIUM_TRACK_SNIPPET,
            SKY_SNIPPET,
            SKY_LAYERS_SNIPPET,
            CLOUDS_SNIPPET,
        ],
    );
    let depth = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Cloud quadrature"),
        size: u64::from(ROWS) * ways.len() as u64 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let ran = Arc::new(AtomicBool::new(false));
    let mut io = Io::default();
    let quadrature = Quadrature {
        sky: SkyPorts::declare(&mut io),
        decls: io.into_ports(),
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Cloud quadrature"),
            layout: None,
            module: &module,
            entry_point: Some("quadrature"),
            compilation_options: Default::default(),
            cache: None,
        }),
        sampler: device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        }),
        rays: buffers.rays.clone(),
        ways: ways.len() as u32,
        depth: depth.clone(),
        ran: ran.clone(),
    };
    let tracer = CloudRaysPass::new(device, &stream, TracerId(3));
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let mut frames = Frames::new(gpu, row, 2.0, &[sun(50.0, 0.0, [1.0; 3])], |graph| {
        graph.add_pass(Box::new(Rays::new(&stream, buffers)));
        graph.add_pass(Box::new(tracer));
        graph.add_pass(Box::new(quadrature));
    });
    frames.until(|| ran.load(Ordering::Acquire));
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
