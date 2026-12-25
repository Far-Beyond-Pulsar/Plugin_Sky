//! The sky a ray takes where it meets nothing against the sky the sky pass
//! draws, over the whole sphere of directions: the atmosphere's pass runs in
//! a render graph on a real device, and a probe pass reads, for directions
//! of a Fibonacci sphere seen from the eye, the sky-view LUT as the
//! composite samples it and the frame's sky radiance table as a ray's miss
//! takes it (`sky_radiance_eval`), and the sky as specular lobes see it
//! (`sky_lobe_eval`). Skipped without a GPU.

use std::sync::Arc;

use bytemuck::Zeroable;
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture};
use helio_core::PortReads;
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_frame_api::lighting::sky::{
    SKY_FRAME, SKY_RADIANCE, SKY_RADIANCE_SNIPPET, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_SNIPPET,
    SKY_VIEW, SURFACE_AMBIENT_SNIPPET, SURFACE_ENVIRONMENT_SNIPPET,
};
use helio_frame_api::lighting::sun_transmittance;
use helio_light_api::{DirectionalLight, DirectionalLights, DIRECTIONAL_LIGHTS};
use helio_pass_sky::{AtmospherePass, AtmosphereRow, CloudLayer, PlanetWeather};

/// Directions of the sphere each pose is judged at.
const DIRECTIONS: u32 = 16384;

/// The contract, over the sphere at each pose: the miss's sky integrates
/// to the drawn sky's within 2% (luminance, every direction its solid
/// angle), its mean absolute error is within 2% of the sky's mean, and 99%
/// of directions are within 10% (of the drawn sky, or of a tenth of the
/// sky's mean where it is darker). The last 1% are the aureole of a sun on
/// the horizon, the limb seen from high up and the zenith there (radiance
/// near zero).
const RATIO: f64 = 0.02;
const MEAN: f64 = 0.02;
const P99: f64 = 0.10;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some(Gpu {
            device: Arc::new(device),
            queue: Arc::new(queue),
        })
    })
    .as_ref()
}

/// The roughnesses whose lobes the probe reads the sky through.
const LOBES: [f64; 4] = [0.0, 0.35, 0.6, 1.0];
/// What the probe writes a direction: the drawn sky, a miss's, each lobe's.
const OUTPUTS: usize = 2 + LOBES.len();

const PROBE: &str = r#"//!use frame_sky
//!use sky_table
//!use sun_transmittance
//!use sky_radiance
//!use surface_ambient
//!use surface_environment
@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(1) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(2) var lut_sampler: sampler;
@group(0) @binding(3) var sky_radiance: texture_3d<f32>;
@group(0) @binding(4) var sky_radiance_sampler: sampler;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(6) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(7) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(8) var<storage, read> sky_table: array<vec4<f32>>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = arrayLength(&out) / 6u;
    if id.x >= n { return; }
    let z = 1.0 - (f32(id.x) + 0.5) * 2.0 / f32(n);
    let a = f32(id.x) * 2.39996323;
    let q = sqrt(max(1.0 - z * z, 0.0));
    let d = vec3<f32>(q * cos(a), z, q * sin(a));
    // The sky pass's sky (`fs_composite`, inside the atmosphere).
    let angles = sky_view_direction_angles(sky_frame, d);
    let drawn = textureSampleLevel(sky_view_lut, lut_sampler,
        sky_view_uv(sky_frame.params, length(sky_frame.eye.xyz), angles.x, angles.y), 0.0).rgb;
    // What the clouds leave of the sun, over the ground `GROUND_KM` around.
    let eye = sky_frame.eye.xyz;
    let reach = normalize(eye + vec3<f32>(d.x, 0.0, d.z) * GROUND_KM);
    let under_clouds = sun_transmittance_at((reach * sky_frame.params.bottom_radius - eye) * 1000.0);
    out[id.x * 6u] = vec4<f32>(drawn, under_clouds);
    out[id.x * 6u + 1u] = vec4<f32>(sky_radiance_eval(vec3<f32>(0.0), d), 0.0);
    let roughness = array<f32, 4>(0.0, 0.35, 0.6, 1.0);
    for (var i = 0u; i < 4u; i++) {
        out[id.x * 6u + 2u + i] = vec4<f32>(sky_lobe_eval(vec3<f32>(0.0), d, specular_lobe_bands(roughness[i])), 0.0);
    }
}
"#;

/// Reads the sky the pass draws and the sky a miss takes, for every
/// direction, once the atmosphere has published both.
struct Probe {
    decls: Vec<PortDecl>,
    io: ProbePorts,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    table_sampler: wgpu::Sampler,
    out: wgpu::Buffer,
    ran: Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Clone, Copy)]
struct ProbePorts {
    frame: Port<Buffer>,
    view: Port<Texture>,
    table: Port<Texture>,
    ambient: Port<Buffer>,
    clouds: Port<Texture>,
    clouds_frame: Port<Buffer>,
}

impl Ports for ProbePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            frame: io.read("frame", SKY_FRAME),
            view: io.read("view", SKY_VIEW),
            table: io.read("table", SKY_RADIANCE),
            ambient: io.read("ambient", SKY_TABLE),
            clouds: io.read("clouds", sun_transmittance::MAP),
            clouds_frame: io.read("clouds_frame", sun_transmittance::FRAME),
        }
    }
}

impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        "SkyProbe"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !ctx.written(self.io.frame) || !ctx.written(self.io.view) {
            return Ok(());
        }
        let (frame, view, table, ambient, clouds, clouds_frame) = &(
            ctx.buffer(self.io.frame),
            ctx.view(self.io.view),
            ctx.view(self.io.table),
            ctx.buffer(self.io.ambient),
            ctx.view(self.io.clouds),
            ctx.buffer(self.io.clouds_frame),
        );
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SkyProbe"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(table),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.table_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(clouds),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: clouds_frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: ambient.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("SkyProbe"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(DIRECTIONS.div_ceil(64), 1, 1);
        self.ran.store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }
}

struct Input {
    gpu: &'static Gpu,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Input {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.gpu.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.gpu.queue
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

fn read(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<[f32; 4]> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
}

fn storage(gpu: &Gpu, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_SRC,
        })
}

/// A sun `elevation` degrees above the horizon (azimuth `azimuth` degrees
/// from +x towards +z), of radiance `energy` at `light_row`.
fn sun(elevation: f32, azimuth: f32, energy: [f32; 3]) -> DirectionalLight {
    sun_with_row(elevation, azimuth, energy, None)
}

fn sun_with_row(
    elevation: f32,
    azimuth: f32,
    energy: [f32; 3],
    row: Option<u32>,
) -> DirectionalLight {
    let (e, a) = (elevation.to_radians(), azimuth.to_radians());
    let mut light = DirectionalLight {
        toward: [e.cos() * a.cos(), e.sin(), e.cos() * a.sin(), 1.0],
        radiance: [energy[0], energy[1], energy[2], 0.0],
        disk: [0.0; 4],
    };
    light.set_light_row(row);
    light
}

/// A direction's sky: as the pass draws it, as a miss takes it, and through
/// each of `LOBES` about it.
type Seen = ([f32; 3], [f32; 3], [[f32; 3]; LOBES.len()]);

/// For every direction: the sky the pass draws, the sky a miss takes; and
/// the wall time (ms) a frame takes more when the rows change (the tables
/// that depend on the medium alone rebuilt) than when they do not.
fn skies(row: AtmosphereRow, eye_m: f32, suns: &[DirectionalLight]) -> (Vec<Seen>, f64) {
    let (skies, _, rebuild_ms) = observed(row, eye_m, suns, 4.0);
    (skies, rebuild_ms)
}

/// [`skies`], and what the clouds leave of the sun over the ground
/// `ground_km` around, between the two.
fn observed(
    row: AtmosphereRow,
    eye_m: f32,
    suns: &[DirectionalLight],
    ground_km: f32,
) -> (Vec<Seen>, Vec<f32>, f64) {
    let gpu = gpu().expect("checked by the caller");
    let mut lights = DirectionalLights::zeroed();
    lights.lights[..suns.len()].copy_from_slice(suns);
    lights.count = [suns.len() as u32, 0, 0, 0];
    let atmospheres = storage(gpu, "atmospheres", bytemuck::bytes_of(&row));
    let directional = storage(gpu, "directional", bytemuck::bytes_of(&lights));
    let mut camera = GpuCameraUniforms::zeroed();
    let identity = glam::Mat4::IDENTITY.to_cols_array();
    camera.view = identity;
    camera.proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.0, 0.1)
        .to_cols_array();
    camera.view_proj = camera.proj;
    camera.inv_view_proj = glam::Mat4::from_cols_array(&camera.proj)
        .inverse()
        .to_cols_array();
    camera.position_near = [0.0, eye_m, 0.0, 0.1];
    let cameras = storage(gpu, "cameras", bytemuck::cast_slice(&[camera, camera]));
    let buffers = |generation| {
        let handle = |buffer: &wgpu::Buffer, row_bytes| BufferHandle {
            buffer: buffer.clone(),
            epoch: 0,
            row_bytes,
            content_generation: generation,
        };
        SceneBufferProjection::from_handles([
            (
                BufferKey::of("atmospheres"),
                handle(&atmospheres, std::mem::size_of::<AtmosphereRow>() as u64),
            ),
            (
                BufferKey::of(DIRECTIONAL_LIGHTS),
                handle(
                    &directional,
                    std::mem::size_of::<DirectionalLights>() as u64,
                ),
            ),
        ])
    };
    let module = helio_core::shader::module_with(
        &gpu.device,
        "SkyProbe",
        &format!("{PROBE}const GROUND_KM: f32 = {ground_km:?};"),
        &[
            SKY_SNIPPET,
            SKY_TABLE_SNIPPET,
            SKY_RADIANCE_SNIPPET,
            SURFACE_AMBIENT_SNIPPET,
            SURFACE_ENVIRONMENT_SNIPPET,
            sun_transmittance::SNIPPET,
        ],
    );
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SkyProbe"),
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
    let linear = |label| {
        gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        })
    };
    let out = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("SkyProbe out"),
        size: u64::from(DIRECTIONS) * OUTPUTS as u64 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    let maps = sun_transmittance::Maps::new(&gpu.device, Vec::new());
    graph.add_pass(Box::new(sun_transmittance::MapsPass::new(maps.clone())));
    graph.add_pass(Box::new(AtmospherePass::shadowing(
        &gpu.device,
        Default::default(),
        maps,
    )));
    let (decls, io) = ProbePorts::declared(Vec::new());
    graph.add_pass(Box::new(Probe {
        decls,
        io,
        pipeline,
        sampler: linear("SkyProbe view"),
        table_sampler: helio_frame_api::lighting::sky::sky_radiance_sampler(&gpu.device),
        out: out.clone(),
        ran: ran.clone(),
    }));
    graph.lock(16, 16);
    let mut input = Input {
        gpu,
        camera: cameras,
        camera_data: camera,
        buffers: buffers(1),
        frame: 0,
    };
    let texture = |format| {
        gpu.device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 16,
                    height: 16,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    };
    let (target, depth) = (
        texture(wgpu::TextureFormat::Rgba8Unorm),
        texture(wgpu::TextureFormat::Depth32Float),
    );
    let mut frame = |input: &mut Input| {
        graph
            .execute(input, &target, &depth)
            .expect("the frame renders");
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        input.frame += 1;
    };
    // The pass's readiness: the probe ran on a frame the atmosphere drew.
    let start = std::time::Instant::now();
    while !ran.load(std::sync::atomic::Ordering::Acquire) {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(60),
            "the atmosphere never published its sky"
        );
        frame(&mut input);
    }
    let probed = read(gpu, &out);
    let under_clouds = probed
        .iter()
        .step_by(OUTPUTS)
        .map(|drawn| drawn[3])
        .collect();
    let skies = probed
        .chunks(OUTPUTS)
        .map(|p| {
            let rgb = |i: usize| [p[i][0], p[i][1], p[i][2]];
            (rgb(0), rgb(1), std::array::from_fn(|i| rgb(2 + i)))
        })
        .collect();
    // Frames with the rows unchanged, then frames with them rewritten.
    let mut timed = |input: &mut Input, changing: bool| {
        let start = std::time::Instant::now();
        for _ in 0..16 {
            if changing {
                input.buffers = buffers(input.frame + 2);
            }
            frame(input);
        }
        start.elapsed().as_secs_f64() * 1e3 / 16.0
    };
    let still = timed(&mut input, false);
    let changing = timed(&mut input, true);
    (skies, under_clouds, changing - still)
}

fn luminance(c: [f32; 3]) -> f64 {
    0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
}

/// How far the miss's sky is from the drawn sky over the sphere: the ratio
/// of their means, the mean absolute error over the mean (each direction
/// weighs its solid angle: the Fibonacci sphere's are equal), and the 99th
/// percentile and worst of each direction's relative error.
struct Error {
    ratio: f64,
    mean: f64,
    p99: f64,
    worst: f64,
}

fn error(skies: &[Seen]) -> Error {
    let drawn: f64 = skies.iter().map(|(d, ..)| luminance(*d)).sum();
    let taken: f64 = skies.iter().map(|(_, t, _)| luminance(*t)).sum();
    let absolute: f64 = skies
        .iter()
        .map(|(d, t, _)| (0..3).map(|c| f64::from((d[c] - t[c]).abs())).sum::<f64>() / 3.0)
        .sum();
    let mean_rgb: f64 = skies
        .iter()
        .map(|(d, ..)| (f64::from(d[0]) + f64::from(d[1]) + f64::from(d[2])) / 3.0)
        .sum();
    // A direction's relative error, against the sky's mean where the sky is
    // darker than a tenth of it (the night side, the ground in shadow).
    let floor = drawn / skies.len() as f64 * 0.1;
    let mut relative: Vec<f64> = skies
        .iter()
        .map(|(d, t, _)| (luminance(*t) - luminance(*d)).abs() / luminance(*d).max(floor))
        .collect();
    relative.sort_by(f64::total_cmp);
    Error {
        ratio: taken / drawn,
        mean: absolute / mean_rgb.max(1e-30),
        p99: relative[relative.len() * 99 / 100],
        worst: *relative.last().unwrap(),
    }
}

/// Direction `i` of the probe's Fibonacci sphere.
fn direction(i: usize) -> [f64; 3] {
    let n = f64::from(DIRECTIONS);
    let z = 1.0 - (i as f64 + 0.5) * 2.0 / n;
    let a = i as f64 * 2.39996323;
    let q = (1.0 - z * z).max(0.0).sqrt();
    [q * a.cos(), z, q * a.sin()]
}

/// What the representation the radiance table replaced could give at best:
/// the drawn sky projected on L2 harmonics (nine, any frame) and turned back
/// into radiance. The ratio of its mean to the drawn sky's over the band a
/// level camera sees (0 to 20 degrees above the horizon), and its mean
/// absolute error over the sphere's mean.
fn harmonics(skies: &[Seen]) -> (f64, f64) {
    let basis = |d: [f64; 3]| {
        let [x, y, z] = d;
        [
            0.282095,
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ]
    };
    let mut c = [0.0f64; 9];
    for (i, (drawn, ..)) in skies.iter().enumerate() {
        for (k, b) in basis(direction(i)).iter().enumerate() {
            c[k] += luminance(*drawn) * b * 4.0 * std::f64::consts::PI / skies.len() as f64;
        }
    }
    let (mut band, mut band_drawn, mut error, mut total) = (0.0, 0.0, 0.0, 0.0);
    for (i, (drawn, ..)) in skies.iter().enumerate() {
        let d = direction(i);
        let l: f64 = basis(d).iter().zip(&c).map(|(b, c)| b * c).sum();
        let truth = luminance(*drawn);
        if d[1] > 0.0 && d[1] < 20f64.to_radians().sin() {
            band += l;
            band_drawn += truth;
        }
        error += (l - truth).abs();
        total += truth;
    }
    (band / band_drawn, error / total)
}

/// Over the sphere, at eyes from the ground to near the top of the air and
/// suns from high to below the horizon, one and two of them, on Earth and
/// Mars: the sky a miss takes is the sky the pass draws.
#[test]
fn a_miss_takes_the_sky_the_pass_draws() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let white = [1.0, 1.0, 1.0];
    let cases: Vec<(&str, AtmosphereRow, f32, Vec<DirectionalLight>)> = vec![
        (
            "earth, ground, sun 60",
            AtmosphereRow::earth(),
            2.0,
            vec![sun(60.0, 0.0, white)],
        ),
        (
            "earth, ground, sun 25",
            AtmosphereRow::earth(),
            2.0,
            vec![sun(25.0, 30.0, white)],
        ),
        (
            "earth, ground, sun 31.5",
            AtmosphereRow::earth(),
            2.0,
            vec![sun(31.5, 0.0, white)],
        ),
        (
            "earth, ground, sun 8",
            AtmosphereRow::earth(),
            2.0,
            vec![sun(8.0, 0.0, white)],
        ),
        (
            "earth, ground, sun 2",
            AtmosphereRow::earth(),
            2.0,
            vec![sun(2.0, 0.0, white)],
        ),
        (
            "earth, ground, sun -3",
            AtmosphereRow::earth(),
            2.0,
            vec![sun(-3.0, 0.0, white)],
        ),
        (
            "earth, 300 m, sun 40",
            AtmosphereRow::earth(),
            300.0,
            vec![sun(40.0, 0.0, white)],
        ),
        (
            "earth, 3 km, sun 40",
            AtmosphereRow::earth(),
            3000.0,
            vec![sun(40.0, 0.0, white)],
        ),
        (
            "earth, 20 km, sun 15",
            AtmosphereRow::earth(),
            20_000.0,
            vec![sun(15.0, 0.0, white)],
        ),
        (
            "earth, 80 km, sun 30",
            AtmosphereRow::earth(),
            80_000.0,
            vec![sun(30.0, 0.0, white)],
        ),
        (
            "earth, ground, two suns",
            AtmosphereRow::earth(),
            2.0,
            vec![sun(50.0, 0.0, white), sun(10.0, 140.0, [0.3, 0.2, 0.1])],
        ),
        (
            "mars, ground, sun 35",
            AtmosphereRow::mars(),
            2.0,
            vec![sun(35.0, 0.0, white)],
        ),
    ];
    let mut failures = Vec::new();
    for (name, row, eye, suns) in cases {
        let (skies, rebuild_ms) = skies(row, eye, &suns);
        let e = error(&skies);
        let (band, l2) = harmonics(&skies);
        eprintln!(
            "{name}: ratio {:.4}, mean |err| {:.4}, p99 {:.4}, worst {:.4}; L2 harmonics \
             of the drawn sky: {band:.3} of it 0-20 degrees up, mean |err| {l2:.3}; \
             tables rebuilt in {rebuild_ms:.2} ms",
            e.ratio, e.mean, e.p99, e.worst
        );
        if (e.ratio - 1.0).abs() > RATIO || e.mean > MEAN || e.p99 > P99 {
            failures.push(name);
        }
    }
    assert!(
        failures.is_empty(),
        "the miss's sky is not the drawn sky: {failures:?}"
    );
}

/// A specular lobe sees the sky as wide as it is: against the sky a miss takes
/// gathered through the lobe over the sphere (a spherical Gaussian of sharpness
/// 1 / (2 a^2) a direction, a the roughness squared; at roughness 1 the cosine
/// lobe, the widest a reflection is taken to be). A mirror's is the sky itself.
///
/// The bound: the lobe keeps band 3's share of every finer band as well, so
/// under a high sun what differs is the horizon's edge, a few percent of the
/// sky's mean over the sphere; the unfiltered sky, what every roughness
/// reflected before, is three times farther off or more on a rough surface.
/// Under a low sun a glossy lobe keeps too much of the sun's glow, a small and
/// strong feature: there only nearer than unfiltered.
#[test]
fn a_rough_surface_reflects_the_sky_as_wide_as_its_lobe() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    for elevation in [60.0, 8.0] {
        let (skies, _) = skies(
            AtmosphereRow::earth(),
            2.0,
            &[sun(elevation, 0.0, [1.0; 3])],
        );
        let mean = skies.iter().map(|(_, t, _)| luminance(*t)).sum::<f64>() / skies.len() as f64;
        for (lobe, roughness) in LOBES.into_iter().enumerate() {
            let a2 = roughness.powi(4);
            let (mut filtered, mut sharp, mut count) = (0.0, 0.0, 0.0);
            for i in (0..skies.len()).step_by(61) {
                let d = direction(i);
                let truth = if roughness == 0.0 {
                    luminance(skies[i].1)
                } else {
                    let (mut sum, mut weights) = (0.0, 0.0);
                    for (j, (_, t, _)) in skies.iter().enumerate() {
                        let cos: f64 = d.iter().zip(direction(j)).map(|(a, b)| a * b).sum();
                        let w = if roughness == 1.0 {
                            cos.max(0.0)
                        } else {
                            ((cos - 1.0) / (2.0 * a2)).exp()
                        };
                        sum += w * luminance(*t);
                        weights += w;
                    }
                    sum / weights
                };
                filtered += (luminance(skies[i].2[lobe]) - truth).abs();
                sharp += (luminance(skies[i].1) - truth).abs();
                count += 1.0;
            }
            let (filtered, sharp) = (filtered / count / mean, sharp / count / mean);
            eprintln!(
                "sun {elevation}, roughness {roughness}: mean |err| {filtered:.4} of the sky's \
                 mean, unfiltered {sharp:.4}"
            );
            assert!(filtered <= sharp, "{filtered:.4} against {sharp:.4}");
            if elevation > 30.0 {
                assert!(filtered < 0.05, "roughness {roughness}: {filtered:.4}");
                if roughness > 0.5 {
                    assert!(filtered * 3.0 < sharp, "{filtered:.4} against {sharp:.4}");
                }
            }
        }
    }
}

/// An overcast sky takes the sun from the ground under it; told not to shade
/// it, it leaves the sun whole.
#[test]
fn clouds_shade_the_sun_only_when_told_to() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let overcast = AtmosphereRow::earth().with_clouds(CloudLayer {
        weather: PlanetWeather::calm(),
        ..CloudLayer::overcast()
    });
    let suns = [sun(60.0, 0.0, [1.0; 3])];
    let (_, shaded, _) = observed(overcast, 2.0, &suns, 4.0);
    let darkest = shaded.iter().copied().fold(1.0, f32::min);
    assert!(darkest < 0.5, "the overcast sky left {darkest} of the sun");
    let unshaded = AtmosphereRow {
        clouds_unshaded_sun: 1,
        ..overcast
    };
    let (_, whole, _) = observed(unshaded, 2.0, &suns, 4.0);
    assert!(
        whole.iter().all(|&left| left == 1.0),
        "clouds that shade nothing took sun"
    );
}

/// Seen from space the clouds shade the ground as much as from under them, and
/// all of it: not a patch under the camera (a planet's curve and its distance
/// both move the clouds by more than they are thick).
#[test]
fn clouds_shade_the_whole_ground_seen_from_space() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let row = AtmosphereRow::earth().with_clouds(CloudLayer {
        weather: PlanetWeather::calm(),
        ..CloudLayer::cumulus()
    });
    let left = |eye_km: f32, elevation, ground_km| {
        let suns = [sun(elevation, 0.0, [1.0; 3])];
        let left = observed(row, eye_km * 1e3, &suns, ground_km).1;
        let mean = left.iter().map(|&l| f64::from(l)).sum::<f64>() / left.len() as f64;
        let whole = left.iter().filter(|&&l| l > 0.999).count() as f64 / left.len() as f64;
        (mean, whole)
    };
    for elevation in [80.0, 45.0] {
        let (under, _) = left(60.0, elevation, 100.0);
        assert!(under < 0.95, "{under} of the sun under the clouds");
        for ground_km in [100.0, 1500.0] {
            let (space, whole) = left(4000.0, elevation, ground_km);
            assert!(
                (1.0 - space) > 0.6 * (1.0 - under) && (1.0 - space) < 1.6 * (1.0 - under),
                "sun {elevation} up, {ground_km} km around: {space} of it, {under} from below"
            );
            assert!(whole < 0.1, "no cloud over {whole} of the ground");
        }
    }
}

/// Black below the horizon: a miss towards the planet's ground returns
/// nothing, every other direction and the drawn sky are the same to the bit.
#[test]
fn a_miss_below_the_horizon_is_black_when_the_sky_says_so() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let suns = [sun(35.0, 0.0, [1.0; 3])];
    let ground = skies(AtmosphereRow::earth(), 2.0, &suns).0;
    let black = AtmosphereRow {
        miss_ground_black: 1,
        ..AtmosphereRow::earth()
    };
    let black = skies(black, 2.0, &suns).0;
    // The horizon dips 0.05 degrees for an eye 2 m up; the directions here
    // are further from level than that but for a few, left out.
    let up = |i: usize| 1.0 - (i as f64 + 0.5) * 2.0 / f64::from(DIRECTIONS);
    let mut below = 0;
    for (i, (lit, dark)) in ground.iter().zip(&black).enumerate() {
        assert_eq!(lit.0, dark.0, "the drawn sky changed at {}", up(i));
        if up(i) < -0.002 {
            assert!(lit.1[1] > 0.0, "the sunlit ground is dark at {}", up(i));
            assert_eq!(dark.1, [0.0; 3], "light from below at {}", up(i));
            below += 1;
        } else if up(i) > 0.0 {
            assert_eq!(lit.1, dark.1, "the sky above changed at {}", up(i));
        }
    }
    assert!(below > DIRECTIONS / 3);
}

#[test]
fn atmosphere_selects_sun_by_light_id_and_falls_back_to_brightest() {
    let Some(gpu) = gpu() else { return };
    let dim = sun_with_row(20.0, 40.0, [2.0, 2.0, 2.0], Some(2));
    let bright = sun_with_row(60.0, 170.0, [20.0, 20.0, 20.0], Some(5));
    let run_case = |row: AtmosphereRow| -> ([f32; 4], [u32; 4]) {
        let mut lights = DirectionalLights::zeroed();
        lights.lights[0] = dim;
        lights.lights[1] = bright;
        lights.count = [2, 0, 0, 0];
        let atmospheres = storage(gpu, "atmospheres", bytemuck::bytes_of(&row));
        let directional = storage(gpu, "directional", bytemuck::bytes_of(&lights));
        let mut camera = GpuCameraUniforms::zeroed();
        camera.view = glam::Mat4::IDENTITY.to_cols_array();
        camera.proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.0, 0.1)
            .to_cols_array();
        camera.view_proj = camera.proj;
        camera.inv_view_proj = glam::Mat4::from_cols_array(&camera.proj)
            .inverse()
            .to_cols_array();
        camera.position_near = [0.0, 2.0, 0.0, 0.1];
        let cameras = storage(gpu, "cameras", bytemuck::cast_slice(&[camera, camera]));
        let handle = |buffer: &wgpu::Buffer, row_bytes| BufferHandle {
            buffer: buffer.clone(),
            epoch: 0,
            row_bytes,
            content_generation: 1,
        };
        let scene_buffers = SceneBufferProjection::from_handles([
            (
                BufferKey::of("atmospheres"),
                handle(&atmospheres, std::mem::size_of::<AtmosphereRow>() as u64),
            ),
            (
                BufferKey::of(DIRECTIONAL_LIGHTS),
                handle(
                    &directional,
                    std::mem::size_of::<DirectionalLights>() as u64,
                ),
            ),
        ]);
        let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
        let maps = sun_transmittance::Maps::new(&gpu.device, Vec::new());
        graph.add_pass(Box::new(sun_transmittance::MapsPass::new(maps.clone())));
        graph.add_pass(Box::new(AtmospherePass::shadowing(
            &gpu.device,
            Default::default(),
            maps,
        )));
        graph.lock(16, 16);
        let tex = |format| {
            gpu.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: 16,
                        height: 16,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let (target, depth) = (
            tex(wgpu::TextureFormat::Rgba8Unorm),
            tex(wgpu::TextureFormat::Depth32Float),
        );
        let input = Input {
            gpu,
            camera: cameras,
            camera_data: camera,
            buffers: scene_buffers,
            frame: 0,
        };
        graph
            .execute(&input, &target, &depth)
            .expect("atmosphere pass renders");
        let sky_buf = graph
            .host(SKY_FRAME)
            .and_then(|column| graph.buffer_of(column))
            .expect("sky_frame published")
            .clone();
        let words = read(gpu, &sky_buf);
        let sun_vec = words[1];
        // `directional_light_count` is the row before `cover_sky`.
        let count_row = helio_frame_api::lighting::sky::SKY_FRAME_COVER_OFFSET as usize / 16 - 1;
        let count_vec: [u32; 4] = bytemuck::cast(words[count_row]);
        (sun_vec, count_vec)
    };

    // Unspecified (`sun_light = 0`): picks brightest (`bright` at row 5 -> id 6).
    let (sun_default, count_default) = run_case(AtmosphereRow::earth());
    assert_eq!(count_default[0], 2);
    assert_eq!(count_default[1], 6);
    assert!((sun_default[1] - bright.toward[1]).abs() < 1e-4);

    // Explicit `sun_light` naming row 2 (`id = 3`): picks `dim` instead of `lights[0]` / brightest.
    let (sun_named, count_named) = run_case(AtmosphereRow::earth().with_sun_light(Some(2)));
    assert_eq!(count_named[0], 2);
    assert_eq!(count_named[1], 3);
    assert!((sun_named[1] - dim.toward[1]).abs() < 1e-4);
}
