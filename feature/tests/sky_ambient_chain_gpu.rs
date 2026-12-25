//! Measurement, no assertion beyond sanity: the sky's ambient light against
//! the sun's on a level surface, as the frame's real atmosphere builds its
//! tables (the atmosphere pass in a render graph, software adapter) and as
//! the deferred lighting applies them (the same WGSL: `sky_table_eval`,
//! `surface_ambient`, `bsdf_eval`, `bsdf_diffuse_reflectance`,
//! `indirect_occlusion_diffuse`, `sky_transmittance_towards`). A CPU
//! integral of the sky radiance table over the upper hemisphere checks the
//! irradiance table. Run with `--nocapture` to read the numbers.

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture};
use helio_core::PortReads;
use std::sync::Arc;

use bytemuck::Zeroable;
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_frame_api::lighting::sky::{
    SKY_FRAME, SKY_RADIANCE, SKY_RADIANCE_SNIPPET, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_SNIPPET,
    SURFACE_AMBIENT_SNIPPET,
};
use helio_light_api::{DirectionalLight, DirectionalLights, DIRECTIONAL_LIGHTS};
use helio_pass_sky::{AtmospherePass, AtmosphereRow};

/// Directions of the sphere the reference integral takes.
const DIRECTIONS: u32 = 16384;
/// Fixed outputs before the directions.
const FIXED: u32 = 9;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            force_fallback_adapter: true,
            ..Default::default()
        }))
        .ok()?;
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

const PROBE: &str = r#"//!use helio_prelude
//!use frame_surface
//!use frame_bsdf
//!use frame_sky
//!use sky_table
//!use sky_radiance
//!use surface_ambient
//!use frame_indirect_occlusion
@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(1) var<uniform> sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;
@group(0) @binding(2) var sky_radiance: texture_3d<f32>;
@group(0) @binding(3) var sky_radiance_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

const FIXED: u32 = 9u;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = arrayLength(&out) - FIXED;
    if id.x < n {
        let z = 1.0 - (f32(id.x) + 0.5) * 2.0 / f32(n);
        let a = f32(id.x) * 2.39996323;
        let q = sqrt(max(1.0 - z * z, 0.0));
        // y up, as the table kernel's sphere.
        let d = vec3<f32>(q * cos(a), z, q * sin(a));
        out[FIXED + id.x] = vec4<f32>(sky_radiance_eval(vec3<f32>(0.0), d), d.y);
    }
    if id.x != 0u { return; }
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let toward = sky_frame.directional_lights[0].xyz;
    let energy = sky_frame.directional_lights[1].rgb;
    let t = sky_transmittance_towards(sky_frame, vec3<f32>(0.0), toward);
    // A level Lambert-like surface of albedo 0.2 (roughness 1, dielectric),
    // seen from 45 degrees above.
    let albedo = vec3<f32>(0.2);
    let surface = surface_data(albedo, up, 1.0, 0.0, vec3<f32>(0.0));
    let v = normalize(vec3<f32>(0.0, 1.0, 1.0));
    let ndv = dot(up, v);
    let direct = bsdf_eval(surface, v, toward) * energy * t;
    let diffuse = bsdf_diffuse_reflectance(surface, ndv);
    let table = sky_table_eval(vec3<f32>(0.0), up);
    // The deferred chain (`fs_main`): hemi, then ao (1) times the near
    // visibility's multi-bounce (nothing occluded) times the far visibility (1).
    let hemi = surface_ambient(vec3<f32>(0.0), up, vec3<f32>(0.0), true) * diffuse;
    let near = indirect_occlusion_diffuse(indirect_occlusion_none(up), albedo);
    let after = hemi * 1.0 * near * 1.0;
    out[0] = vec4<f32>(table, 0.0);
    out[1] = vec4<f32>(energy, toward.y);
    out[2] = vec4<f32>(t, 0.0);
    out[3] = vec4<f32>(direct, 0.0);
    out[4] = vec4<f32>(diffuse, ndv);
    out[5] = vec4<f32>(hemi, 0.0);
    out[6] = vec4<f32>(after, near);
    out[7] = vec4<f32>(bsdf_eval(surface, v, up) * HELIO_PI, 0.0);
    out[8] = vec4<f32>(sky_table_eval(vec3<f32>(0.0), -up), 0.0);
}
"#;

struct Probe {
    decls: Vec<PortDecl>,
    io: ProbePorts,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    out: wgpu::Buffer,
    ran: Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Clone, Copy)]
struct ProbePorts {
    frame: Port<Buffer>,
    table: Port<Buffer>,
    radiance: Port<Texture>,
}

impl Ports for ProbePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            frame: io.read("frame", SKY_FRAME),
            table: io.read("table", SKY_TABLE),
            radiance: io.read("radiance", SKY_RADIANCE),
        }
    }
}

impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        "SkyAmbientProbe"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !ctx.written(self.io.frame) {
            return Ok(());
        }
        let (frame, table, radiance) = &(
            ctx.buffer(self.io.frame),
            ctx.buffer(self.io.table),
            ctx.view(self.io.radiance),
        );
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SkyAmbientProbe"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.out.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("SkyAmbientProbe"),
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

/// The probe's outputs for `row`, a sun at `elevation` degrees of radiance
/// `energy`, the eye `eye_m` metres up.
fn measure(row: AtmosphereRow, eye_m: f32, elevation: f32, energy: [f32; 3]) -> Vec<[f32; 4]> {
    let gpu = gpu().expect("checked by the caller");
    let mut lights = DirectionalLights::zeroed();
    let e = elevation.to_radians();
    lights.lights[0] = DirectionalLight {
        toward: [e.cos(), e.sin(), 0.0, 1.0],
        radiance: [energy[0], energy[1], energy[2], 0.0],
        disk: [0.0; 4],
    };
    lights.count = [1, 0, 0, 0];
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
    camera.position_near = [0.0, eye_m, 0.0, 0.1];
    let cameras = storage(gpu, "cameras", bytemuck::cast_slice(&[camera, camera]));
    let handle = |buffer: &wgpu::Buffer, row_bytes| BufferHandle {
        buffer: buffer.clone(),
        epoch: 0,
        row_bytes,
        content_generation: 1,
    };
    let buffers = SceneBufferProjection::from_handles([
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
    let module = helio_core::shader::module_with(
        &gpu.device,
        "SkyAmbientProbe",
        PROBE,
        &[
            helio_frame_api::gbuffer::SURFACE_SNIPPET,
            helio_frame_api::gbuffer::BSDF_SNIPPET,
            SKY_SNIPPET,
            SKY_TABLE_SNIPPET,
            SKY_RADIANCE_SNIPPET,
            SURFACE_AMBIENT_SNIPPET,
            helio_frame_api::lighting::indirect_occlusion::SNIPPET,
        ],
    );
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SkyAmbientProbe"),
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
    let out = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("SkyAmbientProbe out"),
        size: u64::from(FIXED + DIRECTIONS) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    graph.add_pass(Box::new(AtmospherePass::new(&gpu.device)));
    let (decls, io) = ProbePorts::declared(Vec::new());
    graph.add_pass(Box::new(Probe {
        decls,
        io,
        pipeline,
        sampler: helio_frame_api::lighting::sky::sky_radiance_sampler(&gpu.device),
        out: out.clone(),
        ran: ran.clone(),
    }));
    graph.lock(16, 16);
    let mut input = Input {
        gpu,
        camera: cameras,
        camera_data: camera,
        buffers,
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
    let start = std::time::Instant::now();
    // Frames until the probe has run, then a few more so every table the
    // atmosphere builds over frames is complete.
    let mut after_ran = 0;
    while after_ran < 4 {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(300),
            "the atmosphere never published its tables"
        );
        graph
            .execute(&input, &target, &depth)
            .expect("the frame renders");
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        input.frame += 1;
        if ran.load(std::sync::atomic::Ordering::Acquire) {
            after_ran += 1;
        }
    }
    read(gpu, &out)
}

fn rgb(v: [f32; 4]) -> [f64; 3] {
    [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
}

fn lum(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn fmt(c: [f64; 3]) -> String {
    format!("({:.4}, {:.4}, {:.4}) lum {:.4}", c[0], c[1], c[2], lum(c))
}

fn scale(c: [f64; 3], s: f64) -> [f64; 3] {
    [c[0] * s, c[1] * s, c[2] * s]
}

fn report(name: &str, out: &[[f32; 4]]) -> f64 {
    let pi = std::f64::consts::PI;
    let table = rgb(out[0]);
    let energy = rgb(out[1]);
    let mu = f64::from(out[1][3]);
    let t = rgb(out[2]);
    let direct = rgb(out[3]);
    let diffuse = rgb(out[4]);
    let hemi = rgb(out[5]);
    let after = rgb(out[6]);
    let near = f64::from(out[6][3]);
    // Reference: the radiance table integrated over the upper hemisphere,
    // cosine-weighted (each Fibonacci direction 4 pi / N of solid angle).
    let n = (out.len() - FIXED as usize) as f64;
    let mut reference = [0.0f64; 3];
    for v in &out[FIXED as usize..] {
        let cos = f64::from(v[3]);
        if cos > 0.0 {
            for c in 0..3 {
                reference[c] += f64::from(v[c]) * cos * 4.0 * pi / n;
            }
        }
    }
    let e_sky = scale(table, pi);
    let e_sun = [
        energy[0] * t[0] * mu,
        energy[1] * t[1] * mu,
        energy[2] * t[2] * mu,
    ];
    let ratio = lum(e_sky) / lum(e_sun);
    eprintln!("== {name}");
    eprintln!(
        "  sun radiance (colour x intensity)            {}",
        fmt(energy)
    );
    eprintln!("  sun mu_s {mu:.4}, transmittance to sun       {}", fmt(t));
    eprintln!(
        "  E_sun mu_s after the air (horizontal)        {}",
        fmt(e_sun)
    );
    eprintln!(
        "  sky_table_eval(up) = E_sky / pi              {}",
        fmt(table)
    );
    eprintln!(
        "  E_sky = pi x sky_table_eval                  {}",
        fmt(e_sky)
    );
    eprintln!(
        "  E_sky reference (radiance table integral)    {}",
        fmt(reference)
    );
    eprintln!(
        "  table / reference                            {:.4}",
        lum(e_sky) / lum(reference)
    );
    eprintln!("  E_sky / E_sun mu_s                           {ratio:.4}");
    eprintln!("  albedo 0.2, roughness 1, V 45 deg:");
    eprintln!(
        "    bsdf_diffuse_reflectance                   {}",
        fmt(diffuse)
    );
    eprintln!(
        "    pi x bsdf_eval(V, up) (cos 1)              {}",
        fmt(rgb(out[7]))
    );
    eprintln!(
        "    direct  = bsdf_eval x radiance x T         {}",
        fmt(direct)
    );
    eprintln!(
        "    ambient before AO (hemi)                   {}",
        fmt(hemi)
    );
    eprintln!("    near multibounce(visibility 1)             {near:.4}");
    eprintln!(
        "    ambient after ao 1 x near x far 1          {}",
        fmt(after)
    );
    eprintln!(
        "    ambient / direct                           {:.4}",
        lum(after) / lum(direct)
    );
    ratio
}

/// The bench forest's sky (its `AtmosphereComponent`: Earth's air with a
/// thicker, wider, less forward haze), against Earth's default.
#[test]
fn sky_ambient_against_the_sun_on_a_level_surface() {
    if gpu().is_none() {
        eprintln!("no software adapter; skipping");
        return;
    }
    let bench = AtmosphereRow {
        rayleigh_scattering: [0.005802, 0.013558, 0.0331],
        rayleigh_scale_height: 8.0,
        mie_scattering: [0.004; 3],
        mie_absorption: [0.00044; 3],
        mie_scale_height: 6.0,
        mie_g: 0.5,
        ozone_absorption: [0.00065, 0.001881, 0.000085],
        ozone_center: 25.0,
        ozone_width: 30.0,
        ground_albedo: [0.3; 3],
        bottom_radius: 6360.0,
        top_radius: 6460.0,
        sun_angular_radius: 0.267_857_76_f32.to_radians(),
        ..AtmosphereRow::earth()
    };
    let sun = [10.0, 9.5, 8.8];
    let bench_ratio = report("bench, 160 m, sun 38", &measure(bench, 160.0, 38.0, sun));
    let earth_ratio = report(
        "earth default, 160 m, sun 38",
        &measure(AtmosphereRow::earth(), 160.0, 38.0, sun),
    );
    assert!(bench_ratio.is_finite() && earth_ratio.is_finite());
}

/// A sky that is black below the horizon gives a surface facing down no light,
/// as it gives a ray none: the irradiance table holds no ground. Facing up
/// loses next to nothing.
#[test]
fn a_black_lower_half_leaves_the_irradiance_table_without_ground() {
    if gpu().is_none() {
        eprintln!("no software adapter; skipping");
        return;
    }
    let sun = [10.0, 9.5, 8.8];
    let lit = measure(AtmosphereRow::earth(), 2.0, 38.0, sun);
    let black = measure(
        AtmosphereRow {
            miss_ground_black: 1,
            ..AtmosphereRow::earth()
        },
        2.0,
        38.0,
        sun,
    );
    let (lit_up, lit_down) = (lum(rgb(lit[0])), lum(rgb(lit[8])));
    let (black_up, black_down) = (lum(rgb(black[0])), lum(rgb(black[8])));
    assert!(lit_down > 0.0);
    // Six harmonics ring a little across the horizon.
    assert!(
        black_down < 0.1 * lit_down,
        "facing down: {black_down} against {lit_down} with the ground"
    );
    assert!(
        (black_up - lit_up).abs() < 0.05 * lit_up,
        "facing up: {black_up} against {lit_up}"
    );
}
