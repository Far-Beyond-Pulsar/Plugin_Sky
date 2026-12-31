//! What the tests that run the atmosphere's pass on a device share: the
//! device, a sun, and [`Frames`] of a graph over one atmosphere's rows.
#![allow(dead_code)] // Each test binary uses its own part.

pub mod cloud_truth;
pub mod quadrature;

use std::sync::Arc;

use bytemuck::Zeroable;
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Texture};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, PassIo, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_frame_api::color::SCENE_COLOR;
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::{sampling, wind};
use helio_light_api::{DirectionalLight, DirectionalLights, DIRECTIONAL_LIGHTS};
use helio_pass_sky::{AtmospherePass, AtmosphereRow, CloudQuality};

pub struct Gpu {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
}

pub fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        // For the passes' times, where the device has them.
        let timestamps =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: adapter.features() & timestamps,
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

pub fn read(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<[f32; 4]> {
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

pub fn storage(gpu: &Gpu, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

/// Gives the frame a wind.
struct Blows {
    decls: Vec<PortDecl>,
    port: Port<Buffer>,
    wind: wgpu::Buffer,
}

impl Blows {
    fn new(wind: wgpu::Buffer) -> Self {
        let mut io = Io::default();
        let port = io.publish(wind::FRAME.name, wind::FRAME);
        Self {
            port,
            decls: io.into_ports(),
            wind,
        }
    }
}

impl RenderPass for Blows {
    fn name(&self) -> &'static str {
        "Wind"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        ctx.publish_buffer(self.port, &self.wind);
        Ok(())
    }
}

/// The frame's noise.
pub struct Noise {
    decls: Vec<PortDecl>,
    port: Port<Texture>,
    noise: wgpu::TextureView,
}

impl Noise {
    /// `texel`: what a texel of it holds.
    pub fn new(gpu: &Gpu, texel: impl Fn(u32) -> u8) -> Self {
        let texels: Vec<u8> = (0..sampling::SCALAR_BYTES as u32).map(texel).collect();
        use wgpu::util::DeviceExt;
        let noise = gpu.device.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("CloudTestNoise"),
                size: wgpu::Extent3d {
                    width: sampling::SIZE,
                    height: sampling::SIZE,
                    depth_or_array_layers: sampling::FRAMES,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: sampling::SCALAR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &texels,
        );
        let noise = noise.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let mut io = Io::default();
        Self {
            port: io.publish("noise", sampling::SCALAR),
            decls: io.into_ports(),
            noise,
        }
    }
}

impl RenderPass for Noise {
    fn name(&self) -> &'static str {
        "CloudTestNoise"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        io.publish_view(self.port, &self.noise);
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}

/// Noise without a pattern.
pub fn white(texel: u32) -> u8 {
    sampling::hash(texel).to_le_bytes()[3]
}

/// A sun `elevation` degrees above the horizon (azimuth `azimuth` degrees
/// from +x towards +z), of radiance `energy` at `light_row`.
pub fn sun(elevation: f32, azimuth: f32, energy: [f32; 3]) -> DirectionalLight {
    sun_with_row(elevation, azimuth, energy, None)
}

pub fn sun_with_row(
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

/// What a view shows: a square of `side` pixels, `fov_y` radians high, towards
/// -z and up by `pitch` radians.
#[derive(Clone, Copy)]
pub struct View {
    pub side: u32,
    pub fov_y: f32,
    pub pitch: f32,
}

impl Default for View {
    fn default() -> Self {
        Self {
            side: 16,
            fov_y: 1.0,
            pitch: 0.0,
        }
    }
}

/// What the frames are drawn into.
pub const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The camera of `view` at `eye` (metres), at rest, its picture moved by
/// `jitter` pixels (y down).
fn camera(view: View, eye: glam::Vec3, jitter: [f32; 2]) -> GpuCameraUniforms {
    let mut camera = GpuCameraUniforms::zeroed();
    let from_world = glam::Mat4::from_rotation_x(-view.pitch) * glam::Mat4::from_translation(-eye);
    let jitter = glam::Vec2::from(jitter) * glam::vec2(2.0, -2.0) / view.side as f32;
    let proj = glam::Mat4::from_translation(jitter.extend(0.0))
        * glam::camera::rh::proj::directx::perspective_infinite_reverse(view.fov_y, 1.0, 0.1);
    let view_proj = proj * from_world;
    camera.view = from_world.to_cols_array();
    camera.proj = proj.to_cols_array();
    camera.view_proj = view_proj.to_cols_array();
    camera.prev_view_proj = camera.view_proj;
    camera.inv_view_proj = view_proj.inverse().to_cols_array();
    camera.position_near = eye.extend(0.1).to_array();
    camera.jitter_frame = [jitter.x, jitter.y, 0.0, 0.0];
    camera
}

/// The depth of a planet's ground, whose top is the origin, under a camera of
/// [`camera`]'s.
const GROUND: &str = r#"
struct Camera {
    view: mat4x4<f32>, proj: mat4x4<f32>, view_proj: mat4x4<f32>, inverse: mat4x4<f32>,
    position_near: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> camera: Camera;
@group(0) @binding(1) var<storage, read> size: vec4<f32>;
@vertex
fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((v << 1u) & 2u) * 2.0 - 1.0, f32(v & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {
    let ndc = vec2<f32>(at.x, -at.y) / size.y * 2.0 + vec2<f32>(-1.0, 1.0);
    let ahead = vec3<f32>(
        (ndc.x + camera.proj[2][0]) / camera.proj[0][0], (ndc.y + camera.proj[2][1]) / camera.proj[1][1], -1.0);
    let towards = transpose(mat3x3<f32>(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz))
        * ahead;
    // Kilometres: a planet's radius squared in metres is more than a f32 holds.
    let d = normalize(towards);
    let eye = camera.position_near.xyz * 0.001;
    let b = dot(eye, d) + size.x * d.y;
    let c = dot(eye, eye) + 2.0 * size.x * eye.y;
    let inside = b * b - c;
    if inside < 0.0 || b > 0.0 { return 0.0; }
    let distance = 1000.0 * c / (sqrt(inside) - b);
    return camera.position_near.w * length(towards) / distance;
}
"#;

fn lights(suns: &[DirectionalLight]) -> DirectionalLights {
    let mut lights = DirectionalLights::zeroed();
    lights.lights[..suns.len()].copy_from_slice(suns);
    lights.count = [suns.len() as u32, 0, 0, 0];
    lights
}

/// A graph of the atmosphere's pass and a test's own after it, over one
/// atmosphere row, seen from `eye_m` metres over the origin.
pub struct Frames {
    graph: RenderGraph,
    input: Input,
    target: wgpu::TextureView,
    depth: wgpu::TextureView,
    view: View,
    /// The scene's light, before the sky draws over it.
    pub scene: [f32; 3],
    /// Draws the planet's ground into the depth, where the test has one.
    ground: Option<(wgpu::RenderPipeline, wgpu::BindGroup)>,
    atmospheres: wgpu::Buffer,
    directional: wgpu::Buffer,
    /// The frame's (`helio_frame_api::wind`).
    wind: wgpu::Buffer,
    /// What a game says of the clouds (`helio_pass_sky::changes`).
    cloud_state: wgpu::Buffer,
    flashes: wgpu::Buffer,
    weather: Option<[wgpu::Buffer; 2]>,
    generation: u64,
}

impl Frames {
    pub fn new(
        gpu: &'static Gpu,
        row: AtmosphereRow,
        eye_m: f32,
        suns: &[DirectionalLight],
        add: impl FnOnce(&mut RenderGraph),
    ) -> Self {
        Self::seeing(gpu, row, eye_m, View::default(), suns, add)
    }

    pub fn seeing(
        gpu: &'static Gpu,
        row: AtmosphereRow,
        eye_m: f32,
        view: View,
        suns: &[DirectionalLight],
        add: impl FnOnce(&mut RenderGraph),
    ) -> Self {
        let lights = lights(suns);
        let camera = camera(view, glam::Vec3::Y * eye_m, [0.0; 2]);
        let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
        let wind = storage(gpu, "wind", &[0; wind::FRAME_BYTES as usize]);
        graph.add_pass(Box::new(Blows::new(wind.clone())));
        let maps = sun_transmittance::Maps::new(&gpu.device, Vec::new());
        graph.add_pass(Box::new(sun_transmittance::MapsPass::new(maps.clone())));
        graph.add_pass(Box::new(AtmospherePass::shadowing(
            &gpu.device,
            CloudQuality::default(),
            maps,
        )));
        add(&mut graph);
        graph.lock(view.side, view.side);
        let texture = |format| {
            gpu.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: view.side,
                        height: view.side,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let mut frames = Self {
            graph,
            input: Input {
                gpu,
                camera: storage(gpu, "cameras", bytemuck::cast_slice(&[camera, camera])),
                camera_data: camera,
                buffers: SceneBufferProjection::empty(),
                frame: 0,
            },
            target: texture(TARGET),
            depth: texture(wgpu::TextureFormat::Depth32Float),
            view,
            scene: [0.0; 3],
            ground: None,
            atmospheres: storage(gpu, "atmospheres", bytemuck::bytes_of(&row)),
            directional: storage(gpu, "directional", bytemuck::bytes_of(&lights)),
            wind,
            cloud_state: storage(gpu, "cloud state", &[0; 32]),
            flashes: storage(gpu, "flashes", &[0; 32]),
            weather: None,
            generation: 0,
        };
        frames.rewrite_rows();
        frames
    }

    /// The same over the ground of a planet of `radius_km`.
    pub fn over_ground(mut self, radius_km: f32) -> Self {
        let device = &self.input.gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Ground"),
            source: wgpu::ShaderSource::Wgsl(GROUND.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Ground"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        let size = [radius_km, self.view.side as f32, 0.0, 0.0];
        let size = storage(self.input.gpu, "Ground", bytemuck::cast_slice(&size));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Ground"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.input.camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: size.as_entire_binding(),
                },
            ],
        });
        self.ground = Some((pipeline, group));
        self
    }

    /// Puts the eye at `eye` (metres) for the next frame: it moved there since
    /// the last one.
    pub fn move_to(&mut self, eye: glam::Vec3) {
        self.place(eye, [0.0; 2]);
    }

    /// Turns the eye to look up by `pitch` radians for the next frame.
    pub fn turn_to(&mut self, pitch: f32) {
        self.view.pitch = pitch;
        self.shake([0.0; 2]);
    }

    /// Moves the next frame's picture by `jitter` pixels (y down), as the
    /// frame's own jitter does.
    pub fn shake(&mut self, jitter: [f32; 2]) {
        let [x, y, z, _] = self.input.camera_data.position_near;
        self.place(glam::vec3(x, y, z), jitter);
    }

    fn place(&mut self, eye: glam::Vec3, jitter: [f32; 2]) {
        let mut camera = camera(self.view, eye, jitter);
        camera.prev_view_proj = self.input.camera_data.view_proj;
        self.input.camera_data = camera;
        let bytes = bytemuck::bytes_of(&camera);
        self.input
            .gpu
            .queue
            .write_buffer(&self.input.camera, 0, bytes);
    }

    /// The picture, a row after the other.
    pub fn picture(&self) -> Vec<[f32; 4]> {
        let gpu = self.input.gpu;
        let side = self.view.side;
        let stride = (side * 8).next_multiple_of(256);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Picture"),
            size: u64::from(stride * side),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.target.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            self.target.texture().size(),
        );
        gpu.queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |mapped| mapped.expect("readable"));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mapped = buffer.get_mapped_range(..).unwrap();
        mapped
            .chunks(stride as usize)
            .flat_map(|row| bytemuck::cast_slice::<u8, [half::f16; 4]>(&row[..side as usize * 8]))
            .map(|pixel| pixel.map(|v| v.to_f32()))
            .collect()
    }

    /// Another sky under other `suns` for the next frames.
    pub fn under(&mut self, row: AtmosphereRow, suns: &[DirectionalLight]) {
        let gpu = self.input.gpu;
        self.atmospheres = storage(gpu, "atmospheres", bytemuck::bytes_of(&row));
        self.directional = storage(gpu, "directional", bytemuck::bytes_of(&lights(suns)));
        self.rewrite_rows();
    }

    /// The next frames each come `delta` seconds after the one before.
    pub fn every(&mut self, delta: f32) {
        self.graph.set_frame_clock(0.0, delta);
    }

    /// A wind of the level.
    pub fn blow(&mut self, direction: [f32; 3], speed: f32) {
        let [x, y, z] = direction;
        const WORDS: usize = wind::FRAME_BYTES as usize / 4;
        let mut wind = [0.0f32; WORDS];
        wind[..3].copy_from_slice(&[x, y, z].map(|part| part * speed));
        // `FrameWind.present`, its last word.
        wind[WORDS - 1] = 1.0;
        let queue = &self.input.gpu.queue;
        queue.write_buffer(&self.wind, 0, bytemuck::cast_slice(&wind));
    }

    /// What a game says of the clouds.
    pub fn say_of_clouds(&mut self, rows: &[helio_pass_sky::CloudStateRow]) {
        self.cloud_state = storage(self.input.gpu, "cloud state", bytemuck::cast_slice(rows));
        self.rewrite_rows();
    }

    /// The lightning that there is now.
    pub fn strike(&mut self, flashes: &[helio_pass_sky::flashes::FlashRow]) {
        self.flashes = storage(self.input.gpu, "flashes", bytemuck::cast_slice(flashes));
        self.rewrite_rows();
    }

    /// The weather that a game simulates for the first sky.
    pub fn tell_the_weather(&mut self, map: Option<&helio_pass_sky::weather_map::WeatherMap>) {
        // The buffers stay when no sky has weather in them.
        let cells: &[[u32; 4]] = map.map_or(&[[0; 4]], |map| map.cells());
        let handles = [[0, map.map_or(0, |_| cells.len() as u32)]];
        self.weather = Some([
            storage(self.input.gpu, "weather cells", bytemuck::cast_slice(cells)),
            storage(
                self.input.gpu,
                "weather handles",
                bytemuck::cast_slice(&handles),
            ),
        ]);
        self.rewrite_rows();
    }

    /// The rows as written anew, with what they held.
    pub fn rewrite_rows(&mut self) {
        self.generation += 1;
        let handle = |buffer: &wgpu::Buffer, row_bytes: usize| BufferHandle {
            buffer: buffer.clone(),
            epoch: 0,
            row_bytes: row_bytes as u64,
            content_generation: self.generation,
        };
        let weather = self.weather.iter().flat_map(|[cells, handles]| {
            use helio_pass_sky::atmosphere::{WEATHER_CELLS, WEATHER_HANDLES};
            [
                (WEATHER_CELLS.key(), handle(cells, 16)),
                (WEATHER_HANDLES.key(), handle(handles, 8)),
            ]
        });
        let rows = [
            (
                BufferKey::of("atmospheres"),
                handle(&self.atmospheres, std::mem::size_of::<AtmosphereRow>()),
            ),
            (
                BufferKey::of(DIRECTIONAL_LIGHTS),
                handle(&self.directional, std::mem::size_of::<DirectionalLights>()),
            ),
            (
                helio_pass_sky::atmosphere::CLOUD_STATE.key(),
                handle(
                    &self.cloud_state,
                    std::mem::size_of::<helio_pass_sky::CloudStateRow>(),
                ),
            ),
            (
                helio_pass_sky::atmosphere::FLASHES.key(),
                handle(
                    &self.flashes,
                    std::mem::size_of::<helio_pass_sky::flashes::FlashRow>(),
                ),
            ),
        ];
        self.input.buffers = SceneBufferProjection::from_handles(rows.into_iter().chain(weather));
    }

    /// Draws a frame, and gives `see` the graph that drew it.
    pub fn frame<T>(&mut self, see: impl FnOnce(&RenderGraph) -> T) -> T {
        let mut encoder = self
            .input
            .gpu
            .device
            .create_command_encoder(&Default::default());
        let [r, g, b] = self.scene.map(f64::from);
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Unlit scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 0.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        if let Some((pipeline, group)) = &self.ground {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Ground"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(Default::default()),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.input.gpu.queue.submit([encoder.finish()]);
        if let Some(column) = self.graph.host(SCENE_COLOR) {
            self.graph.set_view(column, &self.target);
        }
        self.graph
            .execute(&self.input, &self.target, &self.depth)
            .expect("the frame renders");
        let device = &self.input.gpu.device;
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        self.input.frame += 1;
        see(&self.graph)
    }

    /// Draws frames until `ready` (a test's pass ran on what it needs).
    pub fn until(&mut self, ready: impl Fn() -> bool) {
        let start = std::time::Instant::now();
        while !ready() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(60),
                "the atmosphere never published its sky"
            );
            self.frame(|_| ());
        }
    }
}
