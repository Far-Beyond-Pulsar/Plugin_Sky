//! The night sky as the frame shows it: the atmosphere's pass and its
//! composite run in a render graph on a real device, and the picture is read
//! back. What the stars and the panorama add is judged alone, as the
//! difference between the same frame with and without them. Skipped without
//! a GPU.

#![expect(clippy::disallowed_methods)]

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use bytemuck::Zeroable;
use glam::{Mat3, Mat4, Vec3};
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, PassIo, RenderGraph, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_frame_api::color::SCENE_COLOR;
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::sampling;
use helio_light_api::{DirectionalLight, DirectionalLights, DIRECTIONAL_LIGHTS};
use helio_pass_sky::atmosphere::shooting_star_style;
use helio_pass_sky::{
    sky_texture, AtmosphereCompositePass, AtmospherePass, AtmosphereRow, CloudLayer,
    CloudTracePass, PlanetWeather,
};

/// Side of the picture, and its field of view: a pixel is about the size of
/// a star.
const SIDE: u32 = 192;
const FOV: f32 = 0.9;

/// The planet of the tests: 20 km of rock under 30 km of air at the origin.
const PLANET_KM: f32 = 20.0;
const AIR_KM: f32 = 30.0;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    /// The sky's passes, kept from picture to picture, and the frames drawn.
    graph: RefCell<RenderGraph>,
    /// The same with the clouds' pass.
    cloudy: RefCell<RenderGraph>,
    frames: Cell<u64>,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// One device for the file, and one test at a time on it
/// (Pulsar-Native#1647).
fn gpu() -> Option<std::sync::MutexGuard<'static, Option<Gpu>>> {
    static GPU: std::sync::LazyLock<std::sync::Mutex<Option<Gpu>>> =
        std::sync::LazyLock::new(|| {
            std::sync::Mutex::new((|| {
                let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
                let adapter =
                    pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
                let (device, queue) =
                    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                        required_limits: adapter.limits(),
                        ..Default::default()
                    }))
                    .ok()?;
                let (device, queue) = (Arc::new(device), Arc::new(queue));
                let mut graph = RenderGraph::new(&device, &queue);
                graph.add_pass(Box::new(AtmospherePass::new(&device)));
                graph.add_pass(Box::new(AtmosphereCompositePass::new(
                    &device, FORMAT, false,
                )));
                graph.lock(SIDE, SIDE);
                let mut cloudy = RenderGraph::new(&device, &queue);
                let maps = sun_transmittance::Maps::new(&device, Vec::new());
                cloudy.add_pass(Box::new(sun_transmittance::MapsPass::new(maps.clone())));
                cloudy.add_pass(Box::new(Noise::new(&device, &queue)));
                cloudy.add_pass(Box::new(AtmospherePass::shadowing(
                    &device,
                    Default::default(),
                    maps,
                )));
                cloudy.add_pass(Box::new(CloudTracePass::new(&device)));
                cloudy.add_pass(Box::new(AtmosphereCompositePass::new(
                    &device, FORMAT, false,
                )));
                cloudy.lock(SIDE, SIDE);
                Some(Gpu {
                    device,
                    queue,
                    graph: RefCell::new(graph),
                    cloudy: RefCell::new(cloudy),
                    frames: Cell::new(0),
                })
            })())
        });
    let guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        eprintln!("no GPU adapter; skipping");
        return None;
    }
    Some(guard)
}

/// What the clouds' march is jittered by: any noise does here (the frame's
/// blue noise is the spine's).
struct Noise {
    decls: Vec<PortDecl>,
    io: NoisePorts,
    mask: wgpu::TextureView,
}

struct NoisePorts {
    scalar: Port<Texture>,
}

impl Ports for NoisePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            scalar: io.publish("frame_sampling_scalar", sampling::SCALAR),
        }
    }
}

impl Noise {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        use wgpu::util::DeviceExt;
        let bytes: Vec<u8> = (0..sampling::SCALAR_BYTES as u32)
            .map(|n| (sampling::hash(n) >> 24) as u8)
            .collect();
        let mask = device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("noise"),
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
                &bytes,
            )
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let (decls, io) = NoisePorts::declared(Vec::new());
        Self { decls, io, mask }
    }
}

impl RenderPass for Noise {
    fn name(&self) -> &'static str {
        "Noise"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, _: &mut PassContext) -> helio_core::Result<()> {
        Ok(())
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_view(self.io.scalar, &self.mask);
    }
}

struct Input<'a> {
    gpu: &'a Gpu,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Input<'_> {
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

/// Where the eye is (km from the world's origin) and which way it looks: the
/// world directions of its right, up and backward axes.
#[derive(Clone, Copy)]
struct Eye {
    at_km: Vec3,
    axes: Mat3,
    /// The coordinate-space slot it is in; none: it sees them all.
    space: Option<u32>,
}

impl Eye {
    fn looking(at_km: Vec3, forward: Vec3) -> Self {
        let up = if forward.y.abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let right = forward.cross(up).normalize();
        Self {
            at_km,
            axes: Mat3::from_cols(right, right.cross(forward), -forward),
            space: None,
        }
    }

    fn in_space(self, slot: u32) -> Self {
        Self {
            space: Some(slot),
            ..self
        }
    }
}

/// The frame's colour for one sun of radiance 20 towards `sun`, linear, row
/// by row. The frames before the last let the panorama arrive when `row`
/// has one.
fn picture(gpu: &Gpu, row: AtmosphereRow, eye: Eye, sun: Vec3) -> Vec<Vec3> {
    picture_of(gpu, &[row], eye, sun)
}

/// [`picture`] of a level of several atmospheres; the first brings its night
/// sky.
fn picture_of(gpu: &Gpu, rows: &[AtmosphereRow], eye: Eye, sun: Vec3) -> Vec<Vec3> {
    frame_of(gpu, rows, eye, sun, None)
}

/// [`picture_of`] over the ground of a planet of `ground_km` around the
/// world's origin, if any; its clouds settle over a fixed number of frames
/// (they never hold still to the bit).
fn frame_of(
    gpu: &Gpu,
    rows: &[AtmosphereRow],
    eye: Eye,
    sun: Vec3,
    ground_km: Option<f64>,
) -> Vec<Vec3> {
    flight(gpu, rows, &[eye], sun, ground_km).remove(0)
}

/// [`frame_of`] from the first of `eyes`, then one frame from each of the
/// others, as a camera that never stands still gets them.
fn flight(
    gpu: &Gpu,
    rows: &[AtmosphereRow],
    eyes: &[Eye],
    sun: Vec3,
    ground_km: Option<f64>,
) -> Vec<Vec<Vec3>> {
    let row = rows[0];
    let mut lights = DirectionalLights::zeroed();
    lights.lights[0] = DirectionalLight {
        toward: sun.normalize().extend(1.0).to_array(),
        radiance: [20.0, 20.0, 20.0, 0.0],
        disk: [0.0; 4],
    };
    lights.lights[0].set_light_row(None);
    lights.count = [1, 0, 0, 0];
    let camera_at = |eye: Eye| {
        let mut camera = GpuCameraUniforms::zeroed();
        camera.view = Mat4::from_mat3(eye.axes.transpose()).to_cols_array();
        let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(FOV, 1.0, 0.1);
        camera.proj = proj.to_cols_array();
        let view_proj = proj * Mat4::from_cols_array(&camera.view);
        camera.view_proj = view_proj.to_cols_array();
        camera.inv_view_proj = view_proj.inverse().to_cols_array();
        camera.position_near = (eye.at_km * 1000.0).extend(0.1).to_array();
        camera.with_coordinate_space(eye.space)
    };
    let camera = camera_at(eyes[0]);

    let atmospheres = storage(gpu, "atmospheres", bytemuck::cast_slice(rows));
    let directional = storage(gpu, "directional", bytemuck::bytes_of(&lights));
    let handle = |buffer: &wgpu::Buffer, rows: usize| BufferHandle {
        buffer: buffer.clone(),
        epoch: 0,
        row_bytes: buffer.size() / rows as u64,
        // Another picture's rows are other content.
        content_generation: gpu.frames.get() + 1,
    };
    let mut input = Input {
        gpu,
        camera: storage(gpu, "cameras", bytemuck::cast_slice(&[camera, camera])),
        camera_data: camera,
        buffers: SceneBufferProjection::from_handles([
            (
                BufferKey::of("atmospheres"),
                handle(&atmospheres, rows.len()),
            ),
            (BufferKey::of(DIRECTIONAL_LIGHTS), handle(&directional, 1)),
        ]),
        frame: gpu.frames.get(),
    };
    let texture = |format, usage| {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIDE,
                height: SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let color = texture(FORMAT, wgpu::TextureUsages::COPY_SRC);
    let color_view = color.create_view(&Default::default());
    // Zero, as wgpu clears it: nothing drawn, sky everywhere.
    let depth = texture(
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::empty(),
    )
    .create_view(&Default::default());
    if let Some(radius) = ground_km {
        assert_eq!(eyes.len(), 1, "the ground is drawn once");
        draw_ground(gpu, &depth, eyes[0], radius);
    }

    sky_texture::set_requested(0, Some(row.sky_texture_source));
    let mut graph = match ground_km {
        Some(_) => gpu.cloudy.borrow_mut(),
        None => gpu.graph.borrow_mut(),
    };
    let mut draw = |eye: Option<&Eye>| {
        if let Some(eye) = eye {
            input.camera_data = camera_at(*eye);
            let cameras = [input.camera_data; 2];
            input.camera = storage(gpu, "cameras", bytemuck::cast_slice(&cameras));
        }
        if let Some(column) = graph.host(SCENE_COLOR) {
            graph.set_view(column, &color_view);
        }
        graph
            .execute(&input, &color_view, &depth)
            .expect("the frame renders");
        input.frame += 1;
        gpu.frames.set(input.frame);
        read(gpu, &color)
    };
    // The pipelines and the panorama arrive in the background: the picture
    // is ready once the sky covers what the target held before, the panorama
    // shows, and it holds still.
    unset(gpu, &color_view);
    let ready = |picture: &[Vec3]| {
        picture.iter().all(|c| *c != UNSET)
            && (row.sky_texture_source == sky_texture::source::NONE || mean(picture) > 0.0)
            // Clouds over the ground at the left: whiter than the air's blue.
            && (ground_km.is_none() || {
                let ground = picture[(SIDE * (SIDE * 3 / 4) + SIDE / 20) as usize];
                ground.x > 0.45 * ground.z
            })
    };
    let start = std::time::Instant::now();
    let mut last = draw(None);
    let mut still = 0;
    let hold = if ground_km.is_some() { 24 } else { 8 };
    while still < hold {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(60),
            "the picture never settled"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
        let next = draw(None);
        still = if (ground_km.is_some() || next == last) && ready(&next) {
            still + 1
        } else {
            0
        };
        last = next;
    }
    let mut pictures = vec![last];
    pictures.extend(eyes[1..].iter().map(|eye| draw(Some(eye))));
    sky_texture::set_requested(0, None);
    pictures
}

/// The depth of a ball of `radius` km around the world's origin, as `eye`
/// sees it.
fn draw_ground(gpu: &Gpu, depth: &wgpu::TextureView, eye: Eye, radius: f64) {
    // From the eye's height in doubles: a planet's radius squared leaves
    // floats no metres.
    let at = eye.at_km.as_dvec3();
    let outside = at.length_squared() - radius * radius;
    let axes = eye.axes;
    let vector = |v: Vec3| format!("vec3<f32>({:?}, {:?}, {:?})", v.x, v.y, v.z);
    let source = format!(
        "@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {{
            return vec4<f32>(f32(v & 1u) * 4.0 - 1.0, f32(v >> 1u) * 4.0 - 1.0, 0.0, 1.0);
        }}
        @fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {{
            let ndc = vec2<f32>(p.x, -p.y) * (2.0 / {side:?}) + vec2<f32>(-1.0, 1.0);
            let ray = {right} * (ndc.x * {tan:?}) + {up} * (ndc.y * {tan:?}) - {back};
            let along = dot({at}, ray) / dot(ray, ray);
            let inside = along * along - {outside:?} / dot(ray, ray);
            if inside < 0.0 || along > 0.0 {{ return 0.0; }}
            // 0.1 m over the view depth in metres.
            return 0.0001 * (sqrt(inside) - along) / ({outside:?} / dot(ray, ray));
        }}",
        side = SIDE as f32,
        tan = (FOV * 0.5).tan(),
        right = vector(axes.x_axis),
        up = vector(axes.y_axis),
        back = vector(axes.z_axis),
        at = vector(eye.at_km),
        outside = outside as f32,
    );
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ground"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ground"),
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
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
}

/// What the target holds until the sky is drawn: brighter than any of it.
const UNSET: Vec3 = Vec3::splat(4096.0);

fn unset(gpu: &Gpu, target: &wgpu::TextureView) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: UNSET.x as f64,
                    g: UNSET.y as f64,
                    b: UNSET.z as f64,
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    gpu.queue.submit([encoder.finish()]);
}

fn read(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<Vec3> {
    let row_bytes = SIDE * 8;
    assert_eq!(row_bytes % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row_bytes * SIDE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice::<u8, [half::f16; 4]>(&bytes)
        .iter()
        .map(|p| Vec3::new(p[0].to_f32(), p[1].to_f32(), p[2].to_f32()))
        .collect()
}

/// A dense, steady night sky without shooting stars.
fn stars(row: AtmosphereRow) -> AtmosphereRow {
    AtmosphereRow {
        star_count: 20000.0,
        star_twinkle_fraction: 0.0,
        shooting_stars_enabled: 0,
        ..row
    }
}

fn planet() -> AtmosphereRow {
    let mut row = stars(AtmosphereRow::earth()).around_planet([0.0; 3], 0.0);
    row.bottom_radius = PLANET_KM;
    row.top_radius = PLANET_KM + AIR_KM;
    row
}

fn mean(picture: &[Vec3]) -> f32 {
    picture.iter().map(|c| c.element_sum() / 3.0).sum::<f32>() / picture.len() as f32
}

/// The picture's mean without the stars, and how many pixels stars light
/// (by more than a hundredth, which the eye adapted to a night sees).
fn sky_and_stars(gpu: &Gpu, row: AtmosphereRow, eye: Eye, sun: Vec3) -> (f32, usize) {
    let with = picture(gpu, row, eye, sun);
    let without = picture(
        gpu,
        AtmosphereRow {
            night_sky_enabled: 0,
            ..row
        },
        eye,
        sun,
    );
    let lit = with
        .iter()
        .zip(&without)
        .filter(|(a, b)| (**a - **b).max_element() > 0.01)
        .count();
    (mean(&without), lit)
}

/// The fewest pixels stars light in a picture that shows them.
const STARRY: usize = 40;

/// A ground level is flat: far from the origin a sun under the world still
/// means night, though it stands over the horizon of the sphere the air is
/// drawn on.
#[test]
fn a_flat_level_far_from_the_origin_has_the_worlds_night() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    // 400 km towards the sun, where that sphere has turned 3.6 degrees.
    let eye = Eye::looking(
        Vec3::new(400.0, 0.002, 0.0),
        Vec3::new(0.0, 0.7, -0.7).normalize(),
    );
    let e = (-4.0f32).to_radians();
    let row = stars(AtmosphereRow::earth());
    let (_, seen) = sky_and_stars(gpu, row, eye, Vec3::new(e.cos(), e.sin(), 0.0));
    assert!(
        seen > STARRY,
        "{seen} star pixels with the sun under the world"
    );
}

/// A level in space has no planet: at the origin, metres from it and far
/// away the stars are all around, and without them nothing is drawn (a planet
/// of a metre used to hang there as a white ball).
#[test]
fn open_space_is_stars_wherever_the_camera_is() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    let row = stars(AtmosphereRow::earth()).in_open_space();
    for (at, look) in [
        (Vec3::ZERO, Vec3::NEG_Y),
        (Vec3::new(0.0, 0.0, 0.004), Vec3::NEG_Z),
        (Vec3::new(3.0, -2.0, 5.0), Vec3::X),
    ] {
        let (sky, seen) = sky_and_stars(gpu, row, Eye::looking(at, look), HIGH_SUN);
        assert!(seen > STARRY, "{seen} star pixels at {at} towards {look}");
        assert_eq!(sky, 0.0, "something but stars at {at} towards {look}");
    }
}

/// 60 degrees up over the world's horizon.
const HIGH_SUN: Vec3 = Vec3::new(0.5, 0.866_025_4, 0.0);

#[test]
fn a_camera_in_space_sees_stars_all_around_with_the_sun_up() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    // Beside the planet, 90 km from its centre, away from the sun's axis.
    let at = Vec3::new(0.0, 0.0, 90.0);
    let looks = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z];
    let seen = looks.map(|look| {
        let (_, stars) = sky_and_stars(gpu, planet(), Eye::looking(at, look), HIGH_SUN);
        println!("towards {look}: stars light {stars} pixels");
        stars
    });
    // Alike all around: below the world's horizon as above it.
    for (look, stars) in looks.iter().zip(seen) {
        assert!(stars > STARRY, "{stars} star pixels towards {look}");
    }
    // And none through the rock, which fills the middle of the view.
    let row = planet();
    let at_planet = Eye::looking(at, Vec3::NEG_Z);
    let with = picture(gpu, row, at_planet, HIGH_SUN);
    let without = picture(
        gpu,
        AtmosphereRow {
            night_sky_enabled: 0,
            ..row
        },
        at_planet,
        HIGH_SUN,
    );
    // The planet spans asin(20 / 90) = 0.224 rad of the 0.45 to each side.
    let rock = (0.224f32.tan() / (FOV * 0.5).tan() * 0.95 * SIDE as f32 * 0.5) as i32;
    for (i, (a, b)) in with.iter().zip(&without).enumerate() {
        let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
        let (dx, dy) = (x as i32 - SIDE as i32 / 2, y as i32 - SIDE as i32 / 2);
        if dx * dx + dy * dy < rock * rock {
            assert_eq!(a, b, "a star through the planet at {x}, {y}");
        }
    }
}

#[test]
fn the_side_away_from_the_sun_has_night_and_the_side_under_it_day() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    // Standing on the ground at either end of the sun's axis, looking up.
    let toward = HIGH_SUN;
    let ground = PLANET_KM + 0.002;
    let (day, day_stars) =
        sky_and_stars(gpu, planet(), Eye::looking(toward * ground, toward), toward);
    let (night, night_stars) = sky_and_stars(
        gpu,
        planet(),
        Eye::looking(-toward * ground, -toward),
        toward,
    );
    println!("day {day:.5} + {day_stars} star pixels; night {night:.5} + {night_stars}");
    assert!(day > 0.05, "the day side's sky is dark: {day}");
    assert_eq!(day_stars, 0, "stars at noon");
    assert!(
        night < day * 0.01,
        "the night side's sky is {night} of {day}"
    );
    assert!(night_stars > STARRY, "no stars on the night side");
}

#[test]
fn a_flat_level_has_its_night_when_the_sun_is_under_the_world() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    let row = stars(AtmosphereRow::earth());
    let eye = Eye::looking(
        Vec3::new(0.0, 0.002, 0.0),
        Vec3::new(0.0, 0.7, -0.7).normalize(),
    );
    let at = |elevation: f32| {
        let e = elevation.to_radians();
        let (sky, stars) = sky_and_stars(gpu, row, eye, Vec3::new(e.cos(), e.sin(), 0.0));
        println!("sun {elevation} degrees up: sky {sky:.5}, {stars} star pixels");
        (sky, stars)
    };
    let (noon, day_stars) = at(60.0);
    assert!(noon > 0.05);
    assert_eq!(day_stars, 0, "stars at noon");
    let (midnight, night_stars) = at(-60.0);
    assert!(midnight < noon * 0.01);
    assert!(night_stars > STARRY);
}

/// Turning the sky one way shows what turning the camera the other way does:
/// in space, away from the sun, nothing else is in the picture.
#[test]
fn a_turned_sky_carries_its_stars_its_shooting_stars_and_its_panorama() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    let turn = [0.7f32, -0.4, 1.1];
    let world_from_sky =
        Mat3::from_cols_array_2d(&sky_texture::rotation(turn[0], turn[1], turn[2]));
    let file = write_panorama();
    let source = sky_texture::file_source(&file);
    let at = Vec3::new(0.0, 0.0, 90.0);
    let sun = Vec3::NEG_Z;
    let away = Vec3::new(0.3, 0.2, 1.0).normalize();
    let only_stars = planet();
    // As many as there can be, bright and with long trains. The frame's clock
    // stands still here, so they do too.
    let only_shooting_stars = AtmosphereRow {
        star_count: 0.0,
        star_brightness: 40.0,
        shooting_stars_enabled: 1,
        shooting_star_rate: 6000.0,
        shooting_star_length: 0.5,
        ..planet()
    };
    // Which few of them are burning at that instant, and where, follows from
    // a hash the GPU evaluates with its own `sin`, so look around the sky's
    // upper half (away from the sun and the planet behind it) for one.
    let around: Vec<Vec3> = [0.35f32, 0.75]
        .iter()
        .flat_map(|&up| {
            (0..8).map(move |i| {
                let turn = i as f32 / 8.0 * std::f32::consts::TAU;
                let flat = (1.0 - up * up).sqrt();
                Vec3::new(flat * turn.cos(), up, flat * turn.sin())
            })
        })
        .map(|sky| world_from_sky * sky)
        .filter(|world| world.dot(sun) < 0.6)
        .collect();
    let only_panorama = AtmosphereRow {
        night_sky_enabled: 0,
        sky_texture_source: source,
        sky_texture_intensity: 1.0,
        sky_texture_yaw: 0.3,
        sky_texture_pitch: 0.2,
        ..planet()
    };
    for (what, row, towards) in [
        ("stars", only_stars, vec![away]),
        ("shooting stars", only_shooting_stars, around),
        ("panorama", only_panorama, vec![away]),
    ] {
        // The first look with something to turn, and the camera that sees,
        // in a still sky, what that look sees in the turned one.
        let (towards, look, expected, light) = towards
            .iter()
            .find_map(|&towards| {
                let look = Eye::looking(at, towards);
                let back = Eye {
                    at_km: at,
                    axes: world_from_sky.transpose() * look.axes,
                    space: None,
                };
                let expected = picture(gpu, row, back, sun);
                let light = mean(&expected);
                (light > 1e-4).then_some((towards, look, expected, light))
            })
            .unwrap_or_else(|| panic!("no {what} anywhere to turn"));
        let still = picture(gpu, row, look, sun);
        let turned = picture(
            gpu,
            AtmosphereRow {
                sky_yaw: turn[0],
                sky_pitch: turn[1],
                sky_roll: turn[2],
                ..row
            },
            look,
            sun,
        );
        let off = |a: &[Vec3], b: &[Vec3]| {
            mean(
                &a.iter()
                    .zip(b)
                    .map(|(a, b)| (*a - *b).abs())
                    .collect::<Vec<_>>(),
            )
        };
        let (error, change) = (off(&turned, &expected), off(&turned, &still));
        println!(
            "{what} towards {towards}: light {light:.5}, off by {error:.6}, moved by {change:.5}"
        );
        assert!(change > light * 0.2, "the {what} did not turn");
        assert!(
            error < light * 0.02,
            "the {what} turned elsewhere: {error} of {light}"
        );
    }
    let _ = std::fs::remove_file(file);
}

/// Constellation lines only add light, between stars, and change nothing
/// while off.
#[test]
fn constellation_lines_add_light_to_the_night_sky() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    let at = Vec3::new(0.0, 0.0, 90.0);
    let eye = Eye::looking(at, Vec3::new(0.3, 0.2, 1.0).normalize());
    // The lines are hairlines far thinner than a pixel of this small picture
    // (0.00004 rad against 0.005), so they keep under 2 % of their brightness
    // here: turned up far past a level's to be counted.
    let row = AtmosphereRow {
        star_count: 3000.0,
        constellation_brightness: 16.0,
        ..planet()
    };
    let off = picture(gpu, row, eye, Vec3::NEG_Z);
    let on = picture(
        gpu,
        AtmosphereRow {
            constellation_lines_enabled: 1,
            ..row
        },
        eye,
        Vec3::NEG_Z,
    );
    let mut lit = 0;
    for (a, b) in on.iter().zip(&off) {
        assert!((*b - *a).max_element() < 1e-3, "a line took light away");
        lit += usize::from((*a - *b).max_element() > 0.01);
    }
    println!("lines light {lit} pixels");
    assert!(lit > STARRY, "{lit} line pixels");
}

/// The star style draws shooting stars over the meteors' schedule, with and
/// without its flare, train and afterglow.
#[test]
fn star_style_shooting_stars_show() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    let at = Vec3::new(0.0, 0.0, 90.0);
    let looks = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::Z];
    let row = AtmosphereRow {
        star_count: 0.0,
        star_brightness: 40.0,
        shooting_stars_enabled: 1,
        shooting_star_style: shooting_star_style::STAR,
        shooting_star_rate: 6000.0,
        shooting_star_length: 0.5,
        ..planet()
    };
    let bare = AtmosphereRow {
        shooting_star_flare: 0.0,
        shooting_star_trail: 0.0,
        shooting_star_afterglow: 0.0,
        ..row
    };
    let light = |row: AtmosphereRow| {
        looks
            .iter()
            .map(|look| {
                let eye = Eye::looking(at, *look);
                let with = picture(gpu, row, eye, Vec3::NEG_Z);
                let without = picture(
                    gpu,
                    AtmosphereRow {
                        shooting_stars_enabled: 0,
                        ..row
                    },
                    eye,
                    Vec3::NEG_Z,
                );
                mean(&with) - mean(&without)
            })
            .sum::<f32>()
    };
    let (full, heads) = (light(row), light(bare));
    println!("star-style light {full}, heads alone {heads}");
    assert!(full > 1e-4, "no shooting stars: {full}");
    assert!(full > heads, "the train adds nothing: {full} <= {heads}");
}

/// A panorama that differs in every direction: red around, green up.
fn write_panorama() -> std::path::PathBuf {
    let (w, h) = (256u32, 128u32);
    let pixels: Vec<image::Rgb<f32>> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let around = (x as f32 + 0.5) / w as f32 * std::f32::consts::TAU;
                image::Rgb([
                    1.0 + (3.0 * around).sin(),
                    (y as f32 + 0.5) / h as f32 * 2.0,
                    1.0 + (5.0 * around).cos(),
                ])
            })
        })
        .collect();
    let dir = std::env::temp_dir().join("pulsar_sky_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{}_turned.hdr", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    image::codecs::hdr::HdrEncoder::new(std::io::BufWriter::new(file))
        .encode(&pixels, w as usize, h as usize)
        .unwrap();
    path
}

/// A planet with its own air at `at_km`, without a night sky of its own:
/// `rock` km of it under `air` km.
fn neighbour(at_km: Vec3, rock: f32, air: f32) -> AtmosphereRow {
    let mut row = AtmosphereRow::mars().around_planet((at_km * 1000.0).to_array(), 0.0);
    row.bottom_radius = rock;
    row.top_radius = rock + air;
    row.night_sky_enabled = 0;
    row
}

/// The largest difference between two pictures, and the mean of the first.
fn apart(a: &[Vec3], b: &[Vec3]) -> (f32, f32) {
    let worst = a
        .iter()
        .zip(b)
        .map(|(a, b)| (*a - *b).abs().max_element())
        .fold(0.0, f32::max);
    (worst, mean(a))
}

/// A planet's air looks the same whether it is the frame's sky or one more in
/// sight: seen from space both are marched. (The camera turns its back on the
/// larger one, which is the frame's sky then.)
#[test]
fn another_planets_air_is_drawn_as_its_own_sky_is() {
    let Some(guard) = gpu() else { return };
    let gpu = guard.as_ref().unwrap();
    let eye = Eye::looking(Vec3::new(0.0, 0.0, 200.0), Vec3::Z);
    let sun = Vec3::new(1.0, 0.4, -0.3);
    let mut home = planet();
    home.night_sky_enabled = 0;
    let other = neighbour(Vec3::new(5.0, -3.0, 330.0), 12.0, 9.0);
    let alone = picture(gpu, other, eye, sun);
    assert!(mean(&alone) > 0.01, "the other planet is in view");
    for rows in [[home, other], [other, home]] {
        let both = picture_of(gpu, &rows, eye, sun);
        let (worst, mean) = apart(&alone, &both);
        assert!(worst < 0.002, "{worst} apart where the mean is {mean}");
    }
}

/// From inside a planet's air another planet shows through it: dimmed by the
/// air, never where the ground hides it, and the sky around it unchanged.
#[test]
fn another_planet_shows_through_the_air_and_not_through_the_ground() {
    let Some(guard) = gpu() else { return };
    let gpu = guard.as_ref().unwrap();
    let mut home = planet();
    home.night_sky_enabled = 0;
    let sun = Vec3::new(1.0, 0.6, -0.3);
    let at = Vec3::new(0.0, PLANET_KM + 0.01, 0.0);
    for (way, seen) in [(Vec3::Y, true), (Vec3::NEG_Y, false)] {
        let other = neighbour(way * 200.0, 30.0, 10.0);
        let eye = Eye::looking(at, way);
        let sky = picture(gpu, home, eye, sun);
        let alone = picture(gpu, other, eye, sun);
        let both = picture_of(gpu, &[home, other], eye, sun);
        let mut lit = 0;
        for ((sky, alone), both) in sky.iter().zip(&alone).zip(&both) {
            let added = *both - *sky;
            if !seen || *alone == Vec3::ZERO {
                // A step or two of the target's half floats.
                let step = 2e-3 * sky.max_element().max(1.0);
                assert!(added.abs().max_element() < step, "{added} over {sky}");
            } else if alone.min_element() > 0.05 {
                lit += 1;
                // The sky in front of it is dimmed by nothing; the other
                // planet by the air, blue the most.
                let through = added / *alone;
                assert!(
                    through.x > 0.2 && through.x < 1.0 && through.z < through.x,
                    "{through} of it comes through"
                );
            }
        }
        assert_eq!(lit > 100, seen, "{lit} pixels of it lit");
    }
}

/// Two planets look alike whichever of them is the frame's sky: between them
/// it stays with the one the camera comes from, and the picture is the same
/// from either side. One stands partly before the other.
#[test]
fn the_sky_changes_hands_unseen() {
    let Some(guard) = gpu() else { return };
    let gpu = guard.as_ref().unwrap();
    let sun = Vec3::new(1.0, 0.4, 0.8);
    let near = neighbour(Vec3::new(-14.0, 0.0, -200.0), 20.0, 10.0);
    let mut far = planet().around_planet([40_000.0, 0.0, -350_000.0], 0.0);
    far.night_sky_enabled = 0;
    let rows = [near, far];
    let eye = Eye::looking(Vec3::ZERO, Vec3::NEG_Z);
    let beside = |at: Vec3| Eye::looking(at, Vec3::NEG_Z);
    picture_of(gpu, &rows, beside(Vec3::new(-14.0, 0.0, -150.0)), sun);
    let from_near = picture_of(gpu, &rows, eye, sun);
    picture_of(gpu, &rows, beside(Vec3::new(40.0, 0.0, -280.0)), sun);
    let from_far = picture_of(gpu, &rows, eye, sun);
    let (worst, mean) = apart(&from_near, &from_far);
    assert!(mean > 0.01, "both are in view: {mean}");
    assert!(worst < 0.005, "{worst} apart, mean {mean}");
}

/// The night sky is the level's: the stars are the same from near a planet
/// that has none of its own.
#[test]
fn the_stars_are_the_levels_whichever_air_is_nearest() {
    let Some(guard) = gpu() else { return };
    let gpu = guard.as_ref().unwrap();
    let home = planet();
    let other = neighbour(Vec3::new(0.0, 0.0, 600.0), 20.0, 10.0);
    let eye = Eye::looking(Vec3::new(0.0, 0.0, 550.0), Vec3::NEG_Y);
    let sun = Vec3::X;
    let of_home = picture(gpu, home, eye, sun);
    let by_other = picture_of(gpu, &[home, other], eye, sun);
    let (worst, mean) = apart(&of_home, &by_other);
    assert!(mean > 0.0, "stars are in view");
    assert!(worst < 1e-3, "{worst} apart, mean {mean}");
}

/// An overcast planet from high up shows no pattern of pixels: the clouds
/// lie over the ground of every pixel, however fast it recedes from one to
/// the next (each pixel compared the half-resolution clouds' distance with
/// its own ground's, and every second one was nearer than the clouds).
#[test]
fn clouds_from_high_up_cover_every_pixel() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.as_ref().unwrap();
    const EARTH_KM: f64 = 6360.0;
    let row = AtmosphereRow::earth()
        .around_planet([0.0; 3], EARTH_KM * 1e3)
        .with_clouds(CloudLayer {
            weather: PlanetWeather::calm(),
            ..CloudLayer::overcast()
        });
    for (up_km, down) in [(20.0, 0.2f32), (300.0, 0.5), (2000.0, 0.9)] {
        let at = Vec3::Y * (EARTH_KM + up_km) as f32;
        let look = Vec3::new(down.cos(), -down.sin(), 0.0);
        let shown = frame_of(
            gpu,
            &[row],
            Eye::looking(at, look),
            HIGH_SUN,
            Some(EARTH_KM),
        );
        // How much a pixel differs from the mean of those over and under it,
        // as a share of it, in the picture's lower half (ground): the median,
        // because the few breaks an overcast has are the ground, rightly.
        // (With the fault: 0.008 from 300 km and 0.23 from 2000 km.)
        let side = SIDE as usize;
        let light = |x: usize, y: usize| shown[y * side + x].element_sum();
        let mut apart = Vec::new();
        for y in side / 2..side - 1 {
            for x in 0..side {
                let around = 0.5 * (light(x, y - 1) + light(x, y + 1));
                apart.push((light(x, y) - around).abs() / around);
            }
        }
        apart.sort_by(f32::total_cmp);
        let comb = apart[apart.len() / 2];
        assert!(
            comb < 0.004,
            "{up_km} km up: {comb} from one row to the next"
        );
    }
}

/// A view has the sky of the space it is in and no other's: not the air of the
/// world from inside a portal's space, nor the other way round. One that sees
/// every space has both.
#[test]
fn a_view_has_the_sky_of_its_space() {
    let Some(guard) = gpu() else { return };
    let gpu = guard.as_ref().unwrap();
    let eye = Eye::looking(Vec3::new(0.0, 0.0, 200.0), Vec3::Z);
    let sun = Vec3::new(1.0, 0.4, -0.3);
    let mut home = neighbour(Vec3::new(-20.0, 8.0, 340.0), 14.0, 12.0);
    home.rayleigh_scattering = AtmosphereRow::earth().rayleigh_scattering;
    let other = AtmosphereRow {
        space: 3,
        ..neighbour(Vec3::new(20.0, -6.0, 330.0), 12.0, 9.0)
    };
    let world = picture(gpu, home, eye, sun);
    let portal = picture(gpu, other, eye, sun);
    assert!(mean(&world) > 0.01 && mean(&portal) > 0.01, "both in view");
    for rows in [[home, other], [other, home]] {
        for (slot, alone) in [(0, &world), (3, &portal)] {
            let seen = picture_of(gpu, &rows, eye.in_space(slot), sun);
            let (worst, mean) = apart(alone, &seen);
            assert!(worst < 0.002, "space {slot}: {worst} apart, mean {mean}");
        }
        let both = picture_of(gpu, &rows, eye, sun);
        assert!(apart(&world, &both).0 > 0.05 && apart(&portal, &both).0 > 0.05);
    }
}

/// A camera below the planet's ground, in a valley or a cave, sees the sky it
/// would see from the ground over it: the same light up and under the horizon,
/// and no sun or stars through the ground.
#[test]
fn a_camera_below_the_ground_sees_the_sky_of_the_ground() {
    let Some(guard) = gpu() else { return };
    let gpu = guard.as_ref().unwrap();
    let row = stars(AtmosphereRow::earth());
    let low = |degrees: f32| {
        let e = degrees.to_radians();
        Vec3::new(e.cos(), e.sin(), 0.0)
    };
    let mut faults = Vec::new();
    // By day, at dusk with the sun in view, and at night with the sun under
    // the ground in the middle of the picture.
    for (sun, look) in [
        (HIGH_SUN, Vec3::X),
        (HIGH_SUN, Vec3::Y),
        (HIGH_SUN, low(-60.0)),
        (low(3.0), low(3.0)),
        (low(-12.0), low(-12.0)),
        (low(-12.0), Vec3::Y),
    ] {
        let on_it = picture(gpu, row, Eye::looking(Vec3::ZERO, look), sun);
        for depth_km in [0.02, 0.4, 4.0, 11.0] {
            let below = picture(gpu, row, Eye::looking(Vec3::Y * -depth_km, look), sun);
            let (worst, mean) = apart(&on_it, &below);
            // The light at the horizon changes with every metre of height at
            // dusk, and the planet's radius in floats has steps of half a metre.
            let off = on_it
                .iter()
                .zip(&below)
                .filter(|(a, b)| {
                    let allowed = 0.03 * a.max_element() + 0.01 * mean;
                    !b.is_finite() || (**a - **b).abs().max_element() > allowed
                })
                .count();
            println!("{depth_km} km below, sun {sun}, towards {look}: worst {worst}, mean {mean}, {off} pixels off");
            if off > SIDE as usize {
                faults.push((depth_km, sun, look, off));
            }
        }
    }
    assert!(faults.is_empty(), "not the ground's sky: {faults:?}");
}

/// How much two pictures differ, on average over the pixels.
fn moved(a: &[Vec3], b: &[Vec3]) -> f32 {
    let differences = a.iter().zip(b).map(|(a, b)| (*a - *b).abs().max_element());
    differences.sum::<f32>() / a.len() as f32
}

/// From orbit down to the ground the sky never jumps, and no frame of the way
/// shows an earlier one's sky: not where the eye comes into the air, nor
/// anywhere else. It is the sky of the planet that is flown to, wherever it
/// stands in the world and however it is turned, with another one near.
#[test]
fn a_flight_from_orbit_to_the_ground_shows_the_planets_own_sky_without_a_jump() {
    let Some(guard) = gpu() else { return };
    let gpu = guard.as_ref().unwrap();
    const EARTH_KM: f64 = 6360.0;
    const ORBIT_KM: f64 = 400.0;
    const STEPS: u32 = 96;
    let mut earth = AtmosphereRow::earth().around_planet([0.0; 3], EARTH_KM * 1e3);
    earth.night_sky_enabled = 0;
    let air_km = f64::from(earth.top_radius - earth.bottom_radius);
    let height = |step: u32| ORBIT_KM * (0.02 / ORBIT_KM).powf(f64::from(step) / f64::from(STEPS));
    assert!(height(1) > air_km && height(STEPS) < 0.03);
    // The horizon stays in the middle of the picture, the sun to the right.
    let eye = |turn: Mat3, centre_km: Vec3, height: f64| {
        let dip = (EARTH_KM / (EARTH_KM + height)).acos() as f32;
        let mut eye = Eye::looking(
            turn * Vec3::Y * (EARTH_KM + height) as f32 + centre_km,
            Vec3::new(0.0, -dip.sin(), -dip.cos()),
        );
        eye.axes = turn * eye.axes;
        eye
    };
    let sun = Vec3::new(0.8, 0.5, -0.6);
    let fly = |rows: &[AtmosphereRow], turn: Mat3, centre_km: Vec3| {
        let eyes: Vec<_> = (0..=STEPS)
            .map(|step| eye(turn, centre_km, height(step)))
            .collect();
        flight(gpu, rows, &eyes, turn * sun, None)
    };
    let shown = fly(&[earth], Mat3::IDENTITY, Vec3::ZERO);
    assert!(mean(&shown[STEPS as usize]) > 0.5, "the ground has a day");
    let moves: Vec<f32> = shown
        .windows(2)
        .map(|two| moved(&two[0], &two[1]))
        .collect();
    for (step, near) in moves.windows(3).enumerate() {
        assert!(
            near[1] < 1.2 * near[0].max(near[2]) + 5e-4,
            "at {} km the picture moves by {near:?}",
            height(step as u32 + 1)
        );
    }
    // A step of a metre into the air: marched above it, from the maps below.
    let eyes = [0.0005, -0.0005].map(|up| eye(Mat3::IDENTITY, Vec3::ZERO, air_km + up));
    let edge = flight(gpu, &[earth], &eyes, sun, None);
    let step = moved(&edge[0], &edge[1]);
    assert!(step < 0.003, "{step} apart at the top of the air");
    for step in (0..=STEPS).step_by(16) {
        let at = eye(Mat3::IDENTITY, Vec3::ZERO, height(step));
        let (worst, _) = apart(&picture(gpu, earth, at, sun), &shown[step as usize]);
        assert!(
            worst < 0.002,
            "{} km up, {worst} from the sky there",
            height(step)
        );
    }
    let turn = Mat3::from_axis_angle(Vec3::new(0.3, -0.5, 0.8).normalize(), 2.0);
    let centre = Vec3::new(3000.0, -9000.0, 5000.0);
    let elsewhere =
        AtmosphereRow { ..earth }.around_planet((centre * 1000.0).to_array(), EARTH_KM * 1e3);
    let other = neighbour(
        turn * Vec3::new(2000.0, 9000.0, 14000.0) + centre,
        3390.0,
        60.0,
    );
    let there = fly(&[elsewhere, other], turn, centre);
    for (step, (here, there)) in shown.iter().zip(&there).enumerate() {
        let (worst, _) = apart(here, there);
        // The eye is a few metres off there: a kilometre has few bits left.
        assert!(worst < 0.03, "{} km up, {worst} apart", height(step as u32));
    }
}
