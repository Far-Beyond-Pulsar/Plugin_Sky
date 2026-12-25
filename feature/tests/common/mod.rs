//! What the tests that run the atmosphere's pass on a device share: the
//! device, a sun, and [`Frames`] of a graph over one atmosphere's rows.
#![allow(dead_code)] // Each test binary uses its own part.

pub mod quadrature;

use std::sync::Arc;

use bytemuck::Zeroable;
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, RenderGraph, SceneBufferProjection, SceneInput,
};
use helio_frame_api::lighting::sun_transmittance;
use helio_light_api::{DirectionalLight, DirectionalLights, DIRECTIONAL_LIGHTS};
use helio_pass_sky::{AtmospherePass, AtmosphereRow};

pub struct Gpu {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
}

pub fn gpu() -> Option<&'static Gpu> {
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
                | wgpu::BufferUsages::COPY_SRC,
        })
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

/// A graph of the atmosphere's pass and a test's own after it, over one
/// atmosphere row, seen from `eye_m` metres over the origin.
pub struct Frames {
    graph: RenderGraph,
    input: Input,
    target: wgpu::TextureView,
    depth: wgpu::TextureView,
    atmospheres: wgpu::Buffer,
    directional: wgpu::Buffer,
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
        let mut lights = DirectionalLights::zeroed();
        lights.lights[..suns.len()].copy_from_slice(suns);
        lights.count = [suns.len() as u32, 0, 0, 0];
        let mut camera = GpuCameraUniforms::zeroed();
        let from_world = glam::Mat4::from_rotation_x(-view.pitch)
            * glam::Mat4::from_translation(glam::Vec3::NEG_Y * eye_m);
        let proj =
            glam::camera::rh::proj::directx::perspective_infinite_reverse(view.fov_y, 1.0, 0.1);
        let view_proj = proj * from_world;
        camera.view = from_world.to_cols_array();
        camera.proj = proj.to_cols_array();
        camera.view_proj = view_proj.to_cols_array();
        camera.prev_view_proj = camera.view_proj;
        camera.inv_view_proj = view_proj.inverse().to_cols_array();
        camera.position_near = [0.0, eye_m, 0.0, 0.1];
        let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
        let maps = sun_transmittance::Maps::new(&gpu.device, Vec::new());
        graph.add_pass(Box::new(sun_transmittance::MapsPass::new(maps.clone())));
        graph.add_pass(Box::new(AtmospherePass::shadowing(
            &gpu.device,
            Default::default(),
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
                        | wgpu::TextureUsages::TEXTURE_BINDING,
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
            target: texture(wgpu::TextureFormat::Rgba8Unorm),
            depth: texture(wgpu::TextureFormat::Depth32Float),
            atmospheres: storage(gpu, "atmospheres", bytemuck::bytes_of(&row)),
            directional: storage(gpu, "directional", bytemuck::bytes_of(&lights)),
            generation: 0,
        };
        frames.rewrite_rows();
        frames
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
        self.input.buffers = SceneBufferProjection::from_handles([
            (
                BufferKey::of("atmospheres"),
                handle(&self.atmospheres, std::mem::size_of::<AtmosphereRow>()),
            ),
            (
                BufferKey::of(DIRECTIONAL_LIGHTS),
                handle(&self.directional, std::mem::size_of::<DirectionalLights>()),
            ),
        ]);
    }

    /// Draws a frame, and gives `see` the graph that drew it.
    pub fn frame<T>(&mut self, see: impl FnOnce(&RenderGraph) -> T) -> T {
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
