//! The clouds seen from the camera (`CloudTracePass`), read back from a real
//! device. Skipped without a GPU.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::graph::ports::{Io, Opt, Port, PortDecl, Texture};
use helio_core::{PassContext, PassIo, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::SceneRay;
use helio_frame_api::sampling;
use helio_light_api::DirectionalLight;
use helio_pass_sky::clouds::{ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH};
use helio_pass_sky::{AtmosphereRow, CloudLayer, CloudTracePass, PlanetWeather};

use wgpu::util::DeviceExt;

mod common;
use common::quadrature::Quadrature;
use common::{gpu, read, sun, Frames, View};

/// Frames drawn: the reconstruction keeps none of what came before them.
const SETTLED: u32 = 64;
/// Metres the eye is up.
const EYE: f32 = 2.0;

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

/// The frame's noise.
struct Noise {
    decls: Vec<PortDecl>,
    port: Port<Texture>,
    noise: wgpu::TextureView,
}

impl Noise {
    fn new(noise: wgpu::TextureView) -> Self {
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
    let texels: Vec<u8> = (0..sampling::SCALAR_BYTES as u32).map(noise).collect();
    let noise = device.create_texture_with_data(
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
    let mut drawn = Frames::seeing(gpu, row, eye, view, suns, |graph| {
        graph.add_pass(Box::new(Noise::new(noise)));
        graph.add_pass(Box::new(CloudTracePass::new(device)));
        graph.add_pass(Box::new(copy));
    });
    drawn.until(|| frames.load(Ordering::Acquire) >= SETTLED);
    let pixels = read(gpu, &copied);
    pixels.chunks(2).map(|p| [p[0], p[1]]).collect()
}

/// Noise without a pattern.
fn white(texel: u32) -> u8 {
    sampling::hash(texel).to_le_bytes()[3]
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
        coverage: 0.6,
        ..bank()
    };
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let drawn = seen(row, EYE, view, &[], white);

    let side = view.side / 2;
    let rays: Vec<SceneRay> = (0..side * side)
        .map(|i| {
            let on =
                |k: u32| ((k as f32 + 0.5) / side as f32 * 2.0 - 1.0) * (0.5 * view.fov_y).tan();
            let ahead = glam::Vec3::new(on(i % side), -on(i / side), -1.0).normalize();
            let ahead = glam::Quat::from_rotation_x(view.pitch) * ahead;
            SceneRay::new([0.0, EYE, 0.0], 400.0, ahead.to_array(), 0)
        })
        .collect();
    let rays = common::storage(gpu, "Cloud ways", bytemuck::cast_slice(&rays));
    // A point every 20 cm.
    let rows = 128;
    let sum = Quadrature::new(&gpu.device, &rays, 1, side * side, rows);
    let (depth, ran) = (sum.depth.clone(), sum.ran.clone());
    Frames::seeing(gpu, row, EYE, view, &[], |graph| {
        graph.add_pass(Box::new(sum))
    })
    .until(|| ran.load(Ordering::Acquire));
    let exact = read(gpu, &depth);

    let mut off = Vec::new();
    for (i, (drawn, exact)) in drawn.iter().zip(exact.chunks(rows as usize)).enumerate() {
        let [depth, far] = [0, 2].map(|k| exact.iter().map(|part| part[k]).sum::<f32>());
        let through = (-depth).exp();
        if !(0.02..0.98).contains(&through) {
            continue;
        }
        // What is nearer weighs more in where they are drawn.
        let (stands, far) = (drawn[1][0], far / depth);
        assert!(
            (0.8..1.1).contains(&(stands / far)),
            "pixel {i}, {through} through: at {stands} km, not {far}"
        );
        if (0.1..0.9).contains(&through) {
            off.push((1.0 - drawn[0][3] - through).abs());
        }
    }
    let mean = off.iter().sum::<f32>() / off.len() as f32;
    println!("{} pixels, off by {mean}", off.len());
    assert!(off.len() > 500);
    // 0.014 of it is the march's own steps; with the weather a step late, 0.031.
    assert!(mean < 0.02, "{mean}");
}

/// The side of a cloud has no stripes across it: the march's steps do not show.
/// It is about as rough down the picture as across it.
#[test]
fn the_side_of_a_cloud_shows_no_steps() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    // The voxel planet's clouds, from over them.
    let clouds = CloudLayer {
        weather: PlanetWeather {
            seed: 2,
            ..PlanetWeather::earth()
        },
        ..CloudLayer::cumulus()
    };
    let view = View {
        side: 640,
        fov_y: 0.8,
        pitch: -0.25,
    };
    let row = AtmosphereRow::earth().with_clouds(clouds);
    let drawn = seen(row, 5000.0, view, &[sun(35.0, 30.0, [20.0; 3])], white);
    // On the nearest cloud, which ends beyond them.
    let (across, down) = (1..50u32, 142..164u32);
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
    // 1.4 as it is, 2.5 with the weather held for three steps.
    assert!(stripes < 2.0, "{stripes}");
}
