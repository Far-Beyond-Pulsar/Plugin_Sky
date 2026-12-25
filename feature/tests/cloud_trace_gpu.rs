//! The clouds seen from the camera (`CloudTracePass`), read back from a real
//! device. Skipped without a GPU.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::{PassContext, RenderPass, Result as HelioResult};
use helio_frame_api::sampling;
use helio_light_api::DirectionalLight;
use helio_pass_sky::clouds::{ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH};
use helio_pass_sky::{AtmosphereRow, CloudLayer, CloudTracePass, PlanetWeather};

mod common;
use common::{gpu, read, sun, Frames};

/// The clouds' pixels along a side: half the frame's (`Frames`).
const SIDE: u32 = 8;
/// Frames drawn: the reconstruction keeps none of what came before them.
const SETTLED: u32 = 64;

const COPY: &str = r#"
@group(0) @binding(0) var colour: texture_2d<f32>;
@group(0) @binding(1) var depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> copied: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = 2u * (id.y * 8u + id.x);
    copied[i] = textureLoad(colour, id.xy, 0);
    copied[i + 1u] = textureLoad(depth, id.xy, 0);
}
"#;

/// The frame's noise, all of one value: every ray starts alike.
struct Still(wgpu::TextureView);

impl RenderPass for Still {
    fn name(&self) -> &'static str {
        "CloudTestNoise"
    }
    fn writes(&self) -> &'static [&'static str] {
        &[sampling::SCALAR]
    }
    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        frame.write_texture_binding(sampling::SCALAR, &self.0, "CloudTestNoise");
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}

/// Copies the clouds' colour and depths, once they are published.
struct Copy {
    pipeline: wgpu::ComputePipeline,
    copied: wgpu::Buffer,
    frames: Arc<AtomicU32>,
}

impl RenderPass for Copy {
    fn name(&self) -> &'static str {
        "CloudTestCopy"
    }
    fn reads(&self) -> &'static [&'static str] {
        &[ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH]
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let view = |key| ctx.registry.texture_binding(key);
        let (Some(colour), Some(depth)) = (view(ATMOSPHERE_CLOUDS), view(ATMOSPHERE_CLOUD_DEPTH))
        else {
            return Ok(());
        };
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CloudTestCopy"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, wgpu::BindingResource::TextureView(colour)),
                entry(1, wgpu::BindingResource::TextureView(depth)),
                entry(2, self.copied.as_entire_binding()),
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(1, 1, 1);
        self.frames.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

/// The clouds of `row` under `suns`: each pixel's colour and opacity, and its
/// distances (km).
fn seen(row: AtmosphereRow, suns: &[DirectionalLight]) -> Vec<[[f32; 4]; 2]> {
    let gpu = gpu().expect("checked by the caller");
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("CloudTestCopy"),
        source: wgpu::ShaderSource::Wgsl(COPY.into()),
    });
    let copied = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CloudTestCopy"),
        size: u64::from(SIDE * SIDE) * 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let frames = Arc::new(AtomicU32::new(0));
    let copy = Copy {
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("CloudTestCopy"),
            layout: None,
            module: &module,
            entry_point: Some("copy"),
            compilation_options: Default::default(),
            cache: None,
        }),
        copied: copied.clone(),
        frames: frames.clone(),
    };
    let noise = device.create_texture(&wgpu::TextureDescriptor {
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
    });
    let noise = noise.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let mut drawn = Frames::new(gpu, row, 2.0, suns, |graph| {
        graph.add_pass(Box::new(Still(noise)));
        graph.add_pass(Box::new(CloudTracePass::new(device)));
        graph.add_pass(Box::new(copy));
    });
    drawn.until(|| frames.load(Ordering::Acquire) >= SETTLED);
    let pixels = read(gpu, &copied);
    pixels.chunks(2).map(|p| [p[0], p[1]]).collect()
}

/// What clouds hide is their own: as much with the sun up, with it under the
/// world, and with no light in the level at all.
#[test]
fn clouds_hide_as_much_whatever_lights_them() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let calm = |clouds| CloudLayer {
        weather: PlanetWeather::calm(),
        ..clouds
    };
    // A sky of clouds, and a bank just over the eye.
    let bank = CloudLayer {
        bottom_km: 0.03,
        top_km: 0.07,
        coverage: 1.0,
        extinction: 600.0,
        weather_km: 0.4,
        shape_km: 0.1,
        detail_km: 0.02,
        ..CloudLayer::overcast()
    };
    for (name, clouds) in [("sky", CloudLayer::overcast()), ("bank", bank)] {
        let row = AtmosphereRow::earth().with_clouds(calm(clouds));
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
