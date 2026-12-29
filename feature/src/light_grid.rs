//! The clouds' light grid (`shaders/cloud_grid.wgsl`): a volume of four
//! squares about the camera, out to the horizon, that holds how much cloud
//! there is round a point and how much of each light and of the sky reaches
//! it. The clouds' light networks read it at every step of a view ray in place
//! of a march to each light. The frame says on the GPU which of its blocks are
//! made (`cloud_grid_resolve`), so it is dispatched indirectly.

use helio_core::graph::ports::{Buffer, Contract, Layout, Texture};
use helio_core::shader::{DeferredCompute, ShaderSnippet};

use crate::atmosphere::{SKY_LAYERS_SNIPPET, SKY_SNIPPET};
use crate::clouds::{
    bind_group, buffer, cloud_image, compute_pipeline_with, noise_sampler, sampled, sampler_entry,
    storage_texture, CLOUDS_SNIPPET,
};
use crate::steps::Steps;

/// Marker opting a shader into [`CLOUD_LIGHT_GRID_SNIPPET`].
pub const CLOUD_LIGHT_GRID_MARKER: &str = "//!use cloud_grid";
/// The grid's layout and its lookups (`shaders/cloud_grid.wgsl`).
pub const CLOUD_LIGHT_GRID_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(CLOUD_LIGHT_GRID_MARKER, "shaders/cloud_grid.wgsl");

/// Graph keys of the grid's volume and of where it lies (`CloudLightGrid`).
pub const ATMOSPHERE_CLOUD_LIGHT: Contract<Texture> = cloud_image(
    "atmosphere_cloud_light",
    LIGHT_FORMAT,
    wgpu::TextureViewDimension::D3,
);
/// The weather over each square's cells.
pub const ATMOSPHERE_CLOUD_LIGHT_WEATHER: Contract<Texture> = cloud_image(
    "atmosphere_cloud_light_weather",
    LIGHT_FORMAT,
    wgpu::TextureViewDimension::D2Array,
);
pub const ATMOSPHERE_CLOUD_LIGHT_GRID: Contract<Buffer> = Contract::buffer(
    "atmosphere_cloud_light_grid",
    Layout {
        id: "helio.sky_cloud_light_grid",
        stride: CLOUD_LIGHT_GRID_BYTES,
    },
);

/// Bytes of `CloudLightGrid`.
pub const CLOUD_LIGHT_GRID_BYTES: u64 = 16 * (3 + RINGS as u64 + 2 + 1);
/// `CLOUD_GRID_RINGS`.
const RINGS: u32 = 4;
/// `CLOUD_GRID_SIDE`, and the levels of the squares.
const SIZE: wgpu::Extent3d = wgpu::Extent3d {
    width: 128,
    height: 128,
    depth_or_array_layers: RINGS * 32,
};
/// `CLOUD_GRID_MIPS` and the finest.
const MIPS: u32 = 4;
const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DENSITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// What the grid is made from.
pub(crate) struct Clouds<'a> {
    pub frame: &'a wgpu::Buffer,
    pub layers: &'a wgpu::Buffer,
    pub changes: &'a wgpu::Buffer,
    pub plan: &'a wgpu::Buffer,
    pub planet_weather: &'a wgpu::TextureView,
    pub weather: &'a wgpu::TextureView,
    pub shape: &'a wgpu::TextureView,
    pub detail: &'a wgpu::TextureView,
}

/// A volume's mips, written, from `binding` on.
fn written(
    binding: u32,
    format: wgpu::TextureFormat,
    mips: &[wgpu::TextureView],
) -> Vec<(wgpu::BindGroupLayoutEntry, wgpu::BindingResource<'_>)> {
    (binding..)
        .zip(mips)
        .map(|(binding, mip)| {
            (
                storage_texture(binding, format, wgpu::TextureViewDimension::D3),
                wgpu::BindingResource::TextureView(mip),
            )
        })
        .collect()
}

pub(crate) struct LightGrid {
    /// The volume with its mips, the weather under it, and where it lies.
    pub light: wgpu::TextureView,
    pub weather: wgpu::TextureView,
    pub grid: wgpu::Buffer,
    /// The workgroups of a step over the frame's blocks.
    args: wgpu::Buffer,
    resolve: (DeferredCompute, wgpu::BindGroup),
    /// The weather, the density and the light.
    steps: [(DeferredCompute, wgpu::BindGroup); 3],
}

impl LightGrid {
    /// `always`: whether the clouds of a sky with one deck are lit by it too. Those
    /// of a sky with more always are.
    pub fn new(device: &wgpu::Device, clouds: &Clouds<'_>, always: bool) -> Self {
        let volume = |label: &str, format| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: SIZE,
                mip_level_count: MIPS,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let mips: Vec<_> = (0..MIPS)
                .map(|mip| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            (texture.create_view(&Default::default()), mips)
        };
        let (density, density_mips) = volume("Cloud light grid density", DENSITY_FORMAT);
        let (light, light_mips) = volume("Cloud light grid", LIGHT_FORMAT);
        let weather = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Cloud light grid weather"),
                size: wgpu::Extent3d {
                    depth_or_array_layers: RINGS * (1 + crate::MORE_DECKS as u32),
                    ..SIZE
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: LIGHT_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let storage = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        let grid = storage(
            "Cloud light grid",
            CLOUD_LIGHT_GRID_BYTES,
            wgpu::BufferUsages::COPY_SRC,
        );
        let args = storage("Cloud light grid blocks", 16, wgpu::BufferUsages::INDIRECT);
        let module = helio_core::shader::module_with(
            device,
            "Cloud light grid",
            helio_core::include_wgsl!("shaders/cloud_grid_build.wgsl"),
            &[
                SKY_SNIPPET,
                SKY_LAYERS_SNIPPET,
                CLOUDS_SNIPPET,
                CLOUD_LIGHT_GRID_SNIPPET,
            ],
        );
        let sampler = noise_sampler(device);
        let d3 = wgpu::TextureViewDimension::D3;
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let writable = wgpu::BufferBindingType::Storage { read_only: false };
        // A kernel over some of the module's bindings.
        let kernel =
            |entry: &str,
             constants: &[(&str, f64)],
             more: &[(wgpu::BindGroupLayoutEntry, wgpu::BindingResource<'_>)]| {
                let view = wgpu::BindingResource::TextureView;
                let held = [
                    (buffer(0, read_only), clouds.frame.as_entire_binding()),
                    (buffer(1, read_only), clouds.layers.as_entire_binding()),
                    (buffer(2, read_only), clouds.changes.as_entire_binding()),
                    (
                        sampled(3, wgpu::TextureViewDimension::CubeArray),
                        view(clouds.planet_weather),
                    ),
                    (sampled(4, d3), view(clouds.weather)),
                    (sampled(5, d3), view(clouds.shape)),
                    (sampled(6, d3), view(clouds.detail)),
                    (sampler_entry(7), wgpu::BindingResource::Sampler(&sampler)),
                    (buffer(8, writable), grid.as_entire_binding()),
                ];
                let all: Vec<_> = held.iter().chain(more).collect();
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(entry),
                    entries: &all.iter().map(|(entry, _)| *entry).collect::<Vec<_>>(),
                });
                let resources: Vec<_> = all
                    .iter()
                    .map(|(entry, resource)| (entry.binding, resource.clone()))
                    .collect();
                (
                    compute_pipeline_with(device, &module, &layout, entry, constants),
                    bind_group(device, entry, &layout, &resources),
                )
            };
        let view = wgpu::BindingResource::TextureView;
        let resolve = kernel(
            "cloud_grid_resolve",
            &[("CLOUD_FITTED_LIGHT", f64::from(u8::from(always)))],
            &[
                (buffer(9, writable), args.as_entire_binding()),
                (buffer(10, read_only), clouds.plan.as_entire_binding()),
            ],
        );
        let squares = storage_texture(11, LIGHT_FORMAT, wgpu::TextureViewDimension::D2Array);
        let mut made = written(17, LIGHT_FORMAT, &light_mips);
        made.push((sampled(12, d3), view(&density)));
        let steps = [
            kernel("cloud_grid_columns", &[], &[(squares, view(&weather))]),
            kernel(
                "cloud_grid_density",
                &[],
                &written(13, DENSITY_FORMAT, &density_mips),
            ),
            kernel("cloud_grid_light", &[], &made),
        ];
        Self {
            light,
            weather,
            grid,
            args,
            resolve,
            steps,
        }
    }

    /// Makes the frame's blocks, once its clouds and lights are known.
    pub fn record(&self, steps: &mut Steps<'_, '_>) {
        steps.step("Clouds: light grid", |pass| {
            let (pipeline, group) = &self.resolve;
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, Some(group), &[]);
            pass.dispatch_workgroups(1, 1, 1);
            for (pipeline, group) in &self.steps {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, Some(group), &[]);
                pass.dispatch_workgroups_indirect(&self.args, 0);
            }
        });
    }
}
