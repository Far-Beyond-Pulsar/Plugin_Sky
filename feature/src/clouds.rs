//! Volumetric clouds, part of the atmosphere: a layer of clouds in a band of
//! altitudes over the planet's surface (or flat ground) and a sheet of
//! cirrus above it, described by the
//! [`AtmosphereRow`](crate::AtmosphereRow) row's cloud fields
//! ([`CloudLayer`](crate::atmosphere::CloudLayer), its weather
//! [`PlanetWeather`](crate::atmosphere::PlanetWeather)). Their density is
//! noise (`shaders/clouds_common.wgsl`, after Schneider's Nubis): the
//! weather decides where clouds gather, billows shape them, wisps erode
//! their edges, and the wind carries them. The weather has the planet's
//! scales and the clouds' own: a map of the planet's circulation and
//! synoptic systems (`shaders/cloud_planet_weather.wgsl`: bands by
//! latitude, cyclones, fronts, highs, regimes from stratocumulus decks to
//! cumulus fields, and cirrus; and the pattern of all sizes from there to the
//! mesoscale, as strong as real clouds' is), then mesoscale cells, then the groups the
//! cumulus gather in, so the cover reads as weather from orbit and nothing
//! repeats; every scale's noise keeps the spread its mips hide, so the
//! share of sky it covers holds at any distance. They are lit by the sun
//! through the air (the atmosphere's transmittance), with multiple
//! scattering by networks fitted to path traced clouds
//! (`shaders/cloud_light.wgsl`), which see the cloud by a grid of the light in
//! it (the `light_grid` module), and by the sky's light from the atmosphere's
//! sky table.
//!
//! [`AtmospherePass`](crate::AtmospherePass) builds the noise once, the
//! planet's weather when the rows change (refreshing a sixteenth of it each
//! frame while it evolves) and, each frame, the clouds' shadow:
//! orthographic maps along the sun around the camera, a near cascade
//! marching the billows and a far one out to the horizon taking the
//! weather's cover: a Beer shadow map whose depths count from the clouds'
//! outer sphere, so a view from space keeps them, the high part of the frame's
//! sun transmittance ([`sun_transmittance`]). Passes lighting anything under the clouds opt
//! into the frame's snippet (`//!use sun_transmittance`) and multiply the
//! sun by `sun_transmittance_at(p)`, as the volumetric fog's shafts and the
//! GI probes' hits do, knowing nothing of the sky.
//!
//! With the sky's `clouds_in_sky_light` it also measures what the clouds add
//! to the sky's light round the eye (`sky_capture_trace`) and writes it to
//! `SkyFrame.cover_sky`, which the sky table and radiance lookups add. Once a
//! frame, whatever views it has: they share that sky.
//!
//! [`CloudTracePass`] runs once the depth is complete. It writes the sun's
//! visibility at each pixel ([`SUN_VISIBILITY`]: the terrain's
//! `directional_visibility` times the clouds' shadow), which deferred
//! lighting multiplies into the sun, and marches the clouds seen from the
//! camera at half the lighting target's resolution, a quarter of its pixels
//! each frame, reconstructing the rest from reprojected history
//! ([`ATMOSPHERE_CLOUDS`], [`ATMOSPHERE_CLOUD_DEPTH`]). The atmosphere
//! composite puts them behind geometry, with the air in front of them.

use crate::light_grid::{
    Clouds, LightGrid, ATMOSPHERE_CLOUD_LIGHT, ATMOSPHERE_CLOUD_LIGHT_GRID,
    ATMOSPHERE_CLOUD_LIGHT_WEATHER, CLOUD_LIGHT_GRID_SNIPPET,
};
use crate::CloudQuality;
use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{
    Access, Buffer, Contract, Extent, Io, Opt, Port, PortDecl, Ports, Texture, TextureType, Value,
};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::media;
use helio_frame_api::sampling;

use crate::atmosphere::{
    plan_args_offset, ATMOSPHERE_ACTIVE, ATMOSPHERE_MULTI_SCATTERING, ATMOSPHERE_TRANSMITTANCE,
    SKY_AERIAL, SKY_AERIAL_TRANSMITTANCE, SKY_FRAME, SKY_FRAME_COVER_OFFSET, SKY_LAYERS,
    SKY_LAYERS_SNIPPET, SKY_PLAN_WEATHER, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_SNIPPET,
};
use crate::steps::Steps;

use helio_frame_api::lighting::sun_transmittance::HIGH_SIDE;
pub use helio_frame_api::lighting::{
    DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS, SUN_VISIBILITY,
};

/// Marker opting a shader into [`CLOUDS_SNIPPET`].
pub const CLOUDS_MARKER: &str = "//!use atmosphere_clouds";
/// The clouds' density and phase (`shaders/clouds_common.wgsl`).
pub const CLOUDS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(CLOUDS_MARKER, "shaders/clouds_common.wgsl");

/// How light reaches the clouds and scatters in them
/// (`shaders/cloud_light.wgsl`), and the networks it asks: the light of a sun,
/// of the sky and of the ground scattered more than once, fitted to path
/// traced clouds (`tests/cloud_light_gpu.rs` makes their files), and the grid
/// they see the cloud by. A shader takes all of them.
pub const CLOUD_LIGHT_SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    CLOUD_LIGHT_GRID_SNIPPET,
    helio_core::wgsl_snippet!("//!use cloud_light", "shaders/cloud_light.wgsl"),
    helio_core::wgsl_snippet!("//!use cloud_sun_network", "shaders/cloud_sun_network.wgsl"),
    helio_core::wgsl_snippet!("//!use cloud_sky_network", "shaders/cloud_sky_network.wgsl"),
    helio_core::wgsl_snippet!(
        "//!use cloud_ground_network",
        "shaders/cloud_ground_network.wgsl"
    ),
];

/// Graph keys of the clouds seen from the camera (half resolution): colour
/// (`Rgba16Float`: radiance, opacity: one minus the transmittance) and depth
/// (`Rg32Float`, unfilterable: the clouds' front and the footprint's
/// geometry, km).
pub const ATMOSPHERE_CLOUDS: Contract<Texture> = cloud_image(
    "atmosphere_clouds",
    CLOUD_FORMAT,
    wgpu::TextureViewDimension::D2,
);
pub const ATMOSPHERE_CLOUD_DEPTH: Contract<Texture> = cloud_image(
    "atmosphere_cloud_depth",
    CLOUD_DEPTH_FORMAT,
    wgpu::TextureViewDimension::D2,
);
/// Graph keys of the clouds' noise volumes and of the planet's weather (two
/// cube maps, `shaders/cloud_planet_weather.wgsl`).
pub const ATMOSPHERE_CLOUD_PLANET_WEATHER: Contract<Texture> = cloud_image(
    "atmosphere_cloud_planet_weather",
    PLANET_WEATHER_FORMAT,
    wgpu::TextureViewDimension::CubeArray,
);
pub const ATMOSPHERE_CLOUD_WEATHER: Contract<Texture> = cloud_image(
    "atmosphere_cloud_weather",
    NOISE_FORMAT,
    wgpu::TextureViewDimension::D3,
);
pub const ATMOSPHERE_CLOUD_SHAPE: Contract<Texture> = cloud_image(
    "atmosphere_cloud_shape",
    NOISE_FORMAT,
    wgpu::TextureViewDimension::D3,
);
pub const ATMOSPHERE_CLOUD_DETAIL: Contract<Texture> = cloud_image(
    "atmosphere_cloud_detail",
    NOISE_FORMAT,
    wgpu::TextureViewDimension::D3,
);

/// Graph key of what the game changed of the frame's clouds (`CloudChanges`
/// in `shaders/sky_layers.wgsl`).
pub const ATMOSPHERE_CLOUD_CHANGES: Contract<Buffer> = Contract::buffer(
    "atmosphere_cloud_changes",
    helio_core::graph::ports::Layout {
        id: "helio.sky_cloud_changes",
        stride: CLOUD_CHANGES_BYTES,
    },
);
/// Bytes of `CloudChanges`: the sphere round them and their count, then each.
const CLOUD_CHANGES_BYTES: u64 = 32 + 32 * crate::changes::MOST as u64;

/// A texture the clouds size themselves.
pub(crate) const fn cloud_image(
    name: &'static str,
    format: wgpu::TextureFormat,
    dim: wgpu::TextureViewDimension,
) -> Contract<Texture> {
    let mut ty = TextureType::internal(format).extent(Extent::Owned(name));
    ty.dim = dim;
    Contract::texture(name, ty)
}

/// What [`CloudVolumes`] publishes: the clouds' weather, noise and shadow.
pub struct CloudVolumePorts {
    _shadow_map: Port<Texture>,
    _shadow_frame: Port<Buffer>,
    planet_weather: Port<Texture>,
    weather: Port<Texture>,
    shape: Port<Texture>,
    detail: Port<Texture>,
    changes: Port<Buffer>,
    light: Port<Texture>,
    light_grid: Port<Buffer>,
    light_weather: Port<Texture>,
}

impl Ports for CloudVolumePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            _shadow_map: io.modify(
                "sun_transmittance_map",
                sun_transmittance::MAP,
                Access::StorageWrite,
            ),
            _shadow_frame: io.modify(
                "sun_transmittance_frame",
                sun_transmittance::FRAME,
                Access::StorageReadWrite,
            ),
            planet_weather: io.publish(
                "atmosphere_cloud_planet_weather",
                ATMOSPHERE_CLOUD_PLANET_WEATHER,
            ),
            weather: io.publish("atmosphere_cloud_weather", ATMOSPHERE_CLOUD_WEATHER),
            shape: io.publish("atmosphere_cloud_shape", ATMOSPHERE_CLOUD_SHAPE),
            detail: io.publish("atmosphere_cloud_detail", ATMOSPHERE_CLOUD_DETAIL),
            changes: io.publish("atmosphere_cloud_changes", ATMOSPHERE_CLOUD_CHANGES),
            light: io.publish(ATMOSPHERE_CLOUD_LIGHT.name, ATMOSPHERE_CLOUD_LIGHT),
            light_grid: io.publish(
                ATMOSPHERE_CLOUD_LIGHT_GRID.name,
                ATMOSPHERE_CLOUD_LIGHT_GRID,
            ),
            light_weather: io.publish(
                ATMOSPHERE_CLOUD_LIGHT_WEATHER.name,
                ATMOSPHERE_CLOUD_LIGHT_WEATHER,
            ),
        }
    }
}

/// The cloud trace's ports.
pub struct CloudTracePorts {
    depth: Port<Texture>,
    frame: Port<Buffer>,
    layers: Port<Buffer>,
    table: Port<Buffer>,
    transmittance: Port<Texture>,
    multi_scattering: Port<Texture>,
    aerial: Port<Texture>,
    aerial_transmittance: Port<Texture>,
    planet_weather: Port<Texture>,
    weather: Port<Texture>,
    shape: Port<Texture>,
    detail: Port<Texture>,
    changes: Port<Buffer>,
    light: Port<Texture>,
    light_grid: Port<Buffer>,
    light_weather: Port<Texture>,
    shadow_map: Port<Texture>,
    shadow_frame: Port<Buffer>,
    blue_noise: Port<Texture>,
    terrain: Opt<Texture>,
    terrain_lights: Opt<Buffer>,
    active: Opt<Value<bool>>,
    clouds: Port<Texture>,
    cloud_depth: Port<Texture>,
    sun_visibility: Port<Texture>,
    layer: Port<Value<media::MediaLayer>>,
}

impl Ports for CloudTracePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            depth: io.read("depth", helio_frame_api::gbuffer::DEPTH),
            frame: io.read("sky_frame", SKY_FRAME),
            layers: io.read("sky_layers", SKY_LAYERS),
            table: io.read("sky_table", SKY_TABLE),
            transmittance: io.read("atmosphere_transmittance", ATMOSPHERE_TRANSMITTANCE),
            multi_scattering: io.read("atmosphere_multi_scattering", ATMOSPHERE_MULTI_SCATTERING),
            aerial: io.read("sky_aerial", SKY_AERIAL),
            aerial_transmittance: io.read("sky_aerial_transmittance", SKY_AERIAL_TRANSMITTANCE),
            planet_weather: io.read(
                "atmosphere_cloud_planet_weather",
                ATMOSPHERE_CLOUD_PLANET_WEATHER,
            ),
            weather: io.read("atmosphere_cloud_weather", ATMOSPHERE_CLOUD_WEATHER),
            shape: io.read("atmosphere_cloud_shape", ATMOSPHERE_CLOUD_SHAPE),
            detail: io.read("atmosphere_cloud_detail", ATMOSPHERE_CLOUD_DETAIL),
            changes: io.read("atmosphere_cloud_changes", ATMOSPHERE_CLOUD_CHANGES),
            light: io.read(ATMOSPHERE_CLOUD_LIGHT.name, ATMOSPHERE_CLOUD_LIGHT),
            light_grid: io.read(
                ATMOSPHERE_CLOUD_LIGHT_GRID.name,
                ATMOSPHERE_CLOUD_LIGHT_GRID,
            ),
            light_weather: io.read(
                ATMOSPHERE_CLOUD_LIGHT_WEATHER.name,
                ATMOSPHERE_CLOUD_LIGHT_WEATHER,
            ),
            shadow_map: io.read("sun_transmittance_map", sun_transmittance::MAP),
            shadow_frame: io.read("sun_transmittance_frame", sun_transmittance::FRAME),
            blue_noise: io.read("frame_sampling_scalar", sampling::SCALAR),
            terrain: io.maybe("directional_visibility", DIRECTIONAL_VISIBILITY),
            terrain_lights: io.maybe(
                "directional_visibility_lights",
                DIRECTIONAL_VISIBILITY_LIGHTS,
            ),
            active: io.maybe("atmosphere_active", ATMOSPHERE_ACTIVE),
            clouds: io.publish("atmosphere_clouds", ATMOSPHERE_CLOUDS),
            cloud_depth: io.publish("atmosphere_cloud_depth", ATMOSPHERE_CLOUD_DEPTH),
            sun_visibility: io.publish("sun_visibility", SUN_VISIBILITY),
            layer: io.entry("media_layer", media::LAYER),
        }
    }
}

const WEATHER_SIDE: u32 = 64;
/// Texels along each side of each face of the planet's weather: about 20 km
/// on Earth, finer than its finest scale.
pub(crate) const PLANET_WEATHER_SIDE: u32 = 512;
const PLANET_WEATHER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// While the weather evolves, each frame refreshes every this-many-th row
/// of the planet's weather.
const PLANET_WEATHER_STRIDE: u32 = 16;
const SHAPE_SIDE: u32 = 128;
/// `CLOUD_DETAIL_TILE` detail scales (`sky_layers.wgsl`) of
/// `CLOUD_DETAIL_TEXELS` texels (`clouds_common.wgsl`).
const DETAIL_SIDE: u32 = 128;
const NOISE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const CLOUD_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The clouds' depths (km) at full precision: a half float's step is a
/// quarter kilometre at 400 km, more than the gap between a cloud and the
/// ground under it seen from orbit.
const CLOUD_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

/// `SKY_CAPTURE_DIRECTIONS` in `cloud_trace.wgsl`, and the capture buffer's
/// bytes: a `vec4` a direction, then nine harmonics.
const SKY_CAPTURE_DIRECTIONS: u64 = 256;
const SKY_CAPTURE_BYTES: u64 = (SKY_CAPTURE_DIRECTIONS + 9) * 16;

pub(crate) fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

pub(crate) fn sampled(
    binding: u32,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dimension,
            multisampled: false,
        },
    )
}

fn unfilterable(binding: u32) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
    )
}

pub(crate) fn storage_texture(
    binding: u32,
    format: wgpu::TextureFormat,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: dimension,
        },
    )
}

pub(crate) fn buffer(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    )
}

pub(crate) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
    )
}

pub(crate) fn compute_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    entry_point: &str,
) -> helio_core::shader::DeferredCompute {
    compute_pipeline_with(device, module, layout, entry_point, &[])
}

/// [`compute_pipeline`] with the module's overrides set to `constants`.
pub(crate) fn compute_pipeline_with(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    entry_point: &str,
    constants: &[(&str, f64)],
) -> helio_core::shader::DeferredCompute {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry_point),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    helio_core::shader::create_compute_pipeline_deferred(
        &device,
        wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&pipeline_layout),
            module,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        },
    )
}

pub(crate) fn bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    resources: &[(u32, wgpu::BindingResource)],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &resources
            .iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: resource.clone(),
            })
            .collect::<Vec<_>>(),
    })
}

/// The sampler the noise is read with: linear, repeating, mipmapped.
pub(crate) fn noise_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Cloud noise"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

/// `WeatherBake` (`cloud_planet_weather.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WeatherBake {
    phase: u32,
    stride: u32,
    renews: u32,
    _pad: u32,
}

/// A dispatch of one kernel.
struct Dispatch {
    /// The GPU scope the dispatch reports under while the profiler records.
    scope: &'static str,
    pipeline: helio_core::shader::DeferredCompute,
    group: wgpu::BindGroup,
    groups: [u32; 3],
}

/// What the planet weather's bake reads and writes. The game's weather may come
/// and go, and its buffers with it.
struct Bake {
    layout: wgpu::BindGroupLayout,
    /// The frame's sky, the slice, the sky's layers and its plan.
    sky: [wgpu::Buffer; 4],
    faces: wgpu::TextureView,
    /// Stands in for the game's weather: no cells, of no sky.
    none: wgpu::Buffer,
    /// The cells and where each sky's are, as bound.
    told: [wgpu::Buffer; 2],
    /// Which writing of them the map is made from, and the frames that made it
    /// so far.
    written: Option<[u64; 2]>,
    frames: u32,
}

impl Bake {
    fn group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        let [frame, params, layers, plan] = &self.sky;
        let [cells, handles] = &self.told;
        bind_group(
            device,
            "Cloud planet weather",
            &self.layout,
            &[
                (0, frame.as_entire_binding()),
                (1, params.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(&self.faces)),
                (3, layers.as_entire_binding()),
                (4, plan.as_entire_binding()),
                (5, cells.as_entire_binding()),
                (6, handles.as_entire_binding()),
            ],
        )
    }
}

/// The clouds' noise and shadow, owned by the atmosphere pass.
pub(crate) struct CloudVolumes {
    weather: wgpu::TextureView,
    shape: wgpu::TextureView,
    detail: wgpu::TextureView,
    /// The noise's kernels, recorded once.
    build: Vec<Dispatch>,
    built: bool,
    planet_weather: wgpu::TextureView,
    bake: Dispatch,
    bake_with: Bake,
    bake_params: wgpu::Buffer,
    /// The atmosphere pass's plan (`SkyPlan`): the bake's indirect arguments
    /// and whether this frame rebuilds the map whole.
    plan: wgpu::Buffer,
    frames: u32,
    changes: Changes,
    shadow: [Dispatch; 2],
    /// The grid, made where networks light the clouds.
    light_grid: LightGrid,
    sky_light: SkyLight,
}

/// What the game says of the clouds (`shaders/cloud_changes.wgsl`), read into
/// what their density reads.
struct Changes {
    pipeline: helio_core::shader::DeferredCompute,
    layout: wgpu::BindGroupLayout,
    /// The frame's sky, its layers and its plan.
    sky: [wgpu::Buffer; 3],
    list: wgpu::Buffer,
    rows: helio_core::SceneBufferLiveness,
    /// The group and the rows it reads. None while the game says nothing.
    group: Option<(wgpu::Buffer, wgpu::BindGroup)>,
}

impl Changes {
    fn new(device: &wgpu::Device, sky: [&wgpu::Buffer; 3]) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Cloud changes",
            helio_core::include_wgsl!("shaders/cloud_changes.wgsl"),
            &[SKY_SNIPPET, SKY_LAYERS_SNIPPET],
        );
        let storage =
            |binding, read_only| buffer(binding, wgpu::BufferBindingType::Storage { read_only });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud changes"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, true),
            ],
        });
        Self {
            pipeline: compute_pipeline(device, &module, &layout, "cloud_changes_resolve"),
            layout,
            sky: sky.map(Clone::clone),
            list: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Cloud changes"),
                size: CLOUD_CHANGES_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            rows: Default::default(),
            group: None,
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext, rows: Option<&helio_core::BufferHandle>) {
        self.rows.update(ctx.device, ctx.queue, rows);
        let Some(rows) = rows.filter(|rows| self.rows.maybe_live(rows)) else {
            // The game that said something is over: its changes go with it.
            if self.group.take().is_some() {
                ctx.write_buffer(&self.list, 16, &[0; 4]);
            }
            return;
        };
        if self
            .group
            .as_ref()
            .is_some_and(|(held, _)| *held == rows.buffer)
        {
            return;
        }
        let [frame, layers, plan] = &self.sky;
        let group = bind_group(
            ctx.device,
            "Cloud changes",
            &self.layout,
            &[
                (0, rows.buffer.as_entire_binding()),
                (1, plan.as_entire_binding()),
                (2, layers.as_entire_binding()),
                (3, self.list.as_entire_binding()),
                (4, frame.as_entire_binding()),
            ],
        );
        self.group = Some((rows.buffer.clone(), group));
    }

    fn record(&self, steps: &mut Steps<'_, '_>) {
        let Some((_, group)) = &self.group else {
            return;
        };
        steps.step("Clouds: changes", |pass| {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, Some(group), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        });
    }
}

/// The measure of what the clouds round the eye add to the sky's light
/// (`sky_capture_trace`).
struct SkyLight {
    trace: Dispatch,
    params: wgpu::Buffer,
    /// The directions' values, then their harmonics.
    measured: wgpu::Buffer,
    on: bool,
}

/// The atmosphere's tables that light the clouds.
pub(crate) struct LightTables<'a> {
    pub sky: &'a wgpu::Buffer,
    pub transmittance: &'a wgpu::TextureView,
    pub multi_scattering: &'a wgpu::TextureView,
    pub aerial: &'a wgpu::TextureView,
    pub aerial_transmittance: &'a wgpu::TextureView,
}

/// The clouds' march, with its passes (`shaders/cloud_trace.wgsl`).
fn trace_module(device: &wgpu::Device) -> wgpu::ShaderModule {
    let [grid, light, sun_network, sky_network, ground_network] = CLOUD_LIGHT_SNIPPETS;
    helio_core::shader::module_with(
        device,
        "Cloud trace",
        helio_core::include_wgsl!("shaders/cloud_trace.wgsl"),
        &[
            SKY_SNIPPET,
            SKY_LAYERS_SNIPPET,
            CLOUDS_SNIPPET,
            grid,
            light,
            sun_network,
            sky_network,
            ground_network,
            SKY_TABLE_SNIPPET,
            sun_transmittance::SNIPPET,
            sampling::HASH_SNIPPET,
            sampling::SNIPPET,
        ],
    )
}

/// The sampler of the atmosphere's tables.
fn lut_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Cloud trace LUT"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

fn trace_params(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Cloud trace params"),
        size: std::mem::size_of::<TraceParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl CloudVolumes {
    /// The clouds' volumes and their weather, shadow and light kernels over
    /// the frame's sky (`frame`) and the sky's own layers (`layers`), the
    /// shadow into the high part of `sun`, the light by `tables`.
    pub(crate) fn new(
        device: &wgpu::Device,
        frame: &wgpu::Buffer,
        layers: &wgpu::Buffer,
        plan: &wgpu::Buffer,
        sun: &sun_transmittance::Maps,
        tables: LightTables<'_>,
        quality: CloudQuality,
    ) -> Self {
        let noise = helio_core::shader::module_with(
            device,
            "Cloud noise",
            helio_core::include_wgsl!("shaders/cloud_noise.wgsl"),
            &[helio_frame_api::sampling::HASH_SNIPPET],
        );
        let d3 = wgpu::TextureViewDimension::D3;
        let generate_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud noise"),
            entries: &[storage_texture(0, NOISE_FORMAT, d3)],
        });
        let downsample_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud noise mips"),
            entries: &[storage_texture(0, NOISE_FORMAT, d3), sampled(1, d3)],
        });
        let downsample = compute_pipeline(device, &noise, &downsample_layout, "downsample");
        let downsample_spread =
            compute_pipeline(device, &noise, &downsample_layout, "downsample_spread");
        let mut build = Vec::new();
        let mut volume =
            |label: &str,
             side: u32,
             mips: u32,
             kernel: &str,
             downsample: &helio_core::shader::DeferredCompute| {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: side,
                    },
                    mip_level_count: mips,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: NOISE_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let level = |mip: u32| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                };
                let top = level(0);
                build.push(Dispatch {
                    scope: "Clouds: noise volumes",
                    pipeline: compute_pipeline(device, &noise, &generate_layout, kernel),
                    group: bind_group(
                        device,
                        label,
                        &generate_layout,
                        &[(0, wgpu::BindingResource::TextureView(&top))],
                    ),
                    groups: [side.div_ceil(4); 3],
                });
                for mip in 1..mips {
                    let (out, input) = (level(mip), level(mip - 1));
                    build.push(Dispatch {
                        scope: "Clouds: noise volumes",
                        pipeline: downsample.clone(),
                        group: bind_group(
                            device,
                            label,
                            &downsample_layout,
                            &[
                                (0, wgpu::BindingResource::TextureView(&out)),
                                (1, wgpu::BindingResource::TextureView(&input)),
                            ],
                        ),
                        groups: [(side >> mip).max(1).div_ceil(4); 3],
                    });
                }
                texture.create_view(&Default::default())
            };
        let weather = volume(
            "Cloud weather",
            WEATHER_SIDE,
            WEATHER_SIDE.ilog2() + 1,
            "weather_kernel",
            &downsample_spread,
        );
        let shape = volume(
            "Cloud shape",
            SHAPE_SIDE,
            SHAPE_SIDE.ilog2() + 1,
            "shape_kernel",
            &downsample_spread,
        );
        let detail = volume(
            "Cloud detail",
            DETAIL_SIDE,
            DETAIL_SIDE.ilog2() + 1,
            "detail_kernel",
            &downsample,
        );

        let planet_weather = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Cloud planet weather"),
            size: wgpu::Extent3d {
                width: PLANET_WEATHER_SIDE,
                height: PLANET_WEATHER_SIDE,
                depth_or_array_layers: 2 * 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PLANET_WEATHER_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let planet_faces = planet_weather.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let planet_weather = planet_weather.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::CubeArray),
            ..Default::default()
        });
        let bake_module = helio_core::shader::module_with(
            device,
            "Cloud planet weather",
            helio_core::include_wgsl!("shaders/cloud_planet_weather.wgsl"),
            &[
                SKY_SNIPPET,
                SKY_LAYERS_SNIPPET,
                helio_frame_api::sampling::HASH_SNIPPET,
            ],
        );
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud planet weather"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(1, wgpu::BufferBindingType::Uniform),
                storage_texture(
                    2,
                    PLANET_WEATHER_FORMAT,
                    wgpu::TextureViewDimension::D2Array,
                ),
                buffer(3, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(4, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(5, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(6, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let bake_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cloud planet weather bake"),
            size: std::mem::size_of::<WeatherBake>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let none = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cloud planet weather of no game"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bake_with = Bake {
            layout: bake_layout,
            sky: [frame, &bake_params, layers, plan].map(Clone::clone),
            faces: planet_faces,
            told: [none.clone(), none.clone()],
            written: None,
            frames: PLANET_WEATHER_STRIDE,
            none,
        };
        let bake = Dispatch {
            scope: "Clouds: planet weather",
            pipeline: compute_pipeline(device, &bake_module, &bake_with.layout, "planet_weather"),
            group: bake_with.group(device),
            groups: [
                PLANET_WEATHER_SIDE.div_ceil(8),
                PLANET_WEATHER_SIDE.div_ceil(8),
                6,
            ],
        };

        let changes = Changes::new(device, [frame, layers, plan]);
        let shadow_module = helio_core::shader::module_with(
            device,
            "Cloud shadow map",
            helio_core::include_wgsl!("shaders/cloud_shadow_map.wgsl"),
            &[
                SKY_SNIPPET,
                SKY_LAYERS_SNIPPET,
                CLOUDS_SNIPPET,
                sun_transmittance::SNIPPET,
                sun_transmittance::WRITER_SNIPPET,
            ],
        );
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud shadow map"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Storage { read_only: true }),
                sampled(1, d3),
                sampled(2, d3),
                sampled(3, d3),
                sampler_entry(4),
                storage_texture(5, sun_transmittance::FORMAT, wgpu::TextureViewDimension::D2),
                buffer(6, wgpu::BufferBindingType::Storage { read_only: false }),
                sampled(8, wgpu::TextureViewDimension::CubeArray),
                buffer(9, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(10, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let sampler = noise_sampler(device);
        let view = wgpu::BindingResource::TextureView;
        let shadow_group = bind_group(
            device,
            "Cloud shadow map",
            &shadow_layout,
            &[
                (0, frame.as_entire_binding()),
                (1, view(&weather)),
                (2, view(&shape)),
                (3, view(&detail)),
                (4, wgpu::BindingResource::Sampler(&sampler)),
                (5, view(&sun.map)),
                (6, sun.frame.as_entire_binding()),
                (8, view(&planet_weather)),
                (9, layers.as_entire_binding()),
                (10, changes.list.as_entire_binding()),
            ],
        );
        let shadow = [
            Dispatch {
                scope: "Clouds: shadow resolve",
                pipeline: compute_pipeline_with(
                    device,
                    &shadow_module,
                    &shadow_layout,
                    "cloud_shadow_resolve",
                    &quality.shadow_constants(),
                ),
                group: shadow_group.clone(),
                groups: [1, 1, 1],
            },
            Dispatch {
                scope: "Clouds: shadow map",
                pipeline: compute_pipeline_with(
                    device,
                    &shadow_module,
                    &shadow_layout,
                    "cloud_shadow_kernel",
                    &quality.shadow_constants(),
                ),
                group: shadow_group,
                groups: [(2 * HIGH_SIDE).div_ceil(8), HIGH_SIDE.div_ceil(8), 1],
            },
        ];
        let light_grid = LightGrid::new(
            device,
            &Clouds {
                frame,
                layers,
                changes: &changes.list,
                plan,
                planet_weather: &planet_weather,
                weather: &weather,
                shape: &shape,
                detail: &detail,
            },
        );
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Clouds in the sky's light"),
            entries: &[
                buffer(1, read_only),
                buffer(2, read_only),
                sampled(3, wgpu::TextureViewDimension::D2),
                sampled(4, wgpu::TextureViewDimension::D2),
                sampled(5, d3),
                sampled(35, d3),
                sampled(7, d3),
                sampled(8, d3),
                sampled(9, d3),
                sampler_entry(10),
                sampler_entry(11),
                buffer(12, wgpu::BufferBindingType::Uniform),
                buffer(21, wgpu::BufferBindingType::Uniform),
                sampled(22, wgpu::TextureViewDimension::D2),
                sampled(25, wgpu::TextureViewDimension::CubeArray),
                buffer(26, read_only),
                buffer(30, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer(31, read_only),
                sampled(32, d3),
                buffer(33, read_only),
                sampled(34, wgpu::TextureViewDimension::D2Array),
            ],
        });
        let params = trace_params(device);
        let measured = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Clouds in the sky's light"),
            size: SKY_CAPTURE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sky_light = SkyLight {
            trace: Dispatch {
                scope: "Clouds: sky light",
                pipeline: compute_pipeline_with(
                    device,
                    &trace_module(device),
                    &light_layout,
                    "sky_capture_trace",
                    &quality.trace_constants(),
                ),
                group: bind_group(
                    device,
                    "Clouds in the sky's light",
                    &light_layout,
                    &[
                        (1, frame.as_entire_binding()),
                        (2, tables.sky.as_entire_binding()),
                        (3, view(tables.transmittance)),
                        (4, view(tables.multi_scattering)),
                        (5, view(tables.aerial)),
                        (35, view(tables.aerial_transmittance)),
                        (7, view(&weather)),
                        (8, view(&shape)),
                        (9, view(&detail)),
                        (10, wgpu::BindingResource::Sampler(&sampler)),
                        (11, wgpu::BindingResource::Sampler(&lut_sampler(device))),
                        (12, params.as_entire_binding()),
                        (21, sun.frame.as_entire_binding()),
                        (22, view(&sun.map)),
                        (25, view(&planet_weather)),
                        (26, layers.as_entire_binding()),
                        (30, measured.as_entire_binding()),
                        (31, changes.list.as_entire_binding()),
                        (32, view(&light_grid.light)),
                        (33, light_grid.grid.as_entire_binding()),
                        (34, view(&light_grid.weather)),
                    ],
                ),
                groups: [1; 3],
            },
            params,
            measured,
            on: true,
        };
        Self {
            weather,
            shape,
            detail,
            build,
            built: false,
            planet_weather,
            bake,
            bake_with,
            bake_params,
            plan: plan.clone(),
            frames: 0,
            changes,
            shadow,
            light_grid,
            sky_light,
        }
    }

    /// Whether the clouds are measured into the sky's light.
    pub(crate) fn light_the_sky(&mut self, on: bool) {
        self.sky_light.on = on;
    }

    /// This frame's slice of the planet weather: a sixteenth of its rows
    /// (written only while the weather evolves, is the game's or was until just
    /// now). The GPU decides whether the frame builds it whole instead, when the
    /// atmosphere's row changed (`SkyPlan::rebuilt`, read by the bake).
    pub(crate) fn prepare(
        &mut self,
        ctx: &PrepareContext,
        state: Option<&helio_core::BufferHandle>,
        weather: [Option<helio_core::BufferHandle>; 2],
    ) {
        self.changes.prepare(ctx, state);
        let with = &mut self.bake_with;
        let (told, written) = match weather {
            [Some(cells), Some(handles)] => {
                let written = [handles.epoch, handles.content_generation];
                ([cells.buffer, handles.buffer], Some(written))
            }
            _ => ([with.none.clone(), with.none.clone()], None),
        };
        if told != with.told {
            with.told = told;
            self.bake.group = with.group(ctx.device);
        }
        with.frames = if written == with.written {
            with.frames.saturating_add(1)
        } else {
            0
        };
        with.written = written;
        self.frames = self.frames.wrapping_add(1);
        let params = WeatherBake {
            phase: self.frames % PLANET_WEATHER_STRIDE,
            stride: PLANET_WEATHER_STRIDE,
            renews: u32::from(self.bake_with.frames < PLANET_WEATHER_STRIDE),
            _pad: 0,
        };
        ctx.write_buffer(&self.bake_params, 0, bytemuck::bytes_of(&params));
        if self.sky_light.on {
            let params = TraceParams {
                frame: self.frames,
                ..Zeroable::zeroed()
            };
            ctx.write_buffer(&self.sky_light.params, 0, bytemuck::bytes_of(&params));
        }
    }

    /// The bake's groups when it builds the map whole and when it builds the
    /// frame's slice: what the atmosphere's plan holds as its indirect
    /// arguments.
    pub(crate) fn weather_groups(&self) -> ([u32; 3], [u32; 3]) {
        let rows = PLANET_WEATHER_SIDE.div_ceil(PLANET_WEATHER_STRIDE);
        let whole = self.bake.groups;
        (whole, [whole[0], rows.div_ceil(8), whole[2]])
    }

    /// Builds the noise (the first time), this frame's shadow map and what the
    /// clouds add to the sky's light, after the atmosphere's frame and tables.
    pub(crate) fn record(&mut self, steps: &mut Steps<'_, '_>) {
        let run = |steps: &mut Steps<'_, '_>, dispatch: &Dispatch| {
            steps.step(dispatch.scope, |pass| {
                pass.set_pipeline(&dispatch.pipeline);
                pass.set_bind_group(0, Some(&dispatch.group), &[]);
                pass.dispatch_workgroups(
                    dispatch.groups[0],
                    dispatch.groups[1],
                    dispatch.groups[2],
                );
            });
        };
        if !self.built {
            for dispatch in &self.build {
                run(steps, dispatch);
            }
            self.built = true;
        }
        // First: where the clouds are says which weather is baked.
        self.changes.record(steps);
        let bake = &self.bake;
        let plan = &self.plan;
        steps.step(bake.scope, |pass| {
            pass.set_pipeline(&bake.pipeline);
            pass.set_bind_group(0, Some(&bake.group), &[]);
            pass.dispatch_workgroups_indirect(plan, plan_args_offset(SKY_PLAN_WEATHER));
        });
        for dispatch in &self.shadow {
            run(steps, dispatch);
        }
        self.light_grid.record(steps);
        if self.sky_light.on {
            run(steps, &self.sky_light.trace);
        }
    }

    /// Puts what [`Self::record`] measured in the frame's sky, for the next
    /// frame's tables.
    pub(crate) fn resolve_sky_light(
        &self,
        cmds: &mut helio_core::CommandRecorder<'_>,
        frame: &wgpu::Buffer,
    ) {
        if self.sky_light.on {
            cmds.copy_buffer_to_buffer(
                &self.sky_light.measured,
                SKY_CAPTURE_DIRECTIONS * 16,
                frame,
                SKY_FRAME_COVER_OFFSET,
                9 * 16,
            );
        }
    }

    pub(crate) fn publish(&self, io: &CloudVolumePorts, ports: &mut PassIo<'_>) {
        ports.publish_view(io.planet_weather, &self.planet_weather);
        ports.publish_view(io.weather, &self.weather);
        ports.publish_view(io.shape, &self.shape);
        ports.publish_view(io.detail, &self.detail);
        ports.publish_buffer(io.changes, &self.changes.list);
        ports.publish_view(io.light, &self.light_grid.light);
        ports.publish_buffer(io.light_grid, &self.light_grid.grid);
        ports.publish_view(io.light_weather, &self.light_grid.weather);
    }
}

/// `TraceParams` (`cloud_trace.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TraceParams {
    full: [u32; 2],
    half: [u32; 2],
    quarter: [u32; 2],
    sub: [u32; 2],
    frame: u32,
    history: u32,
    previous_jitter: [f32; 2],
}

/// The traced pixel of each 2x2 block, frame by frame.
const SUB_PIXELS: [[u32; 2]; 4] = [[0, 0], [1, 1], [1, 0], [0, 1]];

struct Targets {
    full: [u32; 2],
    half: [u32; 2],
    quarter: [u32; 2],
    trace_color: wgpu::TextureView,
    trace_depth: wgpu::TextureView,
    color: [wgpu::TextureView; 2],
    depth: [wgpu::TextureView; 2],
    sun_visibility: wgpu::TextureView,
}

impl Targets {
    fn new(device: &wgpu::Device, full: [u32; 2]) -> Self {
        let half = full.map(|v| v.div_ceil(2).max(1));
        let quarter = half.map(|v| v.div_ceil(2).max(1));
        let target = |label: &str, size: [u32; 2], format: wgpu::TextureFormat| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        Self {
            full,
            half,
            quarter,
            trace_color: target("Cloud trace", quarter, CLOUD_FORMAT),
            trace_depth: target("Cloud trace depth", quarter, CLOUD_DEPTH_FORMAT),
            color: [
                target("Clouds A", half, CLOUD_FORMAT),
                target("Clouds B", half, CLOUD_FORMAT),
            ],
            depth: [
                target("Cloud depth A", half, CLOUD_DEPTH_FORMAT),
                target("Cloud depth B", half, CLOUD_DEPTH_FORMAT),
            ],
            sun_visibility: target("Sun visibility", full, CLOUD_FORMAT),
        }
    }
}

/// The clouds seen from the camera (see the module docs): marched at half
/// resolution, a quarter of the pixels each frame, the rest reconstructed.
/// Records nothing without an atmosphere; with one but no clouds, it
/// publishes clear (transmittance 1) targets.
pub struct CloudTracePass {
    decls: Vec<PortDecl>,
    io: CloudTracePorts,
    trace_layout: wgpu::BindGroupLayout,
    reconstruct_layout: wgpu::BindGroupLayout,
    visibility_layout: wgpu::BindGroupLayout,
    trace: helio_core::shader::DeferredCompute,
    reconstruct: helio_core::shader::DeferredCompute,
    visibility: helio_core::shader::DeferredCompute,
    visibility_group: Option<(Vec<wgpu::TextureView>, Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    /// A 1x1x1 zero array texture: no terrain visibility.
    no_terrain: wgpu::TextureView,
    /// A 16-byte zeroed storage buffer: 0 active visibility layers.
    no_terrain_lights: wgpu::Buffer,
    params: wgpu::Buffer,
    noise_sampler: wgpu::Sampler,
    lut_sampler: wgpu::Sampler,
    targets: Option<Targets>,
    /// The bind groups and the resources they were built from.
    trace_group: Option<(Vec<wgpu::TextureView>, Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    reconstruct_groups: Option<(wgpu::TextureView, [wgpu::BindGroup; 2])>,
    frame: u64,
    /// Whether the last output is a history for this frame.
    history: bool,
    /// The camera-cut count of the last frame prepared.
    cut_count: u32,
    /// The camera's jitter in the last frame drawn (NDC).
    jitter: [f32; 2],
    xr_mode: bool,
    active: bool,
}

impl CloudTracePass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_quality(device, CloudQuality::default())
    }

    /// The pass marching the clouds as finely as `quality` says.
    pub fn with_quality(device: &wgpu::Device, quality: CloudQuality) -> Self {
        let module = trace_module(device);
        let d2 = wgpu::TextureViewDimension::D2;
        let d3 = wgpu::TextureViewDimension::D3;
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let depth = entry(
            6,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: d2,
                multisampled: false,
            },
        );
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud trace"),
            entries: &[
                buffer(0, read_only),
                buffer(1, read_only),
                buffer(2, read_only),
                sampled(3, d2),
                sampled(4, d2),
                sampled(5, d3),
                sampled(35, d3),
                depth,
                sampled(7, d3),
                sampled(8, d3),
                sampled(9, d3),
                sampler_entry(10),
                sampler_entry(11),
                buffer(12, wgpu::BufferBindingType::Uniform),
                storage_texture(13, CLOUD_FORMAT, d2),
                storage_texture(14, CLOUD_DEPTH_FORMAT, d2),
                buffer(21, wgpu::BufferBindingType::Uniform),
                sampled(22, d2),
                sampled(25, wgpu::TextureViewDimension::CubeArray),
                buffer(26, read_only),
                buffer(31, read_only),
                sampled(32, d3),
                buffer(33, read_only),
                sampled(34, wgpu::TextureViewDimension::D2Array),
                entry(
                    28,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                ),
            ],
        });
        let reconstruct_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Cloud reconstruct"),
                entries: &[
                    buffer(0, read_only),
                    buffer(1, read_only),
                    buffer(26, read_only),
                    depth,
                    sampler_entry(11),
                    buffer(12, wgpu::BufferBindingType::Uniform),
                    sampled(15, d2),
                    unfilterable(16),
                    sampled(17, d2),
                    unfilterable(18),
                    storage_texture(19, CLOUD_FORMAT, d2),
                    storage_texture(20, CLOUD_DEPTH_FORMAT, d2),
                ],
            });
        let visibility_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun visibility"),
            entries: &[
                buffer(0, read_only),
                buffer(1, read_only),
                depth,
                buffer(12, wgpu::BufferBindingType::Uniform),
                buffer(21, wgpu::BufferBindingType::Uniform),
                sampled(22, d2),
                sampled(23, wgpu::TextureViewDimension::D2Array),
                storage_texture(24, CLOUD_FORMAT, d2),
                buffer(27, read_only),
            ],
        });
        let steps = quality.trace_constants();
        let visibility = compute_pipeline_with(
            device,
            &module,
            &visibility_layout,
            "sun_visibility",
            &steps,
        );
        let no_terrain = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("No terrain sun visibility"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: CLOUD_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let no_terrain_lights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("No directional visibility lights"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let trace = compute_pipeline_with(device, &module, &trace_layout, "trace", &steps);
        let reconstruct =
            compute_pipeline_with(device, &module, &reconstruct_layout, "reconstruct", &steps);
        let (decls, io) = CloudTracePorts::declared(Vec::new());
        Self {
            decls,
            io,
            trace_layout,
            reconstruct_layout,
            visibility_layout,
            trace,
            reconstruct,
            visibility,
            visibility_group: None,
            no_terrain,
            no_terrain_lights,
            params: trace_params(device),
            noise_sampler: noise_sampler(device),
            lut_sampler: lut_sampler(device),
            targets: None,
            trace_group: None,
            reconstruct_groups: None,
            frame: 0,
            history: false,
            cut_count: 0,
            jitter: [0.0; 2],
            xr_mode: false,
            active: false,
        }
    }

    /// Forget the clouds' history: the next frame reconstructs from its
    /// traces alone.
    pub fn reset_history(&mut self) {
        self.history = false;
    }

    fn current(&self) -> usize {
        (self.frame & 1) as usize
    }
}

impl RenderPass for CloudTracePass {
    fn set_frame_inputs(&mut self, inputs: &helio_core::RenderFrameInputs<'_>) {
        self.xr_mode = inputs.xr_mode;
        if self.xr_mode {
            self.history = false;
        }
    }

    fn name(&self) -> &'static str {
        "CloudTrace"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let full = [ctx.width.max(1), ctx.height.max(1)];
        if self.targets.as_ref().is_none_or(|t| t.full != full) {
            self.targets = Some(Targets::new(ctx.device, full));
            self.trace_group = None;
            self.reconstruct_groups = None;
            self.visibility_group = None;
            self.history = false;
        }
        // The clouds of before a camera cut are another shot's.
        let cuts = ctx.camera_data.cut_count();
        if std::mem::replace(&mut self.cut_count, cuts) != cuts {
            self.history = false;
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.xr_mode {
            self.active = false;
            self.history = false;
            return Ok(());
        }
        self.active = ctx.try_value(self.io.active).is_some_and(|a| *a);
        let (
            frame,
            layers,
            sky_table,
            transmittance,
            multi,
            aerial,
            aerial_transmittance,
            planet_weather,
            weather,
            shape,
            detail,
            changes,
            light,
            light_grid,
            light_weather,
            shadow_map,
            shadow_frame,
            blue_noise,
            depth,
        ) = &(
            ctx.buffer(self.io.frame),
            ctx.buffer(self.io.layers),
            ctx.buffer(self.io.table),
            ctx.view(self.io.transmittance),
            ctx.view(self.io.multi_scattering),
            ctx.view(self.io.aerial),
            ctx.view(self.io.aerial_transmittance),
            ctx.view(self.io.planet_weather),
            ctx.view(self.io.weather),
            ctx.view(self.io.shape),
            ctx.view(self.io.detail),
            ctx.buffer(self.io.changes),
            ctx.view(self.io.light),
            ctx.buffer(self.io.light_grid),
            ctx.view(self.io.light_weather),
            ctx.view(self.io.shadow_map),
            ctx.buffer(self.io.shadow_frame),
            ctx.view(self.io.blue_noise),
            ctx.view(self.io.depth),
        );
        if !self.active {
            self.history = false;
            return Ok(());
        }
        let Some(targets) = &self.targets else {
            return Ok(());
        };
        self.frame += 1;
        let current = self.current();
        let [x, y, ..] = ctx.camera_data.jitter_frame;
        let params = TraceParams {
            full: targets.full,
            half: targets.half,
            quarter: targets.quarter,
            sub: SUB_PIXELS[(self.frame % 4) as usize],
            frame: self.frame as u32,
            history: u32::from(self.history),
            previous_jitter: std::mem::replace(&mut self.jitter, [x, y]),
        };
        ctx.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));

        let views = vec![
            depth.clone(),
            transmittance.clone(),
            multi.clone(),
            aerial.clone(),
            aerial_transmittance.clone(),
            planet_weather.clone(),
            weather.clone(),
            shape.clone(),
            detail.clone(),
            light.clone(),
            light_weather.clone(),
            blue_noise.clone(),
            shadow_map.clone(),
        ];
        let buffers = vec![
            ctx.camera.clone(),
            frame.clone(),
            sky_table.clone(),
            layers.clone(),
            changes.clone(),
            light_grid.clone(),
            shadow_frame.clone(),
        ];
        if self
            .trace_group
            .as_ref()
            .is_none_or(|(v, b, _)| *v != views || *b != buffers)
        {
            let view = wgpu::BindingResource::TextureView;
            let group = bind_group(
                ctx.device,
                "Cloud trace",
                &self.trace_layout,
                &[
                    (0, ctx.camera.as_entire_binding()),
                    (1, frame.as_entire_binding()),
                    (2, sky_table.as_entire_binding()),
                    (3, view(transmittance)),
                    (4, view(multi)),
                    (5, view(aerial)),
                    (35, view(aerial_transmittance)),
                    (6, view(depth)),
                    (7, view(weather)),
                    (8, view(shape)),
                    (9, view(detail)),
                    (10, wgpu::BindingResource::Sampler(&self.noise_sampler)),
                    (11, wgpu::BindingResource::Sampler(&self.lut_sampler)),
                    (12, self.params.as_entire_binding()),
                    (13, view(&targets.trace_color)),
                    (14, view(&targets.trace_depth)),
                    (21, shadow_frame.as_entire_binding()),
                    (22, view(shadow_map)),
                    (25, view(planet_weather)),
                    (26, layers.as_entire_binding()),
                    (28, view(blue_noise)),
                    (31, changes.as_entire_binding()),
                    (32, view(light)),
                    (33, light_grid.as_entire_binding()),
                    (34, view(light_weather)),
                ],
            );
            self.trace_group = Some((views, buffers, group));
            self.reconstruct_groups = None;
        }
        if self
            .reconstruct_groups
            .as_ref()
            .is_none_or(|(held, _)| held != depth)
        {
            let view = wgpu::BindingResource::TextureView;
            let group = |out: usize| {
                bind_group(
                    ctx.device,
                    "Cloud reconstruct",
                    &self.reconstruct_layout,
                    &[
                        (0, ctx.camera.as_entire_binding()),
                        (1, frame.as_entire_binding()),
                        (26, layers.as_entire_binding()),
                        (6, view(depth)),
                        (11, wgpu::BindingResource::Sampler(&self.lut_sampler)),
                        (12, self.params.as_entire_binding()),
                        (15, view(&targets.trace_color)),
                        (16, view(&targets.trace_depth)),
                        (17, view(&targets.color[1 - out])),
                        (18, view(&targets.depth[1 - out])),
                        (19, view(&targets.color[out])),
                        (20, view(&targets.depth[out])),
                    ],
                )
            };
            self.reconstruct_groups = Some((depth.clone(), [group(0), group(1)]));
        }
        let terrain = ctx
            .try_view(self.io.terrain)
            .unwrap_or_else(|| self.no_terrain.clone());
        let terrain_lights = ctx
            .try_buffer(self.io.terrain_lights)
            .unwrap_or_else(|| self.no_terrain_lights.clone());
        let views = vec![depth.clone(), shadow_map.clone(), terrain.clone()];
        let buffers = vec![
            ctx.camera.clone(),
            frame.clone(),
            shadow_frame.clone(),
            terrain_lights.clone(),
        ];
        if self
            .visibility_group
            .as_ref()
            .is_none_or(|(v, b, _)| *v != views || *b != buffers)
        {
            let view = wgpu::BindingResource::TextureView;
            let group = bind_group(
                ctx.device,
                "Sun visibility",
                &self.visibility_layout,
                &[
                    (0, ctx.camera.as_entire_binding()),
                    (1, frame.as_entire_binding()),
                    (6, view(depth)),
                    (12, self.params.as_entire_binding()),
                    (21, shadow_frame.as_entire_binding()),
                    (22, view(shadow_map)),
                    (23, view(&terrain)),
                    (24, view(&targets.sun_visibility)),
                    (27, terrain_lights.as_entire_binding()),
                ],
            );
            self.visibility_group = Some((views, buffers, group));
        }
        let (
            Some((_, _, trace_group)),
            Some((_, reconstruct_groups)),
            Some((_, _, visibility_group)),
        ) = (
            &self.trace_group,
            &self.reconstruct_groups,
            &self.visibility_group,
        )
        else {
            return Ok(());
        };
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Cloud trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.visibility);
        pass.set_bind_group(0, Some(visibility_group), &[]);
        pass.dispatch_workgroups(targets.full[0].div_ceil(8), targets.full[1].div_ceil(8), 1);
        pass.set_pipeline(&self.trace);
        pass.set_bind_group(0, Some(trace_group), &[]);
        pass.dispatch_workgroups(
            targets.quarter[0].div_ceil(8),
            targets.quarter[1].div_ceil(8),
            1,
        );
        pass.set_pipeline(&self.reconstruct);
        pass.set_bind_group(0, Some(&reconstruct_groups[current]), &[]);
        pass.dispatch_workgroups(targets.half[0].div_ceil(8), targets.half[1].div_ceil(8), 1);
        self.history = true;
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let Some(targets) = &self.targets else { return };
        if !self.active {
            return;
        }
        let current = self.current();
        let (color, depth) = (&targets.color[current], &targets.depth[current]);
        ports.publish_view(self.io.clouds, color);
        ports.publish_view(self.io.cloud_depth, depth);
        ports.publish_view(self.io.sun_visibility, &targets.sun_visibility);
        // The sky's composite draws the clouds (what water reflects is that
        // image); the frame's other media go around them.
        ports.publish(
            self.io.layer,
            media::MediaLayer {
                colour: color.clone(),
                info: depth.clone(),
                metres: 1000.0,
                in_scene_colour: true,
            },
        );
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.history = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of `const name: f32 = value;` in `source`.
    fn wgsl_const(source: &str, name: &str) -> f32 {
        let start = format!("const {name}: f32 = ");
        let rest = &source[source.find(&start).expect(name) + start.len()..];
        rest[..rest.find(';').unwrap()].parse().unwrap()
    }

    /// The shaders place and filter the wisps by constants of their own: a
    /// volume of another side would change their size, or their mips.
    #[test]
    fn the_shaders_know_the_wisps_volume_as_it_is_built() {
        let tile = wgsl_const(include_str!("shaders/sky_layers.wgsl"), "CLOUD_DETAIL_TILE");
        let texels = wgsl_const(
            include_str!("shaders/clouds_common.wgsl"),
            "CLOUD_DETAIL_TEXELS",
        );
        assert_eq!(tile * texels, DETAIL_SIDE as f32);
    }
}
