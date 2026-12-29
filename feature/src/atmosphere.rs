//! Physically based atmosphere (Hillaire 2020, "A Scalable and Production
//! Ready Sky and Atmosphere Rendering Technique"), for any scene: a flat
//! world (the ground at the world origin) or a planet (its centre anywhere).
//!
//! An [`AtmosphereRow`] row describes the air: planet and atmosphere
//! radii, Rayleigh and Mie scattering, Mie and ozone absorption, ground
//! albedo. The scene's first directional light is its sun. Without a row
//! there is no atmosphere (space, a moon).
//!
//! A scene may have several, one for each planet with air. The frame's sky is
//! the one the camera is in, or from space the one that looks largest: it has
//! the tables below, the clouds and the aerial volume. The next largest
//! ([`SKY_AIRS`]) are shells: the composite marches each over the pixels it
//! covers, with its own transmittance and multiple scattering. From space the
//! frame's sky is marched the same way, so nothing shows when two change
//! places. The night sky (stars, panorama) is the level's: the first row that
//! has one brings it, whichever air the camera is in.
//!
//! [`AtmospherePass`] resolves the row and the sun on the GPU each frame and
//! builds the lookup tables: transmittance, multiple scattering, the sky
//! seen from the camera, the aerial-perspective volume (light scattered
//! between the camera and each pixel), the sky's diffuse irradiance at the
//! camera as spherical harmonics, and the sky anywhere in the air by height
//! and sun angle: its radiance by direction (the radiance table) and the
//! irradiance that radiance gives a surface (the irradiance table). The
//! tables that depend only on the row's parameters (transmittance,
//! multiple scattering, the radiance and irradiance tables) are rebuilt
//! only when the rows change; the camera- and sun-dependent ones every
//! frame. It publishes:
//!
//! - the frame's sky (`helio_frame_api::lighting::sky`): `sky_frame`
//!   (buffer, `SkyFrame` in `frame_sky.wgsl`: the medium, planet, suns,
//!   irradiance), `sky_table`, `sky_radiance` and `sky_view`. Deferred
//!   lighting attenuates the sun through the air at each pixel and lights
//!   ambient with the irradiance table; rays that meet nothing (GI's
//!   probes, the reference) take the radiance table, which from the eye is
//!   the sky the composite draws from `sky_view`; fog, GI, water and
//!   terrain read the medium.
//! - [`SKY_LAYERS`] (buffer, `SkyLayersFrame` in `shaders/sky_layers.wgsl`):
//!   the sky's own clouds, weather, night sky and panorama, which only its
//!   passes read.
//! - `atmosphere_transmittance`, `atmosphere_multi_scattering` (textures).
//! - [`SKY_AERIAL`] (texture, the frame's contract): the aerial-perspective
//!   volume, which the composite applies to the lit scene and a surface
//!   drawn after it (water) applies itself.
//!
//! The row's cloud fields describe its clouds ([`CloudLayer`], the
//! [`crate::clouds`] module): the pass builds their noise and, each frame,
//! their shadow along the sun (the high part of the frame's sun transmittance).
//!
//! [`AtmosphereCompositePass`] runs after opaque lighting: the sky and the
//! sun's disk where no geometry is, aerial perspective where it is, and the
//! clouds ([`crate::clouds::CloudTracePass`]) in front of whichever lies
//! behind them.
//!
//! Positions stay exact in camera-relative frames: the planet centre is
//! rebased by the frame's world origin, split into an f32 and its
//! remainder.

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{
    Buffer, Contract, Io, Layout, Opt, Port, PortDecl, Ports, Texture, TextureType, Value,
};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};

use crate::clouds::{
    CloudVolumePorts, CloudVolumes, LightTables, ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH,
};
use crate::steps::Steps;

pub use crate::row::{
    placement, shooting_star_style, AtmosphereRow, CloudLayer, CloudRepresentation, PlanetWeather,
};
pub use helio_frame_api::lighting::sky::{
    SKY_AERIAL, SKY_AERIAL_TRANSMITTANCE, SKY_FRAME, SKY_FRAME_BYTES, SKY_FRAME_COVER_OFFSET,
    SKY_MARKER, SKY_RADIANCE, SKY_RADIANCE_FORMAT, SKY_RADIANCE_MARKER, SKY_RADIANCE_SIZE,
    SKY_RADIANCE_SNIPPET, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_BYTES, SKY_TABLE_ENTRIES,
    SKY_TABLE_MARKER, SKY_TABLE_SNIPPET, SKY_VIEW, SKY_VIEW_SIZE,
};
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::wind;
/// Graph key of the sky's own layers (`SkyLayersFrame` in
/// `shaders/sky_layers.wgsl`): its clouds, the planet's weather, its night
/// sky and panorama, and where the wind has carried the clouds. Resolved
/// with the frame's sky ([`SKY_FRAME`]) from the same row; read only by the
/// sky's passes.
pub const SKY_LAYERS: Contract<Buffer> = Contract::buffer(
    "sky_layers",
    Layout {
        id: "helio.sky_layers",
        stride: SKY_LAYERS_BYTES,
    },
);
/// Bytes of `SkyLayersFrame`: the row's layers, five wind offsets and
/// two for each other deck of clouds, the night, the way since the game's word, then the night sky's and the panorama's turns.
pub const SKY_LAYERS_BYTES: u64 =
    SKY_LAYERS_PARAMS_BYTES + (7 + 2 * crate::MORE_DECKS as u64) * 16 + 2 * 48;
/// Bytes of the row's layers (`SkyLayers`): what follows the frame's medium
/// in an [`AtmosphereRow`].
pub const SKY_LAYERS_PARAMS_BYTES: u64 = 416;
/// Bytes of the frame's medium (`SkyMedium`) at the head of an
/// [`AtmosphereRow`].
pub const SKY_MEDIUM_BYTES: u64 = 112;
/// Marker opting a sky shader into [`SKY_LAYERS_SNIPPET`].
pub const SKY_LAYERS_MARKER: &str = "//!use sky_layers";
/// The sky's own layers in WGSL (`SkyLayers`, `SkyLayersFrame`,
/// `AtmosphereRow`, `sky_has_clouds`); after [`SKY_SNIPPET`].
pub const SKY_LAYERS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(SKY_LAYERS_MARKER, "shaders/sky_layers.wgsl");
/// The snippets the LUT kernels' module (`shaders/atmosphere_luts.wgsl`) is
/// built with: the pass's list, which its validation test uses as is (a
/// snippet the shader uses but this list lacks fails the module on a device).
pub const LUT_SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    SKY_SNIPPET,
    SKY_LAYERS_SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    // The clouds' shadow along the sun, for the aerial kernel.
    sun_transmittance::SNIPPET,
    // What carries the clouds.
    wind::SNIPPET,
];
const _: () = assert!(
    std::mem::size_of::<AtmosphereRow>() as u64 == SKY_MEDIUM_BYTES + SKY_LAYERS_PARAMS_BYTES
);

pub const ATMOSPHERE_TRANSMITTANCE: Contract<Texture> = Contract::texture(
    "atmosphere_transmittance",
    TextureType::internal(wgpu::TextureFormat::Rgba16Float).extent(
        helio_core::graph::ports::Extent::Absolute(TRANSMITTANCE[0], TRANSMITTANCE[1]),
    ),
);
pub const ATMOSPHERE_MULTI_SCATTERING: Contract<Texture> = Contract::texture(
    "atmosphere_multi_scattering",
    TextureType::internal(wgpu::TextureFormat::Rgba16Float).extent(
        helio_core::graph::ports::Extent::Absolute(MULTI_SCATTERING[0], MULTI_SCATTERING[1]),
    ),
);
/// Whether the frame has an atmosphere (the sky's own passes).
pub const ATMOSPHERE_ACTIVE: Contract<Value<bool>> =
    Contract::<Value<bool>>::value("atmosphere_active", "helio.atmosphere_active");

/// The atmosphere tables' ports.
pub struct AtmospherePorts {
    atmospheres: Port<Buffer>,
    lights: Port<Buffer>,
    wind: Port<Buffer>,
    cloud_state: Port<Buffer>,
    /// The weather that a game simulates, and where each sky's is in it.
    weather_map: [Port<Buffer>; 2],
    frame: Port<Buffer>,
    layers: Port<Buffer>,
    table: Port<Buffer>,
    airs: Port<Buffer>,
    airs_transmittance: Port<Texture>,
    airs_multi_scattering: Port<Texture>,
    transmittance: Port<Texture>,
    multi_scattering: Port<Texture>,
    sky_view: Port<Texture>,
    radiance: Port<Texture>,
    aerial: Port<Texture>,
    aerial_transmittance: Port<Texture>,
    volumes: CloudVolumePorts,
    active: Port<Value<bool>>,
}

impl Ports for AtmospherePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            atmospheres: io.scene(ATMOSPHERES),
            lights: io.scene(helio_light_api::DIRECTIONAL_LIGHTS_ROW),
            wind: io.optional(wind::FRAME.name, wind::FRAME),
            cloud_state: io.scene(CLOUD_STATE),
            weather_map: [io.scene(WEATHER_CELLS), io.scene(WEATHER_HANDLES)],
            frame: io.publish("sky_frame", SKY_FRAME),
            layers: io.publish("sky_layers", SKY_LAYERS),
            table: io.publish("sky_table", SKY_TABLE),
            airs: io.publish("sky_airs", SKY_AIRS),
            airs_transmittance: io.publish("sky_airs_transmittance", SKY_AIRS_TRANSMITTANCE),
            airs_multi_scattering: io
                .publish("sky_airs_multi_scattering", SKY_AIRS_MULTI_SCATTERING),
            transmittance: io.publish("atmosphere_transmittance", ATMOSPHERE_TRANSMITTANCE),
            multi_scattering: io
                .publish("atmosphere_multi_scattering", ATMOSPHERE_MULTI_SCATTERING),
            sky_view: io.publish("sky_view", SKY_VIEW),
            radiance: io.publish("sky_radiance", SKY_RADIANCE),
            aerial: io.publish("sky_aerial", SKY_AERIAL),
            aerial_transmittance: io.publish("sky_aerial_transmittance", SKY_AERIAL_TRANSMITTANCE),
            volumes: CloudVolumePorts::declare(io),
            active: io.publish("atmosphere_active", ATMOSPHERE_ACTIVE),
        }
    }
}

/// The sky composite's ports.
pub struct AtmosphereCompositePorts {
    color: Port<Texture>,
    depth: Port<Texture>,
    frame: Port<Buffer>,
    layers: Port<Buffer>,
    airs: Port<Buffer>,
    airs_transmittance: Port<Texture>,
    airs_multi_scattering: Port<Texture>,
    transmittance: Port<Texture>,
    multi_scattering: Port<Texture>,
    sky_view: Port<Texture>,
    aerial: Port<Texture>,
    aerial_transmittance: Opt<Texture>,
    clouds: Opt<Texture>,
    cloud_depth: Opt<Texture>,
    flashes: Port<Buffer>,
    active: Opt<Value<bool>>,
}

impl Ports for AtmosphereCompositePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.draw("lit", helio_frame_api::color::SCENE_COLOR),
            depth: io.read("depth", helio_frame_api::gbuffer::DEPTH),
            frame: io.read("sky_frame", SKY_FRAME),
            layers: io.read("sky_layers", SKY_LAYERS),
            airs: io.read("sky_airs", SKY_AIRS),
            airs_transmittance: io.read("sky_airs_transmittance", SKY_AIRS_TRANSMITTANCE),
            airs_multi_scattering: io.read("sky_airs_multi_scattering", SKY_AIRS_MULTI_SCATTERING),
            transmittance: io.read("atmosphere_transmittance", ATMOSPHERE_TRANSMITTANCE),
            multi_scattering: io.read("atmosphere_multi_scattering", ATMOSPHERE_MULTI_SCATTERING),
            sky_view: io.read("sky_view", SKY_VIEW),
            aerial: io.read("sky_aerial", SKY_AERIAL),
            aerial_transmittance: io.maybe("sky_aerial_transmittance", SKY_AERIAL_TRANSMITTANCE),
            clouds: io.maybe("atmosphere_clouds", ATMOSPHERE_CLOUDS),
            cloud_depth: io.maybe("atmosphere_cloud_depth", ATMOSPHERE_CLOUD_DEPTH),
            flashes: io.scene(FLASHES),
            active: io.maybe("atmosphere_active", ATMOSPHERE_ACTIVE),
        }
    }
}

/// Graph key of the frame's atmospheres (buffer, `SkyAir`s in
/// `shaders/sky_layers.wgsl`): the frame's sky, then the others in sight,
/// farthest first.
pub const SKY_AIRS: Contract<Buffer> = Contract::buffer(
    "sky_airs",
    Layout {
        id: "helio.sky_airs",
        stride: SKY_AIR_BYTES,
    },
);
/// Graph keys of those atmospheres' own tables: arrays of [`AIRS`] layers,
/// layer 0 [`ATMOSPHERE_TRANSMITTANCE`] and [`ATMOSPHERE_MULTI_SCATTERING`].
pub const SKY_AIRS_TRANSMITTANCE: Contract<Texture> =
    Contract::texture("sky_airs_transmittance", airs_table(TRANSMITTANCE));
pub const SKY_AIRS_MULTI_SCATTERING: Contract<Texture> =
    Contract::texture("sky_airs_multi_scattering", airs_table(MULTI_SCATTERING));
const fn airs_table([width, height]: [u32; 2]) -> TextureType {
    let extent = helio_core::graph::ports::Extent::Absolute(width, height);
    let mut table = TextureType::internal(wgpu::TextureFormat::Rgba16Float).extent(extent);
    table.dim = wgpu::TextureViewDimension::D2Array;
    table.layers = helio_core::graph::ports::Layers::Fixed(AIRS);
    table
}
/// How many atmospheres a frame draws (`SKY_AIRS` in `sky_layers.wgsl`).
pub const AIRS: u32 = 5;
/// Bytes of a `SkyAir`: a binding of its own, so a multiple of the largest
/// offset alignment a device may ask for.
pub const SKY_AIR_BYTES: u64 = 256;

/// The buffer the renderer reads [`AtmosphereRow`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const ATMOSPHERES: helio_core::BufferContract<AtmosphereRow> =
    helio_core::BufferContract::new("atmospheres");

/// The buffer the pass reads the game's word on its clouds from
/// ([`crate::CloudStateRow`]): none while nothing plays.
pub const CLOUD_STATE: helio_core::BufferContract<crate::CloudStateRow> =
    helio_core::BufferContract::new("sky_clouds");

/// The lightning that there is now ([`crate::flashes::FlashRow`]).
pub const FLASHES: helio_core::BufferContract<crate::flashes::FlashRow> =
    helio_core::BufferContract::new("sky_flashes");

/// The cells of the weather that a game simulates
/// ([`crate::weather_map::WeatherMap::cells`]), and by the rows of the
/// atmospheres where each one's begin and how many they are. A sky without any
/// has the weather of its formula.
pub const WEATHER_CELLS: helio_core::BufferContract<[u32; 4]> =
    helio_core::BufferContract::new(WEATHER_CELLS_BUFFER);
pub const WEATHER_HANDLES: helio_core::BufferContract<[u32; 2]> =
    helio_core::BufferContract::new("sky_weather_cells::handles");
/// The pool of [`WEATHER_CELLS`].
pub const WEATHER_CELLS_BUFFER: &str = "sky_weather_cells";

const _: () = assert!(std::mem::size_of::<AtmosphereRow>() == 528);

/// The row's words `resolve` hashes to know whether the tables built from it
/// still hold: all but how the night sky is turned and what follows it (the
/// shooting stars' style, the constellation lines, whether the clouds shade the
/// sun), which no table is built from, so changing them every frame rebuilds
/// nothing. What a ray that misses towards the ground returns lies past them
/// too and is folded into the hash on its own (`resolve`): the irradiance
/// table is built from it.
pub const HASHED_ROW_WORDS: usize = std::mem::offset_of!(AtmosphereRow, sky_yaw) / 4;

const TRANSMITTANCE: [u32; 2] = [256, 64];
/// Columns by sun cosine; rows by height, then the ground's.
const MULTI_SCATTERING: [u32; 2] = [32, 33];
const AERIAL: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolveUniform {
    origin_hi: [f32; 4],
    origin_lo: [f32; 4],
    /// x: the frame clock's advance (s).
    clock: [f32; 4],
    /// x: words of an atmosphere row; y: [`HASHED_ROW_WORDS`].
    row_words: [u32; 4],
    /// The groups of the dispatches gated by the plan, by slot, then the
    /// planet weather's slice.
    groups: [[u32; 4]; 8],
}

fn lut(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 3],
    dimension: wgpu::TextureDimension,
) -> wgpu::TextureView {
    lut_texture(device, label, size, dimension).create_view(&Default::default())
}

fn lut_texture(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 3],
    dimension: wgpu::TextureDimension,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: size[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Layer `layer` of a table that has one for each atmosphere.
fn air_layer(array: &wgpu::Texture, layer: u32) -> wgpu::TextureView {
    array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

/// The whole of such a table.
fn air_layers(array: &wgpu::Texture) -> wgpu::TextureView {
    array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn storage_texture(
    binding: u32,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: dimension,
        },
        count: None,
    }
}

fn sampled_texture(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct Kernel {
    /// The GPU scope the dispatch reports under while the profiler records.
    scope: &'static str,
    pipeline: helio_core::shader::DeferredCompute,
    group: Option<wgpu::BindGroup>,
    groups: [u32; 3],
    /// Its output holds until its inputs change: the slot of its arguments
    /// in the frame's plan (`SKY_PLAN_*`), which `resolve` fills with zero
    /// groups while they are the ones the table was built from (the row's
    /// parameters; for the sky view and irradiance also the lights and the
    /// eye). `None`: it follows the camera and runs every frame.
    gate: Option<u32>,
}

/// `SkyPlan` (`sky_layers.wgsl`) in bytes: the row, its hash and whether it
/// changed, the shells' hashes, then the indirect arguments of the gated
/// dispatches.
const SKY_PLAN_BYTES: u64 = SKY_PLAN_ARGS + (7 + 2 * (AIRS as u64 - 1)) * 16;
/// Where the plan's indirect arguments start.
const SKY_PLAN_ARGS: u64 = 32;
/// Plan slots of the dispatches that run only when the atmosphere's row
/// changed (the slot is the index into `SkyPlan::args`).
const SKY_PLAN_TRANSMITTANCE: u32 = 0;
const SKY_PLAN_MULTI_SCATTERING: u32 = 1;
const SKY_PLAN_SKY_TABLE: u32 = 2;
const SKY_PLAN_SKY_RADIANCE: u32 = 3;
/// The planet weather's bake: whole on a change, else its slice.
pub(crate) const SKY_PLAN_WEATHER: u32 = 4;
/// The sky view, and the irradiance projected from it: run when the row, the
/// directional lights or the eye changed.
const SKY_PLAN_SKY_VIEW: u32 = 5;
const SKY_PLAN_IRRADIANCE: u32 = 6;
/// Each shell's transmittance and multiple scattering, by turns.
const SKY_PLAN_SHELLS: u32 = 7;

/// Byte offset of a plan slot's indirect arguments.
pub(crate) const fn plan_args_offset(slot: u32) -> u64 {
    SKY_PLAN_ARGS + 16 * slot as u64
}

/// Resolves the scene's atmosphere and builds its lookup tables (see the
/// module docs).
pub struct AtmospherePass {
    decls: Vec<PortDecl>,
    io: AtmospherePorts,
    shared_layout: wgpu::BindGroupLayout,
    shared_group: Option<wgpu::BindGroup>,
    shared_key: Option<[wgpu::Buffer; 4]>,
    resolve: helio_core::shader::DeferredCompute,
    kernels: Vec<Kernel>,
    frame: wgpu::Buffer,
    /// The sky's own layers (`SKY_LAYERS`), resolved with the frame.
    layers: wgpu::Buffer,
    uniform: wgpu::Buffer,
    no_rows: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// The frame's atmospheres ([`SKY_AIRS`]) and their own tables: every
    /// layer, then the frame's sky's.
    airs: wgpu::Buffer,
    airs_transmittance: wgpu::TextureView,
    airs_multi_scattering: wgpu::TextureView,
    transmittance: wgpu::TextureView,
    multi_scattering: wgpu::TextureView,
    sky_view: wgpu::TextureView,
    aerial: wgpu::TextureView,
    aerial_transmittance: wgpu::TextureView,
    sky_table: wgpu::Buffer,
    sky_radiance: wgpu::TextureView,
    rows: helio_core::SceneBufferLiveness,
    active: bool,
    xr_mode: bool,
    /// `(epoch, content_generation)` of the atmosphere rows the
    /// parameter-only tables (transmittance, multiple scattering, the sky
    /// irradiance table) were last built from; `None` rebuilds them.
    plan: wgpu::Buffer,
    plan_group: wgpu::BindGroup,
    clouds: CloudVolumes,
    /// The frame's sun transmittance, whose high part is the clouds' shadow.
    sun: sun_transmittance::Maps,
}

impl AtmospherePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let sun = sun_transmittance::Maps::new(device, Vec::new());
        Self::shadowing(device, Default::default(), sun)
    }

    /// The pass writing the clouds' shadow into the graph's sun transmittance
    /// (`sun_transmittance::request`), their march as fine as `clouds` says.
    /// It is the only writer of the frame's sun transmittance.
    pub fn shadowing(
        device: &wgpu::Device,
        clouds: crate::CloudQuality,
        sun: sun_transmittance::Maps,
    ) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Atmosphere LUTs",
            helio_core::include_wgsl!("shaders/atmosphere_luts.wgsl"),
            &LUT_SNIPPETS,
        );
        let compute = wgpu::ShaderStages::COMPUTE;
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let shared_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Atmosphere shared"),
            entries: &[
                buffer_entry(0, compute, wgpu::BufferBindingType::Uniform),
                buffer_entry(1, compute, storage(true)),
                buffer_entry(2, compute, storage(true)),
                buffer_entry(3, compute, storage(true)),
                buffer_entry(4, compute, storage(false)),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: compute,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                buffer_entry(6, compute, storage(false)),
                buffer_entry(7, compute, storage(true)),
                buffer_entry(8, compute, storage(true)),
            ],
        });
        let d2 = wgpu::TextureViewDimension::D2;
        let airs_transmittance = lut_texture(
            device,
            "Atmosphere transmittance",
            [TRANSMITTANCE[0], TRANSMITTANCE[1], AIRS],
            wgpu::TextureDimension::D2,
        );
        let airs_multi_scattering = lut_texture(
            device,
            "Atmosphere multiple scattering",
            [MULTI_SCATTERING[0], MULTI_SCATTERING[1], AIRS],
            wgpu::TextureDimension::D2,
        );
        let transmittance = air_layer(&airs_transmittance, 0);
        let multi = air_layer(&airs_multi_scattering, 0);
        // An air's multiple scattering on its way: what the column solve and the
        // first sweep leave the kernel after them.
        let [deep_light, swept_once] =
            ["Atmosphere deep light", "Atmosphere swept light"].map(|label| {
                let size = [MULTI_SCATTERING[0], MULTI_SCATTERING[1], 1];
                lut(device, label, size, wgpu::TextureDimension::D2)
            });
        let airs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sky airs"),
            size: SKY_AIR_BYTES * AIRS as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sky_view = lut(
            device,
            "Atmosphere sky view",
            [SKY_VIEW_SIZE[0], SKY_VIEW_SIZE[1], 1],
            wgpu::TextureDimension::D2,
        );
        let aerial = lut(
            device,
            "Atmosphere aerial perspective",
            [AERIAL; 3],
            wgpu::TextureDimension::D3,
        );
        let aerial_transmittance = lut(
            device,
            "Atmosphere aerial transmittance",
            [AERIAL; 3],
            wgpu::TextureDimension::D3,
        );
        let sky_radiance = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Atmosphere sky radiance"),
                size: wgpu::Extent3d {
                    width: SKY_RADIANCE_SIZE[0],
                    height: SKY_RADIANCE_SIZE[1],
                    depth_or_array_layers: SKY_RADIANCE_SIZE[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: SKY_RADIANCE_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let sky_table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Atmosphere sky table"),
            size: SKY_TABLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let pipeline = |layout: Option<&wgpu::BindGroupLayout>, entry: &str| {
            let groups: Vec<Option<&wgpu::BindGroupLayout>> = match layout {
                Some(layout) => vec![Some(&shared_layout), Some(layout)],
                None => vec![Some(&shared_layout)],
            };
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline_deferred(
                &device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        // Each kernel binds only its own outputs and inputs: a texture may
        // not be written and sampled in one dispatch.
        let kernel = |scope: &'static str,
                      entry: &str,
                      entries: &[(wgpu::BindGroupLayoutEntry, wgpu::BindingResource)],
                      groups: [u32; 3]| {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries: &entries.iter().map(|(e, _)| *e).collect::<Vec<_>>(),
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &layout,
                entries: &entries
                    .iter()
                    .map(|(e, r)| wgpu::BindGroupEntry {
                        binding: e.binding,
                        resource: r.clone(),
                    })
                    .collect::<Vec<_>>(),
            });
            Kernel {
                scope,
                pipeline: pipeline(Some(&layout), entry),
                group: Some(group),
                groups,
                gate: None,
            }
        };
        let view = wgpu::BindingResource::TextureView;
        let gated = |slot: u32, kernel: Kernel| Kernel {
            gate: Some(slot),
            ..kernel
        };
        let plan = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Atmosphere plan"),
            size: SKY_PLAN_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let plan_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Atmosphere plan"),
            entries: &[
                buffer_entry(10, compute, storage(false)),
                buffer_entry(15, compute, storage(false)),
            ],
        });
        let plan_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Atmosphere plan"),
            layout: &plan_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: plan.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: airs.as_entire_binding(),
                },
            ],
        });
        let resolve = pipeline(Some(&plan_layout), "resolve");
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Atmosphere frame"),
            size: SKY_FRAME_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let layers = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sky layers"),
            size: SKY_LAYERS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tables = LightTables {
            sky: &sky_table,
            transmittance: &transmittance,
            multi_scattering: &multi,
            aerial: &aerial,
            aerial_transmittance: &aerial_transmittance,
        };
        let clouds = CloudVolumes::new(device, &frame, &layers, &plan, &sun, tables, clouds);
        // An atmosphere's own tables: the frame's sky's, then the shells'.
        let mut kernels = Vec::new();
        let own: [_; AIRS as usize] = std::array::from_fn(|air| {
            [&airs_transmittance, &airs_multi_scattering].map(|array| air_layer(array, air as u32))
        });
        for (air, [own_transmittance, own_multi]) in (0..AIRS).zip(&own) {
            let slots = match air {
                0 => [SKY_PLAN_TRANSMITTANCE, SKY_PLAN_MULTI_SCATTERING],
                _ => [0, 1].map(|table| SKY_PLAN_SHELLS + 2 * (air - 1) + table),
            };
            let medium = || {
                (
                    buffer_entry(14, compute, storage(true)),
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &airs,
                        offset: SKY_AIR_BYTES * air as u64,
                        size: std::num::NonZeroU64::new(SKY_AIR_BYTES),
                    }),
                )
            };
            kernels.push(gated(
                slots[0],
                kernel(
                    "Atmosphere: transmittance LUT",
                    "transmittance_lut_kernel",
                    &[medium(), (storage_texture(0, d2), view(own_transmittance))],
                    [
                        TRANSMITTANCE[0].div_ceil(8),
                        TRANSMITTANCE[1].div_ceil(8),
                        1,
                    ],
                ),
            ));
            kernels.push(gated(
                slots[1],
                kernel(
                    "Atmosphere: deep light",
                    "deep_light_kernel",
                    &[
                        medium(),
                        (sampled_texture(1, compute, d2), view(own_transmittance)),
                        (storage_texture(2, d2), view(&deep_light)),
                    ],
                    [MULTI_SCATTERING[0].div_ceil(8), 1, 1],
                ),
            ));
            for (held, swept) in [(&deep_light, &swept_once), (&swept_once, own_multi)] {
                kernels.push(gated(
                    slots[1],
                    kernel(
                        "Atmosphere: multi-scattering LUT",
                        "multi_scattering_kernel",
                        &[
                            medium(),
                            (sampled_texture(1, compute, d2), view(own_transmittance)),
                            (storage_texture(2, d2), view(swept)),
                            (sampled_texture(3, compute, d2), view(held)),
                        ],
                        [
                            MULTI_SCATTERING[0].div_ceil(8),
                            MULTI_SCATTERING[1].div_ceil(8),
                            1,
                        ],
                    ),
                ));
            }
        }
        kernels.extend([
            gated(
                SKY_PLAN_SKY_VIEW,
                kernel(
                    "Atmosphere: sky view",
                    "sky_view_kernel",
                    &[
                        (sampled_texture(1, compute, d2), view(&transmittance)),
                        (sampled_texture(3, compute, d2), view(&multi)),
                        (storage_texture(4, d2), view(&sky_view)),
                    ],
                    [
                        SKY_VIEW_SIZE[0].div_ceil(8),
                        SKY_VIEW_SIZE[1].div_ceil(8),
                        1,
                    ],
                ),
            ),
            kernel(
                "Atmosphere: aerial perspective",
                "aerial_kernel",
                &[
                    (sampled_texture(1, compute, d2), view(&transmittance)),
                    (sampled_texture(3, compute, d2), view(&multi)),
                    (
                        storage_texture(6, wgpu::TextureViewDimension::D3),
                        view(&aerial),
                    ),
                    (
                        storage_texture(11, wgpu::TextureViewDimension::D3),
                        view(&aerial_transmittance),
                    ),
                    // The clouds' shadow over each step's sun light (last
                    // frame's map; its frame says when there is none).
                    (
                        buffer_entry(12, compute, storage(true)),
                        sun.frame.as_entire_binding(),
                    ),
                    (sampled_texture(13, compute, d2), view(&sun.map)),
                ],
                // A workgroup a column.
                [AERIAL, AERIAL, 1],
            ),
            gated(
                SKY_PLAN_IRRADIANCE,
                kernel(
                    "Atmosphere: irradiance",
                    "irradiance_kernel",
                    &[(sampled_texture(5, compute, d2), view(&sky_view))],
                    [1, 1, 1],
                ),
            ),
            gated(
                SKY_PLAN_SKY_RADIANCE,
                kernel(
                    "Atmosphere: sky radiance",
                    "sky_radiance_kernel",
                    &[
                        (sampled_texture(1, compute, d2), view(&transmittance)),
                        (sampled_texture(3, compute, d2), view(&multi)),
                        (
                            storage_texture(8, wgpu::TextureViewDimension::D3),
                            view(&sky_radiance),
                        ),
                    ],
                    [
                        SKY_RADIANCE_SIZE[0].div_ceil(8),
                        SKY_RADIANCE_SIZE[1].div_ceil(8),
                        SKY_RADIANCE_SIZE[2],
                    ],
                ),
            ),
            // After the radiance table: the irradiance is its integral.
            gated(
                SKY_PLAN_SKY_TABLE,
                kernel(
                    "Atmosphere: sky table",
                    "sky_table_kernel",
                    &[
                        (
                            sampled_texture(9, compute, wgpu::TextureViewDimension::D3),
                            view(&sky_radiance),
                        ),
                        (
                            buffer_entry(7, compute, storage(false)),
                            sky_table.as_entire_binding(),
                        ),
                    ],
                    [SKY_TABLE_ENTRIES as u32, 1, 1],
                ),
            ),
        ]);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Atmosphere resolve"),
            size: std::mem::size_of::<ResolveUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Bound while a scene has no atmosphere rows or directional lights yet.
        let no_rows = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Atmosphere no rows"),
            // A `DirectionalLights` row's size covers every binding.
            size: std::mem::size_of::<helio_light_api::DirectionalLights>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Atmosphere LUT"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let (decls, io) = AtmospherePorts::declared(Vec::new());
        Self {
            decls,
            io,
            shared_layout,
            shared_group: None,
            shared_key: None,
            resolve,
            kernels,
            frame,
            layers,
            uniform,
            no_rows,
            sampler,
            airs,
            airs_transmittance: air_layers(&airs_transmittance),
            airs_multi_scattering: air_layers(&airs_multi_scattering),
            transmittance,
            multi_scattering: multi,
            sky_view,
            aerial,
            aerial_transmittance,
            sky_table,
            sky_radiance,
            rows: helio_core::SceneBufferLiveness::with_row_predicate(|row| {
                // `enabled` is the last word.
                row.len() >= 112 && row[108..112].iter().any(|&b| b != 0)
            }),
            active: false,
            xr_mode: false,
            plan,
            plan_group,
            clouds,
            sun,
        }
    }

    /// Whether the clouds round the eye are measured into the sky's light
    /// (the sky's `clouds_in_sky_light`).
    pub fn with_sky_light(mut self, on: bool) -> Self {
        self.clouds.light_the_sky(on);
        self
    }

    /// The groups of the gated dispatches, by plan slot, then the planet
    /// weather's slice: what `resolve` writes as indirect arguments when the
    /// atmosphere's row changed.
    fn plan_groups(&self) -> [[u32; 4]; 8] {
        let mut groups = [[0u32; 4]; 8];
        for kernel in &self.kernels {
            // The shells' tables are the frame's sky's, of other media.
            if let Some(slot) = kernel.gate.filter(|slot| *slot < SKY_PLAN_SHELLS) {
                // The kernels of one slot get as many as the largest asks for.
                for (most, asked) in groups[slot as usize].iter_mut().zip(kernel.groups) {
                    *most = (*most).max(asked);
                }
            }
        }
        let (whole, slice) = self.clouds.weather_groups();
        groups[SKY_PLAN_WEATHER as usize] = [whole[0], whole[1], whole[2], 0];
        groups[7] = [slice[0], slice[1], slice[2], 0];
        groups
    }
}

impl RenderPass for AtmospherePass {
    fn set_frame_inputs(&mut self, inputs: &helio_core::RenderFrameInputs<'_>) {
        self.xr_mode = inputs.xr_mode;
    }

    fn name(&self) -> &'static str {
        "Atmosphere"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rows = ctx.rows(self.io.atmospheres);
        self.rows.update(ctx.device, ctx.queue, rows.as_ref());
        let active = rows
            .as_ref()
            .is_some_and(|handle| self.rows.maybe_live(handle));
        if !active && self.active {
            // Consumers read "no atmosphere" from the frame, and no clouds'
            // shadow.
            ctx.write_buffer(&self.frame, 0, &[0u8; 16]);
            ctx.write_buffer(&self.sun.frame, 0, &[0u8; 16]);
        }
        if active {
            let map = self.io.weather_map.map(|port| ctx.rows(port));
            self.clouds
                .prepare(ctx, ctx.rows(self.io.cloud_state).as_ref(), map);
        }
        self.active = active;
        let origin = ctx.world_origin;
        let hi = origin.as_vec3();
        let lo = (origin - hi.as_dvec3()).as_vec3();
        let uniform = ResolveUniform {
            origin_hi: hi.extend(0.0).to_array(),
            origin_lo: lo.extend(0.0).to_array(),
            clock: [ctx.time_delta, f32::from(self.xr_mode), 0.0, 0.0],
            row_words: [
                (std::mem::size_of::<AtmosphereRow>() / 4) as u32,
                HASHED_ROW_WORDS as u32,
                0,
                0,
            ],
            groups: self.plan_groups(),
        };
        ctx.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.active {
            return Ok(());
        }
        let rows = |port| {
            ctx.rows(port)
                .map_or_else(|| self.no_rows.clone(), |h| h.buffer.clone())
        };
        let atmospheres = rows(self.io.atmospheres);
        let directional = rows(self.io.lights);
        let wind = ctx.buffer(self.io.wind);
        let key = [&atmospheres, &directional, &wind, ctx.camera].map(Clone::clone);
        if self.shared_key.as_ref() != Some(&key) {
            self.shared_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Atmosphere shared"),
                layout: &self.shared_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: atmospheres.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: directional.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.frame.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.layers.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: atmospheres.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wind.as_entire_binding(),
                    },
                ],
            }));
            self.shared_key = Some(key);
        }
        let scopes_on = ctx.gpu_scopes_enabled();
        let mut cmds = ctx.graphics_cmds();
        // The atmospheres' parameters come only from their rows (`resolve`
        // finds the ones in sight and, on the GPU, whether their words
        // changed since the last frame), so the tables built from them alone
        // are dispatched with zero groups unless they did.
        let shared = self.shared_group.as_ref();
        let (resolve, kernels, clouds, xr_mode) =
            (&self.resolve, &self.kernels, &mut self.clouds, self.xr_mode);
        let (plan, plan_group) = (&self.plan, &self.plan_group);
        let mut record = |steps: &mut Steps<'_, '_>| {
            steps.step("Atmosphere: resolve", |pass| {
                pass.set_bind_group(0, shared, &[]);
                pass.set_pipeline(resolve);
                pass.set_bind_group(1, Some(plan_group), &[]);
                pass.dispatch_workgroups(1, 1, 1);
            });
            for kernel in kernels {
                steps.step(kernel.scope, |pass| {
                    pass.set_bind_group(0, shared, &[]);
                    pass.set_pipeline(&kernel.pipeline);
                    pass.set_bind_group(1, kernel.group.as_ref(), &[]);
                    match kernel.gate {
                        Some(slot) => {
                            pass.dispatch_workgroups_indirect(plan, plan_args_offset(slot))
                        }
                        None => pass.dispatch_workgroups(
                            kernel.groups[0],
                            kernel.groups[1],
                            kernel.groups[2],
                        ),
                    }
                });
            }
            // In XR the sky-view LUT provides the baked cloudless sky. Avoid
            // generating cloud weather, shadows and volumes for each eye.
            if !xr_mode {
                clouds.record(steps);
            }
        };
        if scopes_on {
            let mut scope =
                |cmds: &mut helio_core::CommandRecorder<'_>, name: &'static str, begin: bool| {
                    if begin {
                        ctx.begin_gpu_scope(cmds, name);
                    } else {
                        ctx.end_gpu_scope(cmds, name);
                    }
                };
            record(&mut Steps::scoped(&mut cmds, &mut scope));
        } else {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Atmosphere"),
                timestamp_writes: None,
            });
            record(&mut Steps::fused(&mut pass));
        }
        if !xr_mode {
            self.clouds.resolve_sky_light(&mut cmds, &self.frame);
        }
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.io.frame, &self.frame);
        ports.publish_buffer(self.io.layers, &self.layers);
        ports.publish_buffer(self.io.table, &self.sky_table);
        ports.publish_buffer(self.io.airs, &self.airs);
        for (port, view) in [
            (self.io.airs_transmittance, &self.airs_transmittance),
            (self.io.airs_multi_scattering, &self.airs_multi_scattering),
            (self.io.transmittance, &self.transmittance),
            (self.io.multi_scattering, &self.multi_scattering),
            (self.io.sky_view, &self.sky_view),
            (self.io.radiance, &self.sky_radiance),
            (self.io.aerial, &self.aerial),
            (self.io.aerial_transmittance, &self.aerial_transmittance),
        ] {
            ports.publish_view(port, view);
        }
        ports.publish(self.io.active, self.active);
        self.clouds.publish(&self.io.volumes, ports);
    }
}

/// Composites the atmosphere over the lit scene in place (`pre_aa`): the
/// sky and the sun where no geometry is, aerial perspective where it is.
/// Draws nothing without an atmosphere.
pub struct AtmosphereCompositePass {
    decls: Vec<PortDecl>,
    io: AtmosphereCompositePorts,
    /// The single draw: `dst * alpha + src`, the air's transmittance one
    /// grey number (the mean of its channels).
    pipeline: helio_core::shader::DeferredRender,
    /// The colour path (`sky.aerial_colour_transmittance`): the scene scaled
    /// by the air's transmittance per channel, then the light added. `None`:
    /// the single grey draw.
    colour: Option<ColourComposite>,
    /// The same draws for another atmosphere in sight, over its disk.
    shell: helio_core::shader::DeferredRender,
    shell_colour: Option<ColourComposite>,
    /// The light of lightning on the clouds, then its bolts.
    flashes: [helio_core::shader::DeferredRender; 2],
    /// A flash that is none, bound while no game says of any.
    no_flashes: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    shell_layout: wgpu::BindGroupLayout,
    /// The shells' tables, one group each, and the arrays they are layers of.
    shells: Option<([wgpu::TextureView; 2], Vec<wgpu::BindGroup>)>,
    sampler: wgpu::Sampler,
    /// Its bind groups: one per set of inputs (the cloud trace's alternate
    /// frame to frame), kept while they are bound.
    cache: helio_core::gpu_cache::GpuCache,
    /// A 1x1 zero texture: no clouds (no opacity, no light), bound while no
    /// cloud pass publishes any.
    no_clouds: wgpu::TextureView,
    moon_rgba: Vec<u8>,
    moon_size: [u32; 2],
    moon_texture: Option<wgpu::Texture>,
    moon_view: Option<wgpu::TextureView>,
    /// Repeats around the horizon (u), clamps at the poles (v), trilinear.
    sky_sampler: wgpu::Sampler,
    sky_textures: crate::sky_texture::SkyTextureCache,
    /// The last composite bound a black sky because its panorama was still
    /// decoding.
    awaiting_sky: bool,
}

/// The colour path's two draws, both plain blending (no device feature):
/// `dst * src` with the air's transmittance per channel, then `dst + src`
/// with what the air adds (the sky where nothing was drawn).
struct ColourComposite {
    attenuate: helio_core::shader::DeferredRender,
    add: helio_core::shader::DeferredRender,
}

/// Vertices of a flash's bolt: a square for each of its pieces (`vs_bolt`).
const BOLT_CORNERS: u32 = 6 * (96 + 6 * 24);
/// Rows of flashes that are drawn at most.
const MOST_FLASH_ROWS: u64 = crate::scene_rows::SKIES as u64 * crate::flashes::MOST as u64;

impl AtmosphereCompositePass {
    /// The composite; `colour` scales the scene by the air's transmittance
    /// per channel (two draws) instead of their mean (one draw).
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, colour: bool) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Atmosphere composite",
            helio_core::include_wgsl!("shaders/atmosphere_composite.wgsl"),
            &[
                SKY_SNIPPET,
                helio_frame_api::sampling::HASH_SNIPPET,
                SKY_LAYERS_SNIPPET,
            ],
        );
        let fragment = wgpu::ShaderStages::FRAGMENT;
        // What places a shell on the screen.
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Atmosphere composite"),
            entries: &[
                buffer_entry(0, both, read_only),
                buffer_entry(1, both, read_only),
                sampled_texture(2, fragment, wgpu::TextureViewDimension::D2),
                sampled_texture(3, fragment, wgpu::TextureViewDimension::D2),
                sampled_texture(4, fragment, wgpu::TextureViewDimension::D3),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: both,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture(7, fragment, wgpu::TextureViewDimension::D2),
                sampled_texture(8, fragment, wgpu::TextureViewDimension::D2),
                // The clouds' depths: Rg32Float, loaded.
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: fragment,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                sampled_texture(10, fragment, wgpu::TextureViewDimension::D2),
                // The sky texture layer and its wrapping sampler.
                sampled_texture(11, fragment, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                buffer_entry(13, fragment, read_only),
                sampled_texture(14, fragment, wgpu::TextureViewDimension::D3),
                buffer_entry(15, both, read_only),
                buffer_entry(16, wgpu::ShaderStages::VERTEX, read_only),
            ],
        });
        let shell_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Atmosphere shell"),
            entries: &[
                sampled_texture(0, fragment, wgpu::TextureViewDimension::D2),
                sampled_texture(1, fragment, wgpu::TextureViewDimension::D2),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Atmosphere composite"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shell_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Atmosphere shell"),
                bind_group_layouts: &[Some(&layout), Some(&shell_layout)],
                immediate_size: 0,
            });
        // Every draw: the fullscreen triangle or a shell's square, its
        // fragment entry and the colour blend; the alpha channel is kept.
        let pipeline_of = |label: &'static str,
                           (layout, vertex, topology): (
            &wgpu::PipelineLayout,
            &'static str,
            wgpu::PrimitiveTopology,
        ),
                           entry: &'static str,
                           color: wgpu::BlendComponent| {
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(vertex),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(wgpu::BlendState {
                                color,
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::Zero,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let screen = (
            &pipeline_layout,
            "vs_fullscreen",
            wgpu::PrimitiveTopology::TriangleList,
        );
        let disk = (
            &shell_pipeline_layout,
            "vs_shell",
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let blend = |src_factor, dst_factor| wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        use wgpu::BlendFactor::{One, Src, SrcAlpha, Zero};
        // dst * alpha + src: alpha 0 replaces (sky), alpha T attenuates.
        let pipeline = pipeline_of(
            "Atmosphere composite",
            screen,
            "fs_composite",
            blend(One, SrcAlpha),
        );
        let shell = pipeline_of("Atmosphere shell", disk, "fs_shell", blend(One, SrcAlpha));
        let flashes = [
            (screen.0, "vs_flash", screen.2, "fs_flash"),
            (screen.0, "vs_bolt", screen.2, "fs_bolt"),
        ]
        .map(|(layout, vertex, topology, fragment)| {
            pipeline_of(
                "Lightning",
                (layout, vertex, topology),
                fragment,
                blend(One, One),
            )
        });
        // dst * src: the scene scaled per channel (0 where the sky goes);
        // dst + src: the air's light, the sky where nothing was drawn.
        let shell_colour = colour.then(|| ColourComposite {
            attenuate: pipeline_of(
                "Atmosphere shell: transmittance",
                disk,
                "fs_shell_attenuate",
                blend(Zero, Src),
            ),
            add: pipeline_of(
                "Atmosphere shell: in-scattering",
                disk,
                "fs_shell_add",
                blend(One, One),
            ),
        });
        let colour = colour.then(|| ColourComposite {
            attenuate: pipeline_of(
                "Atmosphere composite: transmittance",
                screen,
                "fs_attenuate",
                blend(Zero, Src),
            ),
            add: pipeline_of(
                "Atmosphere composite: in-scattering",
                screen,
                "fs_composite_add",
                blend(One, One),
            ),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Atmosphere composite"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let no_clouds = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("No clouds"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let moon =
            image::load_from_memory(include_bytes!("../assets/solarsystemscope_moon_2k.jpg"))
                .expect("bundled CC BY moon albedo texture must decode")
                .to_rgba8();
        let moon_size = [moon.width(), moon.height()];
        let (decls, io) = AtmosphereCompositePorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline,
            colour,
            shell,
            shell_colour,
            flashes,
            no_flashes: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("No lightning"),
                size: std::mem::size_of::<crate::flashes::FlashRow>() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            layout,
            shell_layout,
            shells: None,
            sampler,
            cache: helio_core::gpu_cache::GpuCache::new(),
            no_clouds,
            moon_rgba: moon.into_raw(),
            moon_size,
            moon_texture: None,
            moon_view: None,
            sky_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Sky texture"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            sky_textures: crate::sky_texture::SkyTextureCache::new(device),
            awaiting_sky: false,
        }
    }
}

impl RenderPass for AtmosphereCompositePass {
    fn name(&self) -> &'static str {
        "AtmosphereComposite"
    }

    fn needs_frame(&self) -> bool {
        self.awaiting_sky
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &helio_core::DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if !ctx.try_value(self.io.active).is_some_and(|a| *a) {
            return None;
        }
        let target = ctx.ports.view(self.io.color);
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Atmosphere composite"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // A frame without an atmosphere waits for no panorama.
        self.awaiting_sky = false;
        if !ctx.try_value(self.io.active).is_some_and(|a| *a) {
            return Ok(());
        }
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        let (frame, layers, transmittance, multi_scattering, sky_view, aerial, depth) = &(
            ctx.buffer(self.io.frame),
            ctx.buffer(self.io.layers),
            ctx.view(self.io.transmittance),
            ctx.view(self.io.multi_scattering),
            ctx.view(self.io.sky_view),
            ctx.view(self.io.aerial),
            ctx.view(self.io.depth),
        );
        let airs = &ctx.buffer(self.io.airs);
        let flashes = ctx.rows(self.io.flashes);
        let flashes = flashes.as_ref().map_or(&self.no_flashes, |h| &h.buffer);
        let (airs_transmittance, airs_multi_scattering) = &(
            ctx.view(self.io.airs_transmittance),
            ctx.view(self.io.airs_multi_scattering),
        );
        let aerial_transmittance = ctx.try_view(self.io.aerial_transmittance);
        let colour_ready = aerial_transmittance.is_some();
        let clouds = &ctx
            .try_view(self.io.clouds)
            .unwrap_or_else(|| self.no_clouds.clone());
        let cloud_depth = &ctx
            .try_view(self.io.cloud_depth)
            .unwrap_or_else(|| self.no_clouds.clone());
        if self.moon_texture.is_none() {
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Solar System Scope moon color (CC BY 4.0)"),
                size: wgpu::Extent3d {
                    width: self.moon_size[0],
                    height: self.moon_size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.moon_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.moon_size[0] * 4),
                    rows_per_image: Some(self.moon_size[1]),
                },
                wgpu::Extent3d {
                    width: self.moon_size[0],
                    height: self.moon_size[1],
                    depth_or_array_layers: 1,
                },
            );
            self.moon_view = Some(texture.create_view(&Default::default()));
            self.moon_texture = Some(texture);
        }
        let moon = self.moon_view.as_ref().expect("moon texture initialized");
        // The components publish what they want when they derive their rows;
        // a texture still loading binds black.
        let panorama = self
            .sky_textures
            .view(ctx.device, ctx.queue, crate::sky_texture::requested())
            .clone();
        self.awaiting_sky = self.sky_textures.loading();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Atmosphere composite"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: frame.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(transmittance),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(sky_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(aerial),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(multi_scattering),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(clouds),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(cloud_depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(moon),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&panorama),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::Sampler(&self.sky_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: layers.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(
                            aerial_transmittance.as_ref().unwrap_or(aerial),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: airs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: flashes.as_entire_binding(),
                    },
                ],
            },
        );
        self.cache.end_frame();
        pass.set_bind_group(0, Some(&group), &[]);
        // One draw, or two for the air's transmittance per channel: scale,
        // then add.
        let (whole, shell) = match (&self.colour, &self.shell_colour) {
            (Some(whole), Some(shell)) if colour_ready => (
                vec![&whole.attenuate, &whole.add],
                vec![&shell.attenuate, &shell.add],
            ),
            _ => (vec![&self.pipeline], vec![&self.shell]),
        };
        for pipeline in whole {
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
        }
        // The other atmospheres in sight over it, farthest first: nothing
        // where the frame has fewer (`vs_shell`).
        let arrays = [airs_transmittance, airs_multi_scattering];
        if !matches!(&self.shells, Some((of, _)) if of.each_ref() == arrays) {
            let groups = (1..AIRS).map(|air| {
                let layers = arrays.map(|array| air_layer(array.texture(), air));
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Atmosphere shell"),
                    layout: &self.shell_layout,
                    entries: &[0, 1].map(|binding| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: wgpu::BindingResource::TextureView(&layers[binding]),
                    }),
                })
            });
            self.shells = Some((arrays.map(Clone::clone), groups.collect()));
        }
        let (_, groups) = self.shells.as_ref().expect("just built");
        for (air, group) in (1u32..).zip(groups) {
            pass.set_bind_group(1, Some(group), &[]);
            for pipeline in &shell {
                pass.set_pipeline(pipeline);
                pass.draw(0..4, air..air + 1);
            }
        }
        // Lightning: a row without light draws nothing.
        let each = std::mem::size_of::<crate::flashes::FlashRow>() as u64;
        let rows = (flashes.size() / each).min(MOST_FLASH_ROWS) as u32;
        for (pipeline, corners) in self.flashes.iter().zip([3, BOLT_CORNERS]) {
            pass.set_pipeline(pipeline);
            pass.draw(0..corners, 0..rows);
        }
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.cache.clear();
    }
}
