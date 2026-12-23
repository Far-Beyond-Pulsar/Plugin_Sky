//! Physically based atmosphere (Hillaire 2020, "A Scalable and Production
//! Ready Sky and Atmosphere Rendering Technique"), for any scene: a flat
//! world (the ground at the world origin) or a planet (its centre anywhere).
//!
//! An [`AtmosphereRow`] row describes the air: planet and atmosphere
//! radii, Rayleigh and Mie scattering, Mie and ozone absorption, ground
//! albedo. The scene's first directional light is its sun. Without a row
//! there is no atmosphere (space, a moon).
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
//! their shadow along the sun (`cloud_shadow_map`, `cloud_shadow_frame`).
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
use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use pulsar_scenedb::gpu::BufferKey;

use crate::clouds::{
    CloudVolumes, ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH, ATMOSPHERE_CLOUD_DETAIL,
    ATMOSPHERE_CLOUD_PLANET_WEATHER, ATMOSPHERE_CLOUD_SHAPE, ATMOSPHERE_CLOUD_WEATHER,
    CLOUD_SHADOW_FRAME, CLOUD_SHADOW_MAP,
};
use crate::steps::Steps;

pub use helio_frame_api::lighting::sky::{
    SKY_FRAME, SKY_FRAME_BYTES, SKY_MARKER, SKY_RADIANCE, SKY_RADIANCE_FORMAT, SKY_RADIANCE_MARKER,
    SKY_RADIANCE_SIZE, SKY_RADIANCE_SNIPPET, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_BYTES,
    SKY_AERIAL, SKY_AERIAL_TRANSMITTANCE, SKY_TABLE_ENTRIES, SKY_TABLE_MARKER, SKY_TABLE_SNIPPET, SKY_VIEW, SKY_VIEW_SIZE,
};
/// Graph key of the sky's own layers (`SkyLayersFrame` in
/// `shaders/sky_layers.wgsl`): its clouds, the planet's weather, its night
/// sky and panorama, and where the wind has carried the clouds. Resolved
/// with the frame's sky ([`SKY_FRAME`]) from the same row; read only by the
/// sky's passes.
pub const SKY_LAYERS: &str = "sky_layers";
/// Bytes of `SkyLayersFrame`: the row's layers, five wind offsets, the
/// night, then the night sky's and the panorama's turns.
pub const SKY_LAYERS_BYTES: u64 = SKY_LAYERS_PARAMS_BYTES + 6 * 16 + 2 * 48;
/// Bytes of the row's layers (`SkyLayers`): what follows the frame's medium
/// in an [`AtmosphereRow`].
pub const SKY_LAYERS_PARAMS_BYTES: u64 = 272;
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
pub const LUT_SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    SKY_SNIPPET,
    SKY_LAYERS_SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    // The clouds' shadow along the sun, for the aerial kernel.
    helio_frame_api::lighting::sun_transmittance::SNIPPET,
];
const _: () = assert!(
    std::mem::size_of::<AtmosphereRow>() as u64 == SKY_MEDIUM_BYTES + SKY_LAYERS_PARAMS_BYTES
);

pub const ATMOSPHERE_TRANSMITTANCE: &str = "atmosphere_transmittance";
pub const ATMOSPHERE_MULTI_SCATTERING: &str = "atmosphere_multi_scattering";

/// How shooting stars are drawn ([`AtmosphereRow::shooting_star_style`]).
pub mod shooting_star_style {
    /// A bright meteor, far brighter than the stars, with a thin train.
    pub const METEOR: u32 = 0;
    /// One of the night's stars with an optional flare, train and afterglow.
    pub const STAR: u32 = 1;
}

/// Where an atmosphere's planet is.
pub mod placement {
    /// The ground is at the world origin; the planet's centre is straight
    /// below it. For flat worlds.
    pub const GROUND_AT_ORIGIN: u32 = 0;
    /// The planet's centre is at `AtmosphereRow::center` (world
    /// metres). For planets.
    pub const CENTER: u32 = 1;
}

/// The air around a planet (or above a flat world). Coefficients are per
/// kilometre, heights and radii in kilometres. The first enabled row is
/// used.
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct AtmosphereRow {
    /// Planet centre in world metres (with [`placement::CENTER`]). Planet
    /// centres are world anchors: unlike the other positions in pass rows,
    /// which are in the frame's space, the pass rebases them by the frame's
    /// world origin.
    pub center: [f32; 3],
    /// [`placement`].
    pub placement: u32,
    pub rayleigh_scattering: [f32; 3],
    pub rayleigh_scale_height: f32,
    pub mie_scattering: [f32; 3],
    pub mie_scale_height: f32,
    pub mie_absorption: [f32; 3],
    /// Mie phase asymmetry (forward scattering, the haze around the sun).
    pub mie_g: f32,
    pub ozone_absorption: [f32; 3],
    /// Height of the ozone layer's peak.
    pub ozone_center: f32,
    /// Diffuse reflectance of the ground, for light it bounces into the air.
    pub ground_albedo: [f32; 3],
    /// Thickness of the ozone layer (a tent around its peak).
    pub ozone_width: f32,
    /// Planet radius.
    pub bottom_radius: f32,
    /// Radius of the top of the atmosphere.
    pub top_radius: f32,
    /// Angular radius of the sun's disk (radians).
    pub sun_angular_radius: f32,
    /// Non-zero to use this atmosphere.
    pub enabled: u32,
    /// Bottom of the cloud layer above the surface (km).
    pub cloud_bottom: f32,
    /// Top of the cloud layer above the surface (km).
    pub cloud_top: f32,
    /// The planet's mean share of sky the clouds cover: 0 clear, 1
    /// overcast. The weather varies it from region to region.
    pub cloud_coverage: f32,
    /// The clouds' mean form: 0 flat stratus low in the layer, 1 cumulus
    /// towering through it. The weather's regimes vary it.
    pub cloud_type: f32,
    /// Extinction inside a cloud at full density (per km).
    pub cloud_extinction: f32,
    /// Size of the finest weather: the groups cumulus gather in (km).
    pub cloud_weather_scale: f32,
    /// Size of the clouds' billows (km).
    pub cloud_shape_scale: f32,
    /// Size of the wisps that erode their edges (km).
    pub cloud_detail_scale: f32,
    /// Wind carrying the clouds (world m/s).
    pub cloud_wind: [f32; 3],
    /// Non-zero to draw the clouds.
    pub clouds_enabled: u32,
    /// Share of the light a cloud scatters rather than absorbs, per channel.
    pub cloud_albedo: [f32; 3],
    /// How far the detail erodes the clouds' edges (0..1).
    pub cloud_erosion: f32,
    /// The planet's axis (world direction) the circulation's latitudes
    /// are measured from.
    pub cloud_pole: [f32; 3],
    /// How strongly the circulation bands the cover by latitude (0..1).
    pub cloud_circulation: f32,
    /// Circulation cells from the equator to each pole (Earth's three:
    /// Hadley, Ferrel, polar).
    pub cloud_circulation_cells: f32,
    /// Size of the weather systems: cyclones, fronts and highs (km).
    pub cloud_synoptic_scale: f32,
    /// How deep and frequent the cyclones are (0..1).
    pub cloud_storminess: f32,
    /// Size of the mesoscale cells and clusters (km).
    pub cloud_mesoscale_scale: f32,
    /// How much high cirrus the weather brings (0..1).
    pub cloud_cirrus: f32,
    /// Height of the cirrus sheet above the surface (km).
    pub cloud_cirrus_height: f32,
    /// How fast the weather evolves: 0 still, 1 real time, more a time
    /// lapse.
    pub cloud_evolution: f32,
    /// Which weather: each seed lays out other systems.
    pub cloud_seed: u32,
    /// How the clouds are drawn: 0 smooth volumes, otherwise voxels of this
    /// side (km), each cell filled or empty ([`CloudRepresentation`]).
    pub cloud_voxel_size: f32,
    /// The density (0..1) a voxel cell is filled from.
    pub cloud_voxel_fill: f32,
    /// The night sky's light on the clouds: the linear radiance of the
    /// airglow and starlight that fills them (irradiance over pi, the sky
    /// table's unit), cool-tinted ([`night::CLOUD_FILL_TINT`]) and scaled by
    /// how dark the lights leave the sky ([`night::darkness`]). Without it a
    /// cloud the moon does not reach is black.
    pub night_cloud_light: f32,
    /// The stops (EV) by which a celestial body (a directional light with an
    /// emitter disk: the moon) lights the clouds brighter in the dark than its
    /// authored light does, for the eye adapted to the night ([`night`]);
    /// 0 leaves it as authored, and in daylight it is always so.
    pub cloud_moon_boost: f32,
    /// Night sky appears when the directional light is below the horizon.
    pub night_sky_enabled: u32,
    /// Approximate star count over the full celestial sphere.
    pub star_count: f32,
    pub star_brightness: f32,
    /// Fraction of stars that twinkle (0..1).
    pub star_twinkle_fraction: f32,
    pub star_twinkle_speed: f32,
    pub star_seed: u32,
    pub shooting_stars_enabled: u32,
    /// Shooting stars per minute across the visible sky.
    pub shooting_star_rate: f32,
    pub shooting_star_speed: f32,
    pub shooting_star_length: f32,
    /// The sky texture layer ([`crate::sky_texture::source`]): 0 none, a
    /// preset, or a user file. Independent of `night_sky_enabled`.
    pub sky_texture_source: u32,
    /// Radiance multiplier of the panorama (linear light).
    pub sky_texture_intensity: f32,
    /// How much of the panorama is added over the atmosphere (0..1).
    pub sky_texture_opacity: f32,
    /// Orientation of the panorama in the night sky (radians): yaw about Y,
    /// then pitch about X, then roll about Z.
    pub sky_texture_yaw: f32,
    pub sky_texture_pitch: f32,
    pub sky_texture_roll: f32,
    /// Aerial perspective's density over the air's own, less one (0: the
    /// air as it is; zeroed rows are unchanged).
    pub aerial_extra_density: f32,
    pub aerial_pad0: f32,
    pub aerial_pad1: f32,
    pub aerial_pad2: f32,
    /// One-based scene light-list row (`row + 1`) of the directional light
    /// this atmosphere uses as its sky/cloud sun (`0` = brightest default).
    pub sun_light: u32,
    /// How the night sky (stars, shooting stars and panorama together) is
    /// turned in the world (radians): yaw about Y, then pitch about X, then
    /// roll about Z. The row's last words, outside the hash that rebuilds
    /// the atmosphere's tables ([`HASHED_ROW_WORDS`]).
    pub sky_yaw: f32,
    pub sky_pitch: f32,
    pub sky_roll: f32,
    // What follows only the composite reads, so it is outside the hash too.
    /// [`shooting_star_style`] (0, a zeroed row: the meteor).
    pub shooting_star_style: u32,
    /// [`shooting_star_style::STAR`] only: extra light the head adds at its
    /// burn peak, in its own star brightness (0: the head is only a star).
    pub shooting_star_flare: f32,
    /// Star style only: the train's brightness next to the head, relative to
    /// it (0: none).
    pub shooting_star_trail: f32,
    /// Star style only: seconds (at speed 1) the train keeps glowing after the
    /// head is gone (0: it goes with the head).
    pub shooting_star_afterglow: f32,
    /// Star style only: how white-hot the flare and train are, 0 (the star's
    /// own colour)..1.
    pub shooting_star_heat: f32,
    /// Non-zero: faint lines join the stars into figures.
    pub constellation_lines_enabled: u32,
    /// The lines' brightness, relative to `star_brightness`.
    pub constellation_brightness: f32,
    /// How far the lines reach, in star spacings (their falloff).
    pub constellation_reach: f32,
    /// How strongly bright pairs win over faint ones (0: all alike).
    pub constellation_selectivity: f32,
    pub night_pad0: f32,
    pub night_pad1: f32,
    pub night_pad2: f32,
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for AtmosphereRow {}

/// The buffer the renderer reads [`AtmosphereRow`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const ATMOSPHERES: helio_core::BufferContract<AtmosphereRow> =
    helio_core::BufferContract::new("atmospheres");

const _: () = assert!(std::mem::size_of::<AtmosphereRow>() == 384);

/// The row's words `resolve` hashes to know whether the tables built from it
/// still hold: all but how the night sky is turned and what follows it (the
/// shooting stars' style and the constellation lines), which nothing but the
/// composite reads, so changing them every frame rebuilds nothing.
pub const HASHED_ROW_WORDS: usize = std::mem::offset_of!(AtmosphereRow, sky_yaw) / 4;

impl Default for AtmosphereRow {
    fn default() -> Self {
        Self::earth()
    }
}

impl AtmosphereRow {
    /// Earth's atmosphere (Hillaire 2020's reference values), the ground at
    /// the world origin.
    pub fn earth() -> Self {
        Self {
            center: [0.0; 3],
            placement: placement::GROUND_AT_ORIGIN,
            rayleigh_scattering: [5.802e-3, 13.558e-3, 33.1e-3],
            rayleigh_scale_height: 8.0,
            mie_scattering: [3.996e-3; 3],
            mie_scale_height: 1.2,
            mie_absorption: [0.404e-3; 3], // extinction 4.4e-3 minus scattering 3.996e-3
            mie_g: 0.8,
            ozone_absorption: [0.65e-3, 1.881e-3, 0.085e-3],
            ozone_center: 25.0,
            ozone_width: 30.0,
            ground_albedo: [0.3; 3],
            bottom_radius: 6360.0,
            top_radius: 6460.0,
            sun_angular_radius: 0.004675,
            enabled: 1,
            night_sky_enabled: 1,
            night_cloud_light: crate::night::DEFAULT_CLOUD_LIGHT,
            cloud_moon_boost: crate::night::DEFAULT_MOON_BOOST,
            star_count: 1800.0,
            star_brightness: 2.0,
            star_twinkle_fraction: 0.16,
            star_twinkle_speed: 1.3,
            star_seed: 47,
            shooting_stars_enabled: 1,
            shooting_star_rate: 0.12,
            shooting_star_speed: 1.0,
            shooting_star_length: 0.06,
            sky_texture_source: 0,
            sky_texture_intensity: 10.0,
            sky_texture_opacity: 1.0,
            sky_texture_yaw: 0.0,
            sky_texture_pitch: 0.0,
            sky_texture_roll: 0.0,
            shooting_star_style: shooting_star_style::METEOR,
            shooting_star_flare: 3.0,
            shooting_star_trail: 0.6,
            shooting_star_afterglow: 0.4,
            shooting_star_heat: 0.5,
            constellation_lines_enabled: 0,
            constellation_brightness: 0.06,
            constellation_reach: 1.0,
            constellation_selectivity: 1.5,
            ..Self::clear()
        }
    }

    /// The cloud fields of a sky without clouds ([`CloudLayer::cumulus`]'s
    /// shape, disabled); every other field zero.
    fn clear() -> Self {
        let mut row = Self::zeroed();
        CloudLayer::cumulus().write(&mut row);
        row.clouds_enabled = 0;
        row
    }

    /// This atmosphere with `clouds` (enabled).
    pub fn with_clouds(mut self, clouds: CloudLayer) -> Self {
        clouds.write(&mut self);
        self
    }

    /// This atmosphere paired with the directional light at `row` (`None`
    /// selects the brightest directional light automatically).
    pub fn with_sun_light(mut self, row: Option<u32>) -> Self {
        self.sun_light = row.map_or(0, |r| r + 1);
        self
    }

    /// The cloud layer this row describes, if it draws one.
    pub fn clouds(&self) -> Option<CloudLayer> {
        (self.clouds_enabled != 0).then(|| CloudLayer {
            bottom_km: self.cloud_bottom,
            top_km: self.cloud_top,
            coverage: self.cloud_coverage,
            kind: self.cloud_type,
            extinction: self.cloud_extinction,
            weather_km: self.cloud_weather_scale,
            shape_km: self.cloud_shape_scale,
            detail_km: self.cloud_detail_scale,
            wind: self.cloud_wind,
            albedo: self.cloud_albedo,
            erosion: self.cloud_erosion,
            representation: if self.cloud_voxel_size > 0.0 {
                CloudRepresentation::Voxels {
                    cell_m: self.cloud_voxel_size * 1000.0,
                    fill: self.cloud_voxel_fill,
                }
            } else {
                CloudRepresentation::Volumetric
            },
            weather: PlanetWeather {
                pole: self.cloud_pole,
                circulation: self.cloud_circulation,
                circulation_cells: self.cloud_circulation_cells,
                synoptic_km: self.cloud_synoptic_scale,
                storminess: self.cloud_storminess,
                mesoscale_km: self.cloud_mesoscale_scale,
                cirrus: self.cloud_cirrus,
                cirrus_km: self.cloud_cirrus_height,
                evolution: self.cloud_evolution,
                seed: self.cloud_seed,
            },
        })
    }

    /// A thin, dusty Martian atmosphere: butterscotch by day, blue around
    /// the setting sun.
    pub fn mars() -> Self {
        Self {
            rayleigh_scattering: [0.19e-3, 1.0e-3, 2.0e-3],
            rayleigh_scale_height: 11.1,
            mie_scattering: [11.0e-3, 8.0e-3, 5.0e-3],
            mie_scale_height: 11.1,
            mie_absorption: [4.0e-3, 6.5e-3, 9.0e-3],
            mie_g: 0.75,
            ozone_absorption: [0.0; 3],
            ground_albedo: [0.35, 0.22, 0.12],
            bottom_radius: 3389.5,
            top_radius: 3489.5,
            sun_angular_radius: 0.0031,
            ..Self::earth()
        }
    }

    /// This atmosphere around a planet of `radius_m` centred at `center_m`
    /// (world metres); the atmosphere keeps its thickness.
    pub fn around_planet(mut self, center_m: [f32; 3], radius_m: f64) -> Self {
        let thickness = self.top_radius - self.bottom_radius;
        self.placement = placement::CENTER;
        self.center = center_m;
        self.bottom_radius = (radius_m * 0.001) as f32;
        self.top_radius = self.bottom_radius + thickness;
        self
    }
}

/// A layer of clouds in the atmosphere (the cloud fields of
/// [`AtmosphereRow`]): a band of altitudes over the planet's surface
/// where clouds form, gathered by the weather ([`PlanetWeather`] and the
/// cumulus groups), shaped by billows and eroded into wisps, carried by the
/// wind; and a sheet of cirrus above it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudLayer {
    /// The band, above the surface (km).
    pub bottom_km: f32,
    pub top_km: f32,
    /// The planet's mean share of sky covered: 0 clear, 1 overcast. The
    /// weather varies it from region to region.
    pub coverage: f32,
    /// The mean form: 0 stratus, 1 cumulus. The weather's regimes vary it.
    pub kind: f32,
    /// Extinction inside a cloud at full density (per km).
    pub extinction: f32,
    /// Sizes of the cumulus groups (the finest weather), of the billows and
    /// of the wisps (km).
    pub weather_km: f32,
    pub shape_km: f32,
    pub detail_km: f32,
    /// World m/s.
    pub wind: [f32; 3],
    /// Single-scattering albedo per channel.
    pub albedo: [f32; 3],
    /// How far the wisps erode the edges (0..1).
    pub erosion: f32,
    /// How the clouds are drawn.
    pub representation: CloudRepresentation,
    /// The weather's larger scales.
    pub weather: PlanetWeather,
}

/// How a [`CloudLayer`]'s clouds are drawn, from the same weather and
/// density: their trace, shadow, the sun's visibility and the fog's shafts
/// all read the one density, so every representation shades alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CloudRepresentation {
    /// Smooth volumes: billows eroded into wisps.
    Volumetric,
    /// Blocky clouds of cubic cells `cell_m` metres on a side (on a lattice
    /// fixed to the planet), each filled where the smooth density at its
    /// centre reaches `fill` (0..1) and empty elsewhere. Cells too small to
    /// see at a distance blend back into the smooth density's cover.
    Voxels { cell_m: f32, fill: f32 },
}

impl Default for CloudRepresentation {
    fn default() -> Self {
        Self::Volumetric
    }
}

/// The weather's scales larger than the cumulus groups, over the whole
/// planet (`shaders/cloud_planet_weather.wgsl`): the circulation's bands by
/// latitude, the synoptic systems (cyclones spiralling the cover with their
/// fronts, highs clearing it), regimes from stratocumulus decks to open
/// cumulus cells, the mesoscale's cells, and cirrus. A flat world lies at
/// one place of its planet (the ground at the origin), under that place's
/// weather. Planets too small to hold a few systems have none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetWeather {
    /// The planet's axis (world direction): the latitudes the circulation
    /// bands. Earth's default tilts it 45 degrees from world up, so a flat
    /// world and the top of a planet at the origin lie at mid-latitudes.
    pub pole: [f32; 3],
    /// How strongly the circulation bands the cover by latitude (0..1).
    pub circulation: f32,
    /// Circulation cells from the equator to each pole (Earth's three).
    pub circulation_cells: f32,
    /// Size of the synoptic systems (km).
    pub synoptic_km: f32,
    /// How deep and frequent the cyclones are (0..1).
    pub storminess: f32,
    /// Size of the mesoscale cells (km).
    pub mesoscale_km: f32,
    /// How much cirrus the weather brings (0..1), and the height of their
    /// sheet above the surface (km).
    pub cirrus: f32,
    pub cirrus_km: f32,
    /// How fast the weather evolves: 0 still, 1 real time (systems living a
    /// few days, drifting with the westerlies and the trades), more a time
    /// lapse.
    pub evolution: f32,
    /// Which weather: each seed lays out other systems.
    pub seed: u32,
}

impl Default for PlanetWeather {
    fn default() -> Self {
        Self::earth()
    }
}

impl PlanetWeather {
    /// Earth's: three cells a hemisphere, systems 1500 km across, mesoscale
    /// cells of tens of kilometres, cirrus at 9 km; still.
    pub fn earth() -> Self {
        Self {
            pole: [
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
                std::f32::consts::FRAC_1_SQRT_2,
            ],
            circulation: 1.0,
            circulation_cells: 3.0,
            synoptic_km: 1500.0,
            storminess: 0.6,
            mesoscale_km: 80.0,
            cirrus: 0.5,
            cirrus_km: 9.0,
            evolution: 0.0,
            seed: 0,
        }
    }

    /// No weather systems or bands: the layer's coverage everywhere, its
    /// cells and groups alone; no cirrus.
    pub fn calm() -> Self {
        Self {
            circulation: 0.0,
            storminess: 0.0,
            cirrus: 0.0,
            ..Self::earth()
        }
    }
}

impl Default for CloudLayer {
    fn default() -> Self {
        Self::cumulus()
    }
}

impl CloudLayer {
    /// Fair-weather cumulus: scattered heaps between 1.5 and 4 km.
    pub fn cumulus() -> Self {
        Self {
            bottom_km: 1.5,
            top_km: 4.0,
            coverage: 0.45,
            kind: 0.85,
            extinction: 40.0,
            weather_km: 24.0,
            shape_km: 6.0,
            detail_km: 0.8,
            wind: [8.0, 0.0, 3.0],
            albedo: [0.99; 3],
            erosion: 0.45,
            representation: CloudRepresentation::Volumetric,
            weather: PlanetWeather::earth(),
        }
    }

    /// A low, flat, grey deck.
    pub fn overcast() -> Self {
        Self {
            bottom_km: 1.0,
            top_km: 2.2,
            coverage: 0.95,
            kind: 0.2,
            extinction: 30.0,
            ..Self::cumulus()
        }
    }

    fn write(&self, row: &mut AtmosphereRow) {
        row.cloud_bottom = self.bottom_km.max(0.0);
        row.cloud_top = self.top_km.max(self.bottom_km + 0.01);
        row.cloud_coverage = self.coverage.clamp(0.0, 1.0);
        row.cloud_type = self.kind.clamp(0.0, 1.0);
        row.cloud_extinction = self.extinction.max(0.0);
        row.cloud_weather_scale = self.weather_km.max(0.01);
        row.cloud_shape_scale = self.shape_km.max(0.01);
        row.cloud_detail_scale = self.detail_km.max(0.001);
        row.cloud_wind = self.wind;
        row.clouds_enabled = 1;
        row.cloud_albedo = self.albedo.map(|a| a.clamp(0.0, 1.0));
        row.cloud_erosion = self.erosion.clamp(0.0, 1.0);
        let w = &self.weather;
        row.cloud_pole = w.pole;
        row.cloud_circulation = w.circulation.clamp(0.0, 1.0);
        row.cloud_circulation_cells = w.circulation_cells.round().max(1.0);
        row.cloud_synoptic_scale = w.synoptic_km.max(1.0);
        row.cloud_storminess = w.storminess.clamp(0.0, 1.0);
        row.cloud_mesoscale_scale = w.mesoscale_km.max(0.01);
        row.cloud_cirrus = w.cirrus.clamp(0.0, 1.0);
        row.cloud_cirrus_height = w.cirrus_km.max(row.cloud_top + 0.1);
        row.cloud_evolution = w.evolution.max(0.0);
        row.cloud_seed = w.seed;
        (row.cloud_voxel_size, row.cloud_voxel_fill) = match self.representation {
            CloudRepresentation::Volumetric => (0.0, 0.5),
            CloudRepresentation::Voxels { cell_m, fill } => {
                ((cell_m * 0.001).max(1e-4), fill.clamp(0.0, 1.0))
            }
        };
    }
}

const TRANSMITTANCE: [u32; 2] = [256, 64];
const MULTI_SCATTERING: u32 = 32;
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
    device
        .create_texture(&wgpu::TextureDescriptor {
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
        .create_view(&Default::default())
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

/// `SkyPlan` (`sky_layers.wgsl`) in bytes: the row's hash and whether it
/// changed, then the indirect arguments of the gated dispatches.
const SKY_PLAN_BYTES: u64 = 16 + 7 * 16;
/// Where the plan's indirect arguments start.
const SKY_PLAN_ARGS: u64 = 16;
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

/// Byte offset of a plan slot's indirect arguments.
pub(crate) const fn plan_args_offset(slot: u32) -> u64 {
    SKY_PLAN_ARGS + 16 * slot as u64
}

/// Resolves the scene's atmosphere and builds its lookup tables (see the
/// module docs).
pub struct AtmospherePass {
    shared_layout: wgpu::BindGroupLayout,
    shared_group: Option<wgpu::BindGroup>,
    shared_key: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)>,
    resolve: helio_core::shader::DeferredCompute,
    kernels: Vec<Kernel>,
    frame: wgpu::Buffer,
    /// The sky's own layers (`SKY_LAYERS`), resolved with the frame.
    layers: wgpu::Buffer,
    uniform: wgpu::Buffer,
    no_rows: wgpu::Buffer,
    sampler: wgpu::Sampler,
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
}

impl AtmospherePass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_cloud_quality(device, crate::CloudQuality::default())
    }

    /// The pass marching the clouds' shadow map as finely as `quality`.
    pub fn with_cloud_quality(device: &wgpu::Device, quality: crate::CloudQuality) -> Self {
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
            ],
        });
        let d2 = wgpu::TextureViewDimension::D2;
        let transmittance = lut(
            device,
            "Atmosphere transmittance",
            [TRANSMITTANCE[0], TRANSMITTANCE[1], 1],
            wgpu::TextureDimension::D2,
        );
        let multi = lut(
            device,
            "Atmosphere multiple scattering",
            [MULTI_SCATTERING, MULTI_SCATTERING, 1],
            wgpu::TextureDimension::D2,
        );
        let multi_scattering = multi.clone();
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
            entries: &[buffer_entry(10, compute, storage(false))],
        });
        let plan_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Atmosphere plan"),
            layout: &plan_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 10,
                resource: plan.as_entire_binding(),
            }],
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
        let clouds = CloudVolumes::new(device, &frame, &layers, &plan, quality);
        let kernels = vec![
            gated(
                SKY_PLAN_TRANSMITTANCE,
                kernel(
                    "Atmosphere: transmittance LUT",
                    "transmittance_lut_kernel",
                    &[(storage_texture(0, d2), view(&transmittance))],
                    [
                        TRANSMITTANCE[0].div_ceil(8),
                        TRANSMITTANCE[1].div_ceil(8),
                        1,
                    ],
                ),
            ),
            gated(
                SKY_PLAN_MULTI_SCATTERING,
                kernel(
                    "Atmosphere: multi-scattering LUT",
                    "multi_scattering_kernel",
                    &[
                        (sampled_texture(1, compute, d2), view(&transmittance)),
                        (storage_texture(2, d2), view(&multi)),
                    ],
                    [
                        MULTI_SCATTERING.div_ceil(8),
                        MULTI_SCATTERING.div_ceil(8),
                        1,
                    ],
                ),
            ),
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
                        clouds.shadow_frame().as_entire_binding(),
                    ),
                    (sampled_texture(13, compute, d2), view(clouds.shadow_map())),
                ],
                [AERIAL.div_ceil(8), AERIAL.div_ceil(8), 1],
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
        ];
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
        Self {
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
            transmittance,
            multi_scattering,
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
        }
    }

    /// The groups of the gated dispatches, by plan slot, then the planet
    /// weather's slice: what `resolve` writes as indirect arguments when the
    /// atmosphere's row changed.
    fn plan_groups(&self) -> [[u32; 4]; 8] {
        let mut groups = [[0u32; 4]; 8];
        for kernel in &self.kernels {
            if let Some(slot) = kernel.gate {
                groups[slot as usize] = [kernel.groups[0], kernel.groups[1], kernel.groups[2], 0];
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

    fn scene_buffers(&self) -> &'static [&'static str] {
        &["atmospheres", helio_light_api::DIRECTIONAL_LIGHTS]
    }

    fn name(&self) -> &'static str {
        "Atmosphere"
    }

    fn writes(&self) -> &'static [&'static str] {
        &[
            SKY_FRAME,
            SKY_LAYERS,
            SKY_TABLE,
            SKY_RADIANCE,
            ATMOSPHERE_TRANSMITTANCE,
            ATMOSPHERE_MULTI_SCATTERING,
            SKY_VIEW,
            SKY_AERIAL,
            SKY_AERIAL_TRANSMITTANCE,
            CLOUD_SHADOW_MAP,
            CLOUD_SHADOW_FRAME,
            ATMOSPHERE_CLOUD_PLANET_WEATHER,
            ATMOSPHERE_CLOUD_WEATHER,
            ATMOSPHERE_CLOUD_SHAPE,
            ATMOSPHERE_CLOUD_DETAIL,
        ]
    }

    fn declare_resources(&self, _builder: &mut ResourceBuilder) {}

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rows = ctx.scene_buffers.get(BufferKey::of("atmospheres"));
        self.rows.update(ctx.device, ctx.queue, rows);
        let active = rows.is_some_and(|handle| self.rows.maybe_live(handle));
        if !active && self.active {
            // Consumers read "no atmosphere" from the frame, and no clouds'
            // shadow.
            ctx.write_buffer(&self.frame, 0, &[0u8; 16]);
            ctx.write_buffer(self.clouds.shadow_frame(), 0, &[0u8; 16]);
        }
        if active {
            self.clouds.prepare(ctx);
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
        let atmospheres = ctx
            .scene_buffers
            .get(BufferKey::of("atmospheres"))
            .map_or(&self.no_rows, |h| &h.buffer);
        let directional = ctx
            .scene_buffers
            .get(BufferKey::of(helio_light_api::DIRECTIONAL_LIGHTS))
            .map_or(&self.no_rows, |h| &h.buffer);
        let key = (atmospheres.clone(), directional.clone(), ctx.camera.clone());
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
                ],
            }));
            self.shared_key = Some(key);
        }
        let scopes_on = ctx.gpu_scopes_enabled();
        let mut cmds = ctx.graphics_cmds();
        // The atmosphere's parameters come only from its rows (`resolve`
        // picks the first enabled one and, on the GPU, whether its words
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
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        // Pass-owned resources, handed over for the frame.
        let buffer: &'a wgpu::Buffer = unsafe { std::mem::transmute(&self.frame) };
        frame.write_buffer(ResourceKey::new(SKY_FRAME), buffer, "Atmosphere");
        let layers: &'a wgpu::Buffer = unsafe { std::mem::transmute(&self.layers) };
        frame.write_buffer(ResourceKey::new(SKY_LAYERS), layers, "Atmosphere");
        let table: &'a wgpu::Buffer = unsafe { std::mem::transmute(&self.sky_table) };
        frame.write_buffer(ResourceKey::new(SKY_TABLE), table, "Atmosphere");
        for (key, view) in [
            (ATMOSPHERE_TRANSMITTANCE, &self.transmittance),
            (ATMOSPHERE_MULTI_SCATTERING, &self.multi_scattering),
            (SKY_VIEW, &self.sky_view),
            (SKY_RADIANCE, &self.sky_radiance),
            (SKY_AERIAL, &self.aerial),
            (SKY_AERIAL_TRANSMITTANCE, &self.aerial_transmittance),
        ] {
            let view: &'a wgpu::TextureView = unsafe { std::mem::transmute(view) };
            frame.write_texture_view(ResourceKey::new(key), view, "Atmosphere");
        }
        let active: bool = self.active;
        frame.write(ResourceKey::new("atmosphere_active"), active, "Atmosphere");
        self.clouds.publish(frame);
    }
}

/// Composites the atmosphere over the lit scene in place (`pre_aa`): the
/// sky and the sun where no geometry is, aerial perspective where it is.
/// Draws nothing without an atmosphere.
pub struct AtmosphereCompositePass {
    /// The single draw: `dst * alpha + src`, the air's transmittance one
    /// grey number (the mean of its channels).
    pipeline: helio_core::shader::DeferredRender,
    /// The colour path (`sky.aerial_colour_transmittance`): the scene scaled
    /// by the air's transmittance per channel, then the light added. `None`:
    /// the single grey draw.
    colour: Option<ColourComposite>,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Its bind groups: one per set of inputs (the cloud trace's alternate
    /// frame to frame), kept while they are bound.
    cache: helio_core::gpu_cache::GpuCache,
    active: bool,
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
}

/// The colour path's two draws, both plain blending (no device feature):
/// `dst * src` with the air's transmittance per channel, then `dst + src`
/// with what the air adds (the sky where nothing was drawn).
struct ColourComposite {
    attenuate: helio_core::shader::DeferredRender,
    add: helio_core::shader::DeferredRender,
}

impl AtmosphereCompositePass {
    /// The composite; `colour` scales the scene by the air's transmittance
    /// per channel (two draws) instead of their mean (one draw).
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, colour: bool) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Atmosphere composite",
            helio_core::include_wgsl!("shaders/atmosphere_composite.wgsl"),
            &[SKY_SNIPPET, SKY_LAYERS_SNIPPET],
        );
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Atmosphere composite"),
            entries: &[
                buffer_entry(0, fragment, read_only),
                buffer_entry(1, fragment, read_only),
                sampled_texture(2, fragment, wgpu::TextureViewDimension::D2),
                sampled_texture(3, fragment, wgpu::TextureViewDimension::D2),
                sampled_texture(4, fragment, wgpu::TextureViewDimension::D3),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: fragment,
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
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Atmosphere composite"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // Every composite draw: the fullscreen triangle, its fragment entry and
        // the colour blend; the alpha channel is kept.
        let composite_pipeline = |label: &'static str, entry: &'static str, color: wgpu::BlendComponent| {
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_fullscreen"),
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
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let blend = |src_factor, dst_factor| wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        use wgpu::BlendFactor::{One, Src, SrcAlpha, Zero};
        // dst * alpha + src: alpha 0 replaces (sky), alpha T attenuates.
        let pipeline = composite_pipeline("Atmosphere composite", "fs_composite", blend(One, SrcAlpha));
        let colour = colour.then(|| ColourComposite {
            // dst * src: the scene scaled per channel (0 where the sky goes).
            attenuate: composite_pipeline("Atmosphere composite: transmittance", "fs_attenuate", blend(Zero, Src)),
            // dst + src: the air's light, the sky where nothing was drawn.
            add: composite_pipeline("Atmosphere composite: in-scattering", "fs_composite_add", blend(One, One)),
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
        Self {
            pipeline,
            colour,
            layout,
            sampler,
            cache: helio_core::gpu_cache::GpuCache::new(),
            active: false,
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
        }
    }
}

impl RenderPass for AtmosphereCompositePass {
    fn name(&self) -> &'static str {
        "AtmosphereComposite"
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::color::SCENE_COLOR,
            helio_frame_api::gbuffer::DEPTH,
            SKY_FRAME,
            SKY_LAYERS,
            ATMOSPHERE_TRANSMITTANCE,
            ATMOSPHERE_MULTI_SCATTERING,
            SKY_VIEW,
            SKY_AERIAL,
            ATMOSPHERE_CLOUDS,
            ATMOSPHERE_CLOUD_DEPTH,
        ]
    }

    fn writes(&self) -> &'static [&'static str] {
        &[helio_frame_api::color::SCENE_COLOR]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(helio_frame_api::color::SCENE_COLOR);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.active = ctx
            .registry
            .get::<bool>(ResourceKey::new("atmosphere_active"))
            .unwrap_or(false);
        Ok(())
    }

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        resources: &'a helio_core::ResourceRegistry<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if !self.active {
            return None;
        }
        let target =
            resources.texture_view(ResourceKey::new(helio_frame_api::color::SCENE_COLOR))?;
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
        if !self.active {
            return Ok(());
        }
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        let registry = ctx.registry;
        let (
            Some(frame),
            Some(layers),
            Some(transmittance),
            Some(multi_scattering),
            Some(sky_view),
            Some(aerial),
        ) = (
            registry.get::<&wgpu::Buffer>(ResourceKey::new(SKY_FRAME)),
            registry.get::<&wgpu::Buffer>(ResourceKey::new(SKY_LAYERS)),
            registry.get::<&wgpu::TextureView>(ResourceKey::new(ATMOSPHERE_TRANSMITTANCE)),
            registry.get::<&wgpu::TextureView>(ResourceKey::new(ATMOSPHERE_MULTI_SCATTERING)),
            registry.get::<&wgpu::TextureView>(ResourceKey::new(SKY_VIEW)),
            registry.get::<&wgpu::TextureView>(ResourceKey::new(SKY_AERIAL)),
        )
        else {
            return Ok(());
        };
        // The colour path needs the per-channel volume (published with the
        // grey one; bound in its place, unread, when absent).
        let aerial_transmittance =
            registry.get::<&wgpu::TextureView>(ResourceKey::new(SKY_AERIAL_TRANSMITTANCE));
        let colour_ready = aerial_transmittance.is_some();
        let clouds = registry
            .texture_binding(ATMOSPHERE_CLOUDS)
            .unwrap_or(&self.no_clouds);
        let cloud_depth = registry
            .texture_binding(ATMOSPHERE_CLOUD_DEPTH)
            .unwrap_or(&self.no_clouds);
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
        // The component publishes the requested source when it derives its
        // row (a level has one sky); a texture still loading binds black.
        let panorama = self
            .sky_textures
            .view(ctx.device, ctx.queue, crate::sky_texture::requested())
            .clone();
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
                        resource: wgpu::BindingResource::TextureView(ctx.depth),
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
                            aerial_transmittance.unwrap_or(aerial),
                        ),
                    },
                ],
            },
        );
        self.cache.end_frame();
        pass.set_bind_group(0, Some(&group), &[]);
        match (&self.colour, colour_ready) {
            // The air's transmittance per channel: two draws, scale then add.
            (Some(colour), true) => {
                pass.set_pipeline(&colour.attenuate);
                pass.draw(0..3, 0..1);
                pass.set_pipeline(&colour.add);
                pass.draw(0..3, 0..1);
            }
            _ => {
                pass.set_pipeline(&self.pipeline);
                pass.draw(0..3, 0..1);
            }
        }
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.cache.clear();
    }
}
