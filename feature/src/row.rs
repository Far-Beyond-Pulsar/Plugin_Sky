//! The atmosphere's row and its clouds: plain data, with Earth's and other airs as
//! defaults. A dedicated server's sky component takes its values from here.

use bytemuck::{Pod, Zeroable};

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
    /// No planet: the camera is in open space wherever it goes, and only what
    /// is beyond the air shows (stars, the sun's disk, the panorama).
    pub const OPEN_SPACE: u32 = 2;
}

/// The air around a planet (or above a flat world). Coefficients are per
/// kilometre, heights and radii in kilometres. Every enabled row is drawn, up
/// to the largest few in view; the one the camera is in is the frame's sky.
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
    /// More decks of clouds than the layer below: other substances, that
    /// condense at other heights. They may overlap, and shade each other.
    pub cloud_decks: [CloudDeck; MORE_DECKS],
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
    /// How strongly the circulation bands the cover by latitude: 1 as Earth does,
    /// a gas giant 3 and more.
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
    /// How far from the eye (km) aerial perspective begins; nearer surfaces
    /// are seen clear.
    pub aerial_start_km: f32,
    /// Non-zero: the clouds keep `cloud_wind`. Zero: the level's wind, where
    /// there is one, carries them.
    pub cloud_own_wind: u32,
    /// The coordinate-space slot it is in, 0 the world: a view that is in
    /// another space has not this sky (`helio_camera_sees_space`).
    pub space: u32,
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
    /// Non-zero: the clouds take none of the sun's light from what lies under
    /// them (a zeroed row: they shade it).
    pub clouds_unshaded_sun: u32,
    /// Non-zero: a ray that leaves the level towards the planet's ground
    /// returns black (a zeroed row: the sunlit ground, `ground_albedo`).
    pub miss_ground_black: u32,
    pub night_pad2: f32,
    /// How the planet is turned in the world: a unit quaternion (x, y, z, w),
    /// all zeros for not at all. Its clouds and their weather turn with it. The
    /// join of the rows writes it from the owner's transform.
    pub planet_turn: [f32; 4],
}

/// How many decks of clouds a sky has at most beside its cloud layer
/// (`CLOUD_MORE_DECKS` in `shaders/sky_layers.wgsl`).
pub const MORE_DECKS: usize = 3;

/// A deck of clouds over or under the cloud layer. Its weather, its wind and the
/// sizes of its cells and groups are the layer's. A zeroed one is none.
#[derive(Pod, Zeroable, Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct CloudDeck {
    /// The band, above the surface (km). None where the top is not over the bottom.
    pub bottom: f32,
    pub top: f32,
    /// The mean share of sky it covers, and its form ([`CloudLayer`]).
    pub coverage: f32,
    pub kind: f32,
    /// Share of the light a cloud scatters rather than absorbs, per channel.
    pub albedo: [f32; 3],
    /// Extinction inside a cloud at full density (per km).
    pub extinction: f32,
    /// Size of the billows (km); the wisps are to them as the layer's to its own.
    pub shape_scale: f32,
    /// How far the wisps erode the edges (0..1).
    pub erosion: f32,
    pub pad: [f32; 2],
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for AtmosphereRow {}

impl Default for AtmosphereRow {
    fn default() -> Self {
        Self::earth()
    }
}

/// Where Earth's aerial perspective begins (km). The volume holds sunlit air:
/// it knows the clouds' shadow and no other, so the few metres of air in a
/// room, a cave or a street's shade would glow with a sun that never reaches
/// them, and an exposure set for the room shows it. On a hundred metres clear
/// air scatters a few thousandths of what crosses it, so nothing outdoors is
/// lost with them (Unreal's Sky Atmosphere starts at the same distance).
pub const AERIAL_START_KM: f32 = 0.1;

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
            aerial_start_km: AERIAL_START_KM,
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

    /// This atmosphere with `decks` beside its cloud layer: as many as it has
    /// room for.
    pub fn with_cloud_decks(mut self, decks: &[CloudDeck]) -> Self {
        self.cloud_decks = std::array::from_fn(|i| decks.get(i).copied().unwrap_or_default());
        self
    }

    /// Whether it draws deck `deck`: 0 the cloud layer, then
    /// [`Self::cloud_decks`] (`cloud_deck_on` in `shaders/sky_layers.wgsl`).
    pub fn has_deck(&self, deck: usize) -> bool {
        let (bottom, top, coverage, extinction) = match deck.checked_sub(1) {
            None => (
                self.cloud_bottom,
                self.cloud_top,
                self.cloud_coverage,
                self.cloud_extinction,
            ),
            Some(more) => {
                let Some(own) = self.cloud_decks.get(more) else {
                    return false;
                };
                (own.bottom, own.top, own.coverage, own.extinction)
            }
        };
        self.clouds_enabled != 0 && coverage > 0.0 && extinction > 0.0 && top > bottom
    }

    /// This atmosphere paired with the directional light at `row` (`None`
    /// selects the brightest directional light automatically).
    pub fn with_sun_light(mut self, row: Option<u32>) -> Self {
        self.sun_light = row.map_or(0, |r| r + 1);
        self
    }

    /// The cloud layer this row describes, if it draws one.
    pub fn clouds(&self) -> Option<CloudLayer> {
        (self.clouds_enabled != 0).then_some(CloudLayer {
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

    /// This sky in open space ([`placement::OPEN_SPACE`]): no planet, air or
    /// clouds, the night sky and the sun's disk as they were.
    pub fn in_open_space(self) -> Self {
        const NONE: [f32; 3] = [0.0; 3];
        Self {
            placement: placement::OPEN_SPACE,
            rayleigh_scattering: NONE,
            mie_scattering: NONE,
            mie_absorption: NONE,
            ozone_absorption: NONE,
            ground_albedo: NONE,
            bottom_radius: 0.001,
            top_radius: 0.002,
            clouds_enabled: 0,
            ..self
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
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum CloudRepresentation {
    /// Smooth volumes: billows eroded into wisps.
    #[default]
    Volumetric,
    /// Blocky clouds of cubic cells `cell_m` metres on a side (on a lattice
    /// fixed to the planet), each filled where the smooth density at its
    /// centre reaches `fill` (0..1) and empty elsewhere. Cells too small to
    /// see at a distance blend back into the smooth density's cover.
    Voxels { cell_m: f32, fill: f32 },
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
    /// How strongly the circulation bands the cover by latitude: 1 as Earth does,
    /// a gas giant 3 and more.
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
        row.cloud_circulation = w.circulation.max(0.0);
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

/// Source codes carried by the atmosphere row's `sky_texture_source`.
pub mod source {
    /// No sky texture.
    pub const NONE: u32 = 0;
    /// Flag of a project file; the low bits index [`super::file_source`]'s table.
    pub const FILE: u32 = 0x8000_0000;
}
