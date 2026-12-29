//! A planet's air: the sky, the sun's colour through it, the sky's light on
//! surfaces, aerial perspective and the clouds. Any scene may have one: a
//! planet (centred on the owner) or flat ground at the world's origin. The
//! sun is the scene's first directional light.
//!
//! SceneDB derives an [`crate::AtmosphereSourceRow`] from the authored
//! value; the sky's row join places it as the sky pass's
//! `helio_pass_sky::AtmosphereRow` row in `"atmospheres"`.
use crate::SkyKind;
use engine_class_derive::{engine_class, world_component};
use helio_component::components::reflected_list::ReflectedListItem;
use helio_pass_sky::{
    AtmosphereRow, CloudLayer, CloudRepresentation, PlanetWeather, file_path, file_source,
    placement, shooting_star_style, source as sky_source,
};
use pulsar_reflection::{
    PropertyMetadata, ReflectError, ReflectResult, Reflectable, TextureSrc, pulsar_type,
};
use serde::{Deserialize, Serialize};

/// Where the atmosphere's planet is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum AtmospherePlacement {
    /// Flat ground at the world's origin: the planet's centre is straight
    /// below it, `planet_radius_km` down.
    GroundAtOrigin,
    /// A planet centred on the owner's position.
    PlanetAtOwner,
    /// No planet and no air, for a level in space (an asteroid field): the
    /// stars, the sun's disk and the panorama all around, wherever the camera
    /// goes. The planet, air and cloud properties do nothing.
    OpenSpace,
}

impl Default for AtmospherePlacement {
    fn default() -> Self {
        Self::GroundAtOrigin
    }
}

/// What light that bounces, and reflections, find below the horizon where the
/// level has nothing: past its edge and through its holes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum BelowHorizon {
    /// The planet's ground in the sun, of the ground's albedo.
    SunlitGround,
    /// Nothing: no light comes from there.
    Black,
}

impl Default for BelowHorizon {
    fn default() -> Self {
        Self::SunlitGround
    }
}

/// How a shooting star is drawn. Both cross the same paths at the same
/// irregular times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum ShootingStarStyle {
    /// A bright meteor, far brighter than the stars, with a thin train.
    Meteor,
    /// One of the night's stars, drawn exactly as the others, with an
    /// optional flare, train and afterglow.
    Star,
}

impl Default for ShootingStarStyle {
    fn default() -> Self {
        Self::Meteor
    }
}

/// A deck of clouds beside the sky's own: another substance, that condenses at
/// another height. Its weather, its wind and the sizes of its cells and groups
/// are the sky's.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[derive(PartialEq)]
#[serde(default)]
pub struct CloudDeck {
    /// The deck's bottom and top above the surface.
    #[property(min = 0.0, max = 1000.0, step = 0.05)]
    pub bottom_km: f32,
    #[property(min = 0.0, max = 1000.0, step = 0.05)]
    pub top_km: f32,
    /// The mean share of sky it covers: 0 clear, 1 overcast.
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub coverage: f32,
    /// The clouds' mean form: 0 flat, 1 towering.
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub form: f32,
    /// How dense a cloud is inside: extinction per kilometre.
    #[property(min = 0.0, max = 1000.0, step = 1.0)]
    pub extinction_per_km: f32,
    /// Size of the clouds' billows. The wisps are as much smaller as the sky's
    /// own are.
    #[property(min = 0.01, max = 1000.0, step = 0.1)]
    pub shape_km: f32,
    /// How far the wisps erode the edges.
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub erosion: f32,
    /// Share of light the clouds scatter rather than absorb: their colour.
    #[property]
    pub albedo: [f32; 3],
}

impl Default for CloudDeck {
    /// Sheets high over fair-weather cumulus.
    fn default() -> Self {
        Self {
            bottom_km: 5.0,
            top_km: 6.5,
            coverage: 0.4,
            form: 0.3,
            extinction_per_km: 15.0,
            shape_km: 4.0,
            erosion: 0.5,
            albedo: [0.99; 3],
        }
    }
}

impl CloudDeck {
    fn of(row: &helio_pass_sky::CloudDeck) -> Self {
        Self {
            bottom_km: row.bottom,
            top_km: row.top,
            coverage: row.coverage,
            form: row.kind,
            extinction_per_km: row.extinction,
            shape_km: row.shape_scale,
            erosion: row.erosion,
            albedo: row.albedo,
        }
    }

    fn to_row(&self) -> helio_pass_sky::CloudDeck {
        let bottom = self.bottom_km.max(0.0);
        helio_pass_sky::CloudDeck {
            bottom,
            top: self.top_km.max(bottom + 0.01),
            coverage: self.coverage.clamp(0.0, 1.0),
            kind: self.form.clamp(0.0, 1.0),
            albedo: self.albedo.map(|a| a.clamp(0.0, 1.0)),
            extinction: self.extinction_per_km.max(0.0),
            shape_scale: self.shape_km.max(0.01),
            erosion: self.erosion.clamp(0.0, 1.0),
            pad: [0.0; 2],
        }
    }
}

impl ReflectedListItem for CloudDeck {
    const CLASS_NAME: &'static str = "CloudDeck";
    const NOUN: &'static str = "cloud deck";
    const MAX_ITEMS: usize = helio_pass_sky::MORE_DECKS;

    fn title(&self, index: usize) -> String {
        format!("{}. {} to {} km", index + 1, self.bottom_km, self.top_km)
    }

    fn shows(&self, _: &PropertyMetadata) -> bool {
        true
    }
}

fn write_deck(value: &CloudDeck) -> ReflectResult<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| ReflectError::SerializationFailed(e.to_string()))
}

fn read_deck(value: serde_json::Value) -> ReflectResult<CloudDeck> {
    serde_json::from_value(value).map_err(|e| ReflectError::DeserializationFailed(e.to_string()))
}

/// Read and written as JSON, in the inspector's list and in history.
#[pulsar_type(serialize_json_with = write_deck, deserialize_json_with = read_deck)]
pub type RegisteredCloudDeck = CloudDeck;

/// Defaults are Earth's air (Hillaire 2020). Coefficients are per kilometre,
/// heights and radii in kilometres.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[category("Atmosphere", category_color = "#6F9FD1")]
#[category("Planet", category_color = "#8F8F8F")]
#[category("Scattering", category_color = "#9FB7D1")]
#[category("Clouds", category_color = "#C9D3DE")]
#[category("Weather", category_color = "#A9B8C8")]
#[category("Night Sky", category_color = "#A5BCE8")]
#[category("Sky Texture", category_color = "#8FA8E0")]
#[category("Moon", category_color = "#C8C4B8")]
#[category("Shooting Stars", category_color = "#E6C68D")]
#[serde(default)]
pub struct AtmosphereComponent {
    #[property(category = "Atmosphere")]
    pub enabled: bool,
    /// Whose sky it is. Choosing one writes its air, its clouds and the sun's
    /// size there into the properties below, and changing one of those makes it
    /// Custom.
    // A level saved before skies had kinds has numbers of its own.
    #[property(category = "Planet", label = "Sky of")]
    #[serde(default)]
    pub kind: SkyKind,
    #[property(category = "Planet")]
    pub placement: AtmospherePlacement,
    /// Radius of the planet's surface.
    #[property(min = 0.001, max = 1000000.0, step = 1.0, category = "Planet")]
    pub planet_radius_km: f32,
    /// Height of the top of the air above the surface.
    #[property(min = 0.001, max = 10000.0, step = 1.0, category = "Planet")]
    pub thickness_km: f32,
    /// Light the ground reflects back into the air.
    #[property(category = "Planet")]
    pub ground_albedo: [f32; 3],
    /// What bounced light and reflections take from below the horizon where the
    /// level has nothing there: the planet's sunlit ground, or no light. The
    /// sky above the horizon, its light and the drawn sky stay the same.
    #[property(category = "Planet", label = "Below the Horizon")]
    pub below_horizon: BelowHorizon,
    /// Half the sun's apparent diameter.
    #[property(min = 0.001, max = 20.0, step = 0.01, category = "Atmosphere")]
    pub sun_angular_radius_deg: f32,
    /// How thick the air looks in front of surfaces and clouds (aerial
    /// perspective): 1 is the air as authored, which is physically clear (a
    /// few percent over kilometres); higher hazes distant land more, 0
    /// removes the haze. The sky, the sun and the ambient light do not
    /// change.
    #[property(min = 0.0, max = 100.0, step = 0.1, category = "Atmosphere")]
    pub aerial_perspective_density: f32,
    /// Distance from the camera, in metres, at which the air's haze in front
    /// of surfaces begins; nearer surfaces are seen clear (0: from the camera
    /// on). The haze is sunlit air and does not know a roof's shadow, so a
    /// start of 0 glows inside dark rooms.
    // (Its first name, `aerial_perspective_start_m`, was saved in levels as
    // the 0 nobody chose; under this one they take the default.)
    #[property(min = 0.0, max = 100000.0, step = 1.0, category = "Atmosphere")]
    pub aerial_haze_start_m: f32,
    /// Molecular (Rayleigh) scattering at the surface: what makes the sky blue.
    #[property(category = "Scattering")]
    pub rayleigh_scattering: [f32; 3],
    #[property(min = 0.01, max = 1000.0, step = 0.1, category = "Scattering")]
    pub rayleigh_scale_height_km: f32,
    /// Aerosol (Mie) scattering at the surface: haze and the glow around the sun.
    #[property(category = "Scattering")]
    pub mie_scattering: [f32; 3],
    #[property(category = "Scattering")]
    pub mie_absorption: [f32; 3],
    #[property(min = 0.01, max = 1000.0, step = 0.1, category = "Scattering")]
    pub mie_scale_height_km: f32,
    /// Forward scattering of aerosols (0 isotropic, towards 1 forward).
    #[property(min = -0.999, max = 0.999, step = 0.001, category = "Scattering")]
    pub mie_anisotropy: f32,
    /// Ozone absorption at the layer's peak: the zenith's blue at dusk.
    #[property(category = "Scattering")]
    pub ozone_absorption: [f32; 3],
    #[property(min = 0.0, max = 1000.0, step = 0.1, category = "Scattering")]
    pub ozone_center_km: f32,
    #[property(min = 0.0, max = 1000.0, step = 0.1, category = "Scattering")]
    pub ozone_width_km: f32,
    /// A layer of clouds over the surface.
    #[property(category = "Clouds")]
    pub clouds_enabled: bool,
    /// The clouds take light from the sun on the ground, in fog and in the air
    /// under them. Off: the clouds look the same, but the sun reaches
    /// everything as if the sky were clear.
    #[property(category = "Clouds", label = "Clouds Shade the Sun")]
    pub clouds_shade_the_sun: bool,
    /// The layer's bottom and top above the surface.
    #[property(min = 0.0, max = 1000.0, step = 0.05, category = "Clouds")]
    pub cloud_bottom_km: f32,
    #[property(min = 0.0, max = 1000.0, step = 0.05, category = "Clouds")]
    pub cloud_top_km: f32,
    /// The planet's mean share of sky covered: 0 clear, 1 overcast (the
    /// weather varies it from region to region).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Clouds")]
    pub cloud_coverage: f32,
    /// The clouds' mean form: 0 flat stratus, 1 towering cumulus (the
    /// weather's regimes vary it).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Clouds")]
    pub cloud_type: f32,
    /// How dense a cloud is inside: extinction per kilometre.
    #[property(min = 0.0, max = 1000.0, step = 1.0, category = "Clouds")]
    pub cloud_extinction_per_km: f32,
    /// Size of the groups cumulus gather in: the finest weather.
    #[property(min = 0.01, max = 10000.0, step = 0.5, category = "Clouds")]
    pub cloud_weather_km: f32,
    /// Size of the clouds' billows.
    #[property(min = 0.01, max = 1000.0, step = 0.1, category = "Clouds")]
    pub cloud_shape_km: f32,
    /// Size of the wisps eroding their edges.
    #[property(min = 0.001, max = 100.0, step = 0.01, category = "Clouds")]
    pub cloud_detail_km: f32,
    /// How far the wisps erode the edges.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Clouds")]
    pub cloud_erosion: f32,
    /// More decks of clouds, at other heights: up to three. They shade each
    /// other. What a game takes from the clouds, their rain and the weather it
    /// asks for are the layer's above alone.
    #[property(category = "Clouds", label = "More Cloud Decks")]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cloud_decks: Vec<CloudDeck>,
    /// Drift with the level's wind (World Settings), at the speed it has up
    /// there: four times that near the ground. Off, or in a level without a
    /// wind: with the clouds' own (below).
    #[property(category = "Clouds")]
    pub cloud_use_global_wind: bool,
    /// Grams of water in a cubic metre of cloud: what a cloud gives when it is
    /// collected and what it takes to make one. A real one has about 0.3.
    #[property(min = 0.0, max = 1000.0, step = 0.1, category = "Clouds")]
    pub cloud_water_g_per_m3: f32,
    /// Minutes until the clouds are again as if the game had not taken from
    /// them or added to them. 0: they stay changed.
    #[property(min = 0.0, max = 100000.0, step = 1.0, category = "Clouds")]
    pub changed_clouds_minutes: f32,
    /// Millimetres of rain an hour under clouds without gaps. 0: it never
    /// rains. A shower has 10, a downpour 50. Clouds that were thinned rain
    /// less, or not at all.
    #[property(min = 0.0, max = 100000.0, step = 1.0, category = "Clouds")]
    pub rain_mm_per_hour: f32,
    /// How much of the sky the clouds over a place hide when it begins to rain
    /// there: 0 none of it, 1 all of it.
    #[property(min = 0.0, max = 1.0, step = 0.05, category = "Clouds")]
    pub rain_cloud_cover: f32,
    /// The clouds of a saved game ([`crate::clouds::before_save`]). No level
    /// has them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub clouds_kept: Vec<f64>,
    /// The clouds' own wind (world metres per second).
    #[property(category = "Clouds")]
    pub cloud_wind: [f32; 3],
    /// Share of light the clouds scatter rather than absorb.
    #[property(category = "Clouds")]
    pub cloud_albedo: [f32; 3],
    /// Blocky clouds: cubic cells, each filled or empty, instead of smooth
    /// volumes (the same weather, shadows and fog).
    #[property(category = "Clouds")]
    pub cloud_voxels: bool,
    /// The voxel cells' side.
    #[property(min = 0.1, max = 10000.0, step = 1.0, category = "Clouds")]
    pub cloud_voxel_m: f32,
    /// The density a voxel cell is filled from.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Clouds")]
    pub cloud_voxel_fill: f32,
    /// The planet's axis (world direction) the weather's latitudes are
    /// measured from.
    #[property(category = "Weather")]
    pub cloud_pole: [f32; 3],
    /// How strongly the circulation bands the cover by latitude: the
    /// tropical convergence and the storm tracks cloudy, the subtropics
    /// clear. 1 is Earth's; a gas giant's belts and zones are 3 and more.
    #[property(min = 0.0, max = 5.0, step = 0.01, category = "Weather")]
    pub cloud_circulation: f32,
    /// Circulation cells from the equator to each pole (Earth's three).
    #[property(min = 1.0, max = 12.0, step = 1.0, category = "Weather")]
    pub cloud_circulation_cells: f32,
    /// Size of the weather systems: cyclones, fronts and highs.
    #[property(min = 1.0, max = 100000.0, step = 10.0, category = "Weather")]
    pub cloud_synoptic_km: f32,
    /// How deep and frequent the cyclones are.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Weather")]
    pub cloud_storminess: f32,
    /// Size of the mesoscale cells the clouds organise in.
    #[property(min = 0.01, max = 10000.0, step = 1.0, category = "Weather")]
    pub cloud_mesoscale_km: f32,
    /// How much high cirrus the weather brings.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Weather")]
    pub cloud_cirrus: f32,
    /// Height of the cirrus sheet above the surface.
    #[property(min = 0.0, max = 1000.0, step = 0.1, category = "Weather")]
    pub cloud_cirrus_km: f32,
    /// How fast the weather evolves: 0 still, 1 real time, more a time
    /// lapse.
    #[property(min = 0.0, max = 100000.0, step = 1.0, category = "Weather")]
    pub cloud_evolution: f32,
    /// Simulates the weather of the whole planet, this many times as fast as
    /// real time: winds, storms and rain that move, grow and die, and clouds
    /// that follow them. 1 is real time, where a storm takes days to pass; 100
    /// lets it pass in half an hour. Then it rains where the weather says. 0:
    /// the weather is laid out by the settings here and stays as it is, or
    /// changes as `cloud_evolution` says. A sky without clouds has the weather of a
    /// dry planet: wind, warmth and dust, and nothing rains.
    #[property(
        min = 0.0,
        max = 10000.0,
        step = 1.0,
        category = "Weather",
        label = "Simulated Weather Speed"
    )]
    pub weather_speed: f32,
    /// The weather of a saved game ([`crate::weather::before_save`]). No level
    /// has it.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub weather_kept: String,
    /// Which weather: each seed lays out other systems.
    #[property(min = 0.0, max = 65535.0, step = 1.0, category = "Weather")]
    pub cloud_seed: u32,
    /// Draw stars and textured directional emitters while the sun is below the horizon.
    #[property(category = "Night Sky")]
    pub night_sky_enabled: bool,
    /// The night sky's own light on the clouds: the glow of the air and the
    /// stars that fills clouds the moon does not reach, cool in colour (a
    /// linear radiance; the moon authored as a light is 0.025). Fades out as
    /// the lights brighten, so daylight is untouched.
    #[property(min = 0.0, max = 1.0, step = 0.0005, category = "Night Sky")]
    pub night_cloud_light: f32,
    /// How many stops brighter a celestial body (a light with an emitter
    /// disk: the moon) lights the clouds at night than the light is
    /// authored, for the eye adapted to the dark. 0 leaves it as authored;
    /// daylight is untouched.
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Night Sky")]
    pub cloud_moon_boost: f32,
    /// Approximate number of stars over the full sky.
    #[property(min = 0.0, max = 20000.0, step = 100.0, category = "Night Sky")]
    pub star_count: f32,
    #[property(min = 0.0, max = 100.0, step = 0.1, category = "Night Sky")]
    pub star_brightness: f32,
    /// Fraction of the stars that twinkle.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Night Sky")]
    pub star_twinkle_fraction: f32,
    #[property(min = 0.0, max = 10.0, step = 0.1, category = "Night Sky")]
    pub star_twinkle_speed: f32,
    #[property(min = 0.0, max = 65535.0, step = 1.0, category = "Night Sky")]
    pub star_seed: u32,
    /// Join stars to their neighbours with faint lines, strongest between
    /// bright, close pairs, so the brightest stars draw the figures. Adds
    /// noticeable GPU time to every night-sky pixel while on.
    #[property(category = "Night Sky")]
    pub constellation_lines: bool,
    /// Brightness of the lines, relative to the star brightness.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Night Sky")]
    pub constellation_brightness: f32,
    /// How far lines reach: their falloff with the stars' separation, in
    /// star spacings. Every pair is joined until its line fades out; low
    /// keeps only close neighbours visible.
    #[property(min = 0.05, max = 3.0, step = 0.05, category = "Night Sky")]
    pub constellation_reach: f32,
    /// How strongly bright pairs win over faint ones: 0 draws every pair
    /// alike, higher leaves only the brightest pairs' lines visible.
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Night Sky")]
    pub constellation_selectivity: f32,
    /// Turns the whole night sky about the vertical axis, in degrees: the
    /// stars, the shooting stars and the panorama together (the sun and the
    /// moon are lights, turned as lights). The three angles are a rotation's
    /// yaw about Y, then pitch about X, then roll about Z (glam's
    /// `EulerRot::YXZ`), and may change every frame: a turning sky costs what
    /// a still one does.
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Night Sky")]
    pub sky_yaw_deg: f32,
    /// Tilts the whole night sky, in degrees.
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Night Sky")]
    pub sky_pitch_deg: f32,
    /// Rolls the whole night sky, in degrees.
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Night Sky")]
    pub sky_roll_deg: f32,
    #[property(category = "Shooting Stars")]
    pub shooting_stars_enabled: bool,
    #[property(category = "Shooting Stars")]
    pub shooting_star_style: ShootingStarStyle,
    /// Events per minute, visible hemisphere.
    #[property(min = 0.0, max = 20.0, step = 0.01, category = "Shooting Stars")]
    pub shooting_star_rate: f32,
    /// How fast shooting stars cross the sky; 1 is real sporadic meteors
    /// (about 0.35 to 1.1 s each).
    #[property(min = 0.05, max = 20.0, step = 0.05, category = "Shooting Stars")]
    pub shooting_star_speed: f32,
    /// How far behind the head the glowing train reaches, radians.
    #[property(min = 0.005, max = 0.2, step = 0.005, category = "Shooting Stars")]
    pub shooting_star_length: f32,
    /// Star style only: light the head adds at its burn peak, in multiples of
    /// that star's brightness; 0 turns it off.
    #[property(min = 0.0, max = 20.0, step = 0.1, category = "Shooting Stars")]
    pub shooting_star_flare: f32,
    /// Star style only: brightness of the train next to the head, relative to
    /// the head; 0 turns the train off.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Shooting Stars")]
    pub shooting_star_trail: f32,
    /// Star style only: seconds the train keeps glowing after the head is gone
    /// (at speed 1); 0 makes it go with the head.
    #[property(min = 0.0, max = 5.0, step = 0.05, category = "Shooting Stars")]
    pub shooting_star_afterglow: f32,
    /// Star style only: how white-hot the flare and train look; 0 keeps the
    /// star's own colour.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Shooting Stars")]
    pub shooting_star_heat: f32,
    /// Show a 360 degree sky panorama behind the atmosphere, clouds, stars,
    /// moon and shooting stars. It does not replace or disable any of them,
    /// and it only decorates the sky: scene lighting comes from the
    /// directional lights, not from the texture. It fades out in daylight.
    #[property(category = "Sky Texture")]
    pub sky_texture_enabled: bool,
    /// The panorama: an equirectangular (2:1) texture asset of the project
    /// (`.hdr`, `.exr`, `.png`, `.jpg`), chosen with the asset picker and
    /// stored as its asset id, so it survives moves and renames. `.hdr` and
    /// `.exr` are used as linear light, other formats as sRGB; wider than
    /// 4096 px is halved to fit. With none chosen the sky is the procedural
    /// sky alone. Levels saved with a project-relative path keep working.
    /// The Deep-Space presets (CC0) are added to a project from the Create
    /// menu, not carried in the engine.
    #[property(category = "Sky Texture")]
    pub sky_texture_file: TextureSrc,
    /// Brightness of the panorama. The built-in layers are physically faint,
    /// so the default is well above 1.
    #[property(min = 0.0, max = 1000.0, step = 0.5, category = "Sky Texture")]
    pub sky_texture_intensity: f32,
    /// How much of the panorama shows: 0 hides it, 1 adds it at full strength.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Sky Texture")]
    pub sky_texture_opacity: f32,
    /// Turns the panorama within the night sky, around the vertical axis, in
    /// degrees.
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Sky Texture")]
    pub sky_texture_yaw_deg: f32,
    /// Tilts the panorama toward or away from the horizon, in degrees.
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Sky Texture")]
    pub sky_texture_pitch_deg: f32,
    /// Rolls the panorama about the view axis, in degrees.
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Sky Texture")]
    pub sky_texture_roll_deg: f32,
    /// One-based scene light-list row (`row + 1`) of the directional light
    /// driving the sky and cloud shadows (`0` = brightest directional light).
    #[property(category = "Atmosphere")]
    pub sun_light: u32,
}

impl Default for AtmosphereComponent {
    fn default() -> Self {
        Self {
            kind: SkyKind::Earth,
            ..Self::from_row(&AtmosphereRow::earth())
        }
    }
}

impl AtmosphereComponent {
    /// The component whose row is `row` (its authored values; placed on
    /// flat ground).
    pub fn from_row(row: &AtmosphereRow) -> Self {
        Self {
            enabled: true,
            kind: SkyKind::Custom,
            placement: AtmospherePlacement::GroundAtOrigin,
            planet_radius_km: row.bottom_radius,
            thickness_km: row.top_radius - row.bottom_radius,
            ground_albedo: row.ground_albedo,
            below_horizon: if row.miss_ground_black != 0 {
                BelowHorizon::Black
            } else {
                BelowHorizon::SunlitGround
            },
            sun_angular_radius_deg: row.sun_angular_radius.to_degrees(),
            aerial_perspective_density: row.aerial_extra_density + 1.0,
            aerial_haze_start_m: row.aerial_start_km * 1000.0,
            rayleigh_scattering: row.rayleigh_scattering,
            rayleigh_scale_height_km: row.rayleigh_scale_height,
            mie_scattering: row.mie_scattering,
            mie_absorption: row.mie_absorption,
            mie_scale_height_km: row.mie_scale_height,
            mie_anisotropy: row.mie_g,
            ozone_absorption: row.ozone_absorption,
            ozone_center_km: row.ozone_center,
            ozone_width_km: row.ozone_width,
            clouds_enabled: row.clouds_enabled != 0,
            clouds_shade_the_sun: row.clouds_unshaded_sun == 0,
            cloud_bottom_km: row.cloud_bottom,
            cloud_top_km: row.cloud_top,
            cloud_coverage: row.cloud_coverage,
            cloud_type: row.cloud_type,
            cloud_extinction_per_km: row.cloud_extinction,
            cloud_weather_km: row.cloud_weather_scale,
            cloud_shape_km: row.cloud_shape_scale,
            cloud_detail_km: row.cloud_detail_scale,
            cloud_erosion: row.cloud_erosion,
            cloud_decks: row
                .cloud_decks
                .iter()
                .filter(|deck| deck.top > deck.bottom)
                .map(CloudDeck::of)
                .collect(),
            cloud_use_global_wind: row.cloud_own_wind == 0,
            cloud_water_g_per_m3: 0.3,
            changed_clouds_minutes: 20.0,
            rain_mm_per_hour: 0.0,
            rain_cloud_cover: 0.7,
            clouds_kept: Vec::new(),
            cloud_wind: row.cloud_wind,
            cloud_albedo: row.cloud_albedo,
            cloud_voxels: row.cloud_voxel_size > 0.0,
            cloud_voxel_m: if row.cloud_voxel_size > 0.0 {
                row.cloud_voxel_size * 1000.0
            } else {
                32.0
            },
            cloud_voxel_fill: row.cloud_voxel_fill,
            cloud_pole: row.cloud_pole,
            cloud_circulation: row.cloud_circulation,
            cloud_circulation_cells: row.cloud_circulation_cells,
            cloud_synoptic_km: row.cloud_synoptic_scale,
            cloud_storminess: row.cloud_storminess,
            cloud_mesoscale_km: row.cloud_mesoscale_scale,
            cloud_cirrus: row.cloud_cirrus,
            cloud_cirrus_km: row.cloud_cirrus_height,
            cloud_evolution: row.cloud_evolution,
            weather_speed: 0.0,
            weather_kept: String::new(),
            cloud_seed: row.cloud_seed,
            night_sky_enabled: row.night_sky_enabled != 0,
            night_cloud_light: row.night_cloud_light,
            cloud_moon_boost: row.cloud_moon_boost,
            star_count: row.star_count,
            star_brightness: row.star_brightness,
            star_twinkle_fraction: row.star_twinkle_fraction,
            star_twinkle_speed: row.star_twinkle_speed,
            star_seed: row.star_seed,
            sky_yaw_deg: row.sky_yaw.to_degrees(),
            sky_pitch_deg: row.sky_pitch.to_degrees(),
            sky_roll_deg: row.sky_roll.to_degrees(),
            shooting_stars_enabled: row.shooting_stars_enabled != 0,
            shooting_star_rate: row.shooting_star_rate,
            shooting_star_speed: row.shooting_star_speed,
            shooting_star_length: row.shooting_star_length,
            shooting_star_style: if row.shooting_star_style == shooting_star_style::STAR {
                ShootingStarStyle::Star
            } else {
                ShootingStarStyle::Meteor
            },
            shooting_star_flare: row.shooting_star_flare,
            shooting_star_trail: row.shooting_star_trail,
            shooting_star_afterglow: row.shooting_star_afterglow,
            shooting_star_heat: row.shooting_star_heat,
            constellation_lines: row.constellation_lines_enabled != 0,
            constellation_brightness: row.constellation_brightness,
            constellation_reach: row.constellation_reach,
            constellation_selectivity: row.constellation_selectivity,
            sky_texture_enabled: row.sky_texture_source != sky_source::NONE,
            sky_texture_file: file_path(row.sky_texture_source)
                .map(|path| TextureSrc::new(path.to_string_lossy()))
                .unwrap_or_default(),
            sky_texture_intensity: row.sky_texture_intensity,
            sky_texture_opacity: row.sky_texture_opacity,
            sky_texture_yaw_deg: row.sky_texture_yaw.to_degrees(),
            sky_texture_pitch_deg: row.sky_texture_pitch.to_degrees(),
            sky_texture_roll_deg: row.sky_texture_roll.to_degrees(),
            sun_light: row.sun_light,
        }
    }

    /// The project file the panorama is: the texture asset's path through
    /// the project's file index (the same lookup every texture reference
    /// uses), or, for a path saved by an older level, that path under the
    /// project folder. `None` when none is chosen or the id is not indexed.
    pub fn sky_texture_path(&self) -> Option<std::path::PathBuf> {
        let project_root = engine_state::get_project_path().map(std::path::PathBuf::from);
        if let Some(reference) = self.sky_texture_file.asset_ref() {
            let root = project_root?;
            let relative = engine_fs::open_project_file_index(&root)
                .ok()
                .flatten()
                .and_then(|index| {
                    index
                        .path_for_asset_id_kind("texture", reference.as_str())
                        .ok()
                        .flatten()
                });
            let Some(relative) = relative else {
                tracing::warn!(
                    id = reference.as_str(),
                    "sky texture asset id is not indexed in this project; drawing the procedural sky"
                );
                return None;
            };
            return Some(if relative.is_relative() {
                root.join(relative)
            } else {
                relative
            });
        }
        let file = self.sky_texture_file.legacy_path()?.trim();
        if file.is_empty() {
            return None;
        }
        let path = std::path::Path::new(file);
        Some(match project_root {
            Some(root) if path.is_relative() => root.join(path),
            _ => path.to_path_buf(),
        })
    }

    /// The sky texture source the row carries: nothing when the layer is
    /// off or no panorama resolves, otherwise the file's code.
    pub fn sky_texture_source(&self) -> u32 {
        if !self.sky_texture_enabled {
            return sky_source::NONE;
        }
        match self.sky_texture_path() {
            Some(path) => file_source(&path),
            None => sky_source::NONE,
        }
    }

    /// The authored cloud layer, whether or not it is enabled.
    pub fn cloud_layer(&self) -> CloudLayer {
        CloudLayer {
            bottom_km: self.cloud_bottom_km,
            top_km: self.cloud_top_km,
            coverage: self.cloud_coverage,
            kind: self.cloud_type,
            extinction: self.cloud_extinction_per_km,
            weather_km: self.cloud_weather_km,
            shape_km: self.cloud_shape_km,
            detail_km: self.cloud_detail_km,
            wind: self.cloud_wind,
            albedo: self.cloud_albedo,
            erosion: self.cloud_erosion,
            representation: if self.cloud_voxels {
                CloudRepresentation::Voxels {
                    cell_m: self.cloud_voxel_m,
                    fill: self.cloud_voxel_fill,
                }
            } else {
                CloudRepresentation::Volumetric
            },
            weather: PlanetWeather {
                pole: self.cloud_pole,
                circulation: self.cloud_circulation,
                circulation_cells: self.cloud_circulation_cells,
                synoptic_km: self.cloud_synoptic_km,
                storminess: self.cloud_storminess,
                mesoscale_km: self.cloud_mesoscale_km,
                cirrus: self.cloud_cirrus,
                cirrus_km: self.cloud_cirrus_km,
                evolution: self.cloud_evolution,
                seed: self.cloud_seed,
            },
        }
    }

    /// The pass row in the owner's space: a planet placed at its owner has
    /// a zero centre, which the environment join moves to the owner's world
    /// position ([`crate::AtmosphereSourceRow`]).
    pub fn to_row(&self) -> AtmosphereRow {
        let bottom = self.planet_radius_km.max(0.001);
        let placement = match self.placement {
            AtmospherePlacement::GroundAtOrigin => placement::GROUND_AT_ORIGIN,
            AtmospherePlacement::PlanetAtOwner => placement::CENTER,
            AtmospherePlacement::OpenSpace => placement::OPEN_SPACE,
        };
        let row = AtmosphereRow {
            center: [0.0; 3],
            placement,
            rayleigh_scattering: self.rayleigh_scattering,
            rayleigh_scale_height: self.rayleigh_scale_height_km.max(0.01),
            mie_scattering: self.mie_scattering,
            mie_scale_height: self.mie_scale_height_km.max(0.01),
            mie_absorption: self.mie_absorption,
            mie_g: self.mie_anisotropy.clamp(-0.999, 0.999),
            ozone_absorption: self.ozone_absorption,
            ozone_center: self.ozone_center_km,
            ground_albedo: self.ground_albedo,
            ozone_width: self.ozone_width_km.max(0.0),
            bottom_radius: bottom,
            top_radius: bottom + self.thickness_km.max(0.001),
            sun_angular_radius: self.sun_angular_radius_deg.to_radians(),
            enabled: u32::from(self.enabled),
            night_sky_enabled: u32::from(self.night_sky_enabled),
            night_cloud_light: self.night_cloud_light.max(0.0),
            cloud_moon_boost: self.cloud_moon_boost.max(0.0),
            star_count: self.star_count.clamp(0.0, 20000.0),
            star_brightness: self.star_brightness.max(0.0),
            star_twinkle_fraction: self.star_twinkle_fraction.clamp(0.0, 1.0),
            star_twinkle_speed: self.star_twinkle_speed.max(0.0),
            star_seed: self.star_seed,
            sky_yaw: self.sky_yaw_deg.to_radians(),
            sky_pitch: self.sky_pitch_deg.to_radians(),
            sky_roll: self.sky_roll_deg.to_radians(),
            shooting_stars_enabled: u32::from(self.shooting_stars_enabled),
            shooting_star_rate: self.shooting_star_rate.max(0.0),
            shooting_star_speed: self.shooting_star_speed.max(0.05),
            shooting_star_length: self.shooting_star_length.clamp(0.005, 0.2),
            shooting_star_style: match self.shooting_star_style {
                ShootingStarStyle::Meteor => shooting_star_style::METEOR,
                ShootingStarStyle::Star => shooting_star_style::STAR,
            },
            shooting_star_flare: self.shooting_star_flare.max(0.0),
            shooting_star_trail: self.shooting_star_trail.max(0.0),
            shooting_star_afterglow: self.shooting_star_afterglow.max(0.0),
            shooting_star_heat: self.shooting_star_heat.clamp(0.0, 1.0),
            constellation_lines_enabled: u32::from(self.constellation_lines),
            constellation_brightness: self.constellation_brightness.max(0.0),
            constellation_reach: self.constellation_reach.clamp(0.05, 3.0),
            constellation_selectivity: self.constellation_selectivity.clamp(0.0, 8.0),
            // The words once reserved for a moon carry the sky texture layer.
            // Sky emitters (the moon) are authored by LightComponents.
            sky_texture_source: self.sky_texture_source(),
            sky_texture_intensity: self.sky_texture_intensity.max(0.0),
            sky_texture_opacity: self.sky_texture_opacity.clamp(0.0, 1.0),
            sky_texture_yaw: self.sky_texture_yaw_deg.to_radians(),
            sky_texture_pitch: self.sky_texture_pitch_deg.to_radians(),
            sky_texture_roll: self.sky_texture_roll_deg.to_radians(),
            aerial_extra_density: self.aerial_perspective_density.max(0.0) - 1.0,
            aerial_start_km: self.aerial_haze_start_m.max(0.0) * 0.001,
            cloud_own_wind: u32::from(!self.cloud_use_global_wind),
            sun_light: self.sun_light,
            clouds_unshaded_sun: u32::from(!self.clouds_shade_the_sun),
            miss_ground_black: u32::from(self.below_horizon == BelowHorizon::Black),
            ..AtmosphereRow::earth()
        }
        .with_clouds(self.cloud_layer())
        .with_cloud_decks(
            &(self.cloud_decks.iter())
                .map(CloudDeck::to_row)
                .collect::<Vec<_>>(),
        );
        let row = AtmosphereRow {
            clouds_enabled: u32::from(self.clouds_enabled),
            ..row
        };
        match self.placement {
            AtmospherePlacement::OpenSpace => row.in_open_space(),
            _ => row,
        }
    }
}

// The plugin's root crate registers the class.
#[world_component]
impl AtmosphereComponent {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_earths_air_on_flat_ground() {
        let row = AtmosphereComponent::default().to_row();
        let earth = AtmosphereRow::earth();
        assert_eq!(row.placement, placement::GROUND_AT_ORIGIN);
        assert_eq!(row.center, [0.0; 3]);
        assert!((row.bottom_radius - earth.bottom_radius).abs() < 1e-3);
        assert!((row.top_radius - earth.top_radius).abs() < 1e-3);
        assert!((row.sun_angular_radius - earth.sun_angular_radius).abs() < 1e-6);
        assert_eq!(row.rayleigh_scattering, earth.rayleigh_scattering);
        assert_eq!(row.enabled, 1);
    }

    /// The decks an author adds are the row's and the other way round, as many
    /// as a sky has room for; a sky has none by itself, nor in what it saves.
    #[test]
    fn a_sky_has_the_decks_that_are_added() {
        let sky = AtmosphereComponent::default();
        assert_eq!(sky.to_row().cloud_decks, AtmosphereRow::earth().cloud_decks);
        assert!(!serde_json::to_string(&sky).unwrap().contains("cloud_decks"));
        let deck = |bottom_km| CloudDeck {
            bottom_km,
            top_km: bottom_km + 3.0,
            ..Default::default()
        };
        let sky = AtmosphereComponent {
            cloud_decks: vec![deck(6.0), deck(12.0), deck(20.0), deck(30.0)],
            ..sky
        };
        let row = sky.to_row();
        assert_eq!(row.cloud_decks.map(|deck| deck.bottom), [6.0, 12.0, 20.0]);
        assert_eq!(
            AtmosphereComponent::from_row(&row).cloud_decks,
            sky.cloud_decks[..3]
        );
        let kept: AtmosphereComponent =
            serde_json::from_str(&serde_json::to_string(&sky).unwrap()).unwrap();
        assert_eq!(kept.cloud_decks, sky.cloud_decks);
    }

    /// Shading the sun is the default, stored as zero so a zeroed row keeps it,
    /// and is apart from whether the clouds are drawn.
    #[test]
    fn clouds_shade_the_sun_unless_told_not_to() {
        let shading = AtmosphereComponent {
            clouds_enabled: true,
            ..Default::default()
        };
        assert!(shading.clouds_shade_the_sun);
        assert_eq!(shading.to_row().clouds_unshaded_sun, 0);
        let row = AtmosphereComponent {
            clouds_shade_the_sun: false,
            ..shading
        }
        .to_row();
        assert_eq!((row.clouds_unshaded_sun, row.clouds_enabled), (1, 1));
        assert!(!AtmosphereComponent::from_row(&row).clouds_shade_the_sun);
    }

    /// The sunlit ground is the default, stored as zero so a zeroed row keeps
    /// it; black leaves the ground's albedo, which the sky above is made with.
    #[test]
    fn below_the_horizon_is_the_ground_unless_told_black() {
        let lit = AtmosphereComponent::default();
        assert_eq!(lit.below_horizon, BelowHorizon::SunlitGround);
        assert_eq!(lit.to_row().miss_ground_black, 0);
        let row = AtmosphereComponent {
            below_horizon: BelowHorizon::Black,
            ..lit
        }
        .to_row();
        assert_eq!(row.miss_ground_black, 1);
        assert_eq!(row.ground_albedo, AtmosphereRow::earth().ground_albedo);
        assert_eq!(
            AtmosphereComponent::from_row(&row).below_horizon,
            BelowHorizon::Black
        );
    }

    #[test]
    fn a_planet_is_placed_at_its_owner_by_the_join() {
        let component = AtmosphereComponent {
            placement: AtmospherePlacement::PlanetAtOwner,
            planet_radius_km: 1737.0,
            thickness_km: 40.0,
            ..Default::default()
        };
        let row = component.to_row();
        assert_eq!(row.placement, placement::CENTER);
        assert_eq!(
            row.center, [0.0; 3],
            "local: the join adds the owner's position"
        );
        assert_eq!((row.bottom_radius, row.top_radius), (1737.0, 1777.0));
        let disabled = AtmosphereComponent {
            enabled: false,
            ..component
        };
        assert_eq!(disabled.to_row().enabled, 0);
    }

    /// A level in space has the night sky and nothing else: no ball where a
    /// planet would be, no air and no clouds, whatever the other properties
    /// say.
    #[test]
    fn open_space_has_stars_and_no_planet() {
        let row = AtmosphereComponent {
            placement: AtmospherePlacement::OpenSpace,
            clouds_enabled: true,
            ..Default::default()
        }
        .to_row();
        assert_eq!(row.placement, placement::OPEN_SPACE);
        assert_eq!(row.rayleigh_scattering, [0.0; 3]);
        assert_eq!(row.mie_scattering, [0.0; 3]);
        assert_eq!(row.mie_absorption, [0.0; 3]);
        assert_eq!(row.ozone_absorption, [0.0; 3]);
        assert_eq!(row.ground_albedo, [0.0; 3]);
        assert_eq!(row.clouds_enabled, 0);
        assert!(row.bottom_radius <= 0.001 && row.top_radius > row.bottom_radius);
        assert_eq!((row.enabled, row.night_sky_enabled), (1, 1));
    }

    /// Today's sky keeps the meteor look and draws no lines; the other
    /// look and the lines reach the row only when chosen.
    #[test]
    fn shooting_star_style_and_constellations_are_opt_in() {
        let row = AtmosphereComponent::default().to_row();
        assert_eq!(row.shooting_star_style, shooting_star_style::METEOR);
        assert_eq!(row.constellation_lines_enabled, 0);
        let old: AtmosphereComponent =
            serde_json::from_value(serde_json::json!({ "star_count": 500.0 })).unwrap();
        assert_eq!(old.shooting_star_style, ShootingStarStyle::Meteor);
        assert!(!old.constellation_lines);

        let chosen = AtmosphereComponent {
            shooting_star_style: ShootingStarStyle::Star,
            shooting_star_flare: 2.0,
            shooting_star_trail: 0.0,
            shooting_star_afterglow: 1.5,
            shooting_star_heat: 4.0,
            constellation_lines: true,
            constellation_brightness: 0.2,
            constellation_reach: 9.0,
            constellation_selectivity: 2.0,
            ..Default::default()
        };
        let row = chosen.to_row();
        assert_eq!(row.shooting_star_style, shooting_star_style::STAR);
        assert_eq!(
            (row.shooting_star_flare, row.shooting_star_trail),
            (2.0, 0.0)
        );
        assert_eq!(
            (row.shooting_star_afterglow, row.shooting_star_heat),
            (1.5, 1.0)
        );
        assert_eq!(row.constellation_lines_enabled, 1);
        assert_eq!(
            (row.constellation_reach, row.constellation_selectivity),
            (3.0, 2.0)
        );
        let back = AtmosphereComponent::from_row(&row).to_row();
        assert_eq!(
            (back.shooting_star_style, back.constellation_lines_enabled),
            (row.shooting_star_style, row.constellation_lines_enabled),
        );
        assert_eq!(back.shooting_star_afterglow, row.shooting_star_afterglow);
        assert_eq!(back.constellation_reach, row.constellation_reach);
    }

    #[test]
    fn clouds_are_authored_on_the_atmosphere() {
        let row = AtmosphereComponent::default().to_row();
        assert_eq!(row.clouds_enabled, 0, "no clouds by default");
        let clouds = AtmosphereComponent {
            clouds_enabled: true,
            cloud_coverage: 0.7,
            cloud_bottom_km: 1.0,
            cloud_top_km: 3.0,
            cloud_wind: [5.0, 0.0, -2.0],
            cloud_use_global_wind: false,
            ..Default::default()
        };
        let row = clouds.to_row();
        assert_eq!(row.cloud_own_wind, 1);
        assert!(!AtmosphereComponent::from_row(&row).cloud_use_global_wind);
        assert_eq!(row.clouds_enabled, 1);
        assert_eq!(
            (row.cloud_bottom, row.cloud_top, row.cloud_coverage),
            (1.0, 3.0, 0.7)
        );
        assert_eq!(row.cloud_wind, [5.0, 0.0, -2.0]);
        assert_eq!(
            AtmosphereComponent::from_row(&row).to_row().clouds(),
            row.clouds(),
            "the clouds round-trip"
        );
    }
}
