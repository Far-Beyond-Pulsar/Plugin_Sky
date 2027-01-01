//! The atmosphere's rendering half: its source row, the join that places it and
//! the passes.

use super::*;

use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;

/// Where the atmospheres' source rows live.
pub const ATMOSPHERE_SOURCES_BUFFER: &str = "atmosphere_sources";

/// An atmosphere (`helio_pass_sky::AtmosphereRow` pass row, bit for
/// bit): its centre and placement (`center`; the centre in the owner's
/// space, zero: the join adds the owner's position to a planet placed at its
/// owner), Rayleigh and Mie scattering, Mie and ozone absorption (`media`),
/// ground albedo and ozone width (`ground`), and planet and atmosphere
/// radii, sun size and enabled flag (`shell`; `enabled` 0 when the authored
/// component is disabled), the other decks of clouds (`deck_1` to `deck_3`), the cloud
/// layer (`clouds`) and its weather
/// (`weather`), followed by the night-sky controls (`night`), the aerial
/// density (`air`), the sun and the sky's turn (`sun_and_turn`), and the
/// shooting stars' style and the constellation lines (`meteors_and_lines`), and
/// how the planet is turned (`planet_turn`, zero: the join writes it).
/// The placement
/// and enabled words are `u32`s, kept as bits.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "atmosphere_sources")]
pub struct AtmosphereSourceRow {
    #[gpu]
    pub center: [f32; 4],
    #[gpu]
    pub media: [f32; 16],
    #[gpu]
    pub ground: [f32; 4],
    #[gpu]
    pub shell: [f32; 4],
    #[gpu]
    pub deck_1: [[f32; 4]; 3],
    #[gpu]
    pub deck_2: [[f32; 4]; 3],
    #[gpu]
    pub deck_3: [[f32; 4]; 3],
    #[gpu]
    pub clouds: [f32; 16],
    #[gpu]
    pub weather: [f32; 16],
    #[gpu]
    pub night: [f32; 16],
    /// The aerial perspective density less one, its start distance in km,
    /// whether the clouds keep their own wind and the space it is in (`u32`s;
    /// the join writes the space).
    #[gpu]
    pub air: [f32; 4],
    /// The sun (a `u32`: `row + 1`, `0` = brightest), then how the night sky
    /// is turned: yaw, pitch and roll (radians).
    #[gpu]
    pub sun_and_turn: [f32; 4],
    /// The shooting stars' style (a `u32`), flare, train, afterglow and heat,
    /// then the constellation lines (on (a `u32`), brightness, reach,
    /// selectivity), then padding.
    #[gpu]
    pub meteors_and_lines: [f32; 12],
    #[gpu]
    pub planet_turn: [f32; 4],
}

impl AtmosphereSourceRow {
    pub fn of(atmosphere: &AtmosphereComponent) -> Self {
        bytemuck::pod_read_unaligned(bytemuck::bytes_of(&atmosphere.to_row()))
    }
}

fn atmosphere_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: SceneDB reaches this only through the authored component's own
    // `ComponentId`, with a pointer to a live value.
    let authored = unsafe { &*(data as *const AtmosphereComponent) };
    // The pass reads the row on the GPU; the CPU needs the sky texture to keep
    // resident, so announce it alongside the row.
    let texture = authored.sky_texture_source();
    let night = authored.night_sky_enabled || texture != helio_pass_sky::sky_texture::source::NONE;
    helio_pass_sky::sky_texture::set_requested(row, (authored.enabled && night).then_some(texture));
    pulsar_scenedb::gpu::write_derived_row(
        mirror,
        row,
        &AtmosphereSourceRow::of(authored),
        is_new_insert,
    );
}

fn atmosphere_clear(mirror: &GpuMirrorHandle, row: u32) {
    helio_pass_sky::sky_texture::set_requested(row, None);
    pulsar_scenedb::gpu::clear_derived_row::<AtmosphereSourceRow>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<AtmosphereComponent>,
        dispatch: atmosphere_dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<AtmosphereComponent>,
        clear: atmosphere_clear,
    }
}

/// Where what the game says of its clouds lives.
pub const CLOUD_STATE_SOURCES_BUFFER: &str = "cloud_state_sources";

/// What the game says of a sky's clouds
/// ([`helio_pass_sky::changes::CloudState`], bit for bit), on the sky's
/// component's instance while a game is played ([`crate::clouds`]). Never
/// saved.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "cloud_state_sources")]
pub struct CloudStateSource {
    #[gpu]
    pub words: [[u32; 48]; 8],
}

impl CloudStateSource {
    pub fn of(state: &helio_pass_sky::changes::CloudState) -> Self {
        Self {
            words: bytemuck::cast(state.0),
        }
    }
}

/// Where the lightning that the eye sees lives.
pub const FLASH_SOURCES_BUFFER: &str = "sky_flash_sources";

/// Lightning of the sky over the eye ([`helio_pass_sky::flashes::Flashes`], bit
/// for bit), on that sky's component's instance ([`crate::lightning`]). Never
/// saved.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "sky_flash_sources")]
pub struct FlashSource {
    /// The rows of eight flashes. Their seeds are `u32`s, kept as bits.
    #[gpu]
    pub first: [f32; 16],
    #[gpu]
    pub second: [f32; 16],
    #[gpu]
    pub third: [f32; 16],
    #[gpu]
    pub fourth: [f32; 16],
    #[gpu]
    pub fifth: [f32; 16],
    #[gpu]
    pub sixth: [f32; 16],
}

impl FlashSource {
    pub fn of(flashes: &helio_pass_sky::flashes::Flashes) -> Self {
        bytemuck::cast(*flashes)
    }
}

/// Which weather map a sky has: no two are the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WeatherMapKey(pub u128);

impl pulsar_scenedb::handle_ledger::ContentAddressed for WeatherMapKey {
    fn content_id(&self) -> pulsar_scenedb::handle_ledger::HandleId {
        pulsar_scenedb::handle_ledger::HandleId(self.0)
    }
}

/// The weather that is simulated for a sky, for the passes
/// ([`helio_pass_sky::atmosphere::WEATHER_CELLS`]), on the sky's component's
/// instance ([`crate::weather`]). Never saved.
#[derive(SceneStore, Clone, Debug)]
pub struct WeatherMapSource {
    pub key: WeatherMapKey,
    #[gpu(buffer = "sky_weather_cells", mirror = Once, content_id = "key")]
    pub cells: std::sync::Arc<[[u32; 4]]>,
}

impl WeatherMapSource {
    pub fn of(map: &helio_pass_sky::weather_map::WeatherMap) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static MADE: AtomicU64 = AtomicU64::new(1);
        // Keeps them apart from the keys of anything else.
        const WEATHER: u128 = 0x7765_6174 << 96;
        Self {
            key: WeatherMapKey(WEATHER | u128::from(MADE.fetch_add(1, Ordering::Relaxed))),
            cells: map.cells().clone(),
        }
    }
}

/// Registers the SceneDB columns the row join reads: the atmosphere source
/// rows', those of the clouds in play and the weather's.
pub fn register_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    AtmosphereSourceRow::register_gpu_columns_growable(store, 4, device);
    CloudStateSource::register_gpu_columns_growable(store, 1, device);
    FlashSource::register_gpu_columns_growable(store, 1, device);
    WeatherMapSource::register_gpu_columns_growable(store, 1, device);
}

/// The sky's row join: places a planet's atmosphere at its owner, and has the
/// level's wind carry the clouds
/// (`helio_pass_sky::scene_rows`).
pub fn derivation(
    device: &wgpu::Device,
    keys: helio_scene_join::RowJoinKeys,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    Box::new(helio_pass_sky::scene_rows::scene_rows(
        device,
        keys,
        helio_scene_join::BufferKey::of(ATMOSPHERE_SOURCES_BUFFER),
        helio_scene_join::BufferKey::of(CLOUD_STATE_SOURCES_BUFFER),
        helio_scene_join::BufferKey::of(FLASH_SOURCES_BUFFER),
    ))
}

/// The sky's feature: the atmosphere's tables, the clouds and the sky
/// composite.
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(helio_pass_sky::SkyFeature)
}

/// Wind carries the clouds, and their weather evolves, on the frame clock: with a still camera and no
/// edit, only an animated-content registration keeps a realtime viewport
/// drawing them.
pub fn clouds_drift(world: &pulsar_scenedb::World) -> bool {
    let wind = pulsar_air::wind(world);
    let blows = |sky: &AtmosphereComponent| match wind {
        Some(wind) if sky.cloud_use_global_wind => wind.velocity != Default::default(),
        _ => sky.cloud_wind != [0.0; 3],
    };
    world
        .query::<&AtmosphereComponent>()
        .any(|(instance, sky)| {
            sky.enabled
                && sky.clouds_enabled
                && sky.cloud_coverage > 0.0
                && (blows(sky) || sky.cloud_evolution > 0.0 || sky.weather_speed > 0.0)
                && pulsar_scene_model::attachments::is_enabled(world, instance)
        })
}

/// The changes that can change [`clouds_drift`]'s answer.
pub fn watch_clouds(world: &pulsar_scenedb::World) -> pulsar_scenedb::ChangeCursor {
    world.open_change_cursor::<AtmosphereComponent>()
}

/// Those of the level's wind, which can change it too.
pub fn watch_wind(world: &pulsar_scenedb::World) -> pulsar_scenedb::ChangeCursor {
    pulsar_air::watch(world).unwrap_or_else(|| watch_clouds(world))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_clouds_in_a_wind_keep_the_viewport_drawing() {
        let mut world = pulsar_scenedb::World::new();
        let (owner, entity) = (world.spawn(), world.spawn());
        world.insert(
            entity,
            pulsar_scene_model::attachments::ComponentOwner::new(owner, true),
        );
        let windy = AtmosphereComponent {
            enabled: true,
            clouds_enabled: true,
            cloud_coverage: 0.5,
            cloud_wind: [5.0, 0.0, 0.0],
            ..Default::default()
        };
        for (sky, drifts) in [
            (windy.clone(), true),
            (
                AtmosphereComponent {
                    cloud_wind: [0.0; 3],
                    cloud_evolution: 60.0,
                    ..windy.clone()
                },
                true,
            ),
            (
                AtmosphereComponent {
                    cloud_wind: [0.0; 3],
                    ..windy.clone()
                },
                false,
            ),
            (
                AtmosphereComponent {
                    cloud_coverage: 0.0,
                    ..windy.clone()
                },
                false,
            ),
        ] {
            world.insert(entity, sky);
            assert_eq!(clouds_drift(&world), drifts);
        }
        world.insert(entity, windy);
        pulsar_scene_model::attachments::set_enabled(&mut world, entity, false);
        assert!(!clouds_drift(&world), "a disabled instance holds still");
    }

    #[test]
    fn rows_have_the_documented_word_counts() {
        assert_eq!(std::mem::size_of::<AtmosphereSourceRow>(), 136 * 4);
        assert_eq!(
            std::mem::size_of::<helio_pass_sky::AtmosphereRow>(),
            136 * 4
        );
        assert_eq!(
            std::mem::size_of::<AtmosphereSourceRow>() as u64,
            helio_pass_sky::scene_rows::ATMOSPHERE_SOURCE_ROW_BYTES
        );
    }

    /// Today's look is a density of 1, stored as zero so a zeroed row keeps it
    /// (Pulsar-Native#2260).
    #[test]
    fn the_aerial_perspective_density_reaches_the_row() {
        let mut atmosphere = AtmosphereComponent::default();
        assert_eq!(atmosphere.aerial_perspective_density, 1.0);
        assert_eq!(atmosphere.to_row().aerial_extra_density, 0.0);
        atmosphere.aerial_perspective_density = 4.0;
        let row = atmosphere.to_row();
        assert_eq!(row.aerial_extra_density, 3.0);
        assert_eq!(AtmosphereSourceRow::of(&atmosphere).air[0], 3.0);
        assert_eq!(
            AtmosphereComponent::from_row(&row).aerial_perspective_density,
            4.0
        );
    }

    /// The default leaves a room's air clear (`AERIAL_START_KM`); an authored
    /// start distance reaches the row in kilometres.
    #[test]
    fn the_aerial_perspective_start_reaches_the_row() {
        let mut atmosphere = AtmosphereComponent::default();
        assert_eq!(atmosphere.aerial_haze_start_m, 100.0);
        assert_eq!(
            atmosphere.to_row().aerial_start_km,
            helio_pass_sky::AERIAL_START_KM
        );
        atmosphere.aerial_haze_start_m = 250.0;
        let row = atmosphere.to_row();
        assert!((row.aerial_start_km - 0.25).abs() < 1e-6);
        assert_eq!(
            AtmosphereSourceRow::of(&atmosphere).air[1],
            row.aerial_start_km
        );
        assert!((AtmosphereComponent::from_row(&row).aerial_haze_start_m - 250.0).abs() < 1e-3);
    }

    #[test]
    fn a_disabled_atmosphere_derives_an_inert_row() {
        let mut atmosphere = AtmosphereComponent::default();
        assert_eq!(AtmosphereSourceRow::of(&atmosphere).shell[3].to_bits(), 1);
        atmosphere.enabled = false;
        assert_eq!(AtmosphereSourceRow::of(&atmosphere).shell[3].to_bits(), 0);
    }

    #[test]
    fn an_atmosphere_row_is_the_pass_row_in_its_owners_space() {
        let atmosphere = AtmosphereComponent {
            placement: AtmospherePlacement::PlanetAtOwner,
            planet_radius_km: 6360.0,
            ..Default::default()
        };
        let row = AtmosphereSourceRow::of(&atmosphere);
        assert_eq!(
            bytemuck::bytes_of(&row),
            bytemuck::bytes_of(&atmosphere.to_row())
        );
        assert_eq!(
            &row.center[..3],
            &[0.0; 3],
            "the join adds the owner's position"
        );
        assert_eq!(
            row.center[3].to_bits(),
            helio_pass_sky::atmosphere::placement::CENTER
        );
    }
}
