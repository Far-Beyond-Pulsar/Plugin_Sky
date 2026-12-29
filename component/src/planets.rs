//! The skies of the planets, to begin one from: the air, the ground's colour,
//! the sun's size there and the clouds.

use pulsar_reflection::Reflectable;
use pulsar_scenedb::{Entity, World};
use serde::{Deserialize, Serialize};

use crate::{AtmosphereComponent, AtmospherePlacement};
use helio_pass_sky::AtmosphereRow;

/// Whose sky it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum SkyKind {
    /// The numbers of the component, whatever they are.
    #[default]
    Custom,
    Earth,
    /// Thin and dusty.
    Mars,
    /// Closed clouds of acid over air so deep that its ground is orange.
    Venus,
    /// An orange haze over a few heaps of methane cloud.
    Titan,
    /// No ground: belts of brown and white over clouds of water.
    Jupiter,
    /// No ground: Jupiter's clouds, deeper down under a golden haze.
    Saturn,
    /// No ground: blue air over a closed deck, with white clouds high in it.
    Neptune,
}

/// The properties that a kind of sky brings, and that make it Custom when one
/// of them changes.
pub const SKY_NUMBERS: &[&str] = &[
    "planet_radius_km",
    "thickness_km",
    "ground_albedo",
    "sun_angular_radius_deg",
    "rayleigh_scattering",
    "rayleigh_scale_height_km",
    "mie_scattering",
    "mie_absorption",
    "mie_scale_height_km",
    "mie_anisotropy",
    "ozone_absorption",
    "ozone_center_km",
    "ozone_width_km",
    "cloud_bottom_km",
    "cloud_top_km",
    "cloud_coverage",
    "cloud_type",
    "cloud_extinction_per_km",
    "cloud_weather_km",
    "cloud_shape_km",
    "cloud_detail_km",
    "cloud_erosion",
    "cloud_decks",
    "cloud_wind",
    "cloud_albedo",
    "cloud_pole",
    "cloud_circulation",
    "cloud_circulation_cells",
    "cloud_synoptic_km",
    "cloud_storminess",
    "cloud_mesoscale_km",
    "cloud_cirrus",
    "cloud_cirrus_km",
];

impl SkyKind {
    pub const ALL: [Self; 8] = [
        Self::Custom,
        Self::Earth,
        Self::Mars,
        Self::Venus,
        Self::Titan,
        Self::Jupiter,
        Self::Saturn,
        Self::Neptune,
    ];

    fn row(self) -> Option<AtmosphereRow> {
        Some(match self {
            Self::Custom => return None,
            Self::Earth => AtmosphereRow::earth(),
            Self::Mars => AtmosphereRow::mars(),
            Self::Venus => AtmosphereRow::venus(),
            Self::Titan => AtmosphereRow::titan(),
            Self::Jupiter => AtmosphereRow::jupiter(),
            Self::Saturn => AtmosphereRow::saturn(),
            Self::Neptune => AtmosphereRow::neptune(),
        })
    }
}

impl AtmosphereComponent {
    /// Writes the numbers of its kind into it. Custom keeps its own. The night,
    /// the rain, how the weather runs and where the planet is stay as they are,
    /// and so does the size of a planet that is an object of the level. An Earth
    /// may have clouds or not, so it keeps that too.
    pub fn take_numbers(&mut self) {
        let Some(row) = self.kind.row() else { return };
        let from = Self::from_row(&row);
        let earth = self.kind == SkyKind::Earth;
        *self = Self {
            planet_radius_km: if self.placement == AtmospherePlacement::PlanetAtOwner {
                self.planet_radius_km
            } else {
                from.planet_radius_km
            },
            thickness_km: from.thickness_km,
            ground_albedo: from.ground_albedo,
            sun_angular_radius_deg: from.sun_angular_radius_deg,
            rayleigh_scattering: from.rayleigh_scattering,
            rayleigh_scale_height_km: from.rayleigh_scale_height_km,
            mie_scattering: from.mie_scattering,
            mie_absorption: from.mie_absorption,
            mie_scale_height_km: from.mie_scale_height_km,
            mie_anisotropy: from.mie_anisotropy,
            ozone_absorption: from.ozone_absorption,
            ozone_center_km: from.ozone_center_km,
            ozone_width_km: from.ozone_width_km,
            clouds_enabled: if earth {
                self.clouds_enabled
            } else {
                from.clouds_enabled
            },
            cloud_bottom_km: from.cloud_bottom_km,
            cloud_top_km: from.cloud_top_km,
            cloud_coverage: from.cloud_coverage,
            cloud_type: from.cloud_type,
            cloud_extinction_per_km: from.cloud_extinction_per_km,
            cloud_weather_km: from.cloud_weather_km,
            cloud_shape_km: from.cloud_shape_km,
            cloud_detail_km: from.cloud_detail_km,
            cloud_erosion: from.cloud_erosion,
            cloud_decks: from.cloud_decks,
            cloud_wind: from.cloud_wind,
            cloud_albedo: from.cloud_albedo,
            cloud_pole: from.cloud_pole,
            cloud_circulation: from.cloud_circulation,
            cloud_circulation_cells: from.cloud_circulation_cells,
            cloud_synoptic_km: from.cloud_synoptic_km,
            cloud_storminess: from.cloud_storminess,
            cloud_mesoscale_km: from.cloud_mesoscale_km,
            cloud_cirrus: from.cloud_cirrus,
            cloud_cirrus_km: from.cloud_cirrus_km,
            ..self.clone()
        };
    }
}

#[pulsar_scenedb::component_methods]
impl AtmosphereComponent {
    /// Makes this the sky of a planet (`Earth`, `Mars`, `Venus`, `Titan`,
    /// `Jupiter`, `Saturn`, `Neptune`), with its numbers to change from there.
    #[world_method(category = "Atmosphere")]
    fn begin_from(world: &mut World, entity: Entity, kind: String) -> Result<(), String> {
        let known = SkyKind::ALL
            .into_iter()
            .find(|known| format!("{known:?}").eq_ignore_ascii_case(&kind))
            .filter(|kind| *kind != SkyKind::Custom)
            .ok_or_else(|| format!("no sky is called {kind:?}"))?;
        let mut sky = world
            .get_mut::<AtmosphereComponent>(entity)
            .ok_or("the object has no atmosphere")?;
        sky.kind = known;
        sky.take_numbers();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BelowHorizon;

    /// The properties that a kind of sky changes are those that make it Custom,
    /// and an author's own choices stay.
    #[test]
    fn a_kind_brings_its_numbers_and_nothing_else() {
        let mine = AtmosphereComponent {
            star_count: 77.0,
            rain_mm_per_hour: 3.0,
            weather_speed: 10.0,
            below_horizon: BelowHorizon::Black,
            ..AtmosphereComponent::default()
        };
        let before = serde_json::to_value(&mine).unwrap();
        for kind in SkyKind::ALL {
            let mut sky = AtmosphereComponent {
                kind,
                ..mine.clone()
            };
            sky.take_numbers();
            let after = serde_json::to_value(&sky).unwrap();
            for (name, value) in after.as_object().unwrap() {
                let known = SKY_NUMBERS.contains(&name.as_str())
                    || ["kind", "clouds_enabled"].contains(&name.as_str());
                assert!(
                    known || before.get(name) == Some(value),
                    "{kind:?} changes {name}"
                );
            }
            for name in SKY_NUMBERS {
                assert!(
                    after.get(name).is_some() || *name == "cloud_decks",
                    "no property is called {name}"
                );
            }
            // What the sky draws is the planet's own row.
            if let Some(row) = kind.row() {
                let drawn = sky.to_row();
                assert_eq!(drawn.rayleigh_scattering, row.rayleigh_scattering);
                assert_eq!(drawn.cloud_decks, row.cloud_decks, "{kind:?}");
            }
        }
    }

    #[test]
    fn a_planet_of_the_level_keeps_its_size() {
        let mut world = World::default();
        let sky = world.spawn();
        world.insert(
            sky,
            AtmosphereComponent {
                placement: AtmospherePlacement::PlanetAtOwner,
                planet_radius_km: 60.0,
                ..AtmosphereComponent::default()
            },
        );
        AtmosphereComponent::begin_from(&mut world, sky, "jupiter".into()).unwrap();
        let sky = world.get::<AtmosphereComponent>(sky).unwrap();
        assert_eq!((sky.kind, sky.planet_radius_km), (SkyKind::Jupiter, 60.0));
        assert_eq!(sky.cloud_decks.len(), 2);
    }

    /// A level from before skies had kinds has numbers of its own.
    #[test]
    fn a_sky_saved_without_a_kind_is_custom() {
        let sky: AtmosphereComponent = serde_json::from_str("{}").unwrap();
        assert_eq!(sky.kind, SkyKind::Custom);
        assert_eq!(AtmosphereComponent::default().kind, SkyKind::Earth);
    }
}
