//! The skies of the planets: their air, their clouds and how these colour it.
//!
//! The air's scattering is that of its gas at the pressure and the temperature
//! of the lowest level drawn. A planet without ground has none there either:
//! its `bottom_radius` is a level under its deepest clouds, where the air is
//! dark, and its clouds and the air over them are what is seen of it.

use crate::{AtmosphereRow, CloudDeck, CloudLayer, PlanetWeather};

/// Rayleigh scattering for `green` per km: bluer light by its fourth power.
fn rayleigh(green: f32) -> [f32; 3] {
    [0.428 * green, green, 2.441 * green]
}

fn deck(band: [f32; 2], coverage: f32, kind: f32, extinction: f32, albedo: [f32; 3]) -> CloudDeck {
    CloudDeck {
        bottom: band[0],
        top: band[1],
        coverage,
        kind,
        albedo,
        extinction,
        shape_scale: 1.2 * (band[1] - band[0]),
        erosion: 0.35,
        pad: [0.0; 2],
    }
}

impl AtmosphereRow {
    /// Venus: closed clouds of sulphuric acid 48 to 68 km up, and under them
    /// air so dense that it is orange.
    pub fn venus() -> Self {
        Self {
            rayleigh_scattering: rayleigh(1.55),
            rayleigh_scale_height: 11.0,
            mie_scattering: [2.0e-3; 3],
            mie_scale_height: 20.0,
            mie_absorption: [0.0, 0.1e-3, 0.5e-3],
            mie_g: 0.7,
            // Sulphur's vapour takes the blue under the clouds.
            ozone_absorption: [0.0, 4.0e-3, 30.0e-3],
            ozone_center: 15.0,
            ozone_width: 60.0,
            ground_albedo: [0.22, 0.15, 0.09],
            bottom_radius: 6051.8,
            top_radius: 6251.8,
            sun_angular_radius: 0.00646,
            ..Self::earth()
        }
        .with_clouds(CloudLayer {
            bottom_km: 48.0,
            top_km: 68.0,
            coverage: 1.0,
            kind: 0.15,
            extinction: 3.0,
            weather_km: 120.0,
            shape_km: 18.0,
            detail_km: 3.0,
            wind: [100.0, 0.0, 0.0],
            albedo: [0.9998, 0.995, 0.90],
            erosion: 0.3,
            weather: PlanetWeather {
                pole: [0.0, 1.0, 0.0],
                circulation: 0.3,
                circulation_cells: 1.0,
                synoptic_km: 5000.0,
                storminess: 0.3,
                mesoscale_km: 400.0,
                cirrus: 0.0,
                cirrus_km: 75.0,
                ..PlanetWeather::earth()
            },
            ..CloudLayer::cumulus()
        })
    }

    /// Titan: an orange haze hundreds of km deep over a few heaps of methane
    /// cloud.
    pub fn titan() -> Self {
        Self {
            rayleigh_scattering: rayleigh(0.059),
            rayleigh_scale_height: 20.0,
            mie_scattering: [0.030, 0.028, 0.018],
            mie_scale_height: 55.0,
            mie_absorption: [0.002, 0.010, 0.032],
            mie_g: 0.65,
            ozone_absorption: [0.0; 3],
            ground_albedo: [0.14, 0.09, 0.05],
            bottom_radius: 2574.7,
            top_radius: 3074.7,
            sun_angular_radius: 0.00049,
            ..Self::earth()
        }
        .with_clouds(CloudLayer {
            bottom_km: 8.0,
            top_km: 30.0,
            coverage: 0.12,
            kind: 0.9,
            extinction: 6.0,
            weather_km: 90.0,
            shape_km: 20.0,
            detail_km: 3.0,
            wind: [4.0, 0.0, 1.0],
            albedo: [0.999; 3],
            erosion: 0.4,
            weather: PlanetWeather {
                pole: [0.0, 1.0, 0.0],
                circulation_cells: 1.0,
                synoptic_km: 1200.0,
                mesoscale_km: 200.0,
                cirrus: 0.0,
                cirrus_km: 45.0,
                ..PlanetWeather::earth()
            },
            ..CloudLayer::cumulus()
        })
    }

    /// Jupiter: no ground, and three decks of clouds. White ammonia is over
    /// brown ammonium hydrosulphide in belts and zones, and that over water.
    pub fn jupiter() -> Self {
        Self {
            rayleigh_scattering: rayleigh(20.0e-3),
            rayleigh_scale_height: 28.0,
            mie_scattering: [3.0e-3, 3.0e-3, 2.8e-3],
            mie_scale_height: 40.0,
            mie_absorption: [0.02e-3, 0.15e-3, 0.6e-3],
            mie_g: 0.7,
            // What colours the haze over the clouds takes blue.
            ozone_absorption: [0.2e-3, 3.2e-3, 12.0e-3],
            ozone_center: 60.0,
            ozone_width: 50.0,
            ground_albedo: [0.10, 0.08, 0.07],
            bottom_radius: 71_425.0,
            top_radius: 71_825.0,
            sun_angular_radius: 0.0009,
            ..Self::earth()
        }
        .with_clouds(CloudLayer {
            bottom_km: 52.0,
            top_km: 64.0,
            coverage: 0.5,
            kind: 0.4,
            extinction: 2.5,
            weather_km: 150.0,
            shape_km: 15.0,
            detail_km: 2.0,
            wind: [100.0, 0.0, 0.0],
            albedo: [0.9995, 0.996, 0.975],
            erosion: 0.4,
            weather: PlanetWeather {
                pole: [0.0, 1.0, 0.0],
                circulation: 3.0,
                circulation_cells: 7.0,
                synoptic_km: 8000.0,
                storminess: 0.5,
                mesoscale_km: 600.0,
                cirrus: 0.0,
                cirrus_km: 80.0,
                ..PlanetWeather::earth()
            },
            ..CloudLayer::cumulus()
        })
        .with_cloud_decks(&[
            deck([27.0, 42.0], 0.985, 0.3, 2.0, [0.993, 0.945, 0.80]),
            deck([5.0, 24.0], 0.7, 0.9, 5.0, [0.999; 3]),
        ])
    }

    /// Saturn: Jupiter's clouds deeper down, under a golden haze.
    pub fn saturn() -> Self {
        Self {
            rayleigh_scattering: rayleigh(44.0e-3),
            rayleigh_scale_height: 95.0,
            mie_scattering: [0.150, 0.146, 0.130],
            mie_scale_height: 95.0,
            mie_absorption: [0.8e-3, 7.0e-3, 40.0e-3],
            mie_g: 0.7,
            ozone_absorption: [0.0; 3],
            ground_albedo: [0.10, 0.08, 0.06],
            bottom_radius: 60_020.0,
            top_radius: 60_820.0,
            sun_angular_radius: 0.00049,
            ..Self::earth()
        }
        .with_clouds(CloudLayer {
            bottom_km: 170.0,
            top_km: 195.0,
            coverage: 0.8,
            kind: 0.25,
            extinction: 1.2,
            weather_km: 200.0,
            shape_km: 30.0,
            detail_km: 4.0,
            wind: [300.0, 0.0, 0.0],
            albedo: [0.9995, 0.993, 0.96],
            erosion: 0.35,
            weather: PlanetWeather {
                pole: [0.0, 1.0, 0.0],
                circulation: 2.0,
                circulation_cells: 8.0,
                synoptic_km: 6000.0,
                storminess: 0.2,
                mesoscale_km: 700.0,
                cirrus: 0.0,
                cirrus_km: 230.0,
                ..PlanetWeather::earth()
            },
            ..CloudLayer::cumulus()
        })
        .with_cloud_decks(&[
            deck([105.0, 135.0], 0.985, 0.3, 1.2, [0.993, 0.945, 0.80]),
            deck([10.0, 60.0], 0.7, 0.9, 2.5, [0.999; 3]),
        ])
    }

    /// Neptune: blue from the methane in its air, with white methane clouds
    /// high over a closed deck of hydrogen sulphide.
    pub fn neptune() -> Self {
        Self {
            rayleigh_scattering: rayleigh(36.0e-3),
            rayleigh_scale_height: 30.0,
            mie_scattering: [2.0e-3; 3],
            mie_scale_height: 30.0,
            mie_absorption: [0.2e-3, 0.1e-3, 0.1e-3],
            mie_g: 0.7,
            // Methane takes the red.
            ozone_absorption: [60.0e-3, 7.0e-3, 0.3e-3],
            ozone_center: 0.0,
            ozone_width: 80.0,
            ground_albedo: [0.03, 0.05, 0.07],
            bottom_radius: 24_720.0,
            top_radius: 25_020.0,
            sun_angular_radius: 0.000155,
            ..Self::earth()
        }
        .with_clouds(CloudLayer {
            bottom_km: 38.0,
            top_km: 46.0,
            coverage: 0.15,
            kind: 0.4,
            extinction: 1.5,
            weather_km: 200.0,
            shape_km: 12.0,
            detail_km: 2.0,
            wind: [-300.0, 0.0, 0.0],
            albedo: [0.9998; 3],
            erosion: 0.5,
            weather: PlanetWeather {
                pole: [0.0, 1.0, 0.0],
                circulation: 0.8,
                circulation_cells: 3.0,
                synoptic_km: 5000.0,
                storminess: 0.5,
                mesoscale_km: 500.0,
                cirrus: 0.3,
                cirrus_km: 60.0,
                ..PlanetWeather::earth()
            },
            ..CloudLayer::cumulus()
        })
        .with_cloud_decks(&[deck([4.0, 14.0], 0.95, 0.15, 2.0, [0.97, 0.985, 0.99])])
    }
}
