//! Planets to begin from. The numbers are what is known of each, rounded, and
//! where the model has only one layer for what is many, what makes that layer
//! behave alike.

use crate::physics::{
    Climate, Deck, Drops, Ground, Lightning, Source, Stream, Substance, Sun,
};
use crate::weather::Planet;

/// A planet, its weather and what is under it where nobody says otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct World {
    pub planet: Planet,
    pub climate: Climate,
    pub ground: Ground,
    /// What rises comes from the seas and the soil of its level, where that has
    /// any, and from `ground` where it does not say. Otherwise it is made in the
    /// air or comes from the deep: from `ground` all over.
    pub from_soil: bool,
}

/// Dry ground with `loose` dust on it.
const fn dry(loose: f64) -> Ground {
    Ground {
        height: 0.0,
        wet: 0.0,
        loose,
        soaks: 0.0,
        moist: 0.0,
    }
}

impl World {
    /// Days until its winds and clouds no longer show how they began.
    pub fn settles_days(&self) -> f64 {
        self.climate.ground_days.clamp(20.0, 60.0)
    }

    /// A sea all over.
    pub fn earth() -> Self {
        Self {
            planet: Planet::earth(),
            climate: Climate::default(),
            ground: Ground::SEA,
            from_soil: true,
        }
    }

    /// Cold, thin air and dust storms, as on Mars.
    pub fn desert() -> Self {
        Self {
            planet: Planet {
                radius: 3.39e6,
                turning: 7.09e-5,
                air: 20_000.0,
                gravity: 3.71,
                weight: 0.012,
                heat: 770.0,
                warmest: 240.0,
                warmer: 60.0,
                ..Planet::earth()
            },
            climate: Climate {
                low_at_warmest: 5000.0,
                low_at_coldest: 14_000.0,
                warming_days: 2.0,
                loses: 0.0,
                ground_days: 1.5,
                aloft_days: 6.0,
                swings: 60.0,
                colder: 0.007,
                substances: vec![Substance::dust()],
                storm_size: 2.5e6,
                storm_push: 8.0e-4,
                ..Climate::default()
            },
            ground: dry(1.0),
            from_soil: true,
        }
    }

    /// Methane that rains on a cold moon that turns slowly, as on Titan.
    pub fn methane() -> Self {
        Self {
            planet: Planet {
                radius: 2.575e6,
                turning: 4.56e-6,
                air: 30_000.0,
                gravity: 1.35,
                weight: 4.0,
                heat: 1040.0,
                warmest: 94.0,
                warmer: 10.0,
                ..Planet::earth()
            },
            climate: Climate {
                low_at_warmest: 10_000.0,
                low_at_coldest: 14_000.0,
                warming_days: 60.0,
                loses: 0.0,
                ground_days: 10.0,
                aloft_days: 60.0,
                swings: 1.0,
                colder: 0.0009,
                substances: vec![Substance {
                    name: "methane".into(),
                    source: Source::Rises(20.0),
                    holds: 80.0,
                    each_degree: 0.11,
                    heat: 5.1e5,
                    clouds_from: 0.7,
                    falling_hours: 12.0,
                    stays_below: 0.3,
                    freezes: 88.0,
                    hides: 0.2,
                    in_belts: 0.0,
                    deck: Deck {
                        base: 8000.0,
                        dry: 6000.0,
                        sheet: 1000.0,
                        heap: 5000.0,
                        tower: 15_000.0,
                    },
                    // Titan's thick air and weak pull let large drops down
                    // slowly (Lorenz 1993).
                    drops: Drops {
                        colour: [0.8, 0.9, 1.0],
                        size: 1.8,
                        speed: 0.45,
                    },
                    // None was found on Titan (Fischer et al. 2007).
                    lightning: Lightning {
                        amount: 0.0,
                        ..Lightning::WATER
                    },
                }],
                storm_size: 2.5e6,
                storm_push: 2.0e-5,
                storm_days: 10.0,
                ..Climate::default()
            },
            ground: Ground {
                wet: 0.3,
                ..Ground::SEA
            },
            from_soil: true,
        }
    }

    /// Closed clouds of acid that go round the planet in four days, though it
    /// hardly turns, as on Venus.
    pub fn acid() -> Self {
        Self {
            planet: Planet {
                radius: 6.05e6,
                turning: -3.0e-7,
                air: 20_000.0,
                gravity: 8.87,
                weight: 1.0,
                heat: 900.0,
                warmest: 330.0,
                warmer: 20.0,
                ..Planet::earth()
            },
            climate: Climate {
                low_at_warmest: 10_000.0,
                low_at_coldest: 12_000.0,
                warming_days: 20.0,
                loses: 0.0,
                ground_days: 6.0,
                aloft_days: 100.0,
                below: Stream {
                    equator: -95.0,
                    reach: 1.1,
                    ..Stream::default()
                },
                swings: 0.0,
                colder: 0.0015,
                substances: vec![Substance {
                    name: "acid".into(),
                    source: Source::Rises(0.5),
                    holds: 0.3,
                    // It is made all over the top of the clouds, by light, and not
                    // where it is warm.
                    each_degree: 0.01,
                    heat: 5.8e5,
                    clouds_from: 0.1,
                    falling_hours: 60.0,
                    stays_below: 0.04,
                    freezes: 260.0,
                    hides: 0.01,
                    in_belts: 0.0,
                    deck: Deck {
                        base: 48_000.0,
                        dry: 2000.0,
                        sheet: 12_000.0,
                        heap: 6000.0,
                        tower: 0.0,
                    },
                    drops: Drops {
                        colour: [1.0, 0.82, 0.3],
                        ..Drops::WATER
                    },
                    // What has been heard of it on Venus is rare.
                    lightning: Lightning {
                        colour: [1.0, 0.85, 0.6],
                        amount: 0.25,
                    },
                }],
                storm_size: 6.0e6,
                storm_push: 1.0e-4,
                ..Climate::default()
            },
            ground: Ground::SEA,
            from_soil: false,
        }
    }

    /// No surface: belts, zones and storms that last, as on Jupiter.
    pub fn gas_giant() -> Self {
        let ice = |name: &str,
                   holds: f64,
                   each_degree: f64,
                   heat: f64,
                   hides: f64,
                   in_belts: f64,
                   base: f64,
                   colour: [f64; 3]| {
            Substance {
                name: name.into(),
                source: Source::Rises(6.0),
                holds,
                each_degree,
                heat,
                clouds_from: 0.6,
                falling_hours: 20.0,
                stays_below: hides,
                freezes: 1000.0,
                hides,
                in_belts,
                deck: Deck {
                    base,
                    dry: 5000.0,
                    sheet: 4000.0,
                    heap: 8000.0,
                    tower: 20_000.0,
                },
                drops: Drops {
                    colour,
                    ..Drops::WATER
                },
                lightning: Lightning::WATER,
            }
        };
        Self {
            planet: Planet {
                radius: 7.149e7,
                turning: 1.7585e-4,
                air: 80_000.0,
                gravity: 24.8,
                weight: 0.3,
                heat: 12_000.0,
                warmest: 165.0,
                warmer: 33.0,
                ..Planet::earth()
            },
            climate: Climate {
                low_at_warmest: 40_000.0,
                low_at_coldest: 40_000.0,
                warming_days: 150.0,
                loses: 0.0,
                ground_days: 20.0,
                aloft_days: 2000.0,
                below: Stream {
                    equator: 110.0,
                    reach: 0.13,
                    belts: 35.0,
                    pairs: 3.5,
                },
                swings: 0.0,
                colder: 0.001,
                // Ammonia, ammonium hydrosulphide and water, from the top.
                substances: vec![
                    ice(
                        "ammonia",
                        4.0,
                        0.12,
                        1.4e6,
                        0.05,
                        -0.6,
                        45_000.0,
                        [0.95, 0.95, 0.85],
                    ),
                    ice(
                        "ammonium hydrosulphide",
                        6.0,
                        0.08,
                        1.6e6,
                        0.1,
                        0.0,
                        20_000.0,
                        [1.0, 0.8, 0.55],
                    ),
                    ice("water", 60.0, 0.065, 2.5e6, 0.5, 0.6, 0.0, [1.0; 3]),
                ],
                storm_size: 1.4e7,
                storm_push: 1.2e-4,
                storm_days: 15.0,
                ..Climate::default()
            },
            ground: Ground::SEA,
            from_soil: false,
        }
    }

    /// An Earth that always shows its sun one face.
    pub fn one_face() -> Self {
        let earth = Self::earth();
        Self {
            planet: Planet {
                turning: 6.0e-6,
                ..earth.planet
            },
            climate: Climate {
                sun: Sun::Stays([0.0, 0.0, 1.0]),
                storm_push: 2.0e-4,
                ..earth.climate
            },
            ..earth
        }
    }
}
