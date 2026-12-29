//! What must hold in any weather, and what is known without a computer.

use weather_sim::{
    Air, Climate, Dice, Ground, Planet, SUBSTANCES, Source, Stream, Substance, Sun, Weather, World,
};

fn whole(weather: &Weather, of: impl Fn(usize) -> f64) -> f64 {
    (0..weather.grid.cells())
        .map(|cell| of(cell) * weather.grid.area(cell))
        .sum()
}

/// Land from the sea in the west to 80 degrees of longitude east of it, with
/// mountains along its western coast.
fn a_continent(up: [f64; 3]) -> Ground {
    let east = up[0].atan2(up[2]).to_degrees();
    if !(0.0..80.0).contains(&east) || up[1].abs() > 0.87 {
        return Ground::SEA;
    }
    let height = if east < 15.0 { 2500.0 } else { 300.0 };
    Ground {
        height,
        wet: 0.0,
        loose: 0.0,
        soaks: 100.0,
        moist: 0.1,
    }
}

#[test]
fn neither_air_nor_water_is_made_or_lost() {
    let mut weather = Weather::new(12, Planet::earth(), Climate::default(), 3, a_continent);
    let air = |w: &Weather| whole(w, |cell| w.air[cell].thick[0] + w.air[cell].thick[1]);
    let water = |w: &Weather| {
        whole(w, |cell| {
            w.air[cell].vapour[0] + w.air[cell].cloud[0] + w.fallen[cell][0] - w.risen[cell][0]
        })
    };
    let (air_before, water_before) = (air(&weather), water(&weather));
    let seconds = weather.longest_step();
    for _ in 0..300 {
        weather.step(seconds);
    }
    assert!(whole(&weather, |cell| weather.fallen[cell][0]) > 0.0);
    assert!((air(&weather) / air_before - 1.0).abs() < 1e-10);
    assert!((water(&weather) / water_before - 1.0).abs() < 1e-10);
    assert!(
        weather
            .air
            .iter()
            .all(|air| air.vapour[0] >= 0.0 && air.cloud[0] >= 0.0)
    );
}

/// Mountains push no wind out of air that lies still over them.
#[test]
fn still_air_stays_still_over_mountains() {
    let planet = Planet::earth();
    let mut weather = Weather::new(12, planet.clone(), Climate::default(), 1, a_continent);
    for air in &mut weather.air {
        let ground = planet.air - air.thick[0] - air.thick[1];
        air.thick = [5000.0 - ground, planet.air - 5000.0];
    }
    let seconds = weather.longest_step();
    for _ in 0..200 {
        weather.flow(seconds);
    }
    let square = |w: [f64; 3]| w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let fastest = weather
        .air
        .iter()
        .map(|air| square(air.wind(0)).max(square(air.wind(1))))
        .fold(0.0, f64::max)
        .sqrt();
    assert!(fastest < 1.0e-8, "{fastest} m/s");
}

/// Mountains on the coast take rain out of the wind, and leave less of it to
/// the land behind them.
#[test]
fn it_rains_on_mountains_more_than_behind_them() {
    let flat = |up| Ground {
        height: a_continent(up).height.min(300.0),
        ..a_continent(up)
    };
    // mm on the coast and behind it in 40 days, in the latitudes of the jets.
    let rain = |mut weather: Weather| {
        let seconds = weather.longest_step();
        for _ in 0..(40.0 * 86_400.0 / seconds) as usize {
            weather.step(seconds);
        }
        let (mut mm, mut area) = ([0.0; 2], [0.0; 2]);
        for cell in 0..weather.grid.cells() {
            let up = weather.grid.up(cell);
            let east = up[0].atan2(up[2]).to_degrees();
            if (0.0..60.0).contains(&east) && (0.6..0.85).contains(&up[1].abs()) {
                let behind = usize::from(east >= 15.0);
                mm[behind] += weather.fallen[cell][0] * weather.grid.area(cell);
                area[behind] += weather.grid.area(cell);
            }
        }
        [mm[0] / area[0], mm[1] / area[1]]
    };
    let planet = |ground: &dyn Fn([f64; 3]) -> Ground| {
        Weather::new(16, Planet::earth(), Climate::default(), 1, ground)
    };
    let (with, without) = (rain(planet(&a_continent)), rain(planet(&flat)));
    let all = format!("{with:?} mm with mountains, {without:?} without");
    assert!(with[0] > 1.5 * without[0], "{all}");
    assert!(with[1] / with[0] < 0.7 * without[1] / without[0], "{all}");
}

/// Air that turns with the planet a little faster than the ground, held by its
/// own pressure (Williamson and others 1992, their second test): the exact
/// answer is that nothing changes.
#[test]
fn a_wind_in_balance_blows_on() {
    let planet = Planet::earth();
    let (radius, turning, fast) = (planet.radius, planet.turning, 20.0);
    let off = |side: usize| {
        let mut weather =
            Weather::new(side, planet.clone(), Climate::default(), 1, |_| Ground::SEA);
        for cell in 0..weather.grid.cells() {
            let up = weather.grid.up(cell);
            // Both layers blow alike, so all of the slope is in the lower one.
            let less = (radius * turning * fast + 0.5 * fast * fast) * up[1] * up[1]
                / planet.gravity_of_all();
            let thick = [6500.0 - less, 5000.0];
            let air = &mut weather.air[cell];
            air.thick = thick;
            air.flow = thick.map(|thick| [fast * thick * up[2], 0.0, -fast * thick * up[0]]);
        }
        let begun = weather.air.clone();
        let steps = (2.0 * 86_400.0 / weather.longest_step()).ceil();
        for _ in 0..steps as usize {
            weather.flow(2.0 * 86_400.0 / steps);
        }
        let square = |cell: usize| (weather.air[cell].thick[0] - begun[cell].thick[0]).powi(2);
        (whole(&weather, square) / whole(&weather, |_| 1.0)).sqrt()
    };
    let (coarse, fine) = (off(8), off(16));
    // The height differs by 3100 m from the equator to the poles, and a cell is
    // 625 km. Second order: twice as fine is four times as good.
    assert!(fine < 10.0, "{fine} m off after two days");
    assert!(coarse / fine > 4.0, "{coarse} m, then {fine} m");
}

#[test]
fn lows_turn_with_the_planet() {
    let mut weather = Weather::new(
        16,
        Planet::earth(),
        Climate {
            storminess: 1.0,
            ..Climate::default()
        },
        5,
        |_| Ground::SEA,
    );
    let seconds = weather.longest_step();
    let (mut with, mut lows) = (0, 0);
    for _ in 0..600 {
        weather.step(seconds);
        for storm in weather
            .storms
            .iter()
            .filter(|storm| storm.push > 3.0e-4 && storm.age > 0.7 * storm.life)
        {
            // How the air turns about it, a storm's radius away.
            let at = storm.at;
            let long = (at[0] * at[0] + at[2] * at[2]).sqrt();
            let east = [at[2] / long, 0.0, -at[0] / long];
            let apart = storm.radius / weather.planet.radius;
            let side = |by: f64| {
                weather.air[weather
                    .grid
                    .at([0, 1, 2].map(|k| at[k] + by * apart * east[k]))]
                .wind(0)[1]
            };
            lows += 1;
            with += usize::from((side(1.0) - side(-1.0)) * at[1].signum() > 0.0);
        }
    }
    assert!(lows > 100, "{lows}");
    assert!(with as f64 > 0.8 * lows as f64, "{with} of {lows}");
}

#[test]
fn the_same_seed_is_the_same_weather() {
    let run = |seed| {
        let mut weather = Weather::new(8, Planet::earth(), Climate::default(), seed, |_| {
            Ground::SEA
        });
        for _ in 0..200 {
            weather.step(1000.0);
        }
        weather.air
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}

/// The weather that goes on from its bytes is the same for days.
#[test]
fn weather_goes_on_from_its_bytes() {
    let earth = |seed| Weather::new(12, Planet::earth(), Climate::default(), seed, a_continent);
    let mut weather = earth(4);
    let seconds = weather.longest_step();
    for _ in 0..300 {
        weather.step(seconds);
    }
    let bytes = weather.write();
    assert!(bytes.len() < 31 * weather.grid.cells(), "{}", bytes.len());
    let read =
        |bytes: &[u8]| Weather::read(bytes, Planet::earth(), Climate::default(), a_continent);
    let mut again = read(&bytes).expect("it is weather");
    assert_eq!(again.seconds, weather.seconds);
    for (was, is) in weather.patterns().iter().zip(again.patterns()) {
        assert_eq!((was.made, was.age), (is.made, is.age));
        let numbers = was.from.iter().flatten().zip(is.from.iter().flatten());
        let most = numbers.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(most < 1.0e-4, "{most} of the planet's radius");
    }
    let soils = |w: &Weather| -> Vec<f64> {
        let cells = 0..w.grid.cells();
        let soils = cells.map(|cell| *w.soil(w.grid.up(cell)));
        soils
            .flat_map(|s| [s.top[0], s.deep[0], s.snow[0]])
            .collect()
    };
    let (was, is) = (soils(&weather), soils(&again));
    assert!(was.iter().sum::<f64>() > 0.0);
    assert!(was.iter().zip(&is).all(|(a, b)| (a - b).abs() < 0.01));
    for _ in 0..100 {
        weather.step(seconds);
        again.step(seconds);
    }
    let cover = |w: &Weather| {
        (0..w.grid.cells())
            .map(|cell| w.sky(cell).cover)
            .collect::<Vec<_>>()
    };
    let (a, b) = (cover(&weather), cover(&again));
    let off = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f64>() / a.len() as f64;
    assert!(
        off < 0.01,
        "{off} of the sky after {} days",
        100.0 * seconds / 86_400.0
    );

    for wrong in [&bytes[..bytes.len() - 1], &bytes[1..], &[], &[1, 255, 255]] {
        assert!(read(wrong).is_none());
    }
}

/// Weather that settled in large cells goes on in smaller ones without a jolt.
#[test]
fn weather_goes_on_in_smaller_cells() {
    let earth = |side| Weather::new(side, Planet::earth(), Climate::default(), 4, a_continent);
    let mut rough = earth(12);
    let seconds = rough.longest_step();
    while rough.seconds < 15.0 * 86_400.0 {
        rough.step(seconds);
    }
    let mut fine = earth(24);
    fine.go_on_from(&rough);
    let mean = |w: &Weather, of: &dyn Fn(usize) -> f64| whole(w, of) / whole(w, |_| 1.0);
    let cover = |w: &Weather| mean(w, &|cell| w.sky(cell).cover);
    let speed = |w: &Weather| {
        mean(w, &|cell| {
            w.air[cell].wind(1).iter().map(|v| v * v).sum::<f64>()
        })
        .sqrt()
    };
    assert!(
        (cover(&fine) - cover(&rough)).abs() < 0.03,
        "{} {}",
        cover(&fine),
        cover(&rough)
    );
    // Every coast begins as wet as the land behind it.
    let wet = |w: &Weather| mean(w, &|cell| w.soil(w.grid.up(cell)).deep[0]);
    assert!(
        (wet(&fine) / wet(&rough) - 1.0).abs() < 0.1,
        "{} {}",
        wet(&fine),
        wet(&rough)
    );
    // A day later it blows as hard as it does in the large cells.
    let day = |weather: &mut Weather| {
        let (seconds, end) = (weather.longest_step(), weather.seconds + 86_400.0);
        while weather.seconds < end {
            weather.step(seconds);
        }
        speed(weather)
    };
    let (large, small) = (day(&mut rough), day(&mut fine));
    assert!((small / large - 1.0).abs() < 0.15, "{large} {small}");
}

#[test]
fn no_climate_breaks_it() {
    let earth = Climate::default();
    let climates = [
        Climate {
            storminess: 1.0,
            substances: vec![Substance {
                source: Source::Rises(1.0),
                holds: 90.0,
                ..Substance::water()
            }],
            ..earth.clone()
        },
        Climate {
            low_at_warmest: 1000.0,
            low_at_coldest: 9500.0,
            storminess: 1.0,
            ..earth.clone()
        },
        Climate {
            ground_days: 50.0,
            aloft_days: 500.0,
            warming_days: 3.0,
            storminess: 1.0,
            ..earth
        },
    ];
    for climate in climates {
        let mut weather = Weather::new(10, Planet::earth(), climate.clone(), 11, |_| Ground::SEA);
        let seconds = weather.longest_step();
        for _ in 0..1500 {
            weather.step(seconds);
        }
        let speed = |w: [f64; 3]| (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        let fastest = weather
            .air
            .iter()
            .map(|air| speed(air.wind(0)).max(speed(air.wind(1))))
            .fold(0.0, f64::max);
        assert!(fastest < 200.0, "{fastest} m/s in {climate:?}");
    }
}

/// Where the dry season leaves dust, rain ends it: wind lifts none from wet
/// ground or through snow.
#[test]
fn rain_lays_the_dust() {
    let sand = Ground {
        height: 0.0,
        wet: 0.0,
        loose: 1.0,
        soaks: 60.0,
        moist: 0.0,
    };
    let climate = |water: f64| Climate {
        substances: vec![
            Substance {
                source: Source::Blown {
                    over: 2.0,
                    lifts: 1.5e-3,
                },
                ..Substance::dust()
            },
            Substance {
                holds: water,
                ..Substance::water()
            },
        ],
        ..Climate::default()
    };
    let lifted = |water: f64| {
        let mut weather = Weather::new(10, Planet::earth(), climate(water), 4, |_| sand);
        // All the water there is falls on it once.
        weather.air.iter_mut().for_each(|air| air.cloud[1] = water);
        let seconds = weather.longest_step();
        while weather.seconds < 86_400.0 {
            weather.step(seconds);
        }
        whole(&weather, |cell| weather.risen[cell][0]) / whole(&weather, |_| 1.0)
    };
    let (dry, wet) = (lifted(0.0), lifted(50.0));
    assert!(dry > 1.0e-3 && wet < 0.3 * dry, "{wet} of {dry} kg/m²");
}

/// Every planet that has a name, and any that an author may write: the wind is
/// one, the air and what it carries only move, and the clouds hide from none to
/// all of the sky.
fn goes_on(world: World, steps: usize) {
    let ground = world.ground;
    let told = format!("{world:?}");
    let mut weather = Weather::new(8, world.planet, world.climate, 21, |_| ground);
    let carried = |w: &Weather, i: usize| {
        whole(w, |cell| {
            let air = &w.air[cell];
            air.vapour[i] + air.cloud[i] + w.fallen[cell][i] - w.risen[cell][i]
        })
    };
    let begun: Vec<f64> = (0..SUBSTANCES).map(|i| carried(&weather, i)).collect();
    let seconds = weather.longest_step();
    // No wind is much faster than what drives it: the waves, and what lies below.
    let below = weather.climate.below.equator.abs() + weather.climate.below.belts.abs();
    let waves = (weather.planet.gravity_of_all() * weather.planet.air).sqrt();
    let fast = 100.0 + 2.0 * (waves + below);
    for step in 0..steps {
        weather.step(seconds);
        let holds = |air: &Air| {
            let slow = |wind: [f64; 3]| wind.iter().all(|v| v.abs() < fast);
            air.thick.iter().all(|thick| *thick > 0.0) && slow(air.wind(0)) && slow(air.wind(1))
        };
        assert!(
            weather.air.iter().all(holds),
            "breaks in step {step} of {seconds} s: {told}"
        );
    }
    for (i, begun) in begun.into_iter().enumerate() {
        let (now, moved) = (
            carried(&weather, i),
            whole(&weather, |cell| weather.risen[cell][i]),
        );
        assert!(
            (now - begun).abs() <= 1.0e-9 * (begun + moved),
            "{begun} is {now} in {told}"
        );
    }
    for cell in 0..weather.grid.cells() {
        let sky = weather.sky(cell);
        assert!((0.0..=1.0).contains(&sky.cover), "{sky:?} in {told}");
        assert!((0.0..=1.0).contains(&sky.high), "{sky:?} in {told}");
        assert!(sky.warmth.is_finite(), "{sky:?} in {told}");
        for deck in sky.decks {
            assert!(deck.amount >= 0.0 && deck.falls >= 0.0, "{sky:?} in {told}");
            assert!(deck.top >= deck.base, "{sky:?} in {told}");
        }
    }
}

/// The belts of a planet without ground blow as what streams below them, though
/// each is only a few cells wide.
#[test]
fn the_belts_of_a_gas_giant_blow() {
    let world = World::gas_giant();
    let days = world.settles_days();
    let below = world.climate.below;
    let axis = world.planet.axis;
    let mut weather = Weather::new(32, world.planet, world.climate, 5, |_| world.ground);
    let seconds = weather.longest_step();
    while weather.seconds < days * 86_400.0 {
        weather.step(seconds);
    }
    // The mean wind to the east in bands of 3 degrees, from 24 to 66 north and
    // south.
    let mut bands = vec![(0.0, 0.0); 60];
    for cell in 0..weather.grid.cells() {
        let up = weather.grid.up(cell);
        assert_eq!(axis, [0.0, 1.0, 0.0]);
        let across = (1.0 - up[1] * up[1]).sqrt();
        let wind = weather.air[cell].wind(0);
        let band = &mut bands[((up[1].asin().to_degrees() + 90.0) / 3.0) as usize];
        band.0 += (wind[0] * up[2] - wind[2] * up[0]) / across;
        band.1 += 1.0;
    }
    let winds = bands.iter().enumerate().filter_map(|(band, (sum, count))| {
        let latitude = 3.0 * band as f64 - 88.5;
        let phase = 4.0 * below.pairs * latitude.abs().to_radians();
        let streams = below.belts * phase.cos() * latitude.to_radians().cos();
        (24.0..66.0)
            .contains(&latitude.abs())
            .then_some((sum / count, streams))
    });
    let (mut with, mut own) = (0.0, 0.0);
    for (wind, streams) in winds {
        with += wind * streams;
        own += streams * streams;
    }
    let share = with / own;
    assert!((0.4..1.3).contains(&share), "{share} of what streams below");
}

#[test]
fn every_kind_of_planet_goes_on() {
    for world in [
        World::earth(),
        World::desert(),
        World::methane(),
        World::acid(),
        World::gas_giant(),
        World::one_face(),
    ] {
        assert_eq!(world.clone().sound(), world, "it is as it was written");
        goes_on(world, 600);
    }
}

#[test]
fn any_planet_an_author_writes_goes_on() {
    let mut dice = Dice(3);
    for _ in 0..60 {
        // From a hundredth of Earth's to a hundred times it, and now and then
        // what is no number at all.
        let mut times = |v: f64| match dice.roll() {
            r if r < 0.02 => f64::NAN,
            r if r < 0.04 => f64::INFINITY,
            r if r < 0.06 => -v,
            _ => v * 10f64.powf(4.0 * dice.roll() - 2.0),
        };
        let earth = World::earth();
        let (planet, climate) = (earth.planet, earth.climate);
        let mut substance = |water: Substance| Substance {
            holds: times(water.holds),
            each_degree: times(water.each_degree),
            heat: times(water.heat),
            falling_hours: times(water.falling_hours),
            stays_below: times(water.stays_below),
            hides: times(water.hides),
            ..water
        };
        let substances = vec![
            substance(Substance::water()),
            substance(Substance::dust()),
            substance(Substance::water()),
            substance(Substance::water()),
        ];
        let world = World {
            planet: Planet {
                radius: times(planet.radius),
                turning: times(planet.turning),
                axis: [times(0.1), times(1.0), 0.0],
                air: times(planet.air),
                gravity: times(planet.gravity),
                weight: times(planet.weight),
                heat: times(planet.heat),
                warmest: times(planet.warmest),
                warmer: times(planet.warmer),
            },
            from_soil: false,
            climate: Climate {
                sun: if times(1.0) > 3.0 {
                    Sun::Stays([times(1.0), times(1.0), 0.0])
                } else {
                    Sun::Turns(times(0.3))
                },
                low_at_warmest: times(climate.low_at_warmest),
                low_at_coldest: times(climate.low_at_coldest),
                warming_days: times(climate.warming_days),
                loses: times(climate.loses),
                ground_days: times(climate.ground_days),
                aloft_days: times(climate.aloft_days),
                below: Stream {
                    equator: times(50.0),
                    reach: times(0.2),
                    belts: times(20.0),
                    pairs: times(3.0),
                },
                colder: times(climate.colder),
                substances,
                storminess: 1.0,
                storm_size: times(climate.storm_size),
                storm_push: times(climate.storm_push),
                storm_days: times(climate.storm_days),
            },
            ground: Ground {
                loose: 1.0,
                wet: times(0.5),
                soaks: times(100.0),
                moist: times(0.5),
                ..earth.ground
            },
        };
        goes_on(world.sound(), 400);
    }
}

/// How near to dew the air at the ground is: over seas as on Earth (80 to 90%),
/// half full on a moon with methane rain, and not at all without vapour or far
/// under the clouds. Where a dust storm blows it lifts more than settles.
#[test]
fn air_at_the_ground_is_as_damp_as_its_clouds_are_low() {
    let after = |world: World, days: f64| {
        let World {
            planet,
            climate,
            ground,
            ..
        } = world;
        let mut weather = Weather::new(10, planet, climate, 3, |_| ground);
        while weather.seconds < days * 86_400.0 {
            weather.step(weather.longest_step());
        }
        weather
    };
    for (world, from, to) in [
        (World::earth(), 0.6, 0.9),
        (World::methane(), 0.2, 0.6),
        (World::acid(), 0.0, 0.05),
        (World::desert(), 0.0, 0.0),
    ] {
        let weather = after(world.clone(), 5.0);
        let all = whole(&weather, |_| 1.0);
        let damp = whole(&weather, |cell| weather.sky(cell).damp) / all;
        assert!((from..=to).contains(&damp), "{damp} on {world:?}");
    }
    let weather = after(World::desert(), 10.0);
    let decks = (0..weather.grid.cells()).map(|cell| weather.sky(cell).decks[0]);
    let storm = decks.max_by(|a, b| a.rises.total_cmp(&b.rises)).unwrap();
    assert!(storm.rises > storm.falls && storm.amount > 0.0, "{storm:?}");
}
