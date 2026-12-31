//! What must hold in any weather, and what is known without a computer.

use std::f64::consts::{PI, TAU};

use weather_sim::{
    Air, Climate, Day, Dice, Ground, Planet, SUBSTANCES, Sky, Source, Stream, Substance, Sun,
    Weather, World, at_hour,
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

/// The sun of an equinox, over the middle of the grid's first face as `weather`
/// begins.
fn at_noon_turned(weather: &Weather) -> Day {
    let turned = weather.planet.turning * weather.seconds;
    let sun = [-turned.sin(), 0.0, turned.cos()];
    Day::new(&weather.planet, &weather.climate, sun).expect("the planet turns")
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
    for step in 0..300 {
        weather.day = (step > 100).then(|| at_noon_turned(&weather));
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
    // It rains there at once, on the same places.
    let of_all = |w: &Weather, of: &dyn Fn(&Sky) -> f64| -> Vec<f64> {
        (0..w.grid.cells()).map(|cell| of(&w.sky(cell))).collect()
    };
    let rain = |sky: &Sky| sky.decks[0].falls;
    let flashes = |sky: &Sky| sky.flashes;
    assert!(of_all(&again, &rain).iter().all(|falls| *falls == 0.0));
    again.foresee();
    assert_eq!(again.seconds, weather.seconds);
    for of in [&rain as &dyn Fn(&Sky) -> f64, &flashes] {
        let (was, is) = (of_all(&weather, of), of_all(&again, of));
        let all: f64 = was.iter().sum();
        let off: f64 = was.iter().zip(&is).map(|(a, b)| (a - b).abs()).sum();
        println!("{} of {all}, {off} off", is.iter().sum::<f64>());
        assert!(all > 0.0 && off < 0.2 * all, "{off} of {all}");
    }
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

/// The high clouds of a gas giant are over its zones and the deep ones over its
/// belts, as Juno found on Jupiter: belts have little ammonia high up and much
/// deep down. What the deep gas takes back is not lost.
#[test]
fn the_deep_clouds_of_a_gas_giant_are_in_its_belts() {
    let world = World::gas_giant();
    let days = world.settles_days();
    let mut weather = Weather::new(16, world.planet, world.climate, 5, |_| world.ground);
    let seconds = weather.longest_step();
    let holds = |weather: &Weather, i: usize| {
        whole(weather, |cell| {
            let air = &weather.air[cell];
            air.vapour[i] + air.cloud[i] + weather.fallen[cell][i] - weather.risen[cell][i]
        })
    };
    let began = [0, 1, 2].map(|i| holds(&weather, i));
    while weather.seconds < days * 86_400.0 {
        weather.step(seconds);
    }
    for (i, began) in began.into_iter().enumerate() {
        let now = holds(&weather, i);
        assert!((now / began - 1.0).abs() < 1.0e-10, "{i}: {began} {now}");
        assert!(weather.air.iter().all(|air| air.vapour[i] >= 0.0));
    }
    // The middle of a belt and of a zone, north and south.
    let cover = |deck: usize, latitudes: std::ops::Range<f64>| {
        let is_there = |cell: usize| {
            let latitude = weather.grid.up(cell)[1].asin().to_degrees().abs();
            f64::from(u8::from(latitudes.contains(&latitude)))
        };
        let clouds = |cell| is_there(cell) * weather.sky(cell).decks[deck].cover;
        whole(&weather, clouds) / whole(&weather, is_there)
    };
    let (belt, zone) = (28.0..36.0, 42.0..48.0);
    let [high, _, deep] = [0, 1, 2].map(|i| cover(i, belt.clone()) - cover(i, zone.clone()));
    assert!(
        high < -0.4 && deep > 0.4,
        "{high} high up, {deep} deep down"
    );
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
            in_belts: times(1.0),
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
                swings: times(16.0),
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

/// Clouds stand higher over dry air than over damp air, and over mountains than
/// over the sea: a sky draws them there.
#[test]
fn clouds_stand_higher_over_dry_air_and_mountains() {
    let earth = World::earth();
    let ground = |up: [f64; 3]| Ground {
        height: if up[0] > 0.5 { 2_000.0 } else { 0.0 },
        ..earth.ground
    };
    let mut weather = Weather::new(12, earth.planet.clone(), earth.climate.clone(), 3, ground);
    while weather.seconds < 5.0 * 86_400.0 {
        weather.step(weather.longest_step());
    }
    let (high, low): (Vec<_>, Vec<_>) = (0..weather.grid.cells())
        .map(|cell| (weather.ground(cell).height > 0.0, weather.sky(cell)))
        .partition(|(high, _)| *high);
    let lift = |of: &[(bool, weather_sim::Sky)]| {
        of.iter().map(|(_, sky)| sky.decks[0].lift).sum::<f64>() / of.len() as f64
    };
    let mut low = low;
    low.sort_by(|a, b| a.1.damp.total_cmp(&b.1.damp));
    let third = low.len() / 3;
    let (dry, damp) = (lift(&low[..third]), lift(&low[low.len() - third..]));
    assert!(dry > 2.0 * damp, "{dry} over dry air, {damp} over damp air");
    let deck = &earth.climate.substances[0].deck;
    let mountain = 2_000.0 / (deck.dry + deck.sheet + deck.heap);
    let high = lift(&high);
    assert!(high > lift(&low) + 0.5 * mountain, "{high} over mountains");
}

/// Every hour of a day, as the angle that the planet has turned since noon.
fn hours() -> impl Iterator<Item = f64> {
    (0..240).map(|i| f64::from(i) / 240.0 * TAU)
}

/// The sun over the latitude whose sine is `overhead`, at `hour`.
fn sun_at(overhead: f64, hour: f64) -> Day {
    let across = (1.0 - overhead * overhead).sqrt();
    let sun = [-across * hour.sin(), overhead, across * hour.cos()];
    Day::new(&Planet::earth(), &Climate::default(), sun).expect("Earth turns")
}

/// A place on the meridian where it is noon at hour 0.
fn place(latitude: f64) -> [f64; 3] {
    [0.0, latitude.sin(), latitude.cos()]
}

/// The ground is as warm as heat that goes down into it leaves it, computed
/// layer by layer. In units of that heat's own, so nothing is fitted.
#[test]
fn the_ground_is_as_warm_as_the_sun_makes_it() {
    const LAYERS: usize = 80;
    let (deep, steps) = (0.1, 2400);
    let later = TAU / f64::from(steps);
    for (latitude, overhead) in [(0.0, 0.0), (0.8, 0.39), (0.8, -0.39), (1.2, -0.2)] {
        let up = place(latitude);
        let day = |step: i32| sun_at(overhead, f64::from(step) * later);
        let height = |step: i32| {
            let hour = f64::from(step) * later;
            let swing = latitude.cos() * (1.0f64 - overhead * overhead).sqrt();
            (overhead * latitude.sin() + swing * hour.cos()).max(0.0)
        };
        let mean = (0..steps).map(height).sum::<f64>() / f64::from(steps);
        let mut warm = [0.0; LAYERS];
        let mut worst = 0.0f64;
        for step in 0..12 * steps {
            let mut into = height(step) - mean;
            for layer in 0..LAYERS {
                let below = warm.get(layer + 1).copied().unwrap_or(warm[layer]);
                let out = (warm[layer] - below) / deep;
                warm[layer] += later * (into - out) / deep;
                into = out;
            }
            if step >= 11 * steps {
                // Half a layer under the surface, so a little less than there.
                let surface = warm[0] + 0.5 * deep * (height(step) - mean);
                worst = worst.max((surface - day(step).warmer(up)).abs());
            }
        }
        // The quicker waves that it leaves out.
        assert!(worst < 0.07, "{worst} at {latitude}, {overhead}");
    }
    let day = |hour: f64| sun_at(0.0, hour).warmer(place(0.0));
    let of = |better: fn(f64, f64) -> bool| {
        let best = hours().reduce(|a, b| if better(day(b), day(a)) { b } else { a });
        12.0 + best.unwrap() / TAU * 24.0
    };
    let (warmest, coldest) = (of(|b, a| b > a), of(|b, a| b < a) - 0.0);
    assert!((13.5..15.5).contains(&warmest), "{warmest}");
    assert!((28.0..30.5).contains(&coldest), "{}", coldest - 24.0);
}

/// A day takes nothing from its mean and adds nothing, at any latitude and in
/// any season.
#[test]
fn a_day_is_its_mean() {
    for overhead in [-0.39, 0.0, 0.2, 0.39] {
        for latitude in [-1.5, -1.0, -0.4, 0.0, 0.7, 1.3, PI / 2.0] {
            let of = |day: &dyn Fn(Day) -> f64| {
                hours().map(|h| day(sun_at(overhead, h))).sum::<f64>() / 240.0
            };
            let up = place(latitude);
            let warmer = of(&|day| day.warmer(up));
            let shines = of(&|day| day.shines(up));
            let all = format!("{warmer} K and {shines} at {latitude}, {overhead}");
            assert!(
                warmer.abs() < 1.0e-6 && (shines - 1.0).abs() < 2.0e-3,
                "{all}"
            );
        }
    }
}

/// A sun that goes round the other way has its mornings where the other's
/// evenings are.
#[test]
fn a_sun_that_goes_back_has_its_mornings_in_the_west() {
    let up = place(0.0);
    let (before, now) = (sun_at(0.0, 0.70), sun_at(0.0, 0.71));
    assert_eq!(now.after(&before), now);
    let back = before.after(&now);
    assert!(before.warmer(up) > 0.5 && back.warmer(up) < 0.1);
    // One that is set to another hour did not go there, however near to the
    // other side of the planet that is.
    let set = sun_at(0.0, 0.70 + PI - 0.1);
    assert_eq!(set.after(&before), set);
    assert_eq!(before.after(&set), before);
    // One that stands still goes on as it did.
    assert_eq!(before.after(&back), back);
}

/// Mist comes before the sun does, in damp and calm air, and the day has none.
#[test]
fn mist_is_there_at_dawn() {
    let mist =
        |damp: f64, warmer: f64, wind: f64| at_hour([damp, 0.065, 6.0e-4], [warmer; 2], wind).1;
    // One sees 100 m to 1 km through it: 0.02 to 0.2 g in a cubic metre.
    assert!((2.0e-5..2.0e-4).contains(&mist(0.85, -5.0, 3.0)));
    assert_eq!(mist(0.85, 5.0, 3.0), 0.0);
    assert_eq!(mist(0.6, -5.0, 3.0), 0.0);
    assert!(mist(0.85, -5.0, 20.0) < 0.05 * mist(0.85, -5.0, 3.0));
    assert_eq!(at_hour([0.0, 0.065, 6.0e-4], [-20.0; 2], 0.0), (0.0, 0.0));
    let damp = |warmer: f64| at_hour([0.6, 0.065, 6.0e-4], [warmer; 2], 3.0).0;
    assert!((damp(0.0) - 0.6).abs() < 1.0e-12 && damp(-5.0) > 0.8 && damp(5.0) < 0.45);
}

/// Over land it rains most in the late afternoon, when the air that the sun has
/// stirred is deepest. Nothing in the model names that hour, and the sea knows
/// none.
#[test]
fn storms_over_land_come_in_the_afternoon() {
    let land = |up: [f64; 3]| Ground {
        height: 200.0,
        moist: 0.5,
        ..a_continent(up)
    };
    let land = |up| {
        if a_continent(up) == Ground::SEA {
            Ground::SEA
        } else {
            land(up)
        }
    };
    let mut weather = Weather::new(16, Planet::earth(), Climate::default(), 2, land);
    let seconds = weather.longest_step();
    // mm on land and at sea in each eighth of a day.
    let (mut mm, mut area) = ([[0.0; 8]; 2], [[0.0; 8]; 2]);
    while weather.seconds < 30.0 * 86_400.0 {
        weather.day = Some(at_noon_turned(&weather));
        weather.step(seconds);
        if weather.seconds < 10.0 * 86_400.0 {
            continue;
        }
        for cell in 0..weather.grid.cells() {
            let up = weather.grid.up(cell);
            let turned = Planet::earth().turning * weather.seconds;
            let hour = (0.5 + (up[0].atan2(up[2]) + turned) / TAU).rem_euclid(1.0);
            let (of, part) = (
                usize::from(weather.ground(cell).wet > 0.0),
                ((hour * 8.0) as usize).min(7),
            );
            mm[of][part] += weather.sky(cell).decks[0].falls * weather.grid.area(cell);
            area[of][part] += weather.grid.area(cell);
        }
    }
    let [land, sea] = [0, 1].map(|of| [0, 1, 2, 3, 4, 5, 6, 7].map(|i| mm[of][i] / area[of][i]));
    let all = format!("{land:.3?} mm an hour on land, {sea:.3?} at sea");
    let most = |of: [f64; 8]| (0..8).max_by(|a, b| of[*a].total_cmp(&of[*b]));
    assert_eq!(most(land), Some(5), "{all}");
    let range = |of: [f64; 8]| {
        let mean = of.iter().sum::<f64>() / 8.0;
        (of.iter().fold(0.0f64, |a, b| a.max(*b)) - of.iter().fold(9.0f64, |a, b| a.min(*b))) / mean
    };
    assert!(range(land) > 0.3 && range(sea) < 0.2, "{all}");
}

/// Satellites see 46 flashes a second on Earth, ten times as many over land as
/// over the sea (Christian and others 2003), and over land most of them in the
/// afternoon.
#[test]
fn lightning_strikes_as_often_as_on_earth() {
    let mut weather = Weather::new(16, Planet::earth(), Climate::default(), 2, a_continent);
    let seconds = weather.longest_step();
    let (mut flashes, mut area) = ([[0.0; 8]; 2], [0.0; 2]);
    while weather.seconds < 20.0 * 86_400.0 {
        weather.day = Some(at_noon_turned(&weather));
        weather.step(seconds);
        if weather.seconds < 10.0 * 86_400.0 {
            continue;
        }
        for cell in 0..weather.grid.cells() {
            let up = weather.grid.up(cell);
            let turned = Planet::earth().turning * weather.seconds;
            let hour = (0.5 + (up[0].atan2(up[2]) + turned) / TAU).rem_euclid(1.0);
            let of = usize::from(weather.ground(cell) != &Ground::SEA);
            let km2 = weather.grid.area(cell);
            flashes[of][((hour * 8.0) as usize).min(7)] += weather.sky(cell).flashes * km2;
            area[of] += km2;
        }
    }
    let [sea, land] = [0, 1].map(|of| flashes[of].iter().sum::<f64>() / area[of]);
    // Earth has 149 million km² of land and 361 of sea.
    let a_second = (land * 149.0e6 + sea * 361.0e6) / 3600.0;
    let all = format!("{a_second:.1} a second, {land:.2e} a km² on land, {sea:.2e} at sea");
    assert!((46.0 / 2.0..46.0 * 2.0).contains(&a_second), "{all}");
    assert!((3.0..30.0).contains(&(land / sea)), "{all}");
    let most = (0..8).max_by(|a, b| flashes[1][*a].total_cmp(&flashes[1][*b]));
    assert!(
        matches!(most, Some(4 | 5)),
        "{:?} over land by the hour",
        flashes[1]
    );
}

/// Radar in orbit sees 60 % of the rain in the tropics fall from towers, and the
/// rest from the sheets round them (Schumacher and Houze 2003). Fronts far from the
/// equator have fewer.
#[test]
fn showers_bring_most_of_the_rain_of_the_tropics() {
    let mut weather = Weather::new(16, Planet::earth(), Climate::default(), 2, a_continent);
    let seconds = weather.longest_step();
    let (mut all, mut showers) = ([0.0; 2], [0.0; 2]);
    while weather.seconds < 20.0 * 86_400.0 {
        weather.step(seconds);
        if weather.seconds < 10.0 * 86_400.0 {
            continue;
        }
        for cell in 0..weather.grid.cells() {
            let latitude = weather.grid.up(cell)[1].asin().to_degrees().abs();
            let of = match latitude {
                0.0..20.0 => 0,
                50.0..70.0 => 1,
                _ => continue,
            };
            let deck = weather.sky(cell).decks[0];
            let falls = deck.falls * weather.grid.area(cell);
            all[of] += falls;
            showers[of] += falls * deck.showers;
        }
    }
    let [tropics, far] = [0, 1].map(|of| showers[of] / all[of]);
    let said = format!("{tropics:.2} in the tropics, {far:.2} far from them");
    println!("{said}");
    assert!((0.5..0.7).contains(&tropics), "{said}");
    assert!(far < 0.8 * tropics, "{said}");
}

/// A season, or a star that gets brighter: the planet cools by 20 degrees over
/// ten days and the weather that there is goes on into snow.
#[test]
fn a_planet_that_cools_keeps_its_weather() {
    let mut weather = Weather::new(10, Planet::earth(), Climate::default(), 9, a_continent);
    let seconds = weather.longest_step();
    while weather.seconds < 10.0 * 86_400.0 {
        weather.step(seconds);
    }
    let mut steady = Weather::read(
        &weather.write(),
        Planet::earth(),
        Climate::default(),
        a_continent,
    )
    .expect("what was written");
    let begun = weather.seconds;
    while weather.seconds < begun + 10.0 * 86_400.0 {
        let so_far = (weather.seconds - begun) / (10.0 * 86_400.0);
        let asked = Planet {
            warmest: 300.0 - 20.0 * so_far.min(1.0),
            ..Planet::earth()
        };
        let (storms, air) = (weather.storms.len(), weather.air.clone());
        weather.drift_towards(&asked, seconds);
        // It only shifts what the weather is pulled to.
        assert_eq!((weather.storms.len(), &weather.air), (storms, &air));
        weather.step(seconds);
        steady.step(seconds);
    }
    assert!(!weather.storms.is_empty());
    let cooled = 300.0 - weather.planet.warmest;
    assert!(cooled > 3.0 && cooled < 20.0, "{cooled}");
    let frozen = |w: &Weather| {
        whole(w, |cell| f64::from(u8::from(w.sky(cell).warmth < 273.15))) / whole(w, |_| 1.0)
    };
    assert!(frozen(&weather) > frozen(&steady));
    // Where it has got to is kept with it.
    let again = Weather::read(
        &weather.write(),
        Planet::earth(),
        Climate::default(),
        a_continent,
    )
    .expect("what was written");
    assert_eq!(again.planet.warmest, weather.planet.warmest);
}

/// The air of a planet grows deeper without the air under it or its winds
/// being lost.
#[test]
fn air_that_grows_deeper_goes_on() {
    let mut weather = Weather::new(8, Planet::earth(), Climate::default(), 5, a_continent);
    let asked = Planet {
        air: 14_000.0,
        warmer: 60.0,
        ..Planet::earth()
    };
    let seconds = weather.longest_step();
    let lower: Vec<f64> = weather.air.iter().map(|air| air.thick[0]).collect();
    weather.drift_towards(&asked, seconds);
    for (air, lower) in weather.air.iter().zip(lower) {
        assert!((air.thick[0] - lower).abs() < 1.0);
    }
    while weather.seconds < 200.0 * 86_400.0 && weather.planet != asked {
        weather.drift_towards(&asked, seconds);
        weather.step(seconds);
    }
    assert_eq!(weather.planet, asked);
    assert!(
        weather
            .air
            .iter()
            .all(|air| air.thick.iter().all(|t| *t > 0.0))
    );
}

#[test]
fn a_substance_has_as_many_flashes_as_its_lightning_says() {
    let flashes = |amount: f64| {
        let mut climate = Climate::default();
        climate.substances[0].lightning.amount = amount;
        let mut weather = Weather::new(12, Planet::earth(), climate, 2, a_continent);
        let seconds = weather.longest_step();
        while weather.seconds < 5.0 * 86_400.0 {
            weather.day = Some(at_noon_turned(&weather));
            weather.step(seconds);
        }
        whole(&weather, |cell| weather.sky(cell).flashes)
    };
    let water = flashes(1.0);
    assert!(water > 0.0);
    assert!((flashes(0.5) / water - 0.5).abs() < 1e-9);
    assert_eq!(flashes(0.0), 0.0);
}
