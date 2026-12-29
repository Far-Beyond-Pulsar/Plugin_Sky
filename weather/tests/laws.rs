//! What must hold in any weather, and what is known without a computer.

use weather_sim::{Climate, Ground, Planet, Weather};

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
    Ground { height, wet: 0.1 }
}

#[test]
fn neither_air_nor_water_is_made_or_lost() {
    let mut weather = Weather::new(12, Planet::earth(), Climate::default(), 3, a_continent);
    let air = |w: &Weather| whole(w, |cell| w.air[cell].thick[0] + w.air[cell].thick[1]);
    let water = |w: &Weather| {
        whole(w, |cell| {
            w.air[cell].vapour + w.air[cell].cloud + w.rained[cell] - w.risen[cell]
        })
    };
    let (air_before, water_before) = (air(&weather), water(&weather));
    let seconds = weather.longest_step();
    for _ in 0..300 {
        weather.step(seconds);
    }
    assert!(whole(&weather, |cell| weather.rained[cell]) > 0.0);
    assert!((air(&weather) / air_before - 1.0).abs() < 1e-10);
    assert!((water(&weather) / water_before - 1.0).abs() < 1e-10);
    assert!(
        weather
            .air
            .iter()
            .all(|air| air.vapour >= 0.0 && air.cloud >= 0.0)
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
                mm[behind] += weather.rained[cell] * weather.grid.area(cell);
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
                / planet.gravity_of_all;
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

#[test]
fn no_climate_breaks_it() {
    let earth = Climate::default();
    let climates = [
        Climate {
            storminess: 1.0,
            filling_days: 1.0,
            holds: 90.0,
            ..earth.clone()
        },
        Climate {
            low_at_equator: 1000.0,
            low_at_poles: 9500.0,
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
