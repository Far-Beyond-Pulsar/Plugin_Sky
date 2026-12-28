//! What must hold in any weather, and what is known without a computer.

use weather_sim::{Climate, Planet, Weather};

fn whole(weather: &Weather, of: impl Fn(usize) -> f64) -> f64 {
    (0..weather.grid.cells())
        .map(|cell| of(cell) * weather.grid.area(cell))
        .sum()
}

#[test]
fn neither_air_nor_water_is_made_or_lost() {
    let mut weather = Weather::new(12, Planet::earth(), Climate::default(), 3);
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

/// Air that turns with the planet a little faster than the ground, held by its
/// own pressure (Williamson and others 1992, their second test): the exact
/// answer is that nothing changes.
#[test]
fn a_wind_in_balance_blows_on() {
    let planet = Planet::earth();
    let (radius, turning, fast) = (planet.radius, planet.turning, 20.0);
    let off = |side: usize| {
        let mut weather = Weather::new(side, planet.clone(), Climate::default(), 1);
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
        let mut weather = Weather::new(8, Planet::earth(), Climate::default(), seed);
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
        let mut weather = Weather::new(10, Planet::earth(), climate.clone(), 11);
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
