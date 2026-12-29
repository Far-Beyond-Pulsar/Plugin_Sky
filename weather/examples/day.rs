//! When it rains: a planet's weather with its sun going round it, by the hour.
//! `cargo run --release -p weather_sim --example day -- <side> <days> [desert|earth] [sine of the lowest latitude]`

use weather_sim::{Day, Ground, Weather, World, at_hour};

fn main() {
    let number = |i: usize, usual: f64| {
        std::env::args()
            .nth(i)
            .map_or(usual, |a| a.parse().expect("a number"))
    };
    let (side, days) = (number(1, 32.0) as usize, number(2, 25.0));
    let low = number(4, 0.0);
    let dry = std::env::args().nth(3).is_some_and(|a| a == "desert");
    let world = if dry { World::desert() } else { World::earth() };
    let planet = world.planet;
    let ground = |up| if dry { world.ground } else { ground(up) };
    let mut weather = Weather::new(side, planet.clone(), world.climate, 7, ground);
    let seconds = weather.longest_step();
    let settles = 15.0 * 86_400.0;
    // On land and at sea, by the hour: rain in mm a day, the share of the sky
    // that is hidden, K off the day's mean, metres of the lower air, how many
    // there are, how many of them have mist in which one sees less than a km, and what rises in mm a day.
    let mut hours = vec![[[0.0f64; 7]; 2]; 24];
    let mut end = f64::MAX;
    while weather.seconds < end {
        let turned = planet.turning * weather.seconds;
        let day = Day::new(
            &planet,
            &weather.climate,
            [-turned.sin(), 0.0, turned.cos()],
        );
        weather.day = day.filter(|_| weather.seconds > settles - 3.0 * 86_400.0);
        weather.step(seconds);
        if end == f64::MAX {
            end = if weather.seconds > settles {
                settles + days * 86_400.0
            } else {
                end
            };
            continue;
        }
        for cell in 0..weather.grid.cells() {
            let up = weather.grid.up(cell);
            if !(low..low + 0.5).contains(&up[1].abs()) {
                continue;
            }
            let east = up[0].atan2(up[2]) + turned;
            let hour = (12.0 + east.to_degrees() / 15.0).rem_euclid(24.0) as usize;
            let sky = weather.sky(cell);
            let of = &mut hours[hour.min(23)][usize::from(weather.ground(cell).wet > 0.0)];
            let off = day.map_or([0.0; 2], |day| {
                weather.swings(cell).map(|swing| swing * day.warmer(up))
            });
            let wind = sky.wind[0].iter().map(|v| v * v).sum::<f64>().sqrt();
            let (_, mist) = at_hour([sky.damp, sky.each_degree, sky.mists], off, wind);
            for (sum, v) in of.iter_mut().zip([
                sky.decks[0].falls * 24.0,
                sky.cover,
                off[0],
                weather.air[cell].thick[0],
                1.0,
                f64::from(mist > 2.0e-5),
                sky.decks[0].rises * 24.0,
            ]) {
                *sum += v;
            }
        }
    }
    println!("hour   land: rain  cover   K off  low m  mist  rises   sea: rain  cover  low m");
    for (hour, [land, sea]) in hours.iter().enumerate() {
        let mean = |of: &[f64; 7], i: usize| of[i] / of[4];
        println!(
            "{hour:>4} {:>12.2} {:>6.2} {:>7.1} {:>6.0} {:>5.2} {:>6.2} {:>12.2} {:>6.2} {:>6.0}",
            mean(land, 0),
            mean(land, 1),
            mean(land, 2),
            mean(land, 3),
            mean(land, 5),
            mean(land, 6),
            mean(sea, 0),
            mean(sea, 1),
            mean(sea, 3)
        );
    }
}

/// Two continents.
fn ground(up: [f64; 3]) -> Ground {
    let lon = up[0].atan2(up[2]).to_degrees();
    if !((-120.0..-60.0).contains(&lon) || (20.0..110.0).contains(&lon)) {
        return Ground::SEA;
    }
    Ground {
        height: 200.0,
        wet: 0.0,
        loose: 0.0,
        soaks: 150.0,
        moist: 0.5,
    }
}
