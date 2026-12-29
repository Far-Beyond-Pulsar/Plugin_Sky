//! Runs a planet's weather and says what came of it:
//! `cargo run --release -p weather_sim --example climate -- <side> <days> [picture > planet.ppm]`

use std::io::Write;
use std::time::Instant;

use weather_sim::{Climate, Ground, Planet, Weather};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let side = args
        .first()
        .map_or(64, |a| a.parse().expect("a number of cells"));
    let days: f64 = args
        .get(1)
        .map_or(60.0, |a| a.parse().expect("a number of days"));
    let picture = args.get(2).is_some();
    let mut weather = Weather::new(side, Planet::earth(), Climate::default(), 7, ground);
    let seconds = weather.longest_step();
    let steps = (days * 86_400.0 / seconds).ceil() as usize;
    let last = (steps as f64 * 0.7) as usize;
    let bands = 18;
    let mut mean = vec![[0.0; 8]; bands];
    let began = Instant::now();
    for step in 0..steps {
        weather.step(seconds);
        if step >= last {
            gather(&weather, &mut mean);
        }
    }
    let took = began.elapsed().as_secs_f64() / steps as f64;
    eprintln!(
        "{} cells, steps of {seconds:.0} s, {:.2} ms each",
        weather.grid.cells(),
        took * 1000.0
    );
    let rained: f64 = (0..weather.grid.cells())
        .map(|c| weather.fallen[c][0] * weather.grid.area(c))
        .sum();
    let whole: f64 = (0..weather.grid.cells())
        .map(|c| weather.grid.area(c))
        .sum();
    eprintln!("rain {:.2} mm a day", rained / whole / days);
    eprintln!("latitude  low m  wind east low/high  north low  gusts low  cover  vapour mm");
    for (band, m) in mean.iter().enumerate().rev() {
        let middle = (band as f64 + 0.5) / bands as f64 * 180.0 - 90.0;
        let n = m[7];
        let (east, high, north) = (m[1] / n, m[2] / n, m[3] / n);
        let gusts = (m[4] / n - east * east).max(0.0).sqrt();
        eprintln!(
            "{middle:>6.0} {:>8.0} {east:>8.1} {high:>8.1} {north:>9.2} {gusts:>9.1} {:>9.2} {:>7.1}",
            m[0] / n,
            m[5] / n,
            m[6] / n
        );
    }
    // Rain by longitude between 35 and 60 degrees.
    let mut by = vec![[0.0; 2]; 36];
    for c in 0..weather.grid.cells() {
        let up = weather.grid.up(c);
        if up[1].abs().asin().to_degrees() < 35.0 || up[1].abs().asin().to_degrees() > 60.0 {
            continue;
        }
        let b = ((up[0].atan2(up[2]).to_degrees() + 180.0) / 10.0) as usize;
        by[b.min(35)][0] += weather.fallen[c][0] / days;
        by[b.min(35)][1] += 1.0;
    }
    eprintln!(
        "rain by longitude {}",
        by.iter()
            .enumerate()
            .map(|(i, b)| format!("{}:{:.1}", i as i32 * 10 - 180, b[0] / b[1]))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if picture {
        let written = std::io::stdout().write_all(&draw(&weather));
        written.expect("the picture is written");
    }
}

/// Two continents, one with a mountain range along its western coast.
fn ground(up: [f64; 3]) -> Ground {
    let lon = up[0].atan2(up[2]).to_degrees();
    let lat = up[1].asin().to_degrees();
    let one = lon > -120.0 && lon < -60.0 && lat.abs() < 65.0;
    let two = lon > 20.0 && lon < 110.0 && lat > -30.0 && lat < 65.0;
    if !(one || two) {
        return Ground::SEA;
    }
    let ridge = if one {
        3500.0 * (-((lon + 110.0) / 7.0f64).powi(2)).exp()
    } else {
        0.0
    };
    Ground {
        height: 200.0 + ridge,
        wet: 0.0,
        loose: 0.0,
        soaks: 150.0,
        moist: 0.5,
    }
}

fn gather(weather: &Weather, mean: &mut [[f64; 8]]) {
    for cell in 0..weather.grid.cells() {
        let up = weather.grid.up(cell);
        let latitude = up[1].asin();
        let band = ((latitude / std::f64::consts::PI + 0.5) * mean.len() as f64) as usize;
        let across = (1.0 - up[1] * up[1]).sqrt();
        let east = [up[2] / across, 0.0, -up[0] / across];
        let north = [-up[1] * up[0] / across, across, -up[1] * up[2] / across];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let air = &weather.air[cell];
        let (low, high) = (air.wind(0), air.wind(1));
        let m = &mut mean[band.min(17)];
        let e = dot(low, east);
        for (m, v) in m.iter_mut().zip([
            air.thick[0],
            e,
            dot(high, east),
            dot(low, north),
            e * e,
            weather.sky(cell).cover,
            air.vapour[0],
            1.0,
        ]) {
            *m += v;
        }
    }
}

/// The whole planet, 1440 x 720: sea blue, land green, clouds white, rain blue-grey.
fn draw(weather: &Weather) -> Vec<u8> {
    let (w, h) = (1440usize, 720usize);
    let mut out = format!("P6 {w} {h} 255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            // Four places in a pixel.
            let color = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
                .map(|(a, b)| {
                    let lat = (0.5 - (y as f64 + b) / h as f64) * std::f64::consts::PI;
                    let lon = (x as f64 + a) / w as f64 * std::f64::consts::TAU;
                    let up = [lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()];
                    let cell = weather.grid.at(up);
                    let cover = weather.sky(cell).cover;
                    let rain = (weather.air[cell].cloud[0] / 4.0).min(1.0);
                    let cloud = [
                        250.0 - 130.0 * rain,
                        250.0 - 110.0 * rain,
                        252.0 - 80.0 * rain,
                    ];
                    let below = if ground(up).wet < 1.0 {
                        [80.0, 90.0, 50.0]
                    } else {
                        [14.0, 44.0, 92.0]
                    };
                    [0, 1, 2].map(|k| below[k] + (cloud[k] - below[k]) * cover)
                })
                .into_iter()
                .fold([0.0; 3], |a, b| [0, 1, 2].map(|k| a[k] + 0.25 * b[k]));
            out.extend(color.map(|c| c as u8));
        }
    }
    out
}
