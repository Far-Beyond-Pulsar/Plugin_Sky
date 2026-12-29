//! Runs the weather of a kind of planet, says what came of it and draws it:
//! `cargo run --release -p weather_sim --example worlds -- <kind> <side> <days> > planet.ppm`

use std::io::Write;

use weather_sim::{Weather, World};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [kind, side, days] = &args[..] else {
        panic!("<kind> <side> <days>");
    };
    let world = match kind.as_str() {
        "earth" => World::earth(),
        "desert" => World::desert(),
        "methane" => World::methane(),
        "acid" => World::acid(),
        "gas_giant" => World::gas_giant(),
        "one_face" => World::one_face(),
        other => panic!("no {other}"),
    };
    let (side, days): (usize, f64) = (side.parse().unwrap(), days.parse().unwrap());
    let ground = world.ground;
    let mut weather = Weather::new(side, world.planet, world.climate, 7, |_| ground);
    let seconds = weather.longest_step();
    let began = std::time::Instant::now();
    while weather.seconds < days * 86_400.0 {
        weather.step(seconds);
    }
    eprintln!(
        "{kind}: {days} days in steps of {seconds:.0} s, {:.1?}",
        began.elapsed()
    );
    eprintln!("latitude  low m  east low/high  gusts high  covers  amounts  falls a day  K");
    let bands = 18;
    let mut mean = vec![[0.0; 16]; bands];
    for cell in 0..weather.grid.cells() {
        let up = weather.grid.up(cell);
        let band = ((up[1].asin() / std::f64::consts::PI + 0.5) * bands as f64) as usize;
        let across = (1.0 - up[1] * up[1]).sqrt();
        let east = |w: [f64; 3]| (w[0] * up[2] - w[2] * up[0]) / across;
        let sky = weather.sky(cell);
        let high = east(sky.wind[1]);
        let mut all = vec![
            weather.air[cell].thick[0],
            east(sky.wind[0]),
            high,
            high * high,
        ];
        all.extend(sky.decks.map(|deck| deck.cover));
        all.extend(sky.decks.map(|deck| deck.amount));
        all.extend(weather.fallen[cell].map(|fallen| fallen / days));
        all.extend([sky.warmth, 1.0]);
        for (mean, value) in mean[band.min(bands - 1)].iter_mut().zip(all) {
            *mean += value;
        }
    }
    for (band, m) in mean.iter().enumerate().rev() {
        let m = m.map(|v| v / m[14]);
        eprintln!(
            "{:>6.0} {:>8.0} {:>7.1} {:>7.1} {:>6.1}   {:.2} {:.2} {:.2}   {:.4} {:.4} {:.4}   {:.3} {:.3} {:.3} {:>5.0}",
            (band as f64 + 0.5) * 10.0 - 90.0,
            m[0],
            m[1],
            m[2],
            (m[3] - m[2] * m[2]).max(0.0).sqrt(),
            m[4],
            m[5],
            m[6],
            m[7],
            m[8],
            m[9],
            m[10],
            m[11],
            m[12],
            m[13]
        );
    }
    let (ground, clouds) = match kind.as_str() {
        "desert" => ([150.0, 82.0, 48.0], [[226.0, 178.0, 120.0]; 3]),
        "methane" => ([92.0, 64.0, 38.0], [[236.0, 206.0, 150.0]; 3]),
        "acid" => ([150.0, 100.0, 50.0], [[246.0, 232.0, 190.0]; 3]),
        "gas_giant" => (
            [92.0, 58.0, 44.0],
            [
                [244.0, 236.0, 222.0],
                [190.0, 132.0, 84.0],
                [120.0, 130.0, 150.0],
            ],
        ),
        _ => ([14.0, 44.0, 92.0], [[250.0; 3]; 3]),
    };
    let (w, h) = (1024usize, 512usize);
    let mut out = format!("P6 {w} {h} 255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let lat = (0.5 - (y as f64 + 0.5) / h as f64) * std::f64::consts::PI;
            let lon = (x as f64 + 0.5) / w as f64 * std::f64::consts::TAU;
            let up = [lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()];
            let sky = weather.sky(weather.grid.at(up));
            let mut color = ground;
            // The lowest deck is the last one.
            for (deck, cloud) in sky.decks.iter().zip(clouds).rev() {
                for k in 0..3 {
                    color[k] += (cloud[k] - color[k]) * deck.cover;
                }
            }
            out.extend(color.map(|c| c as u8));
        }
    }
    std::io::stdout()
        .write_all(&out)
        .expect("the picture is written");
}
