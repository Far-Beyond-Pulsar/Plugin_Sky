//! Lightning as it is drawn: the clouds that it lights and its bolt. Skipped
//! without a GPU.

use helio_pass_sky::flashes::FlashRow;
use helio_pass_sky::{
    AtmosphereCompositePass, AtmosphereRow, CloudLayer, CloudTracePass, PlanetWeather,
};

mod common;
use common::{gpu, sun, white, Frames, Noise, View, TARGET};

/// Frames for the tables and the noise to be made in.
const FIRST: usize = 24;
const SIDE: u32 = 192;
/// km to the flash, and up to it.
const AWAY: f32 = 5.0;
const UP: f32 = 2.2;
const LIGHT: f32 = 1.5e6;

fn brightness(pixel: &[f32; 4]) -> f32 {
    pixel[1]
}

/// With `SKY_DUMP` set to a folder, the picture is put there.
fn dump(name: &str, picture: &[[f32; 4]]) {
    let Some(folder) = std::env::var_os("SKY_DUMP") else {
        return;
    };
    let tone = |v: f32| (255.0 * (1.0 - (-3.0 * v.max(0.0)).exp()).powf(1.0 / 2.2)) as u8;
    let bytes = picture.iter().flat_map(|p| [p[0], p[1], p[2]].map(tone));
    let image = image::RgbImage::from_raw(SIDE, SIDE, bytes.collect()).expect("a square");
    image
        .save(std::path::Path::new(&folder).join(format!("{name}.png")))
        .expect("the folder is there");
}

/// A cloudy night over the planet's ground, with each of `strikes`.
fn night(strikes: &[(&str, FlashRow)]) -> Vec<Vec<[f32; 4]>> {
    let gpu = gpu().expect("checked by the caller");
    let row = AtmosphereRow::earth().with_clouds(CloudLayer {
        coverage: 0.9,
        // Clouds stand by the flash whatever the planet's weather is there.
        weather: PlanetWeather::calm(),
        ..CloudLayer::cumulus()
    });
    let view = View {
        side: SIDE,
        pitch: 0.3,
        ..View::default()
    };
    let suns = [sun(-30.0, 30.0, [2.0; 3])];
    let mut frames = Frames::seeing(gpu, row, 10.0, view, &suns, |graph| {
        graph.add_pass(Box::new(Noise::new(gpu, white)));
        graph.add_pass(Box::new(CloudTracePass::new(&gpu.device)));
        graph.add_pass(Box::new(AtmosphereCompositePass::new(
            &gpu.device,
            TARGET,
            false,
        )));
    })
    .over_ground(row.bottom_radius);
    for _ in 0..FIRST {
        frames.frame(|_| ());
    }
    let mut picture = |(name, flash): &(&str, FlashRow)| {
        frames.strike(&[*flash]);
        frames.frame(|_| ());
        let picture = frames.picture();
        dump(name, &picture);
        picture
    };
    strikes.iter().map(&mut picture).collect()
}

#[test]
fn lightning_lights_the_clouds_and_has_a_bolt() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let radius = AtmosphereRow::earth().bottom_radius;
    let inside = FlashRow {
        at: [0.0, radius + UP, -AWAY],
        light: LIGHT,
        ground: [0.0; 3],
        seed: 9,
        colour: [0.75, 0.84, 1.0],
        _pad: 0,
    };
    let ground = FlashRow {
        ground: [0.3, radius - AWAY * AWAY / (2.0 * radius), -AWAY],
        ..inside
    };
    let none = FlashRow {
        light: 0.0,
        ..ground
    };
    let [dark, cloud, bolt] = night(&[("none", none), ("cloud", inside), ("bolt", ground)])
        .try_into()
        .expect("as many as were asked for");
    let side = SIDE as usize;
    // Radians up from the horizon, of a row of pixels.
    let row_of = |up: f32| {
        let half = (0.5f32).tan();
        let from_middle = ((up - 0.3).tan() / half) * 0.5;
        ((0.5 - from_middle) * SIDE as f32) as usize
    };
    let more = |picture: &[[f32; 4]], x: usize, y: usize| {
        brightness(&picture[y * side + x]) - brightness(&dark[y * side + x])
    };
    let mean = |picture: &[[f32; 4]], xs: std::ops::Range<usize>, ys: std::ops::Range<usize>| {
        let count = (xs.len() * ys.len()) as f32;
        ys.flat_map(|y| xs.clone().map(move |x| (x, y)))
            .map(|(x, y)| more(picture, x, y))
            .sum::<f32>()
            / count
    };
    let there = row_of((UP / AWAY).atan());
    let middle = side / 2;
    let near = mean(&cloud, middle - 8..middle + 8, there - 8..there + 8);
    let far = mean(&cloud, 0..12, 0..12);
    eprintln!("the clouds by it have {near} more, those far from it {far}");
    assert!(near > 0.02, "the clouds by it are dark: {near}");
    assert!(
        near > 2.0 * far,
        "all clouds are as bright: {near} and {far}"
    );
    // Under the clouds only the bolt is new.
    let (top, foot) = (row_of(0.18), row_of(0.02));
    let lit =
        |picture: &[[f32; 4]], y: usize| (0..side).filter(|x| more(picture, *x, y) > 0.05).count();
    let rows: Vec<usize> = (top..foot).map(|y| lit(&bolt, y)).collect();
    eprintln!("pixels of the bolt in each row: {rows:?}");
    assert!(rows.iter().all(|count| (1..12).contains(count)), "{rows:?}");
    assert!((top..foot).all(|y| lit(&cloud, y) == 0), "a bolt of none");
}
