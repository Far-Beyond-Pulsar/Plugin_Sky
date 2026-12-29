//! The tower of a storm as it is drawn. Skipped without a GPU.

use helio_pass_sky::{
    AtmosphereCompositePass, AtmosphereRow, CloudLayer, CloudStateRow, CloudTracePass,
};

mod common;
use common::{gpu, sun, white, Frames, Noise, View, TARGET};

/// Frames for the tables, the noise and the clouds to be made in.
const FRAMES: usize = 40;
const SIDE: u32 = 192;
/// km to the storm, how far its cloud reaches from its middle, and the layer.
const AWAY: f32 = 40.0;
const WIDE: f32 = 12.0;
const LAYER: [f32; 2] = [1.5, 9.0];
/// How far up the camera looks, and half of what it sees.
const PITCH: f32 = 0.25;
const HALF: f32 = 0.5;

/// With `SKY_DUMP` set to a folder, the picture is put there.
fn dump(name: &str, picture: &[[f32; 4]]) {
    let Some(folder) = std::env::var_os("SKY_DUMP") else {
        return;
    };
    let tone = |v: f32| (255.0 * (1.0 - (-1.5 * v.max(0.0)).exp()).powf(1.0 / 2.2)) as u8;
    let bytes = picture.iter().flat_map(|p| [p[0], p[1], p[2]].map(tone));
    let image = image::RgbImage::from_raw(SIDE, SIDE, bytes.collect()).expect("a square");
    image
        .save(std::path::Path::new(&folder).join(format!("{name}.png")))
        .expect("the folder is there");
}

/// A day of few, flat clouds, with a storm that is as strong as `tall`.
fn day(name: &str, tall: f32) -> Vec<[f32; 4]> {
    let gpu = gpu().expect("checked by the caller");
    let row = AtmosphereRow::earth().with_clouds(CloudLayer {
        coverage: 0.05,
        kind: 0.2,
        bottom_km: LAYER[0],
        top_km: LAYER[1],
        ..CloudLayer::cumulus()
    });
    let view = View {
        side: SIDE,
        pitch: PITCH,
        ..View::default()
    };
    let suns = [sun(40.0, 60.0, [20.0; 3])];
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
    let word = CloudStateRow {
        sky: 1,
        epoch: 1,
        ..CloudStateRow::default()
    };
    let storm = CloudStateRow {
        at: [0.0, row.bottom_radius + LAYER[0], -AWAY],
        radius: WIDE,
        tall,
        sky: 1,
        ..CloudStateRow::default()
    };
    frames.say_of_clouds(&[word, storm]);
    for _ in 0..FRAMES {
        frames.frame(|_| ());
    }
    let picture = frames.picture();
    dump(name, &picture);
    picture
}

/// It stands where the storm is, from its base to the layer's top, and leaves the sky
/// beside it as it was.
#[test]
fn a_storm_is_a_tower_of_cloud() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let (calm, storm) = (day("calm", 0.0), day("storm", 1.0));
    let side = SIDE as usize;
    let at = |angle: f32| ((0.5 + 0.5 * angle.tan() / HALF.tan()) * SIDE as f32) as usize;
    let row_of = |up: f32| at(PITCH - up);
    // How much of a part of the picture is another colour with the storm.
    let other = |xs: std::ops::Range<usize>, ys: std::ops::Range<usize>| {
        let count = (xs.len() * ys.len()) as f32;
        let differs = |(x, y): (usize, usize)| {
            let (a, b) = (calm[y * side + x], storm[y * side + x]);
            (0..3).any(|k| (a[k] - b[k]).abs() > 0.05 * a[k].max(b[k]))
        };
        let all = ys.flat_map(|y| xs.clone().map(move |x| (x, y)));
        all.filter(|at| differs(*at)).count() as f32 / count
    };
    let wide = (0.4 * WIDE / AWAY).atan();
    let up = |height: f32| (height / AWAY).atan();
    let there = other(
        at(-wide)..at(wide),
        row_of(up(0.7 * LAYER[1]))..row_of(up(1.5 * LAYER[0])),
    );
    let over = other(at(-wide)..at(wide), 0..row_of(up(1.6 * LAYER[1])));
    let beside = other(0..at(-1.3 * (WIDE / AWAY).atan()), 0..row_of(0.05));
    println!("another colour: {there} of the tower, {over} over it, {beside} beside it");
    assert!(there > 0.8, "{there} of the tower");
    assert!(
        over < 0.05 && beside < 0.05,
        "{over} over it, {beside} beside it"
    );
}
