//! The clouds' weather as a game knows it (`helio_pass_sky::weather`) against
//! what the passes draw: the atmosphere's pass makes the weather on a real
//! device, and it is read over a few hundred places. Skipped without a GPU.

use std::sync::atomic::Ordering;

use glam::{DQuat, DVec3, EulerRot};
use helio_frame_api::rays::stream::SceneRay;
use helio_pass_sky::changes::{changed, hole, raised, CloudStateRow, HOLE, HOLE_GOES_ON};
use helio_pass_sky::weather::{deck_over, over, Carried, Weather};
use helio_pass_sky::weather_map::{Faces, Fine, Region, WeatherMap};
use helio_pass_sky::{AtmosphereRow, CloudDeck, CloudLayer, PlanetWeather, MORE_DECKS};

mod common;
use common::quadrature::Quadrature;
use common::{gpu, read, storage, sun, Frames};

/// Places over the whole planet, and close to each other over its top.
fn places(sky: &AtmosphereRow) -> Vec<DVec3> {
    let shell = f64::from(sky.bottom_radius + sky.cloud_bottom);
    let whole = (0..256).map(|i| {
        let (z, a) = ((f64::from(i) + 0.5) / 128.0 - 1.0, f64::from(i) * 2.399_963);
        let s = (1.0 - z * z).sqrt();
        DVec3::new(s * a.cos(), z, s * a.sin())
    });
    let near = (0..256).map(|i| {
        let (x, z) = (f64::from(i % 16) - 7.5, f64::from(i / 16) - 7.5);
        DVec3::new(x * 0.7, shell, z * 0.7).normalize()
    });
    whole.chain(near).map(|up| up * shell).collect()
}

/// What the passes draw of deck `deck` over `places` of a sky of which a game says
/// `rows`, and whose weather it simulates if there is a `map`.
fn drawn(
    sky: AtmosphereRow,
    deck: usize,
    places: &[DVec3],
    rows: &[CloudStateRow],
    maps: &[Option<&WeatherMap>],
) -> Vec<[f32; 3]> {
    let gpu = gpu().expect("checked by the caller");
    let points: Vec<_> = places
        .iter()
        .map(|at| SceneRay::new(at.as_vec3().to_array(), 1.0, [deck as f32, 1.0, 0.0], 0))
        .collect();
    let points = storage(gpu, "places", bytemuck::cast_slice(&points));
    let weather = Quadrature::weather(&gpu.device, &points, places.len() as u32 / 64);
    let (out, ran) = (weather.depth.clone(), weather.ran.clone());
    let mut frames = Frames::new(gpu, sky, 2.0, &[sun(50.0, 0.0, [1.0; 3])], |graph| {
        graph.add_pass(Box::new(weather));
    });
    if !rows.is_empty() {
        frames.say_of_clouds(rows);
    }
    frames.every(0.0);
    frames.until(|| ran.load(Ordering::Acquire) > 0);
    // The planet's weather is made a part a frame.
    for map in maps {
        frames.tell_the_weather(*map);
        for _ in 0..30 {
            frames.frame(|_| ());
        }
    }
    for _ in 0..30 * u32::from(maps.is_empty()) {
        frames.frame(|_| ());
    }
    let read = read(gpu, &out);
    read.iter().map(|at| [at[0], at[1], at[2]]).collect()
}

/// The planet's weather is a map in the passes, and exact here: a front is a
/// little softer there. A software renderer blends the noise's texels to eight
/// bits, half a step of which moves the cover by about 0.005.
#[track_caller]
fn agree(drawn: &[[f32; 3]], known: &[Weather]) {
    let off = |i: usize| {
        let (drawn, known) = (drawn[i], known[i]);
        [
            (drawn[0] - known.cover).abs(),
            (drawn[1] - known.kind).abs(),
            (drawn[2] - known.lift).abs(),
        ]
    };
    let all: Vec<_> = (0..known.len()).map(off).collect();
    let device = gpu().expect("checked by the caller").device.adapter_info();
    let blended = match device.device_type {
        wgpu::DeviceType::Cpu => 0.005,
        _ => 0.0,
    };
    for k in 0..3 {
        let mean = all.iter().map(|off| off[k]).sum::<f32>() / all.len() as f32;
        let most = all.iter().map(|off| off[k]).fold(0.0, f32::max);
        println!("{}: mean {mean}, most {most}", ["cover", "kind", "lift"][k]);
        assert!(
            mean < 0.01 + blended && most < 0.1,
            "{k}: mean {mean}, most {most}"
        );
    }
    // They are not all the same sky.
    let covers = known.iter().map(|weather| weather.cover);
    let (low, high) = covers.fold((1.0f32, 0.0f32), |(a, b), v| (a.min(v), b.max(v)));
    assert!(low < 0.2 && high > 0.8, "{low}..{high}");
}

fn skies() -> [AtmosphereRow; 3] {
    let belts = PlanetWeather {
        circulation: 3.0,
        circulation_cells: 7.0,
        ..PlanetWeather::earth()
    };
    [PlanetWeather::calm(), PlanetWeather::earth(), belts].map(|weather| {
        AtmosphereRow::earth().with_clouds(CloudLayer {
            coverage: 0.5,
            weather,
            ..CloudLayer::cumulus()
        })
    })
}

#[test]
fn a_game_knows_the_weather_that_is_drawn() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    for sky in skies() {
        let places = places(&sky);
        let known: Vec<_> = places
            .iter()
            .map(|at| over(&sky, &Carried::default(), None, *at))
            .collect();
        agree(&drawn(sky, 0, &places, &[], &[]), &known);
    }
}

/// What is drawn over a place of a planet stays with it as it turns: over where
/// the place went to there is what was over it.
#[test]
fn a_turned_planet_takes_its_clouds_with_it() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let turn = DQuat::from_euler(EulerRot::YXZ, 1.9, 0.7, -0.4);
    for sky in skies() {
        let places = places(&sky);
        let known: Vec<_> = places
            .iter()
            .map(|at| over(&sky, &Carried::default(), None, *at))
            .collect();
        let mut turned = sky;
        turned.planet_turn = turn.as_quat().to_array();
        let went: Vec<_> = places.iter().map(|at| turn * *at).collect();
        agree(&drawn(turned, 0, &went, &[], &[]), &known);
    }
}

/// A sky that is closed by itself has no gaps, for the game and in the picture.
#[test]
fn a_closed_sky_is_drawn_without_gaps() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let sky = AtmosphereRow::venus();
    let places = places(&sky);
    let drawn = drawn(sky, 0, &places, &[], &[]);
    for (at, drawn) in places.iter().zip(drawn) {
        let known = over(&sky, &Carried::default(), None, *at).cover;
        assert!(known.min(drawn[0]) > 0.8, "{at}: {known}, {drawn:?}");
    }
}

/// The clouds are where the game says the wind has carried them, less what it
/// took and with what it added.
#[test]
fn the_clouds_are_drawn_as_the_game_says() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let carried = Carried {
        drift: DVec3::new(37.0, 0.0, -11.5),
        phase: 0.3,
    };
    for sky in skies() {
        let places = places(&sky);
        let shell = f64::from(sky.bottom_radius + sky.cloud_bottom);
        let at = |x: f64, z: f64| DVec3::new(x, shell, z).normalize() * shell;
        // Below the places over the planet's top.
        let done = [(at(-2.0, 1.0), 2.5, -1.0), (at(2.0, 0.0), 2.0, 0.9)];
        // A storm's tower, from which the first takes too.
        let tower = (at(-3.5, 0.5), 3.0, 0.8);
        let word = CloudStateRow {
            at: carried.drift.as_vec3().to_array(),
            amount: carried.phase as f32,
            sky: 1,
            epoch: 7,
            ..CloudStateRow::default()
        };
        let mut rows = vec![word];
        rows.extend(done.map(|(at, radius, amount)| CloudStateRow {
            at: at.as_vec3().to_array(),
            radius,
            amount,
            sky: 1,
            ..CloudStateRow::default()
        }));
        rows.push(CloudStateRow {
            at: tower.0.as_vec3().to_array(),
            radius: tower.1,
            tall: tower.2,
            sky: 1,
            ..CloudStateRow::default()
        });
        // Of another sky: nothing here.
        rows.push(CloudStateRow {
            at: at(0.0, 0.0).as_vec3().to_array(),
            radius: 50.0,
            amount: -1.0,
            sky: 2,
            ..CloudStateRow::default()
        });
        let known: Vec<_> = places
            .iter()
            .map(|place| {
                let weather = over(&sky, &carried, None, *place);
                let near = |(at, radius, amount): &(DVec3, f32, f32)| {
                    (place.distance(*at) as f32 / radius, *amount)
                };
                let tall = raised(std::iter::once(near(&tower)));
                let filled = 1.0 - (1.0 - weather.cover) * (1.0 - tall);
                Weather {
                    cover: changed(filled, done.iter().map(near)),
                    kind: weather.kind.max(tall),
                    ..weather
                }
            })
            .collect();
        agree(&drawn(sky, 0, &places, &rows, &[]), &known);
    }
}

/// What the holes leave of the cover at each point, as the passes work it out.
const LEFT: &str = r#"
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * 64u + id.x;
    clouds = cloud_layer_params(sky_frame.params);
    let x = rays[i].origin;
    let whole = vec4<f32>(1.0, 1.0, 0.0, 0.0);
    depth[i] = vec4<f32>(cloud_holes_leave(x, 0.0),
        cloud_density_under(clouds, x, cloud_height(clouds, x), whole, 0.0, false), 0.0, 0.0);
}
"#;

/// The wind blows straight on, up from the ground in one place and down on it in
/// another. A row says where its hole was at the last word, and it is where the wind
/// has carried it since, so a game can say its height.
#[test]
fn a_hole_is_as_high_as_the_game_says_whatever_the_wind() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut sky = skies()[0];
    (sky.cloud_wind, sky.cloud_own_wind) = ([0.0, 20.0, 0.0], 1);
    let bottom = f64::from(sky.bottom_radius + sky.cloud_bottom);
    let word = CloudStateRow {
        sky: 1,
        epoch: 1,
        ..CloudStateRow::default()
    };
    let hole = CloudStateRow {
        at: [0.0, bottom as f32, 0.0],
        radius: 0.1,
        amount: -1.0,
        tall: HOLE,
        sky: 1,
        ..CloudStateRow::default()
    };
    // Every 10 m up from under it.
    let points: Vec<_> = (0..512)
        .map(|i| {
            SceneRay::new(
                [0.0, bottom as f32 + 0.01 * i as f32 - 0.2, 0.0],
                1.0,
                [0.0, 1.0, 0.0],
                0,
            )
        })
        .collect();
    let points = storage(gpu, "places", bytemuck::cast_slice(&points));
    let mut pass = Quadrature::of(&gpu.device, Some(&points), LEFT, &[], [1, 8], 512);
    pass.unused = &[4, 7, 8, 15, 16, 17];
    let (out, ran) = (pass.depth.clone(), pass.ran.clone());
    let mut frames = Frames::new(gpu, sky, 2.0, &[sun(50.0, 0.0, [1.0; 3])], |graph| {
        graph.add_pass(Box::new(pass));
    });
    frames.say_of_clouds(&[word, hole]);
    frames.every(1.0);
    frames.until(|| ran.load(Ordering::Acquire) > 0);
    let mut height = || {
        frames.frame(|_| ());
        let gone: Vec<_> = read(gpu, &out).iter().map(|at| 1.0 - at[0]).collect();
        let all: f32 = gone.iter().sum();
        assert!(all > 5.0, "the hole is among the places");
        let over = gone.iter().enumerate();
        over.map(|(i, gone)| 0.01 * i as f32 * gone).sum::<f32>() / all
    };
    let first = height();
    for _ in 0..19 {
        height();
    }
    // Twenty seconds of 20 m/s.
    let risen = height() - first;
    assert!((risen - 0.4).abs() < 0.03, "{risen} km");
}

/// A hole is at its own height: the clouds over and under it stay. Two that go on
/// to each other are a tube.
#[test]
fn a_hole_leaves_the_clouds_over_and_under_it() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let sky = skies()[0];
    let bottom = f64::from(sky.bottom_radius + sky.cloud_bottom);
    let thick = f64::from(sky.cloud_top - sky.cloud_bottom);
    let middle = DVec3::new(0.0, bottom + 0.5 * thick, 0.0);
    // Two round ones 0.4 km apart joined, and one by itself 3 km on.
    let (radius, amount) = (0.1f32, -0.9f32);
    let holes = [
        (middle, HOLE_GOES_ON),
        (middle + DVec3::X * 0.4, HOLE),
        (middle + DVec3::X * 3.0, HOLE),
    ];
    let mut rows = vec![CloudStateRow {
        sky: 1,
        epoch: 1,
        ..CloudStateRow::default()
    }];
    rows.extend(holes.map(|(at, tall)| CloudStateRow {
        at: at.as_vec3().to_array(),
        radius,
        amount,
        tall,
        sky: 1,
        ..CloudStateRow::default()
    }));
    // Along the row, across it and through all heights.
    let places: Vec<DVec3> = (0..512)
        .map(|i| {
            let along = f64::from(i % 64) / 63.0 * 3.4 - 0.2;
            let up = [-0.4, -0.12, -0.05, 0.0, 0.03, 0.08, 0.15, 0.45][i as usize / 64];
            middle + DVec3::new(along, up * thick, 0.02)
        })
        .collect();
    let points: Vec<_> = places
        .iter()
        .map(|at| SceneRay::new(at.as_vec3().to_array(), 1.0, [0.0, 1.0, 0.0], 0))
        .collect();
    let points = storage(gpu, "places", bytemuck::cast_slice(&points));
    let seen = |rows: &[CloudStateRow]| {
        let mut pass = Quadrature::of(&gpu.device, Some(&points), LEFT, &[], [1, 8], 512);
        // The camera and the weather.
        pass.unused = &[4, 7, 8, 15, 16, 17];
        let (out, ran) = (pass.depth.clone(), pass.ran.clone());
        let mut frames = Frames::new(gpu, sky, 2.0, &[sun(50.0, 0.0, [1.0; 3])], |graph| {
            graph.add_pass(Box::new(pass));
        });
        frames.say_of_clouds(rows);
        frames.every(0.0);
        frames.until(|| ran.load(Ordering::Acquire) > 0);
        for _ in 0..30 {
            frames.frame(|_| ());
        }
        read(gpu, &out)
    };
    let (cut, whole) = (seen(&rows), seen(&rows[..1]));
    let mut inside = 0;
    for ((at, cut), whole) in places.iter().zip(&cut).zip(&whole) {
        let x = at.x.clamp(0.0, 0.4);
        let tube = at
            .distance(middle + DVec3::X * x)
            .min(at.distance(holes[2].0));
        let known = hole(tube as f32 / radius, amount);
        assert!(
            (cut[0] - known).abs() < 0.03,
            "{at}: {} is not {known}",
            cut[0]
        );
        assert_eq!(whole[0], 1.0, "no holes");
        if known == 1.0 {
            assert_eq!(cut[1], whole[1], "{at}: the clouds beside a hole stay");
        } else if known < 0.2 && whole[1] > 0.05 {
            assert!(cut[1] < 0.5 * whole[1], "{at}: {} of {}", cut[1], whole[1]);
            inside += 1;
        }
    }
    assert!(inside > 3, "no cloud in the hole's way: nothing was tried");
}

/// A game that simulates the weather sees the clouds where they are drawn:
/// each region between two times, with the finer patterns where its wind took
/// them.
#[test]
fn the_weather_that_a_game_simulates_is_drawn() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    const SIDE: usize = 24;
    let grid = weather_sim::Grid::new(SIDE, 1.0);
    // Every region is another than the next.
    let regions = |salt: f32| -> Vec<Region> {
        let one = |cell: usize, k: f32| ((cell as f32 + salt) * k).sin();
        (0..grid.cells())
            .map(|cell| Region {
                anomalies: [1.3, 0.9, 2.9].map(|k| 1.5 * one(cell, k)),
                regime: 0.5 + 0.5 * one(cell, 2.1),
                cirrus: 0.5 + 0.5 * one(cell, 0.7),
                open: 0.5 + 0.5 * one(cell, 3.7),
                lift: 0.35 + 0.35 * one(cell, 1.9),
            })
            .collect()
    };
    // One pattern goes on, and the other was made since the earlier time.
    let patterns = |made: u32, turned: f64| {
        let turn = |by: f64| DQuat::from_rotation_z(by) * DQuat::from_rotation_x(0.4 * by);
        let from = |by: f64| {
            let ups = (0..grid.cells()).map(|cell| DVec3::from_array(grid.up(cell)));
            // More of it the further north: it is drawn out.
            ups.map(|up| (turn(by * (1.0 + up.y)) * up).as_vec3().to_array())
                .collect()
        };
        [
            (0, 0.4 + 0.1 * turned as f32, 4.0, from(turned)),
            (made, 0.1, 6.0, from(0.0)),
        ]
        .map(|(made, age, waves, from)| weather_sim::Pattern {
            made,
            age,
            waves,
            from,
        })
    };
    let fine = Fine {
        strength: [0.8, 0.7],
        stirred: [&patterns(1, 1.0), &patterns(3, 1.02)],
    };
    let regions = [&regions(0.0)[..], &regions(5.0)];
    let map = WeatherMap::new(&Faces::new(SIDE), regions, Some(&fine));
    let mut sky = skies()[1];
    let places = places(&sky);
    let word = CloudStateRow {
        radius: 0.3,
        sky: 1,
        epoch: 1,
        ..CloudStateRow::default()
    };
    let known: Vec<_> = places
        .iter()
        .map(|at| over(&sky, &Carried::default(), Some((&map, 0.3)), *at))
        .collect();
    agree(&drawn(sky, 0, &places, &[word], &[Some(&map)]), &known);

    // Each deck beside the layer is where the weather has its own substance.
    let deck = CloudDeck {
        coverage: 0.5,
        kind: 0.4,
        extinction: 20.0,
        shape_scale: 2.0,
        ..CloudDeck::default()
    };
    let decks: [_; MORE_DECKS] = std::array::from_fn(|k| CloudDeck {
        bottom: 8.0 + 6.0 * k as f32,
        top: 12.0 + 6.0 * k as f32,
        ..deck
    });
    let many = sky.with_cloud_decks(&decks);
    for deck in 1..=MORE_DECKS {
        let known: Vec<_> = places
            .iter()
            .map(|at| deck_over(&many, deck, &Carried::default(), Some((&map, 0.3)), *at))
            .collect();
        assert!(known.iter().all(|weather| weather.lift == 0.0));
        agree(&drawn(many, deck, &places, &[word], &[Some(&map)]), &known);
    }

    // Once nobody simulates it, the clouds are as if nobody had, also where
    // the settings hold the weather still.
    sky.cloud_evolution = 0.0;
    let known: Vec<_> = places
        .iter()
        .map(|at| over(&sky, &Carried::default(), None, *at))
        .collect();
    agree(
        &drawn(sky, 0, &places, &[word], &[Some(&map), None]),
        &known,
    );
}
